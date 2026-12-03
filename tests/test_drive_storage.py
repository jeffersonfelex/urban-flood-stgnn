import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from urban_flood_stgnn import drive_storage
from urban_flood_stgnn.drive_storage import DriveStorage, inventory, read_catalog, relative, verify


class FakeRclone:
    """Serves a local folder as the remote; records every rclone call."""

    def __init__(self, root: Path, corrupt: bool = False):
        self.root, self.corrupt, self.calls = root, corrupt, []

    def __call__(self, *args, input_text=None):
        self.calls.append((args, input_text))
        if args[0] in {"lsjson", "copy", "check", "rcat"} and ":" in args[1]:
            remote = self.root / args[1].split(":", 1)[1]
        if args[0] == "lsjson":
            files = [p for p in remote.rglob("*") if p.is_file()]
            return json.dumps(
                [dict(Path=p.relative_to(remote).as_posix(), Size=p.stat().st_size) for p in files]
            )
        if args[0] == "copy" and "--files-from-raw" in args:  # download; uploads are only recorded
            target = Path(args[2])
            for name in Path(args[4]).read_text(encoding="utf-8").split():
                (target / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(remote / name, target / name)
                if self.corrupt:
                    (target / name).write_bytes(b"changed")
        return ""


def make_files(root: Path) -> dict:
    (root / "sub").mkdir(parents=True)
    (root / "manifest.json").write_text("{}", encoding="utf-8")
    (root / "sub" / "events_0000.npz").write_bytes(b"\x00\x01event")
    return inventory(root)


@pytest.fixture
def remote(tmp_path):
    root = tmp_path / "remote"
    catalog = make_files(root / "processed" / "ds")
    (root / "processed" / "ds" / "not_catalogued.txt").write_text("x", encoding="utf-8")
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(catalog), encoding="utf-8")
    return root, path, catalog


def storage(tmp_path, **kwargs):
    return DriveStorage(work_root=tmp_path / "work", reserve_gib=1, **kwargs)


@pytest.mark.parametrize(
    "value", ["", "/abs", "-flag", "../up", "a/../b", "a\\b", "C:x", "a/b.", "a /b", "a*b"]
)
def test_relative_rejects_unsafe_paths(value):
    with pytest.raises(ValueError):
        relative(value)


def test_relative_keeps_safe_paths():
    assert relative("processed/ufb_all") == "processed/ufb_all"


def test_catalog_round_trip_and_verify_detects_changed_bytes(tmp_path):
    root = tmp_path / "ds"
    catalog = make_files(root)
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(catalog), encoding="utf-8")
    verify(root, read_catalog(path))
    (root / "sub" / "events_0000.npz").write_bytes(b"\x00\x01evenT")  # same size, new bytes
    with pytest.raises(ValueError, match="changed file"):
        verify(root, catalog)


@pytest.mark.parametrize(
    "files",
    [
        {},
        {"a.npz": {"size": 1, "sha256": "f" * 63}},
        {"a.npz": {"size": -1, "sha256": "f" * 64}},
        {"A.npz": {"size": 1, "sha256": "f" * 64}, "a.npz": {"size": 1, "sha256": "f" * 64}},
        {"../a.npz": {"size": 1, "sha256": "f" * 64}},
    ],
)
def test_read_catalog_rejects_invalid_entries(tmp_path, files):
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(dict(schema_version=1, files=files)), encoding="utf-8")
    with pytest.raises(ValueError):
        read_catalog(path)


def test_inventory_refuses_credential_files(tmp_path):
    make_files(tmp_path / "ds")
    (tmp_path / "ds" / ".env").write_text("SECRET=1", encoding="utf-8")
    with pytest.raises(ValueError, match="credentials"):
        inventory(tmp_path / "ds")


def test_pull_copies_only_catalogued_files_and_reuses_verified_copy(tmp_path, remote):
    root, catalog_path, catalog = remote
    store = storage(tmp_path)
    store.call = FakeRclone(root)
    final = store.pull("processed/ds", catalog_path)
    assert inventory(final) == catalog
    assert not (final / "not_catalogued.txt").exists()
    store.call = FakeRclone(root)
    assert store.pull("processed/ds", catalog_path) == final
    assert store.call.calls == []  # cached copy is re-hashed locally, without the network


def test_pull_refuses_incomplete_upload_before_downloading(tmp_path, remote):
    root, catalog_path, _ = remote
    (root / "processed" / "ds" / "sub" / "events_0000.npz").unlink()
    store = storage(tmp_path)
    store.call = FakeRclone(root)
    with pytest.raises(ValueError, match="incomplete"):
        store.pull("processed/ds", catalog_path)
    assert [args[0] for args, _ in store.call.calls] == ["lsjson"]


def test_pull_never_returns_a_corrupted_download(tmp_path, remote):
    root, catalog_path, _ = remote
    store = storage(tmp_path)
    store.call = FakeRclone(root, corrupt=True)
    with pytest.raises(ValueError, match="changed file"):
        store.pull("processed/ds", catalog_path)
    datasets = list((tmp_path / "work" / "datasets").iterdir())
    assert [p.suffix for p in datasets] == [".partial"]


def test_pull_checks_free_space_before_contacting_the_remote(tmp_path, remote, monkeypatch):
    root, catalog_path, _ = remote
    monkeypatch.setattr(drive_storage.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    store = storage(tmp_path)
    store.call = FakeRclone(root)
    with pytest.raises(OSError, match="insufficient space"):
        store.pull("processed/ds", catalog_path)
    assert store.call.calls == []


def test_pull_requires_a_work_root_outside_raw_data(tmp_path, remote):
    _, catalog_path, _ = remote
    with pytest.raises(ValueError, match="UFB_STORAGE_ROOT"):
        DriveStorage().pull("processed/ds", catalog_path)
    with pytest.raises(ValueError, match="data/raw"):
        DriveStorage(work_root=tmp_path / "data" / "raw" / "w").pull("processed/ds", catalog_path)


def test_publish_requires_provenance_and_marks_only_after_check(tmp_path):
    store = storage(tmp_path)
    store.call = FakeRclone(tmp_path)
    run = tmp_path / "run_001"
    run.mkdir()
    (run / "metrics.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="provenance"):
        store.publish(run)
    (run / "provenance.json").write_text("{}", encoding="utf-8")
    destination = store.publish(run)
    assert destination.startswith("ufb_drive:results/run_001-")
    calls = store.call.calls
    assert [args[0] for args, _ in calls] == ["copy", "check", "rcat"]
    assert "--download" in calls[1][0]
    assert json.loads(calls[2][1]) == inventory(run)


def test_from_env_reads_documented_keys_and_environment_wins(tmp_path, monkeypatch):
    for key in drive_storage.KEYS:
        monkeypatch.delenv(key, raising=False)
    env = tmp_path / ".env"
    env.write_text(
        'UFB_DRIVE_FOLDER_ID="folder_A"\nUFB_STORAGE_RESERVE_GIB=7\nUFB_RCLONE_REMOTE=$(rm)\n'
        "OTHER_SECRET=x\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("UFB_STORAGE_RESERVE_GIB", "9")
    with pytest.raises(ValueError, match="rclone remote"):  # substitutions are never evaluated
        DriveStorage.from_env(env)
    env.write_text('UFB_DRIVE_FOLDER_ID="folder_A"\nUFB_STORAGE_RESERVE_GIB=7\n', encoding="utf-8")
    store = DriveStorage.from_env(env)
    assert (store.folder_id, store.reserve_gib, store.provider) == ("folder_A", 9.0, "drive")


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError, match="OneDrive requires"):
        DriveStorage(provider="onedrive")
    with pytest.raises(ValueError, match="reserve"):
        DriveStorage(reserve_gib=0.5)


def test_rclone_errors_do_not_leak_stderr():
    store = DriveStorage(binary=sys.executable)
    with pytest.raises(RuntimeError) as error:
        store.call("-c", "import sys; sys.stderr.write('token=SECRET'); sys.exit(3)")
    assert "SECRET" not in str(error.value) and "exit 3" in str(error.value)
