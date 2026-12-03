import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

import urban_flood_stgnn.external_model03 as m03
from urban_flood_stgnn.external_baselines_model03 import run as evaluate
from urban_flood_stgnn.external_model03 import FOOT_M, archive_events, bind_cache, member_grid
from urban_flood_stgnn.external_model04 import digest

STATIC_2D = "node_idx,area,min_elevation\n0,100,10\n1,50,20\n2,0,\n"
STATIC_1D = "node_idx,invert_elevation\n0,5\n"
BROKEN = "Model_03_Part_7/DynamicFiles61-70.zip"
PINNED = dict(expected_unavailable={BROKEN: 13}, expected_absent=(1, 3, 4), expected_largest=5)


def dynamic(rain: list[float], steps: int, conflict: bool = False) -> dict[str, str]:
    def level(t, base):
        if not base:
            return 0
        return base - 0.01 if conflict and t == 1 else base + 0.02 * t

    nodes2 = "timestep,node_idx,rainfall,water_level\n" + "".join(
        f"{t},{n},{rain[t]},{level(t, base)}\n"
        for t in range(steps)
        for n, base in ((0, 10), (1, 20), (2, 0))
    )
    nodes1 = "timestep,node_idx,water_level\n" + "".join(f"{t},0,4\n" for t in range(steps))
    times = "timestep_idx,timestamp\n" + "".join(
        f"{t},2024-10-02T{(5 * t) // 60:02d}:{(5 * t) % 60:02d}:00\n" for t in range(steps)
    )
    edges = "timestep,edge_idx,flow\n0,0,0\n"
    return {
        "2d_nodes_dynamic_all.csv": nodes2,
        "1d_nodes_dynamic_all.csv": nodes1,
        "timesteps.csv": times,
        "1d_edges_dynamic_all.csv": edges,
        "2d_edges_dynamic_all.csv": edges,
    }


def make_raw(root: Path, rains: dict[int, list[float]] | None = None, steps=30, **kw) -> Path:
    rains = rains or {
        2: [float(t % 7) for t in range(steps)],
        5: [float(t % 4) for t in range(steps)],
    }
    raw = root / "raw"
    (raw / "Model_03_Part_1").mkdir(parents=True)
    with zipfile.ZipFile(raw / m03.STATIC_ZIP, "w") as z:
        z.writestr("StaticFiles/2d_nodes_static.csv", STATIC_2D)
        z.writestr("StaticFiles/1d_nodes_static.csv", STATIC_1D)
    with zipfile.ZipFile(raw / "Model_03_Part_1/DynamicFiles2-10.zip", "w") as z:
        for number, rain in rains.items():
            for name, text in dynamic(rain, steps, **kw).items():
                z.writestr(f"train/event_{number}/{name}", text)
        z.writestr("__MACOSX/train/event_2/._timesteps.csv", "junk")
    (raw / "Model_03_Part_7").mkdir()
    (raw / BROKEN).write_bytes(b"PK\x03\x04truncated")
    return raw


def test_truncated_archive_is_listed_and_unexpected_zip_refused(tmp_path):
    raw = make_raw(tmp_path)
    events, unavailable = archive_events(raw)
    assert list(events) == [2, 5]
    assert [(u["archive"], u["size"]) for u in unavailable] == [(BROKEN, 13)]
    (raw / "Model_03_Part_7/renamed.zip").write_bytes(b"x")
    with pytest.raises(ValueError, match="unexpected archive"):
        archive_events(raw)


def test_member_grid_rejects_duplicate_nodes(tmp_path):
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("n.csv", "timestep,node_idx,water_level\n0,0,1\n0,0,2\n")
    with zipfile.ZipFile(path) as z, pytest.raises(ValueError, match="nodes"):
        member_grid(z, "n.csv", np.array([0, 1]), 1, ("water_level",))


def test_cohort_must_match_pinned_before_output(tmp_path):
    raw = make_raw(tmp_path)
    with pytest.raises(ValueError, match="pinned cohort"):
        m03.run(raw, tmp_path / "cache", **dict(PINNED, expected_absent=(1, 3)))
    assert not (tmp_path / "cache").exists()


def test_audit_converts_feet_once_and_binds(tmp_path):
    raw = make_raw(tmp_path)
    cache = tmp_path / "cache"
    m03.run(raw, cache, **PINNED)
    audit = json.loads((cache / "audit.json").read_text())
    assert [e["event"] for e in audit["events"]] == [2, 5]
    assert audit["surface_excluded_ids"] == [2]
    assert audit["repeated_forcing_shapes"] == [] and audit["dry_events"] == []
    assert audit["events"][0]["drain"]["below_static_base"] == 30
    with np.load(cache / "event_002.npz") as a:
        assert np.allclose(a["surface"][:3, 0], np.array([0, 0.02, 0.04]) * FOOT_M)
        assert np.allclose(a["surface_area_m2"], np.array([100, 50]) * FOOT_M**2)
        assert np.allclose(a["surface_base_m"], np.array([10, 20]) * FOOT_M)
        assert a["surface_node_ids"].tolist() == [0, 1]
    inventory = json.loads((cache / "source_checksums.json").read_text())
    assert BROKEN in inventory and m03.STATIC_ZIP in inventory
    bind_cache(raw, cache)
    binding = json.loads((cache / "cache_binding.json").read_text())
    assert set(binding["cache_sha256"]) == {"event_002.npz", "event_005.npz"}
    with pytest.raises(FileExistsError):
        bind_cache(raw, cache)


def test_dry_events_are_not_repeated_forcings(tmp_path):
    raw = make_raw(tmp_path, rains={2: [0.0] * 30, 5: [0.0] * 30})
    m03.run(raw, tmp_path / "cache", **PINNED)
    audit = json.loads((tmp_path / "cache/audit.json").read_text())
    assert audit["dry_events"] == [2, 5] and audit["repeated_forcing_shapes"] == []


def test_surface_conflict_stops_audit(tmp_path):
    raw = make_raw(tmp_path, conflict=True)
    with pytest.raises(ValueError, match="surface reference conflict"):
        m03.run(raw, tmp_path / "cache", **PINNED)


def test_binding_rejects_altered_cache(tmp_path):
    raw = make_raw(tmp_path)
    cache = tmp_path / "cache"
    m03.run(raw, cache, **PINNED)
    with np.load(cache / "event_005.npz") as a:
        arrays = dict(a)
    arrays["surface"] = arrays["surface"] + np.float32(0.01)
    np.savez_compressed(cache / "event_005.npz", **arrays)
    with pytest.raises(ValueError, match="cache/raw mismatch"):
        bind_cache(raw, cache)


def test_output_never_inside_raw(tmp_path):
    raw = make_raw(tmp_path)
    with pytest.raises(ValueError, match="outside raw"):
        m03.run(raw, raw / "cache", **PINNED)


def frozen_fixture(root: Path) -> tuple[Path, Path]:
    package = Path(m03.__file__).parent
    ref = root / "reference"
    ref.mkdir()
    np.savez(ref / "e.npz", rain=np.array([[0.0], [1.0], [3.0], [1.0]]))
    manifest = dict(events=[dict(file="e.npz", network="a", id="x", family="f")])
    (ref / "manifest.json").write_text(json.dumps(manifest))
    frozen_dir = root / "frozen"
    frozen_dir.mkdir()
    plan = dict(
        implementation_sha256={
            n: digest(package / n) for n in ("data.py", "trend_diagnostic.py", "metrics.py")
        },
        input_sha256={"manifest.json": digest(ref / "manifest.json")},
        normalizer=dict(depth_mean=0.2),
    )
    (frozen_dir / "plan.json").write_text(json.dumps(plan))
    (frozen_dir / "summary.json").write_text("{}")
    frozen = frozen_dir / "frozen_selection.json"
    frozen.write_text(
        json.dumps(
            dict(
                selected_method="linear_trend",
                tuning_finished=True,
                plan_sha256=digest(frozen_dir / "plan.json"),
                summary_sha256=digest(frozen_dir / "summary.json"),
            )
        )
    )
    return ref, frozen


def test_evaluator_scores_bound_cohort_and_reports_exclusions(tmp_path):
    raw = make_raw(tmp_path)
    cache = tmp_path / "cache"
    m03.run(raw, cache, **PINNED)
    bind_cache(raw, cache)
    ref, frozen = frozen_fixture(tmp_path)
    out = tmp_path / "results"
    evaluate(cache, ref, frozen, out)
    status = json.loads((out / "status.json").read_text())
    assert status["events"] == 2 and status["windows"] == 2
    assert status["unavailable_archives"][0]["archive"] == BROKEN
    assert status["absent_event_ids"] == [1, 3, 4]
    rows = json.loads((out / "event_metrics.json").read_text())
    trend = [r for r in rows if r["model"] == "linear_trend"]
    assert all(r["rmse_m"] < 1e-6 for r in trend)  # linear rise is extrapolated exactly
    with pytest.raises(FileExistsError):
        evaluate(cache, ref, frozen, out)


def test_evaluator_refuses_repeated_shapes_and_unbound_cache(tmp_path):
    steps = 30
    rain = [float(t % 5) for t in range(steps)]
    raw = make_raw(tmp_path, rains={2: rain, 5: [2 * r for r in rain]})
    cache = tmp_path / "cache"
    m03.run(raw, cache, **PINNED)
    ref, frozen = frozen_fixture(tmp_path)
    with pytest.raises(FileNotFoundError):
        evaluate(cache, ref, frozen, tmp_path / "r0")  # no binding yet
    bind_cache(raw, cache)
    with pytest.raises(ValueError, match="repeated external forcings"):
        evaluate(cache, ref, frozen, tmp_path / "r1")
