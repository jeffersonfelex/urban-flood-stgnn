"""Private Google Drive or OneDrive storage with pinned files and a verified local cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

FOLDER_ID = "1Pn1_KIw6HyW3LnlTvo2t7ZD0pITnibfy"
KEYS = {
    "UFB_STORAGE_PROVIDER",
    "UFB_REMOTE_ROOT",
    "UFB_DRIVE_FOLDER_ID",
    "UFB_RCLONE_REMOTE",
    "UFB_RCLONE_CONFIG",
    "UFB_RCLONE_BIN",
    "UFB_STORAGE_ROOT",
    "UFB_STORAGE_RESERVE_GIB",
}


def relative(value: str) -> str:
    """Reject shell options, absolute/Drive paths and ambiguous Windows file names."""
    parts = PurePosixPath(value).parts
    if (
        not parts
        or value.startswith(("/", "-"))
        or any(p in {".", ".."} for p in value.split("/"))
        or any(c in value for c in '\\:\r\n\x00*?"<>|')
        or any(p.endswith((" ", ".")) for p in parts)
    ):
        raise ValueError("use a safe relative path inside the configured Drive folder")
    return "/".join(parts)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(root: Path) -> dict:
    """Hash regular files; never follow links or include credential/project directories."""
    root = root.resolve()
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("symlinks are not allowed in a storage snapshot")
        name = path.relative_to(root).as_posix()
        if any(
            p in {".git", ".venv", ".cache", "rclone.conf"} or p.startswith(".env")
            for p in path.relative_to(root).parts
        ):
            raise ValueError("storage snapshots cannot contain credentials or environment folders")
        if path.is_file():
            files[relative(name)] = dict(size=path.stat().st_size, sha256=sha256(path))
    if not files:
        raise ValueError("empty storage snapshot")
    return dict(schema_version=1, files=files)


def read_catalog(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        data.get("schema_version") != 1
        or not isinstance(data.get("files"), dict)
        or not data["files"]
    ):
        raise ValueError("expected schema_version=1 and a nonempty files map")
    names = set()
    for name, entry in data["files"].items():
        if relative(name) != name or name.casefold() in names:
            raise ValueError("duplicate or noncanonical catalog path")
        names.add(name.casefold())
        if (
            not isinstance(entry, dict)
            or type(entry.get("size")) is not int
            or entry["size"] < 0
            or not isinstance(entry.get("sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
        ):
            raise ValueError("each file requires a size and SHA-256")
    return data


def verify(root: Path, catalog: dict) -> None:
    for name, entry in catalog["files"].items():
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("dataset path escapes the work directory")
        if (
            not path.is_file()
            or path.stat().st_size != entry["size"]
            or sha256(path) != entry["sha256"]
        ):
            raise ValueError(f"missing, incomplete or changed file: {name}")


@dataclass
class DriveStorage:
    remote: str = "ufb_drive"
    folder_id: str = FOLDER_ID
    config: str | None = None
    binary: str = "rclone"
    work_root: Path | None = None
    reserve_gib: float = 5.0
    provider: str = "drive"
    remote_root: str = ""

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> DriveStorage:
        """Read only documented keys, without evaluating substitutions or exposing secrets."""
        values = {}
        if env_file and env_file.exists():
            for line in env_file.read_text(encoding="utf-8-sig").splitlines():
                key, separator, value = line.strip().partition("=")
                if separator and key.strip() in KEYS:
                    value = value.strip()
                    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                        value = value[1:-1]
                    values[key.strip()] = value
        values.update({k: os.environ[k] for k in KEYS if k in os.environ})
        provider = values.get("UFB_STORAGE_PROVIDER") or "drive"
        return cls(
            provider=provider,
            remote_root=values.get("UFB_REMOTE_ROOT") or "",
            remote=values.get("UFB_RCLONE_REMOTE")
            or ("ufb_onedrive" if provider == "onedrive" else "ufb_drive"),
            folder_id=values.get("UFB_DRIVE_FOLDER_ID") or FOLDER_ID,
            config=values.get("UFB_RCLONE_CONFIG") or None,
            binary=values.get("UFB_RCLONE_BIN") or "rclone",
            work_root=Path(values["UFB_STORAGE_ROOT"]).expanduser()
            if values.get("UFB_STORAGE_ROOT")
            else None,
            reserve_gib=float(values.get("UFB_STORAGE_RESERVE_GIB") or 5),
        )

    def __post_init__(self):
        if self.provider not in {"drive", "onedrive"}:
            raise ValueError("UFB_STORAGE_PROVIDER must be drive or onedrive")
        if self.remote_root:
            self.remote_root = relative(self.remote_root)
        if self.provider == "onedrive" and not self.remote_root:
            raise ValueError("OneDrive requires UFB_REMOTE_ROOT, e.g. urban-flood-stgnn")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", self.remote) or not re.fullmatch(
            r"[A-Za-z0-9_-]+", self.folder_id
        ):
            raise ValueError("invalid Drive folder ID or rclone remote name")
        if not math.isfinite(self.reserve_gib) or self.reserve_gib < 1:
            raise ValueError("storage reserve must be at least 1 GiB")

    def path(self, name: str = "") -> str:
        suffix = relative(name) if name else ""
        return f"{self.remote}:" + "/".join(p for p in (self.remote_root, suffix) if p)

    def call(self, *args: str, input_text: str | None = None) -> str:
        binary = shutil.which(self.binary)
        if binary is None:
            raise FileNotFoundError(
                "Install rclone or set UFB_RCLONE_BIN; see docs/drive_storage.md"
            )
        command = [
            binary,
            *args,
            "--transfers",
            "1",
            "--checkers",
            "2",
            "--retries",
            "2",
        ]
        if self.provider == "drive":
            command.extend(["--drive-root-folder-id", self.folder_id])
        if self.config:
            command.extend(["--config", str(Path(self.config).expanduser())])
        result = subprocess.run(
            command, input=input_text, text=True, capture_output=True, check=False
        )
        if result.returncode:
            # rclone stderr may contain credential/config details; keep errors local.
            raise RuntimeError(
                f"rclone {args[0]} failed (exit {result.returncode}); "
                "check authentication, upload completion and quota"
            )
        return result.stdout

    def list(self, name: str = "") -> list:
        return json.loads(self.call("lsjson", self.path(name)))

    def audit(self, source: Path, destination: str) -> dict:
        """Compare recursive names/sizes without downloading data; this is not a hash check."""
        source = source.resolve()
        local = {}
        for path in source.rglob("*"):
            if path.is_symlink() or not path.resolve().is_relative_to(source):
                raise ValueError("links are not allowed in an upload audit")
            if path.is_file():
                local[relative(path.relative_to(source).as_posix())] = path.stat().st_size
        if not local:
            raise ValueError("no local files to compare")
        rows = json.loads(
            self.call("lsjson", self.path(destination), "--recursive", "--files-only")
        )
        remote = {}
        for row in rows:
            name = relative(row["Path"])
            if name in remote:
                raise ValueError("duplicate remote file name")
            remote[name] = row["Size"]
        return dict(
            verification="names_and_sizes_only",
            content_hashes_verified=False,
            local_files=len(local),
            remote_files=len(remote),
            missing=sorted(local.keys() - remote.keys()),
            extra=sorted(remote.keys() - local.keys()),
            size_mismatches=[
                dict(path=name, local=local[name], remote=remote[name])
                for name in sorted(local.keys() & remote.keys())
                if local[name] != remote[name]
            ],
        )

    def pull(self, source: str, catalog_file: Path) -> Path:
        """Stage only catalogued files; return a verified content-addressed dataset root."""
        source = relative(source)
        catalog = read_catalog(catalog_file)
        if self.work_root is None:
            raise ValueError("set UFB_STORAGE_ROOT to a disk on the compute machine")
        root = self.work_root.resolve()
        if any(
            a.lower() == "data" and b.lower() == "raw" for a, b in zip(root.parts, root.parts[1:])
        ):
            raise ValueError("the work directory cannot be inside data/raw")
        root.mkdir(parents=True, exist_ok=True)
        identity = hashlib.sha256(json.dumps(catalog, sort_keys=True).encode()).hexdigest()
        final = root / "datasets" / identity
        if not final.resolve().is_relative_to(root) or final.is_symlink():
            raise ValueError("dataset cache escapes the work directory")
        if final.exists():
            verify(final, catalog)
            return final
        stage = root / "datasets" / f"{identity}.partial"
        if not stage.resolve().is_relative_to(root) or stage.is_symlink():
            raise ValueError("dataset staging path escapes the work directory")
        stage.mkdir(parents=True, exist_ok=True)
        for name in catalog["files"]:
            path = stage / name
            if path.is_symlink() or not path.resolve().is_relative_to(stage.resolve()):
                raise ValueError("dataset staging file escapes the work directory")
        required = sum(entry["size"] for entry in catalog["files"].values())
        reserve = int(self.reserve_gib * 2**30)
        if shutil.disk_usage(root).free < required + reserve:
            raise OSError("insufficient space: the dataset plus the configured reserve is required")
        # A manifest alone cannot prove that an upload of a directory has finished.
        available = json.loads(
            self.call("lsjson", self.path(source), "--recursive", "--files-only")
        )
        names = {}
        for row in available:
            if row["Path"] in names:
                raise ValueError("duplicate Drive file name; resolve it before downloading")
            names[row["Path"]] = row["Size"]
        if any(names.get(name) != entry["size"] for name, entry in catalog["files"].items()):
            raise ValueError("Drive upload is incomplete or differs from the pinned catalog")
        with tempfile.TemporaryDirectory(prefix="ufb-transfer-", dir=root) as temporary:
            file_list = Path(temporary) / "files.txt"
            file_list.write_text("\n".join(catalog["files"]) + "\n", encoding="utf-8")
            self.call(
                "copy",
                self.path(source),
                str(stage),
                "--files-from-raw",
                str(file_list),
                "--immutable",
                "--checksum",
            )
        verify(stage, catalog)
        stage.rename(final)
        return final

    def publish(self, source: Path) -> str:
        """Archive an explicit result directory; never sync/delete or replace datasets."""
        source = source.resolve()
        if not any((source / name).is_file() for name in ("provenance.json", "plan.json")):
            raise ValueError("publish requires a result folder with provenance.json or plan.json")
        if (source / "_TRANSFER_COMPLETE.json").exists():
            raise ValueError("result folder contains a reserved transfer marker")
        catalog = inventory(source)
        destination = self.path(f"results/{relative(source.name)}-{uuid.uuid4().hex}")
        self.call("copy", str(source), destination, "--immutable", "--checksum")
        # OneDrive hashes need not match local hash types: compare downloaded bytes.
        self.call("check", str(source), destination, "--download")
        if inventory(source) != catalog:
            raise ValueError("results changed during upload; transfer is not finalized")
        # This marker confirms storage transfer, not scientific validity or successful training.
        self.call("rcat", destination + "/_TRANSFER_COMPLETE.json", input_text=json.dumps(catalog))
        return destination


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list")
    listing.add_argument("path", nargs="?", default="")
    index = commands.add_parser("catalog")
    index.add_argument("source", type=Path)
    index.add_argument("--output", type=Path, required=True)
    pull = commands.add_parser("pull")
    pull.add_argument("source", help="e.g. processed/ufb_all")
    pull.add_argument("--catalog", type=Path, required=True)
    publish = commands.add_parser("publish")
    publish.add_argument("source", type=Path)
    audit = commands.add_parser("audit")
    audit.add_argument("source", type=Path)
    audit.add_argument("destination")
    audit.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        storage = DriveStorage.from_env(args.env_file)
        if args.command == "catalog":
            catalog = inventory(args.source)
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(catalog, stream, indent=2)
            print(args.output)
        elif args.command == "audit":
            if args.output.exists():
                raise ValueError("audit output already exists")
            report = storage.audit(args.source, args.destination)
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, indent=2)
            print(json.dumps(report, indent=2))
            if report["missing"] or report["size_mismatches"]:
                parser.exit(2, "upload is incomplete or has different file sizes\n")
        elif args.command == "list":
            print(json.dumps(storage.list(args.path), indent=2))
        elif args.command == "pull":
            print(storage.pull(args.source, args.catalog))
        else:
            print(storage.publish(args.source))
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
