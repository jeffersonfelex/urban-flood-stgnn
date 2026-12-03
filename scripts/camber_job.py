"""Execute a configured experiment inside a Camber compute node using private data paths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from urban_flood_stgnn.drive_storage import DriveStorage, read_catalog, sha256
from urban_flood_stgnn.experiment import Config, run


def run_job(config: Path, data: Path, output: Path) -> dict:
    """Use canonical data on the node and preserve the normal experiment provenance."""
    values = json.loads(config.read_text(encoding="utf-8"))
    values.update(data=str(data.resolve()), output=str(output.resolve()))
    return run(Config(**values))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--data", type=Path)
    data.add_argument(
        "--cloud-dataset",
        "--drive-dataset",
        dest="drive_dataset",
        help="relative path under the configured cloud root, e.g. processed/ufb_all",
    )
    parser.add_argument("--cloud-catalog", "--drive-catalog", dest="drive_catalog", type=Path)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument(
        "--publish-cloud", "--publish-drive", dest="publish_drive", action="store_true"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("output already exists; choose a new run directory")
    storage = (
        DriveStorage.from_env(args.env_file) if args.drive_dataset or args.publish_drive else None
    )
    if args.drive_dataset and not args.drive_catalog:
        parser.error("--cloud-dataset requires --cloud-catalog")
    if args.drive_dataset and "manifest.json" not in read_catalog(args.drive_catalog)["files"]:
        parser.error(
            "training requires a canonical dataset catalog with manifest.json, not raw ZIPs"
        )
    dataset = (
        storage.pull(args.drive_dataset, args.drive_catalog) if args.drive_dataset else args.data
    )
    run_job(args.config, dataset, args.output)
    if args.drive_dataset:
        (args.output / "storage_provenance.json").write_text(
            json.dumps(
                dict(
                    provider=storage.provider,
                    remote_root=storage.remote_root,
                    folder_id=storage.folder_id,
                    dataset=args.drive_dataset,
                    catalog_sha256=sha256(args.drive_catalog),
                ),
                indent=2,
            ),
            encoding="utf-8",
        )
    if args.publish_drive:
        print(storage.publish(args.output))


if __name__ == "__main__":
    main()
