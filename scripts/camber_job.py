"""Execute a configured experiment inside a Camber compute node using private data paths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from urban_flood_stgnn.experiment import Config, run


def run_job(config: Path, data: Path, output: Path) -> dict:
    """Use canonical data on the node and preserve the normal experiment provenance."""
    values = json.loads(config.read_text(encoding="utf-8"))
    values.update(data=str(data.resolve()), output=str(output.resolve()))
    return run(Config(**values))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    run_job(args.config, args.data, args.output)


if __name__ == "__main__":
    main()
