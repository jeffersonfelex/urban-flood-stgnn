"""Command-line entry points for reproducible local experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from urban_flood_stgnn.adapters import import_csv, merge_datasets
from urban_flood_stgnn.data import load_dataset, split_events, synthetic_dataset
from urban_flood_stgnn.experiment import Config, compare, forecast, run


def main(argv=None):
    parser = argparse.ArgumentParser(prog="urban-flood")
    commands = parser.add_subparsers(dest="command", required=True)
    synthetic = commands.add_parser("synthetic", help="generate an explicitly synthetic fixture")
    synthetic.add_argument("--output", default="data/processed/synthetic")
    synthetic.add_argument("--seed", type=int, default=7)
    synthetic.add_argument("--events", type=int, default=12)
    validate = commands.add_parser("validate", help="validate canonical dataset and family splits")
    validate.add_argument("data")
    convert = commands.add_parser(
        "import-csv", help="convert explicitly mapped CSV tables to SI NPZ"
    )
    convert.add_argument("mapping")
    convert.add_argument("--output", required=True)
    merge = commands.add_parser("merge", help="combine canonical datasets for spatial transfer")
    merge.add_argument("inputs", nargs="+")
    merge.add_argument("--output", required=True)
    experiment = commands.add_parser("run", help="train, calibrate, and evaluate")
    experiment.add_argument("--config", required=True)
    experiment.add_argument("--output", help="override output without modifying the config file")
    prediction = commands.add_parser("forecast", help="forecast from a saved neural checkpoint")
    prediction.add_argument("--checkpoint", required=True)
    prediction.add_argument("--data", required=True)
    prediction.add_argument("--network", required=True)
    prediction.add_argument("--event", required=True)
    prediction.add_argument("--issue-index", type=int)
    prediction.add_argument("--output", required=True)
    prediction.add_argument("--explain", action="store_true")
    paired = commands.add_parser(
        "compare", help="paired event differences between two RUN_DIR/MODEL prefixes"
    )
    paired.add_argument("--baseline", required=True, help="e.g. results/runs/x/persistence")
    paired.add_argument("--candidate", required=True, help="e.g. results/runs/x/stgnn")
    paired.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    try:
        if args.command == "synthetic":
            if args.events < 3:
                raise ValueError("at least three synthetic storm events are required")
            print(synthetic_dataset(args.output, args.seed, args.events))
        elif args.command == "validate":
            events, manifest = load_dataset(args.data)
            splits = split_events(events)
            print(
                json.dumps(
                    {
                        "events": len(events),
                        "synthetic": manifest.get("synthetic", False),
                        "splits": {k: len(v) for k, v in splits.items()},
                    },
                    indent=2,
                )
            )
        elif args.command == "import-csv":
            print(import_csv(args.mapping, args.output))
        elif args.command == "merge":
            print(merge_datasets(args.inputs, args.output))
        elif args.command == "forecast":
            print(
                forecast(
                    args.checkpoint,
                    args.data,
                    args.network,
                    args.event,
                    args.output,
                    args.issue_index,
                    args.explain,
                )
            )
        elif args.command == "compare":
            print(json.dumps(compare(args.baseline, args.candidate, args.seed), indent=2))
        else:
            values = json.loads(Path(args.config).read_text(encoding="utf-8"))
            if args.output:
                values["output"] = args.output
            run(Config(**values))
    except (ValueError, FileExistsError, FileNotFoundError, KeyError, TypeError) as error:
        parser.exit(2, f"error: {error}\n")
