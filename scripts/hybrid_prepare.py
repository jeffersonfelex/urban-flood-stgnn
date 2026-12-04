"""Preparation for the hybrid protocol (docs/hybrid_protocol.md, amendment 1).

`folds` assigns whole storm families of the training partition to K folds using only
the manifest metadata; no event array is opened. `time-epoch` trains one epoch on the
first training fold and reports wall-clock time. It opens only training events (the
held-out fold is inside the training partition) and never reads validation or test
arrays. Its held-out score is discarded, not written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

FOLDS = 4
SEED = 7


def make_folds(manifest: dict, folds: int = FOLDS, seed: int = SEED) -> dict:
    families: dict[str, list[dict]] = {}
    for entry in manifest["events"]:
        if entry.get("split") == "train":
            families.setdefault(entry["family"], []).append(entry)
    names = sorted(families)
    order = np.random.default_rng(seed).permutation(len(names))
    shuffled = [names[i] for i in order]
    # Largest families first (stable after the seeded shuffle), each to the lightest fold.
    shuffled.sort(key=lambda name: -len(families[name]))
    assignment: list[list[str]] = [[] for _ in range(folds)]
    sizes = [0] * folds
    for name in shuffled:
        k = min(range(folds), key=lambda i: (sizes[i], i))
        assignment[k].append(name)
        sizes[k] += len(families[name])
    return {
        "protocol": "docs/hybrid_protocol.md (amendment 1)",
        "partition": "train",
        "family_rule": "same event number in both networks = same storm (unverified)",
        "seed": seed,
        "folds": [
            {
                "fold": k,
                "families": sorted(assignment[k]),
                "events": sorted(
                    f"{e['network']}/{e['id']}" for f in assignment[k] for e in families[f]
                ),
            }
            for k in range(folds)
        ],
        "counts": {
            "families": len(names),
            "events": sum(len(v) for v in families.values()),
            "per_fold_families": [len(a) for a in assignment],
            "per_fold_events": sizes,
        },
    }


def time_epoch(data: Path, folds_file: Path, threads: int) -> dict:
    import torch

    from urban_flood_stgnn.data import Normalizer, Windows, read_event, read_manifest
    from urban_flood_stgnn.experiment import Config, fit_model, seed_everything
    from urban_flood_stgnn.models import Forecaster

    folds = json.loads(folds_file.read_text(encoding="utf-8"))
    held = set(folds["folds"][0]["events"])
    manifest, graphs = read_manifest(data)
    train, heldout = [], []
    for entry in manifest["events"]:
        if entry.get("split") != "train":
            continue  # validation and test arrays are never opened
        event = read_event(data, entry, graphs)
        (heldout if f"{entry['network']}/{entry['id']}" in held else train).append(event)
    # Phase 1 of the reference depth_only recipe (without_flow from scratch).
    config = Config(
        data=str(data),
        output="unused",
        models=["stgnn"],
        seeds=[SEED],
        history_minutes=60,
        horizons_minutes=[15, 30, 60],
        hidden_dim=16,
        message_layers=1,
        epochs=1,
        patience=5,
        batch_size=2,
        learning_rate=0.001,
        stride=24,
        device="cpu",
        threads=threads,
        ablation="none",
        flow_weight=0.0,
    )
    seed_everything(SEED, threads)
    norm = Normalizer.fit(train)
    windows = {
        name: Windows(events, norm, 60, [15, 30, 60], 24)
        for name, events in (("train", train), ("held", heldout))
    }
    model = Forecaster(norm, "stgnn", 16, 1, "none")
    scratch = folds_file.parent / "_timing_scratch"
    scratch.mkdir(exist_ok=True)
    started = time.perf_counter()
    with open(os.devnull, "w") as sink, redirect_stdout(sink):
        history = fit_model(model, windows["train"], windows["held"], config, scratch, SEED, 1)
    total = time.perf_counter() - started
    (scratch / "best_weights.pt").unlink(missing_ok=True)
    scratch.rmdir()
    return {
        "fold": 0,
        "train_events": len(train),
        "heldout_events": len(heldout),
        "train_windows": len(windows["train"]),
        "heldout_windows": len(windows["held"]),
        "epoch_seconds": history[0]["seconds"],
        "wall_seconds_including_load": total,
        "device": "cpu",
        "threads": threads,
        "torch": torch.__version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "validation_or_test_arrays_opened": False,
        "heldout_score_recorded": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("folds")
    f.add_argument("data", type=Path)
    f.add_argument("--output", type=Path, required=True)
    t = sub.add_parser("time-epoch")
    t.add_argument("data", type=Path)
    t.add_argument("--folds", type=Path, required=True)
    t.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.command == "folds":
        if args.output.exists():
            raise FileExistsError(f"refusing to overwrite {args.output}")
        manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(make_folds(manifest), indent=2, ensure_ascii=False) + "\n"
        args.output.write_bytes(text.encode("utf-8"))
        print(hashlib.sha256(args.output.read_bytes()).hexdigest())
    else:
        print(json.dumps(time_epoch(args.data, args.folds, args.threads), indent=2))


if __name__ == "__main__":
    main()
