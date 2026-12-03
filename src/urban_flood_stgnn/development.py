"""Bounded train/validation ablations. Test event arrays are never opened."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
from dataclasses import asdict, replace
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from urban_flood_stgnn.data import Normalizer, Windows, read_event, read_manifest
from urban_flood_stgnn.experiment import Config, fit_model, seed_everything, write_json
from urban_flood_stgnn.metrics import cluster_bootstrap
from urban_flood_stgnn.models import Forecaster

VARIANTS = {
    "balanced_depth": {"depth_balance": True},
    "without_flow": {"flow_weight": 0.0},
    "without_classification": {"ablation": "regression_only"},
    "without_coupling": {"ablation": "no_coupling"},
    "static_gates": {"ablation": "static_gates"},
}


def paired_validation(baseline: list[list[dict]], candidate: list[list[dict]]) -> dict:
    """Average seeds per validation event, then resample entire storm families."""

    def means(reports):
        collected = {}
        for report in reports:
            for row in report:
                key = (
                    row["network"],
                    row["event"],
                    row["family"],
                    row["horizon_minutes"],
                    row["node_group"],
                )
                collected.setdefault(key, []).append(row["rmse_m"])
        return {
            key: fmean(v for v in values if v is not None)
            for key, values in collected.items()
            if any(v is not None for v in values)
        }

    a, b = means(baseline), means(candidate)
    if a.keys() != b.keys():
        raise ValueError("validation comparison has mismatched evaluable events")
    result = {}
    for horizon, kind in sorted({key[3:] for key in a}):
        keys = sorted(key for key in a if key[3:] == (horizon, kind))
        result[f"{horizon}:{kind}"] = cluster_bootstrap(
            [b[key] - a[key] for key in keys], [key[2] for key in keys]
        )
    return result


def load_development(data: Path) -> tuple[dict, dict, dict]:
    """Check all split metadata, then load only explicit train/val arrays and hash them."""
    data = Path(data).resolve()
    manifest, graphs = read_manifest(data)
    labels, identities, paths = {}, set(), set()
    for entry in manifest["events"]:
        identity = (entry["network"], entry["id"])
        if identity in identities or entry.get("split") not in {"train", "val", "test"}:
            raise ValueError("development requires unique events with explicit splits")
        identities.add(identity)
        path = (data / entry["file"]).resolve()
        if not path.is_relative_to(data) or path in paths:
            raise ValueError("event file paths must be unique and inside the dataset root")
        paths.add(path)
        family, split = entry["family"], entry["split"]
        if labels.setdefault(family, split) != split:
            raise ValueError("family crosses split boundaries")
    if set(labels.values()) != {"train", "val", "test"}:
        raise ValueError("all three split labels are required in metadata")
    partitions = {"train": [], "val": []}
    files = ["manifest.json", *[n["graph"] for n in manifest["networks"]]]
    for entry in manifest["events"]:
        if entry["split"] in partitions:
            partitions[entry["split"]].append(read_event(data, entry, graphs))
            files.append(entry["file"])
    hashes = {}
    for name in files:
        path = (data / name).resolve()
        if not path.is_relative_to(data):
            raise ValueError("dataset path escapes root")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return partitions, manifest, hashes


def validation_metrics(model, windows: Windows) -> list[dict]:
    """Event-level physical depth errors; all nodes and each node type separately."""
    sums = {}
    device = "cpu" if model == "persistence" else next(model.parameters()).device
    graphs = {
        event.graph.network_id: windows.norm.graph_tensors(event.graph, device)
        for event in windows.events
    }
    for i in range(len(windows)):
        sample = windows.sample(i)
        event = sample["event"]
        graph = graphs[event.graph.network_id]
        if model == "persistence":
            prediction = np.repeat(sample["x"][-1:, :, 0], len(sample["y"]), axis=0)
        else:
            with torch.no_grad():
                prediction = (
                    model(
                        torch.as_tensor(sample["x"][None], device=device), graph, len(sample["y"])
                    )["depth"][0]
                    .cpu()
                    .numpy()
                )
        error = (prediction - sample["y"]) * windows.norm.depth_std
        for horizon, step in zip(windows.horizons, sample["steps"], strict=True):
            for kind, code in (("all", None), ("drain", 0), ("surface", 1)):
                mask = sample["mask"][step - 1].copy()
                if code is not None:
                    mask &= event.graph.node_type == code
                values = error[step - 1, mask].astype(float)
                if not np.isfinite(values).all():
                    raise ValueError("nonfinite validation prediction")
                key = (event.graph.network_id, event.event_id, event.family_id, horizon, kind)
                moments = sums.setdefault(key, np.zeros(4))
                moments += [
                    len(values),
                    np.square(values).sum(),
                    np.abs(values).sum(),
                    values.sum(),
                ]
    return [
        dict(
            network=n,
            event=e,
            family=f,
            horizon_minutes=h,
            node_group=k,
            count=int(count),
            rmse_m=float(np.sqrt(squares / count)) if count else None,
            mae_m=float(absolute / count) if count else None,
            bias_m=float(signed / count) if count else None,
        )
        for (n, e, f, h, k), (count, squares, absolute, signed) in sorted(sums.items())
    ]


def run_study(
    data: Path,
    reference: Path,
    output: Path,
    seeds: list[int],
    variants: list[str] | None = None,
    device: str = "cpu",
    retrain_reference: bool = False,
) -> dict:
    """Replay frozen reference checkpoints and train five isolated, predeclared variants."""
    data, reference, output = (
        Path(data).resolve(),
        Path(reference).resolve(),
        Path(output).resolve(),
    )
    if output.exists():
        raise FileExistsError(output)
    provenance = json.loads((reference / "provenance.json").read_text(encoding="utf-8"))
    base = Config(**provenance["config"])
    base.validate()
    if device not in {"cpu", "cuda"}:
        raise ValueError("execution device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; refusing silent CPU fallback")
    if device != base.device and not retrain_reference:
        raise ValueError(
            "a device change requires retraining the reference in the same environment"
        )
    if (
        provenance["versions"]["torch"] != importlib.metadata.version("torch")
        and not retrain_reference
    ):
        raise ValueError("a PyTorch version change requires retraining the reference")
    if base.models.count("stgnn") != 1 or base.train_network or base.sensor_dropout:
        raise ValueError("study requires a standard ST-GNN reference without transfer/dropout")
    if base.ablation != "none" or base.depth_balance or base.flow_weight != 1 or base.aux_weights:
        raise ValueError("study requires the original unmodified objective reference")
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(base.seeds):
        raise ValueError("use unique seeds already present in the reference")
    names = list(VARIANTS) if variants is None else variants
    if len(set(names)) != len(names) or not set(names) <= VARIANTS.keys():
        raise ValueError("choose unique variants from the predeclared plan")
    chosen_variants = {name: VARIANTS[name] for name in names}
    parts, manifest, hashes = load_development(data)
    if any(provenance["sha256"].get(k) != v for k, v in hashes.items()):
        raise ValueError("train/validation inputs differ from reference")
    for split, events in parts.items():
        expected = {(e["network"], e["event"], e["family"]) for e in provenance["splits"][split]}
        actual = {(e.graph.network_id, e.event_id, e.family_id) for e in events}
        if expected != actual:
            raise ValueError("train/validation identities differ from reference")
    # Reuse the frozen train-only normalizer, bound to the verified original inputs.
    norm = Normalizer.from_dict(provenance["normalizer"])
    windows = {
        split: Windows(events, norm, base.history_minutes, base.horizons_minutes, base.stride)
        for split, events in parts.items()
    }
    if any(base.horizons_minutes != list(w.horizons) for w in windows.values()):
        raise ValueError("reference horizons must be sorted and unique")
    checkpoint_hashes = {}
    for seed in seeds:
        folder = reference / f"stgnn_seed{seed}"
        for name in ("checkpoint.pt", "report.json"):
            path = folder / name
            checkpoint_hashes[str(path.relative_to(reference))] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        checkpoint = torch.load(folder / "checkpoint.pt", weights_only=True, map_location="cpu")
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        if (
            checkpoint["model"] != "stgnn"
            or checkpoint.get("seed", seed) != seed
            or report["model"] != "stgnn"
            or report["seed"] != seed
            or asdict(Config(**checkpoint["config"])) != asdict(base)
            or checkpoint["normalizer"] != norm.to_dict()
        ):
            raise ValueError("checkpoint model/config/seed metadata differs from reference")
    output.mkdir(parents=True, exist_ok=False)
    plan = dict(
        evaluation_split="val",
        test_event_arrays_opened=False,
        reference=str(reference),
        reference_provenance_sha256=hashlib.sha256(
            (reference / "provenance.json").read_bytes()
        ).hexdigest(),
        config=asdict(base),
        seeds=seeds,
        variants=chosen_variants,
        execution_device=device,
        reference_mode="retrained" if retrain_reference else "replayed",
        accelerator={
            "cuda_runtime": torch.version.cuda,
            "name": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory
            if device == "cuda"
            else None,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        },
        input_sha256=hashes,
        reference_files_sha256=checkpoint_hashes,
        implementation_sha256={
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("development.py", "experiment.py", "models.py", "data.py", "metrics.py")
        },
        environment={
            "python": platform.python_version(),
            "platform": platform.platform(),
            "versions": {
                name: importlib.metadata.version(name)
                for name in ("torch", "torch-geometric", "numpy", "scikit-learn")
            },
        },
        legacy_checkpoint_note="Older checkpoints lack a seed; folder/report identity is checked",
        normalizer=norm.to_dict(),
        synthetic=bool(manifest.get("synthetic", False)),
        criterion="mean event depth RMSE over drainage/surface and horizons; validation only",
        eligibility="all-node and surface macro RMSE must each be <= persistence",
        note="Exploratory development; no independent confirmation or test selection",
    )
    write_json(output / "plan.json", plan)
    baseline = validation_metrics("persistence", windows["val"])
    write_json(output / "persistence_validation.json", baseline)
    scores = {}
    for variant, changes in {"reference": {}, **chosen_variants}.items():
        scores[variant] = []
        for seed in seeds:
            directory = output / f"{variant}_seed{seed}"
            directory.mkdir()
            config = replace(
                base,
                data=str(data),
                output=str(directory),
                models=["stgnn"],
                seeds=[seed],
                device=device,
                **changes,
            )
            seed_everything(seed, config.threads)
            model = Forecaster(
                norm, "stgnn", config.hidden_dim, config.message_layers, config.ablation
            ).to(device)
            print(f"{variant} seed={seed}: starting validation development", flush=True)
            if variant == "reference" and not retrain_reference:
                path = reference / f"stgnn_seed{seed}/checkpoint.pt"
                if (
                    hashlib.sha256(path.read_bytes()).hexdigest()
                    != checkpoint_hashes[str(path.relative_to(reference))]
                ):
                    raise ValueError("reference checkpoint changed after plan was saved")
                checkpoint = torch.load(path, weights_only=True, map_location="cpu")
                if checkpoint["normalizer"] != norm.to_dict():
                    raise ValueError("checkpoint normalizer differs from reference")
                model.load_state_dict(checkpoint["state_dict"])
                model.eval()
            else:
                history = fit_model(
                    model, windows["train"], windows["val"], config, directory, seed
                )
                write_json(directory / "history.json", history)
                torch.save(
                    dict(
                        state_dict=model.state_dict(),
                        config=asdict(config),
                        normalizer=norm.to_dict(),
                        evaluation_split="val",
                    ),
                    directory / "validation_checkpoint.pt",
                )
            metrics = validation_metrics(model, windows["val"])
            write_json(directory / "validation_metrics.json", metrics)
            scores[variant].append(metrics)
            write_json(directory / "config.json", asdict(config))
            print(f"{variant} seed={seed}: completed", flush=True)
    # All configured seeds contribute; do not select a seed or inspect test outcomes.
    table = {}
    baseline_scores = {
        kind: fmean(
            r["rmse_m"] for r in baseline if r["node_group"] == kind and r["rmse_m"] is not None
        )
        for kind in ("all", "drain", "surface")
    }
    for variant, results in scores.items():
        table[variant] = {
            kind: fmean(
                r["rmse_m"]
                for rows in results
                for r in rows
                if r["node_group"] == kind and r["rmse_m"] is not None
            )
            for kind in baseline_scores
        }
        table[variant]["balanced_score_m"] = (
            table[variant]["drain"] + table[variant]["surface"]
        ) / 2
    eligible = [
        v
        for v, row in table.items()
        if all(row[k] <= baseline_scores[k] for k in ("all", "surface"))
    ]
    result = dict(
        evaluation_split="val",
        persistence=baseline_scores,
        variants=table,
        selected=min(eligible, key=lambda v: table[v]["balanced_score_m"]) if eligible else None,
        note="Validation selection only; test arrays were not opened; no independent confirmation",
    )
    comparisons = {
        variant: {
            "vs_persistence": paired_validation([baseline], results),
            "vs_reference": paired_validation(scores["reference"], results),
        }
        for variant, results in scores.items()
    }
    write_json(
        output / "paired_validation.json",
        dict(
            evaluation_split="val",
            difference="candidate minus baseline RMSE (m)",
            note="Exploratory; no multiplicity adjustment; these data are also used for selection",
            comparisons=comparisons,
        ),
    )
    write_json(output / "summary.json", result)
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 19, 43])
    parser.add_argument("--variants", nargs="*", choices=list(VARIANTS))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--retrain-reference", action="store_true")
    args = parser.parse_args(argv)
    print(
        json.dumps(
            run_study(
                args.data,
                args.reference,
                args.output,
                args.seeds,
                args.variants,
                args.device,
                args.retrain_reference,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
