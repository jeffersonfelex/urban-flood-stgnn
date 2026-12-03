"""Fixed causal trend baseline and retrospective validation phase diagnostics."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from urban_flood_stgnn.data import Normalizer, Windows, read_event, read_manifest
from urban_flood_stgnn.experiment import seed_everything, write_json
from urban_flood_stgnn.metrics import cluster_bootstrap
from urban_flood_stgnn.models import Forecaster


def linear_trend(history: np.ndarray, times: np.ndarray, leads: np.ndarray) -> np.ndarray:
    """OLS slope over finite observed history, anchored at last filled depth; metres/minutes.

    history [history, nodes] contains only observations at/before emission. Missing last
    depths are causally filled by the caller. Fewer than two observations gives zero slope.
    No fitted intercept jump and no negative physical depths are allowed.
    """
    valid = np.isfinite(history)
    count = valid.sum(axis=0)
    values = np.where(valid, history, 0.0)
    t = np.asarray(times, dtype=float)[:, None]
    mean_t = (t * valid).sum(axis=0) / np.maximum(count, 1)
    centered = np.where(valid, t - mean_t, 0.0)
    denominator = np.square(centered).sum(axis=0)
    slope = np.divide(
        (centered * values).sum(axis=0),
        denominator,
        out=np.zeros(history.shape[1], dtype=float),
        where=denominator > 0,
    )
    last = np.zeros(history.shape[1], dtype=float)
    for row in history:
        last = np.where(np.isfinite(row), row, last)
    return np.maximum(0.0, last[None] + np.asarray(leads)[:, None] * slope)


def phases(path: np.ndarray, tolerance: float = 0.001) -> np.ndarray:
    """Retrospective node-window labels, including emission and future to this horizon.

    Peak: internal maximum > both endpoints by 1 mm. Otherwise endpoint change
    >1 mm rise, <-1 mm recession, else near-stationary. Any missing value => unknown.
    These future-derived labels must never be predictor inputs or tuning criteria.
    """
    first, last = path[0], path[-1]
    result = np.full(path.shape[1], "near_stationary", dtype="<U16")
    result[last - first > tolerance] = "rise"
    result[last - first < -tolerance] = "recession"
    maximum = np.max(path, axis=0)
    result[(maximum > first + tolerance) & (maximum > last + tolerance)] = "peak"
    result[~np.isfinite(path).all(axis=0)] = "unknown"
    return result


def reduce_errors(sums: dict) -> list[dict]:
    rows = []
    for key, (count, square, absolute, signed) in sorted(sums.items()):
        model, seed, network, event, family, horizon, group, phase = key
        rows.append(
            dict(
                model=model,
                seed=seed,
                network=network,
                event=event,
                family=family,
                horizon_minutes=horizon,
                node_group=group,
                phase=phase,
                count=int(count),
                rmse_m=float(np.sqrt(square / count)),
                mae_m=float(absolute / count),
                bias_m=float(signed / count),
            )
        )
    return rows


def summarize(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Mean seeds within each event, then event macro means and paired family bootstrap."""
    events = defaultdict(list)
    for r in rows:
        key = tuple(
            r[k]
            for k in (
                "model",
                "network",
                "event",
                "family",
                "horizon_minutes",
                "node_group",
                "phase",
            )
        )
        events[key].append(r)
    event_means = {}
    for key, values in events.items():
        if len({r["count"] for r in values}) != 1:
            raise ValueError("seed cohorts differ")
        event_means[key] = {m: fmean(r[m] for r in values) for m in ("rmse_m", "mae_m", "bias_m")}
    groups = defaultdict(list)
    for (model, network, event, family, horizon, group, phase), metrics in event_means.items():
        groups[(model, network, horizon, group, phase)].append((event, family, metrics))
        groups[(model, "ALL", horizon, group, phase)].append((event, family, metrics))
    summary, paired = [], []
    for key, values in sorted(groups.items()):
        model, network, horizon, group, phase = key
        base = dict(
            model=model,
            network=network,
            horizon_minutes=horizon,
            node_group=group,
            phase=phase,
            events=len(values),
            families=len({v[1] for v in values}),
        )
        summary.append(
            {**base, **{m: fmean(v[2][m] for v in values) for m in ("rmse_m", "mae_m", "bias_m")}}
        )
        if model == "persistence":
            continue
        differences, families = [], []
        for event, family, metrics in values:
            matches = [
                v
                for v in groups[("persistence", network, horizon, group, phase)]
                if v[0] == event and v[1] == family
            ]
            # Event IDs may be shared across networks; use identities below instead.
            if network == "ALL":
                continue
            if len(matches) != 1:
                raise ValueError("paired cohort mismatch")
            differences.append(metrics["rmse_m"] - matches[0][2]["rmse_m"])
            families.append(family)
        if network == "ALL":
            for k, metrics in event_means.items():
                if k[0] == model and k[4:] == (horizon, group, phase):
                    baseline = event_means[("persistence", *k[1:])]
                    differences.append(metrics["rmse_m"] - baseline["rmse_m"])
                    families.append(k[3])
        paired.append({**base, **cluster_bootstrap(differences, families)})
    return summary, paired


def run(study: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    plan = json.loads((study / "plan.json").read_text(encoding="utf-8"))
    data = Path(plan["config"]["data"])
    manifest, graphs = read_manifest(data)
    families, paths, identities = {}, set(), set()
    for entry in manifest["events"]:
        identity = (entry["network"], entry["id"])
        path = (data / entry["file"]).resolve()
        split = entry.get("split")
        if (
            identity in identities
            or path in paths
            or not path.is_relative_to(data.resolve())
            or split not in {"train", "val", "test"}
        ):
            raise ValueError("invalid split metadata")
        if families.setdefault(entry["family"], split) != split:
            raise ValueError("family crosses splits")
        identities.add(identity)
        paths.add(path)
    entries = [e for e in manifest["events"] if e["split"] == "val"]
    names = [
        "manifest.json",
        *[n["graph"] for n in manifest["networks"]],
        *[e["file"] for e in entries],
    ]
    hashes = {name: hashlib.sha256((data / name).read_bytes()).hexdigest() for name in names}
    if any(plan["input_sha256"].get(k) != v for k, v in hashes.items()):
        raise ValueError("validation inputs changed")
    events = [read_event(data, e, graphs) for e in entries]
    norm = Normalizer.from_dict(plan["normalizer"])
    config = plan["config"]
    windows = Windows(
        events, norm, config["history_minutes"], config["horizons_minutes"], config["stride"]
    )
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "plan.json",
        dict(
            split="val",
            test_event_arrays_opened=False,
            source_study=str(study.resolve()),
            input_sha256=hashes,
            seeds=plan["seeds"],
            trend="OLS on finite observed 60-minute history; last-value anchored; nonnegative",
            fallback="<2 observations: zero slope; empty history: causal fill / frozen train mean",
            phases="peak: internal maximum > endpoints+1mm; else endpoint delta +/-1mm",
            note="Exploratory; future phases never enter forecasts; no multiplicity correction",
        ),
    )
    seed_everything(7, 6)
    device = "cuda"
    if not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    graph_tensors = {n: norm.graph_tensors(g, device) for n, g in graphs.items()}
    jobs = [("persistence", 0), ("linear_trend", 0)] + [
        (variant, seed) for variant in ("reference", "without_flow") for seed in plan["seeds"]
    ]
    all_rows, checkpoint_hashes = [], {}
    for name, seed in jobs:
        model = None
        if name in {"reference", "without_flow"}:
            folder = study / f"{name}_seed{seed}"
            checkpoint_path = folder / "validation_checkpoint.pt"
            checkpoint_hashes[str(checkpoint_path)] = hashlib.sha256(
                checkpoint_path.read_bytes()
            ).hexdigest()
            checkpoint = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
            if checkpoint["normalizer"] != norm.to_dict():
                raise ValueError("checkpoint normalizer mismatch")
            c = checkpoint["config"]
            model = Forecaster(norm, "stgnn", c["hidden_dim"], c["message_layers"], c["ablation"])
            model.load_state_dict(checkpoint["state_dict"])
            model.to(device).eval()
        sums = defaultdict(lambda: np.zeros(4, dtype=float))
        for i in range(len(windows)):
            sample = windows.sample(i)
            event, issue = sample["event"], sample["issue"]
            depth, _, history, _ = windows.prepared[windows.samples[i][0]]
            last = depth[issue].astype(float)
            dt = float(event.minutes[1] - event.minutes[0])
            if name == "persistence":
                predicted = np.repeat(last[None], max(sample["steps"]), axis=0)
            elif name == "linear_trend":
                raw = event.depth[issue - history + 1 : issue + 1].astype(float).copy()
                predicted = linear_trend(
                    raw, np.arange(history) * dt, np.arange(1, max(sample["steps"]) + 1) * dt
                )
                missing = ~np.isfinite(raw).any(axis=0)
                predicted[:, missing] = np.maximum(0.0, last[missing])
            else:
                with torch.inference_mode():
                    predicted = (
                        model(
                            torch.as_tensor(sample["x"][None], device=device),
                            graph_tensors[event.graph.network_id],
                            len(sample["y"]),
                        )["depth"][0]
                        .cpu()
                        .numpy()
                    )
                predicted = predicted * norm.depth_std + norm.depth_mean
            for horizon, step in zip(windows.horizons, sample["steps"], strict=True):
                truth = event.depth[issue + step]
                error = predicted[step - 1].astype(float) - truth
                phase_labels = phases(event.depth[issue : issue + step + 1])
                for group, code in (("all", None), ("drain", 0), ("surface", 1)):
                    mask = np.isfinite(truth)
                    if code is not None:
                        mask &= event.graph.node_type == code
                    for phase in ("all", "rise", "peak", "recession", "near_stationary", "unknown"):
                        keep = mask if phase == "all" else mask & (phase_labels == phase)
                        values = error[keep]
                        if not len(values):
                            continue
                        if not np.isfinite(values).all():
                            raise ValueError("nonfinite prediction")
                        key = (
                            name,
                            seed,
                            event.graph.network_id,
                            event.event_id,
                            event.family_id,
                            horizon,
                            group,
                            phase,
                        )
                        sums[key] += [
                            len(values),
                            np.square(values).sum(),
                            np.abs(values).sum(),
                            values.sum(),
                        ]
        rows = reduce_errors(sums)
        if model is not None:
            previous = json.loads((folder / "validation_metrics.json").read_text())
            prior = {
                (r["network"], r["event"], r["horizon_minutes"], r["node_group"]): r
                for r in previous
            }
            for r in rows:
                if r["phase"] == "all":
                    expected = prior[
                        (r["network"], r["event"], r["horizon_minutes"], r["node_group"])
                    ]
                    if (
                        r["count"] != expected["count"]
                        or abs(r["rmse_m"] - expected["rmse_m"]) > 1e-6
                    ):
                        raise ValueError("checkpoint replay differs from completed screening")
        all_rows.extend(rows)
        write_json(output / f"{name}_seed{seed}.json", rows)
        print(f"completed {name} seed={seed}; {len(windows)} windows", flush=True)
        del model
        torch.cuda.empty_cache()
    summary, paired = summarize(all_rows)
    for filename, rows in (("event_metrics.csv", all_rows), ("summary.csv", summary)):
        with (output / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_json(output / "paired_validation.json", paired)
    write_json(
        output / "audit.json",
        dict(
            status="completed",
            checkpoint_sha256=checkpoint_hashes,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            validation_events=len(events),
            windows=len(windows),
            replay_tolerance_m=1e-6,
        ),
    )
    lines = [
        "# Causal trend and phase diagnostic",
        "",
        "Public hydraulic simulations, validation only. Exploratory.",
        "Seeds are averaged within events; events receive equal weight. RMSE in cm.",
        "",
        "|Model|Horizon min|All|Drain|Surface|",
        "|---|---:|---:|---:|---:|",
    ]
    for name, _ in jobs:
        if any(line.startswith(f"|{name}|") for line in lines):
            continue
        for h in windows.horizons:
            scores = [
                next(
                    r["rmse_m"]
                    for r in summary
                    if r["model"] == name
                    and r["network"] == "ALL"
                    and r["horizon_minutes"] == h
                    and r["node_group"] == g
                    and r["phase"] == "all"
                )
                for g in ("all", "drain", "surface")
            ]
            lines.append(f"|{name}|{h}|" + "|".join(f"{v * 100:.3f}" for v in scores) + "|")
    lines += [
        "",
        "Definitions: plan.json. Full network/phase breakdown: summary.csv.",
        "Family bootstrap, candidate minus persistence RMSE: paired_validation.json.",
        "Phase event counts differ; comparisons between phases do not use identical cohorts.",
        "Near-stationary describes endpoint change, not the complete trajectory.",
        "No independent test confirmation and no multiple-comparison correction.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.study, args.output)
