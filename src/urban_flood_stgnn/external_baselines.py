"""Frozen surface-only spatial transfer evaluation; no fitting or target-domain tuning."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from statistics import fmean

import numpy as np

from urban_flood_stgnn.data import causal_fill
from urban_flood_stgnn.external_model04 import digest
from urban_flood_stgnn.trend_diagnostic import linear_trend


def rain_shape(rain: np.ndarray) -> tuple[float, ...]:
    """Compare five-minute storm shapes independently of the native rainfall scale."""
    a = np.asarray(rain, dtype=float)
    if a.ndim != 1 or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("forcing series must be finite and nonnegative")
    wet = np.flatnonzero(a > 0)
    if not len(wet):
        return ()
    a = a[wet[0] : wet[-1] + 1]
    return tuple(np.round(a / a.max(), 5))


def score(depth: np.ndarray, fallback: float) -> tuple[list[dict], int]:
    """Same issue grid as Windows: 12 five-minute samples, issue 11, stride 24."""
    filled = causal_fill(depth, fallback)
    horizons = [15, 30, 60]
    sums = {(name, h): np.zeros(4) for name in ("persistence", "linear_trend") for h in horizons}
    issues = list(range(11, len(depth) - 12, 24))
    if not issues:
        raise ValueError("external event too short for the frozen window protocol")
    for issue in issues:
        raw = depth[issue - 11 : issue + 1]
        last = filled[issue]
        trend = linear_trend(raw, np.arange(12) * 5, np.array(horizons))
        trend[:, ~np.isfinite(raw).any(axis=0)] = np.maximum(0, last[~np.isfinite(raw).any(axis=0)])
        for j, horizon in enumerate(horizons):
            truth = depth[issue + horizon // 5]
            mask = np.isfinite(truth)
            for name, prediction in (("persistence", last), ("linear_trend", trend[j])):
                e = prediction[mask].astype(float) - truth[mask]
                if not np.isfinite(e).all():
                    raise ValueError("nonfinite prediction")
                sums[name, horizon] += [len(e), np.square(e).sum(), np.abs(e).sum(), e.sum()]
    rows = []
    for (model, horizon), (count, square, absolute, signed) in sums.items():
        if not count:
            raise ValueError("no finite target cohort")
        rows.append(
            dict(
                model=model,
                horizon_minutes=horizon,
                node_group="surface",
                count=int(count),
                rmse_m=float(np.sqrt(square / count)),
                mae_m=float(absolute / count),
                bias_m=float(signed / count),
            )
        )
    return rows, len(issues)


def run(cache: Path, reference_data: Path, frozen: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    f = json.loads(frozen.read_text())
    plan_path = frozen.with_name("plan.json")
    if (
        f["selected_method"] != "linear_trend"
        or not f["tuning_finished"]
        or digest(plan_path) != f["plan_sha256"]
        or digest(frozen.with_name("summary.json")) != f["summary_sha256"]
    ):
        raise ValueError("selection is not frozen or differs from supported protocol")
    plan = json.loads(plan_path.read_text())
    for name in ("data.py", "trend_diagnostic.py", "metrics.py"):
        if digest(Path(__file__).with_name(name)) != plan["implementation_sha256"][name]:
            raise ValueError("frozen baseline implementation differs")
    audit = json.loads((cache / "audit.json").read_text())
    binding = json.loads((cache / "cache_binding.json").read_text())
    if binding["audit_sha256"] != digest(cache / "audit.json") or binding[
        "inventory_sha256"
    ] != digest(cache / "source_checksums.json"):
        raise ValueError("cache binding differs from completed audit")
    if audit["status"] != "completed" or audit["drain_depth_accepted"]:
        raise ValueError("requires audited surface-only cohort")
    if any(e["surface"]["below_static_base"] for e in audit["events"]):
        raise ValueError("surface reference is blocked")
    paths = [cache / f"event_{i:03d}.npz" for i in range(1, 86)]
    if not all(p.is_file() for p in paths):
        raise ValueError("incomplete frozen 85-event cohort")
    if set(binding["cache_sha256"]) != {p.name for p in paths}:
        raise ValueError("bound cohort differs")
    for path in paths:
        if digest(path) != binding["cache_sha256"][path.name]:
            raise ValueError("cache differs from raw-replayed binding")
    manifest_path = reference_data / "manifest.json"
    if digest(manifest_path) != plan["input_sha256"]["manifest.json"]:
        raise ValueError("reference cohort differs")
    old_manifest = json.loads(manifest_path.read_text())
    old_shapes = {}
    # Only old rainfall is inspected, never old test target arrays.
    for e in old_manifest["events"]:
        with np.load(reference_data / e["file"], allow_pickle=False) as a:
            rain = a["rain"]
            finite_columns = np.flatnonzero(np.isfinite(rain).all(axis=0))
            if not len(finite_columns):
                raise ValueError("reference rainfall has no complete column")
            shape = rain_shape(rain[:, finite_columns[0]])
        old_shapes.setdefault(shape, []).append(
            dict(network=e["network"], event=e["id"], family=e["family"])
        )
    shapes, matches = {}, []
    for i, path in enumerate(paths, 1):
        with np.load(path, allow_pickle=False) as a:
            shape = rain_shape(a["rain_native"])
        if shape in shapes:
            raise ValueError("repeated external forcings require a shared-family audit")
        shapes[shape] = i
        if shape in old_shapes:
            matches.append(dict(event=i, reference=old_shapes[shape]))
    protocol = dict(
        selected_method="linear_trend",
        comparators=["persistence"],
        scope="surface only; spatial transfer, storm-generation independence unverified",
        historical_test_targets_read=False,
        target_domain_fitting=False,
        events=list(range(1, 86)),
        history_samples=12,
        step_minutes=5,
        stride=24,
        horizons_minutes=[15, 30, 60],
        family_policy="generation families unverified; no family confidence intervals",
        rounded_normalized_shape_matches=matches,
        forcing_shape_rounding_decimals=5,
        environment=dict(python=platform.python_version(), numpy=np.__version__),
        frozen_selection_sha256=digest(frozen),
        audit_sha256=digest(cache / "audit.json"),
        cache_sha256={p.name: digest(p) for p in paths},
        code_sha256={
            n: digest(Path(__file__).with_name(n))
            for n in (
                "external_baselines.py",
                "external_model04.py",
                "trend_diagnostic.py",
                "data.py",
                "metrics.py",
            )
        },
        cache_binding_sha256=digest(cache / "cache_binding.json"),
        aggregation="equal event weights; paired point differences only",
    )
    output.mkdir(parents=True)
    (output / "plan.json").write_text(json.dumps(protocol, indent=2))
    rows, windows = [], 0
    for i, path in enumerate(paths, 1):
        if digest(path) != protocol["cache_sha256"][path.name]:
            raise ValueError("audited cache changed")
        with np.load(path, allow_pickle=False) as a:
            report, count = score(a["surface"], plan["normalizer"]["depth_mean"])
        rows.extend(dict(r, event=i, family=None) for r in report)
        windows += count
        print(f"evaluated surface event {i}/85; windows={count}", flush=True)
    summary, paired = [], []
    for h in (15, 30, 60):
        for model in ("persistence", "linear_trend"):
            subset = [r for r in rows if r["model"] == model and r["horizon_minutes"] == h]
            summary.append(
                dict(
                    model=model,
                    horizon_minutes=h,
                    node_group="surface",
                    **{k: fmean(r[k] for r in subset) for k in ("rmse_m", "mae_m", "bias_m")},
                )
            )
        baseline = [r for r in rows if r["model"] == "persistence" and r["horizon_minutes"] == h]
        candidate = [r for r in rows if r["model"] == "linear_trend" and r["horizon_minutes"] == h]
        paired.append(
            dict(
                horizon_minutes=h,
                mean_delta_rmse_m=fmean(
                    b["rmse_m"] - a["rmse_m"] for a, b in zip(baseline, candidate, strict=True)
                ),
                confidence_interval=None,
                reason="generation families unverified",
            )
        )
    for name, content in (
        ("event_metrics.json", rows),
        ("summary.json", summary),
        ("paired.json", paired),
    ):
        (output / name).write_text(json.dumps(content, indent=2, allow_nan=False))
    (output / "status.json").write_text(
        json.dumps(
            dict(
                status="completed",
                events=85,
                windows=windows,
                scope=protocol["scope"],
                accepted_drain_evaluation=False,
                confirmed_storm_independence=False,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("cache", "reference-data", "frozen", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    run(args.cache, args.reference_data, args.frozen, args.output)
