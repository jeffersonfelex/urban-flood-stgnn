"""Frozen surface-only Model 03 evaluation; no fitting or target-domain tuning.

Scoring reuses ``external_baselines.score`` unchanged (12 five-minute history samples,
issue every 120 minutes, horizons 15/30/60). That module is not edited because its hash
is part of the completed Model 04 record. The cohort comes from the bound audit.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from statistics import fmean

import numpy as np

from urban_flood_stgnn.external_baselines import rain_shape, score
from urban_flood_stgnn.external_model04 import digest

CODE = (
    "external_baselines_model03.py",
    "external_baselines.py",
    "external_model03.py",
    "external_model04.py",
    "trend_diagnostic.py",
    "data.py",
    "metrics.py",
)
# external_baselines.py exactly as recorded in the completed Model 04 plan.
MODEL04_BASELINES_SHA256 = "9cbf635e73df5472d1872b485bb13c69e8928f55c35841233ffb4b172cfe5869"


def check_inputs(cache: Path, frozen: Path) -> tuple[dict, dict, list[int]]:
    """Refuse anything but the frozen selection and a bound, unblocked surface audit."""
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
    if digest(Path(__file__).with_name("external_baselines.py")) != MODEL04_BASELINES_SHA256:
        raise ValueError("shared scoring code differs from the Model 04 record")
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
    if audit["repeated_forcing_shapes"]:
        raise ValueError("repeated external forcings require a shared-family audit")
    events = [e["event"] for e in audit["events"]]
    names = {f"event_{i:03d}.npz" for i in events}
    if set(binding["cache_sha256"]) != names:
        raise ValueError("bound cohort differs")
    for name in sorted(names):
        if digest(cache / name) != binding["cache_sha256"][name]:
            raise ValueError("cache differs from raw-replayed binding")
    return plan, audit, events


def reference_shapes(reference_data: Path, plan: dict) -> dict:
    """Peak-normalized rainfall shapes of the old cohort; old targets are never opened."""
    manifest_path = reference_data / "manifest.json"
    if digest(manifest_path) != plan["input_sha256"]["manifest.json"]:
        raise ValueError("reference cohort differs")
    shapes: dict = {}
    for e in json.loads(manifest_path.read_text())["events"]:
        with np.load(reference_data / e["file"], allow_pickle=False) as a:
            rain = a["rain"]
        finite_columns = np.flatnonzero(np.isfinite(rain).all(axis=0))
        if not len(finite_columns):
            raise ValueError("reference rainfall has no complete column")
        shapes.setdefault(rain_shape(rain[:, finite_columns[0]]), []).append(
            dict(network=e["network"], event=e["id"], family=e["family"])
        )
    return shapes


def run(cache: Path, reference_data: Path, frozen: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    plan, audit, events = check_inputs(cache, frozen)
    old_shapes = reference_shapes(reference_data, plan)
    paths = {i: cache / f"event_{i:03d}.npz" for i in events}
    matches = []
    for i, path in paths.items():
        with np.load(path, allow_pickle=False) as a:
            shape = rain_shape(a["rain_native"])
        if shape in old_shapes:
            matches.append(dict(event=i, reference=old_shapes[shape]))
    protocol = dict(
        domain="UrbanFloodBench Model 03",
        selected_method="linear_trend",
        comparators=["persistence"],
        scope="surface only; spatial transfer, storm-generation independence unverified",
        historical_test_targets_read=False,
        target_domain_fitting=False,
        events=events,
        unavailable_archives=audit["unavailable_archives"],
        absent_event_ids=audit["absent_event_ids"],
        history_samples=12,
        step_minutes=5,
        stride=24,
        horizons_minutes=[15, 30, 60],
        missing_history_fallback_m=plan["normalizer"]["depth_mean"],
        family_policy="generation families unverified; no family confidence intervals",
        rounded_normalized_shape_matches=matches,
        forcing_shape_rounding_decimals=5,
        environment=dict(python=platform.python_version(), numpy=np.__version__),
        frozen_selection_sha256=digest(frozen),
        audit_sha256=digest(cache / "audit.json"),
        cache_sha256={p.name: digest(p) for p in paths.values()},
        code_sha256={n: digest(Path(__file__).with_name(n)) for n in CODE},
        cache_binding_sha256=digest(cache / "cache_binding.json"),
        aggregation="equal event weights; paired point differences only",
    )
    output.mkdir(parents=True)
    (output / "plan.json").write_text(json.dumps(protocol, indent=2))
    rows, windows = [], 0
    for n, (i, path) in enumerate(paths.items(), 1):
        if digest(path) != protocol["cache_sha256"][path.name]:
            raise ValueError("audited cache changed")
        with np.load(path, allow_pickle=False) as a:
            report, count = score(a["surface"], plan["normalizer"]["depth_mean"])
        rows.extend(dict(r, event=i, family=None) for r in report)
        windows += count
        print(f"evaluated surface event {i} ({n}/{len(paths)}); windows={count}", flush=True)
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
        deltas = [b["rmse_m"] - a["rmse_m"] for a, b in zip(baseline, candidate, strict=True)]
        paired.append(
            dict(
                horizon_minutes=h,
                mean_delta_rmse_m=fmean(deltas),
                events_trend_better=sum(d < 0 for d in deltas),
                events=len(deltas),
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
                events=len(events),
                windows=windows,
                unavailable_archives=audit["unavailable_archives"],
                absent_event_ids=audit["absent_event_ids"],
                dry_events=audit["dry_events"],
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
