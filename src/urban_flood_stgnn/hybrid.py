"""ST-GNN with XGBoost residual correction, as fixed by docs/hybrid_protocol.md.

Three separate stages, each writing into one output folder:

* ``stage1`` trains one ST-GNN per (seed, family fold) on the other three training folds
  and stores out-of-fold depth predictions. Only training-partition arrays are opened.
* ``stage2`` fits the residual model (hybrid) and the standalone XGBoost on those
  out-of-fold rows, choosing hyperparameters by inner family-fold CV. Training only.
* ``evaluate`` opens the validation arrays once, scores persistence, linear trend, the
  fold-averaged ST-GNN, the standalone XGBoost and the hybrid, and applies the frozen
  eligibility rule. It refuses to run twice.

Depths are metres above the node reference (node minimum elevation / invert), horizons are
minutes after emission and stage-2 rainfall stays in physical SI units (m/s); only the
ST-GNN inputs are normalized. Every input
is known at emission: no future rainfall, no phase labels, no event or family identity.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
import zlib
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from urban_flood_stgnn.data import Event, Normalizer, Windows, read_event, read_manifest
from urban_flood_stgnn.experiment import objective, seed_everything, to_device, write_json
from urban_flood_stgnn.metrics import cluster_bootstrap
from urban_flood_stgnn.models import Forecaster
from urban_flood_stgnn.trend_diagnostic import linear_trend

# "stgnn_fold_mean": mean of the 4 fold models per seed (75 % of train each, fixed 12+3
# epochs, CPU, clipped at 0 m); it is not the selected depth_only checkpoint.
MODELS = ("persistence", "linear_trend", "stgnn_fold_mean", "xgboost", "hybrid")
FOLDS_SHA256 = "a0106e15afd7df73c89094e3438942431162d180af68262543434dbf3f16d729"
GROUPS = (("all", None), ("drain", 0), ("surface", 1))
GRID = [
    dict(max_depth=d, learning_rate=r, n_estimators=n, subsample=0.8)
    for d, r, n in itertools.product((4, 6), (0.05, 0.1), (300, 600))
]


@dataclass
class Settings:
    """Frozen by the approved protocol; tests shrink epochs, grid and node fraction only."""

    seeds: list[int] = field(default_factory=lambda: [7, 19, 43])
    history_minutes: int = 60
    horizons_minutes: list[int] = field(default_factory=lambda: [15, 30, 60])
    stride: int = 24
    hidden_dim: int = 16
    message_layers: int = 1
    batch_size: int = 2
    learning_rate: float = 0.001
    phase1_epochs: int = 12  # without flow loss (ablation "none", flow_weight 0)
    # Teacher forcing reaches 0 at half of this length, as in the 20-epoch reference runs.
    phase1_schedule: int = 20
    phase2_epochs: int = 3  # depth only ("regression_only")
    threads: int = 6
    device: str = "cpu"  # "cuda" only under amendment 3; evaluation always runs on CPU
    node_fraction: float = 0.1  # stage-2 training rows: fixed random nodes per window
    grid: list[dict] = field(default_factory=lambda: [dict(g) for g in GRID])


def digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def window_key(event: Event, issue: int) -> str:
    return f"{event.graph.network_id}|{event.event_id}|{issue}"


def load_partition(data: Path, split: str, events: set[str] | None = None):
    """Open only the arrays of one split (optionally a subset of 'network/id' names)."""
    manifest, graphs = read_manifest(data)
    selected = []
    for entry in manifest["events"]:
        if entry.get("split") != split:
            continue
        if events is not None and f"{entry['network']}/{entry['id']}" not in events:
            continue
        selected.append(read_event(data, entry, graphs))
    return selected


def read_folds(path: Path, data: Path) -> list[set[str]]:
    folds = json.loads(Path(path).read_text(encoding="utf-8"))
    manifest, _ = read_manifest(data)
    train = {
        f"{e['network']}/{e['id']}": e["family"]
        for e in manifest["events"]
        if e.get("split") == "train"
    }
    sets = [set(f["events"]) for f in folds["folds"]]
    if sorted(itertools.chain.from_iterable(sets)) != sorted(train):
        raise ValueError("folds must partition exactly the training events")
    for i, a in enumerate(sets):
        for b in sets[i + 1 :]:
            if {train[e] for e in a} & {train[e] for e in b}:
                raise ValueError("a storm family crosses folds")
    return sets


def train_fixed(
    model, windows, settings: Settings, seed, epochs, regression_only, schedule, teacher_nodes=None
):
    """Fixed epochs, no early stopping and no held-out selection (final weights are kept).

    Mirrors experiment.fit_model's training loop: AdamW (weight decay 0), batch order from
    seed + epoch, teacher forcing 1 - epoch / (schedule / 2) floored at 0, gradient clip 5.
    `schedule` is the epoch budget of the reference run whose decay is reproduced.
    `teacher_nodes` ({network: bool[nodes]}) limits teacher forcing to those nodes.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate, weight_decay=0)
    norm = windows.norm
    model.to(settings.device)
    cache = {
        e.graph.network_id: norm.graph_tensors(e.graph, settings.device) for e in windows.events
    }
    history = []
    for epoch in range(epochs):
        started = time.perf_counter()
        model.train()
        losses = []
        forcing = max(0.0, 1 - epoch / max(1, schedule / 2))
        for batch in windows.batches(settings.batch_size, seed=seed + epoch):
            batch = to_device(batch, settings.device)
            graph = cache[batch["graph"].network_id]
            optimizer.zero_grad()
            teacher_mask = batch["mask"]
            if teacher_nodes is not None:
                network = batch["rows"][0]["event"].graph.network_id
                teacher_mask = teacher_mask & torch.as_tensor(teacher_nodes[network])
            output = model(
                batch["x"],
                graph,
                batch["y"].shape[1],
                teacher=batch["y"],
                teacher_mask=teacher_mask,
                teacher_forcing=forcing,
            )
            loss = objective(
                output, batch, graph, norm, regression_only, False, {}, "mse", flow_weight=0.0
            )
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            losses.append(float(loss.detach()))
        seconds = time.perf_counter() - started
        print(
            f"{time.strftime('%H:%M:%S')} epoch {epoch + 1}/{epochs} "
            f"loss={np.mean(losses):.5f} forcing={forcing:.2f} {seconds:.0f}s",
            flush=True,
        )
        history.append(
            dict(
                epoch=epoch + 1,
                loss=float(np.mean(losses)),
                teacher_forcing=forcing,
                seconds=seconds,
            )
        )
    model.eval()
    return history


def stgnn_depths(model, windows) -> dict[str, np.ndarray]:
    """Physical depths [horizons, nodes] at the horizon steps, keyed by window."""
    norm = windows.norm
    device = next(model.parameters()).device
    cache = {e.graph.network_id: norm.graph_tensors(e.graph, device) for e in windows.events}
    result = {}
    with torch.inference_mode():
        for i in range(len(windows)):
            sample = windows.sample(i)
            event = sample["event"]
            out = (
                model(
                    torch.as_tensor(sample["x"][None], device=device),
                    cache[event.graph.network_id],
                    len(sample["y"]),
                )["depth"][0]
                .cpu()
                .numpy()
            )
            depth = np.maximum(0.0, out * norm.depth_std + norm.depth_mean)
            steps = np.asarray(sample["steps"]) - 1
            result[window_key(event, sample["issue"])] = depth[steps].astype(np.float32)
    return result


def make_windows(events, norm, settings: Settings) -> Windows:
    return Windows(
        events, norm, settings.history_minutes, settings.horizons_minutes, settings.stride
    )


def stage1(data: Path, folds_file: Path, output: Path, settings: Settings) -> None:
    folds = read_folds(folds_file, data)
    root = output / "stage1"
    root.mkdir(parents=True, exist_ok=True)
    train = load_partition(data, "train")
    for seed in settings.seeds:
        for k, held in enumerate(folds):
            name = f"seed{seed}_fold{k}"
            if (root / f"{name}.pt").exists():
                print(f"exists, skipping {name}", flush=True)
                continue
            fit = [e for e in train if f"{e.graph.network_id}/{e.event_id}" not in held]
            out = [e for e in train if f"{e.graph.network_id}/{e.event_id}" in held]
            norm = Normalizer.fit(fit)
            windows = make_windows(fit, norm, settings)
            started = time.perf_counter()
            print(f"{time.strftime('%H:%M:%S')} start {name} on {settings.device}", flush=True)
            seed_everything(seed, settings.threads)
            model = Forecaster(norm, "stgnn", settings.hidden_dim, settings.message_layers, "none")
            seed_everything(seed, settings.threads)
            log1 = train_fixed(
                model,
                windows,
                settings,
                seed,
                settings.phase1_epochs,
                False,
                settings.phase1_schedule,
            )
            state = model.state_dict()
            model = Forecaster(
                norm, "stgnn", settings.hidden_dim, settings.message_layers, "regression_only"
            )
            model.load_state_dict(state)
            seed_everything(seed, settings.threads)
            log2 = train_fixed(
                model, windows, settings, seed, settings.phase2_epochs, True, settings.phase2_epochs
            )
            oof = stgnn_depths(model, make_windows(out, norm, settings))
            np.savez_compressed(root / f"{name}_oof.npz", **oof)
            model.cpu()  # device-independent weights for evaluation on any machine
            write_json(
                root / f"{name}.json",
                dict(
                    seed=seed,
                    fold=k,
                    fit_events=sorted(f"{e.graph.network_id}/{e.event_id}" for e in fit),
                    heldout_events=sorted(f"{e.graph.network_id}/{e.event_id}" for e in out),
                    phase1=log1,
                    phase2=log2,
                    wall_seconds=time.perf_counter() - started,
                    opened_splits=["train"],
                ),
            )
            torch.save(
                dict(state_dict=model.state_dict(), normalizer=norm.to_dict()), root / f"{name}.pt"
            )
            print(f"trained {name} in {time.perf_counter() - started:.0f}s", flush=True)


def ols_slope(history: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Unclipped OLS slope (m/min) of linear_trend; 0 with fewer than two observations."""
    valid = np.isfinite(history)
    count = valid.sum(axis=0)
    values = np.where(valid, history, 0.0)
    t = np.asarray(times, dtype=float)[:, None]
    mean_t = (t * valid).sum(axis=0) / np.maximum(count, 1)
    centered = np.where(valid, t - mean_t, 0.0)
    denominator = np.square(centered).sum(axis=0)
    return np.divide(
        (centered * values).sum(axis=0),
        denominator,
        out=np.zeros(history.shape[1], dtype=float),
        where=denominator > 0,
    )


def base_features(sample, prepared, settings: Settings):
    """Per window: last depth, OLS slope and observed rain, all known at emission.

    Returns last [nodes], slope [nodes] (m/min), trend [horizons, nodes] and rain summary.
    """
    event, issue = sample["event"], sample["issue"]
    filled, rain_filled, history, _ = prepared
    dt = float(event.minutes[1] - event.minutes[0])
    raw = event.depth[issue - history + 1 : issue + 1].astype(float)
    last = filled[issue].astype(float)
    leads = np.asarray(sample["steps"], dtype=float) * dt
    trend = linear_trend(raw, np.arange(history) * dt, leads)
    missing = ~np.isfinite(raw).any(axis=0)
    trend[:, missing] = np.maximum(0.0, last[missing])
    slope = ols_slope(raw, np.arange(history) * dt)
    window_rain = rain_filled[issue - history + 1 : issue + 1].astype(float)
    rain = np.stack([window_rain[-1], window_rain.mean(axis=0)], axis=-1)
    return last, slope, trend, rain


def feature_rows(windows, settings, stage1_depth=None, nodes_for=None):
    """Design matrix rows per (window, horizon, node).

    Columns: [stage-1 depth (hybrid only)], last depth, slope, last rain, mean rain,
    static attributes, node type, horizon minutes. Targets are physical depths.
    """
    xs, ys, last_col, trend_col, events, meta = [], [], [], [], [], []
    for i in range(len(windows)):
        sample = windows.sample(i)
        event, issue = sample["event"], sample["issue"]
        key = window_key(event, issue)
        last, slope, trend, rain = base_features(
            sample, windows.prepared[windows.samples[i][0]], settings
        )
        static = event.graph.static.astype(float)
        ntype = event.graph.node_type.astype(float)
        for h, (minutes, step) in enumerate(zip(windows.horizons, sample["steps"], strict=True)):
            truth = event.depth[issue + step].astype(float)
            nodes = np.arange(len(truth)) if nodes_for is None else nodes_for(key, len(truth))
            columns = [
                last[nodes, None],
                slope[nodes, None],
                rain[nodes],
                static[nodes],
                ntype[nodes, None],
                np.full((len(nodes), 1), float(minutes)),
            ]
            if stage1_depth is not None:
                columns.insert(0, stage1_depth[key][h][nodes, None].astype(float))
            xs.append(np.concatenate(columns, axis=1))
            ys.append(truth[nodes])
            last_col.append(last[nodes])
            trend_col.append(trend[h][nodes])
            events.append(np.full(len(nodes), windows.samples[i][0]))
            meta.append(np.column_stack([np.full(len(nodes), h), nodes]))
    return (
        np.concatenate(xs).astype(np.float32),
        np.concatenate(ys),
        np.concatenate(last_col),
        np.concatenate(trend_col),
        np.concatenate(events),
        np.concatenate(meta),
    )


def node_sampler(seed: int, fraction: float):
    def choose(key: str, count: int):
        rng = np.random.default_rng([seed, zlib.crc32(key.encode())])
        size = max(1, int(round(fraction * count)))
        return np.sort(rng.choice(count, size=size, replace=False))

    return choose


def xgb(params: dict, seed: int, threads: int):
    from xgboost import XGBRegressor

    return XGBRegressor(
        **params,
        random_state=seed,
        n_jobs=threads,
        tree_method="hist",
        objective="reg:squarederror",
    )


def stage2(data: Path, folds_file: Path, output: Path, settings: Settings) -> None:
    """Residual targets: hybrid = truth - stage-1 depth; standalone = truth - last depth."""
    folds = read_folds(folds_file, data)
    root = output / "stage2"
    root.mkdir(parents=True, exist_ok=True)
    train = load_partition(data, "train")
    for seed in settings.seeds:
        oof = {}
        x_parts = {"hybrid": [], "xgboost": []}
        y_parts = {"hybrid": [], "xgboost": []}
        groups = []
        for k, held in enumerate(folds):
            with np.load(output / "stage1" / f"seed{seed}_fold{k}_oof.npz") as arrays:
                oof.update({name: arrays[name] for name in arrays.files})
            out = [e for e in train if f"{e.graph.network_id}/{e.event_id}" in held]
            fit = [e for e in train if f"{e.graph.network_id}/{e.event_id}" not in held]
            windows = make_windows(out, Normalizer.fit(fit), settings)
            sampler = node_sampler(seed, settings.node_fraction)
            x, y, last, _, _, _ = feature_rows(windows, settings, oof, sampler)
            ok = np.isfinite(y)
            x_parts["hybrid"].append(x[ok])
            y_parts["hybrid"].append(y[ok] - x[ok, 0])
            x_parts["xgboost"].append(x[ok, 1:])
            y_parts["xgboost"].append(y[ok] - last[ok])
            groups.append(np.full(int(ok.sum()), k))
        group = np.concatenate(groups)
        report = {}
        for kind in ("hybrid", "xgboost"):
            x, y = np.concatenate(x_parts[kind]), np.concatenate(y_parts[kind])
            scores = []
            for params in settings.grid:
                errors = []
                for k in range(len(folds)):
                    model = xgb(params, seed, settings.threads)
                    model.fit(x[group != k], y[group != k])
                    pred = model.predict(x[group == k])
                    errors.append(float(np.sqrt(np.mean((pred - y[group == k]) ** 2))))
                scores.append(dict(params=params, inner_rmse_m=errors, mean=fmean(errors)))
            best = min(scores, key=lambda s: s["mean"])
            model = xgb(best["params"], seed, settings.threads)
            model.fit(x, y)
            model.save_model(root / f"{kind}_seed{seed}.json")
            report[kind] = dict(rows=len(y), chosen=best["params"], grid=scores)
            print(f"stage2 {kind} seed={seed}: {best['params']}", flush=True)
        write_json(root / f"seed{seed}.json", dict(report, opened_splits=["train"]))


def load_xgb(path: Path):
    from xgboost import XGBRegressor

    model = XGBRegressor()
    model.load_model(path)
    return model


def evaluate(data: Path, folds_file: Path, output: Path, settings: Settings) -> dict:
    """Open validation arrays once; score all comparators; apply the eligibility rule."""
    target = output / "evaluation"
    if target.exists():
        raise FileExistsError("validation was already consulted for this run")
    folds = read_folds(folds_file, data)
    artifacts = [
        output / "stage1" / f"seed{seed}_fold{k}.pt"
        for seed in settings.seeds
        for k in range(len(folds))
    ] + [
        output / "stage2" / f"{kind}_seed{seed}.json"
        for seed in settings.seeds
        for kind in ("hybrid", "xgboost")
    ]
    missing = [str(a) for a in artifacts if not a.is_file()]
    if missing:
        raise FileNotFoundError(f"finish stage1/stage2 first; missing: {missing}")
    # Record the exact artifacts before any validation array is opened.
    target.mkdir(parents=True)
    write_json(
        target / "started.json",
        dict(
            opened_splits=["train", "val"],
            time=time.time(),
            artifacts_sha256={str(a.relative_to(output)): digest(a) for a in artifacts},
            note="A second evaluation of these artifacts, in any folder, is a protocol deviation.",
        ),
    )
    train = load_partition(data, "train")
    full_norm = Normalizer.fit(train)
    del train
    val = load_partition(data, "val")
    base = make_windows(val, full_norm, settings)
    sums = defaultdict(lambda: np.zeros(7))  # count, sq, abs, signed, hits, misses, false
    for seed in settings.seeds:
        # Stage 1: mean of the four fold models (each with its own normalizer).
        per_fold = []
        for k in range(len(folds)):
            saved = torch.load(output / "stage1" / f"seed{seed}_fold{k}.pt", weights_only=True)
            norm = Normalizer.from_dict(saved["normalizer"])
            model = Forecaster(
                norm, "stgnn", settings.hidden_dim, settings.message_layers, "regression_only"
            )
            model.load_state_dict(saved["state_dict"])
            model.eval()
            per_fold.append(stgnn_depths(model, make_windows(val, norm, settings)))
        stage = {key: np.mean([p[key] for p in per_fold], axis=0) for key in per_fold[0]}
        x, y, last, trend, event_index, meta = feature_rows(base, settings, stage)
        hybrid = load_xgb(output / "stage2" / f"hybrid_seed{seed}.json")
        alone = load_xgb(output / "stage2" / f"xgboost_seed{seed}.json")
        predictions = {
            "stgnn_fold_mean": x[:, 0],
            "hybrid": np.maximum(0.0, x[:, 0] + hybrid.predict(x)),
            "xgboost": np.maximum(0.0, last + alone.predict(x[:, 1:])),
        }
        fixed = {"persistence": last, "linear_trend": trend}
        accumulate(sums, predictions, seed, y, event_index, meta, base)
        if seed == settings.seeds[0]:
            accumulate(sums, fixed, 0, y, event_index, meta, base)
    rows = reduce(sums)
    decision = decide(rows, settings)
    write_json(target / "event_metrics.json", rows)
    write_json(target / "decision.json", decision)
    return decision


def accumulate(sums, predictions, seed, truth, event_index, meta, windows):
    """Add error sums per (model, seed, event, horizon, node group); also CSI counts."""
    ok = np.isfinite(truth)
    for name, predicted in predictions.items():
        if not np.isfinite(predicted[ok]).all():
            raise ValueError(f"nonfinite {name} prediction")
    for index in np.unique(event_index):
        event = windows.events[int(index)]
        threshold = event.graph.flood_threshold
        node_type = event.graph.node_type
        for h, minutes in enumerate(windows.horizons):
            rows = (event_index == index) & (meta[:, 0] == h) & ok
            nodes = meta[rows, 1]
            for group, code in GROUPS:
                keep = np.ones(len(nodes), bool) if code is None else node_type[nodes] == code
                if not keep.any():
                    continue
                t = truth[rows][keep]
                wet = t > threshold[nodes][keep]
                for name, predicted in predictions.items():
                    p = predicted[rows][keep]
                    e = p - t
                    alarm = p > threshold[nodes][keep]
                    key = (name, seed, event.graph.network_id, event.event_id, event.family_id)
                    sums[(*key, minutes, group)] += [
                        len(e),
                        np.square(e).sum(),
                        np.abs(e).sum(),
                        e.sum(),
                        (alarm & wet).sum(),
                        (~alarm & wet).sum(),
                        (alarm & ~wet).sum(),
                    ]


def reduce(sums) -> list[dict]:
    rows = []
    for key, v in sorted(sums.items()):
        model, seed, network, event, family, minutes, group = key
        count, square, absolute, signed, hits, misses, false = v
        denominator = hits + misses + false
        rows.append(
            dict(
                model=model,
                seed=int(seed),
                network=network,
                event=event,
                family=family,
                horizon_minutes=int(minutes),
                node_group=group,
                count=int(count),
                rmse_m=float(np.sqrt(square / count)),
                mae_m=float(absolute / count),
                bias_m=float(signed / count),
                csi=None if denominator == 0 else float(hits / denominator),
            )
        )
    return rows


def decide(rows: list[dict], settings: Settings) -> dict:
    """Seed mean within each event, then event macro means; paired family bootstrap."""
    per_event = defaultdict(list)
    for r in rows:
        key = (
            r["model"],
            r["network"],
            r["event"],
            r["family"],
            r["horizon_minutes"],
            r["node_group"],
        )
        per_event[key].append(r["rmse_m"])
    mean = {k: fmean(v) for k, v in per_event.items()}
    horizons = sorted({r["horizon_minutes"] for r in rows})
    identities = sorted({(k[1], k[2], k[3]) for k in mean})

    def macro(model, group):
        return fmean(
            fmean(mean[(model, *ident, h, group)] for ident in identities) for h in horizons
        )

    overall = {m: {g: macro(m, g) for g in ("all", "surface")} for m in MODELS}

    def paired(candidate, comparator):
        result = {}
        for h in horizons:
            diffs = [
                mean[(candidate, *i, h, "all")] - mean[(comparator, *i, h, "all")]
                for i in identities
            ]
            result[str(h)] = cluster_bootstrap(diffs, [i[2] for i in identities])
        below = sum(1 for v in result.values() if v["ci95"] is not None and v["ci95"][1] < 0)
        return result, below

    def check(candidate, comparators, interval_against):
        point = all(
            overall[candidate][g] < overall[c][g] for c in comparators for g in ("all", "surface")
        )
        intervals = {c: paired(candidate, c) for c in interval_against}
        ok = point and all(below >= 2 for _, below in intervals.values())
        return (
            ok,
            point,
            {c: dict(by_horizon=r, horizons_below_zero=b) for c, (r, b) in intervals.items()},
        )

    hybrid_ok, hybrid_point, hybrid_intervals = check(
        "hybrid", ("persistence", "linear_trend", "xgboost"), ("linear_trend", "xgboost")
    )
    alone_ok, alone_point, alone_intervals = check(
        "xgboost", ("persistence", "linear_trend"), ("linear_trend",)
    )
    # Descriptive only (not part of the rule): what stage 2 adds to the fold-mean ST-GNN.
    stage2_gain, _ = paired("hybrid", "stgnn_fold_mean")
    return dict(
        protocol="docs/hybrid_protocol.md",
        seeds=settings.seeds,
        events=len(identities),
        families=len({i[2] for i in identities}),
        macro_rmse_m=overall,
        hybrid=dict(eligible=hybrid_ok, point_condition=hybrid_point, intervals=hybrid_intervals),
        xgboost_alone=dict(
            meets_conditions_1_2=alone_ok, point_condition=alone_point, intervals=alone_intervals
        ),
        descriptive_hybrid_minus_stgnn_fold_mean=stage2_gain,
        caveats=[
            "stgnn_fold_mean averages 4 fold models trained on 75 % of train each; stage 2 "
            "was fit on single out-of-fold models, so its input at validation is smoother.",
            "ST-GNN, hybrid and standalone XGBoost depths are clipped at 0 m.",
        ],
        note=(
            "Development decision on a validation set already used to pick depth_only; "
            "not evidence of a gain. Families follow the unverified event-number rule."
        ),
    )


def write_plan(data: Path, folds_file: Path, output: Path, settings: Settings, stage: str):
    output.mkdir(parents=True, exist_ok=True)
    plan = dict(
        stage=stage,
        settings=asdict(settings),
        folds_sha256=digest(folds_file),
        implementation_sha256=digest(Path(__file__)),
        data=str(data.resolve()),
        manifest_sha256=digest(data / "manifest.json"),
        torch=torch.__version__,
    )
    path = output / "plan.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        for key in ("settings", "folds_sha256", "manifest_sha256", "implementation_sha256"):
            if previous[key] != plan[key]:
                raise ValueError(f"run differs from its plan: {key}")
    else:
        write_json(path, plan)
    write_json(output / f"plan_{stage}.json", plan)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("stage", choices=("stage1", "stage2", "evaluate"))
    parser.add_argument("data", type=Path)
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--catalog", type=Path, default=Path("configs/storage/ufb_all.json"))
    args = parser.parse_args(argv)
    if digest(args.folds) != FOLDS_SHA256:
        raise ValueError("folds file differs from the approved folds.json")
    from urban_flood_stgnn.drive_storage import read_catalog, verify

    verify(args.data, read_catalog(args.catalog))  # pinned ufb_all bytes, before any stage
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no silent CPU fallback")
    # Pass the same --device to every stage (plan.json pins settings); only stage-1 training
    # uses it, inference in evaluate stays on CPU.
    settings = Settings(threads=args.threads, device=args.device)
    write_plan(args.data, args.folds, args.output, settings, args.stage)
    if args.stage == "stage1":
        stage1(args.data, args.folds, args.output, settings)
    elif args.stage == "stage2":
        stage2(args.data, args.folds, args.output, settings)
    else:
        print(json.dumps(evaluate(args.data, args.folds, args.output, settings), indent=2))


if __name__ == "__main__":
    main()
