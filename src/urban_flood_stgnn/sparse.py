"""Forecasting where there is no sensor (docs/sparse_sensing_protocol.md).

Every method reads the same masked window: hidden nodes carry the node climatology and an
"unobserved" flag, so no method can see their history. Only the training split is opened.
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from urban_flood_stgnn.data import RELATIONS, Event, Graph, Normalizer, Windows, read_manifest
from urban_flood_stgnn.experiment import seed_everything, write_json
from urban_flood_stgnn.hybrid import (
    FOLDS_SHA256,
    GRID,
    Settings,
    accumulate,
    digest,
    load_partition,
    load_xgb,
    node_sampler,
    ols_slope,
    read_folds,
    reduce,
    stgnn_depths,
    train_fixed,
    window_key,
    xgb,
)
from urban_flood_stgnn.metrics import cluster_bootstrap
from urban_flood_stgnn.models import Forecaster
from urban_flood_stgnn.trend_diagnostic import linear_trend

COVERAGES = (1.0, 0.10, 0.01)
NEURAL = {"stgnn": ("stgnn", "none"), "gru": ("gru", "none")}
NEURAL["stgnn_no_coupling"] = ("stgnn", "no_coupling")  # extra 1
COMPARATORS = ("climatology", "idw_persistence", "idw_trend", "xgboost_sensors", "gru")
IDW_SENSORS, XGB_SENSORS = 8, 4


def settings_for(threads: int = 6) -> Settings:
    """Previous study's training settings with the protocol's three message layers."""
    return Settings(message_layers=3, threads=threads)


# Graph, sensors and climatology -------------------------------------------------------


def both_ways(graph: Graph) -> Graph:
    """Add the reverse of every surface edge, with the slope sign flipped."""
    surface = graph.edge_type == RELATIONS.index("surface")
    attr = graph.edge_attr[surface].copy()
    attr[:, 1] = -attr[:, 1]
    return replace(
        graph,
        edge_index=np.concatenate([graph.edge_index, graph.edge_index[::-1, surface]], axis=1),
        edge_type=np.concatenate([graph.edge_type, graph.edge_type[surface]]),
        edge_attr=np.concatenate([graph.edge_attr, attr]),
    )


def load_train(data: Path) -> list[Event]:
    """Training events only, on the two-way graph; added edges have no flow observations."""
    events = load_partition(data, "train")
    graphs = {}
    for event in events:
        name = event.graph.network_id
        if name not in graphs:
            graphs[name] = both_ways(event.graph)
        extra = len(graphs[name].edge_type) - len(event.graph.edge_type)
        pad = np.full((len(event.minutes), extra), np.nan, dtype=event.flow.dtype)
        event.flow = np.concatenate([event.flow, pad], axis=1)
        if event.velocity is not None:
            event.velocity = np.concatenate([event.velocity, pad], axis=1)
        event.graph = graphs[name]
    return events


def sensor_mask(node_type: np.ndarray, coverage: float, seed: int) -> np.ndarray:
    """True at monitored nodes; per node type, at least one, and nested across coverages."""
    seen = np.zeros(len(node_type), dtype=bool)
    for kind in (0, 1):
        ids = np.flatnonzero(node_type == kind)
        if len(ids):
            order = np.random.default_rng([seed, kind, len(node_type)]).permutation(ids)
            seen[order[: max(1, int(round(coverage * len(ids))))]] = True
    return seen


def climatology(events: list[Event]) -> dict[str, np.ndarray]:
    """Mean depth of each node over the given (training) events."""
    total, count = {}, {}
    for event in events:
        name = event.graph.network_id
        valid = np.isfinite(event.depth)
        total[name] = total.get(name, 0) + np.where(valid, event.depth, 0).sum(axis=0)
        count[name] = count.get(name, 0) + valid.sum(axis=0)
    return {name: total[name] / np.maximum(count[name], 1) for name in total}


class SparseNormalizer(Normalizer):
    """Normalizer whose graph tensors also carry the node climatology as a static column."""

    @classmethod
    def fit_sparse(cls, train: list[Event]) -> SparseNormalizer:
        norm = cls(**vars(Normalizer.fit(train)))
        norm.climate = climatology(train)
        return norm

    def graph_tensors(self, graph: Graph, device: str = "cpu") -> dict[str, torch.Tensor]:
        tensors = super().graph_tensors(graph, device)
        scaled = (self.climate[graph.network_id] - self.depth_mean) / self.depth_std
        column = torch.as_tensor(scaled[:, None], dtype=torch.float32, device=device)
        tensors["static"] = torch.cat([tensors["static"], column], dim=-1)
        return tensors


class SparseWindows(Windows):
    """Windows whose inputs hide unmonitored history; targets keep the simulated truth."""

    def __init__(self, events, normalizer, sensors: dict[str, np.ndarray], settings: Settings):
        super().__init__(
            events,
            normalizer,
            settings.history_minutes,
            settings.horizons_minutes,
            settings.stride,
        )
        self.sensors = sensors

    def sample(self, index: int) -> dict:
        sample = super().sample(index)
        name = sample["event"].graph.network_id
        hidden = ~self.sensors[name]
        climate = (self.norm.climate[name] - self.norm.depth_mean) / self.norm.depth_std
        x = sample["x"].copy()
        x[:, hidden, 0] = climate[hidden]
        x[:, hidden, 2] = 0
        sample["x"] = x
        return sample


def sensors_for(events: list[Event], coverage: float, seed: int) -> dict[str, np.ndarray]:
    graphs = {e.graph.network_id: e.graph for e in events}
    return {name: sensor_mask(g.node_type, coverage, seed) for name, g in graphs.items()}


# Non-graph-network comparators --------------------------------------------------------


def neighbors(graph: Graph, sensor_ids: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Nearest k sensors of every node by undirected path length (m): positions, distances."""
    n = len(graph.node_ids)
    lengths = np.nan_to_num(graph.edge_attr[:, 0], nan=0.0)
    best: dict[tuple[int, int], float] = {}
    for a, b, length in zip(*graph.edge_index.tolist(), lengths.tolist(), strict=True):
        key = (min(a, b), max(a, b))
        best[key] = min(length, best.get(key, np.inf))
    rows, cols = np.array(list(best), dtype=int).T
    # Stored zeros are kept as edges by csgraph; a tiny weight makes that explicit.
    weights = np.maximum(np.array(list(best.values())), 1e-6)
    adjacency = coo_matrix((weights, (rows, cols)), shape=(n, n)).tocsr()
    distance = dijkstra(adjacency, directed=False, indices=sensor_ids)
    order = np.argsort(distance, axis=0, kind="stable")[:k]
    return order, np.take_along_axis(distance, order, axis=0)


def interpolate(values, sensor_ids, near, distance) -> np.ndarray:
    """Inverse-distance mean of sensor anomalies; monitored nodes keep their own value."""
    weight = np.where(np.isfinite(distance), 1.0 / np.maximum(distance, 1.0), 0.0)
    total = weight.sum(axis=0)
    result = (values[near] * weight).sum(axis=0) / np.where(total > 0, total, 1.0)
    result[sensor_ids] = values
    return result


def observed(sample, windows: SparseWindows):
    """Physical history read from the masked input only: depth, anomaly, rain, lead times."""
    norm, event = windows.norm, sample["event"]
    name = event.graph.network_id
    depth = sample["x"][:, :, 0].astype(float) * norm.depth_std + norm.depth_mean
    depth = np.where(windows.sensors[name], depth, norm.climate[name])
    rain = sample["x"][:, :, 1].astype(float) * norm.rain_std + norm.rain_mean
    dt = float(event.minutes[1] - event.minutes[0])
    times = np.arange(len(depth)) * dt
    leads = np.asarray(sample["steps"], dtype=float) * dt
    return depth, depth - norm.climate[name], rain, times, leads


def interpolation_forecasts(sample, windows, near_cache) -> dict[str, np.ndarray]:
    """Climatology and the two interpolation baselines, each [horizons, nodes] in metres."""
    name = sample["event"].graph.network_id
    climate = windows.norm.climate[name]
    ids = np.flatnonzero(windows.sensors[name])
    near, distance = near_cache[name]
    depth, anomaly, _, times, leads = observed(sample, windows)
    trend = linear_trend(depth, times, leads)

    def spread(values):
        return np.maximum(0.0, climate + interpolate(values, ids, near, distance))

    persisted = spread(anomaly[-1, ids])
    return {
        "climatology": np.tile(climate, (len(leads), 1)),
        "idw_persistence": np.tile(persisted, (len(leads), 1)),
        "idw_trend": np.stack([spread(row[ids] - climate[ids]) for row in trend]),
    }


def build_near(windows: SparseWindows, k: int) -> dict:
    graphs = {e.graph.network_id: e.graph for e in windows.events}
    return {
        name: neighbors(graph, np.flatnonzero(windows.sensors[name]), k)
        for name, graph in graphs.items()
    }


def sensor_features(sample, windows, near_cache) -> np.ndarray:
    """XGBoost inputs [horizons, nodes, columns] built from the nearest sensors."""
    graph = sample["event"].graph
    name, n = graph.network_id, len(graph.node_ids)
    ids = np.flatnonzero(windows.sensors[name])
    near, distance = near_cache[name]
    _, anomaly, rain, times, leads = observed(sample, windows)
    slope = ols_slope(anomaly, times)
    columns = []
    for j in range(XGB_SENSORS):
        if j < len(near):
            reach = np.isfinite(distance[j])
            node = ids[near[j]]
            columns += [
                np.where(reach, anomaly[-1, node], np.nan),
                np.where(reach, slope[node], np.nan),
                np.where(reach, distance[j], np.nan),
            ]
        else:
            columns += [np.full(n, np.nan)] * 3
    columns += [rain[-1], rain.mean(axis=0), *graph.static.T, graph.node_type]
    columns.append(windows.norm.climate[name])
    base = np.stack(columns, axis=1).astype(np.float32)
    return np.stack([np.column_stack([base, np.full(n, m, np.float32)]) for m in windows.horizons])


def training_rows(windows: SparseWindows, seed: int, fraction: float):
    """Rows of a fixed node sample among hidden nodes; target = depth - climatology."""
    near = build_near(windows, XGB_SENSORS)
    choose = node_sampler(seed, fraction)
    xs, ys = [], []
    for i in range(len(windows)):
        sample = windows.sample(i)
        event, issue = sample["event"], sample["issue"]
        name = event.graph.network_id
        hidden = np.flatnonzero(~windows.sensors[name])
        if not len(hidden):
            hidden = np.arange(len(windows.sensors[name]))
        nodes = hidden[choose(window_key(event, issue), len(hidden))]
        features = sensor_features(sample, windows, near)
        for h, step in enumerate(sample["steps"]):
            target = event.depth[issue + step, nodes] - windows.norm.climate[name][nodes]
            keep = np.isfinite(target)
            xs.append(features[h, nodes][keep])
            ys.append(target[keep])
    return np.concatenate(xs), np.concatenate(ys)


# Stages -------------------------------------------------------------------------------


def split_fold(train, held):
    fit = [e for e in train if f"{e.graph.network_id}/{e.event_id}" not in held]
    out = [e for e in train if f"{e.graph.network_id}/{e.event_id}" in held]
    return fit, out


def folder(output: Path, coverage: float) -> Path:
    path = output / f"coverage_{round(coverage * 100)}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_model(norm, name: str, settings: Settings) -> Forecaster:
    kind, ablation = NEURAL[name]
    return Forecaster(
        norm, kind, settings.hidden_dim, settings.message_layers, ablation, extra_static=1
    )


def train_neural(train, folds, output, settings, coverage, models=("stgnn", "gru")):
    root = folder(output, coverage)
    for seed in settings.seeds:
        sensors = sensors_for(train, coverage, seed)
        for k, held in enumerate(folds):
            fit, _ = split_fold(train, held)
            norm = SparseNormalizer.fit_sparse(fit)
            windows = SparseWindows(fit, norm, sensors, settings)
            for name in models:
                stem = root / f"{name}_seed{seed}_fold{k}"
                if stem.with_suffix(".pt").exists():
                    print(f"exists, skipping {stem.name}", flush=True)
                    continue
                started = time.perf_counter()
                seed_everything(seed, settings.threads)
                model = build_model(norm, name, settings)
                log1 = train_fixed(
                    model,
                    windows,
                    settings,
                    seed,
                    settings.phase1_epochs,
                    False,
                    settings.phase1_schedule,
                    windows.sensors,
                )
                seed_everything(seed, settings.threads)
                log2 = train_fixed(
                    model,
                    windows,
                    settings,
                    seed,
                    settings.phase2_epochs,
                    True,
                    settings.phase2_epochs,
                    windows.sensors,
                )
                write_json(
                    stem.with_suffix(".json"),
                    dict(
                        phase1=log1,
                        phase2=log2,
                        wall_seconds=time.perf_counter() - started,
                        fit_events=len(fit),
                        opened_splits=["train"],
                    ),
                )
                torch.save(model.state_dict(), stem.with_suffix(".pt"))
                print(f"trained {stem.name} in {time.perf_counter() - started:.0f}s", flush=True)


def train_xgboost(train, folds, output, settings, coverage):
    """Per held-out fold; the grid is chosen by leaving one of the other folds out."""
    root = folder(output, coverage)
    for seed in settings.seeds:
        sensors = sensors_for(train, coverage, seed)
        for k, held in enumerate(folds):
            path = root / f"xgboost_sensors_seed{seed}_fold{k}.json"
            if path.exists():
                print(f"exists, skipping {path.name}", flush=True)
                continue
            fit, _ = split_fold(train, held)
            norm = SparseNormalizer.fit_sparse(fit)
            parts = []
            for j, other in enumerate(folds):
                if j != k:
                    events = split_fold(train, other)[1]
                    windows = SparseWindows(events, norm, sensors, settings)
                    parts.append(training_rows(windows, seed, settings.node_fraction))
            scores = []
            for params in settings.grid:
                errors = []
                for j in range(len(parts)):
                    x = np.concatenate([p[0] for i, p in enumerate(parts) if i != j])
                    y = np.concatenate([p[1] for i, p in enumerate(parts) if i != j])
                    model = xgb(params, seed, settings.threads)
                    model.fit(x, y)
                    error = model.predict(parts[j][0]) - parts[j][1]
                    errors.append(float(np.sqrt(np.mean(error**2))))
                scores.append(dict(params=params, inner_rmse_m=errors, mean=fmean(errors)))
            best = min(scores, key=lambda s: s["mean"])
            model = xgb(best["params"], seed, settings.threads)
            model.fit(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))
            write_json(root / f"xgboost_grid_seed{seed}_fold{k}.json", dict(grid=scores))
            model.save_model(path)
            print(f"trained {path.name}: {best['params']}", flush=True)


def score_fold(sums, train, held, output, settings, coverage, seed, k, models):
    """Forecast one held-out fold with the models fit on the other folds."""
    root = folder(output, coverage)
    fit, out = split_fold(train, held)
    norm = SparseNormalizer.fit_sparse(fit)
    windows = SparseWindows(out, norm, sensors_for(train, coverage, seed), settings)
    depths = {}
    for name in models:
        model = build_model(norm, name, settings)
        saved = root / f"{name}_seed{seed}_fold{k}.pt"
        model.load_state_dict(torch.load(saved, weights_only=True))
        model.eval()
        depths[name] = stgnn_depths(model, windows)
    booster = load_xgb(root / f"xgboost_sensors_seed{seed}_fold{k}.json")
    near_idw, near_xgb = build_near(windows, IDW_SENSORS), build_near(windows, XGB_SENSORS)
    for i in range(len(windows)):
        sample = windows.sample(i)
        event, issue = sample["event"], sample["issue"]
        name = event.graph.network_id
        predictions = interpolation_forecasts(sample, windows, near_idw)
        features = sensor_features(sample, windows, near_xgb)
        residual = booster.predict(features.reshape(-1, features.shape[-1]))
        predictions["xgboost_sensors"] = np.maximum(
            0.0, windows.norm.climate[name] + residual.reshape(features.shape[:2])
        )
        for model_name, stored in depths.items():
            predictions[model_name] = stored[window_key(event, issue)]
        hidden = np.flatnonzero(~windows.sensors[name])
        nodes = hidden if len(hidden) else np.arange(len(windows.sensors[name]))
        horizons = len(sample["steps"])
        truth = np.concatenate([event.depth[issue + s, nodes] for s in sample["steps"]])
        meta = np.column_stack(
            [np.repeat(np.arange(horizons), len(nodes)), np.tile(nodes, horizons)]
        )
        accumulate(
            sums,
            {m: p[:, nodes].reshape(-1) for m, p in predictions.items()},
            seed,
            truth.astype(float),
            np.full(len(truth), windows.samples[i][0]),
            meta,
            windows,
        )


def decide(rows: list[dict], margin: float = 0.05) -> dict:
    """The protocol's rule on 10 % coverage rows; horizons must pass against every comparator."""
    per_event = defaultdict(list)
    for r in rows:
        event = (r["network"], r["event"], r["family"])
        per_event[r["model"], event, r["horizon_minutes"], r["node_group"]].append(r["rmse_m"])
    mean = {key: fmean(values) for key, values in per_event.items()}
    horizons = sorted({r["horizon_minutes"] for r in rows})

    def events_of(group):
        return sorted({key[1] for key in mean if key[3] == group})

    def macro(model, horizon, group):
        return fmean(mean[model, e, horizon, group] for e in events_of(group))

    passing, detail = set(horizons), {}
    for other in COMPARATORS:
        detail[other] = {}
        for h in horizons:
            events = events_of("all")
            diffs = [mean["stgnn", e, h, "all"] - mean[other, e, h, "all"] for e in events]
            interval = cluster_bootstrap(diffs, [e[2] for e in events])
            relative = 1 - macro("stgnn", h, "all") / macro(other, h, "all")
            upper = interval["ci95"]
            ok = relative >= margin and upper is not None and upper[1] < 0
            if not ok:
                passing.discard(h)
            detail[other][str(h)] = dict(relative_gain=relative, difference=interval, passes=ok)
    surface = {
        m: {str(h): macro(m, h, "surface") for h in horizons} for m in ("stgnn", *COMPARATORS)
    }
    for h in horizons:
        if not all(surface["stgnn"][str(h)] < surface[m][str(h)] for m in COMPARATORS):
            passing.discard(h)
    return dict(
        graph_helps=len(passing) >= 2,
        passing_horizons=sorted(passing),
        surface_rmse_m=surface,
        comparisons=detail,
        note="Exploratory, training events only; storm families follow an unverified rule.",
    )


def evaluate(train, folds, output, settings, coverage) -> list[dict]:
    root = folder(output, coverage)
    models = [m for m in NEURAL if (root / f"{m}_seed{settings.seeds[0]}_fold0.pt").exists()]
    # The declared budget cut may drop gru outside 10 %; the decision always needs it.
    required = {"stgnn", "gru"} if coverage == 0.10 else {"stgnn"}
    if not required <= set(models):
        raise FileNotFoundError(f"train {sorted(required)} first")
    main_run = not (root / "evaluation").exists()
    if not main_run and "stgnn_no_coupling" not in models:
        raise FileExistsError("this coverage was already scored in this run")
    target = root / ("evaluation" if main_run else "evaluation_extra")
    if target.exists():
        raise FileExistsError("the extra models were already scored in this run")
    artifacts = [
        root / f"{m}_seed{seed}_fold{k}.pt"
        for m in models
        for seed in settings.seeds
        for k in range(len(folds))
    ] + [
        root / f"xgboost_sensors_seed{seed}_fold{k}.json"
        for seed in settings.seeds
        for k in range(len(folds))
    ]
    missing = [a.name for a in artifacts if not a.is_file()]
    if missing:
        raise FileNotFoundError(f"finish training first; missing: {missing}")
    target.mkdir()
    write_json(
        target / "started.json",
        dict(
            time=time.time(),
            artifacts_sha256={a.name: digest(a) for a in artifacts},
            code_sha256=code_hashes(),
        ),
    )
    sums = defaultdict(lambda: np.zeros(7))
    for seed in settings.seeds:
        for k, held in enumerate(folds):
            score_fold(sums, train, held, output, settings, coverage, seed, k, models)
            print(f"scored coverage={coverage} seed={seed} fold={k}", flush=True)
    rows = reduce(sums)
    write_json(target / "event_metrics.json", rows)
    if coverage == 0.10 and main_run:
        write_json(target / "decision.json", decide(rows))
    return rows


def time_one_epoch(train, folds, output, settings) -> dict:
    """One training epoch per neural model and one XGBoost fit; nothing is scored or kept."""
    fit, _ = split_fold(train, folds[0])
    norm = SparseNormalizer.fit_sparse(fit)
    sensors = sensors_for(train, 0.10, settings.seeds[0])
    windows = SparseWindows(fit, norm, sensors, settings)
    seconds = {}
    for name in NEURAL:
        seed_everything(settings.seeds[0], settings.threads)
        model = build_model(norm, name, settings)
        log = train_fixed(
            model,
            windows,
            settings,
            settings.seeds[0],
            1,
            False,
            settings.phase1_schedule,
            windows.sensors,
        )
        seconds[name] = log[0]["seconds"]
        print(f"one epoch of {name}: {seconds[name]:.0f}s", flush=True)
    started = time.perf_counter()
    x, y = training_rows(windows, settings.seeds[0], settings.node_fraction)
    rows_seconds = time.perf_counter() - started
    xgb_seconds = []
    for params in (GRID[0], GRID[-1]):  # cheapest and dearest of the grid
        started = time.perf_counter()
        xgb(params, settings.seeds[0], settings.threads).fit(x, y)
        xgb_seconds.append(time.perf_counter() - started)
    epochs = settings.phase1_epochs + settings.phase2_epochs
    runs = len(folds) * len(settings.seeds)
    hours = {name: s * epochs * runs * len(COVERAGES) / 3600 for name, s in seconds.items()}
    # 8 grid points x 3 inner folds (2/3 of these rows each) plus the final fit, per run.
    per_run = rows_seconds + fmean(xgb_seconds) * (8 * 3 * 2 / 3 + 1)
    hours["xgboost_sensors"] = per_run * runs * len(COVERAGES) / 3600
    hours["stgnn_no_coupling"] /= len(COVERAGES)  # extra 1 runs at 10 % only
    report = dict(
        threads=settings.threads,
        windows=len(windows),
        epoch_seconds=seconds,
        xgboost=dict(rows=len(y), rows_seconds=rows_seconds, fit_seconds=xgb_seconds),
        projected_hours=hours,
        projected_main_hours=sum(v for k, v in hours.items() if k != "stgnn_no_coupling"),
        note="Sequential runs, scoring not included.",
    )
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "timing.json", report)
    return report


def code_hashes() -> dict[str, str]:
    names = ("sparse", "hybrid", "data", "models", "experiment", "metrics", "trend_diagnostic")
    return {name: digest(Path(__file__).with_name(f"{name}.py")) for name in names}


def write_plan(data, folds_file, output, settings, stage):
    plan = dict(
        settings=asdict(settings),
        folds_sha256=digest(folds_file),
        manifest_sha256=digest(data / "manifest.json"),
        implementation_sha256=code_hashes(),
        torch=torch.__version__,
    )
    output.mkdir(parents=True, exist_ok=True)
    path = output / "plan.json"
    if stage != "time" and path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        changed = [k for k in plan if plan[k] != previous[k] and k != "torch"]
        if changed:
            raise ValueError(f"run differs from its plan: {changed}")
    elif stage != "time":
        write_json(path, plan)


def sensor_record(data: Path, seeds) -> dict:
    """Monitored node indices of every network, coverage and seed (no depth is read)."""
    _, graphs = read_manifest(data)
    sets = {
        f"{name}|{round(c * 100)}|{seed}": np.flatnonzero(
            sensor_mask(g.node_type, c, seed)
        ).tolist()
        for name, g in graphs.items()
        for c in COVERAGES[1:]
        for seed in seeds
    }
    text = json.dumps(sets, sort_keys=True)
    return dict(crc32=zlib.crc32(text.encode()), sets=sets)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("stage", choices=("sensors", "time", "train", "xgboost", "evaluate"))
    parser.add_argument("data", type=Path)
    parser.add_argument("--folds", type=Path, default=Path("configs/hybrid/folds.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--coverage", type=float, choices=COVERAGES, default=0.10)
    parser.add_argument("--models", nargs="+", choices=tuple(NEURAL), default=["stgnn", "gru"])
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--sensors", type=Path, default=Path("configs/sparse/sensors.json"))
    parser.add_argument("--catalog", type=Path, default=Path("configs/storage/ufb_all.json"))
    args = parser.parse_args(argv)
    if digest(args.folds) != FOLDS_SHA256:
        raise ValueError("folds file differs from the approved folds.json")
    from urban_flood_stgnn.drive_storage import read_catalog, verify

    verify(args.data, read_catalog(args.catalog))
    settings = settings_for(args.threads)
    if args.stage == "sensors":
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / "sensors.json", sensor_record(args.data, settings.seeds))
        return
    recorded = json.loads(args.sensors.read_text(encoding="utf-8"))["crc32"]
    if recorded != sensor_record(args.data, settings.seeds)["crc32"]:
        raise ValueError("sensor sets differ from the recorded ones")
    write_plan(args.data, args.folds, args.output, settings, args.stage)
    folds = read_folds(args.folds, args.data)
    train = load_train(args.data)
    if args.stage == "time":
        print(json.dumps(time_one_epoch(train, folds, args.output, settings), indent=2))
    elif args.stage == "train":
        train_neural(train, folds, args.output, settings, args.coverage, tuple(args.models))
    elif args.stage == "xgboost":
        train_xgboost(train, folds, args.output, settings, args.coverage)
    else:
        evaluate(train, folds, args.output, settings, args.coverage)


if __name__ == "__main__":
    main()
