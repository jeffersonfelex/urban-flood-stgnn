"""Methods without a neural network for the matched-information study.

`Study.view` is the only place that reads an event before emission. It returns the sensor
histories and the rainfall, so no method can reach a hidden node or a future value.
Depths are metres above the node reference; anomalies are depth minus the node climatology
of the fitting folds. Folds are given as tuples of fold numbers.
"""

from __future__ import annotations

import itertools
import json
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from urban_flood_stgnn.data import Graph, read_event, read_manifest
from urban_flood_stgnn.hybrid import accumulate, node_sampler, ols_slope, xgb
from urban_flood_stgnn.matched import event_rain, perturb_rain, rain_features
from urban_flood_stgnn.sparse import both_ways, interpolate

LEVELS = ("0", "5", "1%", "10%")
ERRORS = (0.0, 0.25, 0.5)
CELLS = tuple(itertools.product(LEVELS, ERRORS))
PRIMARY = ("1%", 0.25)
PRIMARY_HORIZON = 30
REALIZATIONS = 3
TYPES = {"drain": 0, "surface": 1}
GRAPH_FREE = ("climatology", "idw", "rain_only", "global_ridge", "global_pod", "xgb_near")

# Column blocks of the XGBoost design matrix; every version also gets the horizon.
BLOCKS = {"attributes": 8, "rain": 7, "sensors": 12, "network": 11, "paths": 4}
VERSIONS = {
    "rain_only": ("attributes", "rain"),
    "rain_only_net": ("attributes", "rain", "network"),
    "xgb_near_norain": ("attributes", "sensors"),
    "xgb_near_norain_net": ("attributes", "sensors", "network", "paths"),
    "xgb_near": ("attributes", "rain", "sensors"),
    "xgb_graph": ("attributes", "rain", "sensors", "network", "paths"),
}
METHODS = (*GRAPH_FREE, "global_ridge_norain", *(v for v in VERSIONS if v not in GRAPH_FREE))


def save_json(path: Path, data) -> None:
    """Write through a temporary file, so an interrupted run leaves no truncated result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(partial, path)


def canonical(method: str, level: str, cv: float) -> tuple[str, str, float]:
    """The fit that answers for this cell: some inputs do not exist in some cells."""
    if level == "0":
        method = {"idw": "climatology", "xgb_near": "rain_only", "xgb_graph": "rain_only_net"}.get(
            method, method
        )
        if "norain" in method:
            raise ValueError("a method without rain needs sensors")
    if method == "climatology":
        return method, "0", 0.0
    if method in ("rain_only", "rain_only_net"):
        return method, "0", cv
    return method, level, 0.0 if method == "idw" or "norain" in method else cv


def fits_of(method: str, cells=None) -> list[tuple[str, float]]:
    """Distinct (sensor level, rainfall error) fits that `method` needs for these map cells."""
    cells = [(k, cv) for k, cv in cells or CELLS if k != "0" or "norain" not in method]
    fits = {canonical(method, k, cv) for k, cv in cells}
    return sorted((k, cv) for name, k, cv in fits if name == method)


@dataclass
class Settings:
    """Fixed by the approved protocol; tests shrink the grids and the node fraction only."""

    seeds: tuple = (7, 19, 43)
    history_minutes: int = 60
    horizons: tuple = (15, 30, 60)
    stride: int = 24
    node_fraction: float = 0.1  # share of the hidden surface nodes used per window
    threads: int = 6
    device: str = "cpu"  # of the XGBoost fits; the study itself runs on "cuda" (amendment 2)
    depths: tuple = (4, 6)
    rates: tuple = (0.05, 0.1)
    trees: tuple = (300, 600)
    penalties: tuple = (0.1, 1, 10, 100, 1000)
    pod_shares: tuple = (0.9, 0.95, 0.99)


@dataclass
class Case:
    """One training-split event, reduced to what the protocol uses."""

    name: str  # network/event, as in folds.json
    network: str
    event_id: str
    family: str
    minutes: np.ndarray
    depth: np.ndarray  # [T, N], NaN only at nodes that never have a depth
    rain: np.ndarray  # [T], simulated rainfall, m/s


@dataclass
class View:
    """Everything known at emission in one cell of the map. Hidden nodes are not in it."""

    network: str
    seed: int
    level: str
    folds: tuple
    anomaly: np.ndarray  # [history, sensors]
    rain_history: np.ndarray  # [history], perturbed, m/s
    rain: np.ndarray  # [7], summaries of the perturbed series


def load_cases(data: Path) -> tuple[list[Case], dict[str, Graph]]:
    """Open training events only, one at a time, and keep depth and the rainfall series."""
    manifest, graphs = read_manifest(data)
    cases = []
    for entry in manifest["events"]:
        if entry.get("split") == "train":
            event = read_event(data, entry, graphs)
            cases.append(
                Case(
                    f"{entry['network']}/{entry['id']}",
                    entry["network"],
                    entry["id"],
                    entry["family"],
                    event.minutes,
                    event.depth.astype(np.float32),
                    event_rain(event),
                )
            )
    return cases, {name: both_ways(graph) for name, graph in graphs.items()}


def rain_tables(cases: list[Case]) -> dict[str, np.ndarray]:
    """Input rainfall [realizations, T] of every event and error level."""
    return {
        f"{c.name}|{cv}": np.stack(
            [perturb_rain(c.rain, c.name, r, cv) for r in range(REALIZATIONS)]
        )
        for c in cases
        for cv in ERRORS
    }


def network_attributes(graph: Graph) -> tuple[np.ndarray, np.ndarray]:
    """In-degree per relation [N, 5] and the undirected neighbour pairs [2, P]."""
    n = len(graph.node_ids)
    degree = np.stack(
        [np.bincount(graph.edge_index[1, graph.edge_type == t], minlength=n) for t in range(5)],
        axis=1,
    )
    pairs = np.unique(np.concatenate([graph.edge_index, graph.edge_index[::-1]], axis=1), axis=1)
    return degree.astype(float), pairs


def neighbour_mean(values: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Mean of [N, columns] over neighbours, ignoring missing values."""
    valid = np.isfinite(values[pairs[0]])
    total = np.zeros_like(values)
    count = np.zeros_like(values)
    np.add.at(total, pairs[1], np.where(valid, values[pairs[0]], 0))
    np.add.at(count, pairs[1], valid)
    return np.divide(total, count, out=np.full_like(values, np.nan), where=count > 0)


def path_lengths(graph: Graph, sources: np.ndarray) -> np.ndarray:
    """Shortest undirected path (m) from each source to every node; inf if unreachable."""
    n = len(graph.node_ids)
    length = np.maximum(np.nan_to_num(graph.edge_attr[:, 0], nan=0.0), 1e-6)
    a, b = np.sort(graph.edge_index, axis=0)
    order = np.lexsort((length, b, a))
    keep = np.r_[True, (np.diff(a[order]) != 0) | (np.diff(b[order]) != 0)]
    chosen = order[keep]  # shortest of parallel edges; coo_matrix would add them up
    matrix = coo_matrix((length[chosen], (a[chosen], b[chosen])), shape=(n, n)).tocsr()
    return dijkstra(matrix, directed=False, indices=sources)


class Study:
    """Events, masks and fits shared by every method."""

    def __init__(self, cases, graphs, coordinates, levels, rains, folds, settings, cache=None):
        self.cases, self.graphs, self.settings = cases, graphs, settings
        self.coordinates = coordinates  # {network: [N, 2]}, metres
        self.levels = levels  # {(network, seed): {level: mask}}
        self.rains = rains
        self.cache = cache
        self.fold = {name: k for k, names in enumerate(folds) for name in names}
        if {c.name for c in cases} != set(self.fold):
            raise ValueError("folds must cover exactly the training events")
        self._store: dict = {}
        dt = {float(c.minutes[1] - c.minutes[0]) for c in cases}
        if len(dt) != 1:
            raise ValueError("events must share one time step")
        self.dt = dt.pop()
        ratios = np.array([settings.history_minutes, *settings.horizons]) / self.dt
        if not np.allclose(ratios, np.round(ratios)):
            raise ValueError("history or horizons do not align to the time step")
        self.history, *self.steps = np.round(ratios).astype(int).tolist()
        self.alive = {}
        for case in cases:
            finite = np.isfinite(case.depth)
            alive = finite.any(axis=0)
            if not (finite.all(axis=0) == alive).all() or not np.array_equal(
                alive, self.alive.setdefault(case.network, alive)
            ):
                raise ValueError(f"{case.name}: depth is missing at some instants")
        for name, points in coordinates.items():
            if points.shape != (len(graphs[name].node_ids), 2) or not np.isfinite(points).all():
                raise ValueError(f"{name}: a node has no coordinates")
        for (name, seed), masks in levels.items():
            if (masks["10%"] & ~self.alive[name]).any():
                raise ValueError(f"{name}, seed {seed}: a sensor sits on a node without depth")

    def cached(self, key, build):
        if key not in self._store:
            self._store[key] = build()
        return self._store[key]

    # Windows and masked inputs --------------------------------------------------------

    def windows(self, folds: tuple) -> list[tuple[Case, int]]:
        return [
            (case, issue)
            for case in self.cases
            if self.fold[case.name] in folds
            for issue in range(
                self.history - 1, len(case.minutes) - max(self.steps), self.settings.stride
            )
        ]

    def climate(self, folds: tuple) -> dict[str, np.ndarray]:
        """Mean depth of each node over the events of `folds`; NaN where there is no depth."""

        def build():
            total, count = defaultdict(float), defaultdict(int)
            for case in self.cases:
                if self.fold[case.name] in folds:
                    total[case.network] = total[case.network] + case.depth.sum(axis=0, dtype=float)
                    count[case.network] += len(case.depth)
            return {name: total[name] / count[name] for name in total}

        return self.cached(("climate", folds), build)

    def view(self, case, issue, level, cv, realization, seed, folds) -> View:
        section = slice(issue - self.history + 1, issue + 1)
        ids = np.flatnonzero(self.levels[case.network, seed][level])
        series = self.rains[f"{case.name}|{cv}"][realization]
        return View(
            case.network,
            seed,
            level,
            folds,
            case.depth[section][:, ids].astype(float) - self.climate(folds)[case.network][ids],
            series[section].copy(),
            rain_features(series, case.minutes, issue),
        )

    def truth(self, case, issue) -> np.ndarray:
        """Simulated depth [horizons, N]; never an input."""
        return case.depth[[issue + s for s in self.steps]].astype(float)

    def hidden(self, network, seed, level) -> np.ndarray:
        return ~self.levels[network, seed][level] & self.alive[network]

    def score(self, sums, name, case, issue, seed, forecast) -> None:
        """Add the errors of one window, clipped at 0 m, at the nodes hidden with 10 %."""
        nodes = np.flatnonzero(self.hidden(case.network, seed, "10%"))
        horizon = np.repeat(np.arange(len(self.steps)), len(nodes))
        event = SimpleNamespace(
            graph=self.graphs[case.network], event_id=case.event_id, family_id=case.family
        )
        accumulate(
            sums,
            {name: np.maximum(forecast[:, nodes], 0).ravel()},
            seed,
            self.truth(case, issue)[:, nodes].ravel(),
            np.zeros(len(horizon), dtype=int),
            np.column_stack([horizon, np.tile(nodes, len(self.steps))]),
            SimpleNamespace(events=[event], horizons=self.settings.horizons),
        )

    # Features -------------------------------------------------------------------------

    def near(self, network, seed, level, count):
        """Nearest sensors by straight line: node ids, positions, distances and paths (m)."""

        def build():
            ids = np.flatnonzero(self.levels[network, seed][level])
            points = self.coordinates[network]
            distance = np.linalg.norm(points[ids][:, None] - points[None], axis=2)
            order = np.argsort(distance, axis=0, kind="stable")[:count]
            path = path_lengths(self.graphs[network], ids)
            return (
                ids,
                order,
                np.take_along_axis(distance, order, axis=0),
                np.take_along_axis(path, order, axis=0),
            )

        return self.cached(("near", network, seed, level, count), build)

    def sensor_summary(self, view: View) -> tuple[np.ndarray, np.ndarray]:
        """Last anomaly (m) and slope (m/min) of every sensor."""
        times = np.arange(self.history) * self.dt
        return view.anomaly[-1], ols_slope(view.anomaly, times)

    def fixed_blocks(self, network, folds) -> tuple[np.ndarray, np.ndarray]:
        """Node attributes [N, 8] and their neighbourhood summary [N, 11]."""

        def build():
            graph, points = self.graphs[network], self.coordinates[network]
            centred = points - points.mean(axis=0)
            centred = centred / centred.std()  # one factor for both axes keeps the shape
            climate = self.climate(folds)[network][:, None]
            degree, pairs = network_attributes(graph)
            around = neighbour_mean(np.column_stack([graph.static, climate]), pairs)
            return np.column_stack([graph.static, centred, climate]), np.column_stack(
                [degree, around]
            )

        return self.cached(("blocks", network, folds), build)

    def sensor_block(self, view: View) -> tuple[np.ndarray, np.ndarray]:
        """Four nearest sensors: last anomaly, slope, distance [N, 12]; paths [N, 4]."""
        n = len(self.graphs[view.network].node_ids)
        if view.level == "0":
            return np.full((n, 12), np.nan), np.full((n, 4), np.nan)
        _, order, distance, path = self.near(view.network, view.seed, view.level, 4)
        last, slope = self.sensor_summary(view)
        block = np.full((n, 12), np.nan)
        paths = np.full((n, 4), np.nan)
        for j in range(len(order)):
            block[:, 3 * j : 3 * j + 3] = np.stack(
                [last[order[j]], slope[order[j]], distance[j]], axis=1
            )
            paths[:, j] = np.where(np.isfinite(path[j]), path[j], np.nan)
        return block, paths

    def design(self, view: View, nodes: np.ndarray, blocks: tuple) -> np.ndarray:
        """XGBoost inputs [horizons, nodes, columns]; the last column is the horizon."""
        attributes, network = self.fixed_blocks(view.network, view.folds)
        parts = {"attributes": attributes[nodes], "network": network[nodes]}
        parts["rain"] = np.tile(view.rain, (len(nodes), 1))
        if "sensors" in blocks:
            sensors, paths = self.sensor_block(view)
            parts["sensors"], parts["paths"] = sensors[nodes], paths[nodes]
        base = np.concatenate([parts[b] for b in blocks], axis=1).astype(np.float32)
        return np.stack(
            [
                np.column_stack([base, np.full(len(nodes), h, np.float32)])
                for h in self.settings.horizons
            ]
        )

    # Fitting --------------------------------------------------------------------------

    def fit(self, method, folds, level, cv, seed):
        """Fit on `folds`, with hyperparameters chosen inside them at the primary cell."""
        method, level, cv = canonical(method, level, cv)
        if method == "climatology":
            return Climatology(self)
        if method == "idw":
            return Idw(self)
        chosen = self.choose(method, folds, seed)
        if method in VERSIONS:
            return Trees(self, method, folds, level, cv, seed, chosen)
        return Field(self, method, folds, level, cv, seed, chosen)

    def grid(self, method) -> list[dict]:
        s = self.settings
        if method in VERSIONS:
            return [
                dict(max_depth=d, learning_rate=r, n_estimators=n, subsample=0.8)
                for d, r, n in itertools.product(s.depths, s.rates, s.trees)
            ]
        kinds = s.pod_shares if method == "global_pod" else ("linear", "rbf")
        return [dict(kind=k, penalty=a) for k, a in itertools.product(kinds, s.penalties)]

    def errors(self, method, folds, seed) -> dict:
        """RMSE (m) of every grid point at the primary cell, on each fold outside `folds`.

        Fitted once per fold set and reused: the same pair of folds serves two outer folds.
        """

        def build():
            name = f"{method}_seed{seed}_fit{''.join(map(str, folds))}.json"
            path = None if self.cache is None else Path(self.cache) / name
            if path is not None and path.exists():
                return json.loads(path.read_text(encoding="utf-8"))["errors"]
            held = [f for f in sorted(set(self.fold.values())) if f not in folds]
            search = tree_errors if method in VERSIONS else field_errors
            started = time.perf_counter()
            result = search(self, method, folds, held, seed)
            if path is not None:
                save_json(path, dict(seconds=time.perf_counter() - started, errors=result))
            return result

        return self.cached(("errors", method, folds, seed), build)

    def choose(self, method, folds, seed) -> dict:
        """Best grid point per group, leaving one of `folds` out at a time."""
        if len(folds) < 2:
            raise ValueError("choosing hyperparameters needs at least two folds")
        scores = defaultdict(list)
        for held in folds:
            inside = tuple(f for f in folds if f != held)
            for group, values in self.errors(method, inside, seed)[str(held)].items():
                scores[group].append(values)
        grid = self.grid(method)
        return {
            group: grid[int(np.argmin([fmean(column) for column in zip(*rows, strict=True)]))]
            for group, rows in scores.items()
        }


# Predictors: `predict(view)` returns depth anomalies [horizons, N] -----------------------


class Climatology:
    def __init__(self, study):
        self.study = study

    def predict(self, view):
        n = len(self.study.graphs[view.network].node_ids)
        return np.zeros((len(self.study.steps), n))


class Idw(Climatology):
    """Last anomaly of the eight nearest sensors, weighted by inverse distance and held."""

    def predict(self, view):
        ids, order, distance, _ = self.study.near(view.network, view.seed, view.level, 8)
        spread = interpolate(view.anomaly[-1], ids, order, distance)
        return np.tile(spread, (len(self.study.steps), 1))


def training_rows(study, folds, climate_folds, level, cv, seed, group, blocks):
    """Hidden-node rows over the three rainfall realizations: inputs, anomaly (m), horizon.

    Every drainage node appears with each realization. The surface sample of a window is
    split between the realizations.
    """
    choose = node_sampler(seed, study.settings.node_fraction)
    xs, ys, hs = [], [], []
    for case, issue in study.windows(folds):
        kind = study.graphs[case.network].node_type == TYPES[group]
        hidden = np.flatnonzero(kind & study.hidden(case.network, seed, level))
        if group == "surface":
            hidden = hidden[choose(f"{case.name}|{issue}", len(hidden))]
        target = study.truth(case, issue) - study.climate(climate_folds)[case.network]
        for r in range(REALIZATIONS):
            nodes = hidden[r::REALIZATIONS] if group == "surface" else hidden
            view = study.view(case, issue, level, cv, r, seed, climate_folds)
            x = study.design(view, nodes, blocks)
            xs.append(x.reshape(-1, x.shape[-1]))
            ys.append(target[:, nodes].ravel())
            hs.append(np.repeat(np.arange(len(study.steps)), len(nodes)))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(hs)


def fit_level(method: str, level: str) -> str:
    """Rain-only versions see no sensor; their rows use the nodes hidden at the primary k."""
    return PRIMARY[0] if level == "0" and method in VERSIONS else level


def boosted(params, seed, settings, x, y):
    """Fitted XGBoost; without a usable GPU the library would silently train on the CPU."""
    model = xgb(params, seed, settings.threads).set_params(device=settings.device).fit(x, y)
    config = json.loads(model.get_booster().save_config())
    used = config["learner"]["generic_param"]["device"]
    if used.split(":")[0] != settings.device:
        raise RuntimeError(f"XGBoost trained on {used}, not on {settings.device}")
    return model


class Trees:
    """One XGBoost for drainage and one for surface nodes, on horizon-scaled anomalies."""

    def __init__(self, study, method, folds, level, cv, seed, params):
        self.study, self.blocks, self.models = study, VERSIONS[method], {}
        level = fit_level(method, level)
        for group in TYPES:
            x, y, h = training_rows(study, folds, folds, level, cv, seed, group, self.blocks)
            scale = horizon_scale(y, h)
            model = boosted(params[group], seed, study.settings, x, y / scale[h])
            self.models[group] = (model, scale)

    def predict(self, view):
        kind = self.study.graphs[view.network].node_type
        result = np.empty((len(self.study.steps), len(kind)))
        for group, (model, scale) in self.models.items():
            nodes = np.flatnonzero(kind == TYPES[group])
            x = self.study.design(view, nodes, self.blocks)
            result[:, nodes] = (
                model.predict(x.reshape(-1, x.shape[-1])).reshape(x.shape[:2]) * scale[:, None]
            )
        return result


def horizon_scale(y, h) -> np.ndarray:
    spread = np.array([y[h == i].std() for i in range(h.max() + 1)])
    return np.where(spread > 0, spread, 1.0)


def tree_errors(study, method, folds, held, seed) -> dict:
    """Grid RMSE; the first n trees of a longer boosting run are the shorter run."""
    level, cv = PRIMARY
    blocks, s = VERSIONS[method], study.settings
    primary = s.horizons.index(PRIMARY_HORIZON)
    result = {str(f): {g: [] for g in TYPES} for f in held}
    for group in TYPES:
        x, y, h = training_rows(study, folds, folds, level, cv, seed, group, blocks)
        scale = horizon_scale(y, h)
        tests = {}
        for f in held:
            tx, ty, th = training_rows(study, (f,), folds, level, cv, seed, group, blocks)
            tests[f] = tx[th == primary], ty[th == primary]
        for params in study.grid(method):
            if params["n_estimators"] != max(s.trees):
                continue
            model = boosted(params, seed, s, x, y / scale[h])
            for f, (tx, ty) in tests.items():
                for n in s.trees:
                    error = model.predict(tx, iteration_range=(0, n)) * scale[primary] - ty
                    result[str(f)][group].append(float(np.sqrt(np.mean(error**2))))
    return result


# Whole-field regressions -----------------------------------------------------------------


class KernelRidge:
    """Dual ridge from one input vector per window to many outputs.

    Inputs are scaled by the spread of `reference`: the same rows with the original rainfall.
    They are centred on themselves, which leaves the intercept free of the penalty.
    """

    def __init__(self, x, y, kernel, reference):
        self.mean, spread = x.mean(axis=0), reference.std(axis=0)
        # Constant columns keep only rounding noise, which must not be blown up to unit size.
        varies = spread > 1e-9 * np.abs(self.mean)
        self.std = np.where(varies & (spread > 0), spread, np.inf)
        self.z, self.kernel = (x - self.mean) / self.std, kernel
        if kernel == "rbf":
            distance = np.sqrt(self.squared(self.z))
            self.width = np.median(distance[np.triu_indices(len(x), 1)]) or 1.0
        values, self.vectors = np.linalg.eigh(self.gram(self.z))
        self.values = np.maximum(values, 0)
        self.offset = y.mean(axis=0)
        self.projected = self.vectors.T @ (y - self.offset)

    def squared(self, z):
        cross = z @ self.z.T
        return np.maximum((z**2).sum(1)[:, None] + (self.z**2).sum(1) - 2 * cross, 0)

    def gram(self, z):
        if self.kernel == "linear":
            return z @ self.z.T
        return np.exp(-self.squared(z) / (2 * self.width**2))

    def predict(self, x, penalty):
        k = self.gram((x - self.mean) / self.std) @ self.vectors
        return self.offset + (k / (self.values + penalty)) @ self.projected


def field_inputs(study, method, view) -> np.ndarray:
    rain = [] if "norain" in method else [view.rain]
    return np.concatenate([*study.sensor_summary(view), *rain])


def field_table(study, method, network, folds, climate_folds, level, cv, seed):
    """Inputs [rows, columns] and anomaly fields [rows, horizons * live nodes]."""
    alive = study.alive[network]
    climate = study.climate(climate_folds)[network][alive]
    xs, ys = [], []
    for case, issue in study.windows(folds):
        if case.network == network:
            y = (study.truth(case, issue)[:, alive] - climate).ravel()
            for r in range(REALIZATIONS):
                view = study.view(case, issue, level, cv, r, seed, climate_folds)
                xs.append(field_inputs(study, method, view))
                ys.append(y)
    return np.stack(xs), np.stack(ys)


def fit_field(study, method, network, folds, level, cv, seed, kernels) -> dict:
    """One regression per kernel, normalized with the original rainfall at every error level."""
    x, y = field_table(study, method, network, folds, folds, level, cv, seed)
    original, _ = field_table(study, method, network, folds, folds, level, 0.0, seed)
    return {k: KernelRidge(x, y, k, original) for k in kernels}


def pod_modes(study, network, folds):
    """Mean field, modes [M, live nodes] and cumulative variance of the training targets."""

    def build():
        alive = study.alive[network]
        climate = study.climate(folds)[network][alive]
        fields = np.concatenate(
            [study.truth(c, i)[:, alive] for c, i in study.windows(folds) if c.network == network]
        )
        mean = (fields - climate).mean(axis=0)
        values, vectors = np.linalg.eigh((d := fields - climate - mean) @ d.T)
        values, vectors = values[::-1], vectors[:, ::-1]
        kept = values > values[0] * 1e-10
        modes = (vectors[:, kept] / np.sqrt(values[kept])).T @ d
        return mean, modes, np.cumsum(values[kept]) / values[kept].sum()

    return study.cached(("pod", network, folds), build)


def field_predict(study, network, folds, model, x, params):
    """Anomaly fields [rows, horizons, live nodes] of one fitted regression."""
    fields = model.predict(x, params["penalty"]).reshape(len(x), len(study.steps), -1)
    if params["kind"] in ("linear", "rbf"):
        return fields
    # Ridge is linear in its outputs: projecting it equals regressing the POD coefficients.
    mean, modes, share = pod_modes(study, network, folds)
    modes = modes[: int(np.searchsorted(share, params["kind"] - 1e-12)) + 1]
    return mean + (fields - mean) @ modes.T @ modes


def kernel_of(params: dict) -> str:
    return "rbf" if params["kind"] == "rbf" else "linear"


class Field:
    """One regression per network, from all its sensors and the rainfall to the whole field."""

    def __init__(self, study, method, folds, level, cv, seed, params):
        self.study, self.method, self.folds, self.params = study, method, folds, params
        self.models = {}
        for network in study.alive:
            kernel = kernel_of(params[network])
            fitted = fit_field(study, method, network, folds, level, cv, seed, (kernel,))
            self.models[network] = fitted[kernel]

    def predict(self, view):
        alive = self.study.alive[view.network]
        x = field_inputs(self.study, self.method, view)[None]
        model, params = self.models[view.network], self.params[view.network]
        result = np.full((len(self.study.steps), len(alive)), np.nan)
        result[:, alive] = field_predict(self.study, view.network, self.folds, model, x, params)[0]
        return result


def field_errors(study, method, folds, held, seed) -> dict:
    level, cv = PRIMARY
    primary = study.settings.horizons.index(PRIMARY_HORIZON)
    result = {str(f): {} for f in held}
    grid = study.grid(method)
    for network, alive in study.alive.items():
        hidden = study.hidden(network, seed, level)[alive]
        kernels = {kernel_of(p) for p in grid}
        models = fit_field(study, method, network, folds, level, cv, seed, kernels)
        for f in held:
            tx, ty = field_table(study, method, network, (f,), folds, level, cv, seed)
            ty = ty.reshape(len(tx), len(study.steps), -1)[:, primary][:, hidden]
            result[str(f)][network] = [
                float(
                    np.sqrt(
                        np.mean(
                            (
                                field_predict(study, network, folds, models[kernel_of(p)], tx, p)[
                                    :, primary
                                ][:, hidden]
                                - ty
                            )
                            ** 2
                        )
                    )
                )
                for p in grid
            ]
    return result
