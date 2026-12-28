"""Level forecast where the gauge has been taken away, with measured data of several cities.

Rules: docs/real_data_protocol.md. Input files: scripts/convert_measured_levels.py.

    python -m urban_flood_stgnn.measured choose DATA_FOLDER RUN_FOLDER CITY
    python -m urban_flood_stgnn.measured freeze DATA_FOLDER RUN_FOLDER
    python -m urban_flood_stgnn.measured test DATA_FOLDER RUN_FOLDER CITY

`choose` never reads past the training period. `test` runs once, with the committed choice and
with the same code, data and device; afterwards nothing can be chosen again.
Shapes: T steps of 15 minutes, N emissions, G gauges, P rain gauges, H horizons, V variants.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import subprocess
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm
from scipy.stats import t as student
from torch import nn

from .hybrid import digest
from .matched_run import family_bootstrap

SPLIT = {  # the test period begins here
    "blue_heart": "2025-07-01",
    "uwo": "2021-01-01",
    "bellinge": "2019-01-01",
    "lombardia": "2022-01-01",
}
HORIZONS = (1, 2, 4)  # steps: 15, 30 and 60 minutes
MAIN = 1  # position of 30 minutes
INFORMATION = ("rain", "sensors", "both")
SENSORS, DRAWS = (5, 10, 20, 40), 10
BLOCKS, MOST_ROWS = 4, 5000
HELD = 4  # steps: a reading serves as input for one hour
MEMORY = 48  # steps that the recurrent network reads
DAY = 96  # steps
WINDOWS = np.array((1, 2, 4, 8, 12, 24, 48, 96, 288, 672))  # steps of past rain, up to 7 days
SEEDS = (7, 19, 43)
ROOT = Path(__file__).resolve().parents[2]
CHOICE = ROOT / "docs" / "real_data_choice.json"
RULES = ("src/urban_flood_stgnn", "scripts", "docs/real_data_protocol.md")


# Data -----------------------------------------------------------------------------------


@dataclass
class City:
    name: str
    seconds: np.ndarray  # [T] end of the step
    seen: np.ndarray  # [T, G] mm above usual, last reading up to one hour old: inputs
    truth: np.ndarray  # [T, G] mm above usual, NaN if missing or suspect: targets
    rain: np.ndarray  # [T, P] mm in the step
    events: np.ndarray  # [E, 2] first and last step
    training: np.ndarray  # [E]
    distance: dict[str, np.ndarray]  # [G, G] m: "straight" and, with a network, "pipe"
    rain_near: np.ndarray  # [G] nearest rain gauge
    gauge: np.ndarray  # [G] names


def rain_events(rain: np.ndarray) -> np.ndarray:
    """At least 5 mm between two dry spells of 12 hours, followed for 6 hours."""
    wet = np.flatnonzero(rain > 0)
    if not len(wet):
        return np.empty((0, 2), int)
    pause = np.flatnonzero(np.diff(wet) > 48)
    first, last = wet[np.r_[0, pause + 1]], wet[np.r_[pause, len(wet) - 1]]
    total = np.r_[0, np.cumsum(rain)]
    events = np.stack([first, last + 24], axis=1)[total[last + 1] - total[first] >= 5 - 1e-6]
    return events[events[:, 1] + max(HORIZONS) < len(rain)]


def held(level: np.ndarray) -> np.ndarray:
    """Each reading, repeated for up to an hour while no other arrives."""
    out = level.copy()
    for n in range(1, HELD + 1):
        gap = np.isnan(out[n:])
        out[n:][gap] = level[:-n][gap]
    return out


def unmoved(level: np.ndarray) -> np.ndarray:
    """Readings that stay the same for a day or more: a sensor that stopped, or an empty pipe."""
    out = np.zeros(level.shape, bool)
    for g in range(level.shape[1]):
        at = np.flatnonzero(np.isfinite(level[:, g]))
        if len(at):
            edge = np.r_[0, np.flatnonzero(np.diff(level[at, g])) + 1, len(at)]
            long = at[edge[1:] - 1] - at[edge[:-1]] >= DAY
            out[at, g] = np.repeat(long, np.diff(edge))
    return out


def above_usual(level: np.ndarray, events: np.ndarray) -> np.ndarray:
    """Level above the gauge's median in the 30 days before each event, since its zero may move.

    The steps between two events follow the later one. NaN with less than 7 days of readings.
    """
    out, begin = np.full(level.shape, np.nan), 0
    for first, last in events:
        past, end = level[max(first - 30 * DAY, 0) : first], last + max(HORIZONS) + 1
        known = np.isfinite(past).sum(axis=0) >= 7 * DAY
        out[begin:end, known] = level[begin:end, known] - np.nanmedian(past[:, known], axis=0)
        begin = end
    return out


def load(folder: Path, name: str, test: bool = False) -> City:
    """One city with the gauges chosen in training; without `test`, the training period alone."""
    with np.load(Path(folder) / f"{name}.npz") as file:
        data = {k: file[k] for k in file.files}
    split = np.datetime64(SPLIT[name], "s").astype(np.int64)
    cut = int(np.searchsorted(data["seconds"], split, side="right"))
    stop = len(data["seconds"]) if test else cut
    level = data["level_mm"][:stop].astype(float)
    doubt = data["suspect"][:stop] | np.concatenate([unmoved(level[:cut]), unmoved(level[cut:])])
    truth = np.where(doubt, np.nan, level)
    rain = data["rain_mm"][:stop].astype(float)
    complete = np.isfinite(rain[:cut]).mean(axis=0) >= 0.9
    rain, dry = rain[:, complete], np.isnan(rain[:, complete]).all(axis=1)
    median = np.nanmedian(np.where(dry[:, None], 0, rain), axis=1)
    rain = np.where(np.isfinite(rain), rain, median[:, None])
    early, late = rain_events(median[:cut]), rain_events(median[cut:]) + cut
    early = early[early[:, 0] >= 7 * DAY]  # the usual level is not known before that
    events, training = np.concatenate([early, late]), np.arange(len(early) + len(late)) < len(early)

    windows, storm = [slice(a, b + 1) for a, b in early], np.zeros(cut, bool)
    for w in windows:
        storm[w] = True
    whole = np.mean([np.isfinite(truth[w]).mean(axis=0) >= 0.9 for w in windows], axis=0)
    able = whole >= 0.75
    if "pipe_m" in data:
        able &= np.isfinite(np.diag(data["pipe_m"]))
    able = np.flatnonzero(able)
    seen, truth = (above_usual(x[:, able], events) for x in (level, truth))
    low, middle, high = np.nanpercentile(truth[:cut][storm], (1, 50, 99), axis=0)
    calm = past_sums(median, np.arange(cut), [DAY])[:, 0] < 1e-6  # no rain for 24 hours
    usual = np.nanpercentile(truth[:cut][calm], 99, axis=0)
    # Rain must raise the level above dry weather, and by no less than it falls in storms.
    good = (high - usual >= 50) & (high - middle >= middle - low)
    place, chosen = data["gauge_xy"][able], []
    for g in np.argsort(-whole[able], kind="stable"):  # one gauge in 25 m: the most complete
        if good[g] and all(np.linalg.norm(place[g] - place[c]) >= 25 for c in chosen):
            chosen.append(g)
    chosen = np.sort(chosen)
    place, sites = place[chosen], able[chosen]
    distance = {"straight": np.linalg.norm(place[:, None] - place, axis=2)}
    if "pipe_m" in data:
        distance["pipe"] = data["pipe_m"][np.ix_(sites, sites)].astype(float)
    to_rain = np.linalg.norm(place[:, None] - data["rain_xy"][complete], axis=2)
    return City(
        name=name,
        seconds=data["seconds"][:stop],
        seen=held(seen[:, chosen]),
        truth=truth[:, chosen],
        rain=rain,
        events=events,
        training=training,
        distance=distance,
        rain_near=to_rain.argmin(axis=1),
        gauge=data["gauge"][sites],
    )


@dataclass
class Task:
    sensors: np.ndarray  # gauges that still work
    hidden: np.ndarray  # gauges taken away, where the forecast is evaluated


def make_tasks(gauges: int) -> dict[int, list[Task]]:
    """By number of sensors: ten nested random draws or, in small networks, all but one gauge."""
    sizes = [k for k in SENSORS if k <= gauges // 2]
    if gauges < 2 * SENSORS[1]:
        every = np.arange(gauges)
        return {gauges - 1: [Task(np.delete(every, g), every[g : g + 1]) for g in every]}
    rng = np.random.default_rng(7)
    orders = [rng.permutation(gauges) for _ in range(DRAWS)]
    return {k: [Task(o[:k], o[max(sizes) :]) for o in orders] for k in sizes}


def main_size(tasks: dict[int, list[Task]]) -> int:
    return SENSORS[1] if SENSORS[1] in tasks else max(tasks)


# Inputs ---------------------------------------------------------------------------------


@dataclass
class Rows:
    """One row per emission; the inputs use nothing after the end of the emission step."""

    city: City
    at: np.ndarray  # [N] emission step
    event: np.ndarray  # [N]
    sensors: np.ndarray  # [N, G, 4] mm: now, rise in 30 min and 2 h, above the last day's mean
    rain: np.ndarray  # [N, 10] root of the median rain in each window
    local: np.ndarray  # [N, P, 2] root of the rain of each gauge in 1 h and 3 h
    clock: np.ndarray  # [N, 5]
    target: np.ndarray  # [N, G, H] mm
    training: np.ndarray  # [N]


def past_sums(x: np.ndarray, at: np.ndarray, windows) -> np.ndarray:
    """Sums of the last steps up to and including `at`: [N, windows, ...]."""
    total = np.concatenate([np.zeros((1, *x.shape[1:])), np.cumsum(x, axis=0)])
    return np.stack([total[at + 1] - total[np.maximum(at + 1 - w, 0)] for w in windows], axis=1)


def clock(seconds: np.ndarray) -> np.ndarray:
    angle = 2 * np.pi * (seconds % 86400) / 86400
    weekend = (seconds // 86400 + 3) % 7 >= 5
    waves = [f(n * angle) for n in (1, 2) for f in (np.sin, np.cos)]
    return np.stack([*waves, weekend], axis=1).astype(float)


def make_rows(city: City) -> Rows:
    """Emissions every 30 minutes; in training as sparse as needed for at most 5,000 rows."""
    step = 2
    while sum((b - a) // step + 1 for a, b in city.events[city.training]) > MOST_ROWS:
        step += 2
    pieces = [
        np.arange(a, b + 1, step if early else 2)
        for (a, b), early in zip(city.events, city.training)
    ]
    at, event = np.concatenate(pieces), np.repeat(np.arange(len(pieces)), [len(p) for p in pieces])
    now = city.seen[at]
    known = np.isfinite(city.seen)
    day = past_sums(np.nan_to_num(city.seen), at, [96])[:, 0]
    day = day / np.maximum(past_sums(known.astype(float), at, [96])[:, 0], 1)
    rises = [now - city.seen[np.maximum(at - n, 0)] for n in (2, 8)]
    sensors = np.stack([now, *rises, now - day], axis=2)
    sensors[np.isfinite(now)] = np.nan_to_num(sensors[np.isfinite(now)])  # rise not known: none
    median = np.median(city.rain, axis=1)
    root = lambda x: np.sqrt(np.maximum(x, 0))  # noqa: E731
    return Rows(
        city=city,
        at=at,
        event=event,
        sensors=sensors,
        rain=root(past_sums(median, at, WINDOWS)),
        local=root(past_sums(city.rain, at, (4, 12))).transpose(0, 2, 1),
        clock=clock(city.seconds[at]),
        target=city.truth[at[:, None] + np.array(HORIZONS)].transpose(0, 2, 1),
        training=city.training[event],
    )


def spread(x: np.ndarray, axis=0) -> tuple[np.ndarray, np.ndarray]:
    mean, std = np.nanmean(x, axis=axis), np.nanstd(x, axis=axis)
    return mean, np.where(std > 1e-9, std, np.inf)


def standard(x: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Zero mean and unit spread in training, cut at 1.5 times the range seen there."""
    mean, std = spread(x[train])
    z = (x - mean) / std
    return np.clip(z, 1.5 * np.nanmin(z[train], axis=0), 1.5 * np.nanmax(z[train], axis=0))


def complete(x: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Give silent sensors the value expected from the inputs that did arrive."""
    known = np.nan_to_num(x[train])
    cov = known.T @ known / len(known) + 0.1 * np.eye(x.shape[1])
    patterns, which = np.unique(np.isnan(x), axis=0, return_inverse=True)
    out = x.copy()
    for n, gap in enumerate(patterns):
        if gap.any():
            rows = np.flatnonzero(which.ravel() == n)
            weight = np.linalg.solve(cov[np.ix_(~gap, ~gap)], cov[np.ix_(~gap, gap)])
            out[np.ix_(rows, gap)] = x[np.ix_(rows, ~gap)] @ weight
    return out


def design(rows: Rows, sensors, information: str, history: bool, train) -> np.ndarray:
    """Inputs [N, F] of the linear and the kernel models."""
    parts = [rows.clock]
    if information != "sensors":
        parts += [rows.rain, rows.rain**2, rows.local.reshape(len(rows.at), -1)]
    if information != "rain":
        parts.append(rows.sensors[:, sensors, : 4 if history else 1].reshape(len(rows.at), -1))
    return complete(standard(np.concatenate(parts, axis=1), train), train)


# Candidates -----------------------------------------------------------------------------
# Each yields, task by task, forecasts in mm for the hidden gauges: [V, query, hidden, H].


@dataclass
class Fit:
    rows: Rows
    train: np.ndarray  # [N]
    query: np.ndarray  # [N]
    information: str
    horizons: tuple[int, ...]  # positions in HORIZONS
    others: tuple[Rows, ...] = ()
    device: str = "cpu"

    def __post_init__(self):
        self.mean, self.std = spread(self.rows.target[self.train], axis=(0, 2))

    def goal(self, gauges) -> np.ndarray:
        """Standard targets [N, gauges, H] of the wanted horizons."""
        y = self.rows.target[:, gauges][:, :, list(self.horizons)]
        return (y - self.mean[gauges, None]) / self.std[gauges, None]

    def level(self, z, gauges) -> np.ndarray:
        return (z * self.std[gauges, None] + self.mean[gauges, None]).astype(np.float32)


PENALTIES = 10.0 ** np.arange(0, 4.5, 0.5)
WIDTHS, NOISE = (0.1, 0.5, 2.0, 8.0), (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)


def ridge(x, y, train, query, penalties) -> np.ndarray:
    """One linear model per gauge and horizon, on the rows with its targets: [V, query, g, H]."""
    a = np.column_stack([np.ones(len(x)), x])
    free = np.diag(np.r_[0.0, np.ones(x.shape[1])])
    out = np.empty((len(penalties), query.sum(), *y.shape[1:]))
    ok = train[:, None] & np.isfinite(y).all(axis=2)
    patterns, which = np.unique(ok, axis=1, return_inverse=True)
    for n, rows in enumerate(patterns.T):
        same = np.flatnonzero(which.ravel() == n)
        gram, right = a[rows].T @ a[rows], a[rows].T @ y[rows][:, same].reshape(rows.sum(), -1)
        weight = np.linalg.solve(gram + np.reshape(penalties, (-1, 1, 1)) * free, right)
        out[:, :, same] = (a[query] @ weight).reshape(len(penalties), -1, len(same), y.shape[2])
    return out


def linear(fit: Fit, tasks, variants):
    for task in tasks:
        y, out = fit.goal(task.hidden), {}
        for history in {v[0] for v in variants}:
            x = design(fit.rows, task.sensors, fit.information, history, fit.train)
            mine = [v for v in variants if v[0] == history]
            found = ridge(x, y, fit.train, fit.query, [v[1] for v in mine])
            out.update(zip(mine, found))
        yield fit.level(np.stack([out[v] for v in variants]), task.hidden)


def kernel(fit: Fit, tasks, variants):
    """Linear plus Gaussian kernel. Rows without a target take the value of the linear model."""
    for task in tasks:
        y, out = fit.goal(task.hidden), {}
        for history in {v[0] for v in variants}:
            x = design(fit.rows, task.sensors, fit.information, history, fit.train)
            known = y[fit.train]
            known = np.where(
                np.isfinite(known), known, ridge(x, y, fit.train, fit.train, [100.0])[0]
            )
            send = lambda a: torch.as_tensor(a, dtype=torch.float64, device=fit.device)  # noqa: E731
            a, b = send(x[fit.train]), send(x[fit.query])
            goal = send(known.reshape(len(known), -1))
            size = x.shape[1]
            for width in {v[1] for v in variants if v[0] == history}:
                gram, cross = (
                    p @ a.T / size + 1 + torch.exp(-width * torch.cdist(p, a) ** 2 / size)
                    for p in (a, b)
                )
                for v in variants:
                    if v[:2] == (history, width):
                        noisy = gram + v[2] * torch.eye(len(a), dtype=a.dtype, device=a.device)
                        weight = torch.cholesky_solve(goal, torch.linalg.cholesky(noisy))
                        out[v] = (cross @ weight).cpu().numpy().reshape(-1, *y.shape[1:])
        yield fit.level(np.stack([out[v] for v in variants]), task.hidden)


def correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Correlations [columns of a, columns of b] of standard columns, over the rows with both."""
    fa, fb = np.isfinite(a).astype(float), np.isfinite(b).astype(float)
    a, b = np.nan_to_num(a), np.nan_to_num(b)
    return a.T @ b / np.sqrt(np.maximum((a**2).T @ fb * (fa.T @ b**2), 1e-12))


NEIGHBOURS = 5
# Numbers of trees by depth. With 50 rows per leaf, a depth of 12 is almost no limit.
TREES = {3: (150, 300, 600), 6: (75, 150, 300), 12: (50, 100, 150)}


def tree_table(fit: Fit, sensors, order: str, horizon: int) -> np.ndarray:
    """Inputs [N, G, F] with the same meaning in every city: levels in units of each gauge."""
    rows, train = fit.rows, fit.train
    n, gauges = len(rows.at), rows.target.shape[1]
    y = (rows.target[:, :, horizon] - fit.mean) / fit.std
    wide = lambda x: np.broadcast_to(x[:, None], (n, gauges, x.shape[1]))  # noqa: E731
    parts = [wide(rows.clock), hourly(rows, y[:, :, None], train)]
    if fit.information != "sensors":
        rain = standard(rows.rain, train)
        near = rows.local[:, rows.city.rain_near]
        response = correlation(y[train], rain[train][:, [2, 5, 7]])
        parts += [wide(rows.rain), near, np.broadcast_to(response, (n, *response.shape))]
    if fit.information != "rain":
        z = standard(rows.sensors.reshape(n, -1), train).reshape(n, gauges, 4)
        like = correlation(y[train], z[train][:, :, 0])
        rank = -np.abs(like) if order == "correlation" else rows.city.distance[order]
        told = np.full((n, gauges, 5 * NEIGHBOURS + 1), np.nan)
        for g in range(gauges):
            able = sensors[sensors != g]
            able = able[np.argsort(rank[g, able], kind="stable")]
            silent = np.isnan(z[:, able, 0])
            first = able[np.argsort(silent, axis=1, kind="stable")[:, :NEIGHBOURS]]
            value, slope = z[np.arange(n)[:, None], first], like[g, first]
            slope = np.where(np.isfinite(value[:, :, 0]), slope, np.nan)
            block = np.concatenate([value * slope[:, :, None], slope[:, :, None]], axis=2)
            told[:, g, : 5 * first.shape[1]] = block.reshape(n, -1)
            guess, trust = z[:, able, 0] * like[g, able], np.where(silent, 0, like[g, able] ** 2)
            told[:, g, -1] = np.nansum(guess * trust, 1) / np.maximum(trust.sum(1), 1e-9)
        parts.append(told)
    return np.concatenate(parts, axis=2).astype(np.float32)


def hourly(rows: Rows, y: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Training mean of the targets by hour of the day: what is known without any input."""
    hour = rows.city.seconds[rows.at] % 86400 // 3600
    every = np.nanmean(y[train], axis=0)
    table = np.stack([every] * 24)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for h in np.unique(hour[train]):
            mean = np.nanmean(y[train & (hour == h)], axis=0)
            table[h] = np.where(np.isfinite(mean), mean, every)
    return table[hour]


def trees(fit: Fit, tasks, variants):
    """One XGBoost per task and horizon for all gauges; `others` adds cities of equal weight.

    Always on the processor, faster than the video card for tables of this size.
    """
    from xgboost import XGBRegressor

    for number, task in enumerate(tasks):
        out = np.empty(
            (len(variants), fit.query.sum(), len(task.hidden), len(fit.horizons)), np.float32
        )
        for order, depth in {v[:2] for v in variants}:
            for h, horizon in enumerate(fit.horizons):
                tables = [training_table(fit, task.sensors, order, horizon)]
                for other in fit.others:
                    away = Fit(other, *[apart(other, fit)] * 2, fit.information, ())
                    kind = order if order in ("correlation", *other.city.distance) else "straight"
                    who = working_elsewhere(other.target.shape[1], number)
                    tables.append(training_table(away, who, kind, horizon))
                x, y = (np.concatenate(part) for part in zip(*tables))
                weight = np.repeat([1 / len(t[1]) for t in tables], [len(t[1]) for t in tables])
                model = XGBRegressor(
                    n_estimators=max(v[2] for v in variants if v[:2] == (order, depth)),
                    max_depth=depth,
                    learning_rate=0.05,
                    min_child_weight=50,
                    subsample=0.7,
                    colsample_bytree=0.7,
                    random_state=7,
                    device="cpu",
                ).fit(x, y, sample_weight=weight * len(y) / len(tables))
                asked = tree_table(fit, task.sensors, order, horizon)[fit.query][:, task.hidden]
                for n, v in enumerate(variants):
                    if v[:2] == (order, depth):
                        flat = asked.reshape(-1, asked.shape[2])
                        z = model.predict(flat, iteration_range=(0, v[2]))
                        out[n, :, :, h] = z.reshape(asked.shape[:2])
        yield fit.level(out, task.hidden)


def apart(other: Rows, fit: Fit) -> np.ndarray:
    """Training rows of another city, without the storms that overlap one being forecast."""
    asked = fit.rows.city.seconds[fit.rows.city.events[np.unique(fit.rows.event[fit.query])]]
    theirs = other.city.seconds[other.city.events]
    same = (theirs[:, None, 0] <= asked[:, 1]) & (theirs[:, None, 1] >= asked[:, 0])
    return other.training & ~same.any(axis=1)[other.event]


def working_elsewhere(gauges: int, draw: int) -> np.ndarray:
    """Sensors of another city: the same draw of its main size or, in a small one, all gauges."""
    tasks = make_tasks(gauges)
    options = tasks[main_size(tasks)]
    alone = len(options[0].hidden) == 1
    return np.arange(gauges) if alone else options[draw % len(options)].sensors


def training_table(fit: Fit, sensors, order, horizon) -> tuple[np.ndarray, np.ndarray]:
    x = tree_table(fit, sensors, order, horizon)[fit.train]
    y = ((fit.rows.target[:, :, horizon] - fit.mean) / fit.std)[fit.train]
    known = np.isfinite(y)
    return x[known], y[known]


LENGTHS = (300, 600, 900, 1200, 1800, 2400, 3000, 3600, 4500, 6000)  # training steps


class Recurrent(nn.Module):
    """Twelve hours of readings and rain, plus a direct linear path from the last inputs."""

    def __init__(self, width: int, windows: int, gauges: int, horizons: int):
        super().__init__()
        self.gru = nn.GRU(width, 128, batch_first=True)
        self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(128 + width + windows, gauges * horizons)
        self.horizons = horizons

    def forward(self, series, wet):
        state = self.drop(self.gru(series)[0][:, -1])
        return self.out(torch.cat([state, series[:, -1], wet], 1)).unflatten(1, (-1, self.horizons))


def network(fit: Fit, tasks, variants):
    """Mean of three networks that serve any set of sensors; the variants are training lengths."""
    rows, city, device = fit.rows, fit.rows.city, fit.device
    gauges = city.seen.shape[1]
    send = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)  # noqa: E731
    level = (city.seen - fit.mean) / fit.std
    inside = level[rows.at[fit.train]]
    level = np.clip(level, 1.5 * np.nanmin(inside, axis=0), 1.5 * np.nanmax(inside, axis=0))
    drops = np.sqrt(city.rain)
    wet = standard(np.concatenate([rows.rain, rows.local.reshape(len(rows.at), -1)], 1), fit.train)
    if fit.information == "sensors":
        drops, wet = np.zeros_like(drops), np.zeros_like(wet)
    steps = [np.nan_to_num(level), np.isfinite(level), drops, clock(city.seconds)]
    steps, wet = send(np.concatenate(steps, axis=1)), send(wet)
    y = send(fit.goal(np.arange(gauges)))
    at = torch.as_tensor(rows.at, device=device)
    back = torch.arange(1 - MEMORY, 1, device=device)
    sizes = torch.as_tensor(sorted({len(t.sensors) for t in tasks}), device=device)

    def run(net, i, visible):
        x = steps[(at[i, None] + back).clamp(min=0)]
        mask = visible[:, None].float()
        shown = torch.cat([x[..., :gauges] * mask, x[..., gauges : 2 * gauges] * mask], 2)
        return net(torch.cat([shown, x[..., 2 * gauges :]], 2), wet[i])

    asked = torch.as_tensor(np.flatnonzero(fit.query), device=device)
    pool = torch.as_tensor(np.flatnonzero(fit.train), device=device)
    total = [np.zeros((len(variants), len(asked), len(t.hidden), y.shape[2])) for t in tasks]
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = Recurrent(steps.shape[1], wet.shape[1], gauges, y.shape[2]).to(device)
        mean = copy.deepcopy(net).eval()  # running mean of the weights, steadier than the last
        optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        for n in range(1, max(v[0] for v in variants) + 1):
            i = pool[torch.randint(len(pool), (64,), device=device)]
            rank = torch.rand(64, gauges, device=device).argsort(1).argsort(1)
            many = sizes[torch.randint(len(sizes), (64, 1), device=device)]
            visible = rank < many  # and some sensors fall silent, as in the field
            working = visible & (torch.rand(64, gauges, device=device) > 0.1)
            wanted = torch.isfinite(y[i]) & ~visible[:, :, None]
            gap = (run(net, i, working) - torch.nan_to_num(y[i])) * wanted
            optimizer.zero_grad()
            (gap.square().sum() / wanted.sum().clamp(min=1)).backward()
            optimizer.step()
            with torch.no_grad():
                for old, new in zip(mean.parameters(), net.parameters()):
                    old.lerp_(new, max(0.005, 9 / (n + 10)))
            if (n,) in variants:
                for t, task in enumerate(tasks):
                    visible = torch.zeros(gauges, dtype=torch.bool, device=device)
                    visible[torch.as_tensor(task.sensors, device=device)] = True
                    with torch.no_grad():
                        z = [run(mean, p, visible.expand(len(p), -1)) for p in asked.split(512)]
                    z = torch.cat(z).cpu().numpy()[:, task.hidden]
                    total[t][variants.index((n,))] += z / len(SEEDS)
    for task, z in zip(tasks, total):
        yield fit.level(z, task.hidden)


FAMILIES = dict(linear=linear, kernel=kernel, trees=trees, trees_all=trees, network=network)


def variants_of(family: str, city: City, information: str) -> list[tuple]:
    if family == "linear":
        found = itertools.product((False, True), PENALTIES.tolist())
    elif family == "kernel":
        found = itertools.product((False, True), WIDTHS, NOISE)
    elif family == "network":
        found = [(n,) for n in LENGTHS]
    else:
        orders = ("correlation", *(() if information == "rain" else city.distance))
        found = [(o, d, n) for o in orders for d, counts in TREES.items() for n in counts]
    found = list(found)
    # Without sensors there is no history to choose.
    return [v for v in found if v[0] is not True] if information == "rain" else found


# Errors ---------------------------------------------------------------------------------


def event_error(forecast, fit: Fit, gauges, unit) -> np.ndarray:
    """RMSE of each event in units of the gauge's training spread: [V, E, gauges, H]."""
    if not np.isfinite(forecast).all():
        raise ValueError("a forecast is missing")
    target = fit.rows.target[fit.query][:, gauges][:, :, list(fit.horizons)]
    square = ((forecast - target) / unit[gauges, None]) ** 2
    event, out = fit.rows.event[fit.query], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # gauges without a target in the event
        for e in np.unique(event):
            mine = event == e
            enough = np.isfinite(target[mine]).mean(axis=0) >= 0.5
            out.append(np.where(enough, np.sqrt(np.nanmean(square[:, mine], axis=1)), np.nan))
    return np.stack(out, axis=1)


def event_table(cells: np.ndarray) -> np.ndarray:
    """Mean over the hidden gauges of all draws; NaN where fewer than half were measured."""
    known = np.isfinite(cells)
    total = np.where(known, cells, 0).sum(axis=-2) / np.maximum(known.sum(axis=-2), 1)
    return np.where(known.mean(axis=-2) >= 0.5, total, np.nan)


def forecasts(family: str, fit: Fit, tasks, variants):
    """Without sensors every draw is the same problem, solved once for all gauges."""
    if fit.information != "rain":
        yield from FAMILIES[family](fit, tasks, variants)
        return
    everywhere = Task(np.array([], dtype=int), np.arange(fit.rows.target.shape[1]))
    (whole,) = FAMILIES[family](fit, [everywhere], variants)
    for task in tasks:
        yield whole[:, :, task.hidden]


def spread_in_training(rows: Rows) -> np.ndarray:
    return spread(rows.target[rows.training], axis=(0, 2))[1]


AVERAGED = ("linear", "kernel", "trees", "network")


def crossval(family, rows: Rows, others, information, tasks, variants, device):
    """Leave out one block of training events at a time.

    Returns the errors [V, E, H] by number of sensors and the forecasts [tasks, N, hidden] of the
    best variant in the main cell. Trees are compared in that cell only, the rest everywhere.
    """
    main, unit = main_size(tasks), spread_in_training(rows)
    slow = family.startswith("trees")
    horizons = (MAIN,) if slow else tuple(range(len(HORIZONS)))
    asked = [(k, t) for k in tasks if k == main or not slow for t in tasks[k]]
    errors, kept = {k: [] for k, _ in asked}, []
    for events in np.array_split(np.flatnonzero(rows.city.training), BLOCKS):
        query = np.isin(rows.event, events)
        theirs = others if family == "trees_all" else ()
        fit = Fit(rows, rows.training & ~query, query, information, horizons, theirs, device)
        block, mine = {k: [] for k in errors}, []
        parts = forecasts(family, fit, [t for _, t in asked], variants)
        for (k, task), part in zip(asked, parts):
            block[k].append(event_error(part, fit, task.hidden, unit))
            if k == main:
                mine.append(part[:, :, :, horizons.index(MAIN)])
        for k in errors:
            errors[k].append(np.concatenate(block[k], axis=2))
        kept.append(np.stack(mine, axis=1))
    tables = {k: event_table(np.concatenate(e, axis=1)) for k, e in errors.items()}
    best = np.nanmean(tables[main][:, :, horizons.index(MAIN)], axis=1).argmin()
    return tables, np.concatenate(kept, axis=2)[best]


def basis(folder: Path, device: str) -> dict:
    """What a choice depends on; the test refuses anything else."""
    data = {n: digest(folder / f"{n}.npz") for n in SPLIT}
    return dict(code=digest(Path(__file__)), device=device, data=data)


def opened(name: str) -> Path:
    """Mark beside the choice, whatever the run folder, that the test of a city was opened."""
    return CHOICE.with_name(f"real_data_test_{name}.txt")


def refuse_after_test() -> None:
    if found := [n for n in SPLIT if opened(n).exists()]:
        raise SystemExit(f"nothing may change: the test of {', '.join(found)} was already opened")


def choose(folder: Path, run: Path, name: str, device: str) -> None:
    """Compare the candidates by blocks of training events and pick one per set of information."""
    refuse_after_test()
    record = dict(commit=committed(), **basis(folder, device))
    rows = make_rows(load(folder, name))
    others = tuple(make_rows(load(folder, n)) for n in SPLIT if n != name)
    tasks = make_tasks(rows.target.shape[1])
    main, unit = main_size(tasks), spread_in_training(rows)
    for information in INFORMATION:
        found, together = {}, []
        for family in FAMILIES:
            options = variants_of(family, rows.city, information)
            if family == "trees_all":  # as chosen for one city, so that only the data change
                options = [v for v in options if v[:2] == found["trees"]["variant"][:2]]
            path = run / f"choose_{name}_{information}_{family}.npz"
            made = json.dumps([basis(folder, device), options])
            if not path.exists():
                tables, forecast = crossval(
                    family, rows, others, information, tasks, options, device
                )
                tables = {str(k): v for k, v in tables.items()}
                np.savez(path, forecast=forecast, made=made, **tables)
            with np.load(path) as file:
                saved = {k: file[k] for k in file.files}
            if str(saved["made"]) != made:
                raise SystemExit(
                    f"{path} has other code, data, device or variants: use a new folder"
                )
            score = {k: np.nanmean(saved[str(k)], axis=1) for k in tasks if str(k) in saved}
            cell = score[main][:, min(MAIN, score[main].shape[1] - 1)]  # trees have one horizon
            best = int(cell.argmin())
            found[family] = dict(error=float(cell[best]), variant=options[best])
            if family.startswith("trees"):
                found[family]["plan"] = {k: [options[best]] * len(HORIZONS) for k in tasks}
                found[family]["orders"] = {
                    w: options[np.where([v[0] == w for v in options], cell, np.inf).argmin()]
                    for w in sorted({v[0] for v in options})
                }
            else:
                found[family]["plan"] = {
                    k: [options[i] for i in v.argmin(axis=0)] for k, v in score.items()
                }
            print(name, information, family, found[family]["variant"], cell[best], flush=True)
            if family in AVERAGED:
                together.append(saved["forecast"])
        fit = Fit(rows, rows.training, rows.training, information, (MAIN,))
        cells = [
            event_error(z[None, :, :, None], fit, t.hidden, unit)
            for z, t in zip(np.mean(together, axis=0), tasks[main])
        ]
        found["mean"] = dict(error=float(np.nanmean(event_table(np.concatenate(cells, axis=2)))))
        chosen = min(found, key=lambda f: found[f]["error"])
        record[information] = dict(chosen=chosen, families=found)
    (run / f"choice_{name}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")


def freeze(run: Path) -> None:
    """Gather the choices of all cities in the file that must be committed before the test."""
    refuse_after_test()
    cities = {n: json.loads((run / f"choice_{n}.json").read_text("utf-8")) for n in SPLIT}
    if len({json.dumps([c["code"], c["data"]]) for c in cities.values()}) > 1:
        raise SystemExit("the cities were compared with different code or data")
    error = {
        n: {f: v["error"] for f, v in c["both"]["families"].items()} for n, c in cities.items()
    }
    mean = {f: float(np.mean([e[f] for e in error.values()])) for f in next(iter(error.values()))}
    cities["general"] = dict(chosen=min(mean, key=mean.get), error=mean)
    CHOICE.write_text(json.dumps(cities, indent=1) + "\n", encoding="utf-8")


def test(folder: Path, run: Path, name: str, device: str) -> None:
    """Errors [E, cells, H] of every candidate in the test period; it opens once."""
    commit = committed(str(CHOICE))
    choice = json.loads(CHOICE.read_text("utf-8"))[name]
    if opened(name).exists():
        raise SystemExit(f"the test of {name} was already opened")
    if any(choice[k] != v for k, v in basis(folder, device).items()):
        raise SystemExit("the code, the data or the device changed after the choice")
    opened(name).write_text(f"opened with commit {commit}\n", encoding="utf-8")
    rows = make_rows(load(folder, name, test=True))
    others = tuple(make_rows(load(folder, n)) for n in SPLIT if n != name)
    tasks, unit = make_tasks(rows.target.shape[1]), spread_in_training(rows)
    main, cells, kept = main_size(tasks), {}, {}
    everything = [(k, t) for k in tasks for t in tasks[k]]
    whole = tuple(range(len(HORIZONS)))

    def fitted(information, horizons=whole, theirs=()):
        train = rows.training
        return Fit(rows, train, ~train, information, horizons, theirs, device)

    def keep(label, fit, asked, parts):
        for (k, task), part in zip(asked, parts):
            error = event_error(part[None], fit, task.hidden, unit)[0]
            cells.setdefault(f"{label}|{k}", []).append(error)
            if k == main:
                kept.setdefault(label, []).append(part[:, :, min(MAIN, part.shape[2] - 1)])

    fit = fitted("both")
    floor = hourly(rows, rows.target, rows.training)[fit.query]
    own = rows.sensors[fit.query][:, :, :1]
    own = np.where(np.isfinite(own), own, floor)
    for label, table in (("none|hourly mean", floor), ("own|persistence", own)):
        keep(label, fit, everything, [table[:, t.hidden] for _, t in everything])
    for information in INFORMATION:
        together = []
        for family in FAMILIES:
            plan = choice[information]["families"][family]["plan"]
            plan = {int(k): [tuple(v) for v in row] for k, row in plan.items()}
            used = sorted({v for row in plan.values() for v in row})
            fit = fitted(information, theirs=others if family == "trees_all" else ())
            parts = forecasts(family, fit, [t for _, t in everything], used)
            picked = [
                np.stack([p[used.index(v), :, :, h] for h, v in enumerate(plan[k])], axis=2)
                for (k, _), p in zip(everything, parts)
            ]
            print(name, information, family, flush=True)
            keep(f"{information}|{family}", fit, everything, picked)
            if family in AVERAGED:
                together.append(picked)
        mean = [np.mean(p, axis=0) for p in zip(*together)]
        keep(f"{information}|mean", fit, everything, mean)
    for way, option in choice["both"]["families"]["trees"]["orders"].items():
        fit, asked = fitted("both", (MAIN,)), [(main, t) for t in tasks[main]]
        parts = forecasts("trees", fit, tasks[main], [tuple(option)])
        keep(f"both|trees by {way}", fit, asked, [p[0] for p in parts])
    tested = ~rows.city.training
    forecast = {k: np.stack(v).astype(np.float32) for k, v in kept.items()}
    np.savez(run / f"forecast_{name}.npz", **forecast)  # [draws, N, hidden] mm, 30 minutes ahead
    np.savez(
        run / f"test_{name}.npz",
        **{k: np.concatenate(v, axis=1) for k, v in cells.items()},
        start=rows.city.seconds[rows.city.events[tested, 0]],
        gauge=rows.city.gauge,
        spread_mm=unit,
        hidden=np.concatenate([t.hidden for t in tasks[main]]),
        commit=commit,
    )


# Report ---------------------------------------------------------------------------------


def tail(weeks: int) -> float:
    """Each tail of a percentile interval: six comparisons at 95%, widened as Student's t asks."""
    return norm.cdf(-np.sqrt(weeks / (weeks - 1)) * student.ppf(1 - 0.05 / 6 / 2, weeks - 1))


def reading(found: dict) -> str:
    if found["low"] > 0:
        return "adds" if found["estimate"] >= 0.05 else "adds little"
    return "harms" if found["high"] < 0 else "no conclusion"


def contrasts(run: Path, name: str) -> dict:
    """Mean errors in the test and the six paired comparisons, with weeks as the drawn unit."""
    choice = json.loads(CHOICE.read_text("utf-8"))[name]
    with np.load(run / f"test_{name}.npz") as file:
        saved = {k: file[k] for k in file.files}
    cells = {k: v for k, v in saved.items() if "|" in k}  # [E, hidden gauges of all draws, H]
    unit = saved["spread_mm"][saved["hidden"], None]  # the hidden gauges do not change with size
    table = {k: event_table(v) for k, v in cells.items()}  # [E, H]
    tasks = make_tasks(len(saved["gauge"]))
    main, week = main_size(tasks), (saved["start"] // 86400 + 3) // 7
    best = {i: f"{i}|{choice[i]['chosen']}|{main}" for i in INFORMATION}
    pairs = {
        "sensors": (best["rain"], best["both"]),
        "rain": (best["sensors"], best["both"]),
        "sensors against rain": (best["rain"], best["sensors"]),
        "chosen against linear": (f"both|linear|{main}", best["both"]),
        "all cities": (f"both|trees|{main}", f"both|trees_all|{main}"),
        "pipes": (f"both|trees by straight|{main}", f"both|trees by pipe|{main}"),
    }
    reduction = {}
    for label, pair in pairs.items():
        if pair[0] == pair[1] or pair[1] not in table:
            continue
        at = 0 if label == "pipes" else MAIN  # compared at 30 minutes only
        both = np.stack([table[k][:, at] for k in pair], axis=1)
        ok = np.isfinite(both).all(axis=1)
        found = family_bootstrap(
            both[ok],
            week[ok],
            lambda m: 1 - m[:, 1] / m[:, 0],
            tail(len(np.unique(week[ok]))),
            50_000,
        )
        # Of the draws, or of the gauges hidden one by one, how many have the smaller error.
        parts = [np.split(cells[k][:, :, at : at + 1], len(tasks[main]), axis=1) for k in pair]
        old, new = ([np.nanmean(event_table(x)) for x in part] for part in parts)
        found["better_in"] = f"{sum(np.less(new, old))} of {len(new)}"
        reduction[label] = dict(reading=reading(found), **found)
    return dict(
        chosen={i: choice[i]["chosen"] for i in INFORMATION},
        events=int(np.isfinite(table[best["both"]][:, MAIN]).sum()),
        errors={k: np.nanmean(v, axis=0).round(4).tolist() for k, v in table.items()},
        errors_mm={
            k: np.nanmean(event_table(v * unit), axis=0).round(1).tolist() for k, v in cells.items()
        },
        reduction=reduction,
    )


def committed(*more: str) -> str:
    """Commit of the rules and code; refuses to compute an error with changes outside it."""

    def git(*args):
        quiet = ("-c", "maintenance.auto=false", "-c", "gc.auto=0")
        command = ["git", "-C", str(ROOT), *quiet, *args]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()

    if changes := git("status", "--porcelain", "--", *RULES, *more):
        raise SystemExit(f"commit these files before computing any error:\n{changes}")
    return git("rev-parse", "HEAD")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("choose", "freeze", "test", "report"))
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("cities", nargs="*", default=list(SPLIT))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    args.run.mkdir(parents=True, exist_ok=True)
    if args.stage == "freeze":
        freeze(args.run)
    elif args.stage == "report":
        found = {n: contrasts(args.run, n) for n in args.cities}
        (args.run / "report.json").write_text(json.dumps(found, indent=1), encoding="utf-8")
        print(json.dumps(found, indent=1))
    else:
        for name in args.cities:
            {"choose": choose, "test": test}[args.stage](args.data, args.run, name, args.device)


if __name__ == "__main__":
    main()
