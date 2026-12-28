"""Warnings of high levels with a limit tuned on the training period: docs/alert_protocol.md.

    python -m urban_flood_stgnn.measured_alert DATA_FOLDER RUN_FOLDER

Reads the forecasts already saved by `measured choose` and `measured test`; trains nothing.
Shapes: N emissions, E events, C hidden gauges of all draws side by side.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm
from scipy.stats import t as student

from . import measured as m
from .matched_run import family_bootstrap
from .measured_extra import judged, tested

GRID = tuple(range(80, 100))  # percentiles of the model's own forecasts in training
WANTED = 0.8  # recall of the sensitive warning in training
PROTOCOL = "docs/alert_protocol.md"


def counts(high, warned, known, event) -> np.ndarray:
    """Hits, false warnings and missed high levels of each event: [E, 3]."""
    pairs = (high & warned, ~high & warned & known, high & ~warned)
    return np.array([[p[event == e].sum() for p in pairs] for e in np.unique(event)], float)


def csi(x: np.ndarray) -> np.ndarray:
    return x[..., 0] / np.maximum(x[..., :3].sum(axis=-1), 1e-9)


def tune(truth, forecast, limit) -> dict:
    """Percentiles of the training forecasts [N, C] above which to warn, and the levels in mm."""
    high, known, table = truth > limit, np.isfinite(truth), []
    levels = np.percentile(forecast, GRID, axis=0)  # [Q, C]
    for level in levels:
        table.append(counts(high, forecast > level, known, np.zeros(len(truth))).ravel())
    table = np.array(table)
    recall = table[:, 0] / np.maximum(table[:, 0] + table[:, 2], 1)
    best = len(GRID) - 1 - int(csi(table)[::-1].argmax())  # of equal ones, the fewest warnings
    enough = np.flatnonzero(recall >= WANTED)
    return dict(tuned=best, sensitive=int(enough[-1]) if len(enough) else 0, levels=levels)


def by_event(high, warned, known, event) -> dict:
    """Pairs of event and gauge: warned up to the first high level, or warned without any."""
    seen, early, calm, false = 0, 0, 0, 0
    for e in np.unique(event):
        k = event == e
        for c in np.flatnonzero(known[k].any(axis=0)):
            up, alarm = high[k, c], warned[k, c] & known[k, c]
            if up.any():
                seen, early = seen + 1, early + bool(alarm[: up.argmax() + 1].any())
            else:
                calm, false = calm + 1, false + bool(alarm.any())
    return dict(with_high=seen, warned_in_time=early, without_high=calm, false=false)


def summary(high, warned, known, event) -> tuple[dict, np.ndarray]:
    table = counts(high, warned, known, event)
    hit, false, missed = table.sum(axis=0)
    found = dict(
        csi=float(csi(table.sum(axis=0))),
        recall=hit / max(hit + missed, 1),
        precision=hit / (hit + false) if hit + false else None,
        hit=hit,
        false=false,
        missed=missed,
        events=by_event(high, warned, known, event),
    )
    return found, table


def gain(new: np.ndarray, old: np.ndarray, week: np.ndarray) -> dict:
    """CSI of the new warning minus that of the old one, with a 95% interval by weeks."""
    weeks = len(np.unique(week))
    tail = norm.cdf(-np.sqrt(weeks / (weeks - 1)) * student.ppf(0.975, weeks - 1))
    found = family_bootstrap(
        np.concatenate([new, old], axis=1),
        week,
        lambda x: csi(x[..., :3]) - csi(x[..., 3:]),
        tail,
        50_000,
    )
    reading = "better" if found["low"] > 0 else "worse" if found["high"] < 0 else "no conclusion"
    return dict(reading=reading, **found)


def training_forecast(run: Path, name: str, model: str) -> np.ndarray:
    """Forecasts [N, C] of the training events, each by a model that did not see its block."""
    parts = []
    for family in m.AVERAGED if model == "mean" else (model,):
        with np.load(run / f"choose_{name}_both_{family}.npz") as file:
            parts.append(np.concatenate(list(file["forecast"]), axis=1))
    return np.mean(parts, axis=0)


def judge(train: dict, test: dict, forecasts: dict, week: np.ndarray, limit) -> dict:
    """`forecasts` has, by model, the training and the test forecasts."""
    truth, event = test["truth"], test["event"]
    high, known = truth > limit, np.isfinite(truth)
    found = {}
    for model, (before, after) in forecasts.items():
        tuned = tune(train["truth"], before, limit)
        limits = dict(
            current=limit,
            tuned=tuned["levels"][tuned["tuned"]],
            sensitive=tuned["levels"][tuned["sensitive"]],
        )
        parts = {k: summary(high, after > v, known, event) for k, v in limits.items()}
        found[model] = dict(
            percentile={k: GRID[tuned[k]] for k in ("tuned", "sensitive")},
            **{k: v[0] for k, v in parts.items()},
            gain=gain(parts["tuned"][1], parts["current"][1], week),
        )
    return found


def city(folder: Path, run: Path, name: str) -> dict:
    x = tested(folder, run, name)
    rows = x["rows"]
    training = rows.training
    truth = judged(rows.target[training][:, x["hidden"], m.MAIN], rows.event[training])
    models = dict.fromkeys((x["choice"]["both"]["chosen"], "linear"))
    forecasts = {k: (training_forecast(run, name, k), x["forecast"][f"both|{k}"]) for k in models}
    high, known = x["truth"] > x["limit"], np.isfinite(x["truth"])
    own = x["forecast"]["own|persistence"] > x["limit"]
    return dict(
        chosen=next(iter(models)),
        models=judge(dict(truth=truth), x, forecasts, x["week"], x["limit"]),
        own=summary(high, own, known, x["event"])[0],
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args(argv)
    commit = m.committed(PROTOCOL)
    found = {n: city(args.data, args.run, n) for n in m.SPLIT}
    text = json.dumps(dict(commit=commit, cities=found), indent=1)
    (args.run / "alert.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
