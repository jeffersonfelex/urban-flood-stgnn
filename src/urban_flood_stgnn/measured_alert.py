"""Warnings of high levels with a limit tuned on the training period: docs/alert_protocol.md.

    python -m urban_flood_stgnn.measured_alert explore DATA_FOLDER RUN_FOLDER
    python -m urban_flood_stgnn.measured_alert confirm DATA_FOLDER NEW_FOLDER

`explore` reads the forecasts already saved by `measured choose` and `measured test` and trains
nothing. `confirm` fits the frozen models to the years before that study and opens them once.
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
from .hybrid import digest
from .matched_run import family_bootstrap
from .measured_extra import RARE, judged, tested

GRID = tuple(range(80, 100))  # percentiles of the model's own forecasts in training
WANTED = 0.8  # recall of the sensitive warning in training
PROTOCOL = "docs/alert_protocol.md"
EARLIER = {  # file, city whose frozen models are used, start of the test
    "bellinge_old": ("bellinge", "2013-01-01"),
    "lombardia_old": ("lombardia", "2017-01-01"),
}
OPENED = m.ROOT / "docs" / "alert_confirmation_opened.txt"
OWN = "last reading"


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


def by_event(high, warned, known, event) -> np.ndarray:
    """Pairs of event and gauge, by event: with a high level, warned up to the first one, without
    any, and warned without any: [E, 4]."""
    found = []
    for e in np.unique(event):
        k = event == e
        up, alarm = high[k], warned[k] & known[k]
        rise = up.any(axis=0)
        first = np.where(rise, up.argmax(axis=0), -1)
        early = (alarm & (np.arange(len(up))[:, None] <= first)).any(axis=0)
        calm = known[k].any(axis=0) & ~rise
        found.append([rise.sum(), early.sum(), calm.sum(), (alarm.any(axis=0) & calm).sum()])
    return np.array(found, float)


def summary(high, warned, known, event) -> tuple[dict, np.ndarray, np.ndarray]:
    table, pairs = counts(high, warned, known, event), by_event(high, warned, known, event)
    hit, false, missed = table.sum(axis=0)
    names = ("with_high", "warned_in_time", "without_high", "false")
    found = dict(
        csi=float(csi(table.sum(axis=0))),
        recall=hit / max(hit + missed, 1),
        precision=hit / (hit + false) if hit + false else None,
        hit=hit,
        false=false,
        missed=missed,
        events=dict(zip(names, pairs.sum(axis=0).tolist())),
    )
    return found, table, pairs


def interval(table: np.ndarray, week: np.ndarray, statistic) -> dict:
    """95% interval by weeks of a difference that is good when positive."""
    weeks = len(np.unique(week))
    tail = norm.cdf(-np.sqrt(weeks / (weeks - 1)) * student.ppf(0.975, weeks - 1))
    found = family_bootstrap(table, week, statistic, tail, 50_000)
    reading = "better" if found["low"] > 0 else "worse" if found["high"] < 0 else "no conclusion"
    return dict(reading=reading, **found)


def gain(new: np.ndarray, old: np.ndarray, week: np.ndarray) -> dict:
    """CSI of the new warning minus that of the old one."""
    both = np.concatenate([new, old], axis=1)
    return interval(both, week, lambda x: csi(x[:, :3]) - csi(x[:, 3:]))


def notice(new: np.ndarray, old: np.ndarray, week: np.ndarray) -> dict:
    """Share of the rises to a high level that were warned in time: new minus old."""
    table = np.stack([new[:, 1], old[:, 1], new[:, 0]], axis=1)
    return interval(table, week, lambda x: (x[:, 0] - x[:, 1]) / np.maximum(x[:, 2], 1e-9))


def training_forecast(run: Path, name: str, model: str) -> np.ndarray:
    """Forecasts [N, C] of the training events, each by a model that did not see its block."""
    parts = []
    for family in m.AVERAGED if model == "mean" else (model,):
        with np.load(run / f"choose_{name}_both_{family}.npz") as file:
            parts.append(np.concatenate(list(file["forecast"]), axis=1))
    return np.mean(parts, axis=0)


def own_reading(rows: m.Rows, which: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    """What the gauge would tell if it were still there, completed as in `measured.test`."""
    floor = m.hourly(rows, rows.target, rows.training)[which][:, hidden, m.MAIN]
    now = rows.sensors[which][:, hidden, 0]
    return np.where(np.isfinite(now), now, floor)


def judge(before: np.ndarray, x: dict, forecasts: dict) -> dict:
    """`before` has the training truth; `forecasts`, by model, the training and test forecasts."""
    truth, event, limit = x["truth"], x["event"], x["limit"]
    high, known = truth > limit, np.isfinite(truth)
    found, pairs = {}, {}
    for model, (early, late) in forecasts.items():
        tuned = tune(before, early, limit)
        limits = dict(
            current=limit,
            tuned=tuned["levels"][tuned["tuned"]],
            sensitive=tuned["levels"][tuned["sensitive"]],
        )
        parts = {k: summary(high, late > v, known, event) for k, v in limits.items()}
        pairs[model] = parts["tuned"][2]
        found[model] = dict(
            percentile={k: GRID[tuned[k]] for k in ("tuned", "sensitive")},
            **{k: v[0] for k, v in parts.items()},
            gain=gain(parts["tuned"][1], parts["current"][1], x["week"]),
        )
    for model in found:
        if model != OWN:  # both with a tuned limit
            found[model]["notice_against_own"] = notice(pairs[model], pairs[OWN], x["week"])
    return found


def warnings_of(x: dict, forecasts: dict) -> dict:
    rows, hidden = x["rows"], x["hidden"]
    training = rows.training
    before = judged(rows.target[training][:, hidden, m.MAIN], rows.event[training])
    own = tuple(own_reading(rows, w, hidden) for w in (training, ~training))
    return judge(before, x, {**forecasts, OWN: own})


def explore(folder: Path, run: Path, name: str) -> dict:
    x = tested(folder, run, name)
    models = dict.fromkeys((x["choice"]["both"]["chosen"], "linear"))
    return warnings_of(
        x, {k: (training_forecast(run, name, k), x["forecast"][f"both|{k}"]) for k in models}
    )


def refit(rows: m.Rows, choice: dict, device: str) -> dict:
    """By model, forecasts [N, C] of the training events, left out by blocks, and of the test."""
    tasks = m.make_tasks(rows.target.shape[1])
    main, found = m.main_size(tasks), {}
    for family in m.AVERAGED:
        variant = tuple(choice["both"]["families"][family]["variant"])
        _, early = m.crossval(family, rows, (), "both", {main: tasks[main]}, [variant], device)
        horizons = (m.MAIN,) if family == "trees" else tuple(range(len(m.HORIZONS)))
        fit = m.Fit(rows, rows.training, ~rows.training, "both", horizons, (), device)
        late = [
            part[0][:, :, horizons.index(m.MAIN)]
            for part in m.forecasts(family, fit, tasks[main], [variant])
        ]
        found[family] = np.concatenate(list(early), axis=1), np.concatenate(late, axis=1)
        print(family, flush=True)
    found["mean"] = tuple(np.mean([found[f][i] for f in m.AVERAGED], axis=0) for i in (0, 1))
    return found


def confirm(folder: Path, run: Path, name: str, device: str) -> dict:
    source, split = EARLIER[name]
    m.SPLIT[name] = split  # measured.py stays as it was when its tests were opened
    choice = json.loads(m.CHOICE.read_text("utf-8"))[source]
    rows = m.make_rows(m.load(folder, name, test=True))
    tasks, training = m.make_tasks(rows.target.shape[1]), rows.training
    main = m.main_size(tasks)
    hidden = np.concatenate([t.hidden for t in tasks[main]])
    event, unit = rows.event[~training], m.spread_in_training(rows)
    level = rows.target[training][:, :, m.MAIN]
    forecasts = refit(rows, choice, device)
    np.savez(
        run / f"alert_{name}.npz",
        **{f"{k}|{w}": z for k, v in forecasts.items() for w, z in zip(("before", "after"), v)},
    )
    x = dict(
        rows=rows,
        hidden=hidden,
        event=event,
        week=(rows.city.seconds[rows.city.events[np.unique(event), 0]] // 86400 + 3) // 7,
        truth=judged(rows.target[~training][:, hidden, m.MAIN], event),
        limit=np.nanpercentile(level, RARE, axis=0)[hidden],
    )
    fit = m.Fit(rows, training, ~training, "both", (m.MAIN,))
    known = {**{k: v[1] for k, v in forecasts.items()}, OWN: own_reading(rows, ~training, hidden)}
    error = {
        k: float(
            np.nanmean(m.event_table(m.event_error(z[None, :, :, None], fit, hidden, unit)[0]))
        )
        for k, z in known.items()
    }
    return dict(
        data=digest(folder / f"{name}.npz"),
        gauges=rows.city.gauge.tolist(),
        events=dict(training=int(rows.city.training.sum()), test=int((~rows.city.training).sum())),
        error=error,
        models=warnings_of(x, {k: forecasts[k] for k in ("mean", "linear")}),
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("explore", "confirm"))
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", default="cuda" if m.torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    record = dict(commit=m.committed(PROTOCOL, str(m.CHOICE)))
    if args.stage == "explore":
        path = args.run / "alert.json"
        record["cities"] = {n: explore(args.data, args.run, n) for n in m.SPLIT}
    else:
        if OPENED.exists():
            raise SystemExit("these years were already opened")
        OPENED.write_text(f"opened with commit {record['commit']}\n", encoding="utf-8")
        args.run.mkdir(parents=True, exist_ok=True)
        path = args.run / "alert_confirmation.json"
        record["device"] = args.device
        record["cities"] = {n: confirm(args.data, args.run, n, args.device) for n in EARLIER}
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
