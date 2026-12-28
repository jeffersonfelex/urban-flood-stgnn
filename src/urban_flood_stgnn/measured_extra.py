"""Complementary measures of the measured-data study: docs/real_data_protocol.md.

They read the 30-minute forecasts saved by `measured test` and do not decide which model is best.

    python -m urban_flood_stgnn.measured_extra DATA_FOLDER RUN_FOLDER [CITY ...]

Shapes: N emissions, E events, C hidden gauges of all draws side by side.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import norm, rankdata
from scipy.stats import t as student
from sklearn.metrics import average_precision_score

from . import measured as m
from .hybrid import digest
from .matched_run import family_bootstrap

RARE = 95  # percentile of the training events above which a level calls for a warning
WINDOWS = ("15 min", "30 min", "1 h", "2 h", "3 h", "6 h", "12 h", "24 h", "3 d", "7 d")
CLOCK, RAIN, NEAR, RESPONSE = 6, 10, 2, 3  # columns of `measured.tree_table`, in this order


def judged(truth: np.ndarray, event: np.ndarray) -> np.ndarray:
    """Targets [N, C] of the pairs that count in the main error; NaN in the others."""
    out = np.full(truth.shape, np.nan)
    for e in np.unique(event):
        mine = event == e
        enough = np.isfinite(truth[mine]).mean(axis=0) >= 0.5
        if enough.mean() >= 0.5:
            out[mine] = np.where(enough, truth[mine], np.nan)
    return out


def area(score: np.ndarray, high: np.ndarray) -> float:
    """ROC-AUC: chance that a high level gets the larger forecast."""
    many, few = high.sum(), (~high).sum()
    if not many or not few:
        return np.nan
    return (rankdata(score)[high].sum() - many * (many + 1) / 2) / (many * few)


def rare_area(score: np.ndarray, high: np.ndarray) -> float:
    """PR-AUC: mean precision as the limit falls; without skill, the share of high levels."""
    return average_precision_score(high, score) if 0 < high.sum() < len(high) else np.nan


def measures(truth, forecast, event, limit, unit) -> tuple[dict, np.ndarray, np.ndarray]:
    """Summary of one model, its peak error by event [E] and its warnings by event [E, 4]."""
    known = np.isfinite(truth)
    value = np.where(known, forecast, np.nan)
    high, warned = truth > limit, value > limit
    peak, counts = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # gauges without a target
        nse = 1 - np.nansum((value - truth) ** 2, 0) / np.nansum(
            (truth - np.nanmean(truth, 0)) ** 2, 0
        )
        for e in np.unique(event):
            k = event == e
            # At the time of the observed peak: a forecast that arrives late is wrong there.
            top = np.where(known[k], truth[k], -np.inf).argmax(axis=0)
            peak.append((value - truth)[k][top, np.arange(truth.shape[1])])
            pairs = [(high, warned), (~high, warned), (high, ~warned), (~high, ~warned)]
            counts.append([(a[k] & b[k] & known[k]).sum() for a, b in pairs])
        peak, counts = np.stack(peak), np.array(counts, float)
        size = np.nanmean(np.abs(peak), axis=1)
        hit, false, missed, quiet = counts.sum(axis=0)
        gauges = [(value[known[:, c], c], high[known[:, c], c]) for c in range(truth.shape[1])]
        found = dict(
            nse_quartiles=np.nanpercentile(nse, (25, 50, 75)).round(3).tolist(),
            peak_mm=float(np.nanmean(size)),
            peak_relative=float(np.nanmean(np.nanmean(np.abs(peak) / unit, axis=1))),
            peak_bias_mm=float(np.nanmean(np.nanmean(peak, axis=1))),
            recall=hit / max(hit + missed, 1),
            precision=hit / (hit + false) if hit + false else None,
            f1=2 * hit / max(2 * hit + false + missed, 1),
            csi=hit / max(hit + false + missed, 1),
            auc=float(np.nanmean([area(*g) for g in gauges])),
            pr_auc=float(np.nanmean([rare_area(*g) for g in gauges])),
            pr_auc_without_skill=float(np.nanmean([rare_area(0 * z, h) for z, h in gauges])),
            matrix=dict(hit=hit, false=false, missed=missed, quiet=quiet),
        )
    return found, size, counts


def against_linear(chosen, linear, week) -> dict:
    """Chosen model against the linear one, 95% intervals by weeks, descriptive."""
    ok = np.isfinite(chosen[0]) & np.isfinite(linear[0])
    weeks = len(np.unique(week[ok]))
    tail = norm.cdf(-np.sqrt(weeks / (weeks - 1)) * student.ppf(0.975, weeks - 1))

    def interval(table, statistic):
        return family_bootstrap(table[ok], week[ok], statistic, tail, 50_000)

    def csi(x):
        return x[:, 0] / np.maximum(x[:, 0] + x[:, 1] + x[:, 2], 1e-9)

    return dict(
        peak_reduction=interval(
            np.stack([linear[0], chosen[0]], axis=1), lambda x: 1 - x[:, 1] / x[:, 0]
        ),
        csi_gain=interval(
            np.concatenate([chosen[1], linear[1]], axis=1), lambda x: csi(x) - csi(x[:, 4:])
        ),
    )


def refit(fit: m.Fit, sensors, option):
    """The XGBoost of `measured.trees` in the main horizon, kept to read its gain."""
    from xgboost import XGBRegressor

    order, depth, count = option
    x, y = m.training_table(fit, sensors, order, m.MAIN)
    return XGBRegressor(
        n_estimators=count,
        max_depth=depth,
        learning_rate=0.05,
        min_child_weight=50,
        subsample=0.7,
        colsample_bytree=0.7,
        random_state=7,
        device="cpu",
    ).fit(x, y)


def rain_memory(rows: m.Rows, choice: dict) -> dict:
    """Share of the total gain of XGBoost by input, fitted on the training period alone."""
    tasks, found = m.make_tasks(rows.target.shape[1]), {}
    for information in ("rain", "both"):
        fit = m.Fit(rows, rows.training, rows.training, information, (m.MAIN,))
        option = choice[information]["families"]["trees"]["variant"]
        draws = tasks[m.main_size(tasks)] if information == "both" else tasks[max(tasks)][:1]
        shares = []
        for task in draws:
            gain = np.zeros(CLOCK + RAIN + NEAR + RESPONSE + 5 * m.NEIGHBOURS + 1)
            booster = refit(fit, task.sensors, option).get_booster()
            for name, value in booster.get_score(importance_type="total_gain").items():
                gain[int(name[1:])] = value
            shares.append(gain / gain.sum())
        share = np.mean(shares, axis=0)
        rain = share[CLOCK : CLOCK + RAIN].copy()
        rain[[2, 4]] += share[CLOCK + RAIN : CLOCK + RAIN + NEAR]  # nearest rain gauge, 1 h and 3 h
        told = share[CLOCK + RAIN + NEAR + RESPONSE :].sum()
        found[information] = dict(
            rain=float(rain.sum()),
            sensors=float(told),
            other=float(1 - rain.sum() - told),
            rain_by_window=dict(zip(WINDOWS, (rain / rain.sum()).round(4).tolist())),
        )
    return found


def tested(folder: Path, run: Path, name: str) -> dict:
    """Forecasts of the opened test and what is needed to judge them, in the main cell."""
    with np.load(run / f"forecast_{name}.npz") as file:
        # First: without this file the test period is not even loaded.
        forecast = {k: np.concatenate(list(file[k]), axis=1) for k in file.files}
    choice = json.loads(m.CHOICE.read_text("utf-8"))[name]
    rows = m.make_rows(m.load(folder, name, test=True))
    tasks, training = m.make_tasks(rows.target.shape[1]), rows.training
    hidden = np.concatenate([t.hidden for t in tasks[m.main_size(tasks)]])
    event = rows.event[~training]
    level = rows.target[training][:, :, m.MAIN]
    return dict(
        rows=rows,
        choice=choice,
        chosen=f"both|{choice['both']['chosen']}",
        forecast=forecast,  # [N, C] mm by model
        hidden=hidden,  # [C]
        event=event,  # [N]
        week=(rows.city.seconds[rows.city.events[np.unique(event), 0]] // 86400 + 3) // 7,  # [E]
        truth=judged(rows.target[~training][:, hidden, m.MAIN], event),
        limit=np.nanpercentile(level, RARE, axis=0)[hidden],
        unit=m.spread_in_training(rows)[hidden],
    )


def city(folder: Path, run: Path, name: str) -> dict:
    x = tested(folder, run, name)
    truth, best = x["truth"], x["chosen"]
    found = {
        k: measures(truth, z, x["event"], x["limit"], x["unit"]) for k, z in x["forecast"].items()
    }
    return dict(
        forecast=digest(run / f"forecast_{name}.npz"),
        chosen=best,
        high_share=float((truth > x["limit"]).sum() / np.isfinite(truth).sum()),
        models={k: v[0] for k, v in found.items()},
        against_linear=None
        if best == "both|linear"
        else against_linear(found[best][1:], found["both|linear"][1:], x["week"]),
        gain=rain_memory(x["rows"], x["choice"]),
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("cities", nargs="*", default=list(m.SPLIT))
    args = parser.parse_args(argv)
    commit = m.committed(str(m.CHOICE))
    found = {n: city(args.data, args.run, n) for n in args.cities}
    text = json.dumps(dict(commit=commit, cities=found), indent=1)
    (args.run / "extra.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
