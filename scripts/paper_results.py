"""Tables and figures of the full paper, rebuilt from the small files in paper/results.

    python scripts/paper_results.py
    python scripts/paper_results.py --collect MATCHED_RUN MEASURED_RUN ALERT_RUN DATA_FOLDER

The first form needs no dataset and trains nothing. `--collect` refreshes paper/results from the
run folders. Tables go to paper/tables as .tex and .csv, figures to paper/figures as .pdf and .png.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import runpy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "paper" / "results"
CELL = "|1%|0.25"
CITIES = dict(
    blue_heart="Eastbourne", uwo="Fehraltorf", bellinge="Odense", lombardia="Milan (rivers)"
)
MONITORED = dict(blue_heart="Sewers", uwo="Sewers", bellinge="Sewers", lombardia="Urban rivers")
METHODS = dict(
    climatology="Climatology",
    idw="Inverse distance weighting",
    rain_only="XGBoost, rainfall only",
    xgb_near_norain="XGBoost, sensors only",
    xgb_near="XGBoost, rainfall and sensors",
    xgb_graph="XGBoost, rainfall, sensors and network",
    global_pod="Modal regression (POD)",
    global_ridge_norain="Ridge, sensors only",
    global_ridge="Ridge, rainfall and sensors",
    no_messages="Graph network without messages",
    graph_rewired="Graph network, rewired pipes",
    graph_near="Graph network, nearby manholes linked",
    graph_real="Graph network, real pipes",
)
COMPARISONS = {
    "sensors": "Sensors, given rainfall",
    "rain": "Rainfall, given sensors",
    "sensors against rain": "Sensors instead of rainfall",
    "chosen against linear": "Selected model instead of linear",
    "all cities": "Training on four cities instead of one",
    "pipes": "Neighbours along pipes instead of straight lines",
}
READINGS = {
    "adds": "adds",
    "adds little": "adds little",
    "harms": "harms",
    "hinders": "hinders",
    "no conclusion": "inconclusive",
    "inconclusive": "inconclusive",
}
INK, GREY, BLUE = "#191919", "#666666", "#257de0"


# Small files ----------------------------------------------------------------------------


def site(x: dict) -> dict:
    """What was measured in one city; `x` comes from `measured_extra.tested`."""
    from urban_flood_stgnn import measured as m

    city, start = x["rows"].city, np.datetime64(m.SPLIT[x["rows"].city.name], "s").astype(np.int64)

    def months(*ends):
        return " to ".join(np.datetime64(int(s), "s").item().strftime("%b %Y") for s in ends)

    return dict(
        training=months(city.seconds[0] - 900, start - 1),  # each step is named by its end
        test=months(start, city.seconds[-1] - 900),
        gauges=len(city.gauge),
        rain_gauges=city.rain.shape[1],
        sensors=m.main_size(m.make_tasks(len(city.gauge))),
        pipes="pipe" in city.distance,
        training_events=int(city.training.sum()),
        test_events=int((~city.training).sum()),
    )


def median_event(x: dict) -> dict:
    """The event drawn in the figure, picked by a rule that ignores how good it looks.

    Among the pairs of event and hidden gauge with a high level, the one whose error with the
    selected model is the median (of an even number, the smaller of the two in the middle).
    """
    from urban_flood_stgnn import measured as m

    truth, forecast, found = x["truth"], x["forecast"][x["chosen"]], []
    for e in np.unique(x["event"]):
        k = x["event"] == e
        for c in np.flatnonzero((truth[k] > x["limit"]).any(axis=0)):
            gap = (forecast[k, c] - truth[k, c]) / x["unit"][c]
            found.append((float(np.sqrt(np.nanmean(gap**2))), int(e), int(c)))
    error, e, c = sorted(found)[(len(found) - 1) // 2]
    k, city = x["event"] == e, x["rows"].city
    at = x["rows"].at[~x["rows"].training][k] + m.HORIZONS[m.MAIN]
    first = city.events[e, 0]
    return dict(
        pairs=len(found),
        gauge=str(city.gauge[x["hidden"][c]]),
        start=str(np.datetime64(int(city.seconds[first]), "s")),
        error=round(error, 4),
        limit_mm=round(float(x["limit"][c])),
        hours=((at - first) / 4).tolist(),
        measured_mm=[None if np.isnan(v) else round(float(v)) for v in truth[k, c]],
        forecast_mm=[round(float(v)) for v in forecast[k, c]],
    )


def collect(matched: Path, measured: Path, alert: Path, data: Path) -> None:
    from urban_flood_stgnn.measured_extra import tested

    def save(name, found):
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / name).write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")

    for path in (matched / "decision.json", matched / "contrasts.json", matched / "near/near.json"):
        save(f"matched_{path.name}", load(path))
    save("matched_map.json", map_script()["collect"](matched))
    for name in ("report", "extra", "alert"):
        save(f"measured_{name}.json", load(measured / f"{name}.json"))
    save("measured_alert_confirmation.json", load(alert / "alert_confirmation.json"))
    cities = {n: tested(data, measured, n) for n in CITIES}
    save("measured_sites.json", {n: site(x) for n, x in cities.items()})
    save("measured_events.json", {n: median_event(x) for n, x in cities.items()})


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def map_script() -> dict:
    return runpy.run_path(str(ROOT / "scripts" / "matched_map.py"))


# Tables ---------------------------------------------------------------------------------


def table(out: Path, name: str, caption: str, head: list[str], rows: list[list[str]]) -> None:
    with (out / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([head, *rows])

    def tex(cell: str) -> str:
        return re.sub(r"-(?=\d)", "$-$", cell.replace("%", r"\%"))

    lines = [
        "% Generated by scripts/paper_results.py; do not edit by hand.",
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{tex(caption)}}}",
        rf"\label{{tab:{name}}}",
        rf"\begin{{tabular}}{{l{'r' * (len(head) - 1)}}}",
        r"\toprule",
        " & ".join(map(tex, head)) + r" \\",
        r"\midrule",
        *(" & ".join(map(tex, row)) + r" \\" for row in rows),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (out / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")


def span(found: dict, scale: float, digits: int, unit: str = "") -> str:
    middle, low, high = (scale * found[k] for k in ("estimate", "low", "high"))
    return f"{middle:+.{digits}f}{unit} [{low:.{digits}f}; {high:.{digits}f}]"


def matched_tables(out: Path) -> None:
    decision, contrasts, near = (
        load(RESULTS / f"matched_{n}.json")["outcomes"] for n in ("decision", "contrasts", "near")
    )
    error = {}
    for o in "ab":
        error[o] = dict(contrasts[o]["rmse_cm"])
        for found in (decision, near):
            for k, v in found[o]["rmse_cm"].items():
                k = k.removesuffix(CELL)
                if abs(error[o].setdefault(k, v) - v) > 1e-9:
                    raise SystemExit(f"{k}: two result files disagree")
    events = [decision[o]["reduction_vs_best_simple"]["events"] for o in "ab"]
    table(
        out,
        "matched_errors",
        "Simulations: RMSE (cm) 30 min ahead at nodes without a sensor, with sensors at 1% of the "
        "nodes and a rainfall error of 25%. Mean of the events.",
        ["Method", f"All nodes ({events[0]} events)", f"Model 2 drainage ({events[1]} events)"],
        [[name, *(f"{error[o][k]:.2f}" for o in "ab")] for k, name in METHODS.items()],
    )
    rows = [
        [f"XGBoost: removing {name}, RMSE increase"]
        + [
            f"{span(contrasts[o]['contributions'][k], 100, 1, '%')}, "
            f"{READINGS[contrasts[o]['contributions'][k]['reading']]}"
            for o in "ab"
        ]
        for k, name in dict(
            sensors="sensors", rain="rainfall", network="network attributes"
        ).items()
    ]
    rows.append(
        ["Graph network against ridge, RMSE reduction"]
        + [span(decision[o]["reduction_vs_best_simple"], 100, 1, "%") for o in "ab"]
    )
    for label, source, key in (
        ("Real pipes minus no messages, cm", decision, "difference_vs_no_messages_m"),
        ("Real pipes minus rewired pipes, cm", decision, "difference_vs_rewired_m"),
        ("Real pipes minus nearby manholes, cm", near, "real_minus_near_m"),
        ("Nearby manholes minus rewired pipes, cm", near, "near_minus_rewired_m"),
    ):
        rows.append([label, *(span(source[o][key], 100, 2) for o in "ab")])
    table(
        out,
        "matched_comparisons",
        "Simulations: paired comparisons in the same cell, with intervals from resampled storm "
        "families (99.6% for XGBoost, 97.5% for the graph network). By our rule, 18 of the 36 "
        "graph trainings did not converge.",
        ["Comparison", "All nodes", "Model 2 drainage"],
        rows,
    )


def measured_tables(out: Path) -> None:
    report, extra = (load(RESULTS / f"measured_{n}.json") for n in ("report", "extra"))
    sites, main = load(RESULTS / "measured_sites.json"), {}
    for n, r in report.items():
        sizes = {k.split("|")[2] for k in r["errors"] if k.startswith("both|trees by")}
        (main[n],) = sizes  # the comparison of neighbours exists only in the main cell
    facts = {
        "Training": lambda n: sites[n]["training"],
        "Test": lambda n: sites[n]["test"],
        "Level gauges": lambda n: str(sites[n]["gauges"]),
        "Level gauges that still report in the test": lambda n: str(sites[n]["sensors"]),
        "Rain gauges": lambda n: str(sites[n]["rain_gauges"]),
        "Pipe network used": lambda n: "yes" if sites[n]["pipes"] else "no",
        "Rain events in training": lambda n: str(sites[n]["training_events"]),
        "Rain events in the test (evaluated)": lambda n: (
            f"{sites[n]['test_events']} ({report[n]['events']})"
        ),
    }
    table(
        out,
        "measured_sites",
        "Measured data: Eastbourne (United Kingdom), Fehraltorf (Switzerland), Odense (Denmark) "
        "and rivers around Milan (Italy), in steps of 15 min. A rain event has 5 mm or more. It "
        "is evaluated when enough of the gauges taken away have readings to compare with.",
        ["", *CITIES.values()],
        [["Monitored", *(MONITORED[n] for n in CITIES)]]
        + [[label, *(show(n) for n in CITIES)] for label, show in facts.items()],
    )
    kinds = {
        "Hourly mean of the gauge": lambda r: "none|hourly mean",
        "Linear": lambda r: "both|linear",
        "Selected model": lambda r: f"both|{r['chosen']['both']}",
        "Last reading of the gauge itself": lambda r: "own|persistence",
    }

    def error(n, kind, unit="errors"):
        return report[n][unit][f"{kind(report[n])}|{main[n]}"][1]

    def closed(n, unit):
        nothing, _, model, own = (error(n, kind, unit) for kind in kinds.values())
        return f"{100 * (nothing - model) / (nothing - own):.0f}%"

    rows = [
        [label, *(f"{error(n, kind):.2f} ({error(n, kind, 'errors_mm'):.0f})" for n in CITIES)]
        for label, kind in kinds.items()
    ]
    rows.append(
        ["Gap closed by the selected model"]
        + [f"{closed(n, 'errors')} ({closed(n, 'errors_mm')})" for n in CITIES]
    )
    table(
        out,
        "measured_errors",
        "Measured data: error 30 min ahead at a gauge taken away, in standard deviations of that "
        "gauge in training (in mm). The last reading is what a gauge left in place would give. The "
        "gap is the one between the hourly mean and the last reading; the share closed was "
        "defined after the errors were known.",
        ["", *CITIES.values()],
        rows,
    )

    def compared(n, key):
        found = report[n]["reduction"].get(key)
        return f"{span(found, 100, 1, '%')}, {READINGS[found['reading']]}" if found else "--"

    table(
        out,
        "measured_comparisons",
        "Measured data: reduction of the error 30 min ahead, with 95% intervals corrected for six "
        "comparisons, from resampled weeks.",
        ["Comparison", *CITIES.values()],
        [
            [label, *(compared(n, key) for n in CITIES)]  # -- where the network is not published
            for key, label in COMPARISONS.items()
        ],
    )
    lines = {
        "Nash-Sutcliffe efficiency, median": lambda x: f"{x['nse_quartiles'][1]:.2f}",
        "Error at the peak, mm (bias)": lambda x: f"{x['peak_mm']:.0f} ({x['peak_bias_mm']:.0f})",
        "High levels warned (recall)": lambda x: f"{100 * x['recall']:.0f}%",
        "Warnings that were right (precision)": lambda x: f"{100 * x['precision']:.0f}%",
        "F1": lambda x: f"{x['f1']:.2f}",
        "Critical success index": lambda x: f"{x['csi']:.2f}",
        "ROC-AUC": lambda x: f"{x['auc']:.2f}",
        "PR-AUC": lambda x: f"{x['pr_auc']:.2f}",
    }
    cities = extra["cities"]
    table(
        out,
        "measured_measures",
        "Measured data: complementary measures of the selected model / the last reading of the "
        "gauge itself, 30 min ahead. A level is high above the 95th percentile of the gauge in "
        "training. The PR-AUC was added after the test was opened.",
        ["Measure", *CITIES.values()],
        [
            [label]
            + [
                " / ".join(
                    show(cities[n]["models"][k]) for k in (cities[n]["chosen"], "own|persistence")
                )
                for n in CITIES
            ]
            for label, show in lines.items()
        ]
        + [
            ["PR-AUC of a forecast without skill"]
            + [
                f"{cities[n]['models'][cities[n]['chosen']]['pr_auc_without_skill']:.2f}"
                for n in CITIES
            ]
        ],
    )


def alert_table(out: Path) -> None:
    explored, confirmed = (
        load(RESULTS / f"measured_{n}.json")["cities"] for n in ("alert", "alert_confirmation")
    )
    places = {name: explored[n] for n, name in CITIES.items()}
    places["Odense, 2013 to 2015"] = confirmed["bellinge_old"]["models"]
    places["Milan (rivers), 2017 to 2018"] = confirmed["lombardia_old"]["models"]
    both = ("mean", "last reading")

    def gained(found):
        return f"{span(found, 1, 2)}, {READINGS.get(found['reading'], found['reading'])}"

    def share(found, part, whole):
        return " / ".join(
            f"{100 * found[k]['tuned']['events'][part] / found[k]['tuned']['events'][whole]:.0f}%"
            for k in both
        )

    table(
        out,
        "measured_alert",
        "Measured data: warning 30 min ahead with the mean of the four models. The limit is a "
        "percentile of the forecasts, chosen in training. The last two columns compare it with "
        "the last reading of the gauge itself, whose limit is chosen in the same way. The "
        "first four rows are exploratory; the last two use years that no choice had used. The "
        "model warns earlier but also gives more false alarms, so read the two columns together.",
        [
            "Place",
            "CSI, before",
            "CSI, chosen limit",
            "Gain (95%)",
            "Warned in time",
            "False alarms",
        ],
        [
            [
                place,
                f"{found['mean']['current']['csi']:.2f}",
                f"{found['mean']['tuned']['csi']:.2f}",
                gained(found["mean"]["gain"]),
                share(found, "warned_in_time", "with_high"),
                share(found, "false", "without_high"),
            ]
            for place, found in places.items()
        ],
    )


# Figures --------------------------------------------------------------------------------


def pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 8,
            "pdf.fonttype": 42,
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": GREY,
            "ytick.color": INK,
            "axes.edgecolor": "#c9c9c9",
        }
    )
    return plt


def save(fig, out: Path, name: str) -> None:
    for kind in ("pdf", "png"):
        fig.savefig(out / f"{name}.{kind}", dpi=300)


def method_figure(out: Path) -> None:
    """What the model receives and predicts. A drawing: no shape in it comes from data."""
    plt = pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7), width_ratios=(1, 1, 1.75))
    pipes = [
        [(0.5, 9), (2.5, 7), (5, 5.5), (7, 3.5), (9.5, 2)],
        [(1, 4), (3, 4.5), (5, 5.5)],
        [(10.2, 8.8), (9, 6), (7, 3.5)],
        [(4.5, 9), (5, 5.5)],
        [(3.5, 1), (5.5, 2.5), (7, 3.5)],
    ]
    gauges, target = np.array([(2.5, 7), (3, 4.5), (9.6, 7.4), (5.5, 2.5), (9.5, 2)]), (5, 5.5)
    for ax, title in zip(axes, ("Training: every gauge works", "Forecast: the target is gone")):
        for pipe in pipes:
            ax.plot(*zip(*pipe), color="#c9c9c9", linewidth=2, zorder=1)
        ax.plot(*gauges.T, "o", color=INK, ms=7, zorder=2)
        ax.plot(1.2, 1.2, "v", color=GREY, ms=7)
        ax.annotate(
            "rain gauge",
            (1.2, 1.2),
            (0, -11),
            textcoords="offset points",
            ha="center",
            fontsize=7,
            color=GREY,
        )
        ax.set(xlim=(-0.8, 10.8), ylim=(-0.6, 10))
        ax.axis("off")
        ax.set_title(title, fontsize=8.5)
    axes[0].plot(*target, "o", color=INK, ms=7, zorder=2)
    axes[0].annotate("target", target, (7, 4), textcoords="offset points", fontsize=7.5)
    axes[1].plot(*target, "o", mfc="white", mec=BLUE, mew=1.8, ms=9, zorder=2)
    axes[1].annotate("target", target, (8, 4), textcoords="offset points", fontsize=7.5, color=BLUE)

    ax = axes[2]
    ax.set_title("What the model receives and predicts", fontsize=8.5)
    past, storm = np.arange(-180, 1, 15), lambda t, peak, wide: np.exp(-(((t - peak) / wide) ** 2))
    ax.bar(past - 7.5, 1.5 * storm(past, -60, 36), 12, bottom=5.2, color=GREY)
    for peak, size, base in ((-45, 1.0, 3.1), (-10, 0.8, 2.7)):
        ax.plot(past, base + size * storm(past, peak, 60), "-o", color=INK, linewidth=1.4, ms=2.5)
    whole = np.arange(-180, 76, 5)
    ax.plot(
        whole,
        0.2 + 1.5 * storm(whole, 25, 70),
        color="#b5b5b5",
        linewidth=1.4,
        linestyle=(0, (3, 2)),
    )
    ahead = np.array([15, 30, 60])
    ax.plot(ahead, 0.1 + 1.4 * storm(ahead, 25, 70), "o", color=BLUE, ms=6)
    for t in ahead:
        ax.annotate(
            f"{t}",
            (t, 0.1 + 1.4 * storm(t, 25, 70)),
            (0, -11),
            textcoords="offset points",
            ha="center",
            fontsize=7,
            color=BLUE,
        )
    ax.plot([0, 0], [-0.6, 6.95], color=INK, linewidth=0.8)
    ax.text(0, 7.1, "now", ha="center", fontsize=7.5)
    ax.text(38, 5.7, "no future\nrain given", ha="center", fontsize=7, color=GREY)
    for y, text, color in (
        (6.3, "Rainfall", INK),
        (4.1, "Other gauges", INK),
        (1.5, "Target gauge", INK),
    ):
        ax.text(-182, y, text, fontsize=7.5, color=color)
    ax.text(-182, 5.85, "last 7 days", fontsize=7, color=GREY)
    ax.text(-182, 0.95, "not given", fontsize=7, color=GREY)
    ax.text(84, 1.2, "forecast", fontsize=7.5, color=BLUE)
    ax.set(xlim=(-185, 118), ylim=(-0.6, 7.6))
    ax.set_yticks([])
    ax.set_xticks([-180, -120, -60, 0, 60])
    ax.set_xlabel("Minutes from the moment of the forecast")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=2)
    fig.text(0.01, 0.02, "Schematic: the shapes are not data.", fontsize=6.5, color=GREY)
    fig.tight_layout()
    save(fig, out, "method")


def value_figure(out: Path) -> None:
    """What sensors, rainfall and the selected model take off the error in each city."""
    plt, report = pyplot(), load(RESULTS / "measured_report.json")
    keys = ("sensors", "rain", "chosen against linear")
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1), sharey=True)
    for ax, key in zip(axes, keys):
        ax.axvline(0, color=GREY, linewidth=0.8)
        for y, n in enumerate(CITIES):
            found = {k: 100 * report[n]["reduction"][key][k] for k in ("estimate", "low", "high")}
            sure = found["low"] > 0 or found["high"] < 0
            ax.plot([found["low"], found["high"]], [y, y], color=BLUE, linewidth=2)
            ax.plot(
                found["estimate"], y, "o", ms=7, mec=BLUE, mew=1.5, mfc=BLUE if sure else "white"
            )
            ax.annotate(
                f"{found['estimate']:.0f}%",
                (found["estimate"], y),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=7.5,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5),
            )
        ax.set_title(COMPARISONS[key], fontsize=8.5)
        ax.set_yticks(range(len(CITIES)), CITIES.values())
        ax.set_ylim(len(CITIES) - 0.5, -0.7)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
        ax.grid(axis="x", color="#ececec", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[1].set_xlabel("Reduction of the error 30 min ahead (%); hollow: interval includes zero")
    fig.tight_layout()
    save(fig, out, "measured_value")


def event_figure(out: Path) -> None:
    """One event per city, picked by `median_event`."""
    plt, events = pyplot(), load(RESULTS / "measured_events.json")
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.0))
    for ax, (n, city) in zip(axes.flat, CITIES.items()):
        e = events[n]
        measured = [np.nan if v is None else v for v in e["measured_mm"]]
        ax.axhline(e["limit_mm"], color=GREY, linewidth=1, linestyle=(0, (4, 3)))
        ax.plot(e["hours"], measured, color=INK, linewidth=1.6, label="Measured")
        ax.plot(
            e["hours"], e["forecast_mm"], color=BLUE, linewidth=2, label="Forecast 30 min before"
        )
        ax.set_title(f"{city}, {e['start'][:10]}", fontsize=8.5, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2)
        ax.margins(x=0.01)
    axes[0, 0].plot([], [], color=GREY, linewidth=1, linestyle=(0, (4, 3)), label="High level")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncols=3, frameon=False)
    fig.supylabel("Level above usual (mm)", fontsize=8)
    fig.supxlabel("Hours since the rain began", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out, "measured_events")


def build(tables: Path, figures: Path) -> None:
    os.environ.setdefault("SOURCE_DATE_EPOCH", "1798416000")  # the same PDF on every run
    for folder in (tables, figures):
        folder.mkdir(parents=True, exist_ok=True)
    matched_tables(tables)
    measured_tables(tables)
    alert_table(tables)
    for kind in ("pdf", "png"):
        map_script()["draw"](load(RESULTS / "matched_map.json"), figures / f"matched_map.{kind}")
    method_figure(figures)
    value_figure(figures)
    event_figure(figures)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--collect",
        nargs=4,
        type=Path,
        metavar=("MATCHED_RUN", "MEASURED_RUN", "ALERT_RUN", "DATA_FOLDER"),
    )
    args = parser.parse_args()
    if args.collect:
        collect(*args.collect)
    build(ROOT / "paper" / "tables", ROOT / "paper" / "figures")


if __name__ == "__main__":
    main()
