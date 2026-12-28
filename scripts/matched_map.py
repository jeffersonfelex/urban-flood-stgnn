"""Central figure of the matched-information study: best method per condition, 30 min ahead.

Descriptive only: no interval and no decision. Reads the saved scores and trains nothing.

    python scripts/matched_map.py RUN paper/figures/matched_map.pdf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from urban_flood_stgnn.matched_run import DECISION_FOLDS, cell_name, load_rows, outcome_table
from urban_flood_stgnn.matched_simple import (
    ERRORS,
    GRAPH_FREE,
    LEVELS,
    PRIMARY,
    PRIMARY_HORIZON,
    canonical,
)

# Every method that receives all the sources of its cell; the controls and the versions
# without rainfall are left out.
FAMILY = {
    "climatology": "Climatology",
    "idw": "IDW",
    "rain_only": "XGBoost",
    "xgb_near": "XGBoost",
    "xgb_graph": "XGBoost",
    "global_ridge": "Ridge",
    "global_pod": "POD",
    "graph_real": "Graph net",
}
COLORS = {"XGBoost": "#257de0", "Ridge": "#f47230", "Graph net": "#00b894"}
TIE, INK, NEUTRAL = 0.01, "#191919", "#e2e2e2"
PANELS = {"a": "(a) All evaluated nodes", "b": "(b) Model 2 drainage nodes"}


def best(rows, outcome: str, level: str, cv: float) -> dict:
    """Lowest event-mean RMSE of the cell and its gap to the best method of another family."""
    methods = [m for m in FAMILY if m != "xgb_graph" or level != "0"]
    names = [
        cell_name(*canonical(m, level, cv)) if m in GRAPH_FREE else cell_name(m, level, cv)
        for m in methods
    ]
    if level == "0":
        keep = [i for i, m in enumerate(methods) if m not in ("idw", "xgb_near")]
        methods, names = [methods[i] for i in keep], [names[i] for i in keep]
    means = 100 * outcome_table(rows, 3, outcome, names)[0].mean(axis=0)
    ranking = sorted(zip(means.tolist(), methods, strict=True))
    first = ranking[0]
    other = next(r for r in ranking if FAMILY[r[1]] != FAMILY[first[1]])
    return dict(
        outcome=outcome,
        sensors=level,
        cv=cv,
        method=first[1],
        rmse_cm=first[0],
        runner_up=other[1],
        runner_up_cm=other[0],
        gap=1 - first[0] / other[0],
    )


def draw(cells: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    for ax, (outcome, title) in zip(axes, PANELS.items(), strict=True):
        for c in (c for c in cells if c["outcome"] == outcome):
            x, y = ERRORS.index(c["cv"]), LEVELS.index(c["sensors"])
            family, other = FAMILY[c["method"]], FAMILY[c["runner_up"]]
            tie = c["gap"] < TIE
            box = plt.Rectangle((x - 0.48, y - 0.47), 0.96, 0.94, linewidth=0)
            box.set_facecolor(NEUTRAL if tie else COLORS[family])
            ax.add_patch(box)
            if (c["sensors"], c["cv"]) == PRIMARY:
                box.set(linewidth=1.8, edgecolor=INK, zorder=3)
            label = " ≈ ".join(sorted((family, other))) if tie else family
            detail = f"{c['rmse_cm']:.1f} cm" + ("" if tie else f" (−{100 * c['gap']:.0f}%)")
            ax.text(x, y - 0.15, label, ha="center", va="center", color=INK, zorder=4, fontsize=7)
            ax.text(x, y + 0.2, detail, ha="center", va="center", color=INK, zorder=4, fontsize=6.5)
        ax.set_title(title, fontsize=8.5, color=INK)
        ax.set_xlim(-0.5, len(ERRORS) - 0.5)
        ax.set_ylim(len(LEVELS) - 0.5, -0.5)
        ax.set_xticks(range(len(ERRORS)), [f"{e:g}" for e in ERRORS])
        ax.set_yticks(range(len(LEVELS)), LEVELS)
        ax.set_xlabel("Rainfall error (coefficient of variation)", color=INK)
        ax.tick_params(length=0, colors=INK)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("Water-level sensors", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def collect(run: Path) -> list[dict]:
    """The 24 cells of the figure; stops if the primary one does not reproduce decision.json."""
    rows = [
        r
        for folder in ("simple", "network_scores")
        for r in load_rows(run / folder, DECISION_FOLDS)
        if r["horizon_minutes"] == PRIMARY_HORIZON
    ]
    cells = [best(rows, o, level, cv) for o in PANELS for level in LEVELS for cv in ERRORS]
    decision = json.loads((run / "decision.json").read_text(encoding="utf-8"))["outcomes"]
    for c in cells:
        if (c["sensors"], c["cv"]) == PRIMARY:
            saved = decision[c["outcome"]]["rmse_cm"][cell_name(c["method"], *PRIMARY)]
            if abs(saved - c["rmse_cm"]) > 1e-9:
                raise ValueError("the primary cell does not reproduce decision.json")
    return cells


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    cells = collect(args.run)
    for c in cells:
        print(
            f"{c['outcome']} {c['sensors']:>3} {c['cv']:<4} {c['method']:<12} {c['rmse_cm']:6.2f}"
            f"  next {c['runner_up']:<12} {c['runner_up_cm']:6.2f}  gap {100 * c['gap']:5.1f}%"
        )
    draw(cells, args.figure)


if __name__ == "__main__":
    main()
