"""Plot the completed validation diagnostic; never reads event or test arrays."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
args = parser.parse_args()
with (args.output / "summary.csv").open(encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream))
networks = sorted({r["network"] for r in rows} - {"ALL"})
models = ["persistence", "linear_trend", "reference", "without_flow"]
labels = ["Persistencia", "Tendencia linear", "ST-GNN original", "ST-GNN sem vazao"]
colors = ["#555555", "#e69f00", "#0072b2", "#009e73"]


def value(model, network, group, phase, horizon):
    matches = [
        r
        for r in rows
        if r["model"] == model
        and r["network"] == network
        and r["node_group"] == group
        and r["phase"] == phase
        and int(r["horizon_minutes"]) == horizon
    ]
    return float(matches[0]["rmse_m"]) * 100 if matches else np.nan


fig, axes = plt.subplots(len(networks), 3, figsize=(13, 7), squeeze=False)
for i, network in enumerate(networks):
    for j, group in enumerate(("all", "drain", "surface")):
        ax = axes[i, j]
        for model, label, color in zip(models, labels, colors, strict=True):
            ax.plot(
                [15, 30, 60],
                [value(model, network, group, "all", h) for h in (15, 30, 60)],
                marker="o",
                label=label,
                color=color,
            )
        ax.set(title=f"Model {i + 1} / {group}", xlabel="Horizonte (min)", ylabel="RMSE (cm)")
        ax.set_xticks([15, 30, 60])
        ax.grid(alpha=0.2)
axes[0, 0].legend(fontsize=8)
fig.suptitle("Validacao exploratoria: media por evento e sementes")
fig.tight_layout()
for suffix in ("png", "pdf"):
    fig.savefig(args.output / f"errors_by_network_horizon.{suffix}", dpi=180)
plt.close(fig)

fig, axes = plt.subplots(len(networks), 2, figsize=(13, 7), squeeze=False)
phase_names = ["rise", "peak", "recession", "near_stationary"]
phase_labels = ["Subida", "Pico", "Recessao", "Quase estac."]
for i, network in enumerate(networks):
    for j, group in enumerate(("drain", "surface")):
        ax = axes[i, j]
        for k, (model, label, color) in enumerate(zip(models, labels, colors, strict=True)):
            ax.bar(
                np.arange(4) + (k - 1.5) * 0.2,
                [value(model, network, group, p, 60) for p in phase_names],
                width=0.2,
                label=label,
                color=color,
            )
        ax.set(title=f"Model {i + 1} / {group} / 60 min", ylabel="RMSE (cm)")
        ax.set_xticks(np.arange(4), phase_labels)
        ax.grid(axis="y", alpha=0.2)
axes[0, 0].legend(fontsize=8)
fig.suptitle(
    "Fases retrospectivas: coortes variam entre fases; rotulos futuros apenas para analise"
)
fig.tight_layout()
for suffix in ("png", "pdf"):
    fig.savefig(args.output / f"errors_by_phase_60min.{suffix}", dpi=180)
plt.close(fig)
