"""Plot helpers for the notebooks: IEEE-sized figures, provenance sidecars, synthetic guard.

Every function returns a Matplotlib figure and never touches the filesystem; only `save` writes.
Figures made from synthetic data are stamped and kept out of `paper/`, so they cannot reach the
manuscript by accident. Statistics come from the experiment reports, not re-derived here.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler
from sklearn.metrics import precision_recall_curve, roc_curve

from urban_flood_stgnn.data import RELATIONS, iter_events, read_event, read_manifest

ROOT = Path(__file__).resolve().parents[1]
COLUMN, PAGE = 3.5, 7.16  # IEEE column and full-page widths, inches
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]  # Okabe-Ito
SPLIT_COLORS = {"train": PALETTE[0], "val": PALETTE[4], "test": PALETTE[1], "unsplit": "#888888"}
STYLE = {
    "font.family": "serif",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": cycler(color=PALETTE),
    "figure.dpi": 130,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
}


# ---------------------------------------------------------------------------------- saving


def _git_state() -> str:
    try:
        run = lambda *a: subprocess.run(  # noqa: E731
            ["git", *a], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        return run("rev-parse", "--short", "HEAD") + (
            " (dirty)" if run("status", "--short") else ""
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def save(fig, name: str, source, synthetic: bool) -> Path:
    """Write PDF + PNG + a provenance sidecar; synthetic figures are stamped and kept apart."""
    folder = ROOT / ("notebooks/output" if synthetic else "paper/figures")
    folder.mkdir(parents=True, exist_ok=True)
    if synthetic:
        fig.text(
            0.5,
            0.5,
            "SYNTHETIC - software check, not evidence",
            ha="center",
            va="center",
            rotation=25,
            fontsize=12,
            alpha=0.18,
            color="black",
        )
    for extension in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{extension}", bbox_inches="tight")
    sidecar = {"figure": name, "source": str(source), "synthetic": synthetic, "git": _git_state()}
    (folder / f"{name}.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return folder / f"{name}.pdf"


# ---------------------------------------------------------------------------- dataset side


def _peak(values):
    finite = values[np.isfinite(values)]
    return float(finite.max()) if finite.size else None


def _nan_share(values):
    return float(np.mean(~np.isfinite(values))) if values is not None and values.size else None


def event_table(root) -> tuple[list[dict], dict]:
    """One pass over the dataset keeping only scalar summaries, so memory stays flat."""
    manifest, events = iter_events(root)
    rows = []
    for e in events:
        g = e.graph
        drain, surface = g.node_type == 0, g.node_type == 1
        dt = float(e.minutes[1] - e.minutes[0])
        rain = e.rain[:, surface] if surface.any() else e.rain
        rain_mean = np.where(np.isfinite(rain), rain, 0).mean(axis=1)
        over = np.where(np.isfinite(e.depth), e.depth > g.flood_threshold, np.nan)
        valid = np.isfinite(e.depth[:, surface]).sum(axis=1)
        frac = np.where(
            valid > 0, np.nansum(over[:, surface], axis=1) / np.maximum(valid, 1), np.nan
        )
        edge = lambda name: g.edge_type == RELATIONS.index(name)  # noqa: E731
        rows.append(
            {
                "network": g.network_id,
                "event": e.event_id,
                "family": e.family_id,
                "split": e.split or "unsplit",
                "steps": len(e.minutes),
                "dt_minutes": dt,
                "hours": float(e.minutes[-1] - e.minutes[0]) / 60,
                "rain_mm": float(rain_mean.sum() * dt * 60 * 1000),
                "peak_drain_m": _peak(e.depth[:, drain]),
                "peak_surface_m": _peak(e.depth[:, surface]),
                "peak_flooded_fraction": float(np.nanmax(frac))
                if np.isfinite(frac).any()
                else None,
                "missing": {
                    "depth drain": _nan_share(e.depth[:, drain]),
                    "depth surface": _nan_share(e.depth[:, surface]),
                    "flow drain": _nan_share(e.flow[:, edge("drain")]),
                    "flow surface": _nan_share(e.flow[:, edge("surface")]),
                    "flow 2D to 1D": _nan_share(e.flow[:, edge("surface_to_drain")]),
                    "velocity drain": _nan_share(
                        None if e.velocity is None else e.velocity[:, edge("drain")]
                    ),
                    "velocity surface": _nan_share(
                        None if e.velocity is None else e.velocity[:, edge("surface")]
                    ),
                    "volume surface": _nan_share(
                        None if e.volume is None else e.volume[:, surface]
                    ),
                },
            }
        )
    return rows, manifest


def split_counts(rows):
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(COLUMN, 2.2))
        networks = sorted({r["network"] for r in rows})
        bottom = np.zeros(len(networks))
        for split in SPLIT_COLORS:
            counts = np.array(
                [sum(r["network"] == n and r["split"] == split for r in rows) for n in networks]
            )
            ax.bar(networks, counts, bottom=bottom, color=SPLIT_COLORS[split], label=split)
            bottom += counts
        ax.set_ylabel("events")
        ax.legend(frameon=False)
        ax.tick_params(axis="x", labelrotation=15)
    return fig


def event_overview(rows):
    """(a) rainfall total vs peak surface depth, (b) event duration."""
    with plt.rc_context(STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=(PAGE, 2.4))
        markers = dict(zip(sorted({r["network"] for r in rows}), "osd^v", strict=False))
        for network, marker in markers.items():
            for split, color in SPLIT_COLORS.items():
                pts = [
                    r
                    for r in rows
                    if r["network"] == network
                    and r["split"] == split
                    and r["peak_surface_m"] is not None
                ]
                a.scatter(
                    [r["rain_mm"] for r in pts],
                    [r["peak_surface_m"] for r in pts],
                    s=12,
                    marker=marker,
                    color=color,
                    alpha=0.8,
                    label=f"{network.removeprefix('urbanfloodbench_')} / {split}" if pts else None,
                )
        a.set_xlabel("event rainfall (mm)")
        a.set_ylabel("peak surface depth (m)")
        # Below the axes, so the legend never covers the points; only pairs that exist appear.
        a.legend(frameon=False, fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
        b.hist([r["hours"] for r in rows], bins=15, color=PALETTE[2])
        b.set_xlabel("event duration (h)")
        b.set_ylabel("events")
    return fig


def missingness(rows):
    """Mean share of missing values per target, so unavailable labels are visible up front."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(COLUMN, 2.6))
        names = list(rows[0]["missing"])
        means = [
            np.mean([r["missing"][n] for r in rows if r["missing"][n] is not None] or [np.nan])
            for n in names
        ]
        ax.barh(names, [100 * m if np.isfinite(m) else 0 for m in means], color=PALETTE[0])
        for i, m in enumerate(means):
            if not np.isfinite(m):
                ax.text(1, i, "not in dataset", va="center", fontsize=6)
        ax.set_xlabel("missing values (%)")
        ax.invert_yaxis()
    return fig


def read_one(root, network, event_id):
    """Load a single event, so the notebook never holds the whole dataset in memory."""
    root = Path(root)
    manifest, graphs = read_manifest(root)
    entry = next(x for x in manifest["events"] if x["network"] == network and x["id"] == event_id)
    return read_event(root, entry, graphs)


def hydrograph(event, k=3):
    """Rain (top), then the k deepest drainage and surface nodes of one event."""
    g, hours = event.graph, event.minutes / 60
    dt = float(event.minutes[1] - event.minutes[0])
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(3, 1, figsize=(COLUMN, 4.2), sharex=True)
        surface = g.node_type == 1
        rain = np.where(np.isfinite(event.rain), event.rain, 0)[
            :, surface if surface.any() else slice(None)
        ]
        axes[0].bar(hours, rain.mean(axis=1) * 3.6e6, width=dt / 60, color=PALETTE[5])
        axes[0].set_ylabel("rain (mm/h)")
        for ax, node_type, title in ((axes[1], 0, "drainage"), (axes[2], 1, "surface")):
            nodes = np.where(g.node_type == node_type)[0]
            depth = event.depth[:, nodes]
            order = np.argsort(-np.where(np.isfinite(depth), depth, -np.inf).max(axis=0))[:k]
            for i in order:
                ax.plot(hours, depth[:, i], label=str(g.node_ids[nodes[i]]))
            ax.axhline(
                np.median(g.flood_threshold[nodes]),
                color="black",
                ls=":",
                lw=0.8,
                label="median flood threshold",
            )
            ax.set_ylabel(f"{title} depth (m)")
            # Depths rise and plateau, so the empty corner is the lower right.
            ax.legend(frameon=False, fontsize=6, ncol=2, loc="lower right")
        axes[2].set_xlabel("elapsed time (h)")
    return fig


def flood_extent(events_rows, root, limit=6):
    """Share of observed surface nodes above the flood threshold over time, a few events."""
    chosen = sorted(events_rows, key=lambda r: -(r["peak_flooded_fraction"] or 0))[:limit]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(COLUMN, 2.4))
        for r in chosen:
            e = read_one(root, r["network"], r["event"])
            g, s = e.graph, e.graph.node_type == 1
            over = np.where(
                np.isfinite(e.depth[:, s]), e.depth[:, s] > g.flood_threshold[s], np.nan
            )
            ax.plot(
                e.minutes / 60,
                100 * np.nanmean(over, axis=1),
                color=SPLIT_COLORS.get(r["split"]),
                lw=0.9,
                label=f"{r['event']} ({r['split']})",
            )
        ax.set_xlabel("elapsed time (h)")
        ax.set_ylabel("flooded surface cells (%)")
        ax.legend(frameon=False, fontsize=6)
    return fig


def aux_targets(event):
    """Exchange flow, pipe flow, pipe velocity and stored volume of one event."""
    g, hours = event.graph, event.minutes / 60
    edge = lambda name: g.edge_type == RELATIONS.index(name)  # noqa: E731
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(PAGE, 4.2), sharex=True)
        panels = [
            (
                axes[0, 0],
                "2D to 1D exchange flow (m$^3$/s)",
                event.flow[:, edge("surface_to_drain")],
                "sum",
            ),
            (axes[0, 1], "pipe flow (m$^3$/s)", event.flow[:, edge("drain")], "top"),
            (
                axes[1, 0],
                "pipe velocity (m/s)",
                None if event.velocity is None else event.velocity[:, edge("drain")],
                "top",
            ),
            (
                axes[1, 1],
                "stored 2D volume (m$^3$)",
                None if event.volume is None else event.volume[:, g.node_type == 1],
                "sum",
            ),
        ]
        for ax, label, data, mode in panels:
            ax.set_ylabel(label)
            if data is None or not np.isfinite(data).any():
                ax.text(0.5, 0.5, "not in this dataset", transform=ax.transAxes, ha="center")
                continue
            if mode == "sum":
                ax.plot(hours, np.nansum(data, axis=1), color=PALETTE[0])
            else:
                order = np.argsort(-np.nanmax(np.abs(data), axis=0))[:5]
                for i in order:
                    ax.plot(hours, data[:, i], lw=0.8)
        axes[1, 0].set_xlabel("elapsed time (h)")
        axes[1, 1].set_xlabel("elapsed time (h)")
    return fig


# ---------------------------------------------------------------------------- results side


def load_run(run_dir) -> dict:
    """Reports, histories and provenance of a results/runs/<name> directory."""
    run_dir = Path(run_dir)
    models: dict[str, dict] = {}
    for folder in sorted(run_dir.glob("*_seed*")):
        if not (folder / "report.json").exists():
            continue
        name, seed = folder.name.rsplit("_seed", 1)
        history = folder / "history.json"
        models.setdefault(name, {})[int(seed)] = {
            "dir": folder,
            "report": json.loads((folder / "report.json").read_text(encoding="utf-8")),
            "history": json.loads(history.read_text(encoding="utf-8")) if history.exists() else [],
        }
    provenance = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
    return {
        "dir": run_dir,
        "models": models,
        "provenance": provenance,
        "synthetic": bool(provenance.get("synthetic", False)),
    }


def metric_by_horizon(run, key="depth_rmse_m", subset="all", ylabel="depth RMSE (m)"):
    """Event-bootstrap mean and 95% interval per horizon, averaged over seeds.

    Intervals describe event sampling for one model; they are not a significance test. Use the
    paired `compare` command for claims between models.
    """
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(COLUMN, 2.5))
        for color, (model, seeds) in zip(PALETTE, run["models"].items(), strict=False):
            horizons = sorted(seeds[min(seeds)]["report"]["event_macro_bootstrap"], key=int)
            mean, low, high = [], [], []
            for h in horizons:
                cells = [
                    s["report"]["event_macro_bootstrap"][h][subset][key] for s in seeds.values()
                ]
                cells = [c for c in cells if c["mean"] is not None]
                mean.append(np.mean([c["mean"] for c in cells]) if cells else np.nan)
                low.append(np.mean([c["ci95"][0] for c in cells]) if cells else np.nan)
                high.append(np.mean([c["ci95"][1] for c in cells]) if cells else np.nan)
            x = [int(h) for h in horizons]
            ax.errorbar(
                x,
                mean,
                yerr=[np.subtract(mean, low), np.subtract(high, mean)],
                marker="o",
                ms=3,
                capsize=2,
                lw=1,
                color=color,
                label=model,
            )
        ax.set_xlabel("lead time (min)")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False)
    return fig


def _first_seed(run, model, seed):
    seeds = run["models"][model]
    return seeds[seed if seed is not None else min(seeds)]


def confusion(run, model, horizon, seed=None):
    """Flood confusion matrix summed over test events at the frozen validation threshold."""
    report = _first_seed(run, model, seed)["report"]
    total = dict.fromkeys(("tp", "fp", "fn", "tn"), 0)
    for e in report["events"]:
        cell = e["horizons"][str(horizon)]["flood"]
        for k in total:
            total[k] += cell.get(k, 0)
    matrix = np.array([[total["tn"], total["fp"]], [total["fn"], total["tp"]]])
    rows = matrix.sum(axis=1, keepdims=True)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(COLUMN, 2.6))
        ax.imshow(matrix / np.maximum(rows, 1), cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                share = 100 * matrix[i, j] / max(rows[i, 0], 1)
                ax.text(
                    j,
                    i,
                    f"{matrix[i, j]:,}\n{share:.1f}%",
                    ha="center",
                    va="center",
                    color="white" if share > 55 else "black",
                    fontsize=7,
                )
        ax.set_xticks([0, 1], ["no flood", "flood"])
        ax.set_yticks([0, 1], ["no flood", "flood"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("observed")
        ax.set_title(f"{model}, {horizon} min, threshold {report['threshold']:.2f}")
    return fig


def roc_pr(run, model, horizon, data_root, seed=None):
    """ROC and precision-recall curves from the saved test predictions of one model."""
    entry = _first_seed(run, model, seed)
    report, folder = entry["report"], entry["dir"]
    _, graphs = read_manifest(Path(data_root))
    index = sorted(report["event_macro_bootstrap"], key=int).index(str(horizon))
    labels, scores = [], []
    for item in json.loads((folder / "predictions.json").read_text(encoding="utf-8")):
        with np.load(folder / item["file"]) as arrays:
            threshold = graphs[item["network"]].flood_threshold
            step = arrays["steps"][index] - 1
            valid = arrays["mask"][:, step] & np.isfinite(arrays["prob"][:, step])
            labels.append((arrays["truth"][:, step] > threshold)[valid])
            scores.append(arrays["prob"][:, step][valid])
    y, p = np.concatenate(labels), np.concatenate(scores)
    with plt.rc_context(STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=(PAGE, 2.6))
        if y.any() and (~y).any():
            fpr, tpr, _ = roc_curve(y, p)
            precision, recall, _ = precision_recall_curve(y, p)
            a.plot(fpr, tpr, color=PALETTE[0], label=f"AUC = {np.trapezoid(tpr, fpr):.3f}")
            b.plot(recall, precision, color=PALETTE[1], label=f"base rate = {y.mean():.3f}")
            alarm = p >= report["threshold"]
            a.scatter(
                [(alarm & ~y).sum() / max((~y).sum(), 1)],
                [(alarm & y).sum() / max(y.sum(), 1)],
                color="black",
                zorder=3,
                label="frozen threshold",
            )
        a.plot([0, 1], [0, 1], color="gray", ls=":", lw=0.8)
        a.set(xlabel="false positive rate", ylabel="true positive rate", title="ROC")
        b.set(xlabel="recall", ylabel="precision", title="precision-recall")
        a.legend(frameon=False)
        b.legend(frameon=False)
    return fig


def training_curves(run, model):
    """Validation error and learning rate per epoch for every seed of one model."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(COLUMN, 2.4))
        twin = ax.twinx()
        for color, (seed, entry) in zip(PALETTE, run["models"][model].items(), strict=False):
            history = entry["history"]
            if not history:
                continue
            epochs = [h["epoch"] for h in history]
            ax.plot(
                epochs,
                [h["val_mean_normalized_rmse"] for h in history],
                color=color,
                label=f"seed {seed}",
            )
            twin.plot(
                epochs,
                [h.get("learning_rate", np.nan) for h in history],
                color=color,
                ls=":",
                lw=0.8,
            )
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation RMSE (normalized)")
        twin.set_ylabel("learning rate (dotted)")
        twin.set_yscale("log")
        twin.spines["right"].set_visible(True)
        ax.legend(frameon=False)
    return fig


def group_errors(run, model, horizon, key="flow_m3s_by_relation", seed=None, unit="m$^3$/s"):
    """RMSE of an auxiliary target per relation or node type, averaged over test events."""
    report = _first_seed(run, model, seed)["report"]
    groups: dict[str, list[float]] = {}
    for e in report["events"]:
        for name, cell in e["horizons"][str(horizon)].get(key, {}).items():
            if cell.get("rmse") is not None:
                groups.setdefault(name, []).append(cell["rmse"])
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(COLUMN, 2.4))
        if groups:
            ax.bar(list(groups), [np.mean(v) for v in groups.values()], color=PALETTE[2])
            ax.tick_params(axis="x", labelrotation=25)
        else:
            ax.text(
                0.5,
                0.5,
                "target not trained (set aux_weights)",
                transform=ax.transAxes,
                ha="center",
            )
        ax.set_ylabel(f"RMSE ({unit})")
        ax.set_title(f"{model}, {horizon} min")
    return fig
