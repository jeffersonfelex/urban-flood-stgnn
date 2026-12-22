"""Consolidate the frozen Model_04 and Model_03 surface-transfer results for the manuscript.

Reads only finished result folders. It computes no new forecast: every number comes from
``event_metrics.json``, and the macro means must reproduce each run's ``summary.json`` and
``paired.json`` or the script stops. It writes one JSON/Markdown record, a LaTeX table and
two figures. Scope labels are fixed: surface-only spatial transfer in public simulations,
unverified storm-generation families, no confidence intervals or significance.

Usage::

    python scripts/consolidate_external_results.py --out results/runs/manuscript_tables_DATE \
        --paper-dir paper
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

RUNS = Path("results/runs")
DOMAINS = (
    {
        "key": "model04",
        "label": "Model 04 (Coogee, SI)",
        "short": "Model 04",
        "results": RUNS / "model04_surface_transfer_20261126",
        "audit": RUNS / "model04_audit_20261126",
        "evaluated": "26/11/2026",
    },
    {
        "key": "model03",
        "label": "Model 03 (New Orleans, US units converted once)",
        "short": "Model 03",
        "results": RUNS / "model03_surface_transfer_20261202",
        "audit": RUNS / "model03_audit_20261202",
        "evaluated": "02/12/2026",
    },
)
METHODS = ("persistence", "linear_trend")
NAMES = {"persistence": "Persistence", "linear_trend": "Linear trend"}
TOL = 1e-9
SCOPE = (
    "Surface-only (2D) spatial transfer in public hydraulic simulations; frozen solution "
    "(linear trend vs persistence) evaluated once per domain; storm-generation families "
    "unverified, so no confidence intervals or significance; no field or operational "
    "validation; 1D drainage depth blocked (see docs/drain_1d_audit.md)."
)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def domain_record(spec: dict) -> dict:
    res, audit = spec["results"], spec["audit"]
    events = load(res / "event_metrics.json")
    summary = load(res / "summary.json")
    paired = load(res / "paired.json")
    status = load(res / "status.json")
    if status.get("status") != "completed" or status.get("accepted_drain_evaluation"):
        raise SystemExit(f"{res}: unexpected status {status}")

    horizons = sorted({e["horizon_minutes"] for e in events})
    ids = sorted({e["event"] for e in events})
    table = {}
    for h in horizons:
        per = {}
        for m in METHODS:
            rows = {e["event"]: e for e in events if e["model"] == m and e["horizon_minutes"] == h}
            if sorted(rows) != ids:
                raise SystemExit(f"{res}: events differ for {m} at {h} min")
            per[m] = rows
        macro = {
            m: {
                k: float(np.mean([per[m][i][k] for i in ids]))
                for k in ("rmse_m", "mae_m", "bias_m")
            }
            for m in METHODS
        }
        for s in summary:
            if s["horizon_minutes"] == h and s["model"] in METHODS:
                for k in ("rmse_m", "mae_m", "bias_m"):
                    if abs(s[k] - macro[s["model"]][k]) > TOL:
                        raise SystemExit(f"{res}: macro {k} does not reproduce summary.json")
        delta = np.array(
            [per["linear_trend"][i]["rmse_m"] - per["persistence"][i]["rmse_m"] for i in ids]
        )
        reported = next(p for p in paired if p["horizon_minutes"] == h)
        if abs(reported["mean_delta_rmse_m"] - float(delta.mean())) > TOL:
            raise SystemExit(f"{res}: paired delta does not reproduce paired.json")
        if "events_trend_better" in reported and reported["events_trend_better"] != int(
            (delta < 0).sum()
        ):
            raise SystemExit(f"{res}: events_trend_better does not reproduce paired.json")
        table[h] = {
            "macro": macro,
            "mean_delta_rmse_m": float(delta.mean()),
            "median_delta_rmse_m": float(np.median(delta)),
            "events_trend_better": int((delta < 0).sum()),
            "events": len(ids),
            "event_delta_rmse_m": {str(i): float(d) for i, d in zip(ids, delta)},
            "confidence_interval": None,
        }

    first = np.load(sorted(audit.glob("event_*.npz"))[0])
    checksums = load(audit / "source_checksums.json")
    sizes = [int(v["size"]) for v in checksums.values()]
    return {
        "domain": spec["label"],
        "short": spec["short"],
        "evaluated": spec["evaluated"],
        "events": len(ids),
        "windows": status["windows"],
        "surface_cells": int(first["surface_node_ids"].shape[0]),
        "excluded_surface_elements": len(load(audit / "audit.json")["surface_excluded_ids"]),
        "absent_event_ids": status.get("absent_event_ids", []),
        "raw_files_catalogued": len(sizes),
        "raw_bytes_catalogued": int(sum(sizes)),
        "audit_cache_bytes": int(sum(p.stat().st_size for p in audit.iterdir() if p.is_file())),
        "horizons": table,
    }


def costs() -> dict:
    out = {"recorded": [], "not_recorded": []}
    status = Path(".cache/continuation_resume_job_20261126_retry/status.json")
    if status.exists():
        s = load(status)
        out["recorded"].append(
            {
                "stage": "bounded continuation (6 continuations, <=3 epochs, seeds 7/19/43)",
                "wall_clock_s": s["elapsed_seconds"],
                "source": str(status),
            }
        )
    report = RUNS / "validation_study_cuda_20261123/final_report_20261124.md"
    if report.exists():
        m = re.search(r"Tempo total:\s*(\d+)\s*h\s*(\d+)\s*min", report.read_text(encoding="utf-8"))
        if m:
            out["recorded"].append(
                {
                    "stage": "CUDA validation screening (18 trainings, 6 variants, seeds 7/19/43)",
                    "wall_clock_s": int(m[1]) * 3600 + int(m[2]) * 60,
                    "source": str(report),
                }
            )
    seeds = RUNS / "local_extended_cpu_20261118_5seeds/analysis_20261123/summary.md"
    if seeds.exists():
        m = re.search(
            r"Execução completa em ([\d.]+),(\d+) segundos", seeds.read_text(encoding="utf-8")
        )
        if m:
            out["recorded"].append(
                {
                    "stage": "CPU five-seed experiment (persistence, GRU, ST-GNN, XGBoost)",
                    "wall_clock_s": float(m[1].replace(".", "") + "." + m[2]),
                    "source": str(seeds),
                }
            )
    out["not_recorded"] = [
        "inference time of persistence and linear trend on Model 04/03 (not instrumented)",
        "hardware of the Model 03 Colab run beyond Python 3.13.18 / NumPy 2.4.6",
    ]
    return out


def _values(r: dict) -> list[str]:
    """Persistence cm, trend cm, mean delta mm, median delta mm, events where trend is better."""
    return [
        f"{r['macro']['persistence']['rmse_m'] * 100:.3f}",
        f"{r['macro']['linear_trend']['rmse_m'] * 100:.3f}",
        f"{r['mean_delta_rmse_m'] * 1000:+.2f}",
        f"{r['median_delta_rmse_m'] * 1000:+.2f}",
        f"{r['events_trend_better']}/{r['events']}",
    ]


def latex_table(domains: list[dict]) -> str:
    lines = [
        "% Generated by scripts/consolidate_external_results.py; do not edit by hand.",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Surface-only spatial transfer of the frozen solution. Macro RMSE (cm), each "
        "event weighted equally. $\\Delta$ = linear trend minus persistence (mm); negative favours "
        "the trend. Storm-generation families are unverified, so no intervals are reported.}",
        "\\label{tab:external}",
        # Domain names go in their own row so the table fits one IEEE column.
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Horizon & Persist. & Trend & $\\Delta$ (mm) & Trend better \\\\",
        "\\midrule",
    ]
    for i, d in enumerate(domains):
        lines.append(f"\\multicolumn{{5}}{{l}}{{{d['short']} ({d['events']} events)}} \\\\")
        for h, r in sorted(d["horizons"].items()):
            cells = [f"{h} min", *_values(r)]
            lines.append(" & ".join(cells[:4] + [cells[5]]) + " \\\\")
        if i < len(domains) - 1:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def markdown(domains: list[dict], cost: dict) -> str:
    out = ["# Transferência espacial somente 2D: tabela consolidada", "", SCOPE, ""]
    out += [
        "| Domínio | Eventos | Janelas | Células 2D | Excluídas | Avaliado |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for d in domains:
        out.append(
            f"| {d['domain']} | {d['events']} | {d['windows']} | {d['surface_cells']} | "
            f"{d['excluded_surface_elements']} | {d['evaluated']} |"
        )
    out += [
        "",
        "| Domínio | Horizonte | Persistência RMSE cm | Tendência RMSE cm | Δ mm | "
        "Mediana Δ mm | Tendência melhor |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for d in domains:
        for h, r in sorted(d["horizons"].items()):
            out.append("| " + " | ".join([d["short"], f"{h} min", *_values(r)]) + " |")
    out += ["", "## Custos registrados", ""]
    for c in cost["recorded"]:
        out.append(f"- {c['stage']}: {c['wall_clock_s'] / 3600:.2f} h (`{c['source']}`)")
    out += ["", "Não registrados:"] + [f"- {x}" for x in cost["not_recorded"]] + [""]
    return "\n".join(out)


def figures(domains: list[dict], paper_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "font.family": "DejaVu Sans",
        }
    )
    ink, grid = "#3d3d3d", "#e2e2e2"
    style = {
        "persistence": dict(color="#257de0", marker="o", linestyle="-"),
        "linear_trend": dict(color="#f47230", marker="s", linestyle="--"),
    }
    written = []

    fig, axes = plt.subplots(1, len(domains), figsize=(3.5, 1.9), sharey=True)
    for ax, d in zip(axes, domains):
        hs = sorted(d["horizons"])
        for m in METHODS:
            ys = [d["horizons"][h]["macro"][m]["rmse_m"] * 100 for h in hs]
            ax.plot(hs, ys, linewidth=1.5, markersize=4, label=NAMES[m], **style[m])
        ax.set_title(f"{d['short']} ({d['events']} events)", fontsize=8, color=ink)
        ax.set_xticks(hs)
        ax.set_xlabel("Horizon (min)", color=ink)
        ax.grid(axis="y", color=grid, linewidth=0.6)
        ax.tick_params(colors=ink, length=2)
    axes[0].set_ylabel("Macro RMSE (cm)", color=ink)
    axes[0].set_ylim(bottom=0)
    axes[-1].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    path = paper_dir / "figures" / "external_rmse_by_horizon.pdf"
    fig.savefig(path)
    written.append(path)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(domains), figsize=(3.5, 2.0), sharey=True)
    rng = np.random.default_rng(0)  # jitter only; no statistic depends on it
    for ax, d in zip(axes, domains):
        hs = sorted(d["horizons"])
        for k, h in enumerate(hs):
            vals = np.array(list(d["horizons"][h]["event_delta_rmse_m"].values())) * 1000
            x = k + rng.uniform(-0.18, 0.18, len(vals))
            ax.scatter(x, vals, s=6, color="#6b6b6b", alpha=0.6, linewidths=0)
            ax.plot([k - 0.28, k + 0.28], [np.median(vals)] * 2, color=ink, linewidth=1.5)
        ax.axhline(0, color=ink, linewidth=0.8)
        ax.set_xticks(range(len(hs)), [f"{h}" for h in hs])
        ax.set_xlabel("Horizon (min)", color=ink)
        ax.set_title(d["short"], fontsize=8, color=ink)
        ax.grid(axis="y", color=grid, linewidth=0.6)
        ax.tick_params(colors=ink, length=2)
    axes[0].set_ylabel("ΔRMSE per event (mm)", color=ink)
    fig.tight_layout()
    path = paper_dir / "figures" / "external_event_delta.pdf"
    fig.savefig(path)
    written.append(path)
    plt.close(fig)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--paper-dir", type=Path, default=Path("paper"))
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} already exists; use a new output directory")

    domains = [domain_record(spec) for spec in DOMAINS]
    cost = costs()
    (args.paper_dir / "tables").mkdir(parents=True, exist_ok=True)
    (args.paper_dir / "figures").mkdir(parents=True, exist_ok=True)
    tex = args.paper_dir / "tables" / "external_transfer.tex"
    tex.write_text(latex_table(domains), encoding="utf-8")
    figs = figures(domains, args.paper_dir)

    args.out.mkdir(parents=True)
    record = {
        "scope": SCOPE,
        "domains": domains,
        "costs": cost,
        "outputs": [str(tex)] + [str(f) for f in figs],
    }
    (args.out / "consolidated.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.out / "tables.md").write_text(markdown(domains, cost), encoding="utf-8")
    for output in record["outputs"] + [str(args.out / "tables.md")]:
        print(output)


if __name__ == "__main__":
    main()
