"""Run the matched-information study stage by stage (docs/matched_information_protocol.md).

prepare -> pilot -> time -> freeze -> contrasts, train -> evaluate. `map` is descriptive.
Every stage resumes: finished files are skipped, and a stage refuses to continue with other
code, settings or inputs. Stages that score require the code and protocol to be committed;
stages after the pilot also require the committed `configs/matched/frozen.json`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import time
from collections import defaultdict
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from statistics import fmean

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from urban_flood_stgnn.experiment import write_json
from urban_flood_stgnn.hybrid import FOLDS_SHA256, digest, read_folds, reduce
from urban_flood_stgnn.matched import rewire, sensor_levels
from urban_flood_stgnn.matched_simple import (
    CELLS,
    GRAPH_FREE,
    LEVELS,
    METHODS,
    PRIMARY,
    PRIMARY_HORIZON,
    TYPES,
    Settings,
    Study,
    canonical,
    fits_of,
    load_cases,
    rain_tables,
    save_json,
)

FT = 0.3048
ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = "docs/matched_information_protocol.md"
FROZEN = ROOT / "configs/matched/frozen.json"
DECISION_FOLDS = (1, 2, 3)
CAP_HOURS = 40
MIN_MOVED = 0.8
MARGIN = 0.05
OUTCOMES = {"a": ("all", ""), "b": ("drain", "_2")}  # node group and network suffix
SIMPLE_CODE = ("matched", "matched_simple", "sparse", "hybrid", "data")
NETWORK_CODE = (*SIMPLE_CODE, "matched_graph", "models", "experiment")
FROZEN_CODE = (*NETWORK_CODE, "matched_run")  # also the scoring and the decision rules
SOURCES = {
    "rain": "xgb_near_norain_net",
    "sensors": "rain_only_net",
    "network": "xgb_near",
}
# Descriptive: relative RMSE increase of going one step back; the first is a source alone.
ORDERS = {
    "rain first": ("climatology", "rain_only", "xgb_near", "xgb_graph"),
    "sensors first": ("climatology", "xgb_near_norain", "xgb_near", "xgb_graph"),
}
COMMITTED = ("src/urban_flood_stgnn", "configs", PROTOCOL)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# Inputs and provenance ---------------------------------------------------------------------


def read_coordinates(raw: Path, graphs: dict) -> dict[str, np.ndarray]:
    """Node positions (m) from the static CSVs of each network, in graph node order."""
    result = {}
    for name, graph in graphs.items():
        folder = raw / f"Model_{name.rsplit('_', 1)[-1]}" / "train"
        points = {}
        for file, prefix in (
            ("1d_nodes_static.csv", "drain_"),
            ("2d_nodes_static.csv", "surface_"),
        ):
            with (folder / file).open(newline="", encoding="utf-8-sig") as stream:
                for row in csv.DictReader(stream):
                    key = f"{prefix}{row['node_idx']}"
                    if key in points:
                        raise ValueError(f"{folder / file}: node {key} appears twice")
                    points[key] = float(row["position_x"]) * FT, float(row["position_y"]) * FT
        missing = [i for i in graph.node_ids.tolist() if i not in points]
        if missing:
            raise ValueError(f"{name}: {len(missing)} nodes have no coordinates")
        result[name] = np.array([points[i] for i in graph.node_ids.tolist()])
    return result


def reach(graph, sensors: np.ndarray, hidden: np.ndarray) -> dict[str, float]:
    """Share of evaluated nodes a sensor message can reach in one step and in the history."""
    n = len(graph.node_ids)
    links = coo_matrix((np.ones(graph.edge_index.shape[1]), graph.edge_index), shape=(n, n))
    hops = dijkstra(links.tocsr(), unweighted=True, indices=np.flatnonzero(sensors), min_only=True)
    return {f"{limit} hops": float((hops[hidden] <= limit).mean()) for limit in (3, 36)}


def prepare(data, raw, folds_file, run, settings, recorded=Path("configs/sparse/sensors.json")):
    """Write coordinates, sensors, rainfall and rewirings once, with their hashes."""
    root = run / "inputs"
    if (root / "inputs.json").exists():
        raise ValueError("inputs already prepared; use another run folder")
    cases, graphs = load_cases(data)
    coordinates = read_coordinates(raw, graphs)
    levels = {
        (n, s): sensor_levels(g.node_type, s) for n, g in graphs.items() for s in settings.seeds
    }
    sets = read_json(recorded)["sets"]
    for (name, seed), masks in levels.items():
        for level in ("1%", "10%"):
            if np.flatnonzero(masks[level]).tolist() != sets[f"{name}|{level[:-1]}|{seed}"]:
                raise ValueError("sensor sets differ from the recorded ones")
    # Amendment 1: a sensor on a cell without depth has nothing to report and is dropped.
    alive = {c.network: np.isfinite(c.depth).any(axis=0) for c in cases}
    dropped = {}
    for (name, seed), masks in levels.items():
        lost = masks["10%"] & ~alive[name]
        dropped[f"{name}|{seed}"] = graphs[name].node_ids[lost].tolist()
        levels[name, seed] = {k: mask & alive[name] for k, mask in masks.items()}
    rains = rain_tables(cases)
    folds = read_folds(folds_file, data)
    study = Study(cases, graphs, coordinates, levels, rains, folds, settings)  # runs the checks
    rewired, report = {}, {}
    for (name, seed), masks in levels.items():
        control, moved = rewire(graphs[name], seed)
        if name.endswith("_2") and min(moved.values()) < MIN_MOVED:
            raise ValueError(f"{name}, seed {seed}: rewiring moved too few links: {moved}")
        rewired[f"{name}|{seed}"] = control.edge_index
        hidden = study.hidden(name, seed, "10%")
        report[f"{name}|{seed}"] = dict(
            moved=moved,
            sensors={k: int(m.sum()) for k, m in masks.items()},
            evaluated={
                t: int((hidden & (graphs[name].node_type == c)).sum()) for t, c in TYPES.items()
            },
            reach_real=reach(graphs[name], masks[PRIMARY[0]], hidden),
            reach_rewired=reach(control, masks[PRIMARY[0]], hidden),
        )
    root.mkdir(parents=True, exist_ok=True)
    np.savez(root / "coordinates.npz", **coordinates)
    np.savez(
        root / "sensors.npz",
        **{f"{n}|{s}|{k}": m for (n, s), v in levels.items() for k, m in v.items()},
    )
    np.savez(root / "rains.npz", **rains)
    np.savez(root / "rewired.npz", **rewired)
    files = ("coordinates", "sensors", "rains", "rewired")
    record = dict(
        manifest_sha256=digest(data / "manifest.json"),
        folds_sha256=digest(folds_file),
        files={f: digest(root / f"{f}.npz") for f in files},
        without_depth={n: int((~a).sum()) for n, a in study.alive.items()},
        dropped_sensors=dropped,
        networks=report,
    )
    write_json(root / "inputs.json", record)
    return record


def open_study(data, folds_file, run, settings) -> tuple[Study, dict]:
    """Load the prepared inputs after checking their hashes; also returns rewired links."""
    root = run / "inputs"
    record = read_json(root / "inputs.json")
    if record["manifest_sha256"] != digest(data / "manifest.json"):
        raise ValueError("dataset differs from the prepared inputs")
    if record["folds_sha256"] != digest(folds_file):
        raise ValueError("folds differ from the prepared inputs")
    arrays = {}
    for name, expected in record["files"].items():
        if digest(root / f"{name}.npz") != expected:
            raise ValueError(f"{name}.npz changed after it was prepared")
        with np.load(root / f"{name}.npz", allow_pickle=False) as stored:
            arrays[name] = {k: stored[k] for k in stored.files}
    levels: dict = defaultdict(dict)
    for key, mask in arrays["sensors"].items():
        name, seed, level = key.split("|")
        levels[name, int(seed)][level] = mask
    cases, graphs = load_cases(data)
    guard(run / "tuning", run, SIMPLE_CODE, settings)
    study = Study(
        cases,
        graphs,
        arrays["coordinates"],
        dict(levels),
        arrays["rains"],
        read_folds(folds_file, data),
        settings,
        cache=run / "tuning",
    )
    rewired = {}
    for key, index in arrays["rewired"].items():
        name, seed = key.split("|")
        rewired[name, int(seed)] = index
    return study, rewired


def code_hashes(names) -> dict[str, str]:
    """SHA-256 of each module with LF line endings, so a Git checkout cannot change it."""
    texts = {n: Path(__file__).with_name(f"{n}.py").read_text(encoding="utf-8") for n in names}
    return {name: hashlib.sha256(text.encode()).hexdigest() for name, text in texts.items()}


def guard(folder: Path, run: Path, code, settings, **extra) -> None:
    """Record what a folder of results was computed with; refuse to mix it with anything else."""
    plan = dict(
        inputs_sha256=digest(run / "inputs" / "inputs.json"),
        code_sha256=code_hashes(code),
        settings=json.loads(json.dumps(asdict(settings))),
        xgboost=version("xgboost"),
        **extra,
    )
    path = folder / "plan.json"
    if path.exists():
        previous = read_json(path)
        changed = [k for k in plan if plan[k] != previous.get(k)]
        if changed:
            raise ValueError(f"{folder} was computed with another {', '.join(changed)}")
        return
    folder.mkdir(parents=True, exist_ok=True)
    write_json(path, plan)


def committed() -> str:
    """Commit of the code and protocol; refuses uncommitted changes before any score."""

    def git(*args):
        quiet = ("-c", "maintenance.auto=false", "-c", "gc.auto=0")
        command = ["git", "-C", str(ROOT), *quiet, *args]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()

    if changes := git("status", "--porcelain", "--", *COMMITTED):
        raise ValueError(f"commit these files before scoring:\n{changes}")
    if "à espera de aprovação" in (ROOT / PROTOCOL).read_text(encoding="utf-8"):
        raise ValueError(f"{PROTOCOL} has an amendment that the user has not approved")
    return git("rev-parse", "HEAD")


def frozen(run: Path) -> dict:
    """The committed pilot decisions, checked against this run and this code."""
    if not FROZEN.exists():
        raise ValueError(f"run `freeze` and commit {FROZEN} first")
    record = read_json(FROZEN)
    if record["inputs_sha256"] != digest(run / "inputs" / "inputs.json"):
        raise ValueError("frozen decisions belong to other inputs")
    if record["code_sha256"] != code_hashes(FROZEN_CODE):
        raise ValueError("code changed after the decisions were frozen")
    return record


# Simple methods ----------------------------------------------------------------------------


def score_simple(study: Study, outer: int, cells, root: Path) -> None:
    """Fit every simple method on the other folds and score `outer`, one file per fit."""
    folds = tuple(f for f in sorted(set(study.fold.values())) if f != outer)
    for realization, seed in enumerate(study.settings.seeds):
        for method in METHODS:
            for level, cv in fits_of(method, cells):
                path = root / score_name(outer, seed, method, level, cv)
                if path.exists():
                    continue
                tuned = method not in ("climatology", "idw")
                chosen = study.choose(method, folds, seed) if tuned else None
                fitting = time.perf_counter()
                model = study.fit(method, folds, level, cv, seed)
                scoring = time.perf_counter()
                sums: dict = defaultdict(lambda: np.zeros(7))
                for case, issue in study.windows((outer,)):
                    view = study.view(case, issue, level, cv, realization, seed, folds)
                    depth = study.climate(folds)[case.network] + model.predict(view)
                    study.score(sums, cell_name(method, level, cv), case, issue, seed, depth)
                ended = time.perf_counter()
                seconds = dict(fit=scoring - fitting, score=ended - scoring)
                save_json(path, dict(params=chosen, seconds=seconds, rows=reduce(sums)))
                print(
                    f"{time.strftime('%H:%M:%S')} {path.stem} {sum(seconds.values()):.0f}s",
                    flush=True,
                )


def cell_name(method: str, level: str, cv: float) -> str:
    return f"{method}|{level}|{cv}"


def score_name(outer, seed, method, level, cv) -> str:
    return f"fold{outer}_seed{seed}_{method}_k{LEVELS.index(level)}_cv{int(cv * 100)}.json"


def load_rows(root: Path, folds) -> list[dict]:
    rows = []
    for outer in folds:
        for path in sorted(root.glob(f"fold{outer}_seed*.json")):
            rows += read_json(path)["rows"]
    return rows


# Outcomes and statistics -------------------------------------------------------------------


def event_means(rows, seeds: int, horizon=PRIMARY_HORIZON, value="rmse_m") -> dict:
    """{(model, node group): {(network, event, family): mean over the seeds}}."""
    found = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["horizon_minutes"] == horizon and r[value] is not None:
            identity = r["network"], r["event"], r["family"]
            found[r["model"], r["node_group"]][identity].append(r[value])
    result = {}
    for key, events in found.items():
        if value == "rmse_m" and any(len(v) != seeds for v in events.values()):
            raise ValueError(f"{key}: some seeds are missing")
        result[key] = {k: fmean(v) for k, v in events.items()}
    return result


def outcome_table(rows, seeds: int, outcome: str, models) -> tuple[np.ndarray, list[str]]:
    """Per-event RMSE (m) [events, models] on common events, and each event's family."""
    group, suffix = OUTCOMES[outcome]
    means = event_means(rows, seeds)
    columns = [means[model, group] for model in models]
    events = sorted(k for k in columns[0] if k[0].endswith(suffix))
    if any(sorted(k for k in c if k[0].endswith(suffix)) != events for c in columns):
        raise ValueError("methods were scored on different events")
    return np.array([[c[e] for c in columns] for e in events]), [e[2] for e in events]


def family_bootstrap(table, families, statistic, tail: float, repetitions: int, seed=7) -> dict:
    """Estimate and two-sided interval of a statistic of the event-weighted model means."""
    labels, index = np.unique(np.asarray(families), return_inverse=True)
    sums = np.zeros((len(labels), table.shape[1]))
    np.add.at(sums, index, table)
    counts = np.bincount(index)
    draws = np.random.default_rng(seed).integers(0, len(labels), (repetitions, len(labels)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
    low, high = np.quantile(statistic(means), [tail, 1 - tail])
    return dict(
        estimate=float(statistic(table.mean(axis=0)[None])[0]),
        low=float(low),
        high=float(high),
        events=len(table),
        families=len(labels),
    )


def sources_result(rows, seeds: int, outcome: str) -> dict:
    """Primary result: relative RMSE increase when one source is removed from the full model."""
    names = list(SOURCES)
    models = [cell_name(*canonical(m, *PRIMARY)) for m in ("xgb_graph", *SOURCES.values())]
    table, families = outcome_table(rows, seeds, outcome, models)

    def interval(statistic):
        return family_bootstrap(table, families, statistic, 0.002, 50_000)

    added = {n: interval(lambda m, i=i: m[:, i + 1] / m[:, 0] - 1) for i, n in enumerate(names)}
    pairs = {
        (a, b): interval(lambda m, i=i, j=j: (m[:, i + 1] - m[:, j + 1]) / m[:, 0])
        for i, a in enumerate(names)
        for j, b in enumerate(names)
        if i < j
    }

    def beats(a, b):
        return pairs[a, b]["low"] > 0 if (a, b) in pairs else pairs[b, a]["high"] < 0

    top = [n for n in names if added[n]["low"] > 0 and all(beats(n, o) for o in names if o != n)]
    return dict(
        contributions={
            n: dict(
                **v,
                reading="adds" if v["low"] > 0 else "hinders" if v["high"] < 0 else "inconclusive",
            )
            for n, v in added.items()
        },
        differences={f"{a} - {b}": v for (a, b), v in pairs.items()},
        adds_most=top[0] if top else "no defined order",
    )


def graph_result(rows, seeds: int, outcome: str, unconverged: list[str]) -> dict:
    """Second question: the three conditions and the first reading that applies."""
    simple = [cell_name(*canonical(m, *PRIMARY)) for m in GRAPH_FREE]
    table, _ = outcome_table(rows, seeds, outcome, simple)
    best = simple[int(table.mean(axis=0).argmin())]
    networks = [cell_name(v, *PRIMARY) for v in ("graph_real", "graph_rewired", "no_messages")]
    topology = cell_name("xgb_graph", *PRIMARY)
    table, families = outcome_table(rows, seeds, outcome, [*networks, best, topology])

    def interval(statistic):
        return family_bootstrap(table, families, statistic, 0.0125, 10_000)

    reduction = interval(lambda m: 1 - m[:, 0] / m[:, 3])
    rewired = interval(lambda m: m[:, 0] - m[:, 1])
    silent = interval(lambda m: m[:, 0] - m[:, 2])
    first = reduction["estimate"] >= MARGIN and reduction["low"] > 0
    controls = rewired["high"] < 0 and silent["high"] < 0
    if first and controls:
        reading = "graph helps"
        if any(not name.startswith("graph_real") for name in unconverged):
            reading = "rule met, control not converged"
    elif first:
        reading = "lacks specificity"
    elif reduction["high"] < 0:
        reading = "worse than the best simple method"
        if silent["low"] > 0:
            reading += "; messages make it worse"
    elif reduction["low"] > 0:
        reading = "small gain"
    elif reduction["high"] < MARGIN:
        reading = "no relevant gain"
    else:
        reading = "inconclusive"
    means = table.mean(axis=0)
    return dict(
        reading=reading,
        best_simple=best,
        rmse_cm=dict(zip([*networks, best, topology], (100 * means).tolist(), strict=True)),
        reduction_vs_best_simple=reduction,
        difference_vs_rewired_m=rewired,
        difference_vs_no_messages_m=silent,
        topology_without_messages_suffices=bool(first and controls and means[4] <= means[0]),
        unconverged=unconverged,
    )


def describe(study: Study, rows) -> list[dict]:
    """Event-mean metrics of every model, horizon, network, node type and initial state."""
    wet = {}
    for case in study.cases:
        cells = case.depth[0][study.graphs[case.network].node_type == 1]
        wet[case.network, case.event_id] = np.mean(cells > 0.1) > 0.5
    result = []
    for horizon in study.settings.horizons:
        values = {
            v: event_means(rows, len(study.settings.seeds), horizon, v)
            for v in ("rmse_m", "mae_m", "bias_m", "csi")
        }
        for (model, group), events in values["rmse_m"].items():
            for network in ("", *sorted({k[0] for k in events})):
                for start in ("any", "dry", "wet"):
                    chosen = [
                        k
                        for k in events
                        if k[0].startswith(network)
                        and (start == "any" or wet[k[0], k[1]] == (start == "wet"))
                    ]
                    if not chosen:
                        continue
                    row = dict(
                        model=model,
                        horizon_minutes=horizon,
                        network=network or "both",
                        node_group=group,
                        start=start,
                        events=len(chosen),
                    )
                    for name, table in values.items():
                        known = [
                            table[model, group][k]
                            for k in chosen
                            if k in table.get((model, group), {})
                        ]
                        row[name] = fmean(known) if known else None
                    result.append(row)
    return result


# Stages ------------------------------------------------------------------------------------


def pilot(study: Study, run: Path, commit: str) -> dict:
    """Score the simple methods on fold 0 over the whole map; this only selects the base."""
    root = run / "pilot"
    guard(root, run, SIMPLE_CODE, study.settings)
    score_simple(study, 0, CELLS, root)
    seeds, rows = len(study.settings.seeds), load_rows(root, (0,))
    maps, space = {}, {}
    for outcome in OUTCOMES:
        maps[outcome] = {
            cell_name(m, k, cv): 100
            * float(
                outcome_table(rows, seeds, outcome, [cell_name(*canonical(m, k, cv))])[0].mean()
            )
            for m in METHODS
            for k, cv in CELLS
            if k != "0" or "norain" not in m
        }

        def best(level, values=maps[outcome]):
            return min(GRAPH_FREE, key=lambda m: values[cell_name(m, level, PRIMARY[1])])

        now, more = best(PRIMARY[0]), best("10%")
        error = maps[outcome][cell_name(now, *PRIMARY)]
        lower = maps[outcome][cell_name(more, "10%", PRIMARY[1])]
        space[outcome] = dict(
            best=now, rmse_cm=error, best_10=more, rmse_10_cm=lower, fall_cm=error - lower
        )
    summary = dict(commit=commit, base=space["a"]["best"], space=space, map_rmse_cm=maps)
    write_json(root / "summary.json", summary)
    write_json(root / "description.json", describe(study, rows))
    (root / "report.md").write_text(pilot_report(summary), encoding="utf-8")
    return summary


def pilot_report(summary: dict) -> str:
    lines = [
        "# Piloto (dobra 0)",
        "",
        "RMSE médio por evento em 30 min, em cm, nos nós sem sensor. Simulações.",
        "",
        f"**Base escolhida:** `{summary['base']}`.",
    ]
    for outcome, title in (("a", "(a) todos os nós, duas redes"), ("b", "(b) drenagem do Model_2")):
        values, space = summary["map_rmse_cm"][outcome], summary["space"][outcome]
        header = [f"{k} / {cv:g}" for k, cv in CELLS]
        lines += ["", f"## {title}", "", "| k / CV | " + " | ".join(header) + " |"]
        lines.append("|---|" + "---:|" * len(CELLS))
        for method in METHODS:
            cells = [values.get(cell_name(method, k, cv)) for k, cv in CELLS]
            shown = ["–" if v is None else f"{v:.2f}" for v in cells]
            lines.append(f"| `{method}` | " + " | ".join(shown) + " |")
        lines += [
            "",
            f"Melhor sem grafo na célula primária: `{space['best']}`, {space['rmse_cm']:.2f} cm. "
            f"Com 10% de sensores: `{space['best_10']}`, {space['rmse_10_cm']:.2f} cm "
            f"(queda de {space['fall_cm']:.2f} cm).",
        ]
    return "\n".join(lines) + "\n"


def time_epochs(study: Study, rewired: dict, run: Path) -> dict:
    """One epoch per variant with discarded weights, and the projected cost of the networks."""
    from urban_flood_stgnn import matched_graph as graph

    seed, settings = study.settings.seeds[0], study.settings
    bases = graph.FlatBases(study, DECISION_FOLDS[0], seed)
    held = study.windows(DECISION_FOLDS)
    seconds, forecasts = {}, {}
    for variant in graph.VARIANTS:
        trained = graph.train(study, bases, variant, rewired, 1)
        seconds[variant] = trained["history"][0]["seconds"]
        started = time.perf_counter()
        for case, issue in (sample := held[:: max(1, len(held) // 8)]):
            graph.forecast(study, bases, trained, case, issue, CELLS, 0)
        forecasts[variant] = (time.perf_counter() - started) / len(sample)
    base = read_json(run / "pilot" / "summary.json")["base"]

    def spent(fits, fit=1, score=1) -> float:
        """Pilot seconds of these (method, level, error) fits over the seeds, repeated."""
        names = [score_name(0, s, *fit) for s in settings.seeds for fit in fits]
        parts = [read_json(run / "pilot" / name)["seconds"] for name in names]
        return sum(fit * p["fit"] + score * p["score"] for p in parts)

    def tuned(methods) -> float:
        """Seconds the pilot took to choose hyperparameters on its three pairs of folds."""
        names = [
            f"{m}_seed{s}_fit{pair}.json"
            for m in methods
            for s in settings.seeds
            for pair in ("12", "13", "23")
        ]
        paths = [p for n in names if (p := run / "tuning" / n).exists()]
        return sum(read_json(p)["seconds"] for p in paths)

    everything = [(m, *cell) for m in METHODS for cell in fits_of(m, CELLS)]
    primary = {canonical(m, *PRIMARY) for m in METHODS}
    base_fits = {canonical(base, *cell) for cell in CELLS}
    folds = len(DECISION_FOLDS)
    epoch = folds * len(settings.seeds) * sum(seconds.values())
    # Contrasts tune on the three pairs of folds with fold 0. The base adds four single folds,
    # each half of a pair, and for every fit on three folds, three fits on two folds that
    # predict their held fold with three rainfall realizations.
    hours = dict(
        pilot=(tuned(METHODS) + spent(everything)) / 3600,
        contrasts=(tuned(METHODS) + folds * spent(primary)) / 3600,
        map=folds * spent([f for f in everything if f not in primary]) / 3600,
        base=(2 / 3 * tuned({f[0] for f in base_fits}) + folds * spent(base_fits, 3, 10)) / 3600,
        epochs=graph.EPOCHS * epoch / 3600,
        evaluation=len(settings.seeds) * len(held) * sum(forecasts.values()) / 3600,
    )
    total, extra = sum(hours.values()), graph.EXTRA_EPOCHS * epoch / 3600
    result = dict(
        epoch_seconds=seconds,
        hours=hours,
        total_hours=total,
        extra_epochs_hours=extra,
        fits_cap=total <= CAP_HOURS,
        extra_epochs_fit=total + extra <= CAP_HOURS,
    )
    (run / "time").mkdir(parents=True, exist_ok=True)
    write_json(run / "time" / "timing.json", result)
    return result


def freeze(run: Path) -> dict:
    """Write the decisions that must be committed before any decision fold is scored."""
    if FROZEN.exists():
        raise ValueError(f"{FROZEN} already exists; changing it requires an amendment")
    timing, inputs = (
        read_json(run / "time" / "timing.json"),
        read_json(run / "inputs" / "inputs.json"),
    )
    if not timing["fits_cap"]:
        raise ValueError(
            f"projection of {timing['total_hours']:.1f} h exceeds {CAP_HOURS} h; stop and ask"
        )
    summary = read_json(run / "pilot" / "summary.json")
    record = dict(
        base=summary["base"],
        pilot_commit=summary["commit"],
        extra_epochs_fit=timing["extra_epochs_fit"],
        timing=timing,
        inputs_sha256=digest(run / "inputs" / "inputs.json"),
        inputs=inputs,
        code_sha256=code_hashes(FROZEN_CODE),
    )
    FROZEN.parent.mkdir(parents=True, exist_ok=True)
    write_json(FROZEN, record)
    return record


def contrasts(study: Study, run: Path, commit: str) -> dict:
    """Primary result: XGBoost versions on the decision folds at the primary cell."""
    root = run / "simple"
    guard(root, run, FROZEN_CODE, study.settings)
    for outer in DECISION_FOLDS:
        score_simple(study, outer, [PRIMARY], root)
    seeds, rows = len(study.settings.seeds), load_rows(root, DECISION_FOLDS)
    result = dict(commit=commit, cell=PRIMARY, horizon_minutes=PRIMARY_HORIZON, outcomes={})
    for outcome in OUTCOMES:
        models = [cell_name(*canonical(m, *PRIMARY)) for m in METHODS]
        means = 100 * outcome_table(rows, seeds, outcome, models)[0].mean(axis=0)
        rmse = dict(zip(METHODS, means.tolist(), strict=True))
        result["outcomes"][outcome] = dict(
            **sources_result(rows, seeds, outcome),
            rmse_cm=rmse,
            orders={
                name: {b: rmse[a] / rmse[b] - 1 for a, b in zip(steps, steps[1:], strict=False)}
                for name, steps in ORDERS.items()
            },
        )
    write_json(run / "contrasts.json", result)
    primary = {cell_name(*canonical(m, *PRIMARY)) for m in METHODS}
    write_json(
        run / "contrasts_description.json",
        describe(study, [r for r in rows if r["model"] in primary]),
    )
    return result


def train_networks(study: Study, rewired: dict, run: Path, base: str, extra_fits: bool) -> dict:
    """Train the 27 networks; extend all of them once if any has not converged."""
    from urban_flood_stgnn import matched_graph as graph

    root = run / "networks"
    guard(root, run, NETWORK_CODE, study.settings, base=base, torch=version("torch"))
    done = root / "convergence.json"
    jobs = [(f, s) for f in DECISION_FOLDS for s in study.settings.seeds]

    def run_all(epochs):
        if not (root / "bases").exists() and shutil.disk_usage(root).free < 12 * 2**30:
            raise OSError("free at least 12 GiB: the base forecasts take about 7 GiB")
        histories = {}
        for outer, seed in jobs:
            bases = graph.Bases(study, outer, seed, root / "bases")
            bases.build(base)
            for variant in graph.VARIANTS:
                name = f"{variant}_fold{outer}_seed{seed}"
                trained = graph.train(study, bases, variant, rewired, epochs, root / f"{name}.pt")
                histories[name] = trained["history"]
        return histories

    if not done.exists():
        epochs = graph.EPOCHS
        histories = run_all(epochs)
        first = [n for n, h in histories.items() if not graph.converged(h, epochs)]
        if first and extra_fits:
            epochs += graph.EXTRA_EPOCHS
            histories = run_all(epochs)
        result = dict(
            epochs=epochs,
            unconverged_at_15=first,
            unconverged=[n for n, h in histories.items() if not graph.converged(h, epochs)],
            drift={n: graph.drift(h, epochs) for n, h in histories.items()},
            histories=histories,
        )
        save_json(done, result)
    for outer, seed in jobs:
        graph.Bases(study, outer, seed, root / "bases").drop_training()
    return read_json(done)


def evaluate(study: Study, rewired: dict, run: Path, base: str, commit: str) -> dict:
    """Score the 27 networks and their base over the map, then apply the decision rule."""
    from urban_flood_stgnn import matched_graph as graph

    root, scores = run / "networks", run / "network_scores"
    if not (root / "convergence.json").exists():
        raise ValueError("finish `train` first: convergence is judged before any score")
    if not (run / "contrasts.json").exists():
        raise ValueError("run `contrasts` first: it scores the methods without a graph")
    guard(root, run, NETWORK_CODE, study.settings, base=base, torch=version("torch"))
    guard(scores, run, FROZEN_CODE, study.settings, base=base)
    convergence = read_json(root / "convergence.json")
    for outer in DECISION_FOLDS:
        for realization, seed in enumerate(study.settings.seeds):
            bases = graph.Bases(study, outer, seed, root / "bases")
            for variant in (*graph.VARIANTS, "base"):
                path = scores / f"fold{outer}_seed{seed}_{variant}.json"
                if path.exists():
                    continue
                if variant != "base":
                    file = root / f"{variant}_fold{outer}_seed{seed}.pt"
                    trained = graph.train(
                        study, bases, variant, rewired, convergence["epochs"], file
                    )
                sums: dict = defaultdict(lambda: np.zeros(7))
                for case, issue in study.windows((outer,)):
                    if variant == "base":
                        depths = [bases.depth(case, issue, *cell, realization) for cell in CELLS]
                    else:
                        depths = graph.forecast(
                            study, bases, trained, case, issue, CELLS, realization
                        )
                    for cell, depth in zip(CELLS, depths, strict=True):
                        study.score(sums, cell_name(variant, *cell), case, issue, seed, depth)
                save_json(path, dict(rows=reduce(sums)))
                print(f"{time.strftime('%H:%M:%S')} {path.stem}", flush=True)
    networks = load_rows(scores, DECISION_FOLDS)
    rows = networks + load_rows(run / "simple", DECISION_FOLDS)
    result = dict(
        commit=commit,
        base=base,
        epochs=convergence["epochs"],
        outcomes={
            o: graph_result(rows, len(study.settings.seeds), o, convergence["unconverged"])
            for o in OUTCOMES
        },
    )
    write_json(run / "decision.json", result)
    write_json(run / "decision_description.json", describe(study, networks))
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    stages = ("prepare", "pilot", "time", "freeze", "contrasts", "map", "train", "evaluate")
    parser.add_argument("stage", choices=stages)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw", type=Path, help="folder with Model_1 and Model_2 (prepare only)")
    parser.add_argument("--folds", type=Path, default=Path("configs/hybrid/folds.json"))
    parser.add_argument("--catalog", type=Path, default=Path("configs/storage/ufb_all.json"))
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument(
        "--device", choices=("cuda", "cpu"), default="cuda", help="XGBoost and networks"
    )
    args = parser.parse_args(argv)
    if digest(args.folds) != FOLDS_SHA256:
        raise ValueError("folds file differs from the approved folds.json")
    run, settings = args.output, Settings(threads=args.threads, device=args.device)
    if args.stage == "freeze":
        print(json.dumps(freeze(run), indent=2))
        return
    from urban_flood_stgnn.drive_storage import read_catalog, verify

    verify(args.data, read_catalog(args.catalog))
    if args.stage == "prepare":
        if args.raw is None:
            parser.error("prepare needs --raw")
        print(json.dumps(prepare(args.data, args.raw, args.folds, run, settings), indent=2))
        return
    commit = committed()
    decisions = None if args.stage in ("pilot", "time") else frozen(run)
    study, rewired = open_study(args.data, args.folds, run, settings)
    if args.stage == "pilot":
        pilot(study, run, commit)
        print((run / "pilot" / "report.md").read_text(encoding="utf-8"))
    elif args.stage == "time":
        print(json.dumps(time_epochs(study, rewired, run), indent=2))
    elif args.stage == "contrasts":
        print(json.dumps(contrasts(study, run, commit), indent=2))
    elif args.stage == "map":
        guard(run / "simple", run, FROZEN_CODE, settings)
        for outer in DECISION_FOLDS:
            score_simple(study, outer, CELLS, run / "simple")
        write_json(
            run / "map_description.json",
            describe(study, load_rows(run / "simple", DECISION_FOLDS)),
        )
    elif args.stage == "train":
        result = train_networks(
            study, rewired, run, decisions["base"], decisions["extra_epochs_fit"]
        )
        print(json.dumps({k: v for k, v in result.items() if k != "histories"}, indent=2))
    else:
        print(json.dumps(evaluate(study, rewired, run, decisions["base"], commit), indent=2))


if __name__ == "__main__":
    main()
