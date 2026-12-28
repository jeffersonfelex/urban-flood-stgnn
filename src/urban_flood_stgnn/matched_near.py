"""Optional control of the matched-information study (protocol, amendment 4).

Same network, seeds, batches and epochs as `graph_real`, but the pipes are replaced by the
Euclidean minimum spanning tree of the drainage nodes, and each manhole is coupled to its
nearest cell. Surface links stay. It asks whether the real pipe layout adds anything beyond
linking nearby manholes. Everything is written under RUN/near; the 27 networks and their
scores are only read.

    python -m urban_flood_stgnn.matched_near DATA --output RUN
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform

from urban_flood_stgnn import matched_graph as graph
from urban_flood_stgnn import matched_run as run
from urban_flood_stgnn.data import Graph
from urban_flood_stgnn.experiment import write_json
from urban_flood_stgnn.hybrid import reduce
from urban_flood_stgnn.matched import reciprocal_links
from urban_flood_stgnn.matched_simple import PRIMARY, TYPES, Settings, Study, save_json

NAMES = ("graph_real", "graph_near", "graph_rewired", "no_messages")


def near_links(source: Graph, points: np.ndarray, seed: int) -> tuple[np.ndarray, dict]:
    """Edge index of the control, and the share of each kind of link that is new.

    Pipes that already belong to the tree stay as they are. The others take the missing tree
    links, shortest with shortest, so every pipe attribute is kept once; their direction is
    drawn. Attributes follow the position of the link, as in `rewire`.
    """
    edges, moved = source.edge_index.copy(), {}
    pipes = reciprocal_links(source, "drain", "drain_reverse")
    drain = np.flatnonzero(source.node_type == TYPES["drain"])
    tree = minimum_spanning_tree(squareform(pdist(points[drain]))).tocoo()
    wanted = {frozenset(p) for p in zip(drain[tree.row].tolist(), drain[tree.col].tolist())}
    ends = edges[:, pipes[:, 0]].T
    real = [frozenset(pair) for pair in ends.tolist()]
    if not len(set(real)) == len(pipes) == len(wanted) == len(drain) - 1:
        raise ValueError("the drainage network is not a tree over all its nodes")

    def length(pair):
        a, b = sorted(pair)
        return float(np.linalg.norm(points[a] - points[b])), a, b

    free = sorted(
        (i for i, pair in enumerate(real) if pair not in wanted), key=lambda i: length(real[i])
    )
    new = sorted(wanted - set(real), key=length)
    rng = np.random.default_rng(seed)
    for i, pair in zip(free, new, strict=True):
        ends[i] = rng.permutation(sorted(pair))
    edges[:, pipes[:, 0]], edges[:, pipes[:, 1]] = ends.T, ends.T[::-1]
    moved["drain"] = len(free) / len(pipes)

    inlets = reciprocal_links(source, "drain_to_surface", "surface_to_drain")
    cells = np.flatnonzero(source.node_type == TYPES["surface"])
    ends = edges[:, inlets[:, 0]].T
    nearest = cells[cKDTree(points[cells]).query(points[ends[:, 0]])[1]]
    moved["drain_to_surface"] = float(np.mean(nearest != ends[:, 1]))
    ends[:, 1] = nearest
    edges[:, inlets[:, 0]], edges[:, inlets[:, 1]] = ends.T, ends.T[::-1]
    return edges, moved


def near_result(rows, seeds: int, outcome: str) -> dict:
    """The two paired differences and the first reading that applies."""
    names = [run.cell_name(n, *PRIMARY) for n in NAMES]
    table, families = run.outcome_table(rows, seeds, outcome, names)

    def interval(a, b):
        return run.family_bootstrap(table, families, lambda m: m[:, a] - m[:, b], 0.0125, 10_000)

    layout, proximity = interval(0, 1), interval(1, 2)
    if layout["high"] < 0:
        reading = "real layout adds beyond proximity"
    elif layout["low"] > 0:
        reading = "real layout is worse than proximity"
    elif proximity["high"] < 0:
        reading = "proximity reproduces the gain"
    else:
        reading = "inconclusive"
    return dict(
        reading=reading,
        rmse_cm=dict(zip(names, (100 * table.mean(axis=0)).tolist(), strict=True)),
        real_minus_near_m=layout,
        near_minus_rewired_m=proximity,
    )


def train_one(study: Study, links: dict, root: Path, base: str, outer: int, seed: int) -> list:
    """Bases and network of one fold and seed; its open base files are released on return."""
    bases = graph.Bases(study, outer, seed, root / "bases")
    bases.build(base)
    # The stored base of the 27 networks must be reproduced: same correction problem.
    for path in bases.root.glob("held_*.npy"):
        stored = root.parent.parent / "networks" / "bases" / bases.root.name / path.name
        if not np.allclose(np.load(path), np.load(stored), atol=1e-5, equal_nan=True):
            raise ValueError(f"{path.name} differs from the base of the main networks")
    file = root / f"graph_near_fold{outer}_seed{seed}.pt"
    # `graph_rewired` is the variant whose links come from the given table.
    return graph.train(study, bases, "graph_rewired", links, graph.EPOCHS, file)["history"]


def train(study: Study, links: dict, root: Path, base: str) -> dict:
    """Train the nine networks and judge convergence before any score exists."""
    done = root / "convergence.json"
    jobs = [(f, s) for f in run.DECISION_FOLDS for s in study.settings.seeds]
    if not done.exists():
        histories = {
            f"graph_near_fold{f}_seed{s}": train_one(study, links, root, base, f, s)
            for f, s in jobs
        }
        epochs = graph.EPOCHS
        result = dict(
            epochs=epochs,
            unconverged=[n for n, h in histories.items() if not graph.converged(h, epochs)],
            drift={n: graph.drift(h, epochs) for n, h in histories.items()},
            histories=histories,
        )
        save_json(done, result)
    for outer, seed in jobs:
        graph.Bases(study, outer, seed, root / "bases").drop_training()
    return run.read_json(done)


def near(study: Study, folder: Path, base: str, commit: str) -> dict:
    """Build the control, train it, score the primary cell and apply the reading rule."""
    if not (folder / "decision.json").exists():
        raise ValueError("run `evaluate` of the main study first")
    out = folder / "near"
    code = (*run.FROZEN_CODE, "matched_near")
    links, moved = {}, {}
    for name, source in study.graphs.items():
        for seed in study.settings.seeds:
            links[name, seed], moved[f"{name}|{seed}"] = near_links(
                source, study.coordinates[name], seed
            )
    guard = dict(base=base, torch=version("torch"), moved=moved)
    run.guard(out, folder, code, study.settings, **guard)
    convergence = train(study, links, out / "networks", base)
    for outer in run.DECISION_FOLDS:
        for realization, seed in enumerate(study.settings.seeds):
            path = out / "scores" / f"fold{outer}_seed{seed}_graph_near.json"
            if path.exists():
                continue
            bases = graph.Bases(study, outer, seed, out / "networks" / "bases")
            file = out / "networks" / f"graph_near_fold{outer}_seed{seed}.pt"
            trained = graph.train(study, bases, "graph_rewired", links, graph.EPOCHS, file)
            sums: dict = defaultdict(lambda: np.zeros(7))
            for case, issue in study.windows((outer,)):
                depth = graph.forecast(study, bases, trained, case, issue, [PRIMARY], realization)
                label = run.cell_name("graph_near", *PRIMARY)
                study.score(sums, label, case, issue, seed, depth[0])
            save_json(path, dict(rows=reduce(sums)))
            print(f"{time.strftime('%H:%M:%S')} {path.stem}", flush=True)
    rows = run.load_rows(out / "scores", run.DECISION_FOLDS)
    rows += run.load_rows(folder / "network_scores", run.DECISION_FOLDS)
    result = dict(
        commit=commit,
        base=base,
        moved=moved,
        unconverged=convergence["unconverged"],
        outcomes={o: near_result(rows, len(study.settings.seeds), o) for o in run.OUTCOMES},
    )
    write_json(out / "near.json", result)
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="folder of the main run")
    parser.add_argument("--folds", type=Path, default=Path("configs/hybrid/folds.json"))
    parser.add_argument("--catalog", type=Path, default=Path("configs/storage/ufb_all.json"))
    args = parser.parse_args(argv)
    from urban_flood_stgnn.drive_storage import read_catalog, verify

    if run.digest(args.folds) != run.FOLDS_SHA256:
        raise ValueError("folds file differs from the approved folds.json")
    verify(args.data, read_catalog(args.catalog))
    commit, decisions = run.committed(), run.frozen(args.output)
    settings = Settings(threads=6, device="cuda")
    study, _ = run.open_study(args.data, args.folds, args.output, settings)
    print(json.dumps(near(study, args.output, decisions["base"], commit), indent=2))


if __name__ == "__main__":
    main()
