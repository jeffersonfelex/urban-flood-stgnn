"""Euclidean-neighbour control of the matched-information study (protocol, amendment 4)."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from urban_flood_stgnn import matched_graph as graph
from urban_flood_stgnn import matched_near as near
from urban_flood_stgnn import matched_run as run
from urban_flood_stgnn.matched import reciprocal_links

# Test modules cannot import each other under pytest's importlib mode.
other = runpy.run_path(str(Path(__file__).with_name("test_matched_study.py")))
make_graph, make_study, make_rewired = (
    other[k] for k in ("make_graph", "make_study", "make_rewired")
)


def pairs(source, edges, forward, backward):
    links = reciprocal_links(source, forward, backward)
    assert (edges[:, links[:, 0]] == edges[::-1, links[:, 1]]).all()  # both directions together
    return edges[:, links[:, 0]].T.tolist()


def test_near_links_join_nearby_manholes_and_leave_the_surface_alone():
    source = make_graph(side=8, drains=10)
    points = np.random.default_rng(3).random((len(source.node_ids), 2)) * 1000
    points[:4] = [[0, 0], [1, 0], [2, 0], [3, 0]]  # pipes 0-1, 1-2, 2-3 are also the shortest
    edges, moved = near.near_links(source, points, 7)
    surface = source.edge_type == 1
    assert (edges[:, surface] == source.edge_index[:, surface]).all()
    pipes = pairs(source, edges, "drain", "drain_reverse")
    assert pipes[:3] == [[0, 1], [1, 2], [2, 3]]
    assert len({frozenset(p) for p in pipes}) == 9 and {n for p in pipes for n in p} == set(
        range(10)
    )
    total = lambda links: sum(np.linalg.norm(points[a] - points[b]) for a, b in links)  # noqa: E731
    assert total(pipes) < total(pairs(source, source.edge_index, "drain", "drain_reverse"))
    assert 0 < moved["drain"] <= 6 / 9
    for manhole, cell in pairs(source, edges, "drain_to_surface", "surface_to_drain"):
        distance = np.linalg.norm(points[10:] - points[manhole], axis=1)
        assert cell == 10 + distance.argmin()
    again, _ = near.near_links(source, points, 7)
    assert (again == edges).all()


@pytest.mark.parametrize(
    "real, close, rewired, reading",
    [
        (0.100, 0.110, 0.120, "real layout adds beyond proximity"),
        (0.110, 0.100, 0.120, "real layout is worse than proximity"),
        (0.100, 0.100, 0.120, "proximity reproduces the gain"),
        (0.100, 0.100, 0.100, "inconclusive"),
    ],
)
def test_near_readings(real, close, rewired, reading):
    values = dict(graph_real=real, graph_near=close, graph_rewired=rewired, no_messages=0.13)
    rng = np.random.default_rng(0)
    rows = [
        dict(
            model=run.cell_name(name, *near.PRIMARY),
            seed=seed,
            network="grid_2",
            event=f"e{e}",
            family=f"f{e}",
            horizon_minutes=30,
            node_group="drain",
            rmse_m=value + 0.002 * rng.standard_normal(),
        )
        for name, value in values.items()
        for seed in (7, 19, 43)
        for e in range(30)
    ]
    assert near.near_result(rows, 3, "b")["reading"] == reading


def test_control_runs_beside_the_main_study_and_changes_none_of_its_files(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "FROZEN", tmp_path / "frozen.json")
    folder = tmp_path / "run"
    (folder / "inputs").mkdir(parents=True)
    (folder / "inputs" / "inputs.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(graph, "LAYERS", 1)
    monkeypatch.setattr(graph, "EPOCHS", 1)
    monkeypatch.setattr(graph, "drift", lambda history, end: 0.01)
    monkeypatch.setattr(run.shutil, "disk_usage", lambda _: SimpleNamespace(free=2**40))
    monkeypatch.setattr(run, "DECISION_FOLDS", (1,))
    for module in (graph, run):
        monkeypatch.setattr(module, "CELLS", (near.PRIMARY, ("10%", 0.25)))
    study = make_study(cache=folder / "tuning")
    with pytest.raises(ValueError, match="evaluate"):
        near.near(study, folder, "global_ridge", "abc")
    run.score_simple(study, 1, [near.PRIMARY], folder / "simple")
    (folder / "contrasts.json").write_text("{}", encoding="utf-8")
    rewired = make_rewired(study)
    run.train_networks(study, rewired, folder, "global_ridge", False)
    run.evaluate(study, rewired, folder, "global_ridge", "abc")
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    result = near.near(study, folder, "global_ridge", "abc")
    assert {p: p.read_bytes() for p in before} == before
    assert set(result["outcomes"]) == {"a", "b"} and result["unconverged"] == []
    rows = run.load_rows(folder / "near" / "scores", (1,))
    assert {r["model"] for r in rows} == {run.cell_name("graph_near", *near.PRIMARY)}
    assert near.near(study, folder, "global_ridge", "abc") == result  # resumes
