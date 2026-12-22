import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from urban_flood_stgnn import matched
from urban_flood_stgnn.data import Event, Graph
from urban_flood_stgnn.sparse import both_ways


def make_graph(side=12, drains=20):
    """A street grid above a chain of pipes, each manhole coupled to one cell."""
    cell = np.arange(side * side).reshape(side, side) + drains
    surface = np.concatenate(
        [
            np.stack([cell[:, :-1].ravel(), cell[:, 1:].ravel()]),
            np.stack([cell[:-1].ravel(), cell[1:].ravel()]),
        ],
        axis=1,
    )
    pipe = np.stack([np.arange(drains - 1), np.arange(1, drains)])
    inlet = np.stack([np.arange(drains), cell.ravel()[: drains * 5 : 5]])
    parts = [(pipe, 0), (surface, 1), (inlet, 2), (inlet[::-1], 3), (pipe[::-1], 4)]
    edges = np.concatenate([p for p, _ in parts], axis=1)
    n = drains + side * side
    attr = np.full((edges.shape[1], 3), np.nan)
    attr[:, 0] = np.arange(edges.shape[1]) + 1.0
    attr[:, 1] = 0.01
    graph = Graph(
        network_id="grid",
        node_ids=np.array([f"n{i}" for i in range(n)]),
        node_type=np.array([0] * drains + [1] * side * side),
        static=np.ones((n, 5)),
        edge_index=edges,
        edge_type=np.concatenate([np.full(p.shape[1], kind) for p, kind in parts]),
        edge_attr=attr,
        flood_threshold=np.ones(n),
    )
    return both_ways(graph)


def make_event(steps=40):
    graph = make_graph()
    n = len(graph.node_ids)
    series = np.maximum(0, np.sin(np.arange(steps) / 5)) * 1e-5
    rain = np.where(graph.node_type == 1, series[:, None], np.nan)
    event = Event(
        event_id="e",
        family_id="f",
        start="2020-01-01",
        graph=graph,
        minutes=np.arange(steps) * 5.0,
        depth=np.random.default_rng(0).random((steps, n)),
        rain=rain,
        flow=np.full((steps, graph.edge_index.shape[1]), np.nan),
    )
    event.validate()
    return event, series


def test_sensor_levels_are_nested_and_match_the_recorded_sets():
    recorded = json.loads(Path("configs/sparse/sensors.json").read_text(encoding="utf-8"))["sets"]
    for network, drains, nodes in (("1", 17, 3733), ("2", 198, 4497)):
        node_type = np.array([0] * drains + [1] * (nodes - drains))
        for seed in (7, 19, 43):
            levels = matched.sensor_levels(node_type, seed)
            for label, percent in (("1%", 1), ("10%", 10)):
                key = f"urbanfloodbench_model_{network}|{percent}|{seed}"
                assert np.flatnonzero(levels[label]).tolist() == recorded[key]
            assert levels["0"].sum() == 0
            assert [levels["5"][:drains].sum(), levels["5"][drains:].sum()] == [1, 4]
            assert not (levels["5"] & ~levels["1%"]).any()
    with pytest.raises(ValueError, match="nested"):
        matched.sensor_levels(np.array([0] * 3 + [1] * 10), 7)


def test_shared_rain_reaches_drainage_and_leaves_targets_alone():
    event, series = make_event()
    np.testing.assert_allclose(matched.event_rain(event), series)
    noisy = matched.perturb_rain(series, "grid/e", 0, 0.5)
    seen = matched.with_input_rain(event, noisy)
    np.testing.assert_allclose(seen.rain, np.tile(noisy[:, None], seen.rain.shape[1]))
    assert seen.depth is event.depth
    assert np.isnan(event.rain[:, 0]).all()  # the source event is not modified
    event.rain[3, 50] *= 2
    with pytest.raises(ValueError, match="uniform"):
        matched.event_rain(event)
    event.rain[3, 50] = np.nan
    with pytest.raises(ValueError, match="incomplete"):
        matched.event_rain(event)


def test_perturbation_is_repeatable_paired_and_unbiased():
    series = np.array([0.0, 1.0, 2.0, 0.0])
    np.testing.assert_array_equal(matched.perturb_rain(series, "a", 0, 0), series)
    first = matched.perturb_rain(series, "a", 0, 0.25)
    np.testing.assert_array_equal(first, matched.perturb_rain(series, "a", 0, 0.25))
    assert (first[[0, 3]] == 0).all() and (first[1:3] > 0).all()
    assert not np.array_equal(first, matched.perturb_rain(series, "a", 1, 0.25))
    assert not np.array_equal(first, matched.perturb_rain(series, "b", 0, 0.25))
    # The event factor varies between events: long constant rain averages the step noise out.
    factors = [matched.perturb_rain(np.ones(400), f"e{i}", 0, 0.5).mean() for i in range(3000)]
    assert np.mean(factors) == pytest.approx(1, abs=0.04)
    assert np.std(factors) == pytest.approx(0.5, abs=0.06)


def test_rain_features_use_only_the_past():
    minutes = np.arange(60) * 5.0
    series = np.arange(60) * 1e-6
    features = matched.rain_features(series, minutes, 40)
    series[41:] = 9.0
    np.testing.assert_array_equal(features, matched.rain_features(series, minutes, 40))
    np.testing.assert_allclose(features[:3], [40e-6, 39e-6, 37.5e-6])
    assert features[5] == pytest.approx(sum(range(41)) * 1e-6 * 300)
    assert features[6] == 200


def test_rewiring_preserves_degree_type_and_reciprocity():
    graph = make_graph()
    before = graph.edge_index.copy()
    control, moved = matched.rewire(graph, 7)
    control.validate()
    np.testing.assert_array_equal(graph.edge_index, before)
    np.testing.assert_array_equal(control.edge_type, graph.edge_type)
    np.testing.assert_array_equal(control.edge_attr, graph.edge_attr)
    n = len(graph.node_ids)
    for relation in range(5):
        kind = graph.edge_type == relation
        for end in (0, 1):
            np.testing.assert_array_equal(
                np.bincount(graph.edge_index[end, kind], minlength=n),
                np.bincount(control.edge_index[end, kind], minlength=n),
            )
    triples = list(zip(*control.edge_index.tolist(), control.edge_type.tolist(), strict=True))
    assert max(Counter(triples).values()) == 1
    assert all(a != b for a, b, _ in triples)
    reverse = {0: 4, 4: 0, 1: 1, 2: 3, 3: 2}
    assert {(b, a, reverse[t]) for a, b, t in triples} == set(triples)
    assert set(moved) == {"surface", "drain", "drain_to_surface"} and min(moved.values()) > 0.8
    np.testing.assert_array_equal(control.edge_index, matched.rewire(graph, 7)[0].edge_index)
    assert not np.array_equal(control.edge_index, matched.rewire(graph, 19)[0].edge_index)


def test_rewiring_refuses_one_way_links():
    graph = make_graph()
    graph.edge_index[:, np.flatnonzero(graph.edge_type == 4)[0]] = [5, 9]
    with pytest.raises(ValueError, match="reverse edge"):
        matched.rewire(graph, 7)
