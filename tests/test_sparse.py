import json

import numpy as np
import pytest
import torch

from urban_flood_stgnn import hybrid, sparse
from urban_flood_stgnn.data import synthetic_dataset


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "data"
    synthetic_dataset(root, events=12)
    manifest = json.loads((root / "manifest.json").read_text())
    for i, entry in enumerate(manifest["events"]):
        entry["split"] = "train" if i < 8 else "val" if i < 11 else "test"
    (root / "manifest.json").write_text(json.dumps(manifest))
    folds = {
        "folds": [
            {"fold": k, "events": [f"toy/event_{2 * k:03d}", f"toy/event_{2 * k + 1:03d}"]}
            for k in range(4)
        ]
    }
    path = tmp_path / "folds.json"
    path.write_text(json.dumps(folds))
    return root, path


def small():
    return hybrid.Settings(
        seeds=[7],
        stride=8,
        message_layers=3,
        phase1_epochs=1,
        phase2_epochs=1,
        threads=1,
        node_fraction=1.0,
        grid=[dict(max_depth=2, learning_rate=0.1, n_estimators=5, subsample=0.8)],
    )


def all_forecasts(events, norm, sensors, settings, booster):
    """Every method's forecast for the first window, from that window's inputs."""
    windows = sparse.SparseWindows(events, norm, sensors, settings)
    sample = windows.sample(0)
    result = sparse.interpolation_forecasts(
        sample, windows, sparse.build_near(windows, sparse.IDW_SENSORS)
    )
    near = sparse.build_near(windows, sparse.XGB_SENSORS)
    features = sparse.sensor_features(sample, windows, near)
    result["xgboost_sensors"] = booster.predict(features.reshape(-1, features.shape[-1]))
    for name in sparse.NEURAL:
        torch.manual_seed(0)
        model = sparse.build_model(norm, name, settings).eval()
        key = hybrid.window_key(sample["event"], sample["issue"])
        result[name] = hybrid.stgnn_depths(model, windows)[key]
    return result, sample["issue"]


def test_hidden_history_and_future_never_change_any_forecast(dataset):
    data, _ = dataset
    settings = small()
    events = sparse.load_train(data)
    norm = sparse.SparseNormalizer.fit_sparse(events[2:])
    sensors = sparse.sensors_for(events, 0.10, 7)
    held = events[:2]
    near_windows = sparse.SparseWindows(events[2:], norm, sensors, settings)
    x, y = sparse.training_rows(near_windows, 7, 1.0)
    booster = hybrid.xgb(settings.grid[0], 7, 1)
    booster.fit(x, y)
    before, issue = all_forecasts(held, norm, sensors, settings, booster)
    hidden = ~sensors["toy"]
    held[0].depth[: issue + 1, hidden] += 5.0  # history nobody observes
    held[0].depth[issue + 1 :] += 3.0  # the future
    held[0].rain[issue + 1 :] += 1e-3
    after, _ = all_forecasts(held, norm, sensors, settings, booster)
    for name in before:
        np.testing.assert_array_equal(before[name], after[name], err_msg=name)
    held[0].depth[issue, sensors["toy"]] += 1.0  # monitored history must matter
    seen, _ = all_forecasts(held, norm, sensors, settings, booster)
    assert not np.array_equal(before["idw_persistence"], seen["idw_persistence"])
    assert not np.array_equal(before["stgnn"], seen["stgnn"])


def test_training_never_feeds_hidden_truth_and_excludes_the_held_fold(dataset, monkeypatch):
    data, folds_file = dataset
    events = sparse.load_train(data)
    fit, held = sparse.split_fold(events, hybrid.read_folds(folds_file, data)[0])
    norm = sparse.SparseNormalizer.fit_sparse(fit)
    held[0].depth += 100.0
    np.testing.assert_array_equal(
        norm.climate["toy"], sparse.SparseNormalizer.fit_sparse(fit).climate["toy"]
    )
    assert norm.climate["toy"].max() < 50
    settings = small()
    sensors = sparse.sensors_for(events, 0.10, 7)
    windows = sparse.SparseWindows(fit, norm, sensors, settings)
    model = sparse.build_model(norm, "stgnn", settings)
    masks = []
    forward = model.forward

    def spy(*args, **kwargs):
        masks.append(kwargs["teacher_mask"])
        return forward(*args, **kwargs)

    monkeypatch.setattr(model, "forward", spy)
    hybrid.train_fixed(model, windows, settings, 7, 1, True, 1, windows.sensors)
    hidden = torch.as_tensor(~sensors["toy"])
    assert masks and not any(mask[:, :, hidden].any() for mask in masks)


def test_sensor_sets_are_nested_stratified_and_repeatable():
    node_type = np.array([0] * 20 + [1] * 200)
    one, ten = (sparse.sensor_mask(node_type, c, 7) for c in (0.01, 0.10))
    assert (ten[one]).all() and sparse.sensor_mask(node_type, 1.0, 7).all()
    assert [ten[:20].sum(), ten[20:].sum()] == [2, 20]
    assert [one[:20].sum(), one[20:].sum()] == [1, 2]
    np.testing.assert_array_equal(ten, sparse.sensor_mask(node_type, 0.10, 7))


def test_surface_edges_go_both_ways_and_distances_follow_length(dataset):
    data, _ = dataset
    events = sparse.load_train(data)
    graph = events[0].graph
    surface = graph.edge_type == 1
    pairs = set(zip(*graph.edge_index[:, surface].tolist(), strict=True))
    assert all((b, a) in pairs for a, b in pairs)
    assert events[0].flow.shape[1] == len(graph.edge_type)
    near, distance = sparse.neighbors(graph, np.array([0]), 4)
    # toy chain 0-1-2 with 10 m pipes; the coupling edge 1 -> 4 has 10 m in the fixture
    np.testing.assert_allclose(distance[0, :3], [0, 10, 20], atol=1e-4)
    values = sparse.interpolate(np.array([2.0]), np.array([0]), near, distance)
    np.testing.assert_allclose(values, 2.0)


def test_decision_requires_every_comparator(dataset):
    def rows(stgnn):
        return [
            dict(
                model=m,
                network="n",
                event=f"e{i}",
                family=f"f{i}",
                horizon_minutes=h,
                node_group=g,
                rmse_m=(stgnn if m == "stgnn" else 1.0) + 0.001 * i,
            )
            for m in ("stgnn", *sparse.COMPARATORS)
            for i in range(6)
            for h in (15, 30, 60)
            for g in ("all", "surface")
        ]

    assert sparse.decide(rows(0.9))["graph_helps"]
    assert not sparse.decide(rows(0.97))["graph_helps"]  # under the 5 % margin
    worse = rows(0.9)
    for r in worse:
        if r["model"] == "idw_trend" and r["horizon_minutes"] in (15, 30):
            r["rmse_m"] -= 0.5
    assert not sparse.decide(worse)["graph_helps"]
    surface = rows(0.9)
    for r in surface:
        if r["model"] == "stgnn" and r["node_group"] == "surface" and r["horizon_minutes"] < 60:
            r["rmse_m"] += 0.5
    assert not sparse.decide(surface)["graph_helps"]


def test_end_to_end_on_the_training_split_only(dataset, tmp_path, monkeypatch):
    data, folds_file = dataset
    settings = small()
    opened = []
    original = hybrid.read_event

    def spy(root, entry, graphs):
        opened.append(entry["split"])
        return original(root, entry, graphs)

    monkeypatch.setattr(hybrid, "read_event", spy)
    folds = hybrid.read_folds(folds_file, data)
    train = sparse.load_train(data)
    out = tmp_path / "run"
    sparse.train_neural(train, folds, out, settings, 0.10)
    sparse.train_xgboost(train, folds, out, settings, 0.10)
    rows = sparse.evaluate(train, folds, out, settings, 0.10)
    assert set(opened) == {"train"}
    assert {r["model"] for r in rows} == {"stgnn", *sparse.COMPARATORS}
    assert {r["event"] for r in rows} == {f"event_{i:03d}" for i in range(8)}
    assert (out / "coverage_10" / "evaluation" / "decision.json").exists()
    with pytest.raises(FileExistsError):
        sparse.evaluate(train, folds, out, settings, 0.10)
    report = sparse.time_one_epoch(train, folds, tmp_path / "timing", settings)
    assert report["projected_main_hours"] > 0
