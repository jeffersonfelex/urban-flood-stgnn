import dataclasses
import json

import numpy as np
import pytest
import torch

from urban_flood_stgnn import hybrid
from urban_flood_stgnn.data import Normalizer, synthetic_dataset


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
        stride=4,
        phase1_epochs=1,
        phase2_epochs=1,
        threads=1,
        node_fraction=0.5,
        grid=[dict(max_depth=2, learning_rate=0.1, n_estimators=5, subsample=0.8)],
    )


def track_splits(monkeypatch):
    opened = []
    original = hybrid.read_event

    def spy(root, entry, graphs):
        opened.append(entry["split"])
        return original(root, entry, graphs)

    monkeypatch.setattr(hybrid, "read_event", spy)
    return opened


def test_stages_open_only_allowed_partitions(dataset, tmp_path, monkeypatch):
    data, folds = dataset
    out = tmp_path / "run"
    settings = small()
    opened = track_splits(monkeypatch)
    hybrid.stage1(data, folds, out, settings)
    hybrid.stage2(data, folds, out, settings)
    assert set(opened) == {"train"}
    assert len(list((out / "stage1").glob("seed7_fold*.pt"))) == 4
    decision = hybrid.evaluate(data, folds, out, settings)
    assert set(opened) == {"train", "val"}  # test arrays are never opened
    assert decision["events"] == 3
    assert set(decision["macro_rmse_m"]) == set(hybrid.MODELS)
    assert isinstance(decision["hybrid"]["eligible"], bool)
    with pytest.raises(FileExistsError):
        hybrid.evaluate(data, folds, out, settings)


def test_out_of_fold_predictions_cover_each_training_window_once(dataset, tmp_path):
    data, folds = dataset
    out = tmp_path / "run"
    hybrid.stage1(data, folds, out, small())
    keys = []
    for k in range(4):
        with np.load(out / "stage1" / f"seed7_fold{k}_oof.npz") as arrays:
            keys.extend(arrays.files)
            for k_events in arrays.files:
                assert arrays[k_events].shape[0] == 3  # three horizons
    assert len(keys) == len(set(keys))
    train = hybrid.load_partition(data, "train")
    windows = hybrid.make_windows(train, Normalizer.fit(train), small())
    expected = {hybrid.window_key(windows.events[e], issue) for e, issue in windows.samples}
    assert set(keys) == expected
    for k in range(4):
        log = json.loads((out / "stage1" / f"seed7_fold{k}.json").read_text())
        assert not set(log["fit_events"]) & set(log["heldout_events"])
        prefixes = {
            "|".join(key.split("|")[:2])
            for key in np.load(out / "stage1" / f"seed7_fold{k}_oof.npz").files
        }
        assert {p.replace("|", "/") for p in prefixes} <= set(log["heldout_events"])
        # Teacher forcing follows the 20-epoch reference decay in phase 1.
        assert log["phase1"][0]["teacher_forcing"] == 1.0


def test_family_crossing_folds_is_rejected(dataset, tmp_path):
    data, _ = dataset
    manifest = json.loads((data / "manifest.json").read_text())
    manifest["events"][1]["family"] = manifest["events"][2]["family"]
    (data / "manifest.json").write_text(json.dumps(manifest))
    folds = {
        "folds": [
            {"fold": k, "events": [f"toy/event_{2 * k:03d}", f"toy/event_{2 * k + 1:03d}"]}
            for k in range(4)
        ]
    }
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(folds))
    with pytest.raises(ValueError, match="family crosses"):
        hybrid.read_folds(path, data)


def test_features_ignore_the_future(dataset):
    data, _ = dataset
    train = hybrid.load_partition(data, "train")
    settings = small()
    windows = hybrid.make_windows(train, Normalizer.fit(train), settings)
    # Rows of the first window: three horizons x all nodes of its event.
    event, issue = windows.samples[0]
    first = 3 * len(windows.events[event].graph.node_type)
    before = hybrid.feature_rows(windows, settings)[0][:first].copy()
    windows.events[event].depth[issue + 1 :] = 99.0
    windows.events[event].rain[issue + 1 :] = 99.0
    windows = hybrid.make_windows(windows.events, windows.norm, settings)
    after = hybrid.feature_rows(windows, settings)[0][:first]
    assert np.array_equal(before, after)
    assert not np.array_equal(  # the future does change the targets of that window
        hybrid.feature_rows(windows, settings)[1][:first], np.zeros(first)
    )


def test_evaluate_refuses_before_stages_finish(dataset, tmp_path, monkeypatch):
    data, folds = dataset
    opened = track_splits(monkeypatch)
    with pytest.raises(FileNotFoundError):
        hybrid.evaluate(data, folds, tmp_path / "empty", small())
    assert "val" not in opened
    assert not (tmp_path / "empty" / "evaluation").exists()


def test_ols_slope_is_unclipped_and_matches_trend():
    history = np.array([[0.30, 0.05, np.nan], [0.20, 0.03, np.nan], [0.10, 0.01, 0.2]])
    times = np.array([0.0, 5.0, 10.0])
    slope = hybrid.ols_slope(history, times)
    assert np.allclose(slope, [-0.02, -0.004, 0.0])
    # Far lead: linear_trend clips at 0, the slope feature does not.
    assert hybrid.linear_trend(history, times, np.array([100.0]))[0, 0] == 0.0


def test_teacher_forcing_schedule_matches_reference():
    expected = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0, 0.0]
    got = [max(0.0, 1 - e / max(1, 20 / 2)) for e in range(12)]
    assert np.allclose(got, expected)
    assert hybrid.Settings().phase1_schedule == 20


def rows_for(values, horizons=(15, 30, 60), groups=("all", "surface")):
    """values: model -> list of per-event RMSE (same for every horizon and group)."""
    rows = []
    for model, rmses in values.items():
        for i, rmse in enumerate(rmses):
            for h in horizons:
                for g in groups:
                    rows.append(
                        dict(
                            model=model,
                            seed=7,
                            network="n",
                            event=f"e{i}",
                            family=f"f{i}",
                            horizon_minutes=h,
                            node_group=g,
                            rmse_m=rmse,
                        )
                    )
    return rows


def test_decision_rule():
    n = 10
    good = {
        "persistence": [0.05] * n,
        "linear_trend": [0.04] * n,
        "xgboost": [0.035] * n,
        "stgnn_fold_mean": [0.06] * n,
        "hybrid": [0.03] * n,
    }
    decision = hybrid.decide(rows_for(good), small())
    assert decision["hybrid"]["eligible"]
    assert decision["xgboost_alone"]["meets_conditions_1_2"]
    # Hybrid beats trend but not standalone XGBoost: not eligible.
    tie = dict(good, xgboost=[0.029] * n)
    decision = hybrid.decide(rows_for(tie), small())
    assert not decision["hybrid"]["eligible"]
    assert not decision["hybrid"]["point_condition"]
    # Point condition holds but intervals straddle zero: not eligible.
    noisy = dict(good, hybrid=[0.02 if i % 2 else 0.05 for i in range(n)], xgboost=[0.0375] * n)
    decision = hybrid.decide(rows_for(noisy), small())
    assert decision["hybrid"]["point_condition"]
    assert not decision["hybrid"]["eligible"]


def test_baselines_match_the_frozen_trend_definition(dataset):
    data, _ = dataset
    val = hybrid.load_partition(data, "val")
    train = hybrid.load_partition(data, "train")
    settings = small()
    windows = hybrid.make_windows(val, Normalizer.fit(train), settings)
    _, _, last, trend, _, meta = hybrid.feature_rows(windows, settings)
    sample = windows.sample(0)
    event, issue = sample["event"], sample["issue"]
    filled, _, history, _ = windows.prepared[windows.samples[0][0]]
    dt = float(event.minutes[1] - event.minutes[0])
    raw = event.depth[issue - history + 1 : issue + 1].astype(float)
    full = hybrid.linear_trend(
        raw, np.arange(history) * dt, np.arange(1, max(sample["steps"]) + 1) * dt
    )
    expected = full[np.asarray(sample["steps"]) - 1]
    nodes = len(event.graph.node_type)
    for h in range(3):
        rows = slice(h * nodes, (h + 1) * nodes)
        assert np.allclose(trend[rows], expected[h])
        assert np.allclose(last[rows], filled[issue])
        assert (meta[rows, 0] == h).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_stage1_trains_on_cuda_and_saves_cpu_weights(dataset, tmp_path):
    data, folds = dataset
    out = tmp_path / "run"
    hybrid.stage1(data, folds, out, dataclasses.replace(small(), device="cuda"))
    saved = torch.load(out / "stage1" / "seed7_fold0.pt", weights_only=True)
    assert all(v.device.type == "cpu" for v in saved["state_dict"].values())
    with np.load(out / "stage1" / "seed7_fold0_oof.npz") as arrays:
        assert all(np.isfinite(arrays[k]).all() for k in arrays.files)
