import numpy as np
import pytest

from urban_flood_stgnn.metrics import (
    alert_metrics,
    bootstrap_events,
    choose_threshold,
    classification,
    cluster_bootstrap,
    peak_metrics,
    regression,
)


def test_regression_constant_nse_and_missing_values():
    metrics = regression(np.array([1, 1, np.nan]), np.array([2, 2, 100]))
    assert metrics["count"] == 2
    assert metrics["mae"] == metrics["rmse"] == 1
    assert metrics["nse"] is None
    assert regression([np.nan], [0])["mae"] is None


def test_flood_confusion_and_validation_threshold():
    metrics = classification([1, 1, 0, 0], [0.9, 0.2, 0.7, 0.1])
    assert metrics["tp"] == metrics["fp"] == metrics["fn"] == metrics["tn"] == 1
    assert metrics["csi"] == pytest.approx(1 / 3)
    assert metrics["false_alarm_ratio"] == 0.5
    assert choose_threshold([0, 0], [0.1, 0.2]) == pytest.approx(0.5)


def test_bootstrap_resamples_events_deterministically():
    assert bootstrap_events([1, 2, 3]) == bootstrap_events([1, 2, 3])
    assert bootstrap_events([])["ci95"] is None


def test_alert_lead_missed_onset_and_false_episode(dataset):
    _, events, _, _, _ = dataset
    event = events[0]
    event.depth[:] = 0
    event.depth[12:15, 0] = 1
    prob = np.zeros((8, 6))
    prob[4, 0] = 0.9
    record = {"issue": 7, "prob": prob, "mask": np.ones_like(prob, dtype=bool)}
    result = alert_metrics(event, [record], 0.5)
    assert result["evaluable_node_event_onsets"] == 1
    assert result["mean_lead_minutes"] == 75
    assert result["missed_onsets"] == 0
    prob[:] = 0
    assert alert_metrics(event, [record], 0.5)["missed_onsets"] == 1
    event.depth[:] = 0
    prob[:, 0] = 1
    assert alert_metrics(event, [record], 0.5)["false_alert_node_episodes"] == 1


def test_false_alert_episodes_merge_only_adjacent_windows(dataset):
    _, events, _, _, _ = dataset
    event = events[0]
    event.depth[:] = 0
    prob, mask = np.ones((8, 6)), np.ones((8, 6), dtype=bool)
    # Stride 2: issues 7, 9, 11 form one episode per node; 15 follows a gap.
    records = [{"issue": i, "prob": prob, "mask": mask} for i in (15, 7, 11, 9)]
    assert alert_metrics(event, records, 0.5)["false_alert_node_episodes"] == 2 * 6
    event.depth[12:15, 0] = 1
    hidden = mask.copy()
    hidden[12 - 7 - 1, 0] = False
    result = alert_metrics(event, [{"issue": 7, "prob": prob, "mask": hidden}], 0.5)
    assert result["evaluable_node_event_onsets"] == 0
    assert alert_metrics(event, [], 0.5)["mean_lead_minutes"] is None


def test_peak_metrics_ignore_unobserved_nodes():
    truth = np.array([[0.0, 5.0], [1.0, 5.0]])
    prediction = np.array([[0.5, 0.0], [0.0, 0.0]])
    mask = np.array([[True, False], [True, False]])
    assert peak_metrics(truth, prediction, mask, 15) == {
        "peak_mae_m": 0.5,
        "peak_time_mae_minutes": 15.0,
    }
    assert peak_metrics(truth, prediction, np.zeros_like(mask), 15)["peak_mae_m"] is None


def test_cluster_bootstrap_resamples_whole_storm_families():
    values = [1, 1, 1, 1, -1, -1, -1, -1, None]
    families = ["a"] * 4 + ["b"] * 4 + ["c"]
    result = cluster_bootstrap(values, families)
    assert result["events"] == 8 and result["clusters"] == 2
    assert result["mean"] == 0
    # Two dependent clusters are far less informative than eight independent events.
    assert result["ci95"] == [-1, 1]
    assert bootstrap_events(values[:-1])["ci95"][1] < 1
    assert cluster_bootstrap([None], ["a"])["ci95"] is None
