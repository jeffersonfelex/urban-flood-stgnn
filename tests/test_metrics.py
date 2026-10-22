import numpy as np
import pytest

from urban_flood_stgnn.metrics import (
    alert_metrics,
    bootstrap_events,
    choose_threshold,
    classification,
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
