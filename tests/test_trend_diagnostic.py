import numpy as np

from urban_flood_stgnn.trend_diagnostic import linear_trend, phases, summarize


def test_trend_uses_finite_history_and_last_anchor_and_clips():
    history = np.array([[1.0, 1.0, np.nan], [2.0, np.nan, 4.0], [3.0, 0.0, np.nan]])
    predicted = linear_trend(history, np.array([0.0, 1.0, 2.0]), np.array([1.0, 3.0]))
    np.testing.assert_allclose(predicted, [[4.0, 0.0, 4.0], [6.0, 0.0, 4.0]])
    # Prediction has no future argument; changing a held-out future cannot affect it.
    np.testing.assert_allclose(linear_trend(history, np.arange(3), np.array([1.0, 3.0])), predicted)


def test_phase_labels_are_horizon_specific_and_missing_is_unknown():
    path = np.array(
        [[0.0, 2.0, 1.0, 1.0, 1.0], [1.0, 3.0, 0.5, 1.0, np.nan], [2.0, 2.0, 0.0, 1.0005, 1.0]]
    )
    assert phases(path).tolist() == ["rise", "peak", "recession", "near_stationary", "unknown"]
    assert phases(path[:2])[1] == "rise"


def test_bootstrap_averages_seeds_not_independent_observations():
    rows = []
    for network in ("one", "two"):
        for model, scores in (("persistence", [1.0]), ("reference", [2.0, 4.0])):
            for seed, score in enumerate(scores):
                rows.append(
                    dict(
                        model=model,
                        seed=seed,
                        network=network,
                        event="shared_id",
                        family="storm",
                        horizon_minutes=15,
                        node_group="all",
                        phase="all",
                        count=10,
                        rmse_m=score,
                        mae_m=score,
                        bias_m=0.0,
                    )
                )
    summary, paired = summarize(rows)
    overall = next(r for r in paired if r["network"] == "ALL")
    assert overall["events"] == 2
    assert overall["clusters"] == 1
    assert overall["mean"] == 2.0
    assert overall["ci95"] == [2.0, 2.0]
    assert (
        next(r for r in summary if r["network"] == "ALL" and r["model"] == "reference")["rmse_m"]
        == 3.0
    )
