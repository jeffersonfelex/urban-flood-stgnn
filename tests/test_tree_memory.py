import numpy as np
import pytest

from urban_flood_stgnn.baselines import BoostedTrees, tree_features
from urban_flood_stgnn.data import Windows


@pytest.mark.parametrize("mixed_timesteps", [False, True])
def test_stepwise_tree_fit_preserves_original_training_rows_and_predictions(
    dataset, mixed_timesteps
):
    xgb = pytest.importorskip("xgboost")
    _, _, splits, norm, _ = dataset
    if mixed_timesteps:
        splits["train"][0].minutes *= 3
    windows = Windows(splits["train"], norm, history_minutes=180, horizons=[45, 90, 180], stride=16)
    # Reference the previous sample-first assembly for a nontrivial rollout step.
    step = 2
    rows = []
    for i in range(len(windows)):
        sample = windows.sample(i)
        graph = norm.graph_tensors(sample["event"].graph)
        valid = sample["mask"][step]
        if valid.any():
            rows.append((tree_features(sample, graph)[valid], sample["y"][step, valid]))
    reference = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        random_state=19,
        n_jobs=1,
        objective="reg:squarederror",
    )
    reference.fit(np.concatenate([x for x, _ in rows]), np.concatenate([y for _, y in rows]))
    candidate = BoostedTrees(seed=19).fit(windows)
    assert len(candidate.estimators) == 12
    validation = Windows(
        splits["val"], norm, history_minutes=180, horizons=[45, 90, 180], stride=16
    ).sample(0)
    graph = norm.graph_tensors(validation["event"].graph)
    np.testing.assert_array_equal(
        candidate.predict(validation, graph)[step],
        reference.predict(tree_features(validation, graph)),
    )
