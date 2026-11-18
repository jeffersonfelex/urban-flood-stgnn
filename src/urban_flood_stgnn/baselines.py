"""Persistence and direct-horizon boosted trees with train-only fitting."""

from __future__ import annotations

import numpy as np


def tree_features(sample, graph_tensors):
    x = sample["x"]
    return np.concatenate(
        [
            x[-1],
            x.mean(axis=0),
            x.std(axis=0),
            x.max(axis=0),
            graph_tensors["static"].cpu().numpy(),
            graph_tensors["node_type"].cpu().numpy()[:, None],
        ],
        axis=-1,
    )


class BoostedTrees:
    """Separate node-depth regressor per rollout step, shared across all nodes.

    Future discharge is not estimated by this depth-only baseline. Edge metrics
    must therefore be marked unavailable instead of substituting zero discharge.
    """

    def __init__(self, seed=7):
        self.seed, self.estimators = seed, {}

    def fit(self, windows):
        from xgboost import XGBRegressor

        # Materialize one rollout step at a time to bound RAM on full datasets.
        steps = max(len(windows.sample(i)["y"]) for i in range(len(windows)))
        for step in range(steps):
            rows = []
            for i in range(len(windows)):
                sample = windows.sample(i)
                if step >= len(sample["y"]):
                    continue
                graph = windows.norm.graph_tensors(sample["event"].graph)
                features = tree_features(sample, graph)
                valid = sample["mask"][step]
                if valid.any():
                    rows.append((features[valid], sample["y"][step, valid]))
            if not rows:
                continue
            model = XGBRegressor(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.05,
                random_state=self.seed,
                n_jobs=1,
                objective="reg:squarederror",
            )
            model.fit(np.concatenate([x for x, _ in rows]), np.concatenate([y for _, y in rows]))
            self.estimators[step] = model
        return self

    def predict(self, sample, graph_tensors):
        features = tree_features(sample, graph_tensors)
        steps = len(sample["y"])
        if any(i not in self.estimators for i in range(steps)):
            raise ValueError("training data did not cover the requested forecast steps")
        return np.stack([self.estimators[i].predict(features) for i in range(steps)])


def persistence(sample):
    return np.repeat(sample["x"][-1, :, 0][None], len(sample["y"]), axis=0)
