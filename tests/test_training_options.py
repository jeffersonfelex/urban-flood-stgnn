import json

import numpy as np
import pytest
import torch

from urban_flood_stgnn.experiment import Config, penalty, run
from urban_flood_stgnn.metrics import classification


def test_huber_is_linear_for_large_errors_and_quadratic_for_small():
    big = torch.tensor([5.0]), torch.tensor([0.0])
    small = torch.tensor([0.5]), torch.tensor([0.0])
    assert float(penalty(*big, "mse")) == 25.0 and float(penalty(*big, "huber")) == 4.5
    assert float(penalty(*small, "huber")) == pytest.approx(0.5 * 0.25)


def test_roc_auc_is_reported_and_undefined_for_a_single_class():
    truth = np.array([0, 0, 1, 1])
    assert classification(truth, np.array([0.1, 0.2, 0.8, 0.9]))["roc_auc"] == 1.0
    assert classification(truth, np.array([0.9, 0.8, 0.2, 0.1]))["roc_auc"] == 0.0
    assert classification(np.zeros(4), np.linspace(0, 1, 4))["roc_auc"] is None
    matrix = classification(truth, np.array([0.1, 0.6, 0.8, 0.4]), threshold=0.5)
    assert (matrix["tp"], matrix["fp"], matrix["fn"], matrix["tn"]) == (1, 1, 1, 1)


def test_adamw_without_decay_matches_adam_so_defaults_are_unchanged():
    def trained(optimizer_class, **kwargs):
        torch.manual_seed(0)
        layer = torch.nn.Linear(3, 1)
        optimizer = optimizer_class(layer.parameters(), lr=0.01, **kwargs)
        for _ in range(5):
            optimizer.zero_grad()
            layer(torch.ones(4, 3)).pow(2).mean().backward()
            optimizer.step()
        return layer.weight.detach()

    torch.testing.assert_close(
        trained(torch.optim.Adam), trained(torch.optim.AdamW, weight_decay=0.0)
    )


def test_config_rejects_invalid_optimization_options():
    for bad in ({"weight_decay": -1.0}, {"lr_schedule": "step"}, {"loss": "l1"}):
        with pytest.raises(ValueError, match="lr_schedule"):
            Config("d", "o", **bad).validate()


@pytest.mark.parametrize("schedule", ["plateau", "cosine"])
def test_training_runs_with_every_optimization_option(dataset, tmp_path, schedule):
    root, _, _, _, _ = dataset
    output = tmp_path / "run"
    run(
        Config(
            str(root),
            str(output),
            models=["stgnn"],
            seeds=[7],
            epochs=3,
            patience=3,
            hidden_dim=8,
            message_layers=1,
            stride=8,
            weight_decay=0.01,
            lr_schedule=schedule,
            loss="huber",
            aux_weights={"peak": 0.5},
        )
    )
    history = json.loads((output / "stgnn_seed7/history.json").read_text())
    rates = [row["learning_rate"] for row in history]
    assert rates[0] == pytest.approx(0.001)
    if schedule == "cosine":
        assert rates[-1] < rates[0]  # cosine anneals every epoch
    report = json.loads((output / "stgnn_seed7/report.json").read_text())
    horizon = report["events"][0]["horizons"]["15"]
    assert horizon["depth_m"]["rmse"] is not None
    assert "roc_auc" in horizon["flood"]
