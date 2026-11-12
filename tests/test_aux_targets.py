import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from urban_flood_stgnn.data import Normalizer, Windows
from urban_flood_stgnn.experiment import Config, grouped_mean, objective, run, seed_everything
from urban_flood_stgnn.models import Forecaster


def test_aux_targets_are_normalized_per_group_and_masked_where_absent(dataset):
    _, events, splits, norm, _ = dataset
    assert norm.flow_std.shape == norm.velocity_std.shape == (5,)
    assert norm.volume_std.shape == (2,)
    assert norm.volume_std[0] == 1.0  # drainage nodes store no volume in the fixture
    sample = Windows(splits["train"], norm, stride=8).sample(0)
    assert sample["velocity_mask"].all()
    assert sample["volume_mask"][:, :3].sum() == 0 and sample["volume_mask"][:, 3:].all()
    # Optional targets absent from an event are masked, never imputed as zero measurements.
    bare = [replace(e, velocity=None, volume=None) for e in splits["train"]]
    bare_norm = Normalizer.fit(bare)
    assert (bare_norm.velocity_std == 1).all() and (bare_norm.volume_std == 1).all()
    empty = Windows(bare, bare_norm, stride=8).sample(0)
    assert not empty["velocity_mask"].any() and not empty["volume_mask"].any()


def test_grouped_mean_keeps_small_groups_visible():
    error = torch.tensor([[[0.0, 0.0, 0.0, 0.0, 4.0]]])
    mask = torch.ones_like(error, dtype=torch.bool)
    groups = torch.tensor([0, 0, 0, 0, 1])
    assert float(grouped_mean(error, mask, groups, 2)) == 4.0  # pooled mean would be 0.8
    assert float(grouped_mean(error, torch.zeros_like(mask), groups, 2)) == 0.0


@pytest.mark.parametrize("name", ["velocity", "volume", "peak"])
def test_aux_loss_is_off_by_default_and_trains_its_head_when_weighted(windows, name):
    seed_everything(7)
    batch = next(windows.batches(2))
    graph = windows.norm.graph_tensors(batch["graph"])
    model = Forecaster(windows.norm, "stgnn", hidden=8, layers=1)
    output = model(batch["x"], graph, 8)
    assert output["velocity"].shape == (2, 8, 10) and output["volume"].shape == (2, 8, 6)
    head = {"velocity": model.velocity_head, "volume": model.volume_head}.get(
        name, model.depth_head
    )
    plain = objective(output, batch, graph, windows.norm)
    plain.backward(retain_graph=True)
    if name != "peak":  # depth_head also serves the base loss, so only check the aux heads
        assert all(p.grad is None or p.grad.abs().sum() == 0 for p in head.parameters())
    model.zero_grad()
    weighted = objective(output, batch, graph, windows.norm, aux_weights={name: 1.0})
    assert float(weighted) > float(plain)
    weighted.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters())


def test_peak_loss_ignores_nodes_without_observed_targets(windows):
    seed_everything(7)
    batch = next(windows.batches(2))
    graph = windows.norm.graph_tensors(batch["graph"])
    model = Forecaster(windows.norm, "stgnn", hidden=8, layers=1)
    batch["mask"][:, :, 0] = False  # node 0 never observed
    output = model(batch["x"], graph, 8)
    loss = objective(output, batch, graph, windows.norm, aux_weights={"peak": 1.0})
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_config_rejects_unknown_or_negative_aux_weights(tmp_path):
    with pytest.raises(ValueError, match="aux_weights"):
        Config("d", "o", aux_weights={"salinity": 1.0}).validate()
    with pytest.raises(ValueError, match="aux_weights"):
        Config("d", "o", aux_weights={"peak": -1.0}).validate()


def test_end_to_end_run_reports_auxiliary_targets_by_group(dataset, tmp_path):
    root, _, _, _, _ = dataset
    config = Config(
        str(root),
        str(tmp_path / "run"),
        models=["stgnn"],
        seeds=[7],
        epochs=1,
        hidden_dim=8,
        message_layers=1,
        stride=8,
        aux_weights={"velocity": 0.5, "volume": 0.5, "peak": 0.5},
    )
    run(config)
    report = json.loads((tmp_path / "run/stgnn_seed7/report.json").read_text())
    horizon = report["events"][0]["horizons"]["15"]
    assert set(horizon["volume_m3_by_node_type"]) == {"surface"}  # drainage nodes have no volume
    assert horizon["velocity_ms_by_relation"]["drain"]["count"] > 0
    assert "surface" in horizon["flow_m3s_by_relation"]
    # Without the aux weight the velocity head was never trained, so it is not reported.
    plain = Config(**{**config.__dict__, "output": str(tmp_path / "plain"), "aux_weights": {}})
    run(plain)
    report = json.loads((tmp_path / "plain/stgnn_seed7/report.json").read_text())
    assert report["events"][0]["horizons"]["15"]["velocity_ms_by_relation"] == {}
    assert np.isfinite(report["events"][0]["horizons"]["15"]["depth_m"]["rmse"])
