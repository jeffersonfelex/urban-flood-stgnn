import numpy as np
import pytest
import torch

from urban_flood_stgnn.experiment import objective, seed_everything
from urban_flood_stgnn.models import Forecaster


@pytest.mark.parametrize("kind", Forecaster.KINDS)
def test_models_roll_out_and_backpropagate(windows, kind):
    seed_everything(7)
    batch = next(windows.batches(2))
    graph = windows.norm.graph_tensors(batch["graph"])
    model = Forecaster(windows.norm, kind, hidden=8, layers=1)
    output = model(batch["x"], graph, 8)
    assert output["depth"].shape == (2, 8, 6)
    assert output["flow"].shape == (2, 8, 10)
    assert (output["depth"] * windows.norm.depth_std + windows.norm.depth_mean >= -1e-7).all()
    loss = objective(output, batch, graph, windows.norm, surface_only=kind == "cnn")
    loss.backward()
    assert np.isfinite(float(loss.detach()))
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    model.eval()
    with pytest.raises(ValueError, match="teacher"):
        model(batch["x"], graph, 8, teacher=batch["y"])
    with torch.no_grad():
        a, b = model(batch["x"], graph, 8), model(batch["x"], graph, 8)
    torch.testing.assert_close(a["depth"], b["depth"])


def test_no_coupling_ablation_ignores_cross_domain_edges(windows):
    seed_everything(7)
    batch = next(windows.batches(2))
    graph = windows.norm.graph_tensors(batch["graph"])
    model = Forecaster(windows.norm, hidden=8, layers=1, ablation="no_coupling").eval()
    keep = graph["edge_type"] != 2
    changed = {
        **graph,
        "edge_index": graph["edge_index"][:, keep],
        "edge_type": graph["edge_type"][keep],
        "edge_attr": graph["edge_attr"][keep],
    }
    with torch.no_grad():
        first = model(batch["x"], graph, 2)["depth"]
        second = model(batch["x"], changed, 2)["depth"]
    torch.testing.assert_close(first, second)


def test_graph_model_handles_drainage_only_and_no_edges(windows):
    batch = next(windows.batches(2))
    graph = windows.norm.graph_tensors(batch["graph"])
    graph = {
        **graph,
        "static": graph["static"][:3],
        "node_type": graph["node_type"][:3],
        "threshold": graph["threshold"][:3],
        "edge_index": graph["edge_index"][:, :0],
        "edge_attr": graph["edge_attr"][:0],
        "edge_type": graph["edge_type"][:0],
    }
    model = Forecaster(windows.norm, hidden=8, layers=1).eval()
    with torch.no_grad():
        output = model(batch["x"][:, :, :3], graph, 2)
    assert output["depth"].shape == (2, 2, 3)
    assert output["flow"].shape == (2, 2, 0)
