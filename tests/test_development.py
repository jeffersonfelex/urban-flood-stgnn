import json

import numpy as np
import pytest
import torch

from urban_flood_stgnn import development
from urban_flood_stgnn.experiment import Config, forecast, objective, run


def test_depth_balance_gives_equal_weight_to_observed_node_types():
    target = torch.zeros(1, 2, 4)
    mask = torch.ones_like(target, dtype=torch.bool)
    output = {
        "depth": torch.tensor([[[2.0, 0.0, 0.0, 0.0]]]).repeat(1, 2, 1),
        "flow": torch.zeros(1, 2, 1),
    }
    batch = {
        "y": target,
        "mask": mask,
        "flow": torch.zeros(1, 2, 1),
        "flow_mask": torch.zeros(1, 2, 1, dtype=torch.bool),
    }
    graph = {"node_type": torch.tensor([0, 1, 1, 1]), "edge_type": torch.tensor([0])}
    assert objective(output, batch, graph, None, regression_only=True) == 1
    assert objective(output, batch, graph, None, regression_only=True, depth_balance=True) == 2
    batch["mask"][:, :, 0] = False
    assert objective(output, batch, graph, None, regression_only=True, depth_balance=True) == 0


@pytest.mark.parametrize(
    "bad",
    [
        {"flow_weight": -1},
        {"flow_weight": float("nan")},
        {"flow_weight": float("inf")},
        {"depth_balance": 1},
    ],
)
def test_invalid_objective_controls_are_rejected(bad):
    with pytest.raises(ValueError, match="flow_weight"):
        Config("data", "output", **bad).validate()


def explicit_manifest(dataset):
    root, _, splits, _, _ = dataset
    manifest = json.loads((root / "manifest.json").read_text())
    labels = {e.event_id: split for split, events in splits.items() for e in events}
    for entry in manifest["events"]:
        entry["split"] = labels[entry["id"]]
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root, manifest


def test_development_loader_never_opens_test_event_arrays(dataset, monkeypatch):
    root, manifest = explicit_manifest(dataset)
    for entry in manifest["events"]:
        if entry["split"] == "test":
            (root / entry["file"]).unlink()
    original = development.read_event
    seen = []

    def read(path, entry, graphs):
        assert entry["split"] != "test"
        seen.append(entry["id"])
        return original(path, entry, graphs)

    monkeypatch.setattr(development, "read_event", read)
    parts, _, hashes = development.load_development(root)
    assert len(parts["train"]) == 7 and len(parts["val"]) == 2 and len(seen) == 9
    assert not any(
        entry["file"] in hashes for entry in manifest["events"] if entry["split"] == "test"
    )
    # A crossing family must be rejected before any event array is read.
    manifest["events"][-1]["family"] = manifest["events"][0]["family"]
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="family crosses"):
        development.load_development(root)
    assert len(seen) == 9


def test_development_loader_rejects_cross_split_file_aliases(dataset):
    root, manifest = explicit_manifest(dataset)
    manifest["events"][-1]["file"] = manifest["events"][0]["file"]
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="file paths must be unique"):
        development.load_development(root)


def test_validation_pairing_uses_families_and_averages_seeds():
    def rows(value):
        return [
            dict(
                network=network,
                event="e1",
                family="f1",
                horizon_minutes=15,
                node_group="drain",
                rmse_m=value,
            )
            for network in ("a", "b")
        ]

    result = development.paired_validation([rows(2)], [rows(1), rows(2)])["15:drain"]
    assert result["mean"] == -0.5
    assert result["events"] == 2 and result["clusters"] == 1
    assert result["ci95"] == [-0.5, -0.5]
    with pytest.raises(ValueError, match="mismatched"):
        development.paired_validation([rows(2)], [rows(1)[:1]])


def test_execution_changes_require_explicit_reference_retraining(dataset, tmp_path, monkeypatch):
    root, _ = explicit_manifest(dataset)
    reference = tmp_path / "reference"
    run(
        Config(
            str(root),
            str(reference),
            models=["stgnn"],
            seeds=[7],
            epochs=1,
            hidden_dim=8,
            message_layers=1,
            stride=16,
        )
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA requested but unavailable"):
        development.run_study(root, reference, tmp_path / "no_gpu", [7], device="cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(ValueError, match="device change requires"):
        development.run_study(root, reference, tmp_path / "different_device", [7], device="cuda")
    provenance = json.loads((reference / "provenance.json").read_text())
    provenance["versions"]["torch"] = "different"
    (reference / "provenance.json").write_text(json.dumps(provenance))
    with pytest.raises(ValueError, match="PyTorch version change requires"):
        development.run_study(root, reference, tmp_path / "different_torch", [7])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an actual CUDA device")
def test_cuda_development_retrains_reference_and_candidate_on_gpu(dataset, tmp_path, monkeypatch):
    root, _ = explicit_manifest(dataset)
    reference = tmp_path / "reference"
    run(
        Config(
            str(root),
            str(reference),
            models=["stgnn"],
            seeds=[7],
            epochs=1,
            hidden_dim=8,
            message_layers=1,
            stride=16,
        )
    )
    original = development.fit_model
    fitted_devices = []

    def fit(model, *args, **kwargs):
        fitted_devices.append(str(next(model.parameters()).device))
        return original(model, *args, **kwargs)

    monkeypatch.setattr(development, "fit_model", fit)
    original_read = development.read_event

    def read(path, entry, graphs):
        assert entry["split"] != "test"
        return original_read(path, entry, graphs)

    monkeypatch.setattr(development, "read_event", read)
    output = tmp_path / "gpu_study"
    development.run_study(
        root, reference, output, [7], ["balanced_depth"], device="cuda", retrain_reference=True
    )
    assert fitted_devices == ["cuda:0", "cuda:0"]
    plan = json.loads((output / "plan.json").read_text())
    assert plan["execution_device"] == "cuda" and plan["reference_mode"] == "retrained"
    assert plan["accelerator"]["name"] == torch.cuda.get_device_name(0)
    assert (output / "reference_seed7/history.json").exists()
    assert (output / "balanced_depth_seed7/validation_metrics.json").exists()


def test_validation_only_study_runs_and_disabled_flow_is_not_forecast(
    dataset, tmp_path, monkeypatch
):
    root, _ = explicit_manifest(dataset)
    reference = tmp_path / "reference"
    run(
        Config(
            str(root),
            str(reference),
            models=["stgnn"],
            seeds=[7],
            epochs=1,
            hidden_dim=8,
            message_layers=1,
            stride=16,
        )
    )
    monkeypatch.setattr(development, "VARIANTS", {"without_flow": {"flow_weight": 0.0}})
    original = development.read_event

    def read(path, entry, graphs):
        assert entry["split"] != "test"
        return original(path, entry, graphs)

    monkeypatch.setattr(development, "read_event", read)
    output = tmp_path / "study"
    result = development.run_study(root, reference, output, [7])
    assert result["evaluation_split"] == "val"
    assert set(result["variants"]) == {"reference", "without_flow"}
    assert (output / "paired_validation.json").exists()
    with pytest.raises(FileExistsError):
        development.run_study(root, reference, output, [7])
    checkpoint_path = reference / "stgnn_seed7/checkpoint.pt"
    wrong = torch.load(checkpoint_path, weights_only=True)
    wrong["seed"] = 19
    torch.save(wrong, checkpoint_path)
    with pytest.raises(ValueError, match="checkpoint model/config/seed"):
        development.run_study(root, reference, tmp_path / "wrong_checkpoint", [7])
    # The general experiment path must also mark its disabled head unsupported.
    no_flow = tmp_path / "no_flow"
    run(
        Config(
            str(root),
            str(no_flow),
            models=["stgnn"],
            seeds=[7],
            epochs=1,
            hidden_dim=8,
            message_layers=1,
            stride=16,
            flow_weight=0,
            depth_balance=True,
        )
    )
    checkpoint = no_flow / "stgnn_seed7/checkpoint.pt"
    assert torch.load(checkpoint, weights_only=True)["flow_relations"] == []
    target = tmp_path / "forecast.npz"
    forecast(checkpoint, root, "toy", "event_011", target)
    with np.load(target) as prediction:
        assert np.isnan(prediction["flow_m3s"]).all()
