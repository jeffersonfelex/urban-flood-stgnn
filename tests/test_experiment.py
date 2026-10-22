import json

import pytest
import torch

from urban_flood_stgnn.cli import main
from urban_flood_stgnn.experiment import Config, calibrate, forecast, run


def test_end_to_end_and_safe_checkpoint(dataset, tmp_path):
    root, _, _, _, _ = dataset
    output = tmp_path / "run"
    config = Config(
        str(root),
        str(output),
        models=["persistence", "stgnn"],
        seeds=[7],
        epochs=1,
        hidden_dim=8,
        message_layers=1,
        stride=8,
    )
    summary = run(config)
    assert set(summary) == {"persistence_seed7", "stgnn_seed7"}
    report = json.loads((output / "stgnn_seed7/report.json").read_text())
    assert report["synthetic"] is True
    assert set(report["event_macro_bootstrap"]) == {"15", "30", "60", "120"}
    assert all(e["horizons"]["15"]["depth_m"]["rmse"] is not None for e in report["events"])
    checkpoint = torch.load(output / "stgnn_seed7/checkpoint.pt", weights_only=True)
    assert checkpoint["model"] == "stgnn"
    assert (output / "provenance.json").exists()
    prediction_path = tmp_path / "forecast.npz"
    forecast(
        output / "stgnn_seed7/checkpoint.pt",
        root,
        "toy",
        "event_011",
        prediction_path,
        explain=True,
    )
    import numpy as np

    with np.load(prediction_path) as arrays:
        assert arrays["depth_m"].shape == (8, 6)
        assert np.isfinite(arrays["probability"]).all()
    prediction_meta = json.loads(prediction_path.with_suffix(".json").read_text())
    assert len(prediction_meta["sensitivity_mean_absolute_depth_change_m"]) == 4
    assert prediction_meta["issue_index"] == 39
    with pytest.raises(FileExistsError):
        run(config)


def test_single_class_calibration_is_finite():
    assert calibrate([0, 1], {"constant": 0}).tolist() == [0, 0]


def test_cli_validate(dataset, capsys):
    main(["validate", str(dataset[0])])
    result = json.loads(capsys.readouterr().out)
    assert result["events"] == 12
    assert result["synthetic"]


def test_remaining_baselines_run_end_to_end(dataset, tmp_path):
    config = Config(
        str(dataset[0]),
        str(tmp_path / "all"),
        models=["gru", "gnn", "cnn", "graph_wavenet", "dcrnn", "xgboost"],
        seeds=[7],
        epochs=1,
        hidden_dim=8,
        message_layers=1,
        stride=16,
    )
    result = run(config)
    assert len(result) == 6
    path = tmp_path / "surface.npz"
    forecast(tmp_path / "all/cnn_seed7/checkpoint.pt", dataset[0], "toy", "event_011", path)
    import numpy as np

    with np.load(path) as arrays:
        assert not arrays["supported_node_mask"][:3].any()
        assert np.isnan(arrays["depth_m"][:, :3]).all()
        assert np.isnan(arrays["flow_m3s"]).all()


def test_missing_flow_is_never_exposed_as_trained_forecast(dataset, tmp_path):
    import numpy as np

    root, _, _, _, manifest = dataset
    for entry in manifest["events"]:
        path = root / entry["file"]
        with np.load(path) as source:
            arrays = {k: source[k] for k in source.files}
        arrays["flow"][:] = np.nan
        np.savez_compressed(path, **arrays)
    output = tmp_path / "no_flow"
    run(
        Config(
            str(root),
            str(output),
            models=["stgnn"],
            seeds=[7],
            epochs=1,
            hidden_dim=8,
            message_layers=1,
            stride=16,
        )
    )
    checkpoint = output / "stgnn_seed7/checkpoint.pt"
    assert torch.load(checkpoint, weights_only=True)["flow_relations"] == []
    path = tmp_path / "no_flow_forecast.npz"
    forecast(checkpoint, root, "toy", "event_011", path)
    with np.load(path) as arrays:
        assert np.isnan(arrays["flow_m3s"]).all()


@pytest.mark.parametrize("fraction", [0.0, 0.1])
def test_spatial_transfer_and_finetuning(dataset, tmp_path, fraction):
    import shutil

    from urban_flood_stgnn.adapters import merge_datasets

    root = dataset[0]
    other = tmp_path / "other"
    shutil.copytree(root, other)
    manifest = json.loads((other / "manifest.json").read_text())
    manifest["networks"][0]["id"] = "other"
    for event in manifest["events"]:
        event["network"] = "other"
    (other / "manifest.json").write_text(json.dumps(manifest))
    merged = tmp_path / "merged"
    merge_datasets([str(root), str(other)], str(merged))
    output = tmp_path / "transfer"
    run(
        Config(
            str(merged),
            str(output),
            models=["stgnn"],
            seeds=[7],
            epochs=1,
            hidden_dim=8,
            message_layers=1,
            stride=16,
            train_network="toy",
            test_network="other",
            finetune_fraction=fraction,
        )
    )
    report = json.loads((output / "stgnn_seed7/report.json").read_text())
    assert all(e["network"] == "other" for e in report["events"])
    provenance = json.loads((output / "provenance.json").read_text())
    assert all(e["network"] == "toy" for e in provenance["splits"]["train"])
    assert bool(provenance["adaptation"]) == bool(fraction)
