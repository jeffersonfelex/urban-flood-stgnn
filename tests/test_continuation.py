import importlib.metadata
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from urban_flood_stgnn import continuation
from urban_flood_stgnn.data import Windows
from urban_flood_stgnn.development import load_development, validation_metrics
from urban_flood_stgnn.experiment import Config, seed_everything, write_json
from urban_flood_stgnn.models import Forecaster


def test_selection_requires_both_baselines_and_surface_and_fixed_tie():
    baselines = {"persistence": dict(all=2, surface=1), "linear": dict(all=1.9, surface=1.1)}
    assert continuation.choose({"bad": dict(all=1.8, surface=1.01, drain=1)}, baselines) is None
    assert continuation.choose({"bad": dict(all=1.95, surface=0.9, drain=1)}, baselines) is None
    candidates = {k: dict(all=1.8, surface=0.9, drain=1) for k in ("b", "a")}
    assert continuation.choose(candidates, baselines) == "a"


def test_continuation_runs_six_paired_jobs_without_reading_test(dataset, tmp_path, monkeypatch):
    data, _, splits, norm, manifest = dataset
    labels = {e.event_id: split for split, events in splits.items() for e in events}
    for entry in manifest["events"]:
        entry["split"] = labels[entry["id"]]
        if entry["split"] == "test":
            (data / entry["file"]).unlink()
    write_json(data / "manifest.json", manifest)
    parts, _, hashes = load_development(data)
    study, diagnostic, output = [tmp_path / name for name in ("study", "diagnostic", "output")]
    study.mkdir()
    diagnostic.mkdir()
    config = Config(
        str(data.resolve()),
        str(study.resolve()),
        history_minutes=60,
        horizons_minutes=[15, 30, 60],
        hidden_dim=4,
        message_layers=1,
        stride=24,
        threads=1,
    )
    write_json(
        study / "plan.json",
        dict(
            seeds=[7, 19, 43],
            execution_device="cpu",
            environment={
                "versions": {
                    name: importlib.metadata.version(name)
                    for name in ("torch", "torch-geometric", "numpy", "scikit-learn")
                }
            },
            implementation_sha256={
                name: continuation.digest(Path(continuation.__file__).with_name(name))
                for name in (
                    "data.py",
                    "models.py",
                    "metrics.py",
                    "experiment.py",
                    "development.py",
                )
            },
            config=asdict(config),
            input_sha256=hashes,
            normalizer=norm.to_dict(),
        ),
    )
    write_json(diagnostic / "plan.json", dict(input_sha256=hashes, source_study=str(study)))
    write_json(
        diagnostic / "audit.json",
        dict(
            status="completed",
            source_sha256=continuation.digest(
                Path(continuation.__file__).with_name("trend_diagnostic.py")
            ),
        ),
    )
    write_json(diagnostic / "verification.json", dict(status="passed", artifact_sha256={}))
    windows = Windows(parts["val"], norm, 60, [15, 30, 60], 24)
    baseline = validation_metrics("persistence", windows)
    for name in ("persistence", "linear_trend"):
        write_json(
            diagnostic / f"{name}_seed0.json",
            [dict(r, model=name, seed=0, phase="all") for r in baseline],
        )
    initial = {}
    for seed in [7, 19, 43]:
        seed_everything(seed, 1)
        folder = study / f"without_flow_seed{seed}"
        folder.mkdir()
        model = Forecaster(norm, "stgnn", 4, 1, "none")
        initial[seed] = {k: v.clone() for k, v in model.state_dict().items()}
        c = replace(
            config,
            data=str(data.resolve()),
            output=str(folder.resolve()),
            models=["stgnn"],
            seeds=[seed],
            flow_weight=0.0,
        )
        torch.save(
            dict(
                state_dict=model.state_dict(),
                config=asdict(c),
                normalizer=norm.to_dict(),
                evaluation_split="val",
            ),
            folder / "validation_checkpoint.pt",
        )
        write_json(folder / "validation_metrics.json", validation_metrics(model.eval(), windows))
    fits = []

    def fit(model, train, val, c, directory, seed):
        assert all(
            torch.equal(value, initial[seed][key]) for key, value in model.state_dict().items()
        )
        assert c.epochs == c.patience == 3 and c.flow_weight == 0
        assert {e.split for e in train.events} == {"train"}
        assert {e.split for e in val.events} == {"val"}
        fits.append((seed, c.ablation, torch.rand(1).item()))
        torch.save(model.state_dict(), directory / "best_weights.pt")
        model.eval()
        return [dict(epoch=1, loss=0.0, val_mean_normalized_rmse=1.0)]

    monkeypatch.setattr(continuation, "fit_model", fit)
    result = continuation.run(study, diagnostic, output, device="cpu")
    assert [r[1] for r in fits] == ["none"] * 3 + ["regression_only"] * 3
    assert [r[2] for r in fits[:3]] == [r[2] for r in fits[3:]]
    assert result["tuning_finished"] and not result["independent_evaluation_started"]
    assert (output / "paired_validation.json").exists()
    with pytest.raises(FileExistsError):
        continuation.run(study, diagnostic, output, device="cpu")
    saved = json.loads((output / "plan.json").read_text())
    assert saved["test_event_arrays_opened"] is False

    # Relocated inputs and two completed runs must result in only four new fits.
    partial = tmp_path / "partial"
    partial.mkdir()
    shutil.copy2(output / "plan.json", partial / "plan.json")
    for seed in (7, 19):
        name = f"continued_no_flow_seed{seed}"
        shutil.copytree(output / name, partial / name)
        # Preserve actual historical paths in the checkpoint and config.
        checkpoint = torch.load(partial / name / "validation_checkpoint.pt", weights_only=True)
        checkpoint["config"]["output"] = str((partial / name).resolve())
        torch.save(checkpoint, partial / name / "validation_checkpoint.pt")
        write_json(partial / name / "config.json", checkpoint["config"])
    relocated = tmp_path / "relocated_data"
    data.rename(relocated)
    fits.clear()
    resumed = tmp_path / "resumed"
    continuation.run(
        study, diagnostic, resumed, device="cpu", data_override=relocated, reuse=partial
    )
    assert [(s, a) for s, a, _ in fits] == [
        (43, "none"),
        (7, "regression_only"),
        (19, "regression_only"),
        (43, "regression_only"),
    ]
    resumed_plan = json.loads((resumed / "plan.json").read_text())
    assert len(resumed_plan["reused_runs"]) == 2
    assert resumed_plan["actual_data_root"] == str(relocated.resolve())
    assert not list(relocated.glob("**/*test*.npz"))
    # Corrupted reusable weights are rejected before another training call.
    fits.clear()
    checkpoint_path = partial / "continued_no_flow_seed7/validation_checkpoint.pt"
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    checkpoint["seed"] = 999
    torch.save(checkpoint, checkpoint_path)
    with pytest.raises(ValueError, match="metadata differs"):
        continuation.run(
            study,
            diagnostic,
            tmp_path / "bad",
            device="cpu",
            data_override=relocated,
            reuse=partial,
        )
    assert not fits
