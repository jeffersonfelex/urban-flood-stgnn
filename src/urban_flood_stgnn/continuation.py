"""One bounded train/validation continuation from frozen no-flow checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from statistics import fmean

import torch

from urban_flood_stgnn.data import Normalizer, Windows
from urban_flood_stgnn.development import load_development, paired_validation, validation_metrics
from urban_flood_stgnn.experiment import Config, fit_model, seed_everything, write_json
from urban_flood_stgnn.models import Forecaster

ARMS = {"continued_no_flow": "none", "continued_depth_only": "regression_only"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def macro(reports: list[list[dict]]) -> dict:
    """Equal seeds and equal events; all configured seeds must have identical cohorts."""
    keys = [
        {
            (
                r["network"],
                r["event"],
                r["family"],
                r["horizon_minutes"],
                r["node_group"],
                r["count"],
            )
            for r in report
        }
        for report in reports
    ]
    if not keys or any(k != keys[0] for k in keys):
        raise ValueError("seed cohorts differ")
    return {
        kind: fmean(
            r["rmse_m"]
            for report in reports
            for r in report
            if r["node_group"] == kind and r["rmse_m"] is not None
        )
        for kind in ("all", "drain", "surface")
    }


def choose(scores: dict, baselines: dict) -> str | None:
    eligible = [
        name
        for name, score in scores.items()
        if all(
            score[k] <= baseline[k] for baseline in baselines.values() for k in ("all", "surface")
        )
    ]
    return (
        min(
            eligible, key=lambda name: ((scores[name]["drain"] + scores[name]["surface"]) / 2, name)
        )
        if eligible
        else None
    )


def run(
    study: Path,
    diagnostic: Path,
    output: Path,
    device: str = "cuda",
    data_override: Path | None = None,
    reuse: Path | None = None,
) -> dict:
    """Six continuations, three epochs each; existing test arrays remain unopened."""
    if output.exists():
        raise FileExistsError(output)
    plan = json.loads((study / "plan.json").read_text(encoding="utf-8"))
    seeds = [7, 19, 43]
    if plan["seeds"] != seeds or plan["execution_device"] != device:
        raise ValueError("requires the frozen three-seed study on the same device")
    if plan["environment"]["versions"]["torch"] != importlib.metadata.version("torch"):
        raise ValueError("use the same PyTorch runtime as the source study")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; no silent fallback")
    for name, sha in plan["implementation_sha256"].items():
        if digest(Path(__file__).with_name(name)) != sha:
            raise ValueError(f"source study implementation changed: {name}")
    environment = dict(
        python=platform.python_version(),
        platform=platform.platform(),
        versions={
            name: importlib.metadata.version(name)
            for name in ("torch", "torch-geometric", "numpy", "scikit-learn")
        },
        cuda_runtime=torch.version.cuda,
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        accelerator=torch.cuda.get_device_name(0) if device == "cuda" else None,
    )
    if environment["versions"] != plan["environment"]["versions"]:
        raise ValueError("runtime library versions differ from the source study")
    original_data = Path(plan["config"]["data"])
    data = original_data if data_override is None else Path(data_override)
    parts, manifest, hashes = load_development(data)
    if hashes != plan["input_sha256"]:
        raise ValueError("train/validation inputs changed")
    norm = Normalizer.from_dict(plan["normalizer"])
    config = Config(**plan["config"])
    windows = {
        split: Windows(events, norm, config.history_minutes, config.horizons_minutes, config.stride)
        for split, events in parts.items()
    }
    checkpoints, source_configs, original = {}, {}, []
    baseline_reports = {}
    frozen_inputs = {str(study / "plan.json"): digest(study / "plan.json")}
    diagnostic_plan = json.loads((diagnostic / "plan.json").read_text())
    audit = json.loads((diagnostic / "audit.json").read_text())
    verification = json.loads((diagnostic / "verification.json").read_text())
    if (
        Path(diagnostic_plan["source_study"]).resolve() != study.resolve()
        or audit["status"] != "completed"
        or verification["status"] != "passed"
        or audit["source_sha256"] != digest(Path(__file__).with_name("trend_diagnostic.py"))
    ):
        raise ValueError("baseline diagnostic is not bound to this study/implementation")
    for name, sha in verification["artifact_sha256"].items():
        if digest(diagnostic / name) != sha:
            raise ValueError("baseline diagnostic artifact changed")
    for name in ("plan.json", "audit.json", "verification.json"):
        frozen_inputs[str(diagnostic / name)] = digest(diagnostic / name)
    if any(hashes.get(k) != v for k, v in diagnostic_plan["input_sha256"].items()):
        raise ValueError("baseline data differ from the source study")
    for seed in seeds:
        folder = study / f"without_flow_seed{seed}"
        path = folder / "validation_checkpoint.pt"
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        c = Config(**checkpoint["config"])
        expected = replace(
            config,
            data=str(original_data.resolve()),
            output=str(folder.resolve()),
            models=["stgnn"],
            seeds=[seed],
            flow_weight=0.0,
            device=device,
        )
        if (
            asdict(c) != asdict(expected)
            or checkpoint["normalizer"] != norm.to_dict()
            or checkpoint.get("evaluation_split") != "val"
        ):
            raise ValueError("source checkpoint metadata differs from frozen study")
        checkpoints[seed], source_configs[seed] = checkpoint, c
        original.append(json.loads((folder / "validation_metrics.json").read_text()))
        for file in (path, folder / "validation_metrics.json"):
            frozen_inputs[str(file)] = digest(file)
    for name in ("persistence", "linear_trend"):
        path = diagnostic / f"{name}_seed0.json"
        report = json.loads(path.read_text())
        baseline_reports[name] = [
            [
                {k: v for k, v in r.items() if k not in {"model", "seed", "phase"}}
                for r in report
                if r["phase"] == "all"
            ]
        ]
        # Fail before training if baseline event/family/horizon cohorts differ.
        paired_validation(baseline_reports[name], original)
        macro([original[0], baseline_reports[name][0]])
        frozen_inputs[str(path)] = digest(path)
    baseline_scores = {n: macro(r) for n, r in baseline_reports.items()}
    output.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        evaluation_split="val",
        test_event_arrays_opened=False,
        study=str(study.resolve()),
        diagnostic=str(diagnostic.resolve()),
        seeds=seeds,
        arms=ARMS,
        max_epochs_per_continuation=3,
        max_continuations=6,
        source_sha256=frozen_inputs,
        input_sha256=hashes,
        normalizer=norm.to_dict(),
        implementation_sha256={
            n: digest(Path(__file__).with_name(n))
            for n in (
                "continuation.py",
                "development.py",
                "experiment.py",
                "models.py",
                "data.py",
                "metrics.py",
                "trend_diagnostic.py",
            )
        },
        environment=environment,
        baseline_definition=diagnostic_plan,
        device=device,
        synthetic=manifest.get("synthetic"),
        optimizer="Restart AdamW at original lr; three-epoch teacher-forcing schedule in both arms",
        checkpoint_selection="lowest validation normalized RMSE within each continuation",
        eligibility="all-node and surface macro RMSE <= BOTH persistence and linear trend",
        neural_selection="eligible minimum mean drainage/surface macro RMSE; name breaks ties",
        fallback="minimum baseline all-node macro RMSE; name tie; compare both externally",
        independent_evaluation="only after frozen_selection.json; untouched audited domains only",
        note="Exploratory continuation, not a fresh training replication; no more search rounds",
    )
    reused = {}
    if reuse is not None:
        previous = json.loads((reuse / "plan.json").read_text(encoding="utf-8"))
        # The orchestration can evolve; the model, data and scientific protocol cannot.
        for key in protocol.keys() - {"implementation_sha256"}:
            if previous.get(key) != protocol[key]:
                raise ValueError(f"reuse protocol differs: {key}")
        for name, sha in previous["implementation_sha256"].items():
            if name != "continuation.py" and digest(Path(__file__).with_name(name)) != sha:
                raise ValueError(f"reuse implementation differs: {name}")
        frozen_inputs[str(reuse / "plan.json")] = digest(reuse / "plan.json")
        for arm, ablation in ARMS.items():
            for seed in seeds:
                directory = reuse / f"{arm}_seed{seed}"
                files = [
                    directory / n
                    for n in (
                        "config.json",
                        "history.json",
                        "validation_metrics.json",
                        "validation_checkpoint.pt",
                        "best_weights.pt",
                    )
                ]
                if not all(p.is_file() for p in files):
                    continue  # Interrupted jobs restart from the original frozen checkpoint.
                checkpoint = torch.load(files[3], weights_only=True, map_location="cpu")
                expected = replace(
                    source_configs[seed],
                    output=str(directory.resolve()),
                    epochs=3,
                    patience=3,
                    ablation=ablation,
                )
                if (
                    checkpoint["config"] != asdict(expected)
                    or json.loads(files[0].read_text()) != asdict(expected)
                    or checkpoint["normalizer"] != norm.to_dict()
                    or checkpoint.get("evaluation_split") != "val"
                    or checkpoint.get("seed") != seed
                    or checkpoint.get("source_sha256") != previous["source_sha256"]
                ):
                    raise ValueError("reused checkpoint metadata differs")
                history = json.loads(files[1].read_text())
                if not history or len(history) > 3:
                    raise ValueError("invalid reused history")
                best = torch.load(files[4], weights_only=True, map_location="cpu")
                if best.keys() != checkpoint["state_dict"].keys() or any(
                    not torch.equal(best[k], v) for k, v in checkpoint["state_dict"].items()
                ):
                    raise ValueError("reused best weights differ")
                frozen_inputs.update({str(p): digest(p) for p in files})
                reused[directory.name] = dict(directory=directory, checkpoint=checkpoint)
    protocol["actual_data_root"] = str(data.resolve())
    protocol["reused_runs"] = {
        name: str(item["directory"].resolve()) for name, item in reused.items()
    }
    write_json(output / "plan.json", protocol)
    scores = {"original_no_flow": original}
    for arm, ablation in ARMS.items():
        scores[arm] = []
        for seed in seeds:
            if any(digest(Path(p)) != sha for p, sha in frozen_inputs.items()):
                raise ValueError("frozen source artifact changed")
            directory = output / f"{arm}_seed{seed}"
            directory.mkdir()
            c = replace(
                source_configs[seed],
                output=str(directory.resolve()),
                epochs=3,
                patience=3,
                ablation=ablation,
                data=str(data.resolve()),
            )
            if directory.name in reused:
                item = reused[directory.name]
                seed_everything(seed, c.threads)
                model = Forecaster(norm, "stgnn", c.hidden_dim, c.message_layers, c.ablation).to(
                    device
                )
                model.load_state_dict(item["checkpoint"]["state_dict"])
                model.eval()
                report = validation_metrics(model, windows["val"])
                saved = json.loads((item["directory"] / "validation_metrics.json").read_text())
                if report != saved:
                    raise ValueError("replayed reused metrics differ")
                for file in item["directory"].iterdir():
                    if file.name in {
                        "config.json",
                        "history.json",
                        "validation_metrics.json",
                        "validation_checkpoint.pt",
                        "best_weights.pt",
                    }:
                        shutil.copy2(file, directory / file.name)
                scores[arm].append(report)
                print(f"verified and reused {arm} seed={seed}", flush=True)
                del model
                continue
            seed_everything(seed, c.threads)
            model = Forecaster(norm, "stgnn", c.hidden_dim, c.message_layers, c.ablation).to(device)
            model.load_state_dict(checkpoints[seed]["state_dict"])
            # Reset random stream identically after construction for paired continuations.
            seed_everything(seed, c.threads)
            print(f"starting {arm} seed={seed}", flush=True)
            history = fit_model(model, windows["train"], windows["val"], c, directory, seed)
            report = validation_metrics(model, windows["val"])
            write_json(directory / "config.json", asdict(c))
            write_json(directory / "history.json", history)
            write_json(directory / "validation_metrics.json", report)
            torch.save(
                dict(
                    state_dict=model.state_dict(),
                    config=asdict(c),
                    normalizer=norm.to_dict(),
                    seed=seed,
                    evaluation_split="val",
                    source_sha256=frozen_inputs,
                ),
                directory / "validation_checkpoint.pt",
            )
            scores[arm].append(report)
            print(f"completed {arm} seed={seed}", flush=True)
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
    summary = {n: macro(r) for n, r in scores.items()}
    selected = choose(summary, baseline_scores)
    comparisons = {
        n: {
            **{
                f"vs_{b}": paired_validation(reports, result)
                for b, reports in baseline_reports.items()
            },
            "vs_original_no_flow": paired_validation(original, result),
        }
        for n, result in scores.items()
    }
    write_json(output / "paired_validation.json", comparisons)
    write_json(
        output / "summary.json",
        dict(baselines=baseline_scores, neural=summary, selected_neural=selected),
    )
    baseline_choice = min(baseline_scores, key=lambda n: (baseline_scores[n]["all"], n))
    chosen = selected or baseline_choice
    checkpoint_files = (
        []
        if selected is None
        else [
            (
                study / f"without_flow_seed{s}"
                if selected == "original_no_flow"
                else output / f"{selected}_seed{s}"
            )
            / "validation_checkpoint.pt"
            for s in seeds
        ]
    )
    frozen = dict(
        selected_method=chosen,
        selected_neural=selected,
        seeds=seeds,
        checkpoint_sha256={str(p.resolve()): digest(p) for p in checkpoint_files},
        plan_sha256=digest(output / "plan.json"),
        summary_sha256=digest(output / "summary.json"),
        independent_evaluation_started=False,
        tuning_finished=True,
        evaluation="depth RMSE/MAE/bias, horizons 15/30/60; no recalibration or adaptation",
        note="External data must pass provenance/unit/family audit before scoring",
    )
    write_json(output / "frozen_selection.json", frozen)
    print(json.dumps(frozen, indent=2), flush=True)
    return frozen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--reuse", type=Path)
    args = parser.parse_args()
    run(args.study, args.diagnostic, args.output, data_override=args.data, reuse=args.reuse)
