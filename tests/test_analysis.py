import csv
import json

import pytest

from urban_flood_stgnn.analysis import analyze, main
from urban_flood_stgnn.experiment import Config, run


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def saved_run(tmp_path):
    root = tmp_path / "run"
    events = [
        {"network": network, "event": "event_1", "family": "storm_1"}
        for network in ("model_1", "model_2")
    ]
    write(
        root / "provenance.json",
        {
            "synthetic": True,
            "sha256": {"manifest.json": "fixture"},
            "splits": {"test": events},
            "config": {
                "models": ["persistence", "stgnn"],
                "seeds": [7, 19],
                "horizons_minutes": [15, 30, 60],
            },
        },
    )
    summary = {}
    for model, base in (("persistence", 2.0), ("stgnn", 1.0)):
        for seed in (7, 19):
            value = base + (seed == 19)
            name = f"{model}_seed{seed}"
            summary[name] = {}
            write(
                root / name / "report.json",
                {
                    "model": model,
                    "seed": seed,
                    "synthetic": True,
                    "threshold": 0.4,
                    "training_seconds": 1.0,
                    "peak_process_memory_bytes": 2**30,
                    "events": [
                        {
                            **event,
                            "horizons": {
                                str(h): {
                                    "depth_m": {"rmse": value},
                                    "surface_depth_m": {"rmse": None},
                                    "flood": {"csi": 1 / value, "pr_auc": None},
                                }
                                for h in (15, 30, 60)
                            },
                        }
                        for event in events
                    ],
                },
            )
    write(root / "summary.json", summary)
    return root


def test_analysis_uses_event_pairs_and_preserves_missingness(saved_run, tmp_path):
    output = tmp_path / "analysis"
    main(["--run", str(saved_run), "--output", str(output)])
    paired = json.loads((output / "comparison.json").read_text())
    assert paired["seeds"] == {"baseline": [7, 19], "candidate": [7, 19]}
    rmse = paired["horizons"]["60"]["depth_rmse_m"]
    assert rmse["mean"] == -1
    assert rmse["ci95"] == [-1, -1]
    assert rmse["events"] == 2 and rmse["clusters"] == 1
    with (output / "metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    pooled = next(
        r
        for r in rows
        if r["network"] == "all" and r["horizon_minutes"] == "60" and r["metric"] == "depth_rmse_m"
    )
    assert float(pooled["baseline_mean"]) == 2.5
    assert float(pooled["candidate_mean"]) == 1.5
    missing = next(r for r in rows if r["metric"] == "surface_depth_rmse_m")
    assert missing["baseline_mean"] == "" and missing["paired_events"] == "0"
    assert "FIXTURE SINTÉTICA" in (output / "report.md").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        analyze(saved_run, output)


def test_analysis_accepts_actual_executor_reports(dataset, tmp_path):
    root = tmp_path / "actual"
    run(
        Config(
            str(dataset[0]),
            str(root),
            models=["persistence", "stgnn"],
            seeds=[7],
            epochs=1,
            hidden_dim=8,
            message_layers=1,
            stride=16,
        )
    )
    output = analyze(root, tmp_path / "actual_analysis")
    result = json.loads((output / "comparison.json").read_text())
    assert result["synthetic"] is True
    assert result["horizons"]["60"]["depth_rmse_m"]["events"] == 3


@pytest.mark.parametrize(
    "fault", ["seed", "event", "family", "legacy", "horizon", "label", "nan", "summary"]
)
def test_analysis_refuses_incomplete_or_mismatched_results(saved_run, tmp_path, fault):
    path = saved_run / "stgnn_seed19/report.json"
    report = json.loads(path.read_text())
    if fault == "seed":
        path.unlink()
    elif fault == "summary":
        write(saved_run / "summary.json", {})
    else:
        if fault == "event":
            report["events"].pop()
        elif fault == "family":
            report["events"][0]["family"] = "other_storm"
        elif fault == "legacy":
            report["events"][0].pop("family")
        elif fault == "horizon":
            report["events"][0]["horizons"].pop("30")
        elif fault == "label":
            report["synthetic"] = False
        elif fault == "nan":
            report["events"][0]["horizons"]["15"]["depth_m"]["rmse"] = float("nan")
        write(path, report)
    output = tmp_path / "invalid"
    with pytest.raises(ValueError):
        analyze(saved_run, output)
    assert not output.exists()
