import json
import runpy
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_camber_job_uses_node_paths_and_refuses_overwrite(dataset, tmp_path):
    job = runpy.run_path(str(ROOT / "scripts/camber_job.py"))["run_job"]
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "data": "unavailable-local-data",
                "output": "unavailable-local-output",
                "models": ["persistence"],
                "seeds": [7],
                "stride": 8,
            }
        )
    )
    output = tmp_path / "remote-run"
    job(config, dataset[0], output)
    provenance = json.loads((output / "provenance.json").read_text())
    assert provenance["config"]["data"] == str(dataset[0].resolve())
    assert provenance["config"]["output"] == str(output.resolve())
    assert provenance["synthetic"] is True
    assert (output / "persistence_seed7/report.json").is_file()
    with pytest.raises(FileExistsError):
        job(config, dataset[0], output)


@pytest.fixture
def carto_export(tmp_path):
    pytest.importorskip("pyproj")
    export = runpy.run_path(str(ROOT / "scripts/export_carto.py"))["export_snapshot"]
    model = tmp_path / "model"
    model.mkdir()
    predictions = model / "predictions.npz"
    (tmp_path / "provenance.json").write_text(
        json.dumps(
            {
                "config": {"horizons_minutes": [5, 15]},
                "dataset": {"vertical_reference": "depth above minimum terrain"},
            }
        )
    )
    (model / "report.json").write_text(json.dumps({"synthetic": True, "model": "stgnn", "seed": 7}))
    (model / "predictions.json").write_text(
        json.dumps([{"file": predictions.name, "network": "toy", "event": "event_1"}])
    )
    depth = np.full((1, 3, 3), 0.2)
    depth[:, 2] = 0.7
    mask = np.ones_like(depth, dtype=bool)
    mask[:, 2, 1] = False
    np.savez(
        predictions,
        depth=depth,
        truth=np.full_like(depth, 0.5),
        prob=np.full_like(depth, 0.8),
        mask=mask,
        node_ids=np.array(["surface_0", "surface_1", "drain_0"]),
        issue_index=np.array([11]),
        steps=np.array([1, 3]),
    )
    positions = tmp_path / "nodes.csv"
    positions.write_text(
        "node_idx,position_x,position_y\n1,1113194.9079327357,2273030.9269876895\n0,0,0\n"
    )
    return export, {
        "predictions": predictions,
        "positions": positions,
        "source_crs": "EPSG:3857",
        "output": tmp_path / "map.geojson",
        "horizon_minutes": 15,
        "step_minutes": 5,
    }


def test_carto_export_joins_ids_transforms_crs_and_keeps_missing_truth(carto_export):
    export, options = carto_export
    result = export(**options)
    first, second = result["features"]
    assert len(result["features"]) == 2
    assert first["properties"]["node_id"] == "surface_0"
    assert first["geometry"]["coordinates"] == pytest.approx([0, 0])
    assert second["geometry"]["coordinates"] == pytest.approx([10, 20])
    assert first["properties"]["depth_pred_m"] == pytest.approx(0.7)
    assert first["properties"]["error_m"] == pytest.approx(0.2)
    assert first["properties"]["issue_index"] == 11
    assert first["properties"]["synthetic_fixture"] is True
    assert first["properties"]["network"] == "toy"
    assert result["metadata"]["vertical_reference"] == "depth above minimum terrain"
    assert second["properties"]["depth_true_m"] is None
    assert second["properties"]["error_m"] is None
    assert second["properties"]["target_observed"] is False
    assert json.loads(options["output"].read_text()) == result
    with pytest.raises(FileExistsError):
        export(**options)


@pytest.mark.parametrize("horizon", [7, 10, 20])
def test_carto_export_rejects_unaligned_unselected_or_missing_horizon(carto_export, horizon):
    export, options = carto_export
    options["horizon_minutes"] = horizon
    with pytest.raises(ValueError):
        export(**options)
    assert not options["output"].exists()


def test_carto_export_rejects_incomplete_coordinates(carto_export):
    export, options = carto_export
    options["positions"].write_text("node_idx,position_x,position_y\n0,0,0\n")
    with pytest.raises(ValueError, match="cover every"):
        export(**options)


def test_carto_export_rejects_a_timestep_that_mislabels_the_forecast(carto_export):
    export, options = carto_export
    options.update(step_minutes=10, horizon_minutes=30)
    with pytest.raises(ValueError, match="native timestep"):
        export(**options)
