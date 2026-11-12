import json

import numpy as np
import pytest

from urban_flood_stgnn.adapters import import_csv, merge_datasets
from urban_flood_stgnn.data import load_dataset


def test_csv_units_elevations_and_graph_mapping(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "nodes.csv").write_text("id,invert,rim\na,10,12\nb,9,11\n")
    (raw / "edges.csv").write_text("id,from,to,length\np,a,b,100\n")
    (raw / "series.csv").write_text(
        "step,id,level,rain\n0,a,11,1\n0,b,10,1\n1,a,11.5,0\n1,b,10.5,0\n"
    )
    mapping = {
        "root": "raw",
        "network_id": "mapped",
        "source": "unit test",
        "version": "1",
        "license": "test",
        "vertical_reference": "local feet",
        "nodes": [
            {
                "file": "nodes.csv",
                "id": "id",
                "type": 0,
                "base_elevation": "invert",
                "rim_elevation": "rim",
                "length_factor": 0.3048,
            }
        ],
        "edges": [
            {
                "file": "edges.csv",
                "id": "id",
                "source": "from",
                "target": "to",
                "relation": "drain",
                "attributes": {"length_m": "length"},
                "factors": {"length_m": 0.3048},
            }
        ],
        "events": [
            {
                "id": "storm",
                "family": "family",
                "start": "2020-01-01",
                "nodes": [
                    {
                        "file": "series.csv",
                        "id": "id",
                        "time": "step",
                        "minutes_per_time_unit": 15,
                        "depth": "level",
                        "depth_mode": "elevation",
                        "depth_factor": 0.3048,
                        "rain": "rain",
                        "rain_factor": 0.0254 / 900,
                    }
                ],
            }
        ],
    }
    path = tmp_path / "mapping.json"
    path.write_text(json.dumps(mapping))
    output = tmp_path / "converted"
    import_csv(path, output)
    events, _ = load_dataset(output)
    event = events[0]
    np.testing.assert_allclose(event.depth[0], [0.3048, 0.3048])
    np.testing.assert_allclose(event.graph.flood_threshold, [0.6096, 0.6096])
    np.testing.assert_allclose(event.graph.edge_attr[0, 0], 30.48)
    np.testing.assert_allclose(event.rain[0], 0.0254 / 900)
    assert not np.isfinite(event.flow).any()
    with pytest.raises(FileExistsError):
        import_csv(path, output)


def test_missing_base_and_rounding_tolerance_are_explicit_options(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "nodes.csv").write_text("id,base,thr\na,10,2\nb,,2\n")
    (raw / "series.csv").write_text("step,id,level\n0,a,9.9999\n0,b,11\n1,a,10.5\n1,b,11\n")
    series = {"file": "series.csv", "id": "id", "time": "step", "depth": "level",
              "depth_mode": "elevation", "depth_factor": 0.3048}  # fmt: skip
    mapping = {
        "root": "raw", "network_id": "n", "source": "unit test", "version": "1", "license": "t",
        "vertical_reference": "ft",
        "nodes": [{"file": "nodes.csv", "id": "id", "type": 0, "base_elevation": "base",
                   "threshold": "thr", "length_factor": 0.3048}],
        "edges": [],
        "events": [{"id": "s", "family": "f", "start": "2020-01-01", "nodes": [series]}],
    }  # fmt: skip
    path = tmp_path / "mapping.json"
    path.write_text(json.dumps(mapping))
    with pytest.raises(ValueError, match="base elevation"):
        import_csv(path, tmp_path / "strict")
    series.update(allow_missing_base=True, depth_tolerance_m=1e-4)
    path.write_text(json.dumps(mapping))
    import_csv(path, tmp_path / "lenient")
    depth = load_dataset(tmp_path / "lenient")[0][0].depth
    np.testing.assert_allclose(depth[:, 0], [0.0, 0.1524])  # rounding clipped, real depth kept
    assert np.isnan(depth[:, 1]).all()  # no base: missing measurement, never an invented depth


def test_velocity_volume_columns_and_cells_without_a_base(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "nodes.csv").write_text("id,base,thr\na,10,2\nb,,2\n")
    (raw / "edges.csv").write_text("id,from,to\ne,a,b\n")
    (raw / "series.csv").write_text(
        "step,id,level,vol\n0,a,11,100\n0,b,11,5\n1,a,11,100\n1,b,11,5\n"
    )
    (raw / "edge_series.csv").write_text("step,id,vel,flow\n0,e,10,2\n1,e,,2\n")
    mapping = {
        "root": "raw", "network_id": "n", "source": "unit test", "version": "1", "license": "t",
        "vertical_reference": "ft",
        "nodes": [{"file": "nodes.csv", "id": "id", "type": 0, "base_elevation": "base",
                   "threshold": "thr", "length_factor": 0.3048}],
        "edges": [{"file": "edges.csv", "id": "id", "source": "from", "target": "to",
                   "relation": "drain"}],
        "events": [{
            "id": "s", "family": "f", "start": "2020-01-01",
            "nodes": [{"file": "series.csv", "id": "id", "time": "step", "depth": "level",
                       "depth_mode": "elevation", "depth_factor": 0.3048,
                       "allow_missing_base": True, "volume": "vol", "volume_factor": 0.5}],
            "edges": [{"file": "edge_series.csv", "id": "id", "time": "step", "flow": "flow",
                       "velocity": "vel", "velocity_factor": 0.3048}],
        }],
    }  # fmt: skip
    path = tmp_path / "mapping.json"
    path.write_text(json.dumps(mapping))
    import_csv(path, tmp_path / "out")
    event = load_dataset(tmp_path / "out")[0][0]
    np.testing.assert_allclose(event.volume[:, 0], [50.0, 50.0])  # factor applied
    assert np.isnan(event.volume[:, 1]).all()  # no base: unusable cell, volume dropped as well
    np.testing.assert_allclose(event.velocity[0, 0], 3.048, rtol=1e-6)
    assert np.isnan(event.velocity[1, 0])  # blank measurement stays missing
    np.testing.assert_allclose(event.flow[:, 0], [2.0, 2.0])


def test_merge_preserves_storm_families_and_rejects_duplicate_networks(dataset, tmp_path):
    root, _, _, _, _ = dataset
    with pytest.raises(ValueError, match="distinct network"):
        merge_datasets([str(root), str(root)], str(tmp_path / "bad"))
    copy = tmp_path / "second"
    import shutil

    shutil.copytree(root, copy)
    manifest = json.loads((copy / "manifest.json").read_text())
    manifest["networks"][0]["id"] = "other"
    for event in manifest["events"]:
        event["network"] = "other"
    (copy / "manifest.json").write_text(json.dumps(manifest))
    merged = tmp_path / "merged"
    merge_datasets([str(root), str(copy)], str(merged))
    events, _ = load_dataset(merged)
    assert len(events) == 24
    assert len({e.family_id for e in events}) == 12
