import numpy as np
import pytest

from urban_flood_stgnn.external_model04 import depth, grid, run, static, verify_surface_cache


def test_static_depth_preserves_missing_and_does_not_learn_floor():
    levels = np.array([[9.0, 20.00001], [12.0, np.nan]])
    result, stats = depth(levels, np.array([10.0, 20.0]))
    assert stats["below_static_base"] == 1
    assert np.isnan(result[0, 0]) and np.isnan(result[1, 1])
    assert result[1, 0] == 2
    assert result.dtype == np.float32


def test_grid_rejects_duplicate_node_and_incomplete_time(tmp_path):
    path = tmp_path / "nodes.csv"
    path.write_text("timestep,node_idx,water_level\n0,0,1\n0,0,2\n")
    with pytest.raises(ValueError, match="nodes"):
        grid(path, np.array([0, 1]), 1, ("water_level",))
    with pytest.raises(ValueError, match="incomplete"):
        grid(path, np.array([0, 1]), 2, ("water_level",))
    path.write_text("timestep,node_idx,water_level\n0,0,1\n0,1,2\n")
    assert np.array_equal(grid(path, np.array([0, 1]), 1, ("water_level",))[:, :, 0], [[1, 2]])


def test_raw_is_never_an_output(tmp_path):
    with pytest.raises(ValueError, match="outside raw"):
        run(tmp_path, tmp_path / "output")


def test_blank_static_reference_remains_missing(tmp_path):
    path = tmp_path / "static.csv"
    text = "node_idx,area,min_elevation\n0,100,10\n1,0,\n"
    path.write_text(text)
    values = static(path)
    mask = (values["area"] > 0) & np.isfinite(values["min_elevation"])
    assert mask.tolist() == [True, False]
    assert np.isnan(values["min_elevation"][1])
    assert path.read_text() == text


def test_cache_binding_replays_source_and_rejects_altered_target(tmp_path):
    (tmp_path / "2d_nodes_dynamic_all.csv").write_text(
        "timestep,node_idx,water_level,rainfall\n0,0,10,1\n1,0,10.1,2\n"
    )
    surface = dict(node_idx=np.array([0]), area=np.array([100.0]), min_elevation=np.array([10.0]))
    arrays = dict(
        surface=np.array([[0], [0.1]], dtype="float32"),
        surface_node_ids=[0],
        surface_base_m=[10.0],
        surface_area_m2=[100.0],
        rain_native=[1.0, 2.0],
        minutes=[0, 5],
    )
    path = tmp_path / "cache.npz"
    np.savez(path, **arrays)
    verify_surface_cache(path, tmp_path, surface)
    arrays["surface"] = np.array([[0], [0.2]], dtype="float32")
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="cache/raw mismatch"):
        verify_surface_cache(path, tmp_path, surface)
