from dataclasses import replace

import numpy as np
import pytest

from urban_flood_stgnn.data import Normalizer, Windows, causal_fill, load_dataset, split_events


def test_causal_fill_expires_without_looking_ahead():
    values = np.array([[np.nan], [2.0], [np.nan], [np.nan], [np.nan], [99.0]])
    result = causal_fill(values, 5)
    np.testing.assert_array_equal(result[:, 0], [5, 2, 2, 2, 5, 99])
    changed = values.copy()
    changed[-1] = 1000
    np.testing.assert_array_equal(causal_fill(changed, 5)[:-1], result[:-1])


def test_whole_storm_families_do_not_cross_splits(dataset):
    _, events, _, _, _ = dataset
    extra = replace(events[0], event_id="same_storm_other_event")
    splits = split_events([*events, extra])
    groups = [{e.family_id for e in partition} for partition in splits.values()]
    assert all(not (groups[i] & groups[j]) for i in range(3) for j in range(i + 1, 3))
    with pytest.raises(ValueError, match="family crosses"):
        split_events(
            [
                replace(e, split="train" if i == 0 else "test")
                for i, e in enumerate([*events, extra])
            ]
        )


def test_window_alignment_and_future_independence(dataset):
    _, _, splits, norm, _ = dataset
    event = splits["test"][0]
    before = Windows([event], norm).sample(0)
    issue = before["issue"]
    depth, rain = event.depth.copy(), event.rain.copy()
    depth[issue + 1 :] += 100
    rain[issue + 1 :] += 100
    after = Windows([replace(event, depth=depth, rain=rain)], norm).sample(0)
    np.testing.assert_array_equal(before["x"], after["x"])
    assert not np.array_equal(before["y"], after["y"])
    assert before["steps"] == [1, 2, 4, 8]
    np.testing.assert_allclose(
        before["y"][0] * norm.depth_std + norm.depth_mean,
        event.depth[issue + 1],
        rtol=1e-5,
        atol=1e-7,
    )
    with pytest.raises(ValueError, match="align"):
        Windows([event], norm, horizons=(17,))


def test_normalizer_is_fitted_to_train_only(dataset):
    _, _, splits, norm, _ = dataset
    before = norm.to_dict()
    splits["test"][0].depth[:] = 1000
    assert Normalizer.fit(splits["train"]).to_dict() == before
    with pytest.raises(ValueError, match="training events"):
        Normalizer.fit([replace(splits["test"][0], split="test")])


def test_missing_target_masks_and_no_observed_flow(dataset):
    _, _, splits, norm, _ = dataset
    event = splits["train"][0]
    depth, flow = event.depth.copy(), np.full_like(event.flow, np.nan)
    depth[8, 0] = np.nan
    sample = Windows([replace(event, depth=depth, flow=flow)], norm).sample(0)
    assert not sample["mask"][0, 0]
    assert not sample["flow_mask"].any()
    assert np.isfinite(sample["x"]).all()
    assert np.isfinite(sample["y"]).all()


def test_invalid_graph_relation_is_rejected(dataset):
    _, events, _, _, _ = dataset
    graph = events[0].graph
    wrong = graph.edge_type.copy()
    wrong[0] = 1
    with pytest.raises(ValueError, match="node types"):
        replace(graph, edge_type=wrong).validate()


def test_manifest_path_traversal_is_rejected(dataset):
    import json

    root, _, _, _, _ = dataset
    path = root / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["networks"][0]["graph"] = "../outside.npz"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="inside"):
        load_dataset(root)
