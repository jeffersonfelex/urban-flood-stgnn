import pytest

from urban_flood_stgnn.data import (
    Normalizer,
    Windows,
    load_dataset,
    split_events,
    synthetic_dataset,
)


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "data"
    synthetic_dataset(root)
    events, manifest = load_dataset(root)
    splits = split_events(events)
    norm = Normalizer.fit(splits["train"])
    return root, events, splits, norm, manifest


@pytest.fixture
def windows(dataset):
    _, _, splits, norm, _ = dataset
    return Windows(splits["train"], norm, stride=8)
