from pathlib import Path

import pytest

from urban_flood_stgnn.data import (
    Normalizer,
    Windows,
    load_dataset,
    split_events,
    synthetic_dataset,
)


def pytest_configure(config):
    # pytest creates --basetemp without parents; .cache/ is absent in fresh clones and CI.
    if config.option.basetemp:
        Path(config.option.basetemp).parent.mkdir(parents=True, exist_ok=True)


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
