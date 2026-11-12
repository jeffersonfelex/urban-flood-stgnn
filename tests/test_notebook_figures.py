import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")  # optional `notebooks` extra
import matplotlib  # noqa: E402

matplotlib.use("Agg")

from urban_flood_stgnn.experiment import Config, run  # noqa: E402


@pytest.fixture(scope="module")
def figures():
    path = Path(__file__).resolve().parents[1] / "notebooks" / "figures.py"
    spec = importlib.util.spec_from_file_location("notebook_figures", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def finished_run(dataset, tmp_path):
    root, *_ = dataset
    output = tmp_path / "run"
    run(
        Config(
            str(root),
            str(output),
            models=["persistence", "stgnn"],
            seeds=[7],
            epochs=2,
            hidden_dim=8,
            message_layers=1,
            stride=8,
            lr_schedule="cosine",
            aux_weights={"velocity": 0.5, "volume": 0.5},
        )
    )
    return root, output


def test_dataset_figures_render_from_one_event_at_a_time(figures, dataset):
    root, *_ = dataset
    rows, manifest = figures.event_table(root)
    assert len(rows) == 12 and manifest["synthetic"] is True
    assert rows[0]["missing"]["volume surface"] == 0.0  # fixture stores volume on surface cells
    assert rows[0]["missing"]["depth drain"] == 0.0
    event = figures.read_one(root, rows[0]["network"], rows[0]["event"])
    for fig in (
        figures.split_counts(rows),
        figures.event_overview(rows),
        figures.missingness(rows),
        figures.hydrograph(event),
        figures.aux_targets(event),
        figures.flood_extent(rows, root, limit=2),
    ):
        assert fig.axes
        figures.plt.close(fig)


def test_result_figures_render_from_a_finished_run(figures, finished_run):
    root, output = finished_run
    result = figures.load_run(output)
    assert result["synthetic"] and set(result["models"]) == {"persistence", "stgnn"}
    plots = [
        figures.metric_by_horizon(result, "depth_rmse_m"),
        figures.metric_by_horizon(result, "flood_csi", ylabel="CSI"),
        figures.confusion(result, "stgnn", 60),
        figures.roc_pr(result, "stgnn", 60, root),
        figures.training_curves(result, "stgnn"),
        figures.group_errors(result, "stgnn", 60, "velocity_ms_by_relation", unit="m/s"),
        figures.group_errors(result, "persistence", 60, "velocity_ms_by_relation"),  # untrained
    ]
    for fig in plots:
        assert fig.axes
        figures.plt.close(fig)


def test_synthetic_figures_are_stamped_and_never_written_to_the_paper(
    figures, tmp_path, monkeypatch
):
    monkeypatch.setattr(figures, "ROOT", tmp_path)
    fig, ax = figures.plt.subplots()
    ax.plot([0, 1])
    figures.save(fig, "demo", "some/source", synthetic=True)
    assert (tmp_path / "notebooks/output/demo.pdf").exists()
    assert not (tmp_path / "paper").exists()
    assert json.loads((tmp_path / "notebooks/output/demo.json").read_text())["synthetic"] is True
    figures.save(fig, "real", "some/source", synthetic=False)
    assert (tmp_path / "paper/figures/real.png").exists()
    figures.plt.close(fig)
