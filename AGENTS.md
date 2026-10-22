# Repository Guidelines

## Project Structure & Module Organization

This repository implements urban flood nowcasting with heterogeneous drainage–surface graphs. Keep reusable code in `src/urban_flood_stgnn/`: `data.py` defines graph/event contracts and causal windows; `adapters.py` converts mapped CSVs; `models.py` contains neural models; `experiment.py` handles training, calibration, transfer, and reporting; `metrics.py` defines evaluation.

Use `tests/` for synthetic fixtures and regression tests, `configs/` for JSON experiments, `docs/` for research and dataset protocols, and `paper/` for the IEEE manuscript outline. `notebooks/` is exploratory; `scripts/` documents entry points. Keep bulk data under ignored `data/raw/` or `data/processed/`, and run outputs under `results/runs/`.

## Build, Test, and Development Commands

- `uv sync --locked --extra dev --extra trees`: install the locked CPU environment, tests, linting, and XGBoost.
- `uv run pytest -q`: run the suite, including synthetic end-to-end experiments.
- `uv run ruff check src tests`: check imports and style.
- `uv run ruff format --check src tests`: verify formatting; omit `--check` to format.
- `uv run python -m urban_flood_stgnn synthetic`: generate software-verification data.
- `uv run python -m urban_flood_stgnn run --config configs/smoke.json`: train and evaluate a small experiment.

Use a new output directory for each run. Commands refuse to overwrite existing experiments. See `README.md` for import, validation, merge, and checkpoint inference commands.

## Coding Style & Naming Conventions

Use four spaces, 100-character lines, `snake_case` functions/modules, and `PascalCase` classes. Add type hints to public interfaces. Document tensor shapes, SI units, vertical references, and edge direction. Keep configuration explicit; never guess upstream dataset schemas.

## Testing & Research Integrity

Use pytest files named `test_*.py`. Test causal filling, event-family separation, train-only normalization, horizon alignment, missing targets, rollout, and metrics. Run affected tests and Ruff before submitting. No coverage percentage is mandated.

Use only information available at forecast emission. Preserve event families across networks. Calibrate and choose thresholds on validation, then freeze for testing. Synthetic results verify software; public-data validation remains pending. Label local baseline variants accurately and never invent research results.

## Commit & Pull Request Guidelines

No historical commit convention is established. Use imperative subjects such as `Add causal rainfall adapter`. PRs should explain behavior, link relevant issues, report checks, and include configurations and baseline comparisons for model changes. Record dataset provenance and licenses; exclude credentials, restricted data, and large artifacts.
