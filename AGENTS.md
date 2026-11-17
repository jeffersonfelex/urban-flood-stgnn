# Repository Guidelines

## Project Structure & Module Organization

This repository implements urban flood nowcasting with heterogeneous drainage–surface graphs. Keep reusable code in `src/urban_flood_stgnn/`: `data.py` defines graph/event contracts and causal windows; `adapters.py` converts mapped CSVs; `models.py` contains neural models; `experiment.py` handles training, calibration, transfer, and reporting; `metrics.py` defines evaluation.

Use `tests/` for synthetic fixtures and regression tests, `configs/` for JSON experiments, `docs/` for research and dataset protocols, and `paper/` for the IEEE manuscript outline. `notebooks/` holds the dataset and results notebooks plus `figures.py` (figures from synthetic data never go to `paper/`); `scripts/` holds dataset extractors and documents entry points. `docs/backlog.md` lists deferred decisions: read it before changing a dataset definition. Keep bulk data under ignored `data/raw/` or `data/processed/`, and run outputs under `results/runs/`.

## Build, Test, and Development Commands

- `uv sync --locked --extra dev --extra trees --extra notebooks`: install the locked CPU environment, tests, linting, XGBoost, and the notebook stack (Matplotlib, ipykernel, nbformat). Drop `--extra notebooks` if you do not need plots; the figure tests skip without it.
- `pip install -r requirements.txt` (or `uv pip install --index-strategy unsafe-best-match -r requirements.txt`): the same pinned libraries without `uv sync`. It includes the CPU PyTorch index. `uv.lock` is the source of truth; regenerate the file after changing dependencies with `{ printf '%s\n' "# Pinned from uv.lock (the source of truth). Python 3.12; CPU PyTorch." "# Regenerate: see 'Build, Test, and Development Commands' in AGENTS.md." "--extra-index-url https://download.pytorch.org/whl/cpu"; uv export --frozen --no-hashes --no-emit-project --no-header --extra dev --extra trees --extra notebooks; } > requirements.txt`.
- `uv run pytest -q`: run the suite, including synthetic end-to-end experiments.
- `uv run ruff check src tests`: check imports and style.
- `uv run ruff format --check src tests`: verify formatting; omit `--check` to format.
- `uv run python -m urban_flood_stgnn synthetic`: generate software-verification data.
- `uv run python -m urban_flood_stgnn run --config configs/smoke.json`: train and evaluate a small experiment.
- `uv run python -m urban_flood_stgnn compare --baseline RUN/MODEL --candidate RUN/MODEL`: paired event differences with a storm-family bootstrap; refuses runs with different data or test events.

Python is pinned to 3.12 in `.python-version`. Keep the virtual environment outside synced folders (set `UV_PROJECT_ENVIRONMENT`). Use a new output directory for each run. Commands refuse to overwrite existing experiments. See `README.md` for import, validation, merge, and checkpoint inference commands.

## Claude Code Tooling

Installed for this project (restart the session after installing so they load):

- **Plugins** (user scope, from `claude-plugins-official`): `claude-code-setup` (automation recommender), `commit-commands` (`/commit`, `/commit-push-pr`, `/clean_gone`), and `context7` (up-to-date library docs, for example PyTorch Geometric; it needs a one-time authentication through `/mcp`).
- **MCP server**: `kaggle` (`https://www.kaggle.com/mcp`, local scope) for competition data. Accept each competition's rules on kaggle.com first; the account holder does that.
- **Hooks** (`.claude/settings.json`, scripts in `.claude/hooks/`): `guard_paths.py` blocks Write/Edit on `data/raw/`, `uv.lock` and `.env` (not `.env.example`); `ruff_edit.py` formats and lints Python files in `src/` and `tests/` after each edit. Shell commands are not intercepted, so never write into `data/raw/` from Bash either.
- **Skills** (user-invoked): `/dataset-audit <path>` audits a raw dataset before an extractor is written; `/run-experiment <config>` runs and compares an experiment with `compare`.
- **Subagents**: `research-integrity-reviewer` (leakage, splits, frozen thresholds, honest labeling) and `etl-schema-auditor` (units, datum, signs, missing values). Run the first after changes to `data.py`, `experiment.py`, `models.py` or `metrics.py`, and the second after any new extractor.

## Coding Style & Naming Conventions

Use four spaces, 100-character lines, `snake_case` functions/modules, and `PascalCase` classes. Add type hints to public interfaces. Document tensor shapes, SI units, vertical references, and edge direction. Keep configuration explicit; never guess upstream dataset schemas.

## Testing & Research Integrity

Use pytest files named `test_*.py`. Test causal filling, event-family separation, train-only normalization, horizon alignment, missing targets, rollout, and metrics. Run affected tests and Ruff before submitting. No coverage percentage is mandated.

Seeds must change initialization, batch order, and teacher forcing; `sensor_dropout` removes a fixed sensor set per event, never per window. Compare models with `compare`, not by overlapping per-seed intervals. Literature claims need a verified DOI and a read paper; `docs/literature.md` lists candidates only. Use only information available at forecast emission. Preserve event families across networks. Calibrate and choose thresholds on validation, then freeze for testing. Synthetic results verify software; public-data validation remains pending. Label local baseline variants accurately and never invent research results.

## Branching

Work on a feature branch, open a PR into `develop`, then promote `develop` into `main`
through a second PR. Never commit directly to `main`. Require the `ci` status check and
resolved review threads before merging. Run pytest and Ruff locally before each merge.
See `docs/ci_cd.md` for the workflow and repository rules.

## Commit & Pull Request Guidelines

No historical commit convention is established. Use imperative subjects such as `Add causal rainfall adapter`. PRs should explain behavior, link relevant issues, report checks, and include configurations and baseline comparisons for model changes. Record dataset provenance and licenses; exclude credentials, restricted data, and large artifacts.
