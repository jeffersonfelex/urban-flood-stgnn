---
name: run-experiment
description: Run a reproducible experiment and compare it with a baseline using the paired storm-family bootstrap. Use when launching or evaluating a training run.
disable-model-invocation: true
argument-hint: <config.json> [baseline run]
---

# Run an experiment

Config: `$ARGUMENTS`. Follow the rules in `AGENTS.md`; the commands refuse to overwrite.

1. **Pick a new output directory** under `results/runs/` (one per run). Pass it with
   `--output` instead of editing the config.
2. **Check the data first**: `uv run python -m urban_flood_stgnn validate <dataset>`. Say whether
   the dataset is synthetic; synthetic results only verify software.
3. **Run**: `uv run python -m urban_flood_stgnn run --config <config> --output <new dir>`. Seeds
   must change initialization, batch order and teacher forcing (the config default does).
4. **Optimization options** (`weight_decay`, `lr_schedule`, `loss`, `aux_weights`) default to the
   previous behavior. Choose their values on validation, then freeze them for test.
5. **Compare** with `uv run python -m urban_flood_stgnn compare --baseline RUN/MODEL --candidate
   RUN/MODEL`. Never argue from overlapping per-seed intervals; `compare` refuses runs with
   different data or test events.
6. **Report** event-level paired differences with their intervals, the frozen threshold, seeds,
   training time and the config path. Never invent results, and label baselines accurately.
7. Notebook plots come from `notebooks/02_experiment_results.ipynb` (`UFB_RUN` selects the run).
