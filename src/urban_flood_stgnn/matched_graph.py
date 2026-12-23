"""Residual ST-GNN and its two controls for the matched-information study.

Forecast = base + correction, where the base is a graph-free method. The correction head
starts at zero, so training starts exactly from the base. Training residuals come from bases
that never saw the event. Outputs are depths in metres; clipping at 0 m belongs to scoring.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from urban_flood_stgnn.data import Graph, _stats
from urban_flood_stgnn.experiment import seed_everything
from urban_flood_stgnn.matched import rain_features
from urban_flood_stgnn.matched_simple import (
    CELLS,
    ERRORS,
    LEVELS,
    PRIMARY,
    REALIZATIONS,
    TYPES,
    Study,
    save_json,
)
from urban_flood_stgnn.models import HydraulicMessages

VARIANTS = ("graph_real", "graph_rewired", "no_messages")
HIDDEN, LAYERS, BATCH, RATE, EPOCHS, EXTRA_EPOCHS = 16, 3, 2, 0.001, 15, 5
TOLERANCE = 0.02
DYNAMIC, FIXED = 3, 36


class ResidualForecaster(nn.Module):
    """GRU over the history whose messages read the node memory at every step.

    dynamic: [B, H, N, 3] sensor anomaly (0 where hidden), observed flag, rainfall.
    fixed: [B, N, 36] base forecast, sensor and rainfall summaries, node attributes.
    Returns [B, horizons, N], zero at initialization. All variants own the same parameters.
    """

    def __init__(self, horizons: int, messages: bool = True, hidden: int = HIDDEN):
        super().__init__()
        self.hidden, self.use_messages = hidden, messages
        self.encoders = nn.ModuleList([nn.Linear(DYNAMIC + FIXED + hidden, hidden) for _ in TYPES])
        self.messages = nn.ModuleList(
            [nn.ModuleList([HydraulicMessages(hidden) for _ in range(5)]) for _ in range(LAYERS)]
        )
        self.gru = nn.GRUCell(hidden, hidden)
        self.head = nn.Linear(hidden, horizons)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, dynamic, fixed, graph):
        batch, steps, nodes, _ = dynamic.shape
        memory = dynamic.new_zeros(batch, nodes, self.hidden)
        for t in range(steps):
            inputs = torch.cat([dynamic[:, t], fixed, memory], dim=-1)
            state = torch.zeros_like(memory)
            for chosen, encoder in zip(graph["nodes"], self.encoders, strict=True):
                state[:, chosen] = encoder(inputs[:, chosen]).tanh()
            for layer in self.messages:
                update = torch.zeros_like(state)
                if self.use_messages:
                    for message, (index, attributes) in zip(layer, graph["edges"], strict=True):
                        if index.shape[1]:
                            update = update + message(state, index, attributes)
                state = (state + update).tanh()
            memory = self.gru(state.flatten(0, 1), memory.flatten(0, 1)).reshape_as(memory)
        return self.head(memory).transpose(1, 2)


class Inputs:
    """Network inputs, normalized with the training folds and their original rainfall."""

    def __init__(self, study: Study, folds: tuple):
        self.study, self.folds = study, folds
        climate = study.climate(folds)
        cases = [c for c in study.cases if study.fold[c.name] in folds]
        square = sum(float(np.nansum((c.depth - climate[c.network]) ** 2)) for c in cases)
        count = sum(len(c.depth) * int(study.alive[c.network].sum()) for c in cases)
        self.depth_std = (square / count) ** 0.5 or 1.0
        rain = np.concatenate([c.rain for c in cases])
        self.rain_mean, self.rain_std = rain.mean(), rain.std() or 1.0
        summaries = np.stack([rain_features(c.rain, c.minutes, i) for c, i in study.windows(folds)])
        spread = summaries.std(axis=0)
        self.summary_mean, self.summary_std = (
            summaries.mean(axis=0),
            np.where(spread > 0, spread, 1),
        )
        graphs = list(study.graphs.values())
        self.static = _stats(np.concatenate([g.static for g in graphs]))
        self.edge = _stats(np.concatenate([g.edge_attr for g in graphs]))
        self.climate = _stats(np.concatenate([climate[name] for name in study.graphs]))
        self.extent = {
            name: float((p - p.mean(axis=0)).std()) for name, p in study.coordinates.items()
        }
        self.node = {name: self._node(name, climate[name]) for name in study.graphs}

    @staticmethod
    def _encode(raw, stats):
        seen = np.isfinite(raw)
        return np.concatenate([np.where(seen, (raw - stats[0]) / stats[1], 0), seen], axis=-1)

    def _node(self, name, climate):
        points = self.study.coordinates[name]
        return np.column_stack(
            [
                self._encode(self.study.graphs[name].static, self.static),
                (points - points.mean(axis=0)) / self.extent[name],
                np.nan_to_num((climate - self.climate[0]) / self.climate[1]),
            ]
        )

    def graph(self, graph: Graph) -> dict:
        attributes = self._encode(graph.edge_attr, self.edge)
        device = self.study.settings.device
        edges = []
        for relation in range(5):
            chosen = graph.edge_type == relation
            edges.append(
                (
                    torch.as_tensor(graph.edge_index[:, chosen], dtype=torch.long, device=device),
                    torch.as_tensor(attributes[chosen], dtype=torch.float32, device=device),
                )
            )
        nodes = [
            torch.as_tensor(np.flatnonzero(graph.node_type == t), device=device)
            for t in TYPES.values()
        ]
        return dict(edges=edges, nodes=nodes)

    def sample(self, case, issue, level, cv, realization, seed, base):
        """Dynamic and fixed inputs of one window; `base` is the base depth [horizons, N]."""
        study = self.study
        view = study.view(case, issue, level, cv, realization, seed, self.folds)
        n = base.shape[1]
        ids = np.flatnonzero(study.levels[case.network, seed][level])
        dynamic = np.zeros((study.history, n, DYNAMIC), np.float32)
        dynamic[:, ids, 0] = view.anomaly / self.depth_std
        dynamic[:, ids, 1] = 1
        dynamic[:, :, 2] = ((view.rain_history - self.rain_mean) / self.rain_std)[:, None]
        sensors, _ = study.sensor_block(view)
        # Columns repeat as last anomaly (m), slope (m/min), distance (m).
        unit = np.tile([self.depth_std, self.depth_std / 60, self.extent[case.network]], 4)
        # Subtract the climatology the base itself used: one that includes the event's own fold
        # would encode that fold's mean depth, future included, in the training inputs.
        fitted = tuple(f for f in self.folds if f != study.fold[case.name])
        anomaly = (base - study.climate(fitted)[case.network]) / self.depth_std
        fixed = np.column_stack(
            [
                np.nan_to_num(anomaly.T),
                np.nan_to_num(sensors / unit),
                np.full(n, level != "0"),
                np.tile((view.rain - self.summary_mean) / self.summary_std, (n, 1)),
                self.node[case.network],
            ]
        ).astype(np.float32)
        return dynamic, fixed


# Base forecasts ----------------------------------------------------------------------------


class Bases:
    """Stored base depths of one outer fold and seed, kept on disk as float32 arrays."""

    def __init__(self, study: Study, outer: int, seed: int, root: Path):
        self.study, self.outer, self.seed = study, outer, seed
        self.root = Path(root) / f"fold{outer}_seed{seed}"
        self.train = tuple(f for f in sorted(set(study.fold.values())) if f != outer)
        self.realization = study.settings.seeds.index(seed)  # the one used for scoring
        self.held = (outer,)
        self.row = {}
        for folds in (self.train, self.held):
            count: dict = {}
            for case, issue in study.windows(folds):
                self.row[case.name, issue] = count.setdefault(case.network, 0)
                count[case.network] += 1
        self.open_files: dict = {}

    def path(self, part, network, level, cv, realization) -> Path:
        r = 0 if cv == 0 else realization  # without error the realizations are identical
        return self.root / f"{part}_{network}_{LEVELS.index(level)}_{ERRORS.index(cv)}_{r}.npy"

    def depth(self, case, issue, level, cv, realization) -> np.ndarray:
        """Unclipped base depth [horizons, N] (m) for one window."""
        part = "held" if self.study.fold[case.name] == self.outer else "train"
        path = self.path(part, case.network, level, cv, realization)
        if path not in self.open_files:
            self.open_files[path] = np.load(path, mmap_mode="r")
        return np.asarray(self.open_files[path][self.row[case.name, issue]], dtype=float)

    def build(self, method: str) -> None:
        """Out-of-fold bases for the training folds, full-fit bases for the outer fold."""
        self.root.mkdir(parents=True, exist_ok=True)
        for level, cv in CELLS:
            done = self.root / f"done_{LEVELS.index(level)}_{ERRORS.index(cv)}.json"
            if done.exists():
                continue
            realizations = range(1 if cv == 0 else REALIZATIONS)
            arrays = {r: {} for r in realizations}
            for held in self.train:
                inside = tuple(f for f in self.train if f != held)
                self._predict(method, inside, (held,), level, cv, realizations, arrays)
            for r, networks in arrays.items():
                self._save("train", networks, level, cv, r)
            arrays = {self.realization: {}}
            self._predict(method, self.train, self.held, level, cv, arrays, arrays)
            self._save("held", arrays[self.realization], level, cv, self.realization)
            save_json(done, dict(method=method))

    def _predict(self, method, folds, held, level, cv, realizations, arrays):
        study = self.study
        if set(folds) & set(held):
            raise ValueError("a base cannot predict an event it was fitted on")
        model = study.fit(method, folds, level, cv, self.seed)
        climate = study.climate(folds)
        for case, issue in study.windows(held):
            for r in realizations:
                view = study.view(case, issue, level, cv, r, self.seed, folds)
                depth = climate[case.network] + model.predict(view)
                arrays[r].setdefault(case.network, {})[self.row[case.name, issue]] = depth

    def _save(self, part, networks, level, cv, realization):
        for network, rows in networks.items():
            stacked = np.stack([rows[i] for i in range(len(rows))]).astype(np.float32)
            np.save(self.path(part, network, level, cv, realization), stacked)

    def errors(self) -> dict[str, float]:
        """Mean squared training residual (m2) per cell, network, node type and horizon."""
        path = self.root / "errors.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        study, result = self.study, {}
        windows = study.windows(self.train)
        for level, cv in CELLS:
            for network, graph in study.graphs.items():
                hidden = study.hidden(network, self.seed, level)
                chosen = [w for w in windows if w[0].network == network]
                for name, code in TYPES.items():
                    nodes = np.flatnonzero(hidden & (graph.node_type == code))
                    squares = [
                        np.mean(
                            (study.truth(c, i)[:, nodes] - self.depth(c, i, level, cv, r)[:, nodes])
                            ** 2,
                            axis=1,
                        )
                        for c, i in chosen
                        for r in range(REALIZATIONS)
                    ]
                    for h, value in enumerate(np.mean(squares, axis=0)):
                        result[f"{level}|{cv}|{network}|{name}|{h}"] = max(float(value), 1e-12)
        save_json(path, result)
        return result

    def drop_training(self) -> None:
        """Delete the large training arrays once no more epochs are due."""
        self.open_files.clear()
        for path in [*self.root.glob("train_*.npy"), *self.root.glob("done_*.json")]:
            path.unlink()


class FlatBases:
    """Climatology in place of a fitted base, for timing only."""

    def __init__(self, study, outer, seed):
        self.study, self.outer, self.seed = study, outer, seed
        self.train = tuple(f for f in sorted(set(study.fold.values())) if f != outer)

    def depth(self, case, *_):
        return np.tile(self.study.climate(self.train)[case.network], (len(self.study.steps), 1))

    def errors(self):
        return {
            f"{level}|{cv}|{network}|{name}|{h}": 1.0
            for level, cv in CELLS
            for network in self.study.graphs
            for name in TYPES
            for h in range(len(self.study.steps))
        }


# Training ----------------------------------------------------------------------------------


def epoch_plan(windows, seed: int, epoch: int) -> list[tuple]:
    """Batches (window indices, level, cv, realizations), identical for the three variants.

    Half of the batches use the primary cell; the others draw one of the other cells.
    """
    rng = np.random.default_rng([seed, epoch])
    batches = []
    for network in sorted({case.network for case, _ in windows}):
        order = np.array([i for i, (case, _) in enumerate(windows) if case.network == network])
        rng.shuffle(order)
        batches += [order[i : i + BATCH] for i in range(0, len(order), BATCH)]
    rng.shuffle(batches)
    secondary = [cell for cell in CELLS if cell != PRIMARY]
    plan = []
    for batch in batches:
        level, cv = PRIMARY if rng.random() < 0.5 else secondary[rng.integers(len(secondary))]
        plan.append((batch.tolist(), level, cv, rng.integers(0, REALIZATIONS, len(batch)).tolist()))
    return plan


def group_scale(errors: dict, network: str, node_type: np.ndarray, horizons: int) -> np.ndarray:
    """Output unit [horizons, N] (m): base training RMSE of the node's group, primary cell."""
    level, cv = PRIMARY
    table = np.array(
        [
            [errors[f"{level}|{cv}|{network}|{name}|{h}"] ** 0.5 for name in TYPES]
            for h in range(horizons)
        ]
    )
    return table[:, node_type]


def variant_graph(study: Study, network: str, variant: str, rewired: dict, seed: int) -> Graph:
    graph = study.graphs[network]
    if variant == "graph_rewired":
        return replace(graph, edge_index=rewired[network, seed])
    return graph


def build_model(variant: str, horizons: int, seed: int, threads: int) -> ResidualForecaster:
    if variant not in VARIANTS:
        raise ValueError("unknown variant")
    seed_everything(seed, threads)
    return ResidualForecaster(horizons, messages=variant != "no_messages")


def relative_loss(residual, correction, groups, divisors):
    """Mean over groups and horizons of squared error over the base's squared error."""
    parts = [
        ((residual - correction)[:, :, nodes] ** 2).mean(dim=(0, 2)) / divisor
        for nodes, divisor in zip(groups, divisors, strict=True)
        if len(nodes)
    ]
    return torch.stack(parts).mean()


def train(study, bases, variant, rewired, epochs, path=None) -> dict:
    """Train up to `epochs`, saving after each one, so an interrupted run resumes.

    Exact on the CPU. On CUDA sums over links vary in the last digits between runs: the
    repeatable version takes 1.22 s per step on a GTX 1050, against 0.41 s.
    """
    seed, horizons, device = bases.seed, len(study.steps), study.settings.device
    inputs = Inputs(study, bases.train)
    errors = bases.errors()
    windows = study.windows(bases.train)
    model = build_model(variant, horizons, seed, study.settings.threads).to(device)
    torch.use_deterministic_algorithms(device == "cpu", warn_only=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0)
    history = []
    if path is not None and Path(path).exists():
        saved = torch.load(path, weights_only=True, map_location=device)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]
    graphs = {
        name: inputs.graph(variant_graph(study, name, variant, rewired, seed))
        for name in study.graphs
    }
    scales = {
        name: torch.as_tensor(
            group_scale(errors, name, g.node_type, horizons), dtype=torch.float32, device=device
        )
        for name, g in study.graphs.items()
    }
    model.train()
    for epoch in range(len(history), epochs):
        started, losses, references = time.perf_counter(), [], []
        for batch, level, cv, realizations in epoch_plan(windows, seed, epoch):
            network = windows[batch[0]][0].network
            rows, residuals = [], []
            for index, r in zip(batch, realizations, strict=True):
                case, issue = windows[index]
                base = bases.depth(case, issue, level, cv, r)
                rows.append(inputs.sample(case, issue, level, cv, r, seed, base))
                residuals.append(np.nan_to_num(study.truth(case, issue) - base))
            dynamic, fixed = (
                torch.as_tensor(np.stack(part), device=device) for part in zip(*rows, strict=True)
            )
            residual = torch.as_tensor(np.stack(residuals), dtype=torch.float32, device=device)
            hidden = study.hidden(network, seed, level)
            kind = study.graphs[network].node_type
            groups = [
                torch.as_tensor(np.flatnonzero(hidden & (kind == code)), device=device)
                for code in TYPES.values()
            ]
            divisors = [
                residual.new_tensor(
                    [errors[f"{level}|{cv}|{network}|{name}|{h}"] for h in range(horizons)]
                )
                for name in TYPES
            ]
            optimizer.zero_grad()
            correction = model(dynamic, fixed, graphs[network]) * scales[network]
            loss = relative_loss(residual, correction, groups, divisors)
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            losses.append(float(loss.detach()))
            zero = torch.zeros_like(residual)
            references.append(float(relative_loss(residual, zero, groups, divisors)))
        history.append(
            dict(
                epoch=epoch + 1,
                loss=float(np.mean(losses)),
                base_loss=float(np.mean(references)),  # same batches, without correction
                seconds=time.perf_counter() - started,
            )
        )
        print(
            f"{time.strftime('%H:%M:%S')} {variant} fold={bases.outer} seed={seed} "
            f"epoch {epoch + 1}/{epochs} loss={history[-1]['loss']:.4f} "
            f"{history[-1]['seconds']:.0f}s",
            flush=True,
        )
        if path is not None:
            state = dict(
                model=model.state_dict(), optimizer=optimizer.state_dict(), history=history
            )
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            partial = Path(path).with_suffix(".partial")
            torch.save(state, partial)
            os.replace(partial, path)
    model.eval()
    return dict(model=model, inputs=inputs, graphs=graphs, scales=scales, history=history)


def forecast(study, bases, trained, case, issue, cells, realization):
    """Unclipped depths [cells, horizons, N] (m) of one window: base plus learned correction."""
    base = np.stack([bases.depth(case, issue, *cell, realization) for cell in cells])
    rows = [
        trained["inputs"].sample(case, issue, *cell, realization, bases.seed, b)
        for cell, b in zip(cells, base, strict=True)
    ]
    device = study.settings.device
    dynamic, fixed = (
        torch.as_tensor(np.stack(part), device=device) for part in zip(*rows, strict=True)
    )
    with torch.inference_mode():
        correction = trained["model"](dynamic, fixed, trained["graphs"][case.network])
    return base + (correction * trained["scales"][case.network]).cpu().numpy()


def drift(history: list[dict], end: int) -> float:
    """Relative change of the mean training loss: last three epochs against the three before."""
    losses = [row["loss"] for row in history[:end]]
    if end < 6 or len(losses) < end:
        raise ValueError("training has not reached this epoch")
    return float(np.mean(losses[-3:]) / np.mean(losses[-6:-3]) - 1)


def converged(history: list[dict], end: int) -> bool:
    return abs(drift(history, end)) <= TOLERANCE
