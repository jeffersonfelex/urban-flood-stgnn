"""SI-unit graph/event contract, causal preprocessing, and event-level splits."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

STATIC_NAMES = ("elevation_m", "slope", "impervious_fraction", "capacity_m3s", "area_m2")
EDGE_NAMES = ("length_m", "slope", "capacity_m3s")
RELATIONS = ("drain", "surface", "drain_to_surface", "surface_to_drain", "drain_reverse")


@dataclass
class Graph:
    network_id: str
    node_ids: np.ndarray
    node_type: np.ndarray  # [N]: 0 drainage, 1 surface
    static: np.ndarray  # [N, 5], SI; NaN means unavailable
    edge_index: np.ndarray  # [2, E], source -> destination
    edge_type: np.ndarray  # [E], indexes RELATIONS
    edge_attr: np.ndarray  # [E, 3], SI; NaN means unavailable
    flood_threshold: np.ndarray  # [N], depth above invert (1D) or ground (2D), m
    grid_index: np.ndarray | None = None  # [N, 2], raster row/column or -1 for drainage

    def validate(self) -> None:
        n = len(self.node_ids)
        if not n or len(set(self.node_ids.tolist())) != n:
            raise ValueError("Graph requires unique, nonempty node IDs")
        if self.node_type.shape != (n,) or not np.isin(self.node_type, [0, 1]).all():
            raise ValueError("node_type must contain one 0/1 value per node")
        if self.static.shape != (n, len(STATIC_NAMES)):
            raise ValueError(f"static columns must be {STATIC_NAMES}")
        if self.edge_index.ndim != 2 or self.edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape [2, E]")
        e = self.edge_index.shape[1]
        if not np.issubdtype(self.edge_index.dtype, np.integer):
            raise ValueError("edge indices must be integers")
        if np.any(self.edge_index < 0) or np.any(self.edge_index >= n):
            raise ValueError("edge index out of range")
        if self.edge_type.shape != (e,) or not np.isin(self.edge_type, range(5)).all():
            raise ValueError("invalid edge relation")
        if self.edge_attr.shape != (e, len(EDGE_NAMES)):
            raise ValueError(f"edge_attr columns must be {EDGE_NAMES}")
        pairs = ((0, 0), (1, 1), (0, 1), (1, 0), (0, 0))
        for relation, (source, target) in enumerate(pairs):
            edges = self.edge_index[:, self.edge_type == relation]
            if np.any(self.node_type[edges[0]] != source) or np.any(
                self.node_type[edges[1]] != target
            ):
                raise ValueError(f"node types disagree with relation {RELATIONS[relation]}")
        if self.flood_threshold.shape != (n,) or not np.all(
            np.isfinite(self.flood_threshold) & (self.flood_threshold > 0)
        ):
            raise ValueError("positive flood depth thresholds are required")
        for values in (self.static, self.edge_attr):
            if np.isinf(values).any():
                raise ValueError("use NaN for missing attributes, not infinity")
        if self.grid_index is not None:
            if self.grid_index.shape != (n, 2):
                raise ValueError("grid_index must have shape [N, 2]")
            cells = self.grid_index[self.node_type == 1]
            if (cells < 0).any() or len(np.unique(cells, axis=0)) != len(cells):
                raise ValueError("surface raster cells must be nonnegative and unique")


@dataclass
class Event:
    event_id: str
    family_id: str
    start: str  # ISO date/time, used only for ordering whole events
    graph: Graph
    minutes: np.ndarray  # [T], elapsed minutes with constant interval
    depth: np.ndarray  # [T, N], depth above invert/ground in m
    rain: np.ndarray  # [T, N], rainfall intensity in m/s
    flow: np.ndarray  # [T, E], signed conduit/surface flow in m3/s; NaN if absent
    split: str | None = None
    velocity: np.ndarray | None = None  # [T, E], signed along edge direction, m/s; optional
    volume: np.ndarray | None = None  # [T, N], water stored in a cell, m3; optional

    def validate(self) -> None:
        self.graph.validate()
        t, n, e = len(self.minutes), len(self.graph.node_ids), self.graph.edge_index.shape[1]
        if not self.event_id or not self.family_id or t < 2:
            raise ValueError("events require IDs and at least two timestamps")
        np.datetime64(self.start)
        delta = np.diff(self.minutes)
        if not np.isfinite(self.minutes).all() or not np.allclose(delta, delta[0]):
            raise ValueError("timestamps must be finite and uniformly spaced")
        if delta[0] <= 0:
            raise ValueError("timestamps must increase")
        if self.depth.shape != (t, n) or self.rain.shape != (t, n):
            raise ValueError("depth and rain must have shape [T, N]")
        if self.flow.shape != (t, e):
            raise ValueError("flow must have shape [T, E]")
        if np.nanmin(self.depth, initial=0) < 0 or np.nanmin(self.rain, initial=0) < 0:
            raise ValueError("depth and rainfall must be nonnegative")
        if self.velocity is not None and self.velocity.shape != (t, e):
            raise ValueError("velocity must have shape [T, E]")
        if self.volume is not None and self.volume.shape != (t, n):
            raise ValueError("volume must have shape [T, N]")
        if self.volume is not None and np.nanmin(self.volume, initial=0) < 0:
            raise ValueError("volume must be nonnegative")
        optional = [x for x in (self.velocity, self.volume) if x is not None]
        if any(np.isinf(x).any() for x in (self.depth, self.rain, self.flow, *optional)):
            raise ValueError("use NaN for missing measurements")
        if self.split not in (None, "train", "val", "test"):
            raise ValueError("split must be train, val, test, or omitted")


def _local(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("manifest paths must stay inside the dataset directory")
    return path


def read_manifest(root: Path) -> tuple[dict, dict[str, Graph]]:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("units") != "SI":
        raise ValueError("expected schema_version=1 and units=SI")
    for key in ("source", "version", "license", "vertical_reference"):
        if not manifest.get(key):
            raise ValueError(f"manifest requires {key}")
    graphs = {}
    for network in manifest["networks"]:
        with np.load(_local(root, network["graph"]), allow_pickle=False) as arrays:
            graph = Graph(network["id"], **{key: arrays[key] for key in arrays.files})
        graph.validate()
        if graph.network_id in graphs:
            raise ValueError("duplicate network ID")
        graphs[graph.network_id] = graph
    return manifest, graphs


def read_event(root: Path, entry: dict, graphs: dict[str, Graph]) -> Event:
    with np.load(_local(root, entry["file"]), allow_pickle=False) as arrays:
        graph = graphs[entry["network"]]
        flow = arrays.get("flow", np.full((len(arrays["minutes"]), len(graph.edge_type)), np.nan))
        event = Event(
            entry["id"],
            entry["family"],
            entry["start"],
            graph,
            arrays["minutes"],
            arrays["depth"],
            arrays["rain"],
            flow,
            entry.get("split"),
            velocity=arrays["velocity"] if "velocity" in arrays.files else None,
            volume=arrays["volume"] if "volume" in arrays.files else None,
        )
    event.validate()
    return event


def iter_events(root: str | Path):
    """Yield validated events one at a time, so large datasets can be summarized in flat memory.

    Returns (manifest, generator); duplicate-identity checks stay in load_dataset.
    """
    root = Path(root)
    manifest, graphs = read_manifest(root)
    return manifest, (read_event(root, entry, graphs) for entry in manifest["events"])


def load_dataset(root: str | Path) -> tuple[list[Event], dict]:
    manifest, events = iter_events(root)
    events = list(events)
    identities = [(e.graph.network_id, e.event_id) for e in events]
    if not events or len(identities) != len(set(identities)):
        raise ValueError("dataset must have events with unique network/event identities")
    return events, manifest


def split_events(events: list[Event]) -> dict[str, list[Event]]:
    """Keep storm families together, even when they appear in different networks."""
    prescribed = [e.split is not None for e in events]
    if any(prescribed) and not all(prescribed):
        raise ValueError("official splits must label every event")
    families: dict[str, list[Event]] = {}
    for event in events:
        families.setdefault(event.family_id, []).append(event)
    if len(families) < 3:
        raise ValueError("at least three independent event families are required")
    result: dict[str, list[Event]] = {"train": [], "val": [], "test": []}
    ordered = sorted(families.values(), key=lambda group: min(e.start for e in group))
    train_end = max(1, min(len(ordered) - 2, int(0.6 * len(ordered))))
    val_end = max(train_end + 1, min(len(ordered) - 1, int(0.8 * len(ordered))))
    for i, group in enumerate(ordered):
        labels = {e.split for e in group}
        if len(labels) != 1:
            raise ValueError("storm family crosses official split boundaries")
        label = (
            group[0].split
            if all(prescribed)
            else ("train" if i < train_end else "val" if i < val_end else "test")
        )
        result[label].extend(group)
    if any(not partition for partition in result.values()):
        raise ValueError("train, validation, and test must all be nonempty")
    return result


def causal_fill(values: np.ndarray, fallback: np.ndarray | float, limit: int = 2) -> np.ndarray:
    """Fill at most `limit` steps using past values; never inspect the future."""
    filled = np.empty_like(values, dtype=np.float32)
    last = np.broadcast_to(fallback, values.shape[1:]).copy()
    age = np.full(values.shape[1:], limit + 1)
    for t, row in enumerate(values):
        valid = np.isfinite(row)
        age = np.where(valid, 0, age + 1)
        last = np.where(valid, row, last)
        filled[t] = np.where(age <= limit, last, fallback)
    return filled


def _stats(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(values)
    count = valid.sum(axis=0)
    mean = np.where(valid, values, 0).sum(axis=0) / np.maximum(count, 1)
    var = np.where(valid, (values - mean) ** 2, 0).sum(axis=0) / np.maximum(count, 1)
    std = np.sqrt(var)
    return np.asarray(mean), np.where(std > 1e-6, std, 1.0)


def _group_stats(events: list[Event], key: str, edges: bool, groups: int):
    """Mean/std per relation (edges) or node type, from running sums over train events.

    Groups differ by orders of magnitude (pipe flow vs surface flow), so they are never pooled.
    shortcut: E[x^2]-E[x]^2 in float64; use a Welford merge if values ever span many decades.
    """
    mean, std = np.zeros(groups), np.ones(groups)
    for g in range(groups):
        count = total = squares = 0.0
        for e in events:
            values = getattr(e, key)
            if values is None:
                continue
            labels = e.graph.edge_type if edges else e.graph.node_type
            chosen = values[:, labels == g].astype(np.float64).ravel()
            chosen = chosen[np.isfinite(chosen)]
            count += chosen.size
            total += chosen.sum()
            squares += np.square(chosen).sum()
        if count:
            mean[g] = total / count
            spread = np.sqrt(max(squares / count - mean[g] ** 2, 0.0))
            std[g] = spread if spread > 1e-6 else 1.0
    return mean, std


@dataclass
class Normalizer:
    depth_mean: float
    depth_std: float
    rain_mean: float
    rain_std: float
    flow_mean: np.ndarray  # [5], per relation
    flow_std: np.ndarray
    static_mean: np.ndarray
    static_std: np.ndarray
    edge_mean: np.ndarray
    edge_std: np.ndarray
    velocity_mean: np.ndarray  # [5], per relation
    velocity_std: np.ndarray
    volume_mean: np.ndarray  # [2], per node type
    volume_std: np.ndarray

    @classmethod
    def fit(cls, train: list[Event]) -> Normalizer:
        if not train or any(e.split in ("val", "test") for e in train):
            raise ValueError("normalization requires training events only")
        moments = []
        for key in ("depth", "rain"):
            mean, std = _stats(np.concatenate([getattr(e, key).reshape(-1) for e in train]))
            moments.extend([float(mean), float(std)])
        graphs = {e.graph.network_id: e.graph for e in train}.values()
        sm, ss = _stats(np.concatenate([g.static for g in graphs]))
        em, es = _stats(np.concatenate([g.edge_attr for g in graphs]))
        flow = _group_stats(train, "flow", True, len(RELATIONS))
        velocity = _group_stats(train, "velocity", True, len(RELATIONS))
        volume = _group_stats(train, "volume", False, 2)
        return cls(*moments, *flow, sm, ss, em, es, *velocity, *volume)

    def to_dict(self) -> dict:
        return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(self).items()}

    @classmethod
    def from_dict(cls, values: dict) -> Normalizer:
        return cls(**{k: np.asarray(v) if isinstance(v, list) else v for k, v in values.items()})

    def graph_tensors(self, graph: Graph, device: str = "cpu") -> dict[str, torch.Tensor]:
        def encode(raw, mean, std):
            mask = np.isfinite(raw)
            return np.concatenate([np.where(mask, (raw - mean) / std, 0), mask], axis=-1)

        tensors = {
            "static": encode(graph.static, self.static_mean, self.static_std),
            "edge_attr": encode(graph.edge_attr, self.edge_mean, self.edge_std),
            "node_type": graph.node_type,
            "edge_index": graph.edge_index,
            "edge_type": graph.edge_type,
            "threshold": graph.flood_threshold,
        }
        if graph.grid_index is not None:
            tensors["grid_index"] = graph.grid_index
        integers = {"node_type", "edge_index", "edge_type", "grid_index"}
        return {
            k: torch.as_tensor(
                v, dtype=torch.long if k in integers else torch.float32, device=device
            )
            for k, v in tensors.items()
        }


class Windows:
    """Window indices are constructed separately inside each already-split event."""

    def __init__(
        self, events, normalizer, history_minutes=120, horizons=(15, 30, 60, 120), stride=1
    ):
        if history_minutes <= 0 or stride < 1 or not horizons or min(horizons) <= 0:
            raise ValueError("history, horizons, and stride must be positive")
        self.events, self.norm = events, normalizer
        self.horizons = tuple(sorted(set(horizons)))
        self.samples, self.prepared, self.groups = [], [], {}
        for event_index, event in enumerate(events):
            dt = float(event.minutes[1] - event.minutes[0])
            ratios = np.asarray([history_minutes, *self.horizons]) / dt
            if not np.allclose(ratios, np.round(ratios)):
                raise ValueError(
                    f"event {event.event_id}: horizons/history do not align to dt={dt}"
                )
            history, *steps = np.round(ratios).astype(int).tolist()
            self.prepared.append(
                (
                    causal_fill(event.depth, normalizer.depth_mean),
                    causal_fill(event.rain, normalizer.rain_mean),
                    history,
                    steps,
                )
            )
            for issue in range(history - 1, len(event.minutes) - max(steps), stride):
                idx = len(self.samples)
                self.samples.append((event_index, issue))
                self.groups.setdefault(event.graph.network_id, []).append(idx)
        if not self.samples:
            raise ValueError(
                "no complete windows; provide longer events or shorter history/horizons"
            )

    def __len__(self):
        return len(self.samples)

    def sample(self, index: int) -> dict:
        ei, issue = self.samples[index]
        event, norm = self.events[ei], self.norm
        depth, rain, history, steps = self.prepared[ei]
        section = slice(issue - history + 1, issue + 1)
        x = np.stack(
            [
                (depth[section] - norm.depth_mean) / norm.depth_std,
                (rain[section] - norm.rain_mean) / norm.rain_std,
                np.isfinite(event.depth[section]),
                np.isfinite(event.rain[section]),
            ],
            axis=-1,
        ).astype(np.float32)
        future = slice(issue + 1, issue + 1 + max(steps))
        target = event.depth[future]
        etype, ntype = event.graph.edge_type, event.graph.node_type

        def grouped(values, mean, std, labels, width):
            """Normalize by relation/node type; absent optional targets are fully masked."""
            if values is None:
                return np.zeros((len(target), width), np.float32), np.zeros(
                    (len(target), width), bool
                )
            raw = values[future]
            scaled = np.nan_to_num((raw - mean[labels]) / std[labels]).astype(np.float32)
            return scaled, np.isfinite(raw)

        flow, flow_mask = grouped(event.flow, norm.flow_mean, norm.flow_std, etype, len(etype))
        velocity, velocity_mask = grouped(
            event.velocity, norm.velocity_mean, norm.velocity_std, etype, len(etype)
        )
        volume, volume_mask = grouped(
            event.volume, norm.volume_mean, norm.volume_std, ntype, len(ntype)
        )
        return {
            "x": x,
            "y": np.nan_to_num((target - norm.depth_mean) / norm.depth_std).astype(np.float32),
            "mask": np.isfinite(target),
            "flow": flow,
            "flow_mask": flow_mask,
            "velocity": velocity,
            "velocity_mask": velocity_mask,
            "volume": volume,
            "volume_mask": volume_mask,
            "event": event,
            "issue": issue,
            "steps": steps,
        }

    def batches(self, batch_size: int, seed: int | None = None):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        rng = np.random.default_rng(seed)
        batches = []
        for indices in self.groups.values():
            order = np.array(indices)
            if seed is not None:
                rng.shuffle(order)
            batches.extend(order[i : i + batch_size] for i in range(0, len(order), batch_size))
        if seed is not None:
            rng.shuffle(batches)
        for indices in batches:
            rows = [self.sample(int(i)) for i in indices]
            # Events can have different dt/history lengths, so group those before stacking.
            buckets = {}
            for row in rows:
                buckets.setdefault((row["x"].shape, row["y"].shape), []).append(row)
            for group in buckets.values():
                yield {
                    **{
                        k: torch.as_tensor(np.stack([r[k] for r in group]))
                        for k in (
                            "x",
                            "y",
                            "mask",
                            "flow",
                            "flow_mask",
                            "velocity",
                            "velocity_mask",
                            "volume",
                            "volume_mask",
                        )
                    },
                    "rows": group,
                    "graph": group[0]["event"].graph,
                }


def synthetic_dataset(root: str | Path, seed: int = 7, events: int = 12) -> Path:
    """Toy dynamics for software verification; not a calibrated hydraulic simulator."""
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty dataset: {root}")
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    node_type = np.array([0, 0, 0, 1, 1, 1])
    edges = np.array([[0, 1, 1, 2, 3, 4, 4, 5, 1, 4], [1, 2, 0, 1, 4, 5, 3, 4, 4, 1]])
    edge_type = np.array([0, 0, 4, 4, 1, 1, 1, 1, 2, 3])
    np.savez_compressed(
        root / "graph.npz",
        node_ids=np.array([f"n{i}" for i in range(6)]),
        node_type=node_type,
        static=np.column_stack(
            [
                np.arange(6) * 0.1,
                np.full(6, 0.01),
                np.full(6, 0.7),
                np.full(6, 0.5),
                np.full(6, 100),
            ]
        ),
        edge_index=edges,
        edge_type=edge_type,
        edge_attr=np.column_stack([np.full(10, 10), np.full(10, 0.01), np.full(10, 0.5)]),
        flood_threshold=np.array([0.5, 0.5, 0.5, 0.1, 0.1, 0.1]),
        grid_index=np.array([[-1, -1], [-1, -1], [-1, -1], [0, 0], [0, 1], [0, 2]]),
    )
    manifest = {
        "schema_version": 1,
        "units": "SI",
        "source": "synthetic-software-fixture",
        "version": "1",
        "license": "synthetic fixture generated locally",
        "vertical_reference": "arbitrary local datum; depths above invert/ground",
        "synthetic": True,
        "networks": [{"id": "toy", "graph": "graph.npz"}],
        "events": [],
    }
    for i in range(events):
        t = np.arange(40)
        intensity = 0.4 + 0.15 * i
        pulse = np.exp(-(((t - rng.uniform(10, 20)) / 5) ** 2)) * intensity
        rain = np.repeat(pulse[:, None], 6, axis=1) * 1e-5
        depth = np.zeros((40, 6))
        for step in range(1, 40):
            incoming = np.zeros(6)
            np.add.at(incoming, edges[1], depth[step - 1, edges[0]] * 0.025)
            depth[step] = np.maximum(
                0,
                0.85 * depth[step - 1] + rain[step] * 900 * 4 + incoming,
            )
        flow = (depth[:, edges[0]] - depth[:, edges[1]]) * 0.2
        velocity = flow * 0.5
        volume = np.where(node_type == 1, depth * 100, np.nan)  # only surface cells store volume
        filename = f"event_{i:03d}.npz"
        np.savez_compressed(
            root / filename,
            minutes=t * 15,
            depth=depth,
            rain=rain,
            flow=flow,
            velocity=velocity,
            volume=volume,
        )
        manifest["events"].append(
            {
                "id": f"event_{i:03d}",
                "family": f"storm_{i:03d}",
                "start": str(np.datetime64("2020-01-01") + np.timedelta64(i, "D")),
                "network": "toy",
                "file": filename,
            }
        )
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path
