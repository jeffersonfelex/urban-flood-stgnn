"""Matched-information inputs and controls (docs/matched_information_protocol.md).

Only the parts that do not depend on pending protocol decisions: nested sensor sets, the
rainfall series every method shares, its perturbation, and the rewired-graph control.
Nothing here trains or scores.
"""

from __future__ import annotations

import zlib
from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np

from urban_flood_stgnn.data import RELATIONS, Event, Graph
from urban_flood_stgnn.sparse import sensor_mask

RAIN_WINDOWS_MINUTES = (15, 30, 60, 180)
STEP_NOISE_RATIO = 0.5  # per-step noise CV over per-event bias CV (pending decision 4)


def sensor_levels(node_type: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """Nested masks for 0 and 5 sensors, 1 % and 10 % of the nodes of one network.

    The 5-sensor set takes the first drainage node and the first four surface nodes of the
    permutation that `sensor_mask` draws, so it lies inside the recorded 1 % set.
    """
    five = np.zeros(len(node_type), dtype=bool)
    for kind, count in ((0, 1), (1, 4)):
        ids = np.flatnonzero(node_type == kind)
        five[np.random.default_rng([seed, kind, len(node_type)]).permutation(ids)[:count]] = True
    levels = {
        "0": np.zeros(len(node_type), dtype=bool),
        "5": five,
        "1%": sensor_mask(node_type, 0.01, seed),
        "10%": sensor_mask(node_type, 0.10, seed),
    }
    masks = list(levels.values())
    if five.sum() != 5 or any((a & ~b).any() for a, b in zip(masks, masks[1:], strict=False)):
        raise ValueError("sensor sets are not nested; the network is too small")
    return levels


def event_rain(event: Event) -> np.ndarray:
    """The event's single rainfall series [T], m/s, read from surface cells with data.

    Drainage nodes carry no rainfall in the converted data, and `causal_fill` would replace
    it with the training mean. Refuses missing or spatially variable rainfall.
    """
    cells = event.rain[:, event.graph.node_type == 1]
    cells = cells[:, np.isfinite(cells).any(axis=0)]
    if not cells.shape[1] or not np.isfinite(cells).all():
        raise ValueError(f"event {event.event_id}: incomplete surface rainfall")
    series = cells[:, 0].astype(float)
    if not np.allclose(cells, series[:, None], rtol=1e-5, atol=1e-12):
        raise ValueError(f"event {event.event_id}: rainfall is not uniform in space")
    return series


def perturb_rain(series: np.ndarray, event_key: str, realization: int, cv: float) -> np.ndarray:
    """Multiply by a mean-1 lognormal bias per event and mean-1 lognormal noise per step.

    The normal draws depend only on the event and realization, so error levels are paired.
    """
    if cv == 0:
        return series.copy()
    z = np.random.default_rng([zlib.crc32(event_key.encode()), realization]).standard_normal(
        len(series) + 1
    )

    def factor(normal, spread):
        variance = np.log1p(spread**2)
        return np.exp(np.sqrt(variance) * normal - variance / 2)

    return series * factor(z[0], cv) * factor(z[1:], cv * STEP_NOISE_RATIO)


def with_input_rain(event: Event, series: np.ndarray) -> Event:
    """Copy of the event whose every node, drainage included, observes `series`.

    Depth targets are the original simulated ones and are not touched.
    """
    if series.shape != (len(event.minutes),):
        raise ValueError("rainfall series must have one value per timestamp")
    rain = np.repeat(series[:, None], event.rain.shape[1], axis=1).astype(event.rain.dtype)
    return replace(event, rain=rain)


def rain_features(series: np.ndarray, minutes: np.ndarray, issue: int) -> np.ndarray:
    """Rain known at emission: last value, window means (m/s), total (m), elapsed minutes.

    Windows longer than the elapsed record use the steps available so far.
    """
    dt = float(minutes[1] - minutes[0])
    seen = series[: issue + 1]
    means = [seen[-max(1, round(window / dt)) :].mean() for window in RAIN_WINDOWS_MINUTES]
    return np.array([seen[-1], *means, seen.sum() * dt * 60, minutes[issue] - minutes[0]])


def reciprocal_links(graph: Graph, forward: str, backward: str) -> np.ndarray:
    """Pairs [L, 2] of edge positions that are the two directions of one physical link."""
    source, target = graph.edge_index.tolist()
    ahead = np.flatnonzero(graph.edge_type == RELATIONS.index(forward)).tolist()
    back = np.flatnonzero(graph.edge_type == RELATIONS.index(backward)).tolist()
    waiting = defaultdict(list)
    for edge in back:
        waiting[source[edge], target[edge]].append(edge)
    links, used = [], set()
    for edge in ahead:
        if edge in used:
            continue
        options = [e for e in waiting[target[edge], source[edge]] if e not in used and e != edge]
        if not options:
            raise ValueError(f"{forward} edge {edge} has no reverse edge")
        links.append((edge, options[0]))
        used.update(links[-1])
    if used != set(ahead) | set(back):
        raise ValueError(f"{backward} has edges without a {forward} counterpart")
    return np.array(links, dtype=int).reshape(-1, 2)


def rewire(graph: Graph, seed: int, attempts: int = 10) -> tuple[Graph, dict[str, float]]:
    """Degree- and type-preserving random control, plus the fraction of links moved.

    Swaps the targets of two links of the same relation and moves both directions of each
    link together. Attributes stay with the link. No self-loop is created, nor a duplicate
    of an existing link. Expects a graph with surface edges in both directions. Edge
    observations of an event (flow, velocity) do not describe the rewired links.
    """
    edges = graph.edge_index.copy()
    rng = np.random.default_rng(seed)
    moved = {}
    for forward, backward in (
        ("surface", "surface"),
        ("drain", "drain_reverse"),
        ("drain_to_surface", "surface_to_drain"),
    ):
        links = reciprocal_links(graph, forward, backward)
        if not len(links):
            continue
        ends = graph.edge_index[:, links[:, 0]].T.tolist()
        present = Counter(frozenset(pair) for pair in ends)
        for i, j in rng.integers(0, len(links), (attempts * len(links), 2)).tolist():
            (a, b), (c, d) = ends[i], ends[j]
            new = frozenset((a, d)), frozenset((c, b))
            if i == j or a == d or b == c or new[0] == new[1] or present[new[0]] or present[new[1]]:
                continue
            present.subtract((frozenset((a, b)), frozenset((c, d))))
            present.update(new)
            ends[i], ends[j] = [a, d], [c, b]
        result = np.array(ends).T
        moved[forward] = float((result != graph.edge_index[:, links[:, 0]]).any(axis=0).mean())
        edges[:, links[:, 0]] = result
        edges[:, links[:, 1]] = result[::-1]
    return replace(graph, edge_index=edges), moved
