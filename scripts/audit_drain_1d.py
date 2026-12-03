"""Read-only audit of UrbanFloodBench 1D node statics and, optionally, one event's 1D levels.

Checks the shapefile attributes against the static CSV (``surface = invert + depth``,
node invert against the lowest connected conduit invert, node types with non-positive
depth) and, when a ``1d_nodes_dynamic_all.csv`` is given, where levels fall below the
listed invert. It computes no forecast score and defines no vertical reference: it only
describes the files (see B6 in ``docs/backlog.md`` and ``docs/drain_1d_audit.md``).

Usage::

    python scripts/audit_drain_1d.py SHAPEFILE_DIR STATIC_DIR [DYNAMIC_1D_CSV]

Values are in the model's native units (feet for Models 1-3, metres for Model 4).
"""

from __future__ import annotations

import csv
import json
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np

TOL = 1e-3


def read_dbf(path: Path) -> list[dict[str, str]]:
    """Return the records of a dBase III table as stripped strings."""
    data = path.read_bytes()
    count, header_len, record_len = struct.unpack("<IHH", data[4:12])
    fields, offset = [], 32
    while data[offset] != 0x0D:
        name = data[offset : offset + 11].split(b"\0")[0].decode()
        fields.append((name, data[offset + 16]))
        offset += 32
    rows = []
    for i in range(count):
        record = data[header_len + i * record_len : header_len + (i + 1) * record_len]
        pos, row = 1, {}
        for name, length in fields:
            row[name] = record[pos : pos + length].decode("latin1").strip()
            pos += length
        rows.append(row)
    return rows


def number(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return float("nan")


def audit(shape_dir: Path, static_dir: Path, dynamic: Path | None) -> dict:
    nodes = read_dbf(shape_dir / "Nodes_1D.dbf")
    links = read_dbf(shape_dir / "Links_1D.dbf")
    with (static_dir / "1d_nodes_static.csv").open(newline="") as handle:
        static = list(csv.DictReader(handle))
    n = len(nodes)
    invert = np.array([number(r["InvertElev"]) for r in nodes])
    terrain = np.array([number(r["TrrainElev"]) for r in nodes])
    depth = np.array([number(r["Depth"]) for r in nodes])
    csv_invert = np.array([float(r["invert_elevation"]) for r in static])
    csv_depth = np.array([float(r["depth"]) for r in static])
    csv_surface = np.array([float(r["surface_elevation"]) for r in static])

    index = {r["Name"]: i for i, r in enumerate(nodes)}
    conduit_min = np.full(n, np.inf)
    for link in links:
        for node, elevation in (
            (link["USNode"], link["USElevatio"]),
            (link["DSNode"], link["DSElevatio"]),
        ):
            if node in index and elevation:
                conduit_min[index[node]] = min(conduit_min[index[node]], number(elevation))

    nonpositive = np.flatnonzero(depth <= 0)
    report = {
        "nodes": n,
        "node_status": dict(Counter(r["NodeStatus"] for r in nodes)),
        "csv_matches_shapefile_in_fid_order": bool(
            len(static) == n
            and np.allclose(csv_invert, invert, atol=TOL)
            and np.allclose(csv_depth, depth, atol=TOL)
        ),
        "max_abs_surface_minus_invert_plus_depth": float(
            np.abs(csv_surface - csv_invert - csv_depth).max()
        ),
        "invert_equals_lowest_conduit_invert": int(np.sum(np.abs(invert - conduit_min) <= TOL)),
        "nonpositive_depth": [
            {
                "node": int(i),
                "name": nodes[i]["Name"],
                "status": nodes[i]["NodeStatus"],
                "invert": float(invert[i]),
                "terrain": float(terrain[i]),
            }
            for i in nonpositive
        ],
    }
    if dynamic is not None:
        rows = np.loadtxt(dynamic, delimiter=",", skiprows=1)
        steps = int(rows[:, 0].max()) + 1
        levels = np.full((steps, n), np.nan)
        levels[rows[:, 0].astype(int), rows[:, 1].astype(int)] = rows[:, 2]
        below = levels < invert - TOL
        gap0 = levels[0] - invert
        report["dynamic"] = {
            "steps": steps,
            "levels_below_invert": int(below.sum()),
            "levels": int(levels.size),
            "nodes_always_below": int(below.all(axis=0).sum()),
            "nodes_constant": int((np.ptp(levels, axis=0) < 1e-6).sum()),
            "node_minimum_is_initial_level": bool(np.allclose(levels.min(axis=0), levels[0])),
            "initial_minus_invert_quantiles": np.round(
                np.percentile(gap0, [0, 5, 25, 50, 75, 95, 100]), 3
            ).tolist(),
            "initial_above_terrain": int((levels[0] > terrain + TOL).sum()),
        }
    return report


def main(argv: list[str]) -> None:
    if len(argv) not in (2, 3):
        raise SystemExit(__doc__)
    dynamic = Path(argv[2]) if len(argv) == 3 else None
    print(json.dumps(audit(Path(argv[0]), Path(argv[1]), dynamic), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
