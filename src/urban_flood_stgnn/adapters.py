"""Explicit CSV mapping adapter; raw upstream schemas are never guessed."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from urban_flood_stgnn.data import EDGE_NAMES, RELATIONS, STATIC_NAMES, load_dataset


def read_rows(root, spec):
    path = root / spec["file"]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=spec.get("delimiter", ","))
        if not reader.fieldnames:
            raise ValueError(f"missing CSV header: {path}")
        return list(reader)


def number(row, column, factor=1.0):
    if not column or not row.get(column, "").strip():
        return float("nan")
    return float(row[column]) * factor


def import_csv(mapping_path: str | Path, output: str | Path) -> Path:
    """Convert mapped long-form CSVs to the checked canonical NPZ contract.

    Mapping describes a single network and one or more independent events.
    Multiple node/edge tables support 1D, 2D, and cross-domain relations.
    Scale factors explicitly convert each measurement to SI before validation.
    """
    mapping_path, output = Path(mapping_path), Path(output)
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    root = (mapping_path.parent / mapping.get("root", ".")).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("adapter will not overwrite a nonempty dataset directory")
    for key in ("source", "version", "license", "vertical_reference", "network_id"):
        if not mapping.get(key):
            raise ValueError(f"mapping requires {key}")
    ids, node_types, static, thresholds, bases, grid = [], [], [], [], [], []
    for spec in mapping["nodes"]:
        for row in read_rows(root, spec):
            ids.append(spec.get("prefix", "") + row[spec["id"]])
            node_type = int(spec["type"])
            node_types.append(node_type)
            factors = spec.get("factors", {})
            columns = spec.get("static", {})
            static.append([number(row, columns.get(k), factors.get(k, 1)) for k in STATIC_NAMES])
            base = number(row, spec.get("base_elevation"), spec.get("length_factor", 1))
            bases.append(base)
            if "threshold" in spec:
                threshold = number(row, spec["threshold"], spec.get("length_factor", 1))
            elif node_type == 1:
                threshold = float(spec.get("surface_threshold_m", 0.1))
            else:
                rim = number(row, spec.get("rim_elevation"), spec.get("length_factor", 1))
                threshold = rim - base
            thresholds.append(threshold)
            grid.append(
                [int(row[spec["grid_row"]]), int(row[spec["grid_col"]])]
                if "grid_row" in spec
                else [-1, -1]
            )
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate node IDs; use distinct 1D/2D prefixes")
    node_lookup = {node_id: i for i, node_id in enumerate(ids)}
    edge_ids, source, target, edge_type, attrs = [], [], [], [], []
    for spec in mapping["edges"]:
        for i, row in enumerate(read_rows(root, spec)):
            edge_ids.append(spec.get("prefix", "") + (row[spec["id"]] if "id" in spec else str(i)))
            source.append(node_lookup[spec.get("source_prefix", "") + row[spec["source"]]])
            target.append(node_lookup[spec.get("target_prefix", "") + row[spec["target"]]])
            edge_type.append(RELATIONS.index(spec["relation"]))
            factors = spec.get("factors", {})
            columns = spec.get("attributes", {})
            attrs.append([number(row, columns.get(k), factors.get(k, 1)) for k in EDGE_NAMES])
    if len(set(edge_ids)) != len(edge_ids):
        raise ValueError("duplicate edge IDs; use relation-specific prefixes")
    edge_lookup = {edge_id: i for i, edge_id in enumerate(edge_ids)}
    graph_arrays = {
        "node_ids": np.array(ids),
        "node_type": np.array(node_types, dtype=np.int64),
        "static": np.array(static, dtype=float),
        "flood_threshold": np.array(thresholds),
        "edge_index": np.array([source, target], dtype=np.int64),
        "edge_type": np.array(edge_type, dtype=np.int64),
        "edge_attr": np.array(attrs, dtype=float).reshape(-1, 3),
    }
    if any(np.array(node_types) == 1) and np.all(np.array(grid)[np.array(node_types) == 1] >= 0):
        graph_arrays["grid_index"] = np.array(grid, dtype=np.int64)
    prepared = []
    manifest_events = []
    for index, event in enumerate(mapping["events"]):
        node_tables = [(spec, read_rows(root, spec)) for spec in event["nodes"]]

        def elapsed(row, spec):
            if spec.get("time_format") == "datetime":
                return float(
                    (np.datetime64(row[spec["time"]]) - np.datetime64(event["start"]))
                    / np.timedelta64(1, "m")
                )
            return float(row[spec["time"]]) * spec.get("minutes_per_time_unit", 1)

        timestamps = sorted({elapsed(row, spec) for spec, rows in node_tables for row in rows})
        time_lookup = {value: i for i, value in enumerate(timestamps)}
        depth = np.full((len(timestamps), len(ids)), np.nan)
        rain = depth.copy()
        # Optional targets exist only when some table maps them; absent ones stay None.
        volume = depth.copy() if any("volume" in spec for spec, _ in node_tables) else None
        velocity = (
            np.full((len(timestamps), len(edge_ids)), np.nan)
            if any("velocity" in spec for spec in event.get("edges", []))
            else None
        )
        seen = set()
        for spec, rows in node_tables:
            for row in rows:
                n = node_lookup[spec.get("prefix", "") + row[spec["id"]]]
                t = time_lookup[elapsed(row, spec)]
                if (t, n) in seen:
                    raise ValueError("duplicate node/timestamp measurement")
                seen.add((t, n))
                value = number(row, spec.get("depth"), spec.get("depth_factor", 1))
                if spec.get("depth_mode", "depth") == "elevation":
                    # allow_missing_base: nodes without a base keep NaN depth (missing target).
                    if not np.isfinite(bases[n]) and not spec.get("allow_missing_base"):
                        raise ValueError("water elevations require a base elevation for every node")
                    value -= bases[n]
                    # depth_tolerance_m: float32 rounding below the base is clipped to zero.
                    if -spec.get("depth_tolerance_m", 0.0) <= value < 0:
                        value = 0.0
                depth[t, n] = value
                rain[t, n] = number(row, spec.get("rain"), spec.get("rain_factor", 1))
                # Cells without a base are not real cells (zero area); their volume is unusable too.
                unusable = spec.get("allow_missing_base") and not np.isfinite(bases[n])
                if volume is not None and "volume" in spec and not unusable:
                    volume[t, n] = number(row, spec["volume"], spec.get("volume_factor", 1))
        flow = np.full((len(timestamps), len(edge_ids)), np.nan)
        seen_edges = set()
        for spec in event.get("edges", []):
            for row in read_rows(root, spec):
                e = edge_lookup[spec.get("prefix", "") + row[spec["id"]]]
                t = time_lookup[elapsed(row, spec)]
                if (t, e) in seen_edges:
                    raise ValueError("duplicate edge/timestamp measurement")
                seen_edges.add((t, e))
                if "flow" in spec:
                    flow[t, e] = number(row, spec["flow"], spec.get("flow_factor", 1))
                if "velocity" in spec:
                    velocity[t, e] = number(row, spec["velocity"], spec.get("velocity_factor", 1))
        filename = f"event_{index:04d}.npz"
        # float32 halves memory for ~100 events of [T, edges]; sources are single precision.
        arrays = {
            "depth": depth,
            "rain": rain,
            "flow": flow,
            "velocity": velocity,
            "volume": volume,
        }
        prepared.append(
            (
                filename,
                {"minutes": np.array(timestamps)}
                | {k: v.astype(np.float32) for k, v in arrays.items() if v is not None},
            )
        )
        entry = {
            "id": event["id"],
            "family": event["family"],
            "start": event["start"],
            "network": mapping["network_id"],
            "file": filename,
        }
        if "split" in event:
            entry["split"] = event["split"]
        manifest_events.append(entry)
    # Validate all arrays before writing any output.
    from urban_flood_stgnn.data import Event, Graph

    graph = Graph(mapping["network_id"], **graph_arrays)
    graph.validate()
    for (_, arrays), event in zip(prepared, manifest_events, strict=True):
        Event(
            event["id"], event["family"], event["start"], graph, **arrays, split=event.get("split")
        ).validate()
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "graph.npz", **graph_arrays)
    for filename, arrays in prepared:
        np.savez_compressed(output / filename, **arrays)
    manifest = {key: mapping[key] for key in ("source", "version", "license", "vertical_reference")}
    manifest.update(
        {
            "schema_version": 1,
            "units": "SI",
            "synthetic": False,
            "networks": [{"id": mapping["network_id"], "graph": "graph.npz"}],
            "events": manifest_events,
        }
    )
    input_specs = [*mapping["nodes"], *mapping["edges"]]
    for event in mapping["events"]:
        input_specs.extend([*event["nodes"], *event.get("edges", [])])
    raw_hashes = {}
    for filename in sorted({spec["file"] for spec in input_specs}):
        with (root / filename).open("rb") as stream:
            raw_hashes[filename] = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest["csv_mapping"] = mapping
    manifest["raw_sha256"] = raw_hashes
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    load_dataset(output)
    return output / "manifest.json"


def merge_datasets(inputs: list[str], output: str):
    """Merge already-normalized networks, retaining global storm family identities."""
    import shutil

    destination = Path(output)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("merge requires an empty output directory")
    datasets = [(Path(root), *load_dataset(root)) for root in inputs]
    ids = [g["id"] for _, _, manifest in datasets for g in manifest["networks"]]
    if len(ids) != len(set(ids)):
        raise ValueError("merged datasets must have distinct network IDs")
    manifest = {
        "schema_version": 1,
        "units": "SI",
        "source": "merged canonical datasets",
        "version": "1",
        "license": "see component_sources",
        "vertical_reference": "see component_sources; node depth references preserved",
        "component_sources": [],
        "networks": [],
        "events": [],
        "synthetic": any(m.get("synthetic", False) for _, _, m in datasets),
    }
    destination.mkdir(parents=True, exist_ok=True)
    for i, (root, _, source_manifest) in enumerate(datasets):
        directory = destination / f"component_{i}"
        directory.mkdir()
        manifest["component_sources"].append(source_manifest)
        for key, file_key in (("networks", "graph"), ("events", "file")):
            for number, entry in enumerate(source_manifest[key]):
                filename = f"{key}_{number:04d}.npz"
                shutil.copyfile(root / entry[file_key], directory / filename)
                manifest[key].append({**entry, file_key: f"component_{i}/{filename}"})
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return destination / "manifest.json"
