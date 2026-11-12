"""Write csv_mapping JSONs for the UrbanFloodBench full release (US-customary units).

Usage: python scripts/build_urbanfloodbench.py RELEASE_MODELS_DIR OUT_DIR [--max-events N]

RELEASE_MODELS_DIR is .../Dataset_Rerelease/Models. OUT_DIR gets, per model, the 1D/2D edge
tables joined with their static attributes plus mapping_Model_N.json for `import-csv`.
Official test events are skipped: their water levels are withheld. Splits are a seeded
60/20/20 over storm ids, shared by both networks because equal ids are assumed to be the
same storm (unverified; rainfall differs between networks).

Targets written per event: depth, rain, flow (1D pipes, 2D edges, 1D-2D exchange on the
surface_to_drain edge), velocity (1D and 2D edges) and 2D cell volume.
"""

import argparse
import csv
import json
import os
import random
from pathlib import Path

FT, FT2, CFS = 0.3048, 0.09290304, 0.028316846592  # ft, ft^2, ft^3/s -> SI
FT3 = CFS  # ft^3 -> m^3 (same factor as ft^3/s -> m^3/s)
RAIN = 0.0254 / 300  # inches per 5-minute step -> m/s


def join_edges(index, static, out):
    stat = {r["edge_idx"]: r for r in csv.DictReader(static.open(newline=""))}
    with index.open(newline="") as src, out.open("w", newline="") as dst:
        writer = csv.writer(dst)
        writer.writerow(["edge_idx", "from_node", "to_node", "length", "slope"])
        for r in csv.DictReader(src):
            s = stat[r["edge_idx"]]
            writer.writerow([r["edge_idx"], r["from_node"], r["to_node"], s["length"], s["slope"]])


def dry_bases_1d(train, out):
    """1D nodes sit up to 0.8 ft below their listed invert; use the lowest simulated level.

    shortcut: the minimum spans every labelled event (not only the train split), a static
    datum constant; recompute from train events only if that leakage matters.
    """
    low = {}
    for events in train.glob("event_*/1d_nodes_dynamic_all.csv"):
        for r in csv.DictReader(events.open(newline="")):
            low[r["node_idx"]] = min(low.get(r["node_idx"], 1e30), float(r["water_level"]))
    with (train / "1d_nodes_static.csv").open(newline="") as src:
        rows = list(csv.DictReader(src))
    for r in rows:
        r["base_ft"] = min(float(r["invert_elevation"]), low[r["node_idx"]])
        r["threshold_ft"] = float(r["surface_elevation"]) - r["base_ft"]
    widest = max(r["threshold_ft"] for r in rows)
    for r in rows:  # surface below invert (outfall-like): cannot flood, so give it the largest threshold
        if r["threshold_ft"] <= 0:
            print(f"{out.name}: node {r['node_idx']} has rim <= base; threshold set to {widest:.2f} ft")
            r["threshold_ft"] = widest
    with out.open("w", newline="") as dst:
        writer = csv.DictWriter(dst, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def exchange_tables(train, events, out, model):
    """1D inlet_flow -> flow on the surface_to_drain connection edge; positive means 2D -> 1D.

    Sign per the Kaggle data page. Only `down_` edges carry it: writing the negated value on
    `up_` as well would duplicate one physical flux as two targets.
    """
    with (train / "1d2d_connections.csv").open(newline="") as h:
        rows = list(csv.DictReader(h))
    link = {r["node_1d"]: r["connection_idx"] for r in rows}
    if len(link) != len(rows):
        raise ValueError(f"{model}: a 1D node has several 1D-2D links, so inlet_flow is ambiguous")
    positive = negative = 0
    for n in events:
        src = train / f"event_{n}" / "1d_nodes_dynamic_all.csv"
        with src.open(newline="") as h, (out / f"{model}_exchange_{n}.csv").open("w", newline="") as o:
            writer = csv.writer(o)
            writer.writerow(["connection_idx", "timestep", "flow"])
            for r in csv.DictReader(h):
                if r["node_idx"] in link:
                    writer.writerow([link[r["node_idx"]], r["timestep"], r["inlet_flow"]])
                    value = float(r["inlet_flow"] or 0)
                    positive, negative = positive + (value > 0), negative + (value < 0)
    print(f"{model}: inlet_flow positive {positive}, negative {negative} (positive = 2D to 1D)")


def storm_splits(release):
    ids = sorted({int(p.name.split("_")[1]) for p in release.glob("Model_*/train/event_*")})
    random.Random(0).shuffle(ids)
    cut_train, cut_val = round(0.6 * len(ids)), round(0.8 * len(ids))
    return {i: "train" if k < cut_train else "val" if k < cut_val else "test"
            for k, i in enumerate(ids)}  # fmt: skip


def mapping(release, model, out, base, splits, max_events):
    rel = lambda p: Path(os.path.relpath(p, base)).as_posix()  # noqa: E731
    train = release / model / "train"
    join_edges(train / "1d_edge_index.csv", train / "1d_edges_static.csv", out / f"{model}_1d_edges.csv")
    join_edges(train / "2d_edge_index.csv", train / "2d_edges_static.csv", out / f"{model}_2d_edges.csv")
    dry_bases_1d(train, out / f"{model}_1d_nodes.csv")
    e1, e2 = rel(out / f"{model}_1d_edges.csv"), rel(out / f"{model}_2d_edges.csv")
    drain = {"source_prefix": "drain_", "target_prefix": "drain_", "file": e1, "id": "edge_idx"}
    pipe = {"length_m": "length"}
    events = []
    ids = sorted(int(p.name.split("_")[1]) for p in train.glob("event_*"))[:max_events]
    exchange_tables(train, ids, out, model)
    for n in ids:
        d = train / f"event_{n}"
        start = next(csv.DictReader((d / "timesteps.csv").open()))["timestamp"].replace(" ", "T")
        dyn = {"time": "timestep", "minutes_per_time_unit": 5, "depth_mode": "elevation",
               "depth_factor": FT, "id": "node_idx"}  # fmt: skip
        flow_spec = {"id": "edge_idx", "time": "timestep", "minutes_per_time_unit": 5, "flow": "flow",
                     "flow_factor": CFS, "velocity": "velocity", "velocity_factor": FT}  # fmt: skip
        events.append({
            "id": f"{model}_event_{n}", "family": f"storm_{n}", "start": start, "split": splits[n],
            "nodes": [
                {**dyn, "file": rel(d / "1d_nodes_dynamic_all.csv"), "prefix": "drain_", "depth": "water_level"},
                {**dyn, "file": rel(d / "2d_nodes_dynamic_all.csv"), "prefix": "surface_", "depth": "water_level",
                 "rain": "rainfall", "rain_factor": RAIN, "allow_missing_base": True,
                 "depth_tolerance_m": 1e-4, "volume": "water_volume", "volume_factor": FT3},
            ],
            "edges": [
                {**flow_spec, "file": rel(d / "1d_edges_dynamic_all.csv"), "prefix": "pipe_"},
                {**flow_spec, "file": rel(d / "2d_edges_dynamic_all.csv"), "prefix": "surface_edge_"},
                {"file": rel(out / f"{model}_exchange_{n}.csv"), "id": "connection_idx", "prefix": "down_",
                 "time": "timestep", "minutes_per_time_unit": 5, "flow": "flow", "flow_factor": CFS},
            ],
        })  # fmt: skip
    return {
        "root": os.path.relpath(base, out).replace("\\", "/"),
        "network_id": f"urbanfloodbench_{model.lower()}",
        "source": "https://www.kaggle.com/competitions/urban-flood-modelling/data (full release, Drive link)",
        "version": "Dataset_Rerelease, obtained 2026-11-12",
        "license": "CC BY-NC-ND 4.0 stated for the Kaggle sample; full-release license unverified",
        "vertical_reference": "water_level is absolute elevation in ft; depth = water_level - base. "
        "1D base = min(invert_elevation, lowest simulated level of the node over all labelled events) "
        "because some 1D levels sit below the listed invert; 1D threshold = surface_elevation - base "
        "(a node whose surface is below its invert gets the network's largest threshold); 2D base = min_elevation (12 zero-area "
        "Model_1 cells lack it and keep NaN depth; float32 noise under 1e-4 m clipped to 0). "
        "Units assumed ft for both models",
        "nodes": [
            {"file": rel(out / f"{model}_1d_nodes.csv"), "id": "node_idx", "type": 0, "prefix": "drain_",
             "base_elevation": "base_ft", "threshold": "threshold_ft", "length_factor": FT,
             "static": {"elevation_m": "invert_elevation", "area_m2": "base_area"},
             "factors": {"elevation_m": FT, "area_m2": FT2}},
            {"file": rel(train / "2d_nodes_static.csv"), "id": "node_idx", "type": 1, "prefix": "surface_",
             "base_elevation": "min_elevation", "length_factor": FT,
             "static": {"elevation_m": "elevation", "area_m2": "area"},
             "factors": {"elevation_m": FT, "area_m2": FT2}},
        ],
        "edges": [
            {**drain, "prefix": "pipe_", "source": "from_node", "target": "to_node", "relation": "drain",
             "attributes": {**pipe, "slope": "slope"}, "factors": {"length_m": FT}},
            {**drain, "prefix": "reverse_", "source": "to_node", "target": "from_node",
             "relation": "drain_reverse", "attributes": pipe, "factors": {"length_m": FT}},
            {"file": e2, "id": "edge_idx", "prefix": "surface_edge_", "source": "from_node", "target": "to_node",
             "source_prefix": "surface_", "target_prefix": "surface_", "relation": "surface",
             "attributes": {**pipe, "slope": "slope"}, "factors": {"length_m": FT}},
            {"file": rel(train / "1d2d_connections.csv"), "id": "connection_idx", "prefix": "up_",
             "source": "node_1d", "target": "node_2d", "source_prefix": "drain_", "target_prefix": "surface_",
             "relation": "drain_to_surface"},
            {"file": rel(train / "1d2d_connections.csv"), "id": "connection_idx", "prefix": "down_",
             "source": "node_2d", "target": "node_1d", "source_prefix": "surface_", "target_prefix": "drain_",
             "relation": "surface_to_drain"},
        ],
        "events": events,
    }  # fmt: skip


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("release", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--max-events", type=int, default=None)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    base = Path(os.path.commonpath([args.release.resolve(), args.out.resolve()]))
    splits = storm_splits(args.release)
    for model in sorted(p.name for p in args.release.glob("Model_*")):
        spec = mapping(args.release.resolve(), model, args.out.resolve(), base, splits, args.max_events)
        path = args.out / f"mapping_{model}.json"
        path.write_text(json.dumps(spec, indent=1), encoding="utf-8")
        print(path, len(spec["events"]), "events")
