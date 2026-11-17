"""Export one forecast snapshot as WGS84 points for CARTO using explicit source coordinates."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from pyproj import CRS, Transformer


def export_snapshot(
    predictions: Path,
    positions: Path,
    source_crs: str,
    output: Path,
    *,
    horizon_minutes: float,
    step_minutes: float,
    record: int = 0,
    node_prefix: str = "surface_",
) -> dict:
    """Join node IDs and transform source x/y to longitude/latitude, preserving target masks.

    Inputs are saved experiment predictions and UrbanFloodBench static node CSV columns
    node_idx, position_x and position_y. Depths stay in canonical meters. Geometry represents
    node locations, with no inference of flooded cell area.
    """
    if (
        not np.isfinite([horizon_minutes, step_minutes]).all()
        or min(horizon_minutes, step_minutes) <= 0
    ):
        raise ValueError("horizon_minutes and step_minutes must be finite and positive")
    ratio = horizon_minutes / step_minutes
    if not np.isclose(ratio, round(ratio)):
        raise ValueError("horizon must align with the native timestep")
    step = round(ratio)
    report = json.loads((predictions.parent / "report.json").read_text(encoding="utf-8"))
    index = json.loads((predictions.parent / "predictions.json").read_text(encoding="utf-8"))
    entries = [entry for entry in index if entry["file"] == predictions.name]
    if len(entries) != 1 or not isinstance(report.get("synthetic"), bool):
        raise ValueError(
            "predictions require unique event metadata and an explicit synthetic label"
        )
    event = entries[0]
    provenance = json.loads(
        (predictions.parent.parent / "provenance.json").read_text(encoding="utf-8")
    )
    with np.load(predictions, allow_pickle=False) as saved:
        arrays = {
            key: saved[key]
            for key in ("depth", "truth", "prob", "mask", "node_ids", "issue_index", "steps")
        }
    depth, truth, probability, mask = (arrays[k] for k in ("depth", "truth", "prob", "mask"))
    if depth.ndim != 3 or any(a.shape != depth.shape for a in (truth, probability, mask)):
        raise ValueError("depth, truth, prob and mask must share shape [records, steps, nodes]")
    if mask.dtype.kind != "b":
        raise ValueError("target mask must be boolean")
    node_ids = arrays["node_ids"].astype(str)
    horizons = np.asarray(sorted(set(provenance["config"]["horizons_minutes"])), dtype=float)
    steps = arrays["steps"]
    if horizons.shape != steps.shape or not horizons.size or np.any(steps <= 0):
        raise ValueError("saved steps must align with configured horizons")
    native_step = horizons[0] / steps[0]
    if not np.allclose(horizons, steps * native_step) or not np.isclose(step_minutes, native_step):
        raise ValueError("step_minutes must match the native timestep recorded in provenance")
    if node_ids.shape != (depth.shape[2],) or len(set(node_ids)) != len(node_ids):
        raise ValueError("predictions require unique node IDs aligned with the node axis")
    if arrays["issue_index"].shape != (depth.shape[0],):
        raise ValueError("issue_index must identify every prediction record")
    if not 0 <= record < depth.shape[0] or not 1 <= step <= depth.shape[1]:
        raise ValueError("record or forecast step is outside the saved predictions")
    if step not in arrays["steps"]:
        raise ValueError("horizon was not selected for this experiment")

    coordinates = {}
    with positions.open(newline="", encoding="utf-8-sig") as handle:
        rows = csv.DictReader(handle)
        if not {"node_idx", "position_x", "position_y"} <= set(rows.fieldnames or []):
            raise ValueError("positions require node_idx, position_x and position_y columns")
        for row in rows:
            key = node_prefix + row["node_idx"]
            if key in coordinates:
                raise ValueError(f"duplicate coordinate ID: {key}")
            coordinates[key] = (float(row["position_x"]), float(row["position_y"]))
    selected = [i for i, node in enumerate(node_ids) if node.startswith(node_prefix)]
    if not selected or any(node_ids[i] not in coordinates for i in selected):
        raise ValueError("coordinates must cover every prediction node with the chosen prefix")
    transformer = Transformer.from_crs(CRS.from_user_input(source_crs), "EPSG:4326", always_xy=True)
    dataset = provenance["dataset"]
    sources = [
        source
        for source in dataset.get("component_sources", [])
        if any(network["id"] == event["network"] for network in source.get("networks", []))
    ]
    reference = sources[0] if len(sources) == 1 else dataset
    features = []
    for i in selected:
        longitude, latitude = transformer.transform(*coordinates[node_ids[i]], errcheck=True)
        if not np.isfinite([longitude, latitude]).all() or not (
            -180 <= longitude <= 180 and -90 <= latitude <= 90
        ):
            raise ValueError(f"invalid transformed coordinates for {node_ids[i]}")
        predicted = float(depth[record, step - 1, i])
        observed = bool(mask[record, step - 1, i])
        actual = float(truth[record, step - 1, i]) if observed else None
        score = float(probability[record, step - 1, i])
        if not np.isfinite(predicted) or (observed and not np.isfinite(actual)):
            raise ValueError("selected depths must be finite where observed")
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [longitude, latitude]},
                "properties": {
                    "node_id": str(node_ids[i]),
                    "network": event["network"],
                    "event": event["event"],
                    "synthetic_fixture": report["synthetic"],
                    "issue_index": int(arrays["issue_index"][record]),
                    "horizon_minutes": horizon_minutes,
                    "depth_pred_m": predicted,
                    "depth_true_m": actual,
                    "error_m": predicted - actual if observed else None,
                    "p_flood": score if np.isfinite(score) else None,
                    "target_observed": observed,
                },
            }
        )
    result = {
        "type": "FeatureCollection",
        "metadata": {
            "model": report["model"],
            "seed": report["seed"],
            "source_file": predictions.name,
            "depth_units": "m",
            "source_crs": transformer.source_crs.to_string(),
            "geometry_role": "node_location",
            "vertical_reference": reference["vertical_reference"],
        },
        "features": features,
    }
    encoded = json.dumps(result, allow_nan=False, ensure_ascii=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(encoded)
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--positions", type=Path, required=True)
    parser.add_argument(
        "--source-crs", required=True, help="EPSG identifier or path to a .prj file"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--horizon-minutes", type=float, required=True)
    parser.add_argument("--step-minutes", type=float, required=True)
    parser.add_argument("--record", type=int, default=0)
    parser.add_argument("--node-prefix", default="surface_")
    args = parser.parse_args(argv)
    options = vars(args)
    crs_path = Path(args.source_crs)
    if crs_path.is_file():
        options["source_crs"] = crs_path.read_text(encoding="utf-8")
    export_snapshot(**options)


if __name__ == "__main__":
    main()
