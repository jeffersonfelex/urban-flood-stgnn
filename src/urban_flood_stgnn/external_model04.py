"""Audit and compact Model 04 node CSVs without modifying source data.

SI elevations and 300-second cadence are required by the upstream Model 04 config.
Rainfall is retained in native units only for shape comparisons, never as a predictor.
No reference elevation is estimated from dynamic targets.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def grid(path: Path, ids: np.ndarray, steps: int, columns: tuple[str, ...]) -> np.ndarray:
    """Read a complete time-major grid [time, node, requested column]."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f))
    indices = [header.index(n) for n in ("timestep", "node_idx", *columns)]
    a = np.loadtxt(path, delimiter=",", skiprows=1, usecols=indices, ndmin=2)
    if a.shape != (steps * len(ids), len(indices)):
        raise ValueError(f"incomplete grid: {path}")
    a = a.reshape(steps, len(ids), len(indices))
    if not np.array_equal(a[:, :, 0], np.broadcast_to(np.arange(steps)[:, None], a.shape[:2])):
        raise ValueError(f"duplicate or unordered timesteps: {path}")
    if not np.array_equal(a[:, :, 1], np.broadcast_to(ids, a.shape[:2])):
        raise ValueError(f"duplicate, missing or unordered nodes: {path}")
    if np.isinf(a[:, :, 2:]).any():
        raise ValueError(f"infinite observations: {path}")
    return a[:, :, 2:]


def depth(level: np.ndarray, base: np.ndarray) -> tuple[np.ndarray, dict]:
    """Static-reference depth in metres; preserve missing and invalid negative targets."""
    value = level - base[None]
    finite = np.isfinite(value)
    negative = finite & (value < -1e-4)
    stats = dict(
        count=int(value.size),
        missing=int((~finite).sum()),
        below_static_base=int(negative.sum()),
        minimum_m=float(value[finite].min()) if finite.any() else None,
    )
    value[negative] = np.nan
    return np.where(np.isfinite(value), np.maximum(value, 0), np.nan).astype("float32"), stats


def static(path: Path) -> dict[str, np.ndarray]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    result = {k: np.array([float(r[k]) if r[k].strip() else np.nan for r in rows]) for k in rows[0]}
    ids = result["node_idx"]
    if (
        not np.isfinite(ids).all()
        or len(set(ids)) != len(ids)
        or not (ids == ids.astype(int)).all()
    ):
        raise ValueError("invalid static node IDs")
    return result


def verify_surface_cache(path: Path, folder: Path, surface: dict) -> None:
    """Independently replay the surface conversion before binding an existing cache."""
    mask = (surface["area"] > 0) & np.isfinite(surface["min_elevation"])
    with np.load(path, allow_pickle=False) as cached:
        steps = len(cached["minutes"])
        values = grid(
            folder / "2d_nodes_dynamic_all.csv",
            surface["node_idx"],
            steps,
            ("water_level", "rainfall"),
        )
        expected, stats = depth(values[:, :, 0], surface["min_elevation"])
        if stats["below_static_base"]:
            raise ValueError("surface reference conflict")
        pairs = {
            "surface": expected[:, mask],
            "surface_node_ids": surface["node_idx"][mask].astype(int),
            "surface_base_m": surface["min_elevation"][mask],
            "surface_area_m2": surface["area"][mask],
            "rain_native": values[:, mask, 1][:, 0],
            "minutes": np.arange(steps) * 5,
        }
        for key, value in pairs.items():
            if not np.array_equal(cached[key], value, equal_nan=True):
                raise ValueError(f"cache/raw mismatch: {path.name} {key}")


def bind_cache(raw: Path, cache: Path) -> None:
    """Add an exclusive audit supplement after full raw-hash and conversion replay."""
    binding = cache / "cache_binding.json"
    if binding.exists():
        raise FileExistsError(binding)
    audit = json.loads((cache / "audit.json").read_text())
    if audit["status"] != "completed":
        raise ValueError("audit not completed")
    inventory = json.loads((cache / "source_checksums.json").read_text())
    for name, entry in inventory.items():
        path = raw / name
        if path.stat().st_size != entry["size"] or digest(path) != entry["sha256"]:
            raise ValueError("raw data changed after audit")
    surface = static(raw / "Model_04_Part_1/StaticFiles/2d_nodes_static.csv")
    hashes = {}
    for e in audit["events"]:
        number = e["event"]
        paths = list(raw.glob(f"Model_04_Part_*/DynamicFiles*/event_{number}"))
        if len(paths) != 1:
            raise ValueError("ambiguous event")
        path = cache / f"event_{number:03d}.npz"
        before = digest(path)
        verify_surface_cache(path, paths[0], surface)
        if digest(path) != before:
            raise ValueError("cache changed during verification")
        hashes[path.name] = before
        print(f"bound raw/cache event {number}/85", flush=True)
    report = dict(
        audit_sha256=digest(cache / "audit.json"),
        inventory_sha256=digest(cache / "source_checksums.json"),
        cache_sha256=hashes,
        method="all raw hashes and surface conversions replayed",
        verifier_sha256=digest(Path(__file__)),
    )
    with binding.open("x") as f:
        json.dump(report, f, indent=2)


def run(raw: Path, output: Path) -> None:
    raw, output = raw.resolve(), output.resolve()
    if output.is_relative_to(raw) or "raw" in output.parts:
        raise ValueError("output must be outside raw data")
    if output.exists():
        raise FileExistsError(output)
    s = raw / "Model_04_Part_1/StaticFiles"
    drain, surface = [static(s / f"{k}_nodes_static.csv") for k in ("1d", "2d")]
    if not np.isfinite(drain["invert_elevation"]).all():
        raise ValueError("missing drain static reference for audit")
    surface_mask = (surface["area"] > 0) & np.isfinite(surface["min_elevation"])
    if not surface_mask.any():
        raise ValueError("no surface cells have a usable static reference")
    events = sorted(
        raw.glob("Model_04_Part_*/DynamicFiles*/event_*"), key=lambda p: int(p.name.split("_")[1])
    )
    ids = [int(p.name.split("_")[1]) for p in events]
    if ids != list(range(1, 86)):
        raise ValueError("expected the complete Model 04 cohort, events 1..85")
    required = {
        f"{k}_{kind}_dynamic_all.csv" for k in ("1d", "2d") for kind in ("nodes", "edges")
    } | {"timesteps.csv"}
    for folder in events:
        if {p.name for p in folder.glob("*.csv")} != required:
            raise ValueError(f"incomplete event: {folder}")
    output.mkdir(parents=True)
    inventory = {}
    for path in sorted(raw.rglob("*")):
        if path.is_symlink():
            raise ValueError("raw symlinks are not accepted")
        if path.is_file():
            inventory[path.relative_to(raw).as_posix()] = dict(
                size=path.stat().st_size, sha256=digest(path)
            )
    (output / "source_checksums.json").write_text(json.dumps(inventory, indent=2))
    reports = []
    for number, folder in zip(ids, events, strict=True):
        with (folder / "timesteps.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        times = np.array([r["timestamp"] for r in rows], dtype="datetime64[s]")
        if [int(r["timestep_idx"]) for r in rows] != list(range(len(rows))) or not (
            np.diff(times) == np.timedelta64(300, "s")
        ).all():
            raise ValueError(f"invalid cadence: {folder}")
        levels = grid(
            folder / "1d_nodes_dynamic_all.csv", drain["node_idx"], len(rows), ("water_level",)
        )[:, :, 0]
        _, stats1 = depth(levels, drain["invert_elevation"])
        values = grid(
            folder / "2d_nodes_dynamic_all.csv",
            surface["node_idx"],
            len(rows),
            ("water_level", "rainfall"),
        )
        d2, stats2 = depth(values[:, :, 0], surface["min_elevation"])
        if stats2["below_static_base"]:
            raise ValueError("surface reference conflict; group blocked before scoring")
        rain = values[:, surface_mask, 1]
        uniform = bool(
            np.isfinite(rain).all() and np.allclose(rain, rain[:, :1], atol=1e-9, rtol=0)
        )
        if not uniform:
            raise ValueError("forcing fingerprint needs a spatial-rainfall audit")
        np.savez_compressed(
            output / f"event_{number:03d}.npz",
            surface=d2[:, surface_mask],
            surface_node_ids=surface["node_idx"][surface_mask].astype(int),
            surface_base_m=surface["min_elevation"][surface_mask],
            surface_area_m2=surface["area"][surface_mask],
            rain_native=rain[:, 0],
            minutes=np.arange(len(rows)) * 5,
        )
        reports.append(
            dict(
                event=number,
                steps=len(rows),
                drain=stats1,
                surface=stats2,
                rainfall_spatially_uniform=uniform,
            )
        )
        (output / "audit_progress.json").write_text(json.dumps(reports, indent=2))
        print(
            f"audited event {number}/85; steps={len(rows)}; "
            f"negatives 1D={stats1['below_static_base']} 2D={stats2['below_static_base']}",
            flush=True,
        )
    (output / "audit.json").write_text(
        json.dumps(
            dict(
                status="completed",
                product="compact audit/baseline cache, not canonical graph dataset",
                events=reports,
                source=str(raw),
                accepted_scope="surface only; drain depth datum is not verified",
                drain_depth_accepted=False,
                surface_excluded_ids=surface["node_idx"][~surface_mask].astype(int).tolist(),
                depth_unit="m",
                step_minutes=5,
                source_hash_comparison="no published checksums available",
                surface_reference="water_level - static min_elevation",
                drain_reference="water_level - static invert_elevation; datum review pending",
                flow_and_mass_balance="not assessed; no volume/lateral inflow in node CSVs",
                family_independence="pending forcing comparison; generation metadata unavailable",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.raw, args.output)
