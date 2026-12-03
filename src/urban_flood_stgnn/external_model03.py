"""Audit and compact Model 03 node CSVs read directly from the published ZIP archives.

The upstream ``config_1d2d_model3.yaml`` declares ``source_units: US`` and a 300-second
step: levels and static elevations are feet, areas square feet. They are converted once
here (1 ft = 0.3048 m). Rainfall stays native and only feeds storm-shape comparisons,
never a predictor. No reference elevation is estimated from dynamic targets.

Archive eligibility depends on integrity alone and is fixed before any forecast is
scored: the expected cohort (readable events and the one unreadable archive found by
the 02/12/2026 ``testzip``) is pinned, and any difference stops the audit before output.
Archives are never extracted or modified.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np

from urban_flood_stgnn.external_baselines import rain_shape
from urban_flood_stgnn.external_model04 import depth, digest

FOOT_M = 0.3048
STATIC_ZIP = "Model_03_Part_1/StaticFiles.zip"
OTHER_ZIPS = {STATIC_ZIP, "Model_03_Part_1/ShapeFiles.zip"}
DYNAMIC = re.compile(r"^Model_03_Part_\d+/DynamicFiles[^/]*\.zip$")
REQUIRED = {f"{k}_{kind}_dynamic_all.csv" for k in ("1d", "2d") for kind in ("nodes", "edges")} | {
    "timesteps.csv"
}
EVENT = re.compile(r"(?:^|/)event_(\d+)/([^/]+)$")
# Pinned on 02/12/2026 from testzip, before any Model 03 forecast was scored.
EXPECTED_UNAVAILABLE = {"Model_03_Part_7/DynamicFiles61-70.zip": 2_600_730_624}
EXPECTED_ABSENT = (8, 11, 12, 47, 52, 55, 58, 60, 64, 90)
EXPECTED_LARGEST = 97


def static_member(archive: zipfile.ZipFile, name: str) -> dict[str, np.ndarray]:
    """Static node table in native units; blank values stay missing."""
    with archive.open(name) as f:
        rows = list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig", newline="")))
    result = {k: np.array([float(r[k]) if r[k].strip() else np.nan for r in rows]) for k in rows[0]}
    ids = result["node_idx"]
    if (
        not np.isfinite(ids).all()
        or len(set(ids)) != len(ids)
        or not (ids == ids.astype(int)).all()
    ):
        raise ValueError(f"invalid static node IDs: {name}")
    return result


def checked_grid(a: np.ndarray, ids: np.ndarray, steps: int, label: str) -> np.ndarray:
    """Validate a complete time-major table and return [time, node, value column]."""
    if a.shape[0] != steps * len(ids):
        raise ValueError(f"incomplete grid: {label}")
    a = a.reshape(steps, len(ids), a.shape[1])
    if not np.array_equal(a[:, :, 0], np.broadcast_to(np.arange(steps)[:, None], a.shape[:2])):
        raise ValueError(f"duplicate or unordered timesteps: {label}")
    if not np.array_equal(a[:, :, 1], np.broadcast_to(ids, a.shape[:2])):
        raise ValueError(f"duplicate, missing or unordered nodes: {label}")
    if np.isinf(a[:, :, 2:]).any():
        raise ValueError(f"infinite observations: {label}")
    return a[:, :, 2:]


def member_grid(
    archive: zipfile.ZipFile, name: str, ids: np.ndarray, steps: int, columns: tuple[str, ...]
) -> np.ndarray:
    """Read a node CSV inside a ZIP; reading to the end also checks the member CRC."""
    with archive.open(name) as f:
        text = io.TextIOWrapper(f, encoding="utf-8-sig", newline="")
        header = next(csv.reader(text))
        indices = [header.index(n) for n in ("timestep", "node_idx", *columns)]
        a = np.loadtxt(text, delimiter=",", usecols=indices, ndmin=2)
    return checked_grid(a, ids, steps, name)


def model03_files(raw: Path) -> list[Path]:
    """Every file under the Model 03 folders; unexpected ZIPs are refused."""
    files = []
    for path in sorted(raw.glob("Model_03_Part_*/**/*")):
        if path.is_symlink():
            raise ValueError("raw symlinks are not accepted")
        if not path.is_file():
            continue
        name = path.relative_to(raw).as_posix()
        if path.suffix.lower() == ".zip" and name not in OTHER_ZIPS and not DYNAMIC.match(name):
            raise ValueError(f"unexpected archive: {name}")
        files.append(path)
    return files


def archive_events(raw: Path, test: bool = True) -> tuple[dict[int, tuple[Path, str]], list[dict]]:
    """Map event IDs to (archive, member prefix); list archives that fail to open or CRC."""
    events, unavailable = {}, []
    dynamic = [p for p in model03_files(raw) if DYNAMIC.match(p.relative_to(raw).as_posix())]
    for path in dynamic:
        name = path.relative_to(raw).as_posix()
        try:
            with zipfile.ZipFile(path) as z:
                names = z.namelist()
                bad = z.testzip() if test else None
        except zipfile.BadZipFile as error:
            bad = f"{type(error).__name__}: {error}"
        if bad is not None:
            unavailable.append(dict(archive=name, size=path.stat().st_size, error=str(bad)))
            continue
        found: dict[int, tuple[str, set[str]]] = {}
        for member in names:
            match = EVENT.search(member)
            if member.startswith("__MACOSX") or not match or not member.endswith(".csv"):
                continue
            prefix = member[: -len(match[2])]
            number = int(match[1])
            if number in found and found[number][0] != prefix:
                raise ValueError(f"event {number} has two folders in {name}")
            found.setdefault(number, (prefix, set()))[1].add(match[2])
        for number, (prefix, files) in found.items():
            if number in events:
                raise ValueError(f"event {number} appears in two archives")
            if files != REQUIRED:
                raise ValueError(f"incomplete event {number} in {name}")
            events[number] = (path, prefix)
    return dict(sorted(events.items())), unavailable


def check_cohort(
    events: dict,
    unavailable: list[dict],
    expected_unavailable: dict[str, int],
    expected_absent: tuple[int, ...],
    expected_largest: int,
) -> None:
    """Refuse any cohort other than the one pinned before scoring."""
    if {u["archive"]: u["size"] for u in unavailable} != expected_unavailable:
        raise ValueError(f"unavailable archives differ from the pinned cohort: {unavailable}")
    absent = tuple(i for i in range(1, expected_largest + 1) if i not in events)
    if max(events) != expected_largest or absent != tuple(expected_absent):
        raise ValueError(f"readable events differ from the pinned cohort; absent={absent}")


def convert(
    archive: zipfile.ZipFile, prefix: str, drain: dict, surface: dict, mask: np.ndarray
) -> tuple[dict[str, np.ndarray], dict]:
    """Convert one event to metres. Arrays are [time, accepted surface cell].

    Stops on a surface reference conflict or non-uniform rainfall, as for Model 04.
    """
    with archive.open(prefix + "timesteps.csv") as f:
        rows = list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig", newline="")))
    steps = len(rows)
    times = np.array([r["timestamp"] for r in rows], dtype="datetime64[s]")
    if [int(r["timestep_idx"]) for r in rows] != list(range(steps)) or not (
        np.diff(times) == np.timedelta64(300, "s")
    ).all():
        raise ValueError(f"invalid cadence: {prefix}")
    levels = member_grid(
        archive, prefix + "1d_nodes_dynamic_all.csv", drain["node_idx"], steps, ("water_level",)
    )[:, :, 0]
    _, drain_stats = depth(levels * FOOT_M, drain["invert_elevation"] * FOOT_M)
    values = member_grid(
        archive,
        prefix + "2d_nodes_dynamic_all.csv",
        surface["node_idx"],
        steps,
        ("water_level", "rainfall"),
    )
    d2, surface_stats = depth(values[:, :, 0] * FOOT_M, surface["min_elevation"] * FOOT_M)
    if surface_stats["below_static_base"]:
        raise ValueError(f"surface reference conflict; group blocked before scoring: {prefix}")
    rain = values[:, mask, 1]
    if not (np.isfinite(rain).all() and np.allclose(rain, rain[:, :1], atol=1e-9, rtol=0)):
        raise ValueError(f"forcing fingerprint needs a spatial-rainfall audit: {prefix}")
    arrays = dict(
        surface=d2[:, mask],
        surface_node_ids=surface["node_idx"][mask].astype(int),
        surface_base_m=surface["min_elevation"][mask] * FOOT_M,
        surface_area_m2=surface["area"][mask] * FOOT_M**2,
        rain_native=rain[:, 0],
        minutes=np.arange(steps) * 5,
    )
    report = dict(
        steps=steps,
        start=rows[0]["timestamp"],
        drain=drain_stats,
        surface=surface_stats,
        rainfall_spatially_uniform=True,
    )
    return arrays, report


def load_static(raw: Path) -> tuple[dict, dict, np.ndarray]:
    with zipfile.ZipFile(raw / STATIC_ZIP) as z:
        drain, surface = (
            static_member(z, f"StaticFiles/{k}_nodes_static.csv") for k in ("1d", "2d")
        )
    mask = (surface["area"] > 0) & np.isfinite(surface["min_elevation"])
    return drain, surface, mask


def run(
    raw: Path,
    output: Path,
    expected_unavailable: dict[str, int] = EXPECTED_UNAVAILABLE,
    expected_absent: tuple[int, ...] = EXPECTED_ABSENT,
    expected_largest: int = EXPECTED_LARGEST,
) -> None:
    raw, output = raw.resolve(), output.resolve()
    if output.is_relative_to(raw) or "raw" in output.parts:
        raise ValueError("output must be outside raw data")
    if output.exists():
        raise FileExistsError(output)
    drain, surface, mask = load_static(raw)
    if not np.isfinite(drain["invert_elevation"]).all():
        raise ValueError("missing drain static reference for audit")
    if not mask.any():
        raise ValueError("no surface cells have a usable static reference")
    events, unavailable = archive_events(raw)
    if not events:
        raise ValueError("no readable Model 03 events")
    check_cohort(events, unavailable, expected_unavailable, expected_absent, expected_largest)
    output.mkdir(parents=True)
    inventory = {
        p.relative_to(raw).as_posix(): dict(size=p.stat().st_size, sha256=digest(p))
        for p in model03_files(raw)
    }
    (output / "source_checksums.json").write_text(json.dumps(inventory, indent=2))
    print(f"hashed {len(inventory)} files", flush=True)
    reports, shapes, dry = [], {}, []
    for number, (path, prefix) in events.items():
        with zipfile.ZipFile(path) as z:
            arrays, report = convert(z, prefix, drain, surface, mask)
        np.savez_compressed(output / f"event_{number:03d}.npz", **arrays)
        shape = rain_shape(arrays["rain_native"])
        if shape:
            shapes.setdefault(shape, []).append(number)
        else:
            dry.append(number)
        reports.append(dict(event=number, archive=path.relative_to(raw).as_posix(), **report))
        (output / "audit_progress.json").write_text(json.dumps(reports, indent=2))
        print(
            f"audited event {number} ({len(reports)}/{len(events)}); steps={report['steps']}; "
            f"negatives 1D={report['drain']['below_static_base']} 2D=0",
            flush=True,
        )
    (output / "audit.json").write_text(
        json.dumps(
            dict(
                status="completed",
                product="compact Model 03 audit/baseline cache, not canonical graph dataset",
                events=reports,
                source=str(raw),
                unavailable_archives=unavailable,
                absent_event_ids=list(expected_absent),
                eligibility="every event in an archive passing testzip; pinned before scoring",
                accepted_scope="surface only; drain depth datum is not verified",
                drain_depth_accepted=False,
                surface_excluded_ids=surface["node_idx"][~mask].astype(int).tolist(),
                source_units="US feet (config_1d2d_model3.yaml); converted x 0.3048",
                vertical_reference=(
                    "surface: static min_elevation, same feet datum as water_level; "
                    "drain: invert_elevation, datum unverified"
                ),
                depth_unit="m",
                step_minutes=5,
                source_hash_comparison="no published checksums available",
                surface_reference="(water_level - static min_elevation) x 0.3048",
                drain_reference="(water_level - static invert_elevation) x 0.3048; datum pending",
                flow_and_mass_balance="not assessed; no volume/lateral inflow in node CSVs",
                rainfall_spatially_uniform=True,
                dry_events=dry,
                repeated_forcing_shapes=[v for v in shapes.values() if len(v) > 1],
                family_independence="pending forcing comparison; generation metadata unavailable",
                npz_note="savez_compressed stores timestamps; binding compares arrays",
            ),
            indent=2,
        )
    )


def bind_cache(raw: Path, cache: Path) -> None:
    """Add an exclusive supplement after a full raw-hash check and conversion replay."""
    binding = cache / "cache_binding.json"
    if binding.exists():
        raise FileExistsError(binding)
    audit = json.loads((cache / "audit.json").read_text())
    if audit["status"] != "completed":
        raise ValueError("audit not completed")
    inventory = json.loads((cache / "source_checksums.json").read_text())
    if {p.relative_to(raw).as_posix() for p in model03_files(raw)} != set(inventory):
        raise ValueError("raw file set changed after audit")
    for name, entry in inventory.items():
        path = raw / name
        if path.stat().st_size != entry["size"] or digest(path) != entry["sha256"]:
            raise ValueError("raw data changed after audit")
    drain, surface, mask = load_static(raw)
    # Hashes are unchanged, so archive integrity is already known; skip a second testzip.
    events, _ = archive_events(raw, test=False)
    if list(events) != [e["event"] for e in audit["events"]]:
        raise ValueError("readable cohort differs from audit")
    hashes = {}
    for number, (path, prefix) in events.items():
        target = cache / f"event_{number:03d}.npz"
        before = digest(target)
        with zipfile.ZipFile(path) as z:
            expected, _ = convert(z, prefix, drain, surface, mask)
        with np.load(target, allow_pickle=False) as cached:
            if set(cached.files) != set(expected):
                raise ValueError(f"cache/raw keys differ: {target.name}")
            for key, value in expected.items():
                if not np.array_equal(cached[key], value, equal_nan=True):
                    raise ValueError(f"cache/raw mismatch: {target.name} {key}")
        if digest(target) != before:
            raise ValueError("cache changed during verification")
        hashes[target.name] = before
        print(f"bound raw/cache event {number} ({len(hashes)}/{len(events)})", flush=True)
    report = dict(
        audit_sha256=digest(cache / "audit.json"),
        inventory_sha256=digest(cache / "source_checksums.json"),
        cache_sha256=hashes,
        method="all Model 03 file hashes and surface conversions replayed",
        verifier_sha256=digest(Path(__file__)),
    )
    with binding.open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "bind"))
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (run if args.command == "audit" else bind_cache)(args.raw, args.output)
