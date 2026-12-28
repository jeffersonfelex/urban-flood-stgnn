"""Measured sewer and stream levels of four cities, on one causal 15-minute grid.

    python scripts/convert_measured_levels.py CITY SOURCE_FOLDER OUTPUT.npz [START STOP]

CITY is blue_heart, bellinge, uwo or lombardia. START and STOP are dates that replace the period
of bellinge or lombardia. Every output has the same arrays
(T steps, G level gauges, P rain gauges):

- seconds [T]          end of the step, seconds since 1970 in UTC
- level_mm [T, G]      last reading in (end - 15 min, end]; NaN without one
- suspect [T, G]       the source doubts that reading: it may be an input, never a target
- rain_mm [T, P]       total in (end - 15 min, end]; NaN without a record
- gauge, rain_gauge    names; gauge_xy, rain_xy: metres east and north of the mean level gauge
- pipe_m [G, G]        only with a published network: shortest way along the pipes, inf without one

A reading never enters a step that ended before it. Nothing is interpolated or carried forward.
Where the source does not say which end of the interval its rain is labelled with, the later one
is used, so that rain never arrives early.
The zero of each level gauge is arbitrary: only differences within one gauge have a meaning.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

STEP = 900
EARTH_M = 6_371_000.0
DEEPEST_MM = 10_000  # beyond it there are only failures, such as 10.5 to 10.9 m in Blue Heart
PERIOD = {
    "blue_heart": ("2024-07-01", "2026-05-01"),
    "bellinge": ("2015-05-12", "2020-10-12"),  # sensor and pipe changed on 2015-05-11
    "uwo": ("2019-01-01", "2022-01-01"),
    "lombardia": ("2019-01-01", "2025-01-01"),
}


class Grid:
    """Consecutive steps of 15 minutes between two UTC dates."""

    def __init__(self, start: str, stop: str):
        self.start = int(np.datetime64(start, "s").astype(np.int64))
        self.steps = (int(np.datetime64(stop, "s").astype(np.int64)) - self.start) // STEP
        self.dates = (
            start,
            str(np.datetime64(stop, "D") + np.timedelta64(1, "D")),
        )  # a day more: the clocks differ

    def ends(self) -> np.ndarray:
        return self.start + STEP * np.arange(1, self.steps + 1)

    def step(self, seconds: np.ndarray) -> np.ndarray:
        """The first step that ends at or after each instant."""
        return -((self.start - seconds) // STEP) - 1

    def last(self, seconds, value, doubt) -> tuple[np.ndarray, np.ndarray]:
        level = np.full(self.steps, np.nan, np.float32)
        suspect = np.zeros(self.steps, bool)
        order = np.argsort(seconds, kind="stable")
        k, value, doubt = self.step(seconds)[order], value[order], doubt[order]
        keep = (k >= 0) & (k < self.steps) & (np.abs(value) <= DEEPEST_MM)
        level[k[keep]] = value[keep]  # of repeated steps, the last assignment stays
        suspect[k[keep]] = doubt[keep]
        return level, suspect

    def total(self, seconds, value) -> np.ndarray:
        k = self.step(seconds)
        keep = (k >= 0) & (k < self.steps) & np.isfinite(value)
        count = np.bincount(k[keep], minlength=self.steps)
        total = np.bincount(k[keep], value[keep], minlength=self.steps)
        return np.where(count > 0, total, np.nan).astype(np.float32)


def utc(texts) -> np.ndarray:
    """Seconds since 1970 of ISO times; a time without an offset is taken as UTC."""
    seconds = np.array([t[:19] for t in texts], "datetime64[s]").astype(np.int64)
    zone = np.array([t[-6:] if t[-6:-5] in ("+", "-") else "+00:00" for t in texts])
    for z in np.unique(zone):
        seconds[zone == z] -= 60 * (60 * int(z[:3]) + int(z[0] + z[4:]))
    return seconds


def columns(
    path: Path, names=None, since: str = "", until: str = "~", delimiter: str = ","
) -> list[list[str]]:
    """Columns of a text table whose first requested column is a time in [since, until)."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f, delimiter=delimiter)
        header = next(rows)
        pick = [header.index(n) for n in names] if names else range(len(header))
        found = [
            [r[i] for i in pick]
            for r in rows
            if len(r) == len(header) and since <= r[pick[0]] < until
        ]
    return [list(c) for c in zip(*found)] or [[] for _ in pick]


def numbers(texts) -> np.ndarray:
    return np.array([float(t) if t else np.nan for t in texts], float)


def metres(lonlat: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """Local flat projection; good to a few metres over tens of kilometres."""
    degree = np.pi / 180 * EARTH_M
    return (lonlat - centre) * degree * np.array([np.cos(np.radians(centre[1])), 1.0])


# Blue Heart (Eastbourne, United Kingdom) -----------------------------------------------


def blue_heart_gauge(source: Path, grid: Grid, row: dict):
    since = PERIOD["blue_heart"][0]
    texts, value = columns(source / "x" / row["dataPath"], since=since)
    t, value = utc(texts), numbers(value)
    if row["gaugeType"] == "Rain":
        return grid.total(t, value)
    marks, label = columns(source / "x" / row["dataQualityFlagsPath"], since=since)
    if not np.array_equal(utc(marks), t):
        raise ValueError(f"{row['locationName']}: flags and readings have different times")
    # 2B only says "below zero", which means nothing when the zero is arbitrary.
    return grid.last(t, value, ~np.isin(label, ("1", "2B")))


def pipe_ways(ends: np.ndarray, length: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Shortest way along the pipes between the gauges; `at` is their node, -1 off the network."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    size = max(ends.max(), at.max()) + 1
    pair, which = np.unique(np.sort(ends, axis=0), axis=1, return_inverse=True)
    shortest = np.full(pair.shape[1], np.inf)  # a sparse matrix would add up parallel pipes
    np.minimum.at(shortest, which.ravel(), np.maximum(length, 0.1))
    graph = coo_matrix((shortest, pair), shape=(size, size)).tocsr()
    known = np.flatnonzero(at >= 0)
    way = np.full((len(at), len(at)), np.inf, np.float32)
    way[np.ix_(known, known)] = dijkstra(graph, directed=False, indices=at[known])[:, at[known]]
    return way


def blue_heart_network(source: Path, gauges: list[str]) -> np.ndarray:
    """Straight pipes between published manholes; a gauge sits on the manhole in its name."""
    folder = source / "x/2_network_shape_files"
    table = (folder / "nodes/Nodes.dbf").read_bytes()
    count, head, size = struct.unpack("<IHH", table[4:12])
    ids = [table[head + i * size + 1 :][:80].decode("latin1").strip() for i in range(count)]
    shapes = np.frombuffer((folder / "nodes/Nodes.shp").read_bytes()[100:], np.uint8)
    points = shapes.reshape(count, 28)[:, 12:].copy().view("<f8")
    xy, number = metres(points, points.mean(axis=0)), {n: i for i, n in enumerate(ids)}
    links = zip(*columns(folder / "links/links_metadata.csv", ("us_node_id", "ds_node_id")))
    ends = np.array([(number[a], number[b]) for a, b in links if a in number and b in number]).T
    codes = [re.search(r"\(([^)]*)\)\s*$", g) for g in gauges]
    at = np.array([number.get(c.group(1), -1) if c else -1 for c in codes])
    return pipe_ways(ends, np.linalg.norm(xy[ends[0]] - xy[ends[1]], axis=1), at)


def blue_heart(source: Path, grid: Grid) -> dict:
    with (source / "index_telemetry_data.csv").open(encoding="utf-8-sig", newline="") as f:
        index = [r for r in csv.DictReader(f) if r["gaugeType"] in ("Sewer", "Rain")]
    with ProcessPoolExecutor(4) as pool:
        found = list(pool.map(partial(blue_heart_gauge, source, grid), index, chunksize=4))
    place = np.array([[float(r[f"location{k}"]) for k in ("Longitude", "Latitude")] for r in index])
    sewer = np.array([r["gaugeType"] == "Sewer" for r in index])
    levels, names = [f for f, s in zip(found, sewer) if s], [r["locationName"] for r in index]
    gauges, centre = [n for n, s in zip(names, sewer) if s], place[sewer].mean(axis=0)
    return dict(
        level_mm=np.stack([a for a, _ in levels], axis=1),
        suspect=np.stack([b for _, b in levels], axis=1),
        rain_mm=np.stack([f for f, s in zip(found, sewer) if not s], axis=1),
        gauge=gauges,
        rain_gauge=[n for n, s in zip(names, sewer) if not s],
        gauge_xy=metres(place[sewer], centre),
        rain_xy=metres(place[~sewer], centre),
        pipe_m=blue_heart_network(source, gauges),
    )


# Bellinge (Odense, Denmark) ------------------------------------------------------------

BELLINGE = {  # one series per structure, from the files that cover the period
    "G71F04R": ("G71F04R_Level2_System2000p1", "G71F04R_Level2_System2000p2"),
    "G71F05R": ("G71F05R_LevelInlet_System2000p1",),
    "G71F06R": ("G71F06R_LevelInlet_System2000p1",),
    "G71F68Y": ("G71F68Y_LevelPS_System2000p1",),
    "G80F13P": ("G80F13P_LevelPS_System2000p1", "G80F13P_LevelPS_iFixp1"),
}
# UTM 32N, from the [SYMBOLS] section of the published SWMM model.
BELLINGE_RAIN = {"5425": (579858.0, 6134248.0), "5427": (587029.0, 6136264.0)}


def bellinge_file(source: Path, dates: tuple[str, str], name: str):
    """Minute means: the one labelled 10:00 is complete at 10:01. Metres to millimetres."""
    fields = ("time", "raw_value", "value_no_errors", "stamp", "outbound")
    path = source / f"x/2_cleaned_data/2_cleaned_data/{name}_proc_v6.csv"
    t, raw, good, stamp, outside = columns(path, fields, *dates)
    value = 1000 * numbers(raw)  # depth; the source adds another zero to it in each file
    value[(np.array(stamp) == "True") | (np.array(outside) == "True")] = np.nan
    return utc(t) + 60, value, np.array([g == "" for g in good])


def tips(t: np.ndarray, rate: np.ndarray) -> np.ndarray:
    """Millimetres in the minute of each tip; the source spreads 0.2 mm over the wait before it."""
    mm, new = 0.06 * rate, (np.diff(rate) != 0) | (np.diff(t) != 60)
    for run in np.split(np.arange(len(t)), np.flatnonzero(new) + 1):
        total = mm[run].sum()
        count = max(round(total / 0.2), 1)
        if count < len(run):
            mm[run] = 0
            ends = -(-np.arange(1, count + 1) * len(run) // count)  # rounded up: never early
            mm[run[0] + ends - 1] = total / count
    return mm


def bellinge_rain(source: Path, grid: Grid, station: str) -> np.ndarray:
    """Tips per minute as um/s; a minute without a record is dry unless the gauge was down."""
    folder = source / "x/#3a_Raingauges/#3a_Raingauges"
    with (folder / f"{station}_ts.txt").open(encoding="latin1") as f:
        rows = [line.strip().split(";") for line in f if re.match(r"\d{4}-", line)]
    t, value = zip(*rows)
    rain = np.nan_to_num(grid.total(utc(t), tips(utc(t), numbers(value))))
    lists = ("planned_closing_and_not_accepted", "missing")
    down = "\n".join((folder / f"{station}_{x}_data.txt").read_text("latin1") for x in lists)
    for a, b, c, d in re.findall(
        r"(?m)^(\d{8}) (\d\d:\d\d)  (\d{8}) (\d\d:\d\d)(?!.*\bs\s*$)", down
    ):  # mark "s", short and in cold months, has no published meaning: those records stay
        first, last = grid.step(
            utc([f"{x[:4]}-{x[4:6]}-{x[6:]}T{y}:00" for x, y in ((a, b), (c, d))])
        )
        rain[max(first, 0) : max(last + 1, 0)] = np.nan
    return rain


def bellinge(source: Path, grid: Grid) -> dict:
    files = [f for names in BELLINGE.values() for f in names]
    with ProcessPoolExecutor(2) as pool:  # a file takes about 2 GB of memory
        read = dict(zip(files, pool.map(partial(bellinge_file, source, grid.dates), files)))
    levels = [
        grid.last(*(np.concatenate(part) for part in zip(*(read[f] for f in names))))
        for names in BELLINGE.values()
    ]
    with (source / "2 - Sensor data - urban drainage system/2_Coordinates_of_sensors.csv").open(
        encoding="utf-8-sig"
    ) as f:
        places = {
            r[0]: [float(r[1]), float(r[2])] for r in csv.reader(f, delimiter=";") if r[1] != "X"
        }
    gauge_xy = np.array([places[g] for g in BELLINGE])
    rain_xy = np.array(list(BELLINGE_RAIN.values()))
    return dict(
        level_mm=np.stack([a for a, _ in levels], axis=1),
        suspect=np.stack([b for _, b in levels], axis=1),
        rain_mm=np.stack([bellinge_rain(source, grid, s) for s in BELLINGE_RAIN], axis=1),
        gauge=list(BELLINGE),
        rain_gauge=list(BELLINGE_RAIN),
        gauge_xy=gauge_xy - gauge_xy.mean(axis=0),
        rain_xy=rain_xy - gauge_xy.mean(axis=0),
    )


# Milan and its rivers (ARPA Lombardia, Italy) -------------------------------------------


def lombardia_series(source: Path, since: str, kind: str, sensor: str):
    """Taken as standard time, one hour ahead of UTC; levels and rain share the clock."""
    parts = [
        columns(path, ("data", "valore", "stato"), since)
        for path in sorted((source / kind).glob(f"{kind}_{sensor}_*.csv"))
    ]
    t, value, state = (sum(column, []) for column in zip(*parts))
    return utc([x.replace("T", " ") for x in t]) - 3600, numbers(value), np.array(state)


def lombardia(source: Path, grid: Grid) -> dict:
    with (source / "estacoes.csv").open(encoding="utf-8-sig", newline="") as f:
        stations = {r["idsensore"]: r for r in csv.DictReader(f)}
    place, level, rain = {}, {}, {}
    for kind, found in (("nivel", level), ("chuva", rain)):
        for sensor in sorted(
            {p.name.split("_")[1] for p in (source / kind).glob("*.csv")}, key=int
        ):
            t, value, state = lombardia_series(source, grid.dates[0], kind, sensor)
            if not len(t) or np.median(np.diff(np.sort(t))) > 600:
                continue  # no record in the period, or hourly totals
            if kind == "nivel":
                # The codes have no published meaning. In the data, 201 and 202 are zeros in the
                # place of gaps and 82 marks isolated points: none of them is a reading.
                value[np.isin(state, ("201", "202", "82"))] = np.nan
                found[sensor] = grid.last(t, 10 * value, ~np.isin(state, ("1", "2")))
            else:
                value[(state != "VA") | (value < 0) | (value > 60)] = np.nan
                found[sensor] = grid.total(t + 600, value)
            place[sensor] = [float(stations[sensor][k]) for k in ("lng", "lat")]
    gauge = np.array([place[s] for s in level])
    return dict(
        level_mm=np.stack([a for a, _ in level.values()], axis=1),
        suspect=np.stack([b for _, b in level.values()], axis=1),
        rain_mm=np.stack(list(rain.values()), axis=1),
        gauge=[f"{s} {stations[s]['nomestazione']}" for s in level],
        rain_gauge=[f"{s} {stations[s]['nomestazione']}" for s in rain],
        gauge_xy=metres(gauge, gauge.mean(axis=0)),
        rain_xy=metres(np.array([place[s] for s in rain]), gauge.mean(axis=0)),
    )


# Fehraltorf (Urban Water Observatory, Switzerland) ----------------------------------------

UWO_LEVEL, UWO_INTENSITY = 6, 20  # variables: mm and mm/h
# Left out: 700 and 702 record about 15 m of rain a year; dl797 and dl259 repeat the site of r03.
UWO_RAIN = ("r02", "r03", "r04", "r05", "dl798", "dl799", "dl800", "dl801", "dl802", "dl803")


def uwo_network(source: Path, nodes: list[list[str]]) -> np.ndarray:
    """Pipes, pumps and weirs of the published SWMM model; `nodes` lists the names of each site."""
    text = (source / "x/swmm_mdl_fehraltorf_qinobs_rev/faf.inp").read_text("latin1")
    parts = {
        head: [line.split() for line in body.splitlines() if line.strip() and line[0] != ";"]
        for head, body in re.findall(r"(?ms)^\[(\w+)\]\n(.*?)(?=^\[|\Z)", text)
    }
    place = {r[0]: np.array([float(r[1]), float(r[2])]) for r in parts["COORDINATES"]}
    number = {n: i for i, n in enumerate(place)}
    links = [(r[1], r[2], float(r[3])) for r in parts["CONDUITS"]]
    for kind in ("PUMPS", "WEIRS", "ORIFICES", "OUTLETS"):
        ways = [(r[1], r[2]) for r in parts.get(kind, [])]
        links += [(a, b, float(np.linalg.norm(place[a] - place[b]))) for a, b in ways]
    ends = np.array([(number[a], number[b]) for a, b, _ in links]).T
    at = np.array([next((number[n] for n in names if n in number), -1) for names in nodes])
    return pipe_ways(ends, np.array([m for _, _, m in links]), at)


def uwo(source: Path, grid: Grid) -> dict:
    """Extracts of the three yearly databases, in UTC; one gauge per sensor and site."""
    files = [np.load(p) for p in sorted((source / "extrato").glob("uwo_nivel_chuva_*.npz"))]
    if len(files) != 3:
        raise SystemExit("the three yearly extracts are needed")
    fields = ("source", "site", "variable", "seconds", "value")
    who, where, what, t, value = (np.concatenate([f[k] for f in files]) for k in fields)
    tables = json.loads(str(files[-1]["tables"]))
    table = {k: [dict(zip(v[0], row)) for row in v[1:]] for k, v in tables.items()}
    names = {
        k: {int(r[f"{k}_id"]): r["name"] for r in table[k] if r["name"]} for k in ("source", "site")
    }
    entry = {
        int(r["meta_data_id"]): (int(r["source_id"]), int(r["site_id"])) for r in table["meta_data"]
    }
    doubts, nodes, place = {}, {}, {}
    for r in table["meta_data_history"]:  # malfunction, or low confidence of the operator
        if str(r["meta_log_type_id"]) == "4" or str(r["meta_flag_id"]) == "2":
            span = utc([r["timestamp_start"], r["timestamp_end"]])
            doubts.setdefault(entry[int(r["meta_data_id"])], []).append(span)
    for r in table["meta_data"]:
        info = json.loads(r["additional_meta_info"] or "{}")
        nodes[entry[int(r["meta_data_id"])]] = str(info.get("id_swmm"))
    for r in table["site_field_value"]:
        place.setdefault(int(r["site_id"]), {})[int(r["site_field_id"])] = r["value"]
    place = {k: [float(v[5]), float(v[6])] for k, v in place.items() if 5 in v and 6 in v}

    pairs, which = np.unique(1000 * who.astype(int) + where, return_inverse=True)
    order = np.argsort(which, kind="stable")
    level, rain = {}, {}
    for pair, rows in zip(pairs, np.split(order, np.cumsum(np.bincount(which))[:-1])):
        sensor, site = divmod(int(pair), 1000)
        mine = rows[what[rows] == UWO_LEVEL]
        if len(mine):
            reading = value[mine].astype(float)
            reading[reading <= -600] = np.nan  # codes from -666 down
            doubt = np.zeros(len(mine), bool)
            for first, last in doubts.get((sensor, site), []):
                doubt |= (t[mine] >= first) & (t[mine] <= last)
            level[sensor, site] = grid.last(t[mine], reading, doubt)
        mine = rows[what[rows] == UWO_INTENSITY]
        if len(mine) and names["source"][sensor].split("_")[1] in UWO_RAIN:
            reading = value[mine].astype(float)
            reading[(reading < 0) | (reading >= 500)] = np.nan
            rain[sensor, site] = grid.total(t[mine] + 60, reading / 60)  # one record a minute
    known = {site: {nodes.get(k, "") for k in level if k[1] == site} for _, site in level}
    gauge = np.array([place[site] for _, site in level])
    return dict(
        level_mm=np.stack([a for a, _ in level.values()], axis=1),
        suspect=np.stack([b for _, b in level.values()], axis=1),
        rain_mm=np.stack(list(rain.values()), axis=1),
        gauge=[f"{names['site'][site]} {names['source'][sensor]}" for sensor, site in level],
        rain_gauge=[names["source"][sensor] for sensor, _ in rain],
        gauge_xy=metres(gauge, gauge.mean(axis=0)),
        rain_xy=metres(np.array([place[site] for _, site in rain]), gauge.mean(axis=0)),
        pipe_m=uwo_network(source, [[nodes.get(k, ""), *sorted(known[k[1]])] for k in level]),
    )


CITIES = {f.__name__: f for f in (blue_heart, bellinge, uwo, lombardia)}


def main(argv: list[str]) -> None:
    city, source, output = argv[0], Path(argv[1]), Path(argv[2])
    if output.exists():
        raise SystemExit(f"{output} already exists")
    period = argv[3:5] or PERIOD[city]
    if argv[3:] and city not in ("bellinge", "lombardia"):
        raise SystemExit(f"{city} has a fixed period")
    grid = Grid(*period)
    arrays = CITIES[city](source, grid)
    arrays["seconds"] = grid.ends()
    np.savez(output, **arrays)
    level, suspect, rain = (arrays[k] for k in ("level_mm", "suspect", "rain_mm"))
    record = dict(
        city=city,
        period=period,
        sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        steps=grid.steps,
        gauges=level.shape[1],
        rain_gauges=rain.shape[1],
        level_present=round(float(np.isfinite(level).mean()), 4),
        level_suspect=round(float(suspect[np.isfinite(level)].mean()), 4),
        rain_present=round(float(np.isfinite(rain).mean()), 4),
        rain_mm_per_gauge=np.nansum(rain, axis=0).round().tolist(),
    )
    output.with_suffix(".json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
