import json
import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from urban_flood_stgnn import measured
from urban_flood_stgnn import measured_alert as alert
from urban_flood_stgnn import measured_extra as extra
from urban_flood_stgnn.measured import Fit, Task

ROOT = Path(__file__).parents[1]
DAY = 96


def fake_city(folder: Path, name: str, gauges: int, seed: int) -> None:
    """Forty training and twenty test days of storms, and levels that follow them."""
    rng = np.random.default_rng(seed)
    steps, cut = 60 * DAY, 40 * DAY
    rain = np.zeros(steps)
    for start in range(DAY, steps - DAY, 2 * DAY):
        rain[start : start + 8] = rng.gamma(2.0, 0.6, 8) + 0.5
    split = np.datetime64(measured.SPLIT[name], "s").astype(np.int64)
    memory = np.exp(-np.arange(40) / rng.uniform(3, 12, (gauges, 1)))
    level = np.stack([np.convolve(rain, m)[:steps] for m in memory], axis=1)
    level = 100 * level + 5 * rng.normal(size=level.shape)
    place = 200.0 * np.stack([np.arange(gauges), np.arange(gauges) % 3], axis=1)
    arrays = dict(
        seconds=split + 900 * (np.arange(steps) - cut + 1),
        level_mm=level.astype(np.float32),
        suspect=np.zeros_like(level, bool),
        rain_mm=np.stack([rain, rain], axis=1).astype(np.float32),
        gauge=np.array([f"g{i}" for i in range(gauges)]),
        gauge_xy=place,
        rain_xy=np.zeros((2, 2)),
    )
    if gauges > 10:
        arrays["pipe_m"] = np.abs(np.subtract.outer(np.arange(gauges), np.arange(gauges))) * 250.0
    np.savez(folder / f"{name}.npz", **arrays)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    path = tmp_path_factory.mktemp("cities")
    for seed, (name, gauges) in enumerate(
        dict(blue_heart=21, uwo=5, bellinge=5, lombardia=5).items()
    ):
        fake_city(path, name, gauges, seed)
    return path


def change(folder, tmp_path, name, **new):
    with np.load(folder / f"{name}.npz") as file:
        data = {k: file[k].copy() for k in file.files}
    for key, edit in new.items():
        edit(data[key])
    np.savez(tmp_path / f"{name}.npz", **data)
    return tmp_path


def converter(name):
    return runpy.run_path(str(ROOT / "scripts/convert_measured_levels.py"))[name]


def test_parallel_pipes_do_not_add_up():
    ends = np.array([[0, 0, 1, 2], [1, 1, 2, 1]])
    way = converter("pipe_ways")(ends, np.array([5.0, 3.0, 4.0, 9.0]), np.array([0, 2, -1]))
    assert way[0, 1] == way[1, 0] == 7 and np.isinf(way[2]).all()


def test_rain_arrives_with_the_tip_and_not_before():
    minute = 60 * np.r_[np.arange(12), np.arange(30, 39)]
    rate = np.r_[3.333, [0.667] * 10, 6.667, [0.37] * 9]  # um/s; 3.333 is one tip in the minute
    mm = converter("tips")(minute, rate)
    assert np.flatnonzero(mm > 0.01).tolist() == [0, 5, 10, 11, 20]
    assert np.allclose(mm[[0, 5, 10, 11, 20]], [0.2, 0.2, 0.2, 0.4, 0.2], atol=0.001)


def test_grid_puts_each_reading_in_the_step_that_contains_it():
    grid = converter("Grid")("2020-01-01", "2020-01-02")
    start = grid.start
    seconds = np.array([start + 900, start + 901, start + 1700, start + 1801, start - 5])
    assert np.isnan(grid.last(seconds[:1], np.array([10_500.0]), np.zeros(1, bool))[0]).all()
    level, suspect = grid.last(
        seconds, np.array([1.0, 2.0, 3.0, np.nan, 9.0]), np.array([0, 0, 1, 1, 1], bool)
    )
    assert level[0] == 1 and level[1] == 3 and np.isnan(level[2:]).all()
    assert not suspect[0] and suspect[1] and not suspect[2]
    total = grid.total(seconds, np.array([1.0, 2.0, 3.0, 4.0, 9.0]))
    assert total[:3].tolist() == [1, 5, 4] and np.isnan(total[3:]).all()
    assert grid.ends()[0] == start + 900


def test_loading_for_the_choice_leaves_the_test_period_out(folder, tmp_path):
    split = np.datetime64(measured.SPLIT["blue_heart"], "s").astype(np.int64)
    early, late = (measured.load(folder, "blue_heart", test) for test in (False, True))
    assert early.seconds[-1] == split and late.seconds[-1] > split
    assert early.training.all() and (~late.training).sum() >= 8
    assert (late.seconds[late.events[~late.training, 0]] > split).all()
    end = early.events[-1, 1] + max(measured.HORIZONS) + 1
    for field in ("seen", "truth", "rain"):
        same = getattr(early, field)[:end], getattr(late, field)[:end]
        assert np.array_equal(*same, equal_nan=True)

    def spoil(level):
        level[:, 3] = 7.0  # never moves
        level[: 30 * DAY, 4] = np.nan  # missing in most of the training
        level[::7, 8] -= 2000  # isolated drops, larger than any storm
        level[::20, 10] = 3000  # false echoes, in storms and out of them

    def approach(place):
        place[6] = place[5] + 10  # the same site twice

    other = change(folder, tmp_path, "blue_heart", level_mm=spoil, gauge_xy=approach)
    names = measured.load(other, "blue_heart").gauge.tolist()
    assert not {"g3", "g4", "g8", "g10"} & set(names) and len({"g5", "g6"} & set(names)) == 1


def test_level_is_counted_from_the_usual_level_of_the_last_month():
    level = np.full((50 * DAY, 2), 10.0)
    level[20 * DAY :, 0] += 5000  # the gauge gets another zero
    level[: 45 * DAY, 1] = np.nan
    events = np.array([[d * DAY, d * DAY + 10] for d in (6, 30, 48)])
    level[events[-1, 0] + 5] += 70
    out = measured.above_usual(level, events)
    assert np.isnan(out[events[0, 0]]).all() and np.isnan(out[events[2, 0], 1])  # under 7 days
    assert out[events[1, 0], 0] == 5000 and out[events[2, 0], 0] == 0
    assert out[events[2, 0] + 5, 0] == 70


def test_a_sensor_that_stops_for_a_day_is_not_a_target():
    level = np.arange(300.0)[:, None]
    level[100:197], level[200:290] = 4, 5
    level[150] = np.nan
    stopped = np.flatnonzero(measured.unmoved(level)[:, 0])
    assert stopped.tolist() == [*range(100, 150), *range(151, 197)]


def test_a_reading_lasts_one_hour():
    level = np.array([[1.0]] + [[np.nan]] * 6)
    assert np.isfinite(measured.held(level)[:, 0]).tolist() == [True] * 5 + [False] * 2


def test_inputs_use_nothing_after_the_emission(folder):
    city = measured.load(folder, "uwo")
    rows = measured.make_rows(city)
    n = len(rows.at) // 2
    later = np.arange(len(city.seconds)) > rows.at[n]
    changed = {k: getattr(city, k) + 50.0 * later[:, None] for k in ("seen", "truth", "rain")}
    other = measured.make_rows(replace(city, **changed))
    for field in ("sensors", "rain", "local", "clock"):
        assert np.allclose(getattr(rows, field)[n], getattr(other, field)[n])
        assert field == "clock" or not np.allclose(getattr(rows, field), getattr(other, field))
    assert not np.allclose(rows.target[n], other.target[n])


@pytest.mark.parametrize("family", list(measured.FAMILIES))
def test_forecast_ignores_the_hidden_gauge_and_the_forbidden_source(folder, family, monkeypatch):
    monkeypatch.setattr(measured, "SEEDS", (7,))
    rows = measured.make_rows(measured.load(folder, "uwo", test=True))
    train, query = rows.training, ~rows.training
    task = Task(np.array([0, 1, 2, 3]), np.array([4]))
    variants = {"linear": [(True, 10.0)], "kernel": [(True, 0.5, 1.0)], "network": [(3,)]}
    variants = variants.get(family, [("correlation", 3, 10)])
    others = (rows,) if family == "trees_all" else ()

    def forecast(information, edit):
        city = replace(rows.city, seen=rows.city.seen.copy(), rain=rows.city.rain.copy())
        edit(city, city.events[~city.training][0, 0])
        fresh = measured.make_rows(city)
        fit = Fit(fresh, train, query, information, (measured.MAIN,), others)
        (found,) = measured.forecasts(family, fit, [task], variants)
        return found

    def hidden(city, start):
        city.seen[start:, 4] = 999.0

    def rain(city, start):
        city.rain[start:] *= 3

    def sensors(city, start):
        city.seen[start:, :4] += 80.0

    def future(city, start):  # after the first emission of the test
        city.seen[start + 1 :] += 500.0
        city.rain[start + 1 :] += 9.0

    def nothing(city, start):
        pass

    for information, edit in (("both", hidden), ("sensors", rain), ("rain", sensors)):
        assert np.array_equal(forecast(information, nothing), forecast(information, edit))
    assert not np.array_equal(forecast("both", nothing), forecast("both", sensors))
    assert np.array_equal(forecast("both", nothing)[:, 0], forecast("both", future)[:, 0])
    assert forecast("both", nothing).shape == (1, query.sum(), 1, 1)


def test_linear_model_recovers_a_linear_law_and_skips_missing_targets():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 3))
    y = np.stack([x @ [1.0, -2.0, 0.5] + 3, x @ [0.0, 1.0, 0.0]], axis=1)[:, :, None]
    y[:50, 0] = np.nan
    train = np.arange(300) < 200
    found = measured.ridge(x, y, train, ~train, [1e-6])
    assert found.shape == (1, 100, 2, 1) and np.allclose(found[0], y[~train], atol=1e-5)


def test_silent_sensor_takes_the_value_expected_from_the_others():
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    x = np.stack([a, a + 0.01 * rng.normal(size=500)], axis=1)
    x[450:, 1] = np.nan
    full = measured.complete(x, np.arange(500) < 400)
    assert np.isfinite(full).all() and np.allclose(full[450:, 1], a[450:] / 1.1, atol=0.05)


def test_event_error_is_in_units_of_the_gauge_and_needs_half_of_the_targets(folder):
    rows = measured.make_rows(measured.load(folder, "uwo"))
    fit = Fit(rows, rows.training, rows.event < 2, "both", (0, 1, 2))
    unit = measured.spread_in_training(rows)
    gauges = np.array([1, 2])
    truth = rows.target[fit.query][:, gauges]
    error = measured.event_error((truth + 2 * unit[gauges, None])[None], fit, gauges, unit)
    assert error.shape == (1, 2, 2, 3) and np.allclose(error, 2)
    first = np.flatnonzero(rows.event == 0)
    rows.target[first[: len(first) * 2 // 3], 1] = np.nan
    error = measured.event_error((truth * 0)[None], fit, gauges, unit)
    assert np.isnan(error[0, 0, 0]).all() and np.isfinite(error[0, 1]).all()
    # The same storms seen from another city do not enter its training.
    assert np.array_equal(measured.apart(rows, fit), rows.event >= 2)
    table = measured.event_table(np.array([[[1.0], [3.0], [np.nan]], [[1.0], [np.nan], [np.nan]]]))
    assert table[0, 0] == 2 and np.isnan(table[1, 0])


def test_draws_are_nested_and_hidden_gauges_are_never_sensors():
    tasks = measured.make_tasks(84)
    assert list(tasks) == [5, 10, 20, 40] and measured.main_size(tasks) == 10
    for few, many in zip(tasks[5], tasks[40]):
        assert set(few.sensors) <= set(many.sensors)
        assert np.array_equal(few.hidden, many.hidden)
        assert not set(many.sensors) & set(many.hidden)
    small = measured.make_tasks(5)
    assert list(small) == [4] and [t.hidden.tolist() for t in small[4]] == [[g] for g in range(5)]


def test_whole_study_runs_once_per_city(folder, tmp_path, monkeypatch):
    monkeypatch.setattr(measured, "committed", lambda *more: "test")
    monkeypatch.setattr(measured, "CHOICE", tmp_path / "choice.json")
    monkeypatch.setattr(measured, "DRAWS", 2)
    monkeypatch.setattr(measured, "MOST_ROWS", 300)
    monkeypatch.setattr(measured, "BLOCKS", 2)
    monkeypatch.setattr(measured, "SEEDS", (7,))

    def few(family, city, information):
        orders = ["correlation", *([] if information == "rain" else city.distance)]
        return {
            "linear": [(False, 1.0), (False, 100.0)],
            "kernel": [(False, 0.5, 1.0)],
            "network": [(2,), (4,)],
        }.get(family, [(order, 3, 5) for order in orders])

    monkeypatch.setattr(measured, "variants_of", few)
    run = tmp_path / "run"
    arguments = [str(folder), str(run), "blue_heart", "bellinge", "--device", "cpu"]
    monkeypatch.setattr(
        measured, "SPLIT", {k: measured.SPLIT[k] for k in ("blue_heart", "bellinge")}
    )
    measured.main(["choose", *arguments])
    path = run / "choose_bellinge_rain_linear.npz"
    with np.load(path) as file:
        saved = {k: file[k] for k in file.files}
    np.savez(path, **{**saved, "made": "older code"})
    with pytest.raises(SystemExit, match="use a new folder"):
        measured.main(["choose", *arguments])
    np.savez(path, **saved)
    for stage in ("freeze", "test", "report"):
        measured.main([stage, *arguments])
    report = json.loads((run / "report.json").read_text("utf-8"))
    assert set(report) == {"blue_heart", "bellinge"}
    best = report["blue_heart"]["chosen"]["both"]
    errors = report["blue_heart"]["errors"]
    assert errors[f"both|{best}|10"][measured.MAIN] < errors["none|hourly mean|10"][measured.MAIN]
    assert "pipes" in report["blue_heart"]["reduction"]
    assert "pipes" not in report["bellinge"]["reduction"]
    extra.main(arguments[:4])
    more = json.loads((run / "extra.json").read_text("utf-8"))["cities"]
    assert set(more) == set(report)
    for name, found in more.items():
        assert found["chosen"] == f"both|{report[name]['chosen']['both']}"
        assert {k.rsplit("|", 1)[0] for k in report[name]["errors"]} == set(found["models"])
        assert 0 < found["high_share"] < 0.5
        assert found["models"][found["chosen"]]["auc"] > found["models"]["none|hourly mean"]["auc"]
        assert np.isclose(sum(found["gain"]["both"][k] for k in ("rain", "sensors", "other")), 1)
    for stage in ("choose", "freeze", "test"):  # in any folder
        with pytest.raises(SystemExit, match="already opened"):
            measured.main([stage, arguments[0], str(tmp_path / "other"), *arguments[2:]])


def test_intervals_widen_with_few_weeks():
    assert measured.tail(25) < measured.tail(65) < measured.tail(10**6)
    assert np.isclose(measured.tail(10**6), 0.05 / 12, rtol=1e-3)


def one_storm():
    """Two events of six emissions, seen by two gauges; levels above 50 call for a warning."""
    truth = np.array([[0, 10, 60, 90, 40, 5], [0, 5, 20, 30, 20, 0]], float).ravel()
    return np.stack([truth, truth + 1], axis=1), np.repeat([0, 1], 6)


def summary(truth, forecast, event):
    return extra.measures(truth, forecast, event, np.array([50.0, 50.0]), np.array([10.0, 10.0]))


def test_perfect_forecast_gets_the_best_marks():
    truth, event = one_storm()
    found, peak, counts = summary(truth, truth.copy(), event)
    assert found["nse_quartiles"] == [1, 1, 1] and found["auc"] == found["pr_auc"] == 1
    assert found["recall"] == found["precision"] == found["csi"] == 1 and not peak.any()
    assert counts.tolist() == [[4, 0, 0, 8], [0, 0, 0, 12]]


def test_late_forecast_misses_the_peak_and_the_warning():
    truth, event = one_storm()
    late = np.concatenate([truth[:1], truth[:-1]])
    found, peak, _ = summary(truth, late, event)
    assert peak.tolist() == [30, 10] and found["peak_bias_mm"] == -20
    assert found["peak_relative"] == 2
    # Above 50 at steps 2 and 3, warned at 3 and 4: one hit, one false and one missed per gauge.
    assert found["matrix"] == dict(hit=2, false=2, missed=2, quiet=18)
    assert np.isclose(found["csi"], 1 / 3) and found["f1"] == found["recall"] == 0.5
    # Forecasts 90, 60 (high), 40, 30, 20, 20, 10 (high): the high levels come 2nd and 7th.
    assert np.isclose(found["pr_auc"], np.mean([1 / 2, 2 / 7]))


def test_mean_forecast_has_no_skill():
    truth, event = one_storm()
    found, _, _ = summary(truth, np.broadcast_to(truth.mean(axis=0), truth.shape), event)
    assert np.allclose(found["nse_quartiles"], 0) and found["auc"] == 0.5
    assert np.isclose(found["pr_auc"], 2 / 12) and np.isclose(found["pr_auc_without_skill"], 2 / 12)
    assert found["recall"] == 0 and found["precision"] is None


def test_only_pairs_of_the_main_error_are_judged():
    truth, event = one_storm()
    truth = np.concatenate([truth, truth[:, :1]], axis=1)
    truth[:4, 0] = np.nan  # one gauge with a third of the first event
    truth[6:10, :2] = np.nan  # two of three gauges missing in the second event
    kept = extra.judged(truth, event)
    assert np.isnan(kept[:6, 0]).all() and np.isfinite(kept[:6, 1:]).all()
    assert np.isnan(kept[6:]).all()


def test_gain_comes_from_the_same_trees_and_columns(folder):
    rows = measured.make_rows(measured.load(folder, "bellinge"))
    fit = Fit(rows, rows.training, rows.training, "both", (measured.MAIN,))
    task, option = measured.make_tasks(5)[4][0], ("correlation", 3, 5)
    (forecast,) = measured.trees(fit, [task], [option])
    table = measured.tree_table(fit, task.sensors, "correlation", measured.MAIN)
    again = extra.refit(fit, task.sensors, option).predict(table[rows.training][:, task.hidden[0]])
    assert np.allclose(fit.level(again[:, None, None], task.hidden), forecast[0])
    first = extra.CLOCK + extra.RAIN
    assert table.shape[2] == first + extra.NEAR + extra.RESPONSE + 5 * measured.NEIGHBOURS + 1
    assert np.allclose(table[:, 0, extra.CLOCK : first], rows.rain)
    near = rows.local[:, rows.city.rain_near[0]]
    assert np.allclose(table[:, 0, first : first + extra.NEAR], near)
    assert len(extra.WINDOWS) == len(measured.WINDOWS) == extra.RAIN


def test_warning_level_needs_both_outcomes():
    assert np.isnan(extra.area(np.arange(4.0), np.zeros(4, bool)))
    assert extra.area(np.array([1.0, 2, 3, 4]), np.array([0, 1, 0, 1], bool)) == pytest.approx(0.75)


def test_warning_limit_comes_from_training_and_repairs_low_forecasts():
    rng = np.random.default_rng(3)
    event = np.repeat(np.arange(30), 40)
    truth = rng.gamma(1.0, 100.0, (1200, 4))
    limit = np.percentile(truth, 95, axis=0)
    low = 0.4 * truth + rng.normal(0, 5, truth.shape)  # right order, values too small
    tuned = alert.tune(truth, low, limit)
    assert 93 <= alert.GRID[tuned["tuned"]] <= 96
    assert alert.GRID[tuned["sensitive"]] >= alert.GRID[tuned["tuned"]]  # recall is above 80%
    test = dict(truth=truth[::-1], event=event, limit=limit, week=np.arange(30))
    own = np.vstack([truth[:1], truth[:-1]])  # one step late: never before the first high level
    found = alert.judge(truth, test, {"x": (low, low[::-1]), alert.OWN: (own, own[::-1])})
    assert found["x"]["current"]["recall"] < 0.2 < 0.8 < found["x"]["tuned"]["recall"]
    assert found["x"]["gain"]["reading"] == "better"
    # The same forecast above the same limit cannot look better.
    same = alert.gain(*[np.ones((30, 3))] * 2, np.arange(30))
    assert same["estimate"] == 0 and same["reading"] == "no conclusion"


def test_warnings_are_counted_by_hand():
    truth = np.array([[1.0, 9], [9, 1], [9, np.nan], [1, 1], [2, 9], [1, 1]])
    warned = np.array([[1, 0], [1, 1], [0, 1], [0, 1], [0, 0], [0, 0]], bool)
    event, high, known = np.array([0, 0, 0, 1, 1, 1]), truth > 5, np.isfinite(truth)
    assert alert.counts(high, warned, known, event).tolist() == [[1, 2, 2], [0, 1, 1]]
    # Gauge 0 of event 0 is warned before its first high level; gauge 1 only afterwards.
    assert alert.by_event(high, warned, known, event).tolist() == [[2, 1, 0, 0], [1, 1, 1, 0]]


def test_older_years_are_opened_once_with_the_frozen_variants(folder, tmp_path, monkeypatch):
    monkeypatch.setattr(measured, "committed", lambda *more: "fake")
    monkeypatch.setattr(measured, "CHOICE", tmp_path / "choice.json")
    monkeypatch.setattr(alert, "OPENED", tmp_path / "opened.txt")
    monkeypatch.setattr(alert, "EARLIER", {"old": ("bellinge", measured.SPLIT["bellinge"])})
    monkeypatch.setattr(measured, "SPLIT", dict(measured.SPLIT))
    variants = dict(
        linear=[True, 100.0], kernel=[True, 0.5, 1.0], trees=["correlation", 3, 5], network=[4]
    )
    families = {k: dict(variant=v) for k, v in variants.items()}
    choice = dict(bellinge=dict(both=dict(chosen="mean", families=families)))
    measured.CHOICE.write_text(json.dumps(choice), encoding="utf-8")
    data, run = tmp_path / "data", tmp_path / "run"
    data.mkdir()
    (data / "old.npz").write_bytes((folder / "bellinge.npz").read_bytes())
    alert.main(["confirm", str(data), str(run), "--device", "cpu"])
    found = json.loads((run / "alert_confirmation.json").read_text("utf-8"))["cities"]["old"]
    assert set(found["models"]) == {"mean", "linear", alert.OWN}
    assert set(found["error"]) == {*measured.AVERAGED, "mean", alert.OWN}
    assert found["events"]["test"] == found["models"]["mean"]["gain"]["events"]
    assert "notice_against_own" in found["models"]["mean"]
    with np.load(run / "alert_old.npz") as file:
        rows = measured.make_rows(measured.load(data, "old", test=True))
        assert file["mean|before"].shape == (rows.training.sum(), 5)
        assert file["mean|after"].shape == ((~rows.training).sum(), 5)
        # The linear forecasts are those of the study itself, gauge by gauge.
        fit = Fit(rows, rows.training, ~rows.training, "both", (0, 1, 2))
        (alone,) = measured.linear(fit, [Task(np.arange(4), np.array([4]))], [(True, 100.0)])
        assert np.allclose(file["linear|after"][:, 4], alone[0, :, 0, measured.MAIN])
    with pytest.raises(SystemExit, match="already opened"):
        alert.main(["confirm", str(data), str(run), "--device", "cpu"])
