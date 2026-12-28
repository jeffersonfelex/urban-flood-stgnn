"""Checks required before the first score (docs/matched_information_protocol.md)."""

import json
import os
import runpy
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from urban_flood_stgnn import matched_graph as graph
from urban_flood_stgnn import matched_run as run
from urban_flood_stgnn import matched_simple as simple
from urban_flood_stgnn.hybrid import xgb
from urban_flood_stgnn.matched import rewire

# Test modules cannot import each other under pytest's importlib mode.
make_graph = runpy.run_path(str(Path(__file__).with_name("test_matched.py")))["make_graph"]
SETTINGS = simple.Settings(
    device=os.environ.get("MATCHED_TEST_DEVICE", "cpu"),  # "cuda" checks a GPU machine
    seeds=(7, 19),
    stride=24,
    node_fraction=0.3,
    threads=1,
    depths=(2,),
    rates=(0.3,),
    trees=(3, 6),
    penalties=(0.1, 10),
    pod_shares=(0.9,),
)
DEAD = 40  # surface node of grid_1 without depth
FOLDS = [{f"grid_{n}/e{i}" for n in (1, 2) for i in (2 * k, 2 * k + 1)} for k in range(4)]


def make_study(change=None, cache=None):
    """Two small networks with eight events each, whose depth responds to rainfall."""
    graphs, coordinates, levels, cases = {}, {}, {}, []
    base = make_graph(side=8, drains=10)
    n = len(base.node_ids)
    for name in ("grid_1", "grid_2"):
        rng = np.random.default_rng(len(name) + int(name[-1]))
        graphs[name] = replace(base, network_id=name, static=rng.random((n, 5)))
        coordinates[name] = rng.random((n, 2)) * 1000
        for seed in SETTINGS.seeds:
            order = np.random.default_rng(seed).permutation(np.setdiff1d(np.arange(n), DEAD))
            order = np.r_[0, order[order != 0]]  # one drainage sensor from the first level on
            levels[name, seed] = {
                k: np.isin(np.arange(n), order[:count])
                for k, count in zip(simple.LEVELS, (0, 5, 8, 16), strict=True)
            }
        gain = rng.random(n) + 0.1
        for i in range(8):
            rain = np.maximum(0, np.sin(np.arange(60) / (4 + i))) * 1e-5 * (1 + i % 3)
            wave = np.cumsum(rain)[:, None] * 3000 * gain
            depth = (0.1 * gain + wave + 0.01 * rng.random((60, n))).astype(np.float32)
            if name == "grid_1":
                depth[:, DEAD] = np.nan
            cases.append(
                simple.Case(
                    f"{name}/e{i}", name, f"e{i}", f"f{i}", np.arange(60) * 5.0, depth, rain
                )
            )
    rains = simple.rain_tables(cases)
    if change:
        change(cases, rains, levels)
    return simple.Study(cases, graphs, coordinates, levels, rains, FOLDS, SETTINGS, cache=cache)


def twin(study, case):
    return next(c for c in study.cases if c.name == case.name)


def make_rewired(study):
    return {
        (n, s): rewire(g, s)[0].edge_index for n, g in study.graphs.items() for s in SETTINGS.seeds
    }


@pytest.fixture(scope="module")
def study():
    return make_study()


@pytest.fixture(scope="module")
def networks(study, tmp_path_factory):
    """Bases of outer fold 1 and one trained epoch of each variant."""
    bases = graph.Bases(study, 1, 7, tmp_path_factory.mktemp("bases"))
    bases.build("global_ridge")
    rewired = make_rewired(study)
    return bases, {v: graph.train(study, bases, v, rewired, 1) for v in graph.VARIANTS}


HELD, ISSUE = "grid_2/e2", 35  # an event of fold 1


def tamper(level, seed, sensors=0.0):
    """Change all that a cell must not see: hidden history, every future depth and rainfall."""

    def change(cases, rains, levels):
        case, rng = next(c for c in cases if c.name == HELD), np.random.default_rng(5)
        visible = levels[case.network, seed][level]
        case.depth[: ISSUE + 1, ~visible] = rng.random((ISSUE + 1, (~visible).sum())) * 9
        case.depth[: ISSUE + 1, visible] += sensors
        case.depth[ISSUE + 1 :] = rng.random(case.depth[ISSUE + 1 :].shape) * 9
        case.rain[ISSUE + 1 :] = 1.0
        for cv in simple.ERRORS:
            rains[f"{HELD}|{cv}"][:, ISSUE + 1 :] = 1.0

    return change


def held_case(study):
    return next(c for c in study.cases if c.name == HELD)


def test_a_view_holds_only_sensor_history_and_past_rain(study):
    folds = (0, 2, 3)
    for seed in SETTINGS.seeds:
        for level in simple.LEVELS:
            changed = make_study(tamper(level, seed))
            for cv in simple.ERRORS:
                a, b = (
                    s.view(held_case(s), ISSUE, level, cv, 1, seed, folds) for s in (study, changed)
                )
                assert a.anomaly.shape == (12, study.levels["grid_2", seed][level].sum())
                for name in ("anomaly", "rain_history", "rain"):
                    np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


def test_no_method_sees_hidden_nodes_or_the_future(study):
    """Refit on the changed study too, so a leak through the evaluated fold also shows."""
    level, folds = simple.PRIMARY[0], (0, 2, 3)

    def predict(s, method):
        model = s.fit(method, folds, *simple.PRIMARY, 7)
        view = s.view(held_case(s), ISSUE, *simple.PRIMARY, 0, 7, folds)
        return s.climate(folds)["grid_2"] + model.predict(view)

    changed = make_study(tamper(level, 7))
    sensed = make_study(tamper(level, 7, sensors=0.5))
    for method in simple.METHODS:
        first = predict(study, method)
        assert np.isfinite(first).all()
        np.testing.assert_allclose(first, predict(changed, method), rtol=1e-9)
        blind = method in ("climatology", "rain_only", "rain_only_net")
        assert np.allclose(first, predict(sensed, method), rtol=1e-9) == blind, method


def test_networks_see_neither_hidden_nodes_nor_the_future(study, networks):
    bases, trained = networks
    torch.use_deterministic_algorithms(True, warn_only=True)  # exact on CUDA too
    for level in simple.LEVELS:
        changed = make_study(tamper(level, 7))
        inputs = graph.Inputs(changed, bases.train)
        cells = [(level, cv) for cv in simple.ERRORS]
        for variant in graph.VARIANTS:
            a = graph.forecast(study, bases, trained[variant], held_case(study), ISSUE, cells, 0)
            seen = {**trained[variant], "inputs": inputs}
            b = graph.forecast(changed, bases, seen, held_case(changed), ISSUE, cells, 0)
            np.testing.assert_array_equal(a, b)
        # The base itself is stored, so rebuild it from the changed event too.
        model = changed.fit("global_ridge", bases.train, *cells[1], 7)
        view = changed.view(held_case(changed), ISSUE, *cells[1], 0, 7, bases.train)
        np.testing.assert_allclose(
            changed.climate(bases.train)["grid_2"] + model.predict(view),
            bases.depth(held_case(study), ISSUE, *cells[1], 0),
            atol=1e-6,
        )


def test_perturbed_rain_changes_inputs_but_never_targets(study):
    rows = {
        cv: simple.training_rows(
            study, (1,), (0, 2, 3), "1%", cv, 7, "drain", ("attributes", "rain")
        )
        for cv in simple.ERRORS
    }
    for cv in (0.25, 0.5):
        assert not np.array_equal(rows[0.0][0], rows[cv][0])
        np.testing.assert_array_equal(rows[0.0][1], rows[cv][1])


def test_every_method_gets_the_same_window_and_rain_also_in_drainage(study, tmp_path, monkeypatch):
    seen = defaultdict(set)
    original = simple.Study.view

    def spy(self, case, issue, level, cv, realization, seed, folds):
        view = original(self, case, issue, level, cv, realization, seed, folds)
        if self.fold[case.name] == 1:
            seen[seed].add((case.name, issue, realization, view.rain.tobytes()))
        return view

    monkeypatch.setattr(simple.Study, "view", spy)
    methods = ("rain_only", "global_ridge", "xgb_near")
    monkeypatch.setattr(run, "METHODS", methods)
    for method in methods:  # tuning also reads fold 1 when it is a training fold elsewhere
        for seed in SETTINGS.seeds:
            study.choose(method, (0, 2, 3), seed)
    seen.clear()
    run.score_simple(study, 1, [("1%", 0.25)], tmp_path)
    for realization, seed in enumerate(SETTINGS.seeds):
        assert {row[2] for row in seen[seed]} == {realization}
        assert len(seen[seed]) == len(study.windows((1,)))  # one rainfall per window
    drains = np.arange(10)
    view = original(study, study.cases[0], 23, "1%", 0.25, 0, 7, (1, 2, 3))
    x = study.design(view, drains, ("attributes", "rain"))
    np.testing.assert_allclose(x[:, :, 8:15], np.broadcast_to(view.rain, (3, 10, 7)), rtol=1e-6)
    inputs = graph.Inputs(study, (1, 2, 3))
    base = np.tile(study.climate((1, 2, 3))["grid_1"], (3, 1))
    dynamic, _ = inputs.sample(study.cases[0], 23, "1%", 0.25, 0, 7, base)
    assert (dynamic[:, drains, 2] == dynamic[:, 20:21, 2]).all() and dynamic[:, 0, 2].std() > 0


def test_scores_use_the_same_nodes_in_every_cell(study, tmp_path, monkeypatch):
    monkeypatch.setattr(run, "METHODS", ("climatology", "idw"))
    run.score_simple(study, 0, simple.CELLS, tmp_path)
    rows = run.load_rows(tmp_path, (0,))
    counts = defaultdict(set)
    for r in rows:
        counts[r["seed"], r["network"], r["event"], r["node_group"]].add(r["count"])
    assert all(len(c) == 1 for c in counts.values())
    for (seed, network, _, group), (count,) in counts.items():
        hidden = study.hidden(network, seed, "10%")
        if group == "drain":
            hidden = hidden & (study.graphs[network].node_type == 0)
        elif group == "surface":
            hidden = hidden & (study.graphs[network].node_type == 1)
        assert count == hidden.sum() * 2  # two windows per event
    assert not study.hidden("grid_1", 7, "10%")[DEAD]


def test_correction_starts_at_zero(study, networks):
    bases, trained = networks
    case = next(c for c in study.cases if c.name == HELD)
    for variant in graph.VARIANTS:
        fresh = {
            **trained[variant],
            "model": graph.build_model(variant, 3, 7, 2).to(SETTINGS.device),
        }
        np.testing.assert_array_equal(
            graph.forecast(study, bases, fresh, case, ISSUE, [simple.PRIMARY], 0)[0],
            bases.depth(case, ISSUE, *simple.PRIMARY, 0),
        )
        after = graph.forecast(study, bases, trained[variant], case, ISSUE, [simple.PRIMARY], 0)[0]
        assert not np.array_equal(after, bases.depth(case, ISSUE, *simple.PRIMARY, 0))


def test_training_residuals_come_from_bases_that_never_saw_the_event(study, tmp_path, monkeypatch):
    """Changing the hidden truth of one training event moves other bases, never its own."""
    monkeypatch.setattr(graph, "CELLS", (simple.PRIMARY,))
    target = "grid_2/e4"  # fold 2, a training fold of outer fold 1

    def change(cases, rains, levels):
        case = next(c for c in cases if c.name == target)
        ever = np.any([m["10%"] for (n, _), m in levels.items() if n == "grid_2"], axis=0)
        case.depth[:, ~ever] += 3

    changed = make_study(change)
    built = []
    for index, s in enumerate((study, changed)):
        bases = graph.Bases(s, 1, 7, tmp_path / str(index))
        bases.build("xgb_near")
        built.append(bases)
    issue = 35
    inputs = [graph.Inputs(s, (0, 2, 3)) for s in (study, changed)]
    for case in study.cases:
        if study.fold[case.name] == 1 or case.network != "grid_2":
            continue
        a, b = (x.depth(case, issue, *simple.PRIMARY, 0) for x in built)
        same = study.fold[case.name] == 2  # its fold is held out of its own base
        assert np.array_equal(a, b) == same, case.name
        if same:  # nor do the base columns the network reads
            columns = [
                i.sample(c, issue, *simple.PRIMARY, 0, 7, x)[1][:, :3] * i.depth_std
                for i, c, x in zip(inputs, (case, twin(changed, case)), (a, b), strict=True)
            ]
            np.testing.assert_allclose(*columns, atol=1e-6)
    with pytest.raises(ValueError, match="fitted on"):
        built[0]._predict("idw", (0, 2), (2,), *simple.PRIMARY, (0,), {0: {}})


def test_tuning_never_reads_the_evaluated_fold(study):
    used = []

    class Spy(dict):
        def __getitem__(self, key):
            used.append(int(key))
            return super().__getitem__(key)

    original = simple.Study.errors
    fresh = make_study()
    fresh.errors = lambda *a: Spy(original(fresh, *a))
    fresh.choose("global_ridge", (0, 2, 3), 7)
    assert set(used) == {0, 2, 3}
    with pytest.raises(ValueError, match="two folds"):
        fresh.choose("global_ridge", (0,), 7)


def test_graph_free_methods_ignore_the_links(study):
    other = make_study()
    other.graphs = {n: rewire(g, 3)[0] for n, g in other.graphs.items()}
    folds = (1, 2, 3)
    first, second = (
        (s, s.view(s.cases[2], 35, *simple.PRIMARY, 0, 7, folds)) for s in (study, other)
    )
    for method in ("idw", "global_ridge", "global_pod"):
        a, b = (s.fit(method, folds, *simple.PRIMARY, 7).predict(v) for s, v in (first, second))
        np.testing.assert_allclose(a, b, atol=1e-9)
    # The XGBoost versions depend on the links only through their inputs.
    for method, blocks in simple.VERSIONS.items():
        a, b = (s.design(v, np.arange(74), blocks) for s, v in (first, second))
        assert np.array_equal(a, b, equal_nan=True) == ("network" not in blocks), method


def test_fits_are_shared_only_between_equivalent_cells():
    assert simple.canonical("idw", "0", 0.5) == ("climatology", "0", 0.0)
    assert simple.canonical("xgb_near", "0", 0.5) == ("rain_only", "0", 0.5)
    assert simple.canonical("rain_only", "10%", 0.25) == ("rain_only", "0", 0.25)
    assert simple.fits_of("xgb_near_norain") == [("1%", 0.0), ("10%", 0.0), ("5", 0.0)]
    assert len(simple.fits_of("xgb_near")) == 9 and len(simple.fits_of("global_ridge")) == 12
    with pytest.raises(ValueError, match="sensors"):
        simple.canonical("xgb_near_norain", "0", 0)


def test_blocks_have_the_declared_columns(study):
    view = study.view(study.cases[0], 23, "1%", 0.25, 0, 7, (1, 2, 3))
    for blocks in simple.VERSIONS.values():
        x = study.design(view, np.arange(5), blocks)
        assert x.shape == (3, 5, sum(simple.BLOCKS[b] for b in blocks) + 1)


def test_ridge_and_kernel_ridge_match_scikit_learn():
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.linear_model import Ridge

    rng = np.random.default_rng(0)
    x, y, new = rng.random((30, 6)), rng.random((30, 4)), rng.random((5, 6))
    x[:, 2] = new[:, 2] = 0.3  # constant input
    z, znew = ((a - x.mean(0)) / np.where(x.std(0) > 1e-9, x.std(0), 1) for a in (x, new))
    ours = simple.KernelRidge(x, y, "linear", x).predict(new, 10)
    np.testing.assert_allclose(ours, Ridge(alpha=10).fit(z, y).predict(znew))
    # Scaling by the original rainfall must not penalize the intercept.
    shifted = x * 1.5 + 0.2
    scale = np.where(shifted.std(0) > 1e-9, shifted.std(0), 1)
    ours = simple.KernelRidge(x, y, "linear", shifted).predict(new, 10)
    np.testing.assert_allclose(ours, Ridge(alpha=10).fit(x / scale, y).predict(new / scale))
    model = simple.KernelRidge(x, y, "rbf", x)
    theirs = KernelRidge(alpha=0.1, kernel="rbf", gamma=1 / (2 * model.width**2))
    theirs.fit(z, y - y.mean(0))
    np.testing.assert_allclose(model.predict(new, 0.1), theirs.predict(znew) + y.mean(0))


def test_pod_projection_equals_regressing_the_coefficients(study):
    folds, params = (1, 2, 3), dict(kind=0.9, penalty=1)
    x, y = simple.field_table(study, "global_pod", "grid_2", folds, folds, "1%", 0.25, 7)
    ours = simple.field_predict(
        study, "grid_2", folds, simple.KernelRidge(x, y, "linear", x), x[:4], params
    )
    mean, modes, share = simple.pod_modes(study, "grid_2", folds)
    kept = int(np.searchsorted(share, 0.9)) + 1
    modes = modes[:kept]
    np.testing.assert_allclose(modes @ modes.T, np.eye(kept), atol=1e-6)
    fields = y.reshape(len(x), 3, -1)
    coefficients = ((fields - mean) @ modes.T).reshape(len(x), -1)
    fitted = simple.KernelRidge(x, coefficients, "linear", x).predict(x[:4], 1)
    np.testing.assert_allclose(ours, mean + fitted.reshape(4, 3, -1) @ modes, atol=1e-8)


def test_shorter_boosting_run_is_the_prefix_of_the_longer_one():
    rng = np.random.default_rng(0)
    x, y = rng.random((500, 5)), rng.random(500)
    params = dict(max_depth=3, learning_rate=0.1, subsample=0.8)
    long = xgb(params | dict(n_estimators=20), 7, 2).fit(x, y)
    short = xgb(params | dict(n_estimators=8), 7, 2).fit(x, y)
    np.testing.assert_array_equal(long.predict(x, iteration_range=(0, 8)), short.predict(x))


def test_loss_is_one_without_correction_over_the_training_windows(study, networks):
    bases, _ = networks
    errors = bases.errors()
    level, cv = "5", 0.5
    for network in study.graphs:
        hidden = study.hidden(network, 7, level)
        kind = study.graphs[network].node_type
        groups = [np.flatnonzero(hidden & (kind == c)) for c in (0, 1)]
        divisors = [
            torch.tensor([errors[f"{level}|{cv}|{network}|{g}|{h}"] for h in range(3)])
            for g in simple.TYPES
        ]
        residuals = [
            np.nan_to_num(study.truth(c, i) - bases.depth(c, i, level, cv, r))
            for c, i in study.windows(bases.train)
            if c.network == network
            for r in range(simple.REALIZATIONS)
        ]
        residual = torch.as_tensor(np.stack(residuals), dtype=torch.float32)
        loss = graph.relative_loss(residual, torch.zeros_like(residual), groups, divisors)
        assert float(loss) == pytest.approx(1, abs=1e-4)


def test_half_of_the_batches_use_the_primary_cell(study):
    windows = study.windows((0, 2, 3))
    plans = [graph.epoch_plan(windows, 7, e) for e in range(60)]
    assert plans[0] == graph.epoch_plan(windows, 7, 0) and plans[0] != plans[1]
    for plan in plans:
        assert sorted(i for batch, *_ in plan for i in batch) == list(range(len(windows)))
        assert all(len({windows[i][0].network for i in batch}) == 1 for batch, *_ in plan)
    cells = [(level, cv) for plan in plans for _, level, cv, _ in plan]
    assert np.mean([c == simple.PRIMARY for c in cells]) == pytest.approx(0.5, abs=0.05)
    assert set(cells) == set(simple.CELLS)


def test_interrupted_training_resumes_exactly(study, networks, tmp_path, monkeypatch):
    monkeypatch.setattr(graph, "LAYERS", 1)
    bases, _ = networks
    rewired = make_rewired(study)
    whole = graph.train(study, bases, "graph_real", rewired, 2, tmp_path / "a.pt")
    graph.train(study, bases, "graph_real", rewired, 1, tmp_path / "b.pt")
    parts = graph.train(study, bases, "graph_real", rewired, 2, tmp_path / "b.pt")
    slack = 0 if SETTINGS.device == "cpu" else 1e-4  # CUDA sums are not repeatable
    losses = [[h["loss"] for h in run["history"]] for run in (whole, parts)]
    np.testing.assert_allclose(*losses, rtol=slack)
    for a, b in zip(whole["model"].parameters(), parts["model"].parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=slack)


def test_only_message_variants_use_the_links(study, networks):
    _, trained = networks
    sizes = {v: sum(p.numel() for p in t["model"].parameters()) for v, t in trained.items()}
    assert len(set(sizes.values())) == 1
    # A sensor pulse several links away reaches a node only through messages.
    device = SETTINGS.device
    dynamic = torch.zeros(1, 12, 74, 3, device=device)
    fixed = torch.zeros(1, 74, graph.FIXED, device=device)
    pulse = dynamic.clone()
    pulse[0, 0, 10] = 1  # corner cell
    far = 10 + 8 * 5  # five rows below
    for variant, moved in (("graph_real", True), ("no_messages", False)):
        model = graph.build_model(variant, 3, 7, 2).to(device)
        torch.nn.init.ones_(model.head.weight)
        links = trained[variant]["graphs"]["grid_2"]
        change = model(pulse, fixed, links) - model(dynamic, fixed, links)
        assert bool(change[0, :, far].abs().max() > 0) == moved


def test_convergence_compares_the_last_two_blocks_of_epochs():
    history = [dict(loss=v) for v in [9.0] * 9 + [1.0] * 3 + [0.985] * 3 + [0.9] * 2 + [0.5] * 3]
    assert graph.converged(history, 15)
    assert not graph.converged(history, 20)
    assert not graph.converged([dict(loss=v) for v in [1.0] * 12 + [1.03] * 3], 15)  # rising too
    with pytest.raises(ValueError):
        graph.drift(history, 21)


# Decision rules ----------------------------------------------------------------------------


def fake_rows(rmse, events=36, noise=0.02):
    """Rows with a common event effect and small independent noise around each model's RMSE."""
    rng = np.random.default_rng(0)
    effect = rng.lognormal(0, 0.3, events)
    rows = []
    for method, value in rmse.items():
        name = run.cell_name(method, *simple.PRIMARY)
        if method in simple.METHODS:
            name = run.cell_name(*simple.canonical(method, *simple.PRIMARY))
        for e in range(events):
            for seed in (7, 19, 43):
                scaled = value * effect[e] * (1 + noise * rng.standard_normal())
                common = dict(
                    model=name, seed=seed, network="grid_2", event=f"e{e}", family=f"f{e}"
                )
                for group in ("all", "drain"):
                    rows.append(common | dict(horizon_minutes=30, node_group=group, rmse_m=scaled))
    return rows


SIMPLE = dict.fromkeys(simple.GRAPH_FREE, 1.2) | dict(xgb_near=1.0, xgb_graph=0.99)


@pytest.mark.parametrize(
    ("real", "rewired", "silent", "unconverged", "reading"),
    [
        (0.90, 1.00, 1.00, [], "graph helps"),
        (0.90, 1.00, 1.00, ["graph_real_fold1_seed7"], "graph helps"),
        (0.90, 1.00, 1.00, ["no_messages_fold1_seed7"], "rule met, control not converged"),
        (0.90, 0.90, 1.00, [], "lacks specificity"),
        (0.90, 1.00, 0.85, [], "lacks specificity"),
        (1.10, 1.10, 1.00, [], "worse than the best simple method; messages make it worse"),
        (1.10, 1.10, 1.20, [], "worse than the best simple method"),
        (0.97, 1.00, 1.00, [], "small gain"),
        (1.00, 1.00, 1.00, [], "no relevant gain"),
    ],
)
def test_graph_readings(real, rewired, silent, unconverged, reading):
    rows = fake_rows(SIMPLE | dict(graph_real=real, graph_rewired=rewired, no_messages=silent))
    result = run.graph_result(rows, 3, "b", unconverged)
    assert result["reading"] == reading and result["best_simple"].startswith("xgb_near|")
    assert result["unconverged"] == unconverged


def test_noisy_graph_result_is_inconclusive():
    rows = fake_rows(SIMPLE | dict(graph_real=0.98, graph_rewired=1, no_messages=1), noise=0.6)
    assert run.graph_result(rows, 3, "a", [])["reading"] == "inconclusive"


def test_source_contributions_need_every_interval():
    versions = dict(xgb_graph=1.0, xgb_near_norain_net=1.4, rain_only_net=1.2, xgb_near=1.0)
    result = run.sources_result(fake_rows(versions), 3, "a")
    readings = {k: v["reading"] for k, v in result["contributions"].items()}
    assert readings == dict(rain="adds", sensors="adds", network="inconclusive")
    assert result["adds_most"] == "rain"
    assert result["contributions"]["rain"]["estimate"] == pytest.approx(0.4, abs=0.02)
    tied = run.sources_result(fake_rows(versions | dict(rain_only_net=1.4)), 3, "a")
    assert tied["adds_most"] == "no defined order"
    worse = run.sources_result(fake_rows(versions | dict(xgb_near=0.8)), 3, "a")
    assert worse["contributions"]["network"]["reading"] == "hinders"


def test_family_bootstrap_resamples_whole_families():
    table = np.array([[1.0], [1.0], [3.0]])
    result = run.family_bootstrap(table, ["a", "a", "b"], lambda m: m[:, 0], 0.0125, 2000)
    assert result["estimate"] == pytest.approx(5 / 3)
    assert (result["low"], result["high"]) == (1, 3)  # only a, only b, or both
    assert (result["events"], result["families"]) == (3, 2)


def test_outcomes_refuse_missing_seeds_or_events():
    rows = fake_rows(dict(xgb_near=1.0, xgb_graph=1.0))
    names = [run.cell_name(m, *simple.PRIMARY) for m in ("xgb_near", "xgb_graph")]
    with pytest.raises(ValueError, match="seeds"):
        run.outcome_table(rows[1:], 3, "a", names)
    with pytest.raises(ValueError, match="different events"):
        run.outcome_table(
            [r for r in rows if r["event"] != "e0" or r["model"] != names[0]], 3, "a", names
        )


# Stages ------------------------------------------------------------------------------------


@pytest.fixture
def small_run(tmp_path, monkeypatch):
    """Stages on the synthetic study: `prepare` output is written directly."""
    monkeypatch.setattr(run, "FROZEN", tmp_path / "frozen.json")
    folder = tmp_path / "run"
    (folder / "inputs").mkdir(parents=True)
    (folder / "inputs" / "inputs.json").write_text("{}", encoding="utf-8")
    return folder


def test_stages_run_in_order_and_resume(small_run, monkeypatch):
    study = make_study(cache=small_run / "tuning")
    rewired = make_rewired(study)
    # Fewer epochs and cells; the drift rule itself is tested above. Forces the extension.
    monkeypatch.setattr(graph, "LAYERS", 1)
    monkeypatch.setattr(graph, "EPOCHS", 1)
    monkeypatch.setattr(run.shutil, "disk_usage", lambda _: SimpleNamespace(free=2**40))
    monkeypatch.setattr(graph, "EXTRA_EPOCHS", 1)
    monkeypatch.setattr(graph, "drift", lambda history, end: 0.5 if end == 1 else 0.01)
    for module in (graph, run):
        monkeypatch.setattr(module, "CELLS", (("0", 0.0), simple.PRIMARY, ("10%", 0.25)))
    with pytest.raises(ValueError, match="freeze"):
        run.frozen(small_run)
    summary = run.pilot(study, small_run, "abc")
    assert summary["base"] in simple.GRAPH_FREE
    primary = {
        m: summary["map_rmse_cm"]["a"][run.cell_name(m, *simple.PRIMARY)] for m in simple.GRAPH_FREE
    }
    assert summary["base"] == min(primary, key=primary.get)
    assert "| `xgb_graph` |" in (small_run / "pilot" / "report.md").read_text(encoding="utf-8")
    run.time_epochs(study, rewired, small_run)
    record = run.freeze(small_run)
    assert run.frozen(small_run)["base"] == summary["base"] == record["base"]
    with pytest.raises(ValueError, match="amendment"):
        run.freeze(small_run)
    with pytest.raises(ValueError, match="convergence"):
        run.evaluate(study, rewired, small_run, "global_ridge", "abc")
    monkeypatch.setattr(run, "DECISION_FOLDS", (1,))
    seen = defaultdict(set)
    view = simple.Study.view

    def spy(self, case, issue, level, cv, realization, seed, folds):
        result = view(self, case, issue, level, cv, realization, seed, folds)
        if self.fold[case.name] == 1 and folds == (0, 2, 3):  # scoring, not tuning
            content = result.anomaly.tobytes(), result.rain.tobytes(), result.rain_history.tobytes()
            seen[seed, case.name, issue, level, cv if level != "0" else None].add(
                (realization, *content)
            )
        return result

    monkeypatch.setattr(simple.Study, "view", spy)
    result = run.contrasts(study, small_run, "abc")
    assert set(result["outcomes"]["a"]["contributions"]) == {"rain", "sensors", "network"}
    trained = run.train_networks(study, rewired, small_run, "global_ridge", True)
    assert trained["epochs"] == 2 and trained["unconverged"] == []
    assert len(trained["histories"]) == len(trained["unconverged_at_15"]) == 6
    assert not list((small_run / "networks").rglob("train_*.npy"))
    seen_before, calls = {k: set(v) for k, v in seen.items()}, len(seen)
    seen.clear()
    decision = run.evaluate(study, rewired, small_run, "global_ridge", "abc")
    # Networks read the very windows and rainfall that scored the simple methods.
    assert calls and seen
    for key, contents in seen.items():
        assert {c[0] for c in contents} == {SETTINGS.seeds.index(key[0])}
        if key[3:] == simple.PRIMARY:
            assert contents == seen_before[key] and len(contents) == 1
    again = run.evaluate(study, rewired, small_run, "global_ridge", "abc")
    assert decision == again and set(decision["outcomes"]) == {"a", "b"}
    # The stored base is the simple method itself, fitted on the same folds.
    rows = run.load_rows(small_run / "network_scores", (1,))
    base = run.event_means(rows, 2)["base|1%|0.25", "all"]
    fitted = run.event_means(run.load_rows(small_run / "simple", (1,)), 2)[
        "global_ridge|1%|0.25", "all"
    ]
    assert base == pytest.approx(fitted, rel=1e-5)
    with pytest.raises(ValueError, match="another base"):
        run.train_networks(study, rewired, small_run, "idw", True)


def test_changed_code_or_inputs_are_refused(small_run, monkeypatch):
    run.guard(small_run / "x", small_run, ("matched",), SETTINGS)
    run.guard(small_run / "x", small_run, ("matched",), SETTINGS)
    with pytest.raises(ValueError, match="another settings"):
        run.guard(small_run / "x", small_run, ("matched",), replace(SETTINGS, stride=12))
    (small_run / "inputs" / "inputs.json").write_text("{ }", encoding="utf-8")
    with pytest.raises(ValueError, match="another inputs"):
        run.guard(small_run / "x", small_run, ("matched",), SETTINGS)


def test_changed_decision_rules_are_refused_after_freezing(small_run, monkeypatch):
    record = dict(inputs_sha256=run.digest(small_run / "inputs" / "inputs.json"))
    record["code_sha256"] = run.code_hashes(run.FROZEN_CODE)
    run.FROZEN.write_text(json.dumps(record), encoding="utf-8")
    assert run.frozen(small_run) == record
    record["code_sha256"]["matched_run"] = "0"
    run.FROZEN.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="code changed"):
        run.frozen(small_run)


def test_scoring_requires_committed_code(monkeypatch):
    outputs = iter([" M src/urban_flood_stgnn/matched.py"])
    monkeypatch.setattr(
        run.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=next(outputs))
    )
    with pytest.raises(ValueError, match="commit these files"):
        run.committed()


def test_xgboost_never_changes_device_silently(monkeypatch):
    x = np.random.default_rng(0).random((50, 3))
    params = dict(n_estimators=2, max_depth=2)
    stuck = xgb(params, 7, 1)
    monkeypatch.setattr(simple, "xgb", lambda *a: stuck)
    assert simple.boosted(params, 7, simple.Settings(threads=1), x, x[:, 0]) is stuck
    monkeypatch.setattr(stuck, "set_params", lambda **k: stuck)
    with pytest.raises(RuntimeError, match="not on cuda"):
        simple.boosted(params, 7, simple.Settings(threads=1, device="cuda"), x, x[:, 0])


def test_scoring_waits_for_the_approval_of_amendments(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "PROTOCOL", "protocol.md")
    outputs = iter(["", "", "abc"])
    monkeypatch.setattr(
        run.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=next(outputs))
    )
    (tmp_path / "protocol.md").write_text("Emenda (à espera de aprovação)", encoding="utf-8")
    with pytest.raises(ValueError, match="not approved"):
        run.committed()
    (tmp_path / "protocol.md").write_text("Emenda (aprovada)", encoding="utf-8")
    assert run.committed() == "abc"


def test_prepared_inputs_are_hashed_and_checked(tmp_path, monkeypatch):
    study = make_study()
    data, raw, folder = tmp_path / "data", tmp_path / "raw", tmp_path / "run"
    data.mkdir()
    (data / "manifest.json").write_text("{}", encoding="utf-8")
    folds = tmp_path / "folds.json"
    folds.write_text("{}", encoding="utf-8")
    ids = np.array([f"drain_{i}" for i in range(10)] + [f"surface_{i}" for i in range(64)])
    graphs = {n: replace(g, node_ids=ids) for n, g in study.graphs.items()}
    monkeypatch.setattr(run, "load_cases", lambda _: (study.cases, graphs))
    monkeypatch.setattr(run, "read_folds", lambda *_: FOLDS)
    levels = {k: dict(v) for k, v in study.levels.items()}
    levels["grid_1", 7]["10%"] = levels["grid_1", 7]["10%"] | (np.arange(74) == DEAD)
    monkeypatch.setattr(run, "sensor_levels", lambda _, seed: levels["grid_1", seed])
    recorded = tmp_path / "sensors.json"
    sets = {
        f"{n}|{k[:-1]}|{s}": np.flatnonzero(levels["grid_1", s][k]).tolist()
        for n in graphs
        for s in SETTINGS.seeds
        for k in ("1%", "10%")
    }
    recorded.write_text(json.dumps(dict(sets=sets)), encoding="utf-8")
    for number in (1, 2):
        train = raw / f"Model_{number}" / "train"
        train.mkdir(parents=True)
        for file, count in (("1d_nodes_static.csv", 10), ("2d_nodes_static.csv", 64)):
            lines = [f"{i},{i * 100},{i * 7 % 13}" for i in reversed(range(count))]
            text = "\n".join(["node_idx,position_x,position_y", *lines])
            (train / file).write_text(text, encoding="utf-8")
    report = run.prepare(data, raw, folds, folder, SETTINGS, recorded)
    assert report["without_depth"] == {"grid_1": 1, "grid_2": 0}
    assert report["dropped_sensors"]["grid_1|7"] == [f"surface_{DEAD - 10}"]
    assert not any(v for k, v in report["dropped_sensors"].items() if k != "grid_1|7")
    assert min(report["networks"]["grid_2|7"]["moved"].values()) >= 0.8
    loaded, rewired = run.open_study(data, folds, folder, SETTINGS)
    assert [loaded.levels[n, 7]["10%"][DEAD] for n in ("grid_1", "grid_2")] == [False, True]
    np.testing.assert_allclose(loaded.coordinates["grid_1"][3], [300 * 0.3048, 21 % 13 * 0.3048])
    np.testing.assert_array_equal(rewired["grid_2", 7], rewire(graphs["grid_2"], 7)[0].edge_index)
    with pytest.raises(ValueError, match="already prepared"):
        run.prepare(data, raw, folds, folder, SETTINGS, recorded)
    path = folder / "inputs" / "rains.npz"
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="changed after"):
        run.open_study(data, folds, folder, SETTINGS)
    (raw / "Model_1" / "train" / "1d_nodes_static.csv").write_text(
        "node_idx,position_x,position_y\n0,1,1", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="no coordinates"):
        run.prepare(data, raw, folds, tmp_path / "other", SETTINGS, recorded)


def test_sensors_on_nodes_without_depth_stop_the_study():
    def change(cases, rains, levels):
        levels["grid_1", 7]["10%"][DEAD] = True

    with pytest.raises(ValueError, match="without depth"):
        make_study(change)
