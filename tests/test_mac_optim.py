"""Per-slot MILP scheduler (``docs/specs/schedulers.md`` §7.1, tests O2–O5); skipped without ``[optim]``."""

import sys

import numpy as np
import pytest

from vektorran.mac.optim import MissingExtraError, require_cvxpy


def test_o5_missing_extra_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "cvxpy", None)  # import cvxpy -> ImportError
    with pytest.raises(MissingExtraError, match=r"\[optim\]"):
        require_cvxpy()
    from vektorran.mac.optim.milp import solve_milp_slot

    with pytest.raises(MissingExtraError):
        solve_milp_slot(np.ones((2, 2)), np.ones(2))


cvxpy = pytest.importorskip("cvxpy")

from vektorran.mac.optim.milp import MilpSlotScheduler, min_rule_value, rate_levels, solve_milp_slot  # noqa: E402
from vektorran.mac.proportional_fair import ProportionalFair  # noqa: E402
from vektorran.mac.rules.channel import MaxCI  # noqa: E402
from vektorran.testing import assert_contracts  # noqa: E402
from vektorran.testing.fixtures import make_context, make_info  # noqa: E402


def test_contracts():
    res = assert_contracts("scheduler", "optim_milp_slot")
    assert not [r for r in res if not r.passed]


def test_rate_levels_are_achievable_values():
    bits = np.array([[10.0, 20.0, 30.0, 0.0], [5.0, 5.0, 5.0, 5.0]])
    lev = rate_levels(bits, 2)
    assert lev[0].tolist() == [10.0, 30.0] and lev[1].tolist() == [5.0, 0.0]


def test_o2_flat_rates_equal_max_ci():
    rng = np.random.default_rng(0)
    for _ in range(5):
        per_ue = rng.choice([50.0, 100.0, 150.0, 200.0], size=4)
        bits = np.repeat(per_ue[:, None], 6, axis=1)
        res = solve_milp_slot(bits, np.ones(4))
        assert res.objective == pytest.approx(6 * per_ue.max())


def _random_instance(rng, n=4, b=6):
    bits = rng.choice([0.0, 30.0, 60.0, 90.0, 120.0], size=(n, b))
    w = rng.uniform(0.2, 1.0, n)
    need = np.where(rng.random(n) < 0.5, rng.uniform(50, 400, n), np.inf)
    return bits, w, need


def _rule_owner(metric):
    m = np.where(np.isfinite(metric), metric, -np.inf)
    return np.where(np.isfinite(m.max(axis=0)), m.argmax(axis=0), -1)


def test_o3_o4_milp_upper_bounds_heuristics_and_lp_bounds_milp():
    rng = np.random.default_rng(1)
    for _ in range(25):
        bits, w, need = _random_instance(rng)
        free = solve_milp_slot(bits, w, n_levels=8)  # O3: same objective, no buffer rows
        assert free.status == "optimal"
        for metric in (bits, bits * w[:, None]):  # Max C/I and PF-like (w = 1/R̄)
            assert free.objective >= min_rule_value(bits, _rule_owner(metric), w) - 1e-6
        milp = solve_milp_slot(bits, w, need, n_levels=8)
        lp = solve_milp_slot(bits, w, need, n_levels=8, relax=True)
        assert milp.status == "optimal"
        assert lp.objective >= milp.objective - 1e-6  # O4
        assert free.objective >= milp.objective - 1e-6
        # the solution respects the model (levels supported on every RB, buffer + one RB)
        own = milp.owner
        for u in np.unique(own[own >= 0]):
            assert np.all(bits[u, own == u] >= milp.level_bits[u])
            if np.isfinite(need[u]):
                assert milp.level_bits[u] * np.sum(own == u) <= need[u] + bits[u].max() + 1e-6


def test_scheduler_beats_pf_on_its_objective():
    info = make_info(n_cells=2, n_ues=8, n_rb=6)
    s = MilpSlotScheduler({"buffer_aware": False})
    s.reset(info)
    for seed in range(3):
        ctx = make_context(info, seed=seed, buffer_bits=np.full(info.n_ues, np.inf))
        a = s.allocate(ctx)
        pf = ProportionalFair({"buffer_aware": False})
        pf.reset(info)
        b = pf.allocate(ctx)
        w = 1.0 / (ctx.avg_tput_bps + 1e-9)
        for c, res in s.last_results.items():
            ues = np.flatnonzero(ctx.serving_cell == c)
            wl = w[ues] / w[ues].max()
            local = {int(u): i for i, u in enumerate(ues)}
            own_pf = np.array([local.get(int(u), -1) for u in b.rb_owner[c]])
            assert res.objective >= min_rule_value(ctx.bits_per_rb[ues], own_pf, wl) - 1e-6
        assert (a.rb_owner >= 0).all()


def test_sum_rate_weights_match_max_ci_on_flat_channel():
    info = make_info(n_cells=1, n_ues=4, n_rb=5)
    ctx = make_context(info, seed=3, buffer_bits=np.full(4, np.inf), sinr_db_range=(10.0, 20.0))
    flat = np.repeat(np.array([100.0, 300.0, 200.0, 50.0])[:, None], 5, axis=1)
    ctx.bits_per_rb = flat
    ctx.rate_rb_bps = flat / info.slot_duration_s
    s = MilpSlotScheduler({"weights": "sum_rate", "buffer_aware": False})
    s.reset(info)
    m = MaxCI({"buffer_aware": False})
    m.reset(info)
    assert np.array_equal(s.allocate(ctx).rb_owner, m.allocate(ctx).rb_owner)
