"""Classic scheduling rules (``docs/specs/schedulers.md`` §3–4) and the DRL hooks (``rl.md`` §4)."""

from dataclasses import replace

import numpy as np
import pytest

from vektorran.core.interfaces import QosArrays
from vektorran.mac.proportional_fair import ProportionalFair
from vektorran.mac.round_robin import RoundRobin
from vektorran.mac.rules.channel import AlphaFair, BlindEqualThroughput, GeneralizedPF, MaxCI
from vektorran.mac.rules.external import FEATURES, ScoreScheduler, WeightedRuleScheduler
from vektorran.mac.rules.fls import FLS
from vektorran.mac.rules.qos import MLWDF, ExpPF, ExpRule, LogRule
from vektorran.testing import assert_contracts
from vektorran.testing.fixtures import make_context, make_info

RULES = {
    "max_ci": MaxCI,
    "gpf": GeneralizedPF,
    "alpha_fair": AlphaFair,
    "bet": BlindEqualThroughput,
    "mlwdf": MLWDF,
    "exp_pf": ExpPF,
    "exp_rule": ExpRule,
    "log_rule": LogRule,
    "fls": FLS,
    "score": ScoreScheduler,
    "weighted": WeightedRuleScheduler,
}


def _make(cls, info, **params):
    s = cls(params)
    s.reset(info)
    return s


@pytest.mark.parametrize("name", sorted(RULES))
def test_contracts(name):
    res = assert_contracts("scheduler", name)
    warn = [str(r) for r in res if not r.passed]
    assert not warn, "\n".join(warn)
    assert RULES[name].card.status == "tested"
    assert RULES[name].card.references and RULES[name].card.description


# ----------------------------------------------------------------------------- hand cases
def _hand_ctx(r, avg, **kw):
    """1 cell, len(avg) UEs, r [U,B] bits/slot, R̄ [U] bits/slot, full buffer, high SINR."""
    r = np.asarray(r, dtype=float)
    n_u, n_b = r.shape
    info = make_info(n_cells=1, n_ues=n_u, n_rb=n_b)
    ctx = make_context(info, seed=0, buffer_bits=np.full(n_u, np.inf), sinr_db_range=(15.0, 20.0))
    T = info.slot_duration_s
    return replace(ctx, bits_per_rb=r, rate_rb_bps=r / T, avg_tput_bps=np.asarray(avg, dtype=float) / T, **kw), info


HAND_R = [[100.0, 50.0], [80.0, 80.0]]
HAND_AVG = [100.0, 20.0]


@pytest.mark.parametrize(
    ("cls", "params", "expected", "owners"),
    [
        (MaxCI, {}, [[100, 50], [80, 80]], [0, 1]),
        (ProportionalFair, {}, [[1, 0.5], [4, 4]], [1, 1]),
        (GeneralizedPF, {"alpha": 1.0, "beta": 0.0}, None, [0, 1]),
        (AlphaFair, {"alpha": 2.0}, [[0.01, 0.005], [0.2, 0.2]], [1, 1]),
        (BlindEqualThroughput, {}, [[0.01, 0.01], [0.05, 0.05]], [1, 1]),
    ],
)
def test_hand_case_3_1(cls, params, expected, owners):
    ctx, info = _hand_ctx(HAND_R, HAND_AVG)
    s = _make(cls, info, **params)
    m = np.broadcast_to(s.metric(ctx), (2, 2))
    if expected is not None:
        np.testing.assert_allclose(m, expected, rtol=1e-9)
    a = s.allocate(ctx)
    assert a.rb_owner[0].tolist() == owners


def _qos_ctx():
    ctx, info = _hand_ctx([[100.0, 100.0], [100.0, 100.0]], [100.0, 100.0])
    q = QosArrays.default(2)
    q = replace(q, pdb_s=np.array([0.1, 0.3]), per=np.array([0.01, 1e-6]), is_rt=np.array([True, True]))
    return replace(ctx, qos=q, hol_delay_s=np.array([0.05, 0.01])), info


@pytest.mark.parametrize(
    ("cls", "m0", "m1"),
    [(MLWDF, 2.3026, 0.4605), (LogRule, 1.2809, 0.2364), (ExpRule, 3.7605, 1.0923)],
)
def test_hand_case_3_2(cls, m0, m1):
    ctx, info = _qos_ctx()
    s = _make(cls, info)
    m = np.broadcast_to(s.metric(ctx), (2, 2))
    np.testing.assert_allclose(m[:, 0], [m0, m1], rtol=1e-4, atol=1e-4)  # spec rounds to 4 digits
    assert s.allocate(ctx).rb_owner[0].tolist() == [0, 0]


def test_hand_case_exp_pf():
    ctx, info = _qos_ctx()
    a = np.array([-np.log(0.01) / 0.1, -np.log(1e-6) / 0.3])
    aw = a * np.array([0.05, 0.01])
    chi = aw.mean()
    expected = np.exp((aw - chi) / (1 + np.sqrt(chi)))  # r/R̄ = 1
    m = _make(ExpPF, info).metric(ctx)
    np.testing.assert_allclose(m[:, 0], expected, rtol=1e-9)
    assert m[0, 0] > m[1, 0]


# ----------------------------------------------------------------------------- properties
def _sum_bits(ctx, a):
    c, b = np.nonzero(a.rb_owner >= 0)
    return float(ctx.bits_per_rb[a.rb_owner[c, b], b].sum())


def test_max_ci_maximizes_sum_rate_static():
    info = make_info(n_cells=3, n_ues=15, n_rb=10)
    for seed in range(10):
        ctx = make_context(info, seed=seed, buffer_bits=np.full(info.n_ues, np.inf), sinr_db_range=(5.0, 25.0))
        a = _make(MaxCI, info, buffer_aware=False).allocate(ctx)
        best = sum(ctx.bits_per_rb[ctx.serving_cell == c].max(axis=0).sum() for c in range(info.n_cells))
        assert _sum_bits(ctx, a) == pytest.approx(best)
        for other in (ProportionalFair, RoundRobin, BlindEqualThroughput):
            assert _sum_bits(ctx, _make(other, info, buffer_aware=False).allocate(ctx)) <= best + 1e-9


def _flat_ctx(n_u=4, n_b=6):
    info = make_info(n_cells=1, n_ues=n_u, n_rb=n_b)
    ctx = make_context(info, seed=1, buffer_bits=np.full(n_u, np.inf), sinr_db_range=(15.0, 20.0))
    bits = np.repeat(np.array([400.0, 200.0, 100.0, 50.0])[:n_u, None], n_b, axis=1)  # static, flat
    return replace(ctx, bits_per_rb=bits, rate_rb_bps=bits / info.slot_duration_s), info


@pytest.mark.parametrize("cls", [ProportionalFair, RoundRobin])
def test_time_fairness_static_flat_channel(cls):
    """PF on a static flat channel and RR give every UE the same share of slots (Jain ≈ 1)."""
    ctx, info = _flat_ctx()
    T, tc = info.slot_duration_s, 100.0
    s = _make(cls, info, buffer_aware=False)
    avg = np.full(info.n_ues, 1.0)
    share = np.zeros(info.n_ues)
    for t in range(3000):
        a = s.allocate(replace(ctx, slot=t, avg_tput_bps=avg))
        n = a.n_rb()
        share += n
        served = (ctx.bits_per_rb * a.ue_rb_mask(ctx.serving_cell)).sum(axis=1)
        avg = (1 - 1 / tc) * avg + (served / T) / tc
    frac = share / share.sum()
    jain = frac.sum() ** 2 / (len(frac) * (frac**2).sum())
    assert jain > 0.999 and np.all(np.abs(frac - 0.25) < 0.01), frac


@pytest.mark.parametrize("cls", [MLWDF, ExpPF, ExpRule, LogRule])
def test_delay_rules_favour_large_hol(cls):
    ctx, info = _hand_ctx([[100.0] * 4, [100.0] * 4], [100.0, 100.0])
    q = replace(QosArrays.default(2), pdb_s=np.full(2, 0.1), per=np.full(2, 1e-2), is_rt=np.ones(2, bool))
    ctx = replace(ctx, qos=q, hol_delay_s=np.array([0.01, 0.08]))
    a = _make(cls, info).allocate(ctx)
    assert np.all(a.rb_owner[0] == 1)
    # PF alone cannot tell them apart (ties → lowest index)
    assert np.all(_make(ProportionalFair, info).allocate(ctx).rb_owner[0] == 0)


# ----------------------------------------------------------------------------- FLS
def test_fls_f1_deadline_quota():
    info = make_info(n_cells=1, n_ues=1, n_rb=4)  # μ=0: 10 slots per 10 ms frame
    q = replace(QosArrays.default(1), pdb_s=np.array([0.04]), is_rt=np.array([True]))
    s = _make(FLS, info)
    s._init(1)
    for k in range(4):
        ctx = replace(make_context(info, slot=10 * k, buffer_bits=np.array([32000.0 - 8000.0 * k])), qos=q)
        if k:
            s._taken[:] = 8000.0  # served integrally during the previous frame
        s._upper(ctx)
        s._frame = k
        assert s.quota_bits[0] == pytest.approx(8000.0)  # 1000 bytes per frame


def test_fls_rt_quota_served_first_and_consumed():
    ctx, info = _hand_ctx([[100.0] * 4, [400.0] * 4], [100.0, 100.0])
    q = replace(QosArrays.default(2), pdb_s=np.array([0.04, 0.3]), is_rt=np.array([True, False]))
    ctx = replace(ctx, qos=q, buffer_bits=np.array([8000.0, np.inf]))
    s = _make(FLS, info)
    a = s.allocate(ctx)
    assert a.n_rb()[0] >= 1  # PF alone would give everything to UE1 (4x better)
    assert np.all(_make(ProportionalFair, info).allocate(ctx).rb_owner[0] == 1)
    assert s.quota_bits[0] == pytest.approx(max(2000.0 - a.tbs_bits[0], 0.0))


def test_fls_f2_without_rt_equals_pf():
    info = make_info()
    fls, pf = _make(FLS, info), _make(ProportionalFair, info)
    for slot in range(25):
        ctx = make_context(info, seed=slot, slot=slot)
        a, b = fls.allocate(ctx), pf.allocate(ctx)
        assert np.array_equal(a.rb_owner, b.rb_owner) and np.array_equal(a.tbs_bits, b.tbs_bits)


# ----------------------------------------------------------------------------- DRL hooks
def _same(a, b):
    return all(
        np.array_equal(getattr(a, f), getattr(b, f))
        for f in ("rb_owner", "mcs", "layers", "tbs_bits", "is_retx", "modcod", "harq_proc", "tb_id")
    )


@pytest.mark.parametrize("shape", ["none", "ue", "ue_rb"])
def test_score_neutral_equals_pf_bitwise(shape):
    for info in (make_info(), make_info(n_cells=21, n_ues=210, n_rb=50)):
        sc, pf = _make(ScoreScheduler, info), _make(ProportionalFair, info)
        for slot in range(10):
            ctx = make_context(info, seed=100 + slot, slot=slot)
            if shape == "ue":
                ctx.extra["scores"] = np.zeros(info.n_ues)
            elif shape == "ue_rb":
                ctx.extra["scores"] = np.zeros((info.n_ues, info.n_rb))
            assert np.array_equal(sc.metric(ctx), pf.metric(ctx))
            assert _same(sc.allocate(ctx), pf.allocate(ctx))


def test_score_modulates_and_raw():
    ctx, info = _hand_ctx(HAND_R, HAND_AVG)
    s = _make(ScoreScheduler, info)
    s.set_scores(np.array([1.0, -1.0]))  # exp(3)·1 vs exp(-3)·4 → UE0 everywhere
    assert s.allocate(ctx).rb_owner[0].tolist() == [0, 0]
    ctx.extra["scores"] = np.array([[0.0, 0.9], [0.5, 0.0]])
    raw = _make(ScoreScheduler, info, score_map="raw")
    assert raw.allocate(ctx).rb_owner[0].tolist() == [1, 0]
    ctx.extra["scores"] = np.array([np.nan, 0.0])
    with pytest.raises(ValueError):
        s.allocate(ctx)
    ctx.extra["scores"] = np.zeros(3)
    with pytest.raises(ValueError):
        s.allocate(ctx)


def test_weighted_reproduces_pf_and_max_ci():
    info = make_info(n_cells=3, n_ues=30, n_rb=12)
    w_pf = [1.0, -1.0, 0, 0, 0, 0, 0]
    w_ci = [1.0, 0, 0, 0, 0, 0, 0]
    for slot in range(10):
        ctx = make_context(info, seed=slot, slot=slot)
        assert _same(_make(WeightedRuleScheduler, info).allocate(ctx), _make(ProportionalFair, info).allocate(ctx))
        ctx.extra["weights"] = np.asarray(w_ci)
        assert _same(_make(WeightedRuleScheduler, info).allocate(ctx), _make(MaxCI, info).allocate(ctx))
        ctx.extra["weights"] = np.tile(w_pf, (info.n_ues, 1))  # per-UE weights [U,F]
        assert _same(_make(WeightedRuleScheduler, info).allocate(ctx), _make(ProportionalFair, info).allocate(ctx))
    assert len(FEATURES) == 7


def test_weighted_mlwdf_form():
    """w = (1, −1, 1, 0, 1, 0, 1): log M = log(r/R̄ · (W+w0) · (1/τ) · (−ln δ)) ≈ M-LWDF (all UEs)."""
    ctx, info = _qos_ctx()
    s = _make(WeightedRuleScheduler, info, weights=[1.0, -1.0, 1.0, 0.0, 1.0, 0.0, 1.0], hol_offset_s=1e-12)
    m = np.exp(s.metric(ctx))
    ref = np.broadcast_to(_make(MLWDF, info, rt_only=False).metric(ctx), m.shape)
    np.testing.assert_allclose(m, ref, rtol=1e-6)


def test_exp_log_default_constants():
    """a_u = a_coeff/τ_u without the 0.99 factor; EXP a_coeff = 6, LOG a_coeff = 5, c = 1.1
    (Sadiq, Madan, Sampath 2009; Piro et al. 2011)."""
    assert ExpRule.Params().a_coeff == 6.0 and ExpRule.Params().c == 1.0
    assert LogRule.Params().a_coeff == 5.0 and LogRule.Params().c == 1.1
