"""CSI (CQI by BLER target) and link adaptation with OLLA (csi_harq_la.md §3, §5)."""

from __future__ import annotations

import numpy as np
import pytest

from vektorran.core.interfaces import CsiReport, SinrMeasurement
from vektorran.phy.abstraction.component import EsmAbstraction
from vektorran.phy.abstraction.curveset import load_curveset
from vektorran.phy.cqi import (
    CqiMapper,
    default_subband_size,
    differential_decode,
    differential_encode,
    subband_index,
)
from vektorran.phy.csi_3gpp import CqiCsi
from vektorran.phy.la_olla import OllaLinkAdaptation
from vektorran.phy.tables import CQI_TO_MODCOD, MCS_TO_MODCOD, tbs
from vektorran.testing import assert_contracts
from vektorran.testing.fixtures import make_csi, make_info

CURVES = load_curveset()


def _flat(info, sinr_db: np.ndarray) -> SinrMeasurement:  # type: ignore[no-untyped-def]
    s = 10 ** (np.asarray(sinr_db, dtype=float) / 10)
    return SinrMeasurement(slot=0, sinr_rb_lin=np.repeat(s[:, None], info.n_rb, axis=1))


# ----------------------------------------------------------------------------- helpers
def test_subband_layout_and_differential_c4() -> None:
    assert default_subband_size(23) is None and default_subband_size(24) == 4
    assert default_subband_size(73) == 8 and default_subband_size(273) == 16
    sb, size = subband_index(10, 4)
    assert list(size) == [4, 4, 2] and sb[-1] == 2
    code = differential_encode(np.array([[8, 9, 12, 5]]), np.array([8]))
    assert code.tolist() == [[0, 1, 2, 3]]
    assert differential_decode(code, np.array([8])).tolist() == [[8, 9, 10, 7]]
    assert differential_decode(np.array([[3, 2]]), np.array([0])).tolist() == [[0, 2]]


def test_cqi_mapping_q1_q2_q4() -> None:
    mapper = CqiMapper(CURVES, 1)
    n_rb = 20
    n_re = 132 * n_rb
    th = CURVES.snr_at_bler(CQI_TO_MODCOD[1][1:], n_re, 0.1)  # γ_th(1..15)
    g = np.array([(th[6] + th[7]) / 2, th[0] - 1.0, th[14] + 5.0])  # between th(7), th(8); below th(1); top
    s = np.repeat(10 ** (g[:, None] / 10), n_rb, axis=1)
    cqi, _, _ = mapper.cqi_matrix(s, None)
    assert cqi.tolist() == [7, 0, 15]
    x = np.linspace(-15, 35, 201)
    cqi, _, _ = mapper.cqi_matrix(np.repeat(10 ** (x[:, None] / 10), n_rb, axis=1), None)
    assert np.all(np.diff(cqi) >= 0) and cqi[0] == 0 and cqi[-1] == 15


@pytest.mark.parametrize("table", [1, 2])
def test_cqi_meets_bler_target_q3(table: int) -> None:
    """The reported CQI's modcod has BLER ≤ 10 % at the true SINR (and CQI+1 would not)."""
    mapper = CqiMapper(CURVES, table)
    rng = np.random.default_rng(table)
    n_u, n_rb = 300, 16
    # frequency-selective SINR around a random mean
    mean_db = rng.uniform(-10, 30, n_u)
    s = 10 ** (mean_db[:, None] / 10) * rng.exponential(1.0, (n_u, n_rb))
    cqi, _, _ = mapper.cqi_matrix(s, None)
    link = EsmAbstraction()
    mask = np.ones((n_u, n_rb, 1), dtype=bool)
    ok = cqi > 0
    mc = CQI_TO_MODCOD[table][cqi]
    eff = link.effective_sinr(s[..., None], mask, np.where(ok, mc, 0))
    p = link.bler(eff, np.where(ok, mc, 0), np.full(n_u, 132 * n_rb))
    assert np.all(p[ok] <= 0.1 + 1e-9)
    up = ok & (cqi < 15)
    mc_up = CQI_TO_MODCOD[table][np.minimum(cqi + 1, 15)]
    eff_up = link.effective_sinr(s[..., None], mask, mc_up)
    assert np.all(link.bler(eff_up, mc_up, np.full(n_u, 132 * n_rb))[up] > 0.1)
    # Monte Carlo decoding with the reported modcods: empirical BLER ≤ target
    draws = np.random.default_rng(7)
    acks = np.stack([link.decode(p[ok], draws) for _ in range(40)])
    assert 1 - acks.mean() <= 0.1


# ----------------------------------------------------------------------------- CSI component
def test_contracts_csi() -> None:
    assert_contracts("csi", CqiCsi)


def test_report_timing_c1() -> None:
    info = make_info(n_ues=4, n_rb=8)
    csi = CqiCsi(period_slots=5, delay_slots=2, offset_mode="zero")
    csi.reset(info)
    levels = {0: 0.0, 5: 20.0, 10: 5.0}
    seen = {}
    for t in range(12):
        csi.measure(t, _flat(info, np.full(4, levels.get(t, -30.0))))
        seen[t] = csi.available(t)
    assert not seen[1].valid.any() and np.all(seen[1].cqi_wb == 1)
    assert seen[2].valid.all() and np.all(seen[2].age_slots == 2)
    cqi_t0 = seen[2].cqi_wb.copy()
    assert np.array_equal(seen[6].cqi_wb, cqi_t0) and np.all(seen[6].age_slots == 6)
    assert np.all(seen[7].age_slots == 2) and np.all(seen[7].cqi_wb > cqi_t0)
    assert np.all(seen[11].age_slots == 6) and seen[11].sinr_eff_db is None  # t=10 arrives at 12


def test_staggered_offsets_and_perfect_c2() -> None:
    info = make_info(n_ues=6, n_rb=8)
    csi = CqiCsi(period_slots=3, delay_slots=0)
    csi.reset(info)
    assert csi.offset.tolist() == [0, 1, 2, 0, 1, 2]
    csi.measure(0, _flat(info, np.full(6, 10.0)))
    assert csi.available(0).valid.tolist() == [True, False, False, True, False, False]
    perf = CqiCsi(mode="perfect", period_slots=40, delay_slots=10)
    perf.reset(info)
    for t, lvl in ((0, 0.0), (1, 25.0)):
        perf.measure(t, _flat(info, np.full(6, lvl)))
        r = perf.available(t)
        assert r.valid.all() and np.all(r.age_slots == 0)
        assert np.allclose(r.sinr_rb_lin, 10 ** (lvl / 10)) and np.allclose(r.sinr_eff_db, lvl, atol=1e-6)


def test_flat_subbands_c3_and_selective() -> None:
    info = make_info(n_ues=3, n_rb=52)
    csi = CqiCsi(delay_slots=0, period_slots=1)
    csi.reset(info)
    assert csi.subband_size == 4 and csi.n_subbands == 13
    csi.measure(0, _flat(info, np.array([-3.0, 8.0, 17.0])))
    r = csi.available(0)
    assert r.cqi_sb.shape == (3, 13) and r.subband_size_rb == 4
    assert np.all(r.cqi_sb == r.cqi_wb[:, None])
    # one strong sub-band: its CQI is higher (by at most +2 after the differential)
    s = np.full((3, 52), 10**0.5)
    s[:, :4] = 10**2.0
    csi.measure(1, SinrMeasurement(slot=1, sinr_rb_lin=s))
    r = csi.available(1)
    assert np.all(r.cqi_sb[:, 0] == r.cqi_wb + 2) and np.all(r.cqi_sb[:, 1:] <= r.cqi_wb[:, None])
    nodiff = CqiCsi(delay_slots=0, period_slots=1, subband_differential=False)
    nodiff.reset(info)
    nodiff.measure(1, SinrMeasurement(slot=1, sinr_rb_lin=s))
    assert np.all(nodiff.available(1).cqi_sb[:, 0] > r.cqi_wb + 2)
    small = CqiCsi()
    small.reset(make_info(n_rb=8))
    assert small.subband_size is None


# ----------------------------------------------------------------------------- link adaptation
def test_contracts_la() -> None:
    assert_contracts("link_adaptation", OllaLinkAdaptation)


def test_olla_steps_l1_to_l4_l6() -> None:
    info = make_info(n_ues=3)
    la = OllaLinkAdaptation()
    la.reset(info)
    assert la.s_up_db == pytest.approx(0.055556, abs=1e-6)  # L1
    la.update(np.array([0]), np.array([False]), np.array([True]))
    assert la.offset_db[0] == pytest.approx(-0.5)
    la.update(np.array([0]), np.array([True]), np.array([True]))
    assert la.offset_db[0] == pytest.approx(-0.444444, abs=1e-6)  # L2
    seq = [True] * 9 + [False]
    la.update(np.ones(10, dtype=int), np.array(seq), np.ones(10, dtype=bool))  # duplicates, in order
    assert la.offset_db[1] == pytest.approx(0.0, abs=1e-9)  # L3
    for _ in range(200):
        la.update(np.array([2]), np.array([True]), np.array([True]))
    assert la.offset_db[2] == pytest.approx(10.0)  # L4
    before = la.offset_db.copy()
    la.update(np.arange(3), np.array([False, False, True]), np.zeros(3, dtype=bool))
    assert np.array_equal(la.offset_db, before)  # L6
    la.reset_offset(np.array([2]))
    assert la.offset_db[2] == 0.0


def test_mcs_selection_l7() -> None:
    n_rb = 52  # TBS(MCS 10) > TBS(MCS 9) here (at 10 PRB they tie and the more robust one wins)
    info = make_info(n_ues=1, n_rb=n_rb)
    assert tbs(n_rb, 10) > tbs(n_rb, 9)
    la = OllaLinkAdaptation(selection="threshold")
    la.reset(info)
    n_re = 132 * n_rb
    th = CURVES.snr_at_bler(MCS_TO_MODCOD[1][[10, 11]], n_re, 0.1)
    g = (th[0] + th[1]) / 2
    csi = make_csi(info, np.full((1, n_rb), 10 ** (g / 10)))
    rbs = np.ones((1, n_rb), dtype=bool)
    assert la.select(csi, rbs, np.ones(1, dtype=int))[0] == 10
    la_b = OllaLinkAdaptation()
    la_b.reset(info)
    assert la_b.select(csi, rbs, np.ones(1, dtype=int))[0] == 10
    dec = la_b.decide(csi, rbs, np.ones(1, dtype=int))
    assert dec.modcod[0] == MCS_TO_MODCOD[1][10] and dec.tbs_bits[0] > 0


@pytest.mark.parametrize(("n_rb", "diff"), [(20, True), (24, False), (52, False)])
def test_la_from_cqi_reports_meets_target(n_rb: int, diff: bool) -> None:
    """Without the (optimistic) 2-bit differential, γ_th(CQI) is a lower bound of the true SINR,
    so the chosen MCS meets the BLER target at the true SINR."""
    info = make_info(n_ues=40, n_rb=n_rb)
    csi = CqiCsi(delay_slots=0, period_slots=1, subband_differential=diff)
    la, link = OllaLinkAdaptation(), EsmAbstraction()
    for c in (csi, la, link):
        c.reset(info)
    rng = np.random.default_rng(5)
    g_db = rng.uniform(-4, 28, info.n_ues)  # above the MCS-0 threshold (CQI 1 has a lower rate than MCS 0)
    csi.measure(0, _flat(info, g_db))
    r = csi.available(0)
    rbs = np.ones((info.n_ues, info.n_rb), dtype=bool)
    dec = la.decide(r, rbs, np.ones(info.n_ues, dtype=int))
    est = la.rb_estimates(r, np.ones(info.n_ues, dtype=int))
    assert est.sinr_db.shape == (info.n_ues, info.n_rb) and np.all(np.isfinite(est.sinr_db))
    ok = r.cqi_wb > 0
    assert np.all(dec.mcs[~ok] == -1) and np.all(dec.tbs_bits[~ok] == 0)  # CQI 0 → no new data
    p = link.bler(np.asarray(g_db), dec.modcod, np.full(info.n_ues, 132 * info.n_rb), tbs_bits=dec.tbs_bits)
    assert np.all(p[ok] <= 0.1 + 1e-9)
    # lowest_mcs policy keeps CQI-0 UEs schedulable
    la2 = OllaLinkAdaptation(cqi0_policy="lowest_mcs")
    la2.reset(info)
    assert np.all(la2.decide(r, rbs, np.ones(info.n_ues, dtype=int)).mcs >= 0)
    # ideal_sinr reports: estimate from the unquantized effective SINR
    ideal = CqiCsi(mode="ideal_sinr", delay_slots=0, period_slots=1)
    ideal.reset(info)
    ideal.measure(0, _flat(info, g_db))
    est2 = la.rb_estimates(ideal.available(0), np.ones(info.n_ues, dtype=int))
    assert np.allclose(est2.sinr_db[:, 0], g_db, atol=1e-6)


def test_cqi0_policy() -> None:
    info = make_info(n_ues=2, n_rb=8)
    csi = CqiCsi(delay_slots=0, period_slots=1)
    csi.reset(info)
    csi.measure(0, _flat(info, np.array([-25.0, 10.0])))
    r = csi.available(0)
    assert r.cqi_wb.tolist()[0] == 0 and r.cqi_wb[1] > 0
    rbs = np.ones((2, 8), dtype=bool)
    for policy, first in (("ineligible", -1), ("lowest_mcs", 0)):
        la = OllaLinkAdaptation(cqi0_policy=policy)
        la.reset(info)
        dec = la.decide(r, rbs, np.ones(2, dtype=int))
        assert dec.mcs[0] == first and (dec.tbs_bits[0] == 0) == (first < 0) and dec.mcs[1] > 0
        est = la.rb_estimates(r, np.ones(2, dtype=int))
        assert np.all(est.mcs[0] == first) and np.all((est.bits[0] == 0) == (first < 0))


def test_olla_converges_l5() -> None:
    """AWGN, CSI biased +3 dB: first-tx BLER → 10 % and Δ → ≈ −3 dB."""
    n_u, n_rb = 8, 10
    info = make_info(n_ues=n_u, n_rb=n_rb)
    la, link = OllaLinkAdaptation(), EsmAbstraction()
    la.reset(info)
    link.reset(info)
    rng = np.random.default_rng(11)
    g_true = rng.uniform(0.0, 20.0, n_u)
    csi = make_csi(info, np.repeat(10 ** ((g_true[:, None] + 3.0) / 10), n_rb, axis=1))
    rbs = np.ones((n_u, n_rb), dtype=bool)
    layers = np.ones(n_u, dtype=int)
    ues = np.arange(n_u)
    n_slots, tail = 5000, 2000
    fails = np.zeros(n_u)
    offs = np.zeros(n_u)
    for t in range(n_slots):
        dec = la.decide(csi, rbs, layers)
        p = link.bler(g_true, dec.modcod, np.full(n_u, 132 * n_rb), tbs_bits=dec.tbs_bits)
        ack = link.decode(p, rng)
        la.update(ues, ack, np.ones(n_u, dtype=bool))
        if t >= n_slots - tail:
            fails += ~ack
            offs += la.offset_db
    bler = fails.sum() / (tail * n_u)
    assert 0.08 <= bler <= 0.12
    mean_off = offs / tail
    assert abs(mean_off.mean() + 3.0) <= 0.5
    assert np.all(np.abs(mean_off + 3.0) <= 1.0)  # per UE: within the MCS granularity


def test_engine_end_to_end() -> None:
    from vektorran import Simulator

    sim = Simulator(
        "minimal",
        overrides={
            "simulation.n_slots": 40,
            "phy.csi": {"name": "cqi", "params": {"delay_slots": 2, "period_slots": 5}},
            "phy.link_abstraction": "miesm",
            "phy.link_adaptation": "olla",
        },
    )
    res = sim.run(40)
    last = sim.step()
    assert np.all(np.isfinite(last.ue["bler"])) and np.all((last.ue["bler"] >= 0) & (last.ue["bler"] <= 1))
    assert last.ue["served_bits"].sum() > 0
    sched = last.ue["scheduled"]
    assert np.all(last.ue["mcs"][sched] >= 0) and np.all(last.ue["mcs"][sched] <= 28)
    assert res.summary


def test_cqi_report_without_cqi_raises() -> None:
    info = make_info()
    la = OllaLinkAdaptation()
    la.reset(info)
    bare = CsiReport(ri=np.ones(info.n_ues), age_slots=np.zeros(info.n_ues), valid=np.ones(info.n_ues, bool))
    with pytest.raises(ValueError):
        la.select(bare, np.ones((info.n_ues, info.n_rb), bool), np.ones(info.n_ues))


def test_olla_anti_windup_unit() -> None:
    """At the top MCS an ACK does not raise Δ; at MCS 0 a NACK does not lower it."""
    info = make_info(n_ues=3, n_rb=10)
    la = OllaLinkAdaptation()
    la.reset(info)
    g = np.array([60.0, -20.0, 10.0])  # top MCS, MCS 0, middle
    csi = make_csi(info, np.repeat(10 ** (g[:, None] / 10), info.n_rb, axis=1))
    dec = la.decide(csi, np.ones((3, info.n_rb), dtype=bool), np.ones(3, dtype=int))
    top = la._cand[-1]
    assert dec.mcs[0] == top and dec.mcs[1] == 0 and 0 < dec.mcs[2] < top
    assert np.array_equal(la.last_mcs, dec.mcs)
    ues = np.arange(3)
    for _ in range(50):
        la.update(ues, np.array([True, False, True]), np.ones(3, dtype=bool))
    assert la.offset_db[0] == 0.0 and la.offset_db[1] == 0.0
    assert la.offset_db[2] == pytest.approx(50 * la.s_up_db)
    la.update(ues, np.array([False, True, False]), np.ones(3, dtype=bool))  # the other direction still moves
    assert la.offset_db[0] == pytest.approx(-0.5) and la.offset_db[1] == pytest.approx(la.s_up_db)
    off = OllaLinkAdaptation(anti_windup=False)
    off.reset(info)
    off.decide(csi, np.ones((3, info.n_rb), dtype=bool), np.ones(3, dtype=int))
    for _ in range(300):
        off.update(np.array([0]), np.array([True]), np.array([True]))
    assert off.offset_db[0] == pytest.approx(off.params.offset_max_db)  # windup without the guard


def test_olla_offset_stable_rma() -> None:
    """3gpp_rma (many UEs at the top MCS): with anti-windup the mean OLLA offset stops drifting."""
    from vektorran import Simulator

    sim = Simulator("3gpp_rma", seed=1, overrides={"deployment.params.n_rings": 1})
    mean = []
    for _ in range(300):
        sim.step()
        mean.append(float(sim.la.offset_db.mean()))
    assert abs(mean[-1] - mean[149]) < 0.1  # ≈ 0.28 dB drift without the guard
    assert np.all(sim.la.offset_db < 0.5 * sim.la.params.offset_max_db)  # ≈ 9.7 dB without


@pytest.mark.parametrize("mu", [0, 1, 3])
def test_default_csi_delay_is_4ms(mu) -> None:
    """Default delay = n_CSI_ref = 4·2^μ slots (TS 38.214 §5.2.2.5); explicit delay_slots wins."""
    info = make_info(n_ues=2, n_rb=8, numerology=mu)
    csi = CqiCsi(period_slots=1, offset_mode="zero")
    csi.reset(info)
    assert csi._delay == 4 * 2**mu
    csi.measure(0, _flat(info, np.full(2, 10.0)))
    assert not csi.available(4 * 2**mu - 1).valid.any()
    assert csi.available(4 * 2**mu).valid.all()
    explicit = CqiCsi(period_slots=1, delay_slots=3)
    explicit.reset(info)
    assert explicit._delay == 3


# ----------------------------------------------------------------------------- fast paths (PERF-02/03)
# Fast paths that must give exactly the values of the reference formulation.
# PT: Caminhos rápidos que devem dar exatamente os valores da formulação de referência.
@pytest.mark.parametrize("sort_rows", [True, False])
def test_miesm_rows_multi_equals_esm_rows(sort_rows: bool) -> None:
    """``miesm_rows_multi`` (shared MI, reduceat min/max) == ``esm_rows`` per Qm and grouping.

    PT-BR: ``miesm_rows_multi`` (MI partilhada, mín/máx por reduceat) == ``esm_rows`` por Qm e agrupamento.
    """
    from vektorran.phy.abstraction.esm import esm_rows, miesm_rows_multi

    rng = np.random.default_rng(3)
    n, n_rows = 500, 37
    vals = rng.exponential(8.0, n) * (rng.random(n) > 0.05)
    rows = rng.integers(0, n_rows, n)
    rows = np.sort(rows) if sort_rows else rows
    rows2 = rows // 3
    qms = np.array([2, 4, 6, 4])
    out = miesm_rows_multi(vals, [(rows, n_rows), (rows2, n_rows // 3 + 1)], qms)
    for res, (r, k) in zip(out, [(rows, n_rows), (rows2, n_rows // 3 + 1)], strict=True):
        for j, q in enumerate(qms):
            ref = esm_rows(vals, r, k, "miesm", qm_row=np.full(k, q))
            assert np.array_equal(res[:, j], ref, equal_nan=True)


def test_curveset_interval_equals_searchsorted() -> None:
    """The arithmetic SNR-interval index equals the searchsorted one (grid points and edges too).

    PT-BR: O índice aritmético do intervalo de SNR é igual ao do searchsorted (também nos pontos da grade e nas
    bordas).
    """
    s = CURVES.snr_db
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.uniform(s[0], s[-1], 5000), s, np.nextafter(s, -np.inf), np.nextafter(s, np.inf)])
    xc = np.clip(x, s[0], s[-1])
    ref = np.clip(np.searchsorted(s, xc, side="right") - 1, 0, s.size - 2)
    assert np.array_equal(CURVES._interval(xc), ref)


@pytest.mark.parametrize(
    "params", [{}, {"esm": "eesm"}, {"selection": "threshold", "size_interp": True}, {"estimate": "cqi"}]
)
def test_olla_decide_is_row_wise(params: dict) -> None:
    """LA rows are independent: deciding a subset of the UEs gives the same rows (only the
    UEs with RBs are evaluated).

    PT-BR: As linhas da LA são independentes: decidir um subconjunto dos UEs dá as mesmas linhas (apenas os UEs com RBs
    são avaliados).
    """
    info = make_info(n_cells=3, n_ues=30, n_rb=48)
    rng = np.random.default_rng(1)
    la = OllaLinkAdaptation(params)
    la.reset(info)
    la.offset_db[:] = rng.uniform(-3, 3, info.n_ues)
    csi = make_csi(info, rng.exponential(20.0, (info.n_ues, info.n_rb)))
    csi.cqi_wb = rng.integers(1, 16, info.n_ues).astype(np.int16)
    csi.cqi_sb = rng.integers(0, 16, (info.n_ues, 12)).astype(np.int16)
    csi.subband_size_rb = 4
    rbs = rng.random((info.n_ues, info.n_rb)) < 0.3
    layers = np.ones(info.n_ues, dtype=np.int8)
    full = la.decide(csi, rbs, layers)
    keep = rng.random(info.n_ues) < 0.5
    part = la.decide(csi, rbs & keep[:, None], layers)
    for f in ("mcs", "tbs_bits", "modcod"):
        assert np.array_equal(np.asarray(getattr(part, f))[keep], np.asarray(getattr(full, f))[keep])
    assert np.all(np.asarray(part.mcs)[~keep] == -1)


@pytest.mark.parametrize("scheduler", ["proportional_fair", "round_robin", "fls"])
def test_metric_scheduler_cells_mask(scheduler: str) -> None:
    """``allocate(ctx, cells=mask)`` gives the masked cells exactly the rows of a full call
    and leaves the other cells empty.

    PT-BR: ``allocate(ctx, cells=mask)`` dá às células da máscara exatamente as linhas de uma chamada completa e deixa
    as outras células vazias.
    """
    import copy

    from vektorran import Simulator

    sim = Simulator("minimal_dense", seed=3, overrides={"mac.scheduler": scheduler, "results.record": False})
    rng = np.random.default_rng(0)
    for _ in range(12):
        ctx = sim.begin_slot()
        mask = rng.random(sim.info.n_cells) < 0.5
        # copies: stateful rules (e.g. round robin) advance their state in each allocate
        # PT: cópias: regras com estado (p.ex. round robin) avançam o estado a cada allocate
        part = copy.deepcopy(sim.scheduler).allocate(ctx, cells=mask)
        by_idx = copy.deepcopy(sim.scheduler).allocate(ctx, cells=np.flatnonzero(mask))
        full = sim.scheduler.allocate(ctx)
        um = mask[np.asarray(ctx.serving_cell)]
        assert np.array_equal(part.rb_owner[mask], full.rb_owner[mask])
        assert np.all(part.rb_owner[~mask] == -1)
        for f in ("mcs", "tbs_bits", "layers", "modcod", "is_retx"):
            assert np.array_equal(np.asarray(getattr(part, f))[um], np.asarray(getattr(full, f))[um])
        assert np.array_equal(by_idx.rb_owner, part.rb_owner)
        sim.end_slot(full)
