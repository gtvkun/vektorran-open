"""Beam management (``docs/specs/beam_management.md``): codebook gains, reporting, analog constraint, beam-aware
SINR, beam failure detection/recovery, blockage, engine integration and bit-exactness.

PT-BR: Gestão de feixes (``docs/specs/beam_management.md``): ganhos do codebook, report, restrição analógica, SINR
com feixes, detecção/recuperação de falha de feixe, bloqueio, integração com o motor e exatidão bit a bit.
"""

from __future__ import annotations

import copy
import warnings
from typing import Any

import numpy as np
import pytest

from vektorran.antenna.tr38901 import Tr38901Panel
from vektorran.beam.codebook import (
    MarkovBlockage,
    beam_grid,
    beam_weights,
    bs_beam_gains_db,
    quantize_l1_rsrp,
)
from vektorran.beam.scheduler import RoundRobinBeams, synthetic_view
from vektorran.core.config import load_scenario
from vektorran.core.engine import Simulator
from vektorran.testing import assert_contracts

PANEL = {"m": 4, "n": 8, "p": 2, "weighting": "element"}
CELLS = [[0.0, 0.0, 10.0], [200.0, 0.0, 10.0]]
UES = [[60.0, -30.0, 1.5], [80.0, 25.0, 1.5], [40.0, 5.0, 1.5], [120.0, -10.0, 1.5]]


def _bm(**kw: Any) -> dict[str, Any]:
    d: dict[str, Any] = {
        "codebook": {
            "n_az": 8,
            "n_zen": 2,
            "az_min_deg": -52.5,
            "az_max_deg": 52.5,
            "zen_min_deg": 95,
            "zen_max_deg": 110,
        },
        "ssb_period_ms": 5,
        "report": {"period_slots": 40, "delay_slots": 0, "quantize": False},
        "failure": {"enabled": False},
    }
    for k, v in kw.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            d[k] = {**d[k], **v}
        else:
            d[k] = v
    return d


def _scenario(bm: dict[str, Any] | None, cells: list | None = None, ues: list | None = None, **extra: Any) -> dict:
    cells = CELLS if cells is None else cells
    d: dict[str, Any] = {
        "name": "bm_test",
        "extends": "minimal",
        "simulation": {"n_slots": 20, "numerology": 3},
        "carrier": {"fc_ghz": 28.0, "bandwidth_mhz": 50, "bs_tx_power_dbm": 35},
        "deployment": {
            "name": "explicit",
            "params": {
                "cell_pos_m": cells,
                "cell_azimuth_deg": [0.0 if c[0] <= 0 else 180.0 for c in cells],
                "ue_pos_m": UES if ues is None else ues,
            },
        },
        "antenna": {"name": "tr38901_panel", "params": dict(PANEL)},
        "results": {"record": False},
    }
    if bm is not None:
        d["beam_management"] = bm
    for k, v in extra.items():
        d[k] = v
    return d


def _sim(bm: dict[str, Any] | None, seed: int = 1, **kw: Any) -> Simulator:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Simulator(_scenario(bm, **kw), seed=seed)


# ============================================================================ config / configuração
def test_no_section_is_the_default_path():
    cfg = load_scenario("minimal")
    assert cfg.beam_management is None
    assert "beam_management" not in cfg.resolved()
    assert all(path != "beam_management.scheduler" for path, _, _ in cfg.components())
    assert Simulator("minimal", seed=1).bm is None


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        ({"ssb_period_ms": 7}, "ssb_period_ms"),
        ({"codebook": {"n_az": 16, "n_zen": 5}}, "L_max"),
        ({"codebook": {"n_az": 2, "n_zen": 1}, "n_rf_chains": 3}, "n_rf_chains"),
    ],
)
def test_config_checks(bad, match):
    with pytest.raises(ValueError, match=match):
        load_scenario(_scenario(_bm(**bad)))


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        ({"antenna": "sector_simple"}, "tr38901_panel"),
        ({"link": "ul"}, "downlink"),
        ({"phy": {"max_layers": 2}, "carrier": {"fc_ghz": 28.0, "bandwidth_mhz": 50, "n_tx": 2}}, "SISO"),
    ],
)
def test_unsupported_combinations(extra, match):
    with pytest.raises(ValueError, match=match):
        _sim(_bm(), **extra)


def test_catalog_scenario_runs():
    sim = Simulator("3gpp_umi_fr2", seed=3, overrides={"deployment.params.ue_per_cell": 2})
    assert sim.info.n_rb == 66 and sim.info.numerology == 3
    assert sim.bm is not None and sim.bm.n_beams == 32
    res = sim.run(12)
    s = res.summary
    for key in ("beam_switch_rate_hz", "beam_failure_rate_hz", "beam_misalignment_db", "mean_ue_tput_mbps"):
        assert np.isfinite(s[key]), key
    assert s["mean_ue_tput_mbps"] > 0


# ============================================================================ codebook / codebook
def test_grid_order_and_single_beam_axis():
    th, ph = beam_grid(3, 2, -30, 30, 95, 115)
    np.testing.assert_allclose(ph[:3], [-30, 0, 30])
    np.testing.assert_allclose(th, [95, 95, 95, 115, 115, 115])
    th1, ph1 = beam_grid(1, 1, -20, 40, 90, 100)
    np.testing.assert_allclose([th1[0], ph1[0]], [95, 10])


def test_peak_gain_closed_form():
    """At its own direction every beam has the element gain + 10log10(E') (E' = 32 co-polarized elements).

    PT-BR: Na própria direção todo feixe tem o ganho do elemento + 10log10(E') (E' = 32 elementos co-polarizados).
    """
    panel = Tr38901Panel(PANEL)
    th, ph = beam_grid(8, 4, -52.5, 52.5, 95, 125)
    w, sel = beam_weights(panel, th, ph)
    assert sel.sum() == 32
    orient = np.zeros((1, 3))
    g = bs_beam_gains_db(panel, th[None, :], ph[None, :], orient, w, sel)[0]  # [NB dirs, NB beams]
    elem = panel.element_gain_db(th, ph)
    np.testing.assert_allclose(np.diag(g), elem + 10 * np.log10(32), atol=1e-9)
    # each direction: its own beam is the best / PT: cada direção: o próprio feixe é o melhor
    assert np.array_equal(np.argmax(g, axis=1), np.arange(th.size))
    # the same gain from the panel's public API with the beam weights (fixed_beam weighting)
    # PT: o mesmo ganho pela API pública do painel com os pesos do feixe (ponderação fixed_beam)
    for b in (0, 13, 31):
        fb = Tr38901Panel({**PANEL, "weighting": "fixed_beam", "beam_theta_deg": th[b], "beam_phi_deg": ph[b]})
        ref = fb.gain_db(th[None, :], ph[None, :], orient)[0]
        np.testing.assert_allclose(g[:, b], ref, atol=1e-9)


def test_l1_rsrp_quantization():
    q = quantize_l1_rsrp(np.array([[-50.3, -53.0, -80.0, -120.0]]))
    np.testing.assert_allclose(q, [[-51.0, -53.0, -79.0, -81.0]])  # 7+4 bits / PT: 7+4 bits
    np.testing.assert_allclose(quantize_l1_rsrp(np.array([[-30.0], [-150.0]]))[:, 0], [-44.0, -140.0])


def test_markov_blockage_statistics():
    blk = MarkovBlockage((1, 4000), 0.2, 1.8, 20.0)
    rng = np.random.default_rng(0)
    mask = np.ones((1, 4000), dtype=bool)
    frac = []
    for _ in range(400):
        blk.step(1e-3, rng, mask)
        frac.append(blk.state.mean())
    assert abs(np.mean(frac) - 0.1) < 0.01
    assert np.all(blk.factor_lin()[blk.state] == pytest.approx(0.01))
    blk.step(1e-3, rng, np.zeros_like(mask))
    assert not blk.state.any()


# ============================================================================ beam scheduler / escalonador de feixes
@pytest.mark.parametrize("name", ["round_robin", "max_weight", "external"])
def test_beam_scheduler_contracts(name):
    assert_contracts("beam_scheduler", name)


def test_round_robin_cycles_over_beams_with_demand():
    rr = RoundRobinBeams()
    rr.reset(None)  # type: ignore[arg-type]
    v = synthetic_view(n_cells=1, n_ues=6, n_beams=8, seed=0)
    v.serving_beam = np.array([1, 1, 4, 6, 6, 6])
    v.demand[:] = True
    v.retx[:] = False
    seq = [int(rr.select(s, v, np.random.default_rng(0))[0, 0]) for s in range(6)]
    assert seq == [1, 4, 6, 1, 4, 6]
    v.n_rf = 2
    assert sorted(rr.select(6, v, np.random.default_rng(0))[0].tolist()) == [1, 4]


# ============================================================================ engine / motor
def test_selected_beam_is_the_exhaustive_optimum():
    """Ideal P1 (no error, no delay): after the first report the serving beam is the argmax of an exhaustive search
    of the beam gains of the serving link.

    PT-BR: P1 ideal (sem erro, sem atraso): após o primeiro report o feixe servidor é o argmax de uma busca exaustiva
    dos ganhos de feixe do enlace servidor.
    """
    sim = _sim(_bm())
    sim.step()
    bm = sim.bm
    serv = sim.ues.serving_cell
    u = np.arange(sim.info.n_ues)
    panel = sim.antenna
    exhaustive = np.empty((u.size, bm.n_beams))
    for b in range(bm.n_beams):
        w = np.zeros(panel.n_elements, dtype=complex)
        w[bm.sel] = bm.w[:, b]
        g = panel.gain_db(sim.links.theta_deg, sim.links.phi_deg, sim.cell_orientation_deg, weights=w)
        exhaustive[:, b] = g[serv, u]
    assert np.array_equal(bm.serving_beam, np.argmax(exhaustive, axis=1))
    assert np.array_equal(bm.serving_beam, bm.best_beam[serv, u])
    # the large-scale antenna gain of every link is that of its best beam
    # PT: o ganho de antena de grande escala de todo enlace é o do seu melhor feixe
    np.testing.assert_allclose(sim.links.antenna_gain_db[serv, u], exhaustive.max(axis=1), atol=1e-9)


def test_analog_constraint_one_beam_per_cell_and_slot():
    sim = _sim(_bm())
    for _ in range(12):
        rep = sim.step()
        act = rep.extra["beam"]["active"]
        sched = np.asarray(rep.ue["scheduled"], dtype=bool)
        assert sched.any()
        serv = rep.ue["serving_cell"]
        for u in np.flatnonzero(sched):
            assert rep.ue["serving_beam"][u] == act[serv[u], 0]
    assert rep.extra["beam"]["violations"] == 0


def test_two_rf_chains_serve_two_beams():
    sim = _sim(_bm(n_rf_chains=2), mac={"scheduler": "round_robin"})
    seen = 0
    for _ in range(8):
        rep = sim.step()
        sched = np.asarray(rep.ue["scheduled"], dtype=bool)
        for c in range(sim.info.n_cells):
            beams = set(rep.ue["serving_beam"][sched & (rep.ue["serving_cell"] == c)].tolist())
            assert beams <= set(rep.extra["beam"]["active"][c].tolist())
            assert len(beams) <= 2
            seen = max(seen, int((rep.extra["beam"]["active"][c] >= 0).sum()))
    assert seen == 2
    # before the allocation the RBs are split in two contiguous blocks between the two beams
    # PT: antes da alocação os RBs são divididos em dois blocos contíguos entre os dois feixes
    sim.begin_slot()
    slots = sim._rxp.default_slot[0]
    n = sim.info.n_rb
    assert np.array_equal(slots, (np.arange(n) * 2) // n)


def test_sinr_uses_the_actual_beams():
    """Signal through the serving beam, interference through the beam each other cell points (flat channel).

    PT-BR: Sinal pelo feixe servidor, interferência pelo feixe que cada outra célula aponta (canal plano).
    """
    sim = _sim(_bm(scheduler="external"))
    bm = sim.bm
    sim.step()
    for cmd in ([0], [7], [10]):
        bm.scheduler.set_beams(1, cmd)
        ctx = sim.begin_slot()
        serv = sim.ues.serving_cell
        u = np.arange(sim.info.n_ues)
        rx = sim.links.rx_rb_mw
        act = bm.active[:, 0]
        assert act[1] == cmd[0]
        s, i = sim._rxp.signal_interference(serv, None)
        s_ref = rx[serv, u] * bm.rel_lin[serv, u, bm.serving_beam]
        other = 1 - serv
        i_ref = rx[other, u] * bm.rel_lin[other, u, act[other]]
        np.testing.assert_allclose(s[:, 0], s_ref, rtol=1e-12)
        np.testing.assert_allclose(i[:, 0], i_ref, rtol=1e-9)
        sim.end_slot(sim.scheduler.allocate(ctx))


def test_one_beam_codebook_matches_a_fixed_beam_antenna():
    """A one-beam codebook = the fixed_beam panel without beam management (same physics, same KPIs).

    PT-BR: Um codebook de um feixe = o painel fixed_beam sem gestão de feixes (mesma física, mesmos KPIs).
    """
    one = _bm(
        codebook={"n_az": 1, "n_zen": 1, "az_min_deg": 0, "az_max_deg": 0, "zen_min_deg": 100, "zen_max_deg": 100}
    )
    fixed = {"name": "tr38901_panel", "params": {**PANEL, "weighting": "fixed_beam", "beam_theta_deg": 100.0}}
    a = _sim(one).run(20).summary
    b = _sim(None, antenna=fixed).run(20).summary
    for k in ("mean_ue_tput_mbps", "mean_wideband_sinr_db", "mean_effective_sinr_db"):
        assert a[k] == pytest.approx(b[k], rel=1e-9), k
    assert a["beam_misalignment_db"] == 0.0


def test_bfd_and_recovery_timing():
    """Q_out above any SINR: an indication every BFD period → failure at the max_count-th indication, recovery
    ``recovery_delay`` later, the UE unschedulable meanwhile (TS 38.321 §5.17).

    PT-BR: Q_out acima de qualquer SINR: uma indicação a cada período de BFD → falha na max_count-ésima indicação,
    recuperação ``recovery_delay`` depois, o UE não escalonável nesse meio tempo (TS 38.321 §5.17).
    """
    f = {
        "enabled": True,
        "q_out_db": 200.0,
        "max_count": 3,
        "detection_timer": 2,
        "recovery_delay_ms": 2.0,
        "candidate_rsrp_dbm": -300.0,
    }
    sim = _sim(_bm(failure=f), cells=CELLS[:1], ues=UES[:2])
    bm = sim.bm
    period = bm.bfd_period  # 5 ms SSB = 40 slots at mu = 3 / PT: 5 ms de SSB = 40 slots com mu = 3
    assert period == 40 and bm.recovery_delay == 16
    rec = []
    for _ in range(5 * period + 1):
        rep = sim.step()
        rec.append(rep.ue["beam_recovery"].copy())
        assert not np.any(rep.ue["scheduled"] & rep.ue["beam_recovery"])
    rec = np.array(rec)
    t_fail = 2 * period
    assert not rec[:t_fail].any()
    assert rec[t_fail : t_fail + bm.recovery_delay].all()
    assert not rec[t_fail + bm.recovery_delay : 5 * period].any()
    assert rec[5 * period].all()  # three more indications (3P, 4P, 5P) / PT: mais três indicações
    s = sim.summary()
    assert bm.kpi["failures"] == 4 and s["beam_recoveries"] == 2.0


def test_bfd_counter_resets_when_the_timer_expires():
    """An isolated indication is forgotten after beamFailureDetectionTimer: no failure.

    PT-BR: Uma indicação isolada é esquecida após o beamFailureDetectionTimer: nenhuma falha.
    """
    f = {"enabled": True, "q_out_db": -300.0, "max_count": 2, "detection_timer": 1}
    sim = _sim(_bm(failure=f), cells=CELLS[:1], ues=UES[:1])
    bm = sim.bm
    p = bm.bfd_period
    for slot in range(4 * p + 1):
        bm.cfg.failure.q_out_db = 200.0 if slot in (0, 2 * p) else -300.0
        sim.step()
    assert bm.kpi["failures"] == 0
    bm.cfg.failure.q_out_db = 200.0
    for _ in range(2 * p + 1):
        sim.step()
    assert bm.kpi["failures"] == 1


def test_no_candidate_counts_a_recovery_failure():
    f = {"enabled": True, "q_out_db": 200.0, "max_count": 1, "candidate_rsrp_dbm": 100.0, "recovery_timer_ms": 10.0}
    sim = _sim(_bm(failure=f), cells=CELLS[:1], ues=UES[:1])
    for _ in range(120):
        rep = sim.step()
    assert rep.ue["beam_recovery"].all()
    assert sim.bm.kpi["recovery_failures"] >= 1 and sim.bm.kpi["recoveries"] == 0
    assert sim.summary()["beam_outage_frac"] > 0.9


def test_mobility_causes_beam_switches_and_misalignment():
    mob = {"name": "linear", "params": {"speed_kmh": 120.0}}
    bm = _bm(report={"period_slots": 80, "delay_slots": 8})
    moving = _sim(bm, mobility=mob, simulation={"n_slots": 20, "numerology": 3, "ls_update_distance_m": 0.2})
    moving.run(1600)
    s = moving.summary()
    assert s["beam_switch_rate_hz"] > 0
    assert s["beam_misalignment_db"] > 0
    static = _sim(bm)
    static.run(200)
    assert static.summary()["beam_switch_rate_hz"] == 0
    assert static.summary()["beam_misalignment_db"] == 0


def test_blockage_lowers_throughput_and_is_reproducible():
    blk = {"mean_blocked_ms": 2.0, "mean_unblocked_ms": 2.0, "loss_db": 30.0, "links": "all"}
    a = _sim(_bm(blockage=blk), seed=4).run(240).summary
    a2 = _sim(_bm(blockage=blk), seed=4).run(240).summary
    b = _sim(_bm(), seed=4).run(240).summary
    assert a == a2
    assert 0.2 < a["beam_blocked_frac"] < 0.8
    assert a["mean_ue_tput_mbps"] < b["mean_ue_tput_mbps"]


def test_p2_refinement_and_ue_beams_run():
    bm = _bm(p2_period_slots=8, ue_beams={"n": 4, "n_az": 4, "orientation": "random"})
    sim = _sim(bm, mobility={"name": "linear", "params": {"speed_kmh": 60.0}})
    sim.run(60)
    b = sim.bm
    serv = sim.ues.serving_cell
    u = np.arange(sim.info.n_ues)
    assert np.array_equal(b.ue_beam, b.ue_best_beam[serv, u])  # P3 ideal / PT: P3 ideal
    gain = sim.links.antenna_gain_db[serv, u]
    np.testing.assert_allclose(gain, b.best_db[serv, u] + b.ue_best_db[serv, u], atol=1e-9)


def test_beam_fields_in_results():
    d = _scenario(_bm())
    d["results"] = {"record": True, "ue_fields": ["served_bits", "serving_beam", "beam_misalignment_db"]}
    sim = Simulator(d, seed=1)
    ds = sim.run(6).dataset
    assert ds is not None and "ue_serving_beam" in ds and "ue_beam_misalignment_db" in ds
    assert (ds["ue_serving_beam"].values >= 0).all()


def test_explicit_allocation_outside_the_active_beam_is_misaligned_not_rejected():
    sim = _sim(_bm(scheduler="external"), cells=CELLS[:1], ues=UES[:2])
    sim.step()
    bm = sim.bm
    target = int(bm.serving_beam[0])
    other = (target + 3) % bm.n_beams
    bm.scheduler.set_beams(0, [other])
    ctx = sim.begin_slot()
    assert not ctx.eligible_base[0]
    alloc = copy.deepcopy(sim.scheduler.allocate(ctx))
    alloc.rb_owner[0, :] = 0
    alloc.mcs[:] = -1
    alloc.layers[:] = 1
    alloc.modcod[:] = -1
    alloc.is_retx[:] = False
    alloc.tbs_bits[:] = 0
    alloc.tbs_bits[0] = 1000
    alloc.tbs_bits[1:] = 0
    rep = sim.end_slot(alloc)
    assert rep.extra["beam"]["violations"] == 1
    assert rep.ue["sinr_eff_db"][0] < ctx.sinr_est_db[0].mean()


# ============================================================================ RL / RL
def test_beam_select_action_commands_the_agent_cell():
    pytest.importorskip("gymnasium")
    from vektorran.rl.env import VektorRanEnv

    over = {
        "beam_management": _bm(scheduler="external", codebook={"n_az": 1, "n_zen": 4}),
        "simulation.numerology": 3,
        "carrier.fc_ghz": 28.0,
        "carrier.bandwidth_mhz": 50,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = VektorRanEnv("drl_small", action={"name": "beam_select"}, episode_slots=6, warmup_slots=2, overrides=over)
    env.reset(seed=3)
    space = env.action_space
    assert set(space.spaces) == {"sched", "beam"}
    assert space["beam"].nvec.tolist() == [5]
    act = env.core.neutral()
    assert space.contains(act)
    act["beam"] = np.array([2])
    _, r, _, _, _ = env.step(act)
    assert np.isfinite(r)
    sim = env.core.sim
    assert sim.bm.active[0, 0] == 2  # applied in the next decision slot / PT: aplicado no próximo slot de decisão
    act["beam"] = np.array([4])  # = n_beams: back to the fallback / PT: = n_beams: volta à reserva
    env.step(act)
    assert 0 not in sim.bm.scheduler._cmd


def test_beam_select_contracts():
    pytest.importorskip("gymnasium")
    assert_contracts("action", "beam_select")
