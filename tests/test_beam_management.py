"""Beam management (``docs/specs/beam_management.md``): codebook gains, reporting, analog constraint, beam-aware
SINR, beam failure detection/recovery, blockage, engine integration and bit-exactness.

PT-BR: Gerenciamento de feixes (``docs/specs/beam_management.md``): ganhos do codebook, relatório, restrição analógica,
SINR com feixes, detecção/recuperação de falha de feixe, bloqueio, integração com o motor e exatidão bit a bit.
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
    g = bs_beam_gains_db(panel, th[None, :], ph[None, :], orient, w, sel)[0]  # [dirs, beams] / PT: [direções, feixes]
    elem = panel.element_gain_db(th, ph)
    np.testing.assert_allclose(np.diag(g), elem + 10 * np.log10(32), atol=1e-9)
    # each direction: its own beam is the best
    # PT: cada direção: o próprio feixe é o melhor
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

    PT-BR: P1 ideal (sem erro, sem atraso): após o primeiro relatório o feixe servidor é o argmax de uma busca exaustiva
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
    # PT: o ganho de antena de larga escala de todo enlace é o do seu melhor feixe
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

    PT-BR: Um codebook de um feixe = o painel fixed_beam sem gerenciamento de feixes (mesma física, mesmos KPIs).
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


NO_REPORTS = {"period_slots": 10**6, "delay_slots": 0, "quantize": False}


def _misalign(sim: Simulator) -> None:
    """Point every UE's serving beam at its worst beam (reports off: only beam recovery can fix it).

    PT-BR: Aponta o feixe servidor de todo UE para o seu pior feixe (relatórios desligados: apenas a recuperação de
    feixe pode corrigi-lo).
    """
    bm = sim.bm
    serv = np.asarray(sim.ues.serving_cell, dtype=np.int64)
    u = np.arange(sim.info.n_ues)
    bm.serving_beam[:] = np.argmin(bm.gain_db[serv, u], axis=1)
    bm._reports.clear()
    bm._fver += 1


def test_bfd_and_recovery_timing():
    """Q_out above any SINR and a misaligned serving beam: an indication every BFD period → beam failure at the
    max_count-th indication, recovery on the best beam ``recovery_delay`` later, the UE unschedulable meanwhile
    (TS 38.321 §5.17); later indications on the best beam are coverage failures (no recovery).

    PT-BR: Q_out acima de qualquer SINR e um feixe servidor desalinhado: uma indicação a cada período de BFD →
    falha de feixe na max_count-ésima indicação, recuperação no melhor feixe ``recovery_delay`` depois, o UE não
    escalonável nesse meio tempo (TS 38.321 §5.17); indicações seguintes no melhor feixe são falhas de cobertura
    (sem recuperação).
    """
    f = {
        "enabled": True,
        "q_out_db": 200.0,
        "max_count": 3,
        "detection_timer": 2,
        "recovery_delay_ms": 2.0,
        "candidate_rsrp_dbm": -300.0,
    }
    sim = _sim(_bm(failure=f, report=NO_REPORTS), cells=CELLS[:1], ues=UES[:2])
    bm = sim.bm
    period = bm.bfd_period  # 5 ms SSB = 40 slots at mu = 3 / PT: 5 ms de SSB = 40 slots com mu = 3
    assert period == 40 and bm.recovery_delay == 16
    rec = [sim.step().ue["beam_recovery"].copy()]
    _misalign(sim)
    for _ in range(5 * period):
        rep = sim.step()
        rec.append(rep.ue["beam_recovery"].copy())
        assert not np.any(rep.ue["scheduled"] & rep.ue["beam_recovery"])
    rec = np.array(rec)
    t_fail = 2 * period
    assert not rec[:t_fail].any()
    assert rec[t_fail : t_fail + bm.recovery_delay].all()
    assert not rec[t_fail + bm.recovery_delay :].any()
    serv = sim.ues.serving_cell
    u = np.arange(sim.info.n_ues)
    assert np.array_equal(bm.serving_beam, bm.best_beam[serv, u])  # recovered on the best beam / PT: melhor feixe
    s = sim.summary()
    assert bm.kpi["failures"] == 2 and s["beam_recoveries"] == 2.0
    assert bm.kpi["coverage_failures"] == 2  # third indication on the best beam (5P) / PT: no melhor feixe (5P)


def test_aligned_link_below_qout_is_a_coverage_failure():
    """Every check below Q_out but the serving beam is the best one: no beam failure, no outage.

    PT-BR: Toda verificação abaixo de Q_out mas o feixe servidor é o melhor: nenhuma falha de feixe, nenhuma
    indisponibilidade.
    """
    f = {"enabled": True, "q_out_db": 200.0, "max_count": 2, "detection_timer": 2}
    sim = _sim(_bm(failure=f), cells=CELLS[:1], ues=UES[:2])
    sim.run(4 * sim.bm.bfd_period)
    s = sim.summary()
    assert sim.bm.kpi["failures"] == 0 and s["beam_outage_frac"] == 0.0
    assert s["beam_coverage_failure_rate_hz"] > 0


def test_bfd_counter_resets_when_the_timer_expires():
    """An isolated indication is forgotten after beamFailureDetectionTimer: no failure.

    PT-BR: Uma indicação isolada é esquecida após o beamFailureDetectionTimer: nenhuma falha.
    """
    f = {"enabled": True, "q_out_db": -300.0, "max_count": 2, "detection_timer": 1}
    sim = _sim(_bm(failure=f, report=NO_REPORTS), cells=CELLS[:1], ues=UES[:1])
    bm = sim.bm
    p = bm.bfd_period
    sim.step()
    _misalign(sim)
    for slot in range(1, 4 * p + 1):
        bm.cfg.failure.q_out_db = 200.0 if slot == 2 * p else -300.0
        sim.step()
    assert bm.kpi["failures"] == 0
    bm.cfg.failure.q_out_db = 200.0
    for _ in range(2 * p + 1):
        sim.step()
    assert bm.kpi["failures"] == 1


def test_no_candidate_ends_in_radio_link_failure_and_reestablishment():
    """No candidate above rsrp-ThresholdSSB: at beamFailureRecoveryTimer expiry the UE declares RLF, re-establishes
    on the best SSB and leaves the recovery (no UE stuck in recovery).

    PT-BR: Nenhum candidato acima do rsrp-ThresholdSSB: na expiração do beamFailureRecoveryTimer o UE declara RLF,
    se restabelece no melhor SSB e sai da recuperação (nenhum UE preso em recuperação).
    """
    f = {"enabled": True, "q_out_db": 200.0, "max_count": 1, "candidate_rsrp_dbm": 100.0, "recovery_timer_ms": 10.0}
    sim = _sim(_bm(failure=f, report=NO_REPORTS), cells=CELLS[:1], ues=UES[:1])
    bm = sim.bm
    sim.step()
    _misalign(sim)
    rec = [sim.step().ue["beam_recovery"][0] for _ in range(300)]
    t0 = rec.index(True)
    n_rec = sum(rec)
    assert n_rec == bm.recovery_timer + 1  # timer + re-establishment slot / PT: temporizador + slot do restabelecimento
    assert not any(rec[t0 + n_rec :])
    assert bm.kpi["recovery_failures"] == 1 and bm.kpi["recoveries"] == 0
    assert bm.serving_beam[0] == bm.best_beam[sim.ues.serving_cell[0], 0]


def test_reestablishment_picks_the_strongest_cell():
    f = {"enabled": True, "q_out_db": 200.0, "max_count": 1, "candidate_rsrp_dbm": 100.0, "recovery_timer_ms": 10.0}
    sim = _sim(_bm(failure=f, report=NO_REPORTS))
    sim.step()
    best = np.argmax(sim.rsrp_dbm(), axis=0)
    sim._set_serving(1 - best)  # every UE on its weaker cell / PT: todo UE na célula mais fraca
    sim.step()
    _misalign(sim)
    for _ in range(300):
        sim.step()
    assert np.array_equal(sim.ues.serving_cell, best)
    assert not sim.bm.in_recovery.any()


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


def test_beam_select_box_variant_and_validation():
    """Box beam part (per-beam scores → argmax, greedy distinct beams), rounding of discrete float actions,
    out-of-range actions rejected, a repeated beam falls back.

    PT-BR: Parte de feixe Box (notas por feixe → argmax, feixes distintos gulosos), arredondamento de ações discretas
    em float, ações fora da faixa rejeitadas, um feixe repetido vai à reserva.
    """
    pytest.importorskip("gymnasium")
    from vektorran.core import registry
    from vektorran.testing.contracts.base import make_info

    info = make_info()
    box = registry.create("action", "beam_select", {"beam_space": "box", "n_beams": 4, "n_rf": 2})
    box.reset(info)
    assert box.space(info)["beam"].shape == (2, 5)
    x = np.full((2, 5), -1.0)
    x[0, 3] = 0.9
    x[1, 3] = 0.8  # same beam as chain 0: next best / PT: mesmo feixe da cadeia 0: o próximo melhor
    x[1, 1] = 0.5
    assert box._decode(x).tolist() == [3, 1]
    x[1] = -1.0
    x[1, 4] = 1.0  # fallback column / PT: coluna de reserva
    assert box._decode(x).tolist() == [3, 4]
    assert box.space(info).contains(box.neutral())
    disc = registry.create("action", "beam_select", {"n_beams": 4, "n_rf": 2})
    disc.reset(info)
    assert disc._decode(np.array([2.7, 0.2])).tolist() == [3, 0]
    assert disc._decode(np.array([1, 1])).tolist() == [1, 4]
    with pytest.raises(ValueError, match="beam indices"):
        disc._decode(np.array([5, 0]))
    with pytest.raises(ValueError, match="beam indices"):
        disc._decode(np.array([-1, 0]))


def test_beam_select_box_in_env_and_from_allocation():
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
        env = VektorRanEnv(
            "drl_small",
            action={"name": "beam_select", "params": {"beam_space": "box"}},
            observation={"name": "beam_features"},
            episode_slots=6,
            warmup_slots=2,
            overrides=over,
        )
    obs, _ = env.reset(seed=3)
    assert env.observation_space.contains(obs)
    act = env.core.neutral()
    act["beam"] = np.full((1, 5), -1.0, dtype=np.float32)
    act["beam"][0, 1] = 1.0
    obs, r, _, _, _ = env.step(act)
    assert np.isfinite(r) and env.observation_space.contains(obs)
    sim = env.core.sim
    assert sim.bm.active[0, 0] == 1
    a = env.core.action
    ctx = sim._ctx
    demo = a.from_allocation(sim.scheduler.allocate(ctx), ctx, env.core.views[0])
    assert np.argmax(demo["beam"][0]) == sim.bm.active[0, 0]


def test_beam_features_observation():
    pytest.importorskip("gymnasium")
    from vektorran.core import registry
    from vektorran.rl.view import cell_view

    sim = _sim(_bm(report={"period_slots": 4, "n_reported": 2}))
    for _ in range(5):
        sim.step()
    ob = registry.create("observation", "beam_features", {"u_max": 4})
    ob.reset(sim.info)
    ob.attach(sim)
    ctx = sim.begin_slot()
    v = cell_view(ctx.serving_cell, 0, 4)
    x = ob.observe(ctx, None, view=v)
    assert ob.space(sim.info).contains(x)
    assert x["ue"].shape == (4, 5 + 4) and x["beam"].shape == (sim.bm.n_beams, 3)
    u = v.safe[v.valid]
    np.testing.assert_allclose(x["ue"][v.valid, 2], (sim.bm.serving_beam[u] + 1) / sim.bm.n_beams, rtol=1e-6)
    assert x["beam"][:, 0].sum() == (sim.bm.active[0] >= 0).sum()
    assert x["beam"][:, 1].sum() == pytest.approx(v.valid.sum() / 4)
    sim.end_slot(sim.scheduler.allocate(ctx))
    assert_contracts("observation", "beam_features")


# ============================================================================ review fixes / correções da revisão
def test_ssb_lmax_and_scs_follow_the_carrier():
    """TS 38.213 §4.1: L_max = 4 (≤ 3 GHz), 8 (FR1), 64 (FR2); SSB SCS 15/30 kHz FR1, 120/240 kHz FR2.

    PT-BR: TS 38.213 §4.1: L_max = 4 (≤ 3 GHz), 8 (FR1), 64 (FR2); SCS do SSB 15/30 kHz FR1, 120/240 kHz FR2.
    """
    fr1 = {"fc_ghz": 3.5, "bandwidth_mhz": 20, "bs_tx_power_dbm": 35}
    sim1 = {"n_slots": 5, "numerology": 1}
    with pytest.raises(ValueError, match="L_max = 8"):
        _sim(_bm(codebook={"n_az": 8, "n_zen": 2}), carrier=fr1, simulation=sim1)
    assert _sim(_bm(codebook={"n_az": 8, "n_zen": 1}), carrier=fr1, simulation=sim1).bm.l_max == 8
    with pytest.raises(ValueError, match="L_max = 4"):
        _sim(_bm(codebook={"n_az": 8, "n_zen": 1}), carrier={**fr1, "fc_ghz": 2.0}, simulation=sim1)
    with pytest.raises(ValueError, match="ssb_scs_khz"):
        _sim(_bm(ssb_scs_khz=30))
    with pytest.raises(ValueError, match="ssb_scs_khz"):
        _sim(_bm(codebook={"n_az": 4, "n_zen": 1}, ssb_scs_khz=120), carrier=fr1, simulation=sim1)
    assert _sim(_bm(ssb_scs_khz=240)).bm.ssb_scs_khz == 240
    assert _sim(_bm()).bm.ssb_scs_khz == 120


def test_config_rejects_invalid_values_and_combinations():
    with pytest.raises(ValueError, match="recovery_timer_ms"):
        load_scenario(_scenario(_bm(failure={"recovery_timer_ms": 30.0})))
    ca = {"secondary": [{"fc_ghz": 30.0, "bandwidth_mhz": 50}]}
    with pytest.raises(ValueError, match="carrier aggregation"):
        _sim(_bm(), carriers=ca)
    with pytest.raises(ValueError, match="carrier aggregation"):
        load_scenario(_scenario(_bm(), carriers=ca))
    with pytest.raises(ValueError, match="RAN slicing"):
        load_scenario("slicing_embb_urllc").with_overrides({"beam_management": _bm()})
    cfg = load_scenario("minimal").with_overrides({"mac.scheduler": "round_robin"})
    assert cfg.beam_management is None and "beam_management" not in cfg.resolved()


def test_serving_cell_change_remeasures_and_drops_old_reports():
    """After a cell change the UE accesses on the best measured SSB of the target; the pending reports of the old
    cell are dropped (they would point an old-cell beam).

    PT-BR: Após uma troca de célula o UE acessa no melhor SSB medido do alvo; os relatórios pendentes da célula antiga
    são descartados (apontariam um feixe da célula antiga).
    """
    sim = _sim(_bm(report={"period_slots": 1, "delay_slots": 3, "quantize": False}))
    for _ in range(4):
        sim.step()
    bm = sim.bm
    assert bm._reports
    new = 1 - sim.ues.serving_cell
    sim._set_serving(new)
    sim.step()
    u = np.arange(sim.info.n_ues)
    assert np.array_equal(bm.serving_beam, bm.best_beam[new, u])
    np.testing.assert_allclose(np.argmax(bm.meas_dbm, axis=1), bm.best_beam[new, u])
    for _ in range(5):
        sim.step()
        assert np.array_equal(bm.serving_beam, bm.best_beam[new, u])
    assert all((c == new[ues]).all() for _, ues, _, c in bm._reports)


def test_beams_with_handover_and_rlf():
    """BM + A3 handover with radio link monitoring: handovers re-access on the best beam of the target; the
    geometry SINR uses the expected interferer beams (above the all-best-beam value).

    PT-BR: GF + handover A3 com monitoramento do enlace de rádio: handovers reacessam no melhor feixe do alvo; a
    SINR de geometria usa os feixes interferentes esperados (acima do valor com todos no melhor feixe).
    """
    ho = {
        "name": "a3",
        "params": {"ttt_ms": 0, "l1_period_ms": 1, "interruption_ms": 0, "prep_delay_ms": 0, "rlf_enabled": True},
    }
    mob = {"name": "linear", "params": {"speed_kmh": 300.0}}
    sim = _sim(
        _bm(failure={"enabled": True}),
        rrm={"association": "max_rsrp", "handover": ho},
        mobility=mob,
        simulation={"n_slots": 20, "numerology": 3, "ls_update_distance_m": 0.5},
    )
    start = sim.ues.serving_cell.copy()
    seen = np.zeros(sim.info.n_ues, dtype=bool)
    for _ in range(800):
        sim.step()
        seen |= sim.ues.serving_cell != start
        np.testing.assert_array_equal(sim.bm._serving_seen, sim.ues.serving_cell)
    rx = sim.links.rx_rb_mw
    serv = sim.ues.serving_cell
    u = np.arange(sim.info.n_ues)
    s = rx[serv, u]
    naive = 10 * np.log10(s / (rx.sum(axis=0) - s + sim.noise_rb_mw))
    ri = rx * sim.bm.mean_rel
    expect = 10 * np.log10(s / (ri.sum(axis=0) - ri[serv, u] + sim.noise_rb_mw))
    np.testing.assert_allclose(sim.wideband_sinr_db, expect, rtol=1e-9)
    assert np.all(sim.wideband_sinr_db >= naive - 1e-9)
    assert np.all(np.isfinite(sim.summary()["mean_ue_tput_mbps"]))


def test_report_delay_zero_applies_in_the_same_slot():
    for delay in (0, 3):
        sim = _sim(_bm(report={"period_slots": 1, "delay_slots": delay, "quantize": False}))
        sim.step()
        _misalign(sim)
        bad = sim.bm.serving_beam.copy()
        u = np.arange(sim.info.n_ues)
        for k in range(delay + 1):
            sim.step()
            fixed = np.array_equal(sim.bm.serving_beam, sim.bm.best_beam[sim.ues.serving_cell, u])
            assert fixed == (k == delay), (delay, k)
        assert not np.array_equal(bad, sim.bm.serving_beam)


def test_l1_rsrp_quantization_edges():
    q = quantize_l1_rsrp(np.array([[-150.0], [-140.0], [-139.01], [-44.0], [-30.0], [-100.2]]))
    assert q[:, 0].tolist() == [-140.0, -140.0, -140.0, -44.0, -44.0, -101.0]
    r = np.array([[-80.5, -80.5, -82.49, -82.5, -110.5, -200.0, -np.inf]])
    q = quantize_l1_rsrp(r)[0]
    # differential from the measured maximum (-80.5): Δ 0, 1.99, 2, 30, saturated
    # PT: diferencial a partir do máximo medido (-80,5): Δ 0, 1,99, 2, 30, saturado
    assert q.tolist() == [-81.0, -81.0, -81.0, -83.0, -111.0, -111.0, -111.0]
    q = quantize_l1_rsrp(np.array([[-139.5, -141.0]]))[0]
    assert q.tolist() == [-140.0, -140.0]  # Δ = 1.5 from the measured max / PT: Δ = 1,5 do máximo medido


def test_invalid_external_commands_are_rejected():
    sim = _sim(_bm(scheduler="external"))
    sched = sim.bm.scheduler
    for cell, beams, match in (
        (5, [0], "cell"),
        (0, [1, 1], "twice"),
        (0, [2.5], "integers"),
        (0, [-2], ">= -1"),
    ):
        with pytest.raises(ValueError, match=match):
            sched.set_beams(cell, beams)
    sched.set_beams(0, [99])
    with pytest.raises(ValueError, match="n_beams"):
        sim.step()


def test_p3_optional_and_ue_bearing_follows_motion():
    mob = {"name": "linear", "params": {"speed_kmh": 60.0}}
    ub = {"n": 4, "n_az": 4, "orientation": "motion"}
    bm = _bm(p2_period_slots=8, p3=False, ue_beams=ub, ssb_period_ms=160)
    sim = _sim(bm, mobility=mob, simulation={"n_slots": 20, "numerology": 3, "ls_update_distance_m": 0.1})
    sim.step()
    b = sim.bm
    p1_beam = b.ue_beam.copy()
    for _ in range(400):
        sim.step()
    assert np.array_equal(b.ue_beam, p1_beam)  # only P1 re-points the UE beam / PT: só o P1 reaponta o feixe do UE
    v = sim.ues.vel_mps
    head = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    np.testing.assert_allclose(np.cos(np.radians(b.ue_orientation[:, 0] - head)), 1.0, atol=1e-6)


def test_two_rf_chains_conserve_power_per_rb():
    """K = 2: every RB of a cell is radiated by exactly one chain; the interference on each RB is the sum over the
    other cells of the power of the beam that radiates that RB (flat channel).

    PT-BR: K = 2: todo RB de uma célula é irradiado por exatamente uma cadeia; a interferência em cada RB é a soma,
    sobre as outras células, da potência do feixe que irradia aquele RB (canal plano).
    """
    sim = _sim(_bm(n_rf_chains=2), mac={"scheduler": "round_robin"})
    sim.step()
    ctx = sim.begin_slot()
    alloc = sim.scheduler.allocate(ctx)
    bm = sim.bm
    rep = sim.end_slot(alloc)
    rxp = sim._rxp
    slot_map = rxp.rb_slot
    serv = sim.ues.serving_cell
    u = np.arange(sim.info.n_ues)
    rx = sim.links.rx_rb_mw
    fac = bm._factors_now()
    active = alloc.rb_owner >= 0
    s, i = rxp.signal_interference(serv, active)
    for b in range(sim.info.n_rb):
        ref_i = np.zeros(sim.info.n_ues)
        for c in range(sim.info.n_cells):
            if not active[c, b]:
                continue
            f = fac[slot_map[c, b]]
            ref_i += np.where(serv != c, rx[c] * f[c], 0.0)
        np.testing.assert_allclose(i[:, b], ref_i, rtol=1e-9, atol=1e-30)
        own = slot_map[serv, b]
        ref_s = np.array([rx[serv[k], k] * fac[own[k]][serv[k], k] for k in u])
        np.testing.assert_allclose(s[:, b], ref_s, rtol=1e-9)
    assert rep.extra["beam"]["violations"] == 0


def test_csi_and_sinr_use_the_same_serving_beam_with_report_delay():
    """With a report delay the serving beam changes at the delayed slot; in every slot the CSI signal (serving
    beam factor) equals the allocation signal of the RBs of the UE's beam.

    PT-BR: Com atraso de relatório o feixe servidor muda no slot atrasado; em todo slot o sinal da CSI (fator do feixe
    servidor) é igual ao sinal de alocação dos RBs do feixe do UE.
    """
    mob = {"name": "linear", "params": {"speed_kmh": 120.0}}
    sim = _sim(
        _bm(report={"period_slots": 8, "delay_slots": 5}),
        mobility=mob,
        simulation={"n_slots": 20, "numerology": 3, "ls_update_distance_m": 0.2},
    )
    bm = sim.bm
    sim.step()
    _misalign(sim)
    changes = 0
    prev = None
    for _ in range(120):
        ctx = sim.begin_slot()
        serv = sim.ues.serving_cell
        rxp = sim._rxp
        s_csi = rxp.signal_interference(serv, None)[0][:, 0]
        alloc = sim.scheduler.allocate(ctx)
        sim.end_slot(alloc)
        rxp2 = sim._rxp
        s_al = rxp2.signal_interference(serv, None)[0]
        own = rxp2.rb_slot[serv]
        sched = np.flatnonzero(bm.ok)
        for k in sched:
            rbs = np.flatnonzero(alloc.rb_owner[serv[k]] == k)
            if rbs.size:
                np.testing.assert_allclose(s_al[k, rbs], s_csi[k], rtol=1e-9)
                assert bm.active[serv[k], own[k, rbs[0]]] == bm.serving_beam[k]
        if prev is not None:
            changes += int(np.count_nonzero(prev != bm.serving_beam))
        prev = bm.serving_beam.copy()
    assert changes > 0


@pytest.mark.parametrize("mu", [2, 3])
def test_markov_blockage_statistics_do_not_depend_on_the_slot(mu):
    dt = 1e-3 / 2**mu
    blk = MarkovBlockage((40, 50), 0.02, 0.06, 20.0)
    rng = np.random.default_rng(mu)
    mask = np.ones((40, 50), dtype=bool)
    n = round(1.0 / dt)
    frac = np.empty(n)
    starts = 0
    prev = None
    for t in range(n):
        blk.step(dt, rng, mask)
        frac[t] = blk.state.mean()
        if prev is not None:
            starts += int(np.count_nonzero(blk.state & ~prev))
        prev = blk.state.copy()
    assert frac.mean() == pytest.approx(0.25, abs=0.02)
    # blockage events per link per second = 1 / (T_b + T_u) = 12.5
    # PT: eventos por enlace por segundo
    assert starts / mask.size == pytest.approx(12.5, rel=0.1)


def test_beams_with_tdd_and_stochastic_fading():
    sim = _sim(
        _bm(n_rf_chains=2),
        uplink={"duplex": {"name": "tdd", "params": {"pattern": "DDDSU", "special": "dl"}}},
        channel={"fading": {"name": "tdl"}, "pathloss": "umi", "los": "tr38901"},
    )
    rep = None
    for _ in range(20):
        rep = sim.step()
    assert rep is not None
    assert sim.bm._rxp is not None and sim.bm._rxp.parts[0] is not None
    s = sim.summary()
    assert np.isfinite(s["mean_ue_tput_mbps"]) and s["mean_ue_tput_mbps"] > 0
