"""Uplink (PUSCH) path, interfaces v1.4 (docs/specs/uplink.md): power-control math, TDD slot
accounting, BSR, MCS table 4, per-PRB UL SINR against a brute-force sum, config handling and
the downlink-unchanged regression.

PT-BR: Caminho de enlace de subida (UL, PUSCH), interfaces v1.4 (docs/specs/uplink.md): matemática do controle de
potência, contabilidade de slots TDD, BSR, tabela MCS 4, SINR de UL por PRB contra uma soma por força bruta, tratamento
da config e a regressão de enlace de descida (DL) inalterado.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from vektorran import Simulator
from vektorran.core import registry
from vektorran.core.config import load_scenario
from vektorran.core.interfaces import INTERFACE_VERSION
from vektorran.phy.tables import MCS_TABLES, MCS_TO_MODCOD, MCS_VALID_MAX, MODCODS, tbs
from vektorran.testing import assert_contracts
from vektorran.testing.fixtures import make_info
from vektorran.uplink.bsr import SHORT_BSR_BYTES, short_bsr_bits, short_bsr_index
from vektorran.uplink.path import quantize_phr
from vektorran.uplink.power_control import TPC_ACCUMULATED_DB

MU_DB = 10.0 * np.log10(2.0)  # 10·log10(2^mu), mu = 1


def _pc(**kw):
    pc = registry.create("ul_power_control", "fractional", kw)
    pc.reset(make_info(n_cells=1, n_ues=4, n_rb=10, numerology=1))
    return pc


# ----------------------------------------------------------------------------- power control
def test_open_loop_hand_values():
    """TS 38.213 §7.1.1: P = min(P_CMAX, P0 + 10log10(2^mu M) + alpha PL), worked by hand.

    PT-BR: TS 38.213 §7.1.1: P = min(P_CMAX, P0 + 10log10(2^mu M) + alfa PL), conferida à mão.
    """
    pc = _pc(p0_dbm=-87.0, alpha=0.8, p_cmax_dbm=23.0)
    pl = np.array([120.0, 120.0, 120.0, 90.0])
    # PSD = -87 + 3.0103 + 96 = 12.0103 dBm/PRB (PL 120); -87 + 3.0103 + 72 = -11.9897 (PL 90)
    # PT: PSD = -87 + 3.0103 + 96 = 12.0103 dBm/PRB (PL 120); -87 + 3.0103 + 72 = -11.9897 (PL 90)
    assert np.allclose(pc.psd_dbm(pl), [-87 + MU_DB + 96] * 3 + [-87 + MU_DB + 72])
    p = pc.tx_power_dbm(pl, np.array([1, 10, 20, 0]))
    assert np.isclose(p[0], -87 + MU_DB + 96)
    assert np.isclose(p[1], -87 + MU_DB + 96 + 10.0)  # 22.01 dBm < 23
    assert p[2] == 23.0  # 25.02 dBm requested -> capped at P_CMAX / PT: 25.02 dBm pedidos -> limitado a P_CMAX
    assert np.isnan(p[3])
    ph = pc.headroom_db(pl, np.array([10, 20, 0, 0]))
    assert np.isclose(ph[0], 23.0 - (-87 + MU_DB + 106.0))  # +0.99 dB
    assert np.isclose(ph[1], 23.0 - (-87 + MU_DB + 96 + 10 * np.log10(20)))  # -2.02 dB (power limited)
    # virtual PH (no PUSCH, reference format): P_CMAX - (P0 + alpha PL) = 23 - 9 = 14 dB
    # PT: PH virtual (sem PUSCH, formato de referência): P_CMAX - (P0 + alfa PL) = 23 - 9 = 14 dB
    assert np.isclose(ph[2], 14.0)


def test_full_compensation_equalizes_received_psd():
    """alpha = 1: every UE below P_CMAX arrives with the same PSD P0 + 10log10(2^mu).

    PT-BR: alfa = 1: todo UE abaixo de P_CMAX chega com a mesma PSD P0 + 10log10(2^mu).
    """
    pc = _pc(p0_dbm=-100.0, alpha=1.0)
    pl = np.array([80.0, 100.0, 110.0, 118.0])
    p = pc.tx_power_dbm(pl, np.ones(4))
    assert np.allclose(p - pl, -100.0 + MU_DB)


def test_tpc_accumulation_and_pcmax_freeze():
    """Table 7.1.1-1 steps; no positive accumulation at P_CMAX (TS 38.213 §7.1.1).

    PT-BR: Passos da Tabela 7.1.1-1; sem acumulação positiva em P_CMAX (TS 38.213 §7.1.1).
    """
    assert TPC_ACCUMULATED_DB == (-1.0, 0.0, 1.0, 3.0)
    pc = _pc(p0_dbm=-90.0, alpha=1.0, closed_loop="accumulated", sinr_target_db=10.0)
    pl = np.full(4, 100.0)
    pc.tx_power_dbm(pl, np.ones(4))  # all at 13 dBm, well below P_CMAX / PT: todos em 13 dBm, bem abaixo de P_CMAX
    pc.tpc(np.arange(4), np.array([0.0, 8.0, 12.0, 10.5]))  # +3, +1, -1, 0
    assert np.allclose(pc.f_db, [3.0, 1.0, -1.0, 0.0])
    pc.tx_power_dbm(np.full(4, 140.0), np.full(4, 50))  # now all at P_CMAX / PT: agora todos em P_CMAX
    pc.tpc(np.arange(4), np.full(4, -20.0))
    assert np.allclose(pc.f_db, [3.0, 1.0, -1.0, 0.0]), "positive TPC must not accumulate at P_CMAX"
    pc.tpc(np.array([0]), np.array([30.0]))
    assert np.isclose(pc.f_db[0], 2.0)
    assert np.allclose(pc.psd_dbm(pl)[:1], -90.0 + MU_DB + 100.0 + 2.0)
    pc.reset_closed_loop()
    assert np.all(pc.f_db == 0.0)


def test_phr_quantization_range():
    assert np.array_equal(quantize_phr(np.array([-50.0, -31.5, 0.4, 37.9, 60.0])), [-32.0, -32.0, 0.0, 37.0, 38.0])


# ----------------------------------------------------------------------------- duplexing
@pytest.mark.parametrize(
    ("special", "n_dl", "n_ul"), [("dl", 80, 20), ("guard", 60, 20), ("ul", 60, 40)]
)  # fmt: skip
def test_tdd_slot_accounting(special, n_dl, n_ul):
    d = registry.create("duplex", "tdd", {"pattern": "DDDSU", "special": special})
    d.reset(make_info())
    dl = sum(d.dl_active(s) for s in range(100))
    ul = sum(d.ul_active(s) for s in range(100))
    assert (dl, ul) == (n_dl, n_ul)
    assert [d.slot_type(s) for s in range(6)] == list("DDDSUD")
    assert d.fractions() == (n_dl / 100, n_ul / 100)


def test_tdd_engine_blanks_the_other_link():
    """link: both + DDDSU: DL allocations only in D/S slots, UL only in U slots; the uplink metric
    counts 1 UL slot in 5.

    PT-BR: link: both + DDDSU: alocações de DL apenas em slots D/S, de UL apenas em slots U; a métrica de UL conta 1
    slot UL em cada 5.
    """
    ov = {
        "link": "both",
        "uplink.duplex": {"name": "tdd", "params": {"pattern": "DDDSU"}},
        "metrics": [{"name": "throughput"}, {"name": "uplink"}],
        "results.record": False,
    }
    sim = Simulator("minimal", seed=2, overrides=ov)
    dl_used, ul_used = [], []
    for _ in range(20):
        rep = sim.step()
        ul = rep.extra["ul_report"]
        dl_used.append(int(rep.cell["rb_used"].sum()))
        ul_used.append(int(ul.cell["rb_used"].sum()))
        assert ul.extra["ul_active"] == (rep.slot % 5 == 4)
    dl_used, ul_used = np.array(dl_used), np.array(ul_used)
    u_slot = np.arange(20) % 5 == 4
    # the first DL CSI report rides on the PUCCH of the first U slot (slot 4): DL from slot 5 on
    # PT: o primeiro relatório de CSI de DL vai no PUCCH do primeiro slot U (slot 4): DL a partir do slot 5
    after = np.arange(20) >= 5
    assert np.all(dl_used[u_slot] == 0) and np.all(dl_used[~u_slot & after] > 0)
    assert np.all(ul_used[~u_slot] == 0) and np.all(ul_used[u_slot][1:] > 0)
    assert sim.summary()["ul_slot_fraction"] == pytest.approx(0.2)


# ----------------------------------------------------------------------------- BSR
def test_short_bsr_table():
    assert SHORT_BSR_BYTES.size == 31 and SHORT_BSR_BYTES[0] == 0 and SHORT_BSR_BYTES[-1] == 150000
    assert np.all(np.diff(SHORT_BSR_BYTES) > 0)
    bits = np.array([0, 8, 80, 88, 150000 * 8, 150001 * 8, np.inf])
    assert np.array_equal(short_bsr_index(bits), [0, 1, 1, 2, 30, 31, 31])
    assert np.array_equal(short_bsr_bits(bits)[:5], [0, 80, 80, 112, 1_200_000]) and np.all(
        np.isinf(short_bsr_bits(bits)[5:])
    )


def test_periodic_bsr_delay_and_grants():
    b = registry.create("bsr", "periodic", {"period_slots": 10, "delay_slots": 4, "sr_period_slots": 5,
                                            "sr_grant_delay_slots": 2, "quantization": "none"})  # fmt: skip
    b.reset(make_info(n_cells=1, n_ues=2, n_rb=4))
    buf = np.array([0.0, 0.0])
    for s in range(3):
        b.update(s, buf)
    buf = np.array([0.0, 1000.0])  # data arrives at UE 1 in slot 3 / PT: chegam dados ao UE 1 no slot 3
    known = []
    for s in range(3, 20):
        b.update(s, buf)
        known.append(b.known_bits(s)[1])
    # UE 1: next SR opportunity at slot 6 ((1 - 3) mod 5 = 3), + 2 (grant) + 4 (delay) = slot 12
    # PT: UE 1: próxima oportunidade de SR no slot 6 ((1 - 3) mod 5 = 3), + 2 (grant) + 4 (atraso) = slot 12
    first = 3 + int(np.flatnonzero(np.array(known) > 0)[0])
    assert first == 11 or first == 12
    b.granted(np.array([1]), np.array([400.0]))
    assert b.known_bits(20)[1] == pytest.approx(600.0)


# ----------------------------------------------------------------------------- MCS table 4 (PUSCH TP)
def test_pusch_transform_precoding_table():
    t = MCS_TABLES[4]
    assert t.shape == (32, 3) and MCS_VALID_MAX[4] == 27
    assert tuple(t[0, :2]) == (2, 120) and tuple(t[17, :2]) == (6, 466) and tuple(t[27, :2]) == (6, 948)
    assert np.all(np.isnan(t[28:, 1])) and np.array_equal(t[28:, 0], [2, 2, 4, 6])
    for row, mc in zip(t[:28], MCS_TO_MODCOD[4][:28], strict=True):
        assert tuple(MODCODS[mc, :2]) == (row[0], row[1])
    assert tbs(10, 27, 1, 4) == tbs(10, 28, 1, 1)  # same (Qm, R) as PDSCH table 1 row 28
    la = registry.create("link_adaptation", "olla", {"mcs_table": 4})
    la.reset(make_info())


# ----------------------------------------------------------------------------- contracts
@pytest.mark.parametrize(
    ("kind", "name"),
    [("ul_power_control", "fractional"), ("duplex", "fdd"), ("duplex", "tdd"), ("bsr", "ideal"),
     ("bsr", "periodic"), ("metric", "uplink")],
)  # fmt: skip
def test_uplink_contracts(kind, name):
    res = assert_contracts(kind, name)
    assert all(r.passed for r in res)


def test_interface_version():
    assert tuple(int(x) for x in INTERFACE_VERSION.split(".")) >= (1, 4)  # the UL kinds arrived in v1.4


# ----------------------------------------------------------------------------- engine
def _ul_sim(**ov):
    base = {"link": "ul", "results.record": False, "uplink.bsr": "ideal"}
    return Simulator("minimal", seed=3, overrides={**base, **ov})


def test_ul_sinr_matches_bruteforce():
    """Per-PRB PUSCH SINR = own PSD·G / (Σ other cells' scheduled UEs on that PRB + N) (flat fading).

    PT-BR: SINR do PUSCH por PRB = PSD própria·G / (Σ UEs escalonados das outras células naquele PRB + N)
    (desvanecimento plano).
    """
    sim = _ul_sim()
    for _ in range(8):
        rep = sim.step()
    assert rep.extra["link"] == "ul"
    owner = rep.allocation.rb_owner
    psd = rep.ue["psd_dbm"]
    cpl = sim.links.coupling_db
    noise = sim.ul.noise_rb_mw
    n_c, n_b = owner.shape
    checked = 0
    for c in range(n_c):
        for b in range(n_b):
            u = owner[c, b]
            if u < 0:
                continue
            s = 10 ** ((psd[u] + cpl[c, u]) / 10)
            i = sum(10 ** ((psd[o] + cpl[c, o]) / 10) for c2 in range(n_c) if c2 != c and (o := owner[c2, b]) >= 0)
            assert sim.ul.sinr_rb_lin[u, b] == pytest.approx(s / (i + noise), rel=1e-9)
            checked += 1
    assert checked > 0


def test_ul_power_never_exceeds_pcmax_and_reports():
    ov = {"uplink.power_control.params.p0_dbm": -20.0, "uplink.power_control.params.alpha": 1.0,
          "uplink.phr_aware": False}  # fmt: skip
    sim = _ul_sim(**ov)
    for _ in range(6):
        rep = sim.step()
        p = rep.ue["tx_power_dbm"]
        sch = rep.ue["scheduled"]
        assert np.all(np.isnan(p[~sch])) and np.all(p[sch] <= 23.0 + 1e-9)
        assert np.allclose(rep.ue["psd_dbm"][sch] + 10 * np.log10(rep.ue["n_rb"][sch]), p[sch])
        for key in ("phr_db", "pathloss_db", "bsr_bits"):
            assert rep.ue[key].shape == (sim.info.n_ues,)
        assert rep.cell["iot_db"].shape == (sim.info.n_cells,)


def test_phr_aware_cap_limits_prbs_of_power_limited_ues():
    """With PSD far above P_CMAX every UE has m_max = 1 PRB: the PHR-aware buffer cap shrinks the
    allocations to a few PRBs per UE and spreads the PRBs over more UEs (spec §7.3).

    PT-BR: Com a PSD muito acima de P_CMAX todo UE tem m_max = 1 PRB: o limite de buffer ciente do PHR reduz as
    alocações a poucos PRBs por UE e espalha os PRBs por mais UEs (especificação §7.3).
    """
    ov = {"uplink.power_control.params.p0_dbm": -20.0, "uplink.power_control.params.alpha": 1.0}

    def stats(sim):
        n_rb, n_ue = [], []
        for k in range(12):
            rep = sim.step()
            if k >= 4:
                new = rep.ue["scheduled"] & ~rep.ue["is_retx"]
                n_rb.extend(rep.ue["n_rb"][new])
                n_ue.append(int(rep.ue["scheduled"].sum()))
        return float(np.mean(n_rb)), float(np.mean(n_ue))

    rb_cap, ue_cap = stats(_ul_sim(**ov))
    rb_free, ue_free = stats(_ul_sim(**ov, **{"uplink.phr_aware": False}))
    assert rb_cap < 0.5 * rb_free
    assert ue_cap > ue_free


def test_mcs_backoff_lowers_bler_of_power_limited_allocations():
    ov = {"uplink.power_control.params.p0_dbm": -20.0, "uplink.power_control.params.alpha": 1.0,
          "uplink.phr_aware": False, "metrics": [{"name": "uplink"}]}  # fmt: skip
    with_bo = _ul_sim(**ov)
    with_bo.run(40)
    without = _ul_sim(**ov, **{"uplink.mcs_backoff": False})
    without.run(40)
    assert with_bo.summary()["ul_initial_bler"] < without.summary()["ul_initial_bler"]


def test_link_both_ul_equals_link_ul():
    """The UL of link: both and of link: ul see the same channel/traffic streams (CRN): same UL results.

    PT-BR: O UL de link: both e de link: ul veem os mesmos streams de canal/tráfego (CRN): mesmos resultados de UL.
    """
    a = _ul_sim()
    b = Simulator("minimal", seed=3, overrides={"link": "both", "results.record": False, "uplink.bsr": "ideal"})
    for _ in range(10):
        ra = a.step()
        rb = b.step().extra["ul_report"]
        assert np.array_equal(ra.allocation.rb_owner, rb.allocation.rb_owner)
        assert np.array_equal(ra.ue["served_bits"], rb.ue["served_bits"])


def test_uplink_rejects_mimo():
    with pytest.raises(ValueError, match="SISO"):
        Simulator("3gpp_uma_mimo", seed=1, overrides={"link": "ul", "deployment.params.n_rings": 0})


# ----------------------------------------------------------------------------- config
def test_config_link_and_uplink_section():
    dl = load_scenario("minimal")
    assert dl.link == "dl" and dl.uplink is None
    assert "link" not in dl.resolved() and "uplink" not in dl.resolved()
    ul = load_scenario("minimal", {"link": "ul", "uplink.power_control.params.alpha": 0.7})
    assert ul.uplink is not None and ul.uplink.power_control.name == "fractional"
    assert ul.uplink.power_control.params["alpha"] == 0.7
    assert load_scenario(ul.resolved()).uplink == ul.uplink  # round trip / PT: ida e volta
    paths = [p for p, _, _ in ul.components()]
    assert "uplink.power_control" in paths and "uplink.scheduler" not in paths
    assert load_scenario("3gpp_uma_tdd").uplink.duplex.name == "tdd"


# ----------------------------------------------------------------------------- DL unchanged
def _digest(sim: Simulator, n: int) -> str:
    h = hashlib.sha256()
    for _ in range(n):
        r = sim.step()
        for a in (r.allocation.rb_owner, r.ue["mcs"], r.ue["served_bits"], r.ue["sinr_eff_db"]):
            h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


@pytest.mark.parametrize("scenario", ["minimal", "drl_small"])
def test_dl_unchanged_regression(scenario):
    """The DL is bit-exact with or without an (unused) uplink section, and when the UL runs
    alongside it in FDD (``link: both``: separate RNG streams and component instances).
    (Checked once against the pre-uplink engine as well; digests are not hard-coded because they
    depend on the platform's floating-point libraries.)

    PT-BR: O DL é idêntico bit a bit com ou sem uma seção uplink (sem uso), e quando o UL é executado junto em FDD
    (``link: both``: streams de RNG e instâncias de componentes separados). (Também conferido uma vez contra o motor
    anterior ao UL; os digests não ficam fixos no código porque dependem das bibliotecas de ponto flutuante da
    plataforma.)
    """
    n = 30
    ov = {"results.record": False}
    plain = _digest(Simulator(scenario, seed=5, overrides=ov), n)
    with_section = _digest(Simulator(scenario, seed=5, overrides={**ov, "uplink.duplex": "fdd"}), n)
    both = _digest(Simulator(scenario, seed=5, overrides={**ov, "link": "both"}), n)
    assert plain == with_section == both


# ----------------------------------------------------------------------------- slow end-to-end
@pytest.mark.slow
@pytest.mark.parametrize("scenario", ["3gpp_uma_ul", "3gpp_uma_tdd"])
def test_catalog_uplink_scenarios_short_run(scenario):
    sim = Simulator(scenario, seed=1, overrides={"results.record": False, "deployment.params.n_rings": 1})
    s = sim.run(120).summary
    assert s["ul_mean_cell_tput_mbps"] > 0.5
    assert 0.0 < s["ul_initial_bler"] < 0.5
    assert s["ul_tx_power_p95_dbm"] <= 23.0
    assert np.isfinite(s["ul_phr_p50_db"]) and np.isfinite(s["ul_mean_sinr_eff_db"])
    if scenario == "3gpp_uma_tdd":
        assert s["ul_slot_fraction"] == pytest.approx(0.2)
        assert s["mean_ue_tput_mbps"] > s["ul_mean_ue_tput_mbps"]


# ----------------------------------------------------------------------------- TDD CSI timing
def _tdd():
    d = registry.create("duplex", "tdd", {"pattern": "DDDSU"})
    d.reset(make_info())
    return d


def test_tdd_dl_csi_measured_in_dl_slots_reported_in_ul_slots():
    """DDDSU: no CSI-RS measurement in the U slot (the occasion moves to the next DL slot) and a
    report is usable from the first U slot ≥ t + delay (PUCCH).

    PT-BR: DDDSU: nenhuma medição de CSI-RS no slot U (a ocasião vai para o próximo slot DL) e um relatório pode ser
    usado a partir do primeiro slot U ≥ t + atraso (PUCCH).
    """
    from vektorran.core.interfaces import SinrMeasurement

    csi = registry.create("csi", "cqi", {"period_slots": 5, "delay_slots": 2, "report_subband": False})
    csi.reset(make_info(n_cells=1, n_ues=5, n_rb=10))
    plain = csi.measuring(4).tolist()
    assert plain == [4]
    csi.set_duplex(_tdd(), link="dl")
    assert csi.measuring(4).size == 0  # U slot / PT: slot U
    assert csi.measuring(5).tolist() == [0, 4]  # UE 4's occasion (slot 4) moved to slot 5
    assert csi.measuring(6).tolist() == [1]
    m = SinrMeasurement(slot=0, sinr_rb_lin=np.full((5, 10), 10.0), interference="previous_slot")
    csi.measure(0, m)
    assert not csi.available(3).valid[0]
    rep = csi.available(4)
    assert rep.valid[0] and rep.age_slots[0] == 4
    ideal = registry.create("csi", "ideal", {"delay_slots": 0})
    ideal.reset(make_info(n_cells=1, n_ues=5, n_rb=10))
    ideal.set_duplex(_tdd(), link="dl")
    ideal.measure(4, m)  # U slot: ignored / PT: slot U: ignorado
    assert not ideal.available(4).valid.any()
    ideal.measure(5, m)
    assert not ideal.available(5).valid.any() and ideal.available(9).valid.all()
    srs = registry.create("csi", "ideal", {"delay_slots": 0})
    srs.reset(make_info(n_cells=1, n_ues=5, n_rb=10))
    srs.set_duplex(_tdd(), link="ul")  # SRS: measured by the gNB, no DL gating / PT: medido pelo gNB, sem filtro DL
    srs.measure(4, m)
    assert srs.available(4).valid.all()


# ----------------------------------------------------------------------------- FDD / TDD fading
def _record_dl_fading(sim):
    """Wrap the engine's fading instance to keep the DL realization of each slot (test only).

    PT-BR: Envolve a instância de desvanecimento do motor para guardar a realização de DL de cada slot (apenas teste).
    """
    seen = []
    orig = sim.fading.channel

    def channel(*a, **kw):
        fo = orig(*a, **kw)
        seen.append(fo)
        return fo

    sim.fading.channel = channel
    return seen


def _small_scale(sim, gain):
    u = np.arange(sim.info.n_ues)
    serv = sim.ues.serving_cell
    return gain.serving(serv, sim.ul.info.n_rb) / gain.cpl[serv, u][:, None]


@pytest.mark.parametrize("duplex", ["fdd", "tdd"])
def test_fdd_ul_fading_independent_tdd_reciprocal(duplex):
    """TDD: the UL small-scale gain is the DL realization of the slot (reciprocity). FDD with
    link: both: an independent realization (own instance, stream ``ul_fading``) — uncorrelated
    with the DL one, same mean.

    PT-BR: TDD: o ganho de pequena escala de UL é a realização de DL do slot (reciprocidade). FDD com link: both:
    uma realização independente (instância própria, stream ``ul_fading``) — descorrelacionada da de DL, mesma média.
    """
    from vektorran.uplink.path import UlGain

    spec = "fdd" if duplex == "fdd" else {"name": "tdd", "params": {"pattern": "DDDSU"}}
    sim = Simulator("drl_small", seed=4, overrides={"link": "both", "uplink.duplex": spec, "results.record": False})
    seen = _record_dl_fading(sim)
    ul, dl = [], []
    for _ in range(10):
        sim.step()
        g_dl = UlGain(sim.links, seen[-1], sim.info.n_rb, sim.ul.info.n_rb, 0.0, {})
        ul.append(_small_scale(sim, sim.ul.gain))
        dl.append(_small_scale(sim, g_dl))
    ul, dl = np.log(np.concatenate(ul).ravel()), np.log(np.concatenate(dl).ravel())
    if duplex == "tdd":
        assert sim.ul.fading is None
        np.testing.assert_array_equal(ul, dl)
    else:
        assert sim.ul.fading is not None and sim.ul.fading is not sim.fading
        assert abs(np.corrcoef(ul, dl)[0, 1]) < 0.1
        assert abs(np.mean(np.exp(ul)) - np.mean(np.exp(dl))) < 0.1


def test_ul_gain_dense_map_matches_bruteforce():
    """PERF-01: the dense [C,U] → detailed-row map gives the same gains as a direct search.

    PT-BR: PERF-01: o mapa denso [C,U] → linha detalhada dá os mesmos ganhos que uma busca direta.
    """
    sim = Simulator("drl_small", seed=2, overrides={"link": "ul", "results.record": False})
    seen = _record_dl_fading(sim)
    sim.step()
    fo, g = seen[-1], sim.ul.gain
    assert g.mode == "sparse"
    cells, ues = np.asarray(fo.cells), np.asarray(fo.ues)
    gain = np.asarray(fo.gain, dtype=float).reshape(cells.size, -1)
    rng = np.random.default_rng(0)
    c = rng.integers(0, sim.info.n_cells, 300)
    u = rng.integers(0, sim.info.n_ues, 300)
    b = rng.integers(0, sim.info.n_rb, 300)
    want = np.empty(300)
    for i in range(300):
        hit = np.flatnonzero((cells == c[i]) & (ues == u[i]))
        f = gain[hit[0], b[i] if gain.shape[1] > 1 else 0] if hit.size else float(fo.background)
        want[i] = g.cpl[c[i], u[i]] * f
    np.testing.assert_allclose(g.gain(c, u, b), want, rtol=0, atol=0)


def test_mcs_backoff_does_not_mutate_the_callers_allocation():
    ov = {"uplink.power_control.params.p0_dbm": -20.0, "uplink.power_control.params.alpha": 1.0,
          "uplink.phr_aware": False}  # fmt: skip
    sim = _ul_sim(**ov)
    changed = 0
    for _ in range(10):
        ctx = sim.begin_slot()
        alloc = sim.scheduler.allocate(ctx)
        before = (alloc.mcs.copy(), alloc.tbs_bits.copy(), alloc.rb_owner.copy())
        rep = sim.end_slot(alloc)
        after = (alloc.mcs, alloc.tbs_bits, alloc.rb_owner)
        assert all(np.array_equal(x, y) for x, y in zip(before, after, strict=True))
        changed += int(not np.array_equal(rep.allocation.tbs_bits, alloc.tbs_bits))
    assert changed > 0
