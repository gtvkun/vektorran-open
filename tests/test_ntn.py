"""NTN components (``docs/specs/ntn.md``): contracts, closed forms, K_offset timing, reduced calibration.

PT-BR: Componentes NTN (``docs/specs/ntn.md``): contratos, formas fechadas, temporização K_offset, calibração
reduzida.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from vektorran.core import registry
from vektorran.core.engine import Simulator
from vektorran.ntn import calibration, geometry, tables
from vektorran.ntn.antenna import bessel_gain_db, hpbw_deg
from vektorran.ntn.deployment import beam_colors, in_hexagon, n_beams
from vektorran.ntn.fading import ntn_tdl_profile
from vektorran.ntn.presets import satellite_preset
from vektorran.testing import assert_contracts
from vektorran.testing.fixtures import make_info

NTN_COMPONENTS = [
    ("deployment", "ntn_beams"),
    ("antenna", "ntn_satellite"),
    ("los", "ntn_38811"),
    ("pathloss", "ntn_38811"),
    ("shadowing", "ntn_38811"),
    ("fading", "ntn_tdl"),
    ("mobility", "ntn_earth_moving"),
    ("harq", "nr_ntn"),
    ("csi", "ntn_delayed"),
]
C = geometry.SPEED_OF_LIGHT


# ============================================================================ contracts / contratos
@pytest.mark.parametrize(("kind", "name"), NTN_COMPONENTS)
def test_ntn_contracts(kind, name):
    res = assert_contracts(kind, name)
    warn = [r for r in res if not r.passed]
    assert not warn, "\n".join(map(str, warn))


# ============================================================================ geometry / geometria
def test_slant_range_closed_form_and_inverse():
    h = 600e3
    for e in (10.0, 30.0, 45.0, 60.0, 90.0):
        s = geometry.ground_distance_from_elevation(e, h)
        d, el, _ = geometry.slant_geometry(np.array([s]), h)
        assert el[0] == pytest.approx(e, abs=1e-9)
        assert d[0] == pytest.approx(float(geometry.slant_from_elevation(e, h)), rel=1e-12)
    # nadir: slant = altitude / PT: nadir: distância oblíqua = altitude
    assert float(geometry.slant_from_elevation(90.0, h)) == pytest.approx(h)


def test_round_trip_times_of_tr38821():
    """TR 38.821 §5.3.2 worst-case RTTs (service and feeder link both at 10° elevation).

    PT-BR: RTTs de pior caso da TR 38.821 §5.3.2 (enlaces de serviço e de alimentação a 10° de elevação).
    """
    for orbit, transparent_ms, regen_ms in (
        ("leo600", 25.77, 12.89),
        ("leo1200", 41.77, 20.89),
        ("geo", 541.46, 270.73),
    ):
        h = satellite_preset(orbit).altitude_km * 1e3
        d = float(geometry.slant_from_elevation(10.0, h))
        assert 1e3 * float(geometry.rtt_s(d, h, "transparent", 10.0)) == pytest.approx(transparent_ms, abs=0.02)
        assert 1e3 * float(geometry.rtt_s(d, h, "regenerative")) == pytest.approx(regen_ms, abs=0.02)
    assert geometry.k_offset_slots(25.77e-3, 1e-3) == 26
    assert geometry.k_offset_slots(0.0, 1e-3) == 0


def test_doppler_closed_form_in_orbital_plane():
    """UE in the orbital plane: f_D = f_c/c · v · R/(R+h) · cos ε.

    PT-BR: UE no plano orbital: f_D = f_c/c · v · R/(R+h) · cos ε.
    """
    h, fc = 600e3, 2e9
    v = geometry.orbital_speed_mps(h)
    for e in (20.0, 45.0, 80.0):
        s = geometry.ground_distance_from_elevation(e, h)
        f = geometry.doppler_hz(np.array([[s, 0.0, 0.0]]), h, fc, heading_deg=0.0)[0]
        ref = fc / C * v * geometry.EARTH_RADIUS_M / (geometry.EARTH_RADIUS_M + h) * math.cos(math.radians(e))
        assert f == pytest.approx(ref, rel=1e-9)
    assert geometry.doppler_hz(np.array([[1e5, 0.0, 0.0]]), 35786e3, fc, speed_mps=0.0)[0] == 0.0


def test_uv_plane_round_trip():
    h = 600e3
    ref = np.array([geometry.ground_distance_from_elevation(50.0, h), 0.0])
    frame = geometry.antenna_frame(h, ref)
    uv = np.array([[0.0, 0.0], [0.05, -0.03], [-0.1, 0.07]])
    xy = geometry.uv_to_plane(uv, h, frame)
    np.testing.assert_allclose(xy[0], ref, atol=1e-6)
    np.testing.assert_allclose(geometry.plane_to_uv(xy, h, frame), uv, atol=1e-12)


# ============================================================================ pathloss / perda de percurso
def _pl(params, d2d, h_sat, fc_ghz, los):
    pl = registry.create("pathloss", "ntn_38811", params)
    pl.reset(make_info())
    d2d = np.atleast_2d(np.asarray(d2d, dtype=float))
    return pl.compute(d2d, d2d, np.array([h_sat]), np.full(d2d.shape[1], 1.5), fc_ghz, np.full(d2d.shape, los))


def test_free_space_pathloss_matches_closed_form():
    """LOS, no gas/scintillation: PL = 32.45 + 20log10(f/GHz) + 20log10(d/m) on the exact slant range.

    PT-BR: LOS, sem gases/cintilação: PL = 32.45 + 20log10(f/GHz) + 20log10(d/m) na distância oblíqua exata.
    """
    h, fc = 600e3, 2.0
    e = np.array([90.0, 60.0, 30.0, 10.0])
    s = np.array([geometry.ground_distance_from_elevation(x, h) for x in e])
    got = _pl({"gas_zenith_db": 0.0}, s, h, fc, True)[0]
    d = geometry.slant_geometry(s, h, 1.5)[0]
    np.testing.assert_allclose(got, 32.45 + 20 * np.log10(fc) + 20 * np.log10(d), atol=1e-9)
    # nadir LEO-600 S-band: 154.03 dB / PT: nadir LEO-600 banda S: 154,03 dB
    assert got[0] == pytest.approx(154.03, abs=0.01)
    # FSPL at 10° elevation equals FSPL(d(ε)) of TR 38.821 §4.2 / PT: FSPL a 10° igual a FSPL(d(ε))
    d10 = float(geometry.slant_from_elevation(10.0, h))
    assert got[3] == pytest.approx(32.45 + 20 * math.log10(fc) + 20 * math.log10(d10), abs=0.01)


def test_clutter_gas_and_margins():
    h, fc = 600e3, 2.0
    s = np.array([geometry.ground_distance_from_elevation(30.0, h)])
    base = _pl({"gas_zenith_db": 0.0}, s, h, fc, True)[0, 0]
    nlos = _pl({"gas_zenith_db": 0.0, "scenario": "dense_urban"}, s, h, fc, False)[0, 0]
    assert nlos - base == pytest.approx(29.0, abs=0.02)  # Table 6.6.2-1, S-band, 30° / PT: Tabela 6.6.2-1
    gas = _pl({"gas_zenith_db": 0.5}, s, h, fc, True)[0, 0]
    assert gas - base == pytest.approx(0.5 / math.sin(math.radians(30.0)), abs=0.01)
    extra = _pl({"gas_zenith_db": 0.0, "scintillation_db": 2.2, "extra_loss_db": 3.0}, s, h, fc, True)[0, 0]
    assert extra - base == pytest.approx(5.2)


def test_tables_at_tabulated_points():
    e = tables.ELEVATIONS_DEG
    np.testing.assert_allclose(tables.p_los("urban", e)[[0, 8]], [0.246, 0.992])
    np.testing.assert_allclose(tables.p_los("suburban_rural", np.array([5.0, 95.0])), [0.782, 0.998])
    assert tables.p_los("dense_urban", np.array([15.0]))[0] == pytest.approx((0.282 + 0.331) / 2)
    assert tables.p_los("dense_urban", np.array([16.0]), "nearest")[0] == pytest.approx(0.331)
    assert tables.clutter_loss_db("suburban_rural", "ka", np.array([10.0]))[0] == pytest.approx(29.5)
    sig = tables.sigma_sf_db("dense_urban", "s", np.array([True, False]), np.array([90.0, 90.0]))
    np.testing.assert_allclose(sig, [1.2, 9.2])
    for sc in ("dense_urban", "urban", "suburban_rural"):
        assert np.all(np.diff(tables.p_los(sc, e)) > 0)


def test_shadowing_sigma_per_elevation():
    sh = registry.create("shadowing", "ntn_38811", {"scenario": "dense_urban"})
    from vektorran.core.interfaces import Layout

    n = 4000
    xy = np.zeros((n, 2))
    lay = Layout(
        cell_pos_m=np.array([[0.0, 0.0, 600e3]]),
        cell_azimuth_deg=np.zeros(1),
        cell_site=np.zeros(1, dtype=np.int64),
        ue_pos_m=np.column_stack([xy, np.full(n, 1.5)]),
        ue_indoor=np.zeros(n, dtype=bool),
    )
    sh.bind(lay)
    sh.reset(make_info(n_cells=1, n_ues=n))
    sf = sh.sample(lay.ue_pos_m, np.zeros((1, n), dtype=bool), np.random.default_rng(0), ue_idx=np.arange(n))
    assert float(np.std(sf)) == pytest.approx(9.2, rel=0.05)  # NLOS, 90°, S-band / PT: NLOS, 90°, banda S
    assert abs(float(np.mean(sf))) < 0.5


# ============================================================================ antenna / antena
def test_bessel_beamwidth_matches_tr38821_tables():
    for orbit, band, fc in (("leo600", "s", 2e9), ("geo", "s", 2e9), ("leo600", "ka", 20e9)):
        pre = satellite_preset(orbit, "set1", band)
        ka = 2 * math.pi * fc / C * pre.aperture_m / 2
        assert hpbw_deg(ka) == pytest.approx(pre.hpbw_deg, rel=3e-3)
        g = bessel_gain_db(np.array([0.0, pre.hpbw_deg / 2, 90.0]), ka, pre.g_max_dbi)
        assert g[0] == pytest.approx(pre.g_max_dbi)
        assert g[1] == pytest.approx(pre.g_max_dbi - 3.0, abs=0.05)
        assert g[2] >= pre.g_max_dbi - 80.0


def _sim(name="ntn_leo600", **over):
    return Simulator(name, overrides={"results.record": False, **over})


def test_antenna_peak_at_beam_centre_and_ue_gain():
    sim = _sim(**{"deployment.params.n_tiers": 1, "deployment.params.ue_per_beam": 1})
    ant = sim.antenna
    lay = sim.layout
    # UE placed exactly at the centre of each beam: gain = G_max (+ UE 0 dBi)
    # PT: UE posto exatamente no centro de cada feixe: ganho = G_max (+ UE 0 dBi)
    _, ground, _, _ = sim.deployment.beam_centers()
    from vektorran.core.state import gcs_angles, link_geometry

    pos = np.column_stack([ground, np.full(ground.shape[0], 1.5)])
    _, _, az, el = link_geometry(lay.cell_pos_m, lay.cell_azimuth_deg, pos)
    th, ph = gcs_angles(az, el, lay.cell_azimuth_deg)
    g = ant.gain_db(th, ph, lay.cell_orientation_deg())
    np.testing.assert_allclose(np.diag(g), 30.0, atol=1e-6)
    assert np.all(g - np.diag(g)[None, :] <= 1e-9)
    vsat = registry.create("antenna", "ntn_satellite", {"ue_antenna": "vsat"})
    vsat.bind(lay)
    vsat.reset(sim.info)
    np.testing.assert_allclose(vsat.gain_db(th, ph, lay.cell_orientation_deg()) - g, 39.7)


# ============================================================================ deployment / implantação
@pytest.mark.parametrize("grid", ["uv", "ground"])
def test_beam_grid_and_drop(grid):
    sim = _sim(**{"deployment.params.grid": grid, "deployment.params.elevation_deg": 50.0})
    dep, lay = sim.deployment, sim.layout
    assert lay.n_cells == n_beams(2) == 19
    assert lay.n_ues == 19 * 5
    assert np.all(lay.cell_site == 0) and np.allclose(lay.cell_pos_m[:, 2], 600e3)
    # EIRP 34 dBW/MHz over 30 MHz minus 30 dBi / PT: EIRP 34 dBW/MHz em 30 MHz menos 30 dBi
    np.testing.assert_allclose(lay.cell_tx_power_dbm, 34 + 10 * math.log10(30) + 30 - 30)
    g, ground, sp, frame = dep.beam_centers()
    pts = dep._to_grid(lay.ue_pos_m[:, :2], frame)
    for b in range(lay.n_cells):
        m = lay.ue_cell_hint == b
        assert np.all(in_hexagon(pts[m], g[b], sp)), f"UE outside beam {b}"
    # the central beam is seen at the configured elevation / PT: o feixe central é visto na elevação configurada
    _, el, _ = geometry.slant_geometry(np.hypot(*ground[0]), 600e3, 1.5)
    assert float(el) == pytest.approx(50.0, abs=1e-3)


def test_beam_colors_never_adjacent():
    from vektorran.deployment.hexagonal import hex_site_positions

    xy = hex_site_positions(4, 1.0)
    d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    adj = np.isclose(d, 1.0)
    for reuse in (3, 4):
        col = beam_colors(4, reuse)
        assert set(np.unique(col)) == set(range(reuse))
        assert not np.any(adj & (col[:, None] == col[None, :]))


# ============================================================================ fading
def test_ntn_tdl_profiles():
    for name, k in (("C", 10.224), ("D", 11.707)):
        prof = ntn_tdl_profile(name)
        # K of the tables: specular tap over the first Rayleigh tap / PT: K das tabelas: tap especular sobre o 1º tap
        assert 10 * math.log10(prof.los_power / prof.powers[0]) == pytest.approx(k, abs=1e-3)
        assert prof.powers.sum() + prof.los_power == pytest.approx(1.0)
        assert prof.rms_delay_spread() == pytest.approx(1.0)
        assert ntn_tdl_profile(name, 5.0).k_factor_db() == pytest.approx(5.0)
    for name in ("A", "B"):
        prof = ntn_tdl_profile(name)
        assert prof.los_power == 0.0 and prof.powers.sum() == pytest.approx(1.0)


# ============================================================================ timing / temporização
def _harq(**params):
    h = registry.create("harq", "nr_ntn", params)
    h.reset(make_info(n_ues=2, n_rb=4))
    return h


def _tx(h, slot, ue=0, tb=1, new=True, proc=-1):
    rbs = np.zeros((1, 4), dtype=bool)
    rbs[0, :2] = True
    return h.register_tx(
        slot, np.array([ue]), np.array([proc]), np.array([tb]), np.array([800]), np.array([800.0]),
        np.zeros(1), rbs, np.ones(1), np.array([new]),
    )  # fmt: skip


def test_harq_ack_waits_k1_plus_k_offset():
    h = _harq(k_offset_slots=8, k1_slots=2, gnb_proc_slots=1, n_processes=2)
    p = _tx(h, 0)
    ev = h.feedback(0, np.array([0]), p, np.array([False]))
    assert ev.fb_ue.size == 0
    for s in range(1, 10):
        assert h.feedback(s, np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, bool)).fb_ue.size == 0
        assert h.pending_retx(s).size == 0
    ev = h.feedback(10, np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, bool))
    assert ev.fb_ue.tolist() == [0] and ev.fb_ack.tolist() == [False]
    assert h.pending_retx(10).size == 0 and h.pending_retx(11).size == 1  # + gNB processing / PT: + processamento


def test_harq_feedback_disabled():
    h = _harq(k_offset_slots=30, feedback_disabled=[0], n_processes=2, max_tx=4)
    p0 = _tx(h, 0, tb=1)
    p1 = _tx(h, 0, ue=0, tb=2)
    assert (int(p0[0]), int(p1[0])) == (0, 1)
    ev = h.feedback(0, np.array([0, 0]), np.array([0, 1]), np.array([False, True]))
    # process 0: final at once, lost, no OLLA feedback; process 1 waits K1 + K_offset
    # PT: processo 0: final na hora, perdido, sem feedback de OLLA; processo 1 espera K1 + K_offset
    assert ev.failed_tb.tolist() == [1] and ev.fb_ue.size == 0 and ev.acked_tb.size == 0
    assert h.free_process(1)[0] and h.pending_retx(1).size == 0
    ev = h.feedback(32, np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, bool))
    assert ev.acked_tb.tolist() == [2] and ev.fb_ue.tolist() == [0]


def test_auto_k_offset_from_layout():
    sim = _sim()
    rtt = max(
        float(geometry.rtt_s(d, 600e3, "transparent", 10.0))
        for d in geometry.layout_geometry(sim.layout.cell_pos_m, sim.layout.ue_pos_m)[0].ravel()
    )
    k = math.ceil(rtt / sim.info.slot_duration_s - 1e-9)
    assert sim.harq.k_offset == k and sim.csi.delay_slots == k
    assert 16 <= k <= 18  # service ≈ 600 km at nadir + feeder ≈ 1932 km / PT: serviço ≈ 600 km + alimentação ≈ 1932 km


def test_csi_age_grows_by_k_offset():
    from vektorran.core.interfaces import SinrMeasurement

    info = make_info(n_ues=3, n_rb=4)
    out = {}
    for k in (0, 5):
        c = registry.create(
            "csi", "ntn_delayed", {"base": {"name": "ideal", "params": {"delay_slots": 2}}, "k_offset_slots": k}
        )
        c.reset(info)
        first = None
        for s in range(12):
            c.measure(s, SinrMeasurement(slot=s, sinr_rb_lin=np.full((3, 4), float(s + 1))))
            r = c.available(s)
            if first is None and np.all(r.valid):
                first = s
                out[k] = (s, int(r.age_slots[0]), float(np.asarray(r.sinr_rb_lin)[0, 0]))
    assert out[0] == (2, 2, 1.0)
    assert out[5] == (7, 7, 1.0)


def test_engine_harq_events_respect_k_offset():
    sim = _sim(**{"deployment.params.n_tiers": 1, "deployment.params.ue_per_beam": 2})
    k = sim.harq.k_offset
    first_fb = None
    for _ in range(k + 6):
        rep = sim.step()
        if first_fb is None and rep.extra["harq_events"].fb_ue.size:
            first_fb = rep.slot
        assert np.all(np.isfinite(rep.ue["wideband_sinr_db"]))
    assert first_fb == 2 + k


def test_geo_scenario_runs_without_feedback():
    sim = _sim("ntn_geo")
    assert sim.harq.k_offset > 500
    served = 0.0
    for _ in range(20):
        rep = sim.step()
        assert rep.extra["harq_events"].fb_ue.size == 0
        served += float(np.sum(rep.ue["served_bits"]))
    assert served > 0


# ============================================================================ mobility / mobilidade
def test_earth_moving_drift_and_wrap():
    sim = _sim(**{"mobility": {"name": "ntn_earth_moving", "params": {"heading_deg": 0.0}}})
    mob = sim.mobility
    v = geometry.ground_track_speed_mps(600e3)
    assert mob.drift_mps == pytest.approx(v)
    assert 6.8e3 < v < 7.0e3
    p0 = sim.ues.pos_m.copy()
    p1, _ = mob.update(p0, sim.ues.vel_mps, 0.1, np.random.default_rng(0))
    lo, length = mob._span
    moved = p1[:, 0] - p0[:, 0]
    inside = (p0[:, 0] - v * 0.1) >= lo
    np.testing.assert_allclose(moved[inside], -v * 0.1)
    assert np.all((p1[:, 0] >= lo - 1e-6) & (p1[:, 0] <= lo + length + 1e-6))
    np.testing.assert_allclose(p1[:, 1], p0[:, 1])


# ============================================================================ calibration / calibração
def test_reduced_calibration_quick():
    """LEO-600 set-1 S-band, reuse 1, one drop (TR 38.821 §6.1.1, case SC9).

    PT-BR: LEO-600 set-1 banda S, reúso 1, uma realização (TR 38.821 §6.1.1, caso SC9).
    """
    r = calibration.run("leo600", "set1", reuse=1, n_drops=1)
    cl, sinr = r["percentiles"]["coupling_loss_db"], r["percentiles"]["geometry_sinr_db"]
    # closed form at the beam centre: FSPL(600 km, 2 GHz) + gas − 30 dBi ≈ 124.1 dB
    # PT: forma fechada no centro do feixe: FSPL(600 km, 2 GHz) + gases − 30 dBi ≈ 124,1 dB
    assert 124.0 <= cl[5.0] <= 124.8
    assert 2.0 <= cl[95.0] - cl[5.0] <= 3.0  # ≤ 3 dB beam edge + slant-range growth / PT: borda de 3 dB + distância
    assert -2.0 <= sinr[50.0] <= -0.6


# TR 38.821 V16.2.0 Table 6.1.1.2-1 (DL, mean of the companies): 5 / 50 / 95 % percentiles.
# PT: TR 38.821 V16.2.0 Tabela 6.1.1.2-1 (DL, média das empresas): percentis 5 / 50 / 95 %.
TR38821_DL = {
    # case: (orbit, set, reuse, coupling loss [dB], geometry SINR [dB])
    "SC9": ("leo600", "set1", 1, (123.7, 125.3, 127.0), (-3.1, -1.1, 1.0)),
    "SC10": ("leo600", "set1", 3, (123.7, 125.3, 127.0), (7.3, 8.2, 8.5)),
    "SC14": ("leo1200", "set1", 1, (129.8, 131.3, 133.0), (-3.1, -1.1, 1.0)),
    "SC15": ("leo1200", "set1", 3, (129.8, 131.4, 133.0), (7.3, 8.2, 8.5)),
    "SC24": ("leo600", "set2", 1, (129.8, 131.5, 133.3), (-3.3, -1.4, 0.7)),
    "SC25": ("leo600", "set2", 3, (129.8, 131.5, 133.3), (5.0, 6.2, 6.9)),
}


@pytest.mark.slow
@pytest.mark.parametrize("case", sorted(TR38821_DL))
def test_reduced_calibration_tr38821_cases(case):
    """Reduced TR 38.821 §6.1.1 DL calibration against Table 6.1.1.2-1 (handheld, S-band cases).

    Tolerances: median coupling loss within 0.3 dB and its 5/95 % within 0.8 dB (the reduced setup
    has no scintillation spread and a single satellite); geometry SINR percentiles within 0.5 dB.

    PT-BR: Calibração DL reduzida da TR 38.821 §6.1.1 contra a Tabela 6.1.1.2-1 (casos handheld, banda S).
    Tolerâncias: perda de acoplamento mediana até 0,3 dB e seus 5/95 % até 0,8 dB (o cenário reduzido não tem
    espalhamento de cintilação e usa um único satélite); percentis da SINR de geometria até 0,5 dB.
    """
    orbit, pset, reuse, cl_ref, sinr_ref = TR38821_DL[case]
    p = calibration.run(orbit, pset, reuse=reuse, n_drops=5)["percentiles"]
    cl = [p["coupling_loss_db"][q] for q in (5.0, 50.0, 95.0)]
    sinr = [p["geometry_sinr_db"][q] for q in (5.0, 50.0, 95.0)]
    assert cl[1] == pytest.approx(cl_ref[1], abs=0.3), (case, cl)
    assert cl[0] == pytest.approx(cl_ref[0], abs=0.8) and cl[2] == pytest.approx(cl_ref[2], abs=0.8), (case, cl)
    for got, ref in zip(sinr, sinr_ref, strict=True):
        assert got == pytest.approx(ref, abs=0.5), (case, sinr)
