"""Tests of the ray-based fading models: CDL (TR 38.901 §7.7.1) and the §7.5 stochastic model,
plus the correlated LSP generator / ``shadowing/lsp_coupled`` (fading.md §7, shadowing.md §5.2)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy import stats

from vektorran.channel.fading.cdl import CdlFading
from vektorran.channel.fading.cdl_data import (
    angular_spread_deg,
    cdl_model,
    mean_angle_deg,
    raw_table,
    raw_table_total_db,
)
from vektorran.channel.fading.cluster_tables import RAY_OFFSETS, c_phi, c_tau, c_theta, cluster_params
from vektorran.channel.fading.stochastic import Stochastic38901Fading
from vektorran.channel.fading.tdl_data import tdl_profile
from vektorran.channel.shadowing.lsp import LspCoupledShadowing, LspGenerator, find_generator
from vektorran.channel.shadowing.lsp_tables import (
    LSP_ORDER,
    cholesky_factor,
    correlation_matrix,
    lognormal_params,
    min_eigenvalue,
)
from vektorran.core.interfaces import Layout, PortLayout
from vektorran.testing import assert_contracts
from vektorran.testing.fixtures import make_info, make_links

C0 = 299_792_458.0


def _setup(cls, n_cells=3, n_ues=12, n_rb=8, seed=0, los=None, numerology=0, **params):
    info = make_info(n_cells, n_ues, n_rb, numerology=numerology)
    links = make_links(info, np.random.default_rng(seed))
    if los is not None:
        links.los = np.full(links.los.shape, los)
    comp = cls(params)
    comp.reset(info)
    return info, links, comp


def _ray_delays(rs):
    """Delay of each ray [K,Rr] from the path delays of a RaySet."""
    idx = np.searchsorted(rs.path_starts, np.arange(rs.n_rays), side="right") - 1
    return rs.tau_s[:, idx]


# ============================================================================ LSP tables
@pytest.mark.parametrize(
    ("sc", "st", "lam"),
    [("umi", "LOS", 0.0105), ("umi", "NLOS", 0.0382), ("umi", "O2I", 0.0155), ("uma", "LOS", 0.0026),
     ("uma", "NLOS", 0.0162), ("uma", "O2I", 0.0155), ("rma", "LOS", 0.2236), ("rma", "NLOS", 0.1467),
     ("rma", "O2I", 0.1653), ("inh_office", "LOS", 0.0007), ("inh_office", "NLOS", 0.103)],
)  # fmt: skip
def test_cross_correlation_transcription_min_eigenvalue(sc, st, lam):
    # shadowing.md §5.2 integrity check of the Tab. 7.5-6 transcription
    assert min_eigenvalue(sc, st) == pytest.approx(lam, abs=1e-3)
    L = cholesky_factor(sc, st)
    c = correlation_matrix(sc, st)
    act = [0, 1, 2, 3, 4, 5, 6] if st == "LOS" else [0, 2, 3, 4, 5, 6]
    np.testing.assert_allclose((L @ L.T)[np.ix_(act, act)], c[np.ix_(act, act)], atol=1e-12)


def test_lsp_generator_cross_correlation_uma_nlos():
    # shadowing.md T10: independent points, i.i.d. fields
    gen = LspGenerator("uma", 7, spatial=False)
    s = gen.normals(0, 1, 0, np.zeros((20000, 2)), np.arange(20000))
    r = np.corrcoef(s)
    i = {n: k for k, n in enumerate(LSP_ORDER)}
    assert r[i["DS"], i["SF"]] == pytest.approx(-0.4, abs=0.03)
    assert r[i["ASD"], i["DS"]] == pytest.approx(0.4, abs=0.03)
    assert r[i["ASA"], i["SF"]] == pytest.approx(0.0, abs=0.03)
    assert r[i["ZSD"], i["ASD"]] == pytest.approx(0.5, abs=0.03)
    np.testing.assert_allclose(np.std(s[[0, 2, 3, 4, 5, 6]], axis=1), 1.0, atol=0.03)


def test_lsp_generator_spatial_autocorrelation_and_cosite():
    gen = LspGenerator("uma", 3, spatial=True, n_sinusoids=400)
    rng = np.random.default_rng(0)
    xy = rng.uniform(-5000, 5000, (4000, 2))
    # SF component (first row, d_cor 50 m UMa NLOS); ensemble over independent site fields
    rho = [
        np.corrcoef(gen.normals(s, 1, 0, xy)[0], gen.normals(s, 1, 0, xy + np.array([40.0, 0.0]))[0])[0, 1]
        for s in range(12)
    ]
    assert np.mean(rho) == pytest.approx(math.exp(-40 / 50), abs=0.05)
    a = gen.normals(5, 1, 0, xy)
    np.testing.assert_array_equal(a, gen.normals(5, 1, 0, xy))  # same site key -> same values


# ============================================================================ cluster tables
def test_los_scaling_constants_t9():
    assert float(c_tau(9.0)) == pytest.approx(0.40939, abs=1e-5)
    assert float(c_phi(12, True, 9.0)) / 1.146 == pytest.approx(0.7624, abs=1e-4)
    assert float(c_phi(12, True, 9.0)) == pytest.approx(0.87371, abs=1e-4)
    assert float(c_theta(12, True, 9.0)) / 1.104 == pytest.approx(1.1358, abs=1e-4)
    assert float(c_theta(12, True, 9.0)) == pytest.approx(1.25392, abs=1e-4)
    assert cluster_params("uma", "NLOS", 3.5).c_ds_ns == pytest.approx(3.91, abs=0.01)  # fc -> 6 GHz rule
    np.testing.assert_allclose(np.abs(RAY_OFFSETS[::2]), [0.0447, 0.1413, 0.2492, 0.3715, 0.5129, 0.6797, 0.8844,
                                                           1.1481, 1.5195, 2.1551])  # fmt: skip


# ============================================================================ CDL tables
# Column sums of Tab. 7.7.1-1..5 (delay, power, AOD, AOA, ZOD, ZOA); A-C and the delay/angle columns of
# D/E cross-checked programmatically against the text of ETSI TR 138 901 V17.0.0, D/E powers by inspection.
_CDL_SUMS = {
    "A": (58.1474, -282.9, -16.9, 251.1, 2193.7, 1982.7),
    "B": (34.1999, -153.8, -557.8, -143.0, 2478.3, 1575.7),
    "C": (62.0402, -229.8, 115.4, 876.4, 2382.2, 1647.7),
    "D": (53.226, -292.8, 241.5, 429.3, 1196.3, 1041.0),
    "E": (53.1268, -310.13, 362.2, -530.4, 1405.1, 1155.6),
}


@pytest.mark.parametrize("name", ["A", "B", "C", "D", "E"])
def test_cdl_tables_vs_spec(name):
    rows = raw_table(name)
    np.testing.assert_allclose(rows.sum(axis=0), _CDL_SUMS[name], atol=1e-6)
    # delays/powers coincide with TDL-A..E (§7.7.1/§7.7.2) except CDL-E cluster 14 (20.6419 vs 20.6519)
    tdl = tdl_profile(name)
    d = tdl.delays.copy()
    if name == "E":
        d[-1] = 20.6419
    np.testing.assert_allclose(rows[:, 0], d, atol=1e-9)
    m = cdl_model(name)
    assert m.powers.sum() + m.los_power == pytest.approx(1.0, abs=1e-12)
    assert m.n_clusters == {"A": 23, "B": 23, "C": 24, "D": 13, "E": 14}[name]
    total = {"A": 5.40, "B": 8.51, "C": 7.69, "D": 0.32, "E": 0.46}[name]
    assert raw_table_total_db(name) == pytest.approx(total, abs=0.01)
    if name in ("D", "E"):
        assert m.k_factor_db() == pytest.approx({"D": 8.985, "E": 9.271}[name], abs=0.005)
        mk = cdl_model(name, k_desired_db=6.0)
        assert mk.k_factor_db() == pytest.approx(6.0, abs=1e-9)
        assert mk.rms_delay_spread() == pytest.approx(1.0, abs=1e-9)


def test_cdl_angle_scaling_and_translation():
    # eq. 7.7-5 with Annex A: ray angles (incl. offsets) reach the desired AS and mean
    _info, links, f = _setup(CdlFading, los=False, cdl_model="B", asa_desired_deg=30.0, asd_desired_deg=10.0,
                            top_k_cells=None, polarization=False)  # fmt: skip
    f.channel(links, 0.0, np.random.default_rng(0))
    rs = f._rays(f._geo, 0.0)
    w = rs.power[0]
    assert float(angular_spread_deg(rs.aoa[0], w)) == pytest.approx(30.0, rel=0.02)
    assert float(angular_spread_deg(rs.aod[0], w)) == pytest.approx(10.0, rel=0.02)
    # mean translated to the link LOS directions
    g = f._geo
    assert float(mean_angle_deg(rs.aod[0], w)) == pytest.approx(((g.aod_los[0] + 180) % 360) - 180, abs=0.5)
    # the wide (30 deg) AOA set: eq. 7.7-5 scales about the linear mean, Annex A mean is circular -> ~1 deg
    assert float(mean_angle_deg(rs.aoa[0], w)) == pytest.approx(((g.aoa_los[0] + 180) % 360) - 180, abs=2.0)


def test_cdl_ray_structure_and_coupling():
    _info, links, f = _setup(CdlFading, los=False, cdl_model="A", angle_reference="table", top_k_cells=None)
    f.channel(links, 0.0, np.random.default_rng(0))
    rs = f._rays(f._geo, 0.0)
    m = cdl_model("A")
    assert rs.n_rays == 1 + 23 * 20 and rs.power[:, 0].max() == 0.0
    aoa = rs.aoa[:, 1:].reshape(rs.n_links, 23, 20)
    aod = rs.aod[:, 1:].reshape(rs.n_links, 23, 20)
    # each cluster keeps its set of ray offsets (coupling only permutes them)
    off = np.sort(((aoa - m.aoa[None, :, None] + 180) % 360) - 180, axis=2)
    np.testing.assert_allclose(off, np.broadcast_to(np.sort(11.0 * RAY_OFFSETS), off.shape), atol=1e-9)
    # different links get different couplings, AOD order natural
    assert not np.array_equal(aoa[0], aoa[1])
    np.testing.assert_allclose(aod[0], aod[1])


# ============================================================================ power normalization
@pytest.mark.parametrize("cls", [CdlFading, Stochastic38901Fading])
@pytest.mark.parametrize("los", [False, True])
def test_mean_power_siso_t3(cls, los):
    _info, links, f = _setup(cls, n_cells=3, n_ues=60, n_rb=12, los=los, top_k_cells=None, speed_kmh=60)
    rng = np.random.default_rng(1)
    m = np.mean([f.channel(links, t, rng).dense(3, 60, 12).mean() for t in np.arange(0, 0.1, 0.01)])
    assert m == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize("cls", [CdlFading, Stochastic38901Fading])
def test_matrix_shape_port_order_and_power(cls):
    info, links, f = _setup(cls, n_cells=3, n_ues=20, n_rb=6, top_k_cells=2)
    mi = replace(info, n_tx=4, n_rx=2, ports=PortLayout(2, 1, 4, 1, 2), mimo=True)
    f.reset(mi)
    cm = f.matrix(links, 0.0, np.random.default_rng(0))
    assert cm.H.shape == (40, 2, 4, 6) and cm.H.dtype == np.complex64
    assert np.unique(cm.cells * 20 + cm.ues).size == 40
    have = set(zip(cm.cells.tolist(), cm.ues.tolist(), strict=True))
    assert all((int(c), u) in have for u, c in enumerate(links.serving_cell))
    # E‖H‖²_F = R·T per link (incoherent ray power, mean normalization)
    p = np.mean(np.abs(cm.H) ** 2, axis=(1, 2, 3))
    assert np.mean(p) == pytest.approx(1.0, abs=0.15)
    # SISO path is a separate state but uses the same rays -> mean gain ≈ 1 as well
    assert f.channel(links, 0.0, np.random.default_rng(0)).dense(3, 20, 6).mean() == pytest.approx(1.0, abs=0.3)


def test_siso_distribution_nlos_is_rayleigh_t4():
    _info, links, f = _setup(Stochastic38901Fading, n_cells=3, n_ues=400, n_rb=4, los=False, top_k_cells=None,
                            scenario="uma", bs_element="isotropic")  # fmt: skip
    g = f.channel(links, 0.0, np.random.default_rng(3)).dense(3, 400, 4)[:, :, 0].ravel()
    assert stats.kstest(g / g.mean(), stats.expon().cdf).pvalue > 0.01


# ============================================================================ stochastic model
def _pairs(n_ues=1500, scenario="uma", los=False, seed=0, **kw):
    info, links, f = _setup(Stochastic38901Fading, n_cells=1, n_ues=n_ues, n_rb=2, los=los, seed=seed,
                            scenario=scenario, top_k_cells=None, lsp_spatial=False, **kw)  # fmt: skip
    f.channel(links, 0.0, np.random.default_rng(seed))
    return info, links, f


@pytest.mark.parametrize(("los", "state"), [(False, "NLOS"), (True, "LOS")])
def test_lsp_marginals_ks_vs_table(los, state):
    info, _links, f = _pairs(los=los)
    pp = f.pair_parameters()
    ln = lognormal_params("uma", state, info.fc_ghz)
    for name, key in (("DS", "ds"), ("ASD", "asd"), ("ZSA", "zsa")):
        mu, sg = ln[name]
        x = np.log10(pp[key])
        if name == "ASD":
            x = x[pp[key] < 104.0]  # clipping (step 4)
            assert (
                stats.kstest(x, stats.truncnorm(-np.inf, (np.log10(104) - mu) / sg, loc=mu, scale=sg).cdf).pvalue > 0.01
            )
        else:
            assert stats.kstest(x, stats.norm(mu, sg).cdf).pvalue > 0.01
    if los:
        k = pp["k_db"]
        assert stats.kstest(k, stats.norm(9.0, 3.5).cdf).pvalue > 0.01  # UMa K-factor (Tab. 7.5-6)


def test_realized_delay_spread_t7():
    # UMa NLOS at fc <= 6 GHz: median DS = 10^µlgDS = 363.9 ns; realized/LSP median ratio ≈ 1
    _info, _links, f = _pairs(n_ues=2000)
    rs = f._rays(f._geo, 0.0)
    tau = _ray_delays(rs)
    ds = Stochastic38901Fading.realized_ds(tau, rs.power)
    pp = f.pair_parameters()
    assert np.median(pp["ds"]) * 1e9 == pytest.approx(363.9, rel=0.1)
    r = np.median(np.log10(ds / pp["ds"][f._link_pair]))
    assert -0.05 < r < 0.05


# Median realized/LSP ratio bounds. Deviations from the [0.8, 1.2] of fading.md T8 are model properties:
# - UMi NLOS ZSA: intra-cluster c_ZSA = 7 deg is comparable to the LSP ZSA (~8 deg) -> realized ~1.35x;
# - LOS ASA: with K ~ 9 dB the LOS ray carries ~89 % of the power, a 60 deg circular AS is unreachable
#   even with C_phi(K) (eq. 7.5-10) -> realized ~0.5x.
_T8_BOUNDS = {
    ("uma", False): {"aoa": (0.8, 1.2), "aod": (0.8, 1.2), "zoa": (0.8, 1.2), "zod": (0.8, 1.25)},
    ("umi", False): {"aoa": (0.8, 1.25), "aod": (0.8, 1.25), "zoa": (1.2, 1.5), "zod": (0.8, 1.25)},
    ("uma", True): {"aoa": (0.4, 0.6), "aod": (0.8, 1.2), "zoa": (0.8, 1.2), "zod": (0.8, 1.2)},
}


@pytest.mark.parametrize(("scenario", "los"), list(_T8_BOUNDS))
def test_realized_angular_spreads_t8(scenario, los):
    _info, _links, f = _pairs(n_ues=1500, los=los, scenario=scenario, bs_element="isotropic")
    rs = f._rays(f._geo, 0.0)
    pp = f.pair_parameters()
    row = f._link_pair
    for dom, (lo, hi) in _T8_BOUNDS[(scenario, los)].items():
        key = {"aoa": "asa", "aod": "asd", "zoa": "zsa", "zod": "zsd"}[dom]
        realized = angular_spread_deg(getattr(rs, dom), rs.power, axis=1)
        ratio = np.median(realized / pp[key][row])
        assert lo < ratio < hi, (dom, ratio)


def test_los_cluster_direction_t10_and_zenith_range_t11():
    _info, _links, f = _pairs(n_ues=300, los=True)
    pp = f.pair_parameters()
    g = f._geo
    row = f._link_pair
    np.testing.assert_allclose(pp["aoa"][row, 0], g.aoa_los, atol=1e-9)
    np.testing.assert_allclose(pp["zoa"][row, 0], g.zoa_los, atol=1e-9)
    np.testing.assert_allclose(pp["zod"][row, 0], g.zod_los, atol=1e-9)
    rs = f._rays(g, 0.0)
    for z in (rs.zoa, rs.zod):
        assert z.min() >= 0.0 and z.max() <= 180.0


def test_los_zenith_scaling_probe():
    """``los_zenith_scaling=False`` (calibration probe) widens only the LOS zenith clusters.

    PT-BR: ``los_zenith_scaling=False`` (sonda de calibração) alarga apenas os clusters zenitais LOS.
    """
    _i, _l, f1 = _pairs(n_ues=300, los=True)
    _i, _l, f2 = _pairs(n_ues=300, los=True, los_zenith_scaling=False)
    a, b = f1.pair_parameters(), f2.pair_parameters()
    np.testing.assert_array_equal(a["aoa"], b["aoa"])
    np.testing.assert_array_equal(a["p"], b["p"])
    # spread of the cluster ZOAs around the LOS cluster: wider where the LOS factor of C_θ is > 1
    # PT: espalhamento dos ZOAs dos clusters em torno do cluster LOS: maior onde o fator LOS de C_θ é > 1
    k = a["k_db"]
    factor = 1.3086 + 0.0339 * k - 0.0077 * k**2 + 0.0002 * k**3
    wa = np.where(a["keep"], a["p"], 0.0)
    da = np.sqrt((wa * np.where(a["keep"], a["zoa"] - a["zoa"][:, :1], 0.0) ** 2).sum(axis=1))
    db = np.sqrt((wa * np.where(b["keep"], b["zoa"] - b["zoa"][:, :1], 0.0) ** 2).sum(axis=1))
    ok = da > 0
    wide, narrow = ok & (factor > 1.1), ok & (factor < 0.95)
    assert wide.sum() > 20 and narrow.sum() > 20
    assert np.median(db[wide] / da[wide]) > 1.1
    assert np.median(db[narrow] / da[narrow]) < 0.97


def test_pruning_t16_and_k_factor_power():
    _info, _links, f = _pairs(n_ues=500, los=True)
    pp = f.pair_parameters()
    kr = pp["kr"]
    p_ang = pp["p"] / (kr[:, None] + 1)
    p_ang[:, 0] += kr / (kr + 1)
    kept = pp["keep"]
    assert np.all(p_ang[kept] >= 10**-2.5 * np.repeat(p_ang.max(axis=1), kept.sum(axis=1)) * (1 - 1e-12))
    rs = f._rays(f._geo, 0.0)
    los_p = rs.power[:, 0]
    nlos_p = rs.power[:, 1:].sum(axis=1)
    np.testing.assert_allclose(10 * np.log10(los_p / (kr[f._link_pair] / (kr[f._link_pair] + 1))), 0.0, atol=1e-9)
    assert np.all(nlos_p <= 1.0 / (kr[f._link_pair] + 1) + 1e-12)


def test_cosite_sectors_identical_t12():
    info = make_info(3, 30, 4)
    links = make_links(info, np.random.default_rng(0))
    links.los[:] = False
    lay = Layout(
        cell_pos_m=np.tile([0.0, 0.0, 25.0], (3, 1)),
        cell_azimuth_deg=np.array([30.0, 150.0, 270.0]),
        cell_site=np.zeros(3, dtype=int),
        ue_pos_m=links.ue_pos_m,
        ue_indoor=np.zeros(30, bool),
    )
    f = Stochastic38901Fading(scenario="uma", top_k_cells=None)
    f.bind(lay)
    f.reset(info)
    f.channel(links, 0.0, np.random.default_rng(0))
    assert f.pair_parameters()["ds"].size == 30  # one parameter set per (site, UE), shared by the 3 sectors
    rs = f._rays(f._geo, 0.0)
    g = f._geo
    a = np.flatnonzero((g.ues == 4) & (g.cells == 0))[0]
    b = np.flatnonzero((g.ues == 4) & (g.cells == 2))[0]
    np.testing.assert_array_equal(rs.tau_s[a], rs.tau_s[b])
    np.testing.assert_array_equal(rs.phases[a], rs.phases[b])


@pytest.mark.parametrize("cls", [CdlFading, Stochastic38901Fading])
def test_reproducible_bitwise_t17(cls):
    outs = []
    for _ in range(2):
        _info, links, f = _setup(cls, speed_kmh=30, top_k_cells=2)
        rng = np.random.default_rng(5)
        outs.append([f.channel(links, s * 1e-3, rng).gain.copy() for s in range(5)])
    for a, b in zip(*outs, strict=True):
        np.testing.assert_array_equal(a, b)


def test_temporal_correlation_matches_ray_doppler():
    # ensemble autocorrelation of H(t) vs the model's Σ_r P_r e^{j2πν_r τ} (eq. 7.5-25)
    _info, links, f = _setup(Stochastic38901Fading, n_cells=3, n_ues=300, n_rb=1, los=False, top_k_cells=None,
                            speed_kmh=30, scenario="umi", bs_element="isotropic", polarization=False)  # fmt: skip
    rng = np.random.default_rng(0)
    f.channel(links, 0.0, rng)
    st = f._states["siso"]
    h0 = st.response()[:, 0, 0].copy()
    for lag in (2e-3, 10e-3):
        f.channel(links, lag, rng)
        h1 = st.response()[:, 0, 0]
        emp = np.real(np.vdot(h0, h1)) / np.vdot(h0, h0).real
        w = np.abs(st.coef[:, :, 0]) ** 2
        theo = np.sum(w * np.cos(2 * np.pi * st.nu * lag)) / np.sum(w)
        assert emp == pytest.approx(theo, abs=0.05)
    assert theo < 0.9  # the channel actually decorrelates at 30 km/h, 3.5 GHz, 10 ms


def test_doppler_los_ray_t13():
    # CDL-D with a very strong LOS ray, UE moving radially away from the BS at 30 km/h, 3.5 GHz
    info, links, f = _setup(CdlFading, n_cells=1, n_ues=1, n_rb=1, cdl_model="D", k_desired_db=40.0,
                            bs_element="isotropic", top_k_cells=None)  # fmt: skip
    th, ph = np.radians(links.theta_deg[0, 0]), np.radians(links.phi_deg[0, 0])
    away = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])  # BS -> UE direction
    links.ue_vel_mps = (away * 30 / 3.6)[None, :]
    rng = np.random.default_rng(0)
    dt, n = 5e-4, 4000
    h = np.array([f.channel(links, i * dt, rng) and f._states["siso"].response()[0, 0, 0] for i in range(n)])
    spec = np.abs(np.fft.fft(h * np.hanning(n)))
    fr = np.fft.fftfreq(n, dt)
    expected = -30 / 3.6 * info.fc_hz / C0
    assert expected == pytest.approx(-97.3, abs=0.1)
    assert fr[np.argmax(spec)] == pytest.approx(expected, abs=1.0)


def test_procedure_a_mobility_update():
    _info, links, f = _setup(Stochastic38901Fading, n_cells=1, n_ues=50, n_rb=4, los=True, top_k_cells=None,
                            scenario="umi", speed_kmh=3)  # fmt: skip
    rng = np.random.default_rng(0)
    f.channel(links, 0.0, rng)
    before = f.pair_parameters()
    h_before = f._states["siso"].response().copy()
    move = np.array([0.4, 0.3, 0.0])  # 0.5 m: below update distance -> no change of clusters
    links.ue_pos_m = links.ue_pos_m + move
    f.channel(links, 1e-3, rng)
    np.testing.assert_array_equal(f.pair_parameters()["tau_abs"], before["tau_abs"])
    links.ue_pos_m = links.ue_pos_m + 2 * move  # total 1.5 m -> update
    f.channel(links, 2e-3, rng)
    after = f.pair_parameters()
    disp = 3 * move
    # NLOS clusters: delay change −r̂_rx·Δx/c (eq. 7.6-9); LOS cluster: d3D/c of the new position
    aoa, zoa = np.radians(before["aoa"]), np.radians(before["zoa"])
    r = np.stack([np.sin(zoa) * np.cos(aoa), np.sin(zoa) * np.sin(aoa), np.cos(zoa)], axis=-1)
    d_tau = after["tau_abs"] - before["tau_abs"]
    # (two 0.75 m sub-steps rotate the arrival directions in between -> small second-order deviation)
    np.testing.assert_allclose(d_tau[:, 1:], -(r[:, 1:] @ disp) / C0, rtol=0.05, atol=0.05 * 1.5 / C0)
    np.testing.assert_allclose(after["tau_abs"][:, 0], after["d3d"] / C0, rtol=1e-12)
    rel = after["xy"] - after["bs_xy"]
    np.testing.assert_allclose(after["aod"][:, 0], np.degrees(np.arctan2(rel[:, 1], rel[:, 0])), atol=1e-9)
    # small move: channel stays strongly correlated (continuity)
    h_after = f._states["siso"].response()
    c = np.abs(np.vdot(h_before, h_after)) / np.sqrt(np.vdot(h_before, h_before).real * np.vdot(h_after, h_after).real)
    assert c > 0.3


def test_spatial_consistency_cluster_variables():
    # §7.6.3.1: cluster RVs are spatial fields with d_cor of Tab. 7.6.3.1-2 (UMa NLOS 50 m)
    info, links, f = _setup(Stochastic38901Fading, n_cells=1, n_ues=4, n_rb=2, los=False, scenario="uma",
                            top_k_cells=None, spatial_consistency=True)  # fmt: skip
    f.channel(links, 0.0, np.random.default_rng(0))
    rng = np.random.default_rng(1)
    n = 3000
    xy = rng.uniform(-3000, 3000, (n, 2))
    z = np.zeros(n, dtype=np.int64)

    def crv(p):
        info_ = {"site": z, "state": z + 1, "floor": z, "xy": p}
        return stats.norm.ppf(f._crv("X", 0, np.arange(n), info_, False)).ravel()

    a = crv(xy)
    assert np.corrcoef(a, crv(xy + np.array([0.5, 0.0])))[0, 1] > 0.95
    assert np.corrcoef(a, crv(xy + np.array([50.0, 0.0])))[0, 1] == pytest.approx(math.exp(-1.0), abs=0.08)
    assert abs(np.corrcoef(a, crv(xy + np.array([1000.0, 0.0])))[0, 1]) < 0.05
    f2 = Stochastic38901Fading(scenario="uma", spatial_consistency=False)
    f2.reset(info)
    f2.channel(links, 0.0, np.random.default_rng(0))
    info_ = {"site": z, "state": z + 1, "floor": z, "xy": xy}
    h = f2._crv("X", 0, np.arange(n, dtype=np.int64), info_, False)
    assert abs(np.corrcoef(h[:, 0], h[:, 1])[0, 1]) < 0.05


# ============================================================================ lsp_coupled
def test_lsp_coupled_shares_generator_and_sf_ds_correlation():
    n = 3000
    info = make_info(1, n, 2)
    rng = np.random.default_rng(0)
    xy = rng.uniform(-20000, 20000, (n, 2))
    pos = np.column_stack([xy, np.full(n, 1.5)])
    lay = Layout(cell_pos_m=np.array([[0.0, 0.0, 25.0]]), cell_azimuth_deg=np.zeros(1), cell_site=np.zeros(1, int),
                 ue_pos_m=pos, ue_indoor=np.zeros(n, bool))  # fmt: skip
    sh = LspCoupledShadowing(scenario="uma")
    sh.bind(lay)
    sh.reset(info)
    los = np.zeros((1, n), dtype=bool)
    sf = sh.sample(pos, los, np.random.default_rng(1), ue_idx=np.arange(n))[0]
    assert np.std(sf) == pytest.approx(6.0, rel=0.05)
    assert find_generator(lay, ("uma",)) is sh.generator
    links = make_links(info, np.random.default_rng(2))
    links.ue_pos_m = pos
    links.los = los
    f = Stochastic38901Fading(scenario="uma", top_k_cells=None)
    f.bind(lay)
    f.reset(info)
    f.channel(links, 0.0, np.random.default_rng(3))
    ds = f.pair_parameters()["ds"][f._link_pair]
    order = np.argsort(f._geo.ues)
    assert np.corrcoef(sf, np.log10(ds[order]))[0, 1] == pytest.approx(-0.4, abs=0.05)


# ============================================================================ contracts
@pytest.mark.parametrize("cls", [CdlFading, Stochastic38901Fading])
def test_fading_contracts(cls):
    assert assert_contracts("fading", cls)


def test_lsp_coupled_contracts():
    assert assert_contracts("shadowing", LspCoupledShadowing)
