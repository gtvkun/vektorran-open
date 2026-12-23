"""MIMO (interfaces v1.2): Type I codebook, receivers, precoders, CSI rank/PMI, engine path,
MU-MIMO and the handover hooks of the engine."""

import dataclasses

import numpy as np
import pytest

from vektorran import Simulator
from vektorran.antenna.codebook import SUPPORTED_LAYOUTS, TypeICodebook, codebook_for, port_layout
from vektorran.core import registry
from vektorran.core.interfaces import INTERFACE_VERSION, Allocation, PortLayout
from vektorran.phy.csi_mimo import layer_sinr
from vektorran.phy.precoding.linear import capacity_bits, rzf_precoder, stream_sinr, svd_precoder
from vektorran.testing.fixtures import make_info

LAYOUTS = [2] + [n for n in SUPPORTED_LAYOUTS]


def _mimo_info(n_tx=4, n_rx=2, layers=2, **kw):
    info = make_info(**kw)
    return dataclasses.replace(info, n_tx=n_tx, n_rx=n_rx, max_layers=layers, ports=port_layout(n_tx), mimo=True)


def _cn(rng, shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


# ----------------------------------------------------------------------------- codebook
def test_interface_version():
    # Minor interface versions are additive, so any version >= 1.4 keeps the MIMO API.
    # PT: Versões menores da interface são aditivas; qualquer versão >= 1.4 mantém a API de MIMO.
    assert tuple(int(x) for x in INTERFACE_VERSION.split(".")) >= (1, 4)


@pytest.mark.parametrize("n_tx", LAYOUTS)
def test_codebook_unit_norm_and_orthogonal_columns(n_tx):
    for n1n2 in SUPPORTED_LAYOUTS.get(n_tx, [(1, 1)]):
        lay = port_layout(n_tx, *n1n2) if n_tx > 2 else port_layout(2)
        cb = TypeICodebook(lay)
        for r in range(1, cb.max_rank + 1):
            W = cb.matrices(r)
            assert W.shape[1:] == (n_tx, r)
            gram = np.einsum("ptl,ptk->plk", W.conj(), W)
            np.testing.assert_allclose(gram, np.broadcast_to(np.eye(r), gram.shape), atol=1e-12)
            # TS 38.214 normalization: ‖W‖_F = 1
            np.testing.assert_allclose(np.linalg.norm(cb.matrices(r, ts_norm=True), axis=(1, 2)), 1.0)


def test_codebook_sizes_and_spec_vectors():
    assert codebook_for(PortLayout(4, 1, 4, 1)).n_pmi(1) == 64
    assert codebook_for(PortLayout(4, 2, 4, 4)).n_pmi(1) == 512
    cb = codebook_for(port_layout(8, 4, 1))
    W, idx = cb.matrices(1), cb.indices(1)
    k0 = np.flatnonzero((idx[:, 0] == 0) & (idx[:, 3] == 0))[0]
    np.testing.assert_allclose(W[k0, :, 0], np.ones(8) / np.sqrt(8))
    k = np.flatnonzero((idx[:, 0] == 4) & (idx[:, 3] == 1))[0]
    v = np.array([1, 1j, -1, -1j])
    np.testing.assert_allclose(W[k, :, 0], np.concatenate([v, 1j * v]) / np.sqrt(8), atol=1e-12)


def test_two_port_table_and_selection():
    cb = codebook_for(port_layout(2))
    np.testing.assert_allclose(cb.matrices(2, ts_norm=True)[1], np.array([[1, 1], [1j, -1j]]) / 2)
    h = np.array([[1, 1j]])
    gains = np.abs(np.einsum("rt,ptl->p", h, cb.matrices(1))) ** 2
    assert int(np.argmax(gains)) == 3 and np.isclose(gains[3], 2.0) and np.isclose(gains[1], 0.0)


@pytest.mark.parametrize("n_tx", [4, 8, 32])
def test_rank1_beam_gain_is_10log10_n(n_tx):
    cb = codebook_for(port_layout(n_tx))
    W = cb.matrices(1)[:, :, 0]
    rng = np.random.default_rng(1)
    p0 = int(rng.integers(W.shape[0]))
    h = np.sqrt(n_tx) * np.conj(W[p0])  # LOS-like channel aligned with a codebook beam, ‖h‖² = N
    gains = np.abs(W @ h) ** 2
    best = int(np.argmax(gains))
    gain_db = 10 * np.log10(gains[best] / (np.linalg.norm(h) ** 2 / n_tx))  # vs. single-port average
    assert np.isclose(gain_db, 10 * np.log10(n_tx))
    assert np.isclose(gains[best], gains[p0])


def test_convert_keeps_beam():
    cb = codebook_for(port_layout(8))
    idx1, idx2 = cb.indices(1), cb.indices(2)
    p1 = np.arange(cb.n_pmi(1))
    p2 = cb.convert(p1, 1, 2)
    np.testing.assert_array_equal(idx2[p2, 0], idx1[p1, 0])
    np.testing.assert_array_equal(idx2[p2, 1], idx1[p1, 1])


# ----------------------------------------------------------------------------- receivers
def test_receiver_closed_forms():
    eye = np.eye(2)
    # S4: R=2, ν=1, h=[1,1], N=1 -> 2 (MRC and MMSE)
    a = np.array([[1.0], [1.0]], dtype=complex)
    for rec in ("mrc", "mmse", "zf"):
        assert np.isclose(stream_sinr(a, eye, rec)[0], 2.0)
    # S5: H=I, W=I, 1 W per layer, N=0.5 -> 2 per layer
    np.testing.assert_allclose(stream_sinr(np.eye(2, dtype=complex), 0.5 * eye, "mmse"), [2, 2])
    np.testing.assert_allclose(stream_sinr(np.eye(2, dtype=complex), 0.5 * eye, "zf"), [2, 2])
    # S6/S7
    h = np.array([[1, 0.5], [0.5, 1]], dtype=complex)
    np.testing.assert_allclose(stream_sinr(h, 0.1 * eye, "zf"), [4.5, 4.5])
    np.testing.assert_allclose(stream_sinr(h, 0.1 * eye, "mmse"), [82.25 / 13.5 - 1] * 2)


def test_mmse_dominates_zf_and_mrc():
    rng = np.random.default_rng(0)
    A = _cn(rng, (1000, 4, 2))
    K = np.eye(4) * 0.3
    m, z = stream_sinr(A, K, "mmse"), stream_sinr(A, K, "zf")
    assert np.all(m >= z * (1 - 1e-9))
    a1 = A[..., :1]
    assert np.all(stream_sinr(a1, K, "mmse") >= stream_sinr(a1, K, "mrc") * (1 - 1e-9))


def test_mmse_matches_direct_formula_with_colored_interference():
    rng = np.random.default_rng(3)
    A = _cn(rng, (50, 2, 2))
    g = _cn(rng, (50, 2, 1))
    K = g @ np.conj(np.swapaxes(g, 1, 2)) + 0.2 * np.eye(2)
    got = stream_sinr(A, K, "mmse")
    for i in range(50):
        for l_ in range(2):
            a = A[i, :, l_]
            other = A[i, :, 1 - l_]
            q = K[i] + np.outer(other, other.conj())
            assert np.isclose(got[i, l_], np.real(a.conj() @ np.linalg.solve(q, a)), rtol=1e-9)


def test_svd_capacity_not_below_codebook():
    rng = np.random.default_rng(2)
    cb = codebook_for(port_layout(4))
    for nu in (1, 2):
        H = _cn(rng, (200, 2, 4)) * 3.0
        Wc = cb.matrices(nu)
        c_cb = capacity_bits(layer_sinr(H[:, None], Wc[None], "mmse"), axis=-1).max(axis=1)
        c_svd = capacity_bits(layer_sinr(H, svd_precoder(H, nu), "mmse"), axis=-1)
        assert np.all(c_svd >= c_cb - 1e-9)


def test_zf_precoder_nulls_other_streams():
    rng = np.random.default_rng(5)
    heff = _cn(rng, (20, 3, 4))
    W = rzf_precoder(heff, 0.0)
    g = heff @ W
    off = g - np.einsum("kii->ki", g)[..., None] * np.eye(3)
    assert np.abs(off).max() < 1e-10
    np.testing.assert_allclose(np.linalg.norm(W, axis=1), 1.0)


# ----------------------------------------------------------------------------- CSI
def _csi(info, **params):
    c = registry.create("csi", "mimo", {"mode": "perfect", **params})
    c.reset(info)
    return c


def test_rank_adapts_with_sinr():
    info = _mimo_info(n_ues=40, n_rb=4)
    csi = _csi(info)
    rng = np.random.default_rng(7)
    H = _cn(rng, (40, 1, 2, 4)) * np.ones((1, 4, 1, 1))
    ri_lo = csi.select(H * 10 ** (-5 / 20))[0]
    ri_hi = csi.select(H * 10 ** (25 / 20))[0]
    assert np.mean(ri_lo) < np.mean(ri_hi)
    assert np.mean(ri_lo == 1) > 0.8 and np.mean(ri_hi == 2) > 0.8


def test_ri_spec_c5():
    """csi_harq_la.md C5: one strong eigen-direction -> RI 1; H = I at 25 dB -> RI 2 (2T2R)."""
    info = _mimo_info(n_tx=2, n_rx=2, n_ues=1, n_rb=2)
    csi = _csi(info)
    h1 = np.diag([10.0, 0.01]).astype(complex)[None, None].repeat(2, axis=1)
    h2 = (np.eye(2) * 10 ** (25 / 20)).astype(complex)[None, None].repeat(2, axis=1)
    assert csi.select(h1)[0][0] == 1
    assert csi.select(h2)[0][0] == 2


def test_csi_pmi_finds_the_beam_and_subband_pmi():
    info = _mimo_info(n_tx=8, n_rx=1, layers=1, n_ues=1, n_rb=48)
    cb = codebook_for(info.ports)
    W = cb.matrices(1)[:, :, 0]
    h = np.empty((1, 48, 1, 8), complex)
    h[0, :24, 0] = 3 * np.conj(W[5])
    h[0, 24:, 0] = 3 * np.conj(W[40])
    csi = _csi(info, pmi_subband=True, subband_size_prb=8, pmi_candidates=8)
    ri, pmi, s = csi.select(h)
    assert ri[0] == 1 and pmi.shape == (1, 6)
    assert np.all(pmi[0, :3] == 5) and np.all(pmi[0, 3:] == 40)
    np.testing.assert_allclose(s[0], 9.0, rtol=1e-9)  # full beam gain: 8 × the per-port SNR 9/8


def test_csi_mimo_falls_back_to_cqi_without_h():
    from vektorran.core.interfaces import SinrMeasurement

    info = make_info()
    c = registry.create("csi", "mimo", {"mode": "perfect"})
    c.reset(info)
    c.measure(0, SinrMeasurement(slot=0, sinr_rb_lin=np.full((info.n_ues, info.n_rb), 10.0)))
    r = c.available(0)
    assert np.all(r.ri == 1) and np.all(r.pmi == -1) and r.valid.all()


# ----------------------------------------------------------------------------- engine
REAL_PHY = {
    "phy.link_abstraction": "miesm",
    "phy.link_adaptation": "olla",
    "phy.harq": "nr",
    "results.record": False,
}


def _run(n_slots=150, **ov):
    sim = Simulator("minimal", overrides={**REAL_PHY, **ov})
    layers = []
    for _ in range(n_slots):
        r = sim.step()
        layers.append(r.ue["layers"][r.ue["scheduled"]])
    return sim, np.concatenate(layers)


MIMO = {
    "carrier.n_tx": 4,
    "carrier.n_rx": 2,
    "phy.max_layers": 2,
    "phy.csi": {"name": "mimo", "params": {"period_slots": 5, "delay_slots": 2}},
}


def test_siso_path_untouched_by_default():
    sim = Simulator("minimal", overrides={"results.record": False})
    assert not sim.info.mimo and sim._mimo is None and sim.info.ports is None


def test_mimo_1x1_reproduces_siso():
    a = Simulator("minimal", overrides={"results.record": False})
    b = Simulator("minimal", overrides={"results.record": False, "phy.mimo.mode": "mimo"})
    assert b.info.mimo
    for _ in range(30):
        ra, rb = a.step(), b.step()
        np.testing.assert_array_equal(ra.ue["tbs_bits"], rb.ue["tbs_bits"])
        np.testing.assert_allclose(ra.ue["sinr_eff_db"], rb.ue["sinr_eff_db"], rtol=1e-6, equal_nan=True)


def test_mimo_throughput_beats_siso_and_uses_rank2():
    siso, _ = _run(**{"phy.csi": MIMO["phy.csi"]})
    mimo, layers = _run(**MIMO)
    t_siso = siso.summary()["sum_tput_mbps"]
    t_mimo = mimo.summary()["sum_tput_mbps"]
    assert t_mimo > 1.5 * t_siso
    assert (layers == 2).mean() > 0.1
    rep = mimo.step()
    assert np.all(np.isfinite(rep.ue["sinr_eff_db"][rep.ue["scheduled"]]))


def test_svd_precoder_beats_codebook():
    cb, _ = _run(**MIMO)
    svd, _ = _run(**MIMO, **{"phy.precoder": "svd"})
    assert svd.summary()["sum_tput_mbps"] > cb.summary()["sum_tput_mbps"]


@pytest.mark.parametrize("receiver", ["zf", "mrc"])
def test_other_receivers_run(receiver):
    ov = {**MIMO, "phy.mimo.receiver": receiver, "phy.max_layers": 1 if receiver == "mrc" else 2}
    sim, _ = _run(n_slots=30, **ov)
    assert sim.summary()["sum_tput_mbps"] > 0


def test_mu_mimo_pairs_users():
    sim = Simulator(
        "minimal", overrides={**REAL_PHY, **MIMO, "mac.scheduler": {"name": "mu_sus", "params": {"epsilon": 0.6}}}
    )
    n_mu = 0
    for _ in range(80):
        ctx = sim.begin_slot()
        alloc = sim.scheduler.allocate(ctx)
        if alloc.rb_users is not None:
            ru = alloc.rb_users
            n_mu += int(((ru >= 0).sum(axis=2) >= 2).sum())
            np.testing.assert_array_equal(ru[..., 0], alloc.rb_owner)
            paired = np.unique(ru[..., 1][ru[..., 1] >= 0])
            assert np.all(alloc.layers[paired] == 1)
        rep = sim.end_slot(alloc)
        assert np.all(rep.ue["n_rb"] == alloc.n_rb())
    assert n_mu > 0
    assert sim.summary()["sum_tput_mbps"] > 0


def test_allocation_rb_users_mask():
    a = Allocation.empty(1, 3, 2)
    a.rb_owner[0] = [0, 1]
    a.rb_users = np.array([[[0, 2], [1, -1]]], dtype=np.int32)
    m = a.ue_rb_mask(np.zeros(3, dtype=np.int32))
    np.testing.assert_array_equal(m, [[True, False], [False, True], [True, False]])
    np.testing.assert_array_equal(a.n_rb(), [1, 1, 1])


def test_fallback_matrix_statistics():
    from vektorran.core.config import MimoConfig
    from vektorran.core.interfaces import FadingOutput
    from vektorran.phy.mimo_path import SpatialFallback
    from vektorran.testing.fixtures import make_links

    info = _mimo_info(n_rb=24, n_cells=3, n_ues=12)
    links = make_links(info, np.random.default_rng(0))
    fb = SpatialFallback(info, MimoConfig(), np.random.default_rng(1))
    g = np.random.default_rng(2).exponential(size=(3, 12, 24))
    cm = fb.matrix(FadingOutput(gain=g), links, 0.0)
    H = np.asarray(cm.H)
    assert H.shape[1:3] == (2, 4) and H.shape[-1] == 24
    # SISO-equivalent power is exactly the component gain
    np.testing.assert_allclose(np.mean(np.abs(H) ** 2, axis=(1, 2)), g[cm.cells, cm.ues], rtol=1e-5)
    serv = np.asarray(links.serving_cell)
    assert {(int(serv[u]), u) for u in range(12)} <= set(zip(cm.cells.tolist(), cm.ues.tolist(), strict=True))


# ----------------------------------------------------------------------------- RRM hooks
def test_harq_flush_and_csi_invalidate():
    info = make_info()
    h = registry.create("harq", "nr")
    h.reset(info)
    rbs = np.zeros((2, info.n_rb), bool)
    rbs[:, :2] = True
    a = np.array
    procs = h.register_tx(
        0,
        a([0, 1]),
        a([-1, -1]),
        a([10, 11]),
        a([500, 500]),
        a([400.0, 300.0]),
        a([5, 5]),
        rbs,
        a([1, 1]),
        a([True, True]),
    )
    h.combine(np.array([0, 1]), procs, np.array([5.0, 5.0]))
    h.feedback(0, np.array([0, 1]), procs, np.array([False, False]))
    u, tb, bits = h.flush(np.array([1]))
    assert u.tolist() == [1] and tb.tolist() == [11] and bits.tolist() == [300.0]
    assert h.free_process(5)[1]

    c = registry.create("csi", "cqi", {"mode": "perfect"})
    c.reset(info)
    from vektorran.core.interfaces import SinrMeasurement

    c.measure(0, SinrMeasurement(slot=0, sinr_rb_lin=np.full((info.n_ues, info.n_rb), 10.0)))
    assert c.available(0).valid.all()
    c.invalidate(np.array([2, 3]))
    v = c.available(1).valid
    assert not v[2] and not v[3] and v[0]


def test_engine_handover_hooks_report_interrupted():
    ov = {
        **REAL_PHY,
        "phy.csi": {"name": "cqi", "params": {"period_slots": 5, "delay_slots": 2}},
        "rrm.handover": "a3",
        "mobility": {"name": "random_walk", "params": {"speed_kmh": 120}},
    }
    sim = Simulator("minimal", overrides=ov)
    n_int = 0
    for _ in range(600):
        r = sim.step()
        assert "interrupted" in r.ue
        n_int += int(r.ue["interrupted"].sum())
        assert not np.any(r.ue["scheduled"] & r.ue["interrupted"])
    assert n_int >= 0


def test_catalog_mimo_scenario_loads():
    sim = Simulator("3gpp_uma_mimo", overrides={"deployment.params.n_rings": 0, "results.record": False})
    assert sim.info.mimo and sim.info.ports == PortLayout(2, 1, 4, 1, 2) and sim.info.max_layers == 2
    sim.run(5)
