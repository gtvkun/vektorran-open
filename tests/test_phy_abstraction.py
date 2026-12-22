"""phy/abstraction: ESM, curvesets, BLER and the link_abstraction components."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from vektorran.phy.abstraction.analytic import build_analytic_curves
from vektorran.phy.abstraction.component import EesmAbstraction, EsmAbstraction, resolve_modcod
from vektorran.phy.abstraction.curveset import (
    DATA_DIR,
    CurvesetError,
    _load,
    load_curveset,
    write_curveset,
)
from vektorran.phy.abstraction.esm import esm_masked, esm_rows
from vektorran.phy.tables import MCS_TO_MODCOD, MODCODS
from vektorran.testing import assert_contracts
from vektorran.testing.fixtures import make_info

QPSK_MC = int(MCS_TO_MODCOD[1][0])  # QPSK 120/1024


def _eff(vals: list[float], method: str, **kw: object) -> float:
    v = np.asarray(vals, dtype=float)
    return float(esm_rows(v, np.zeros(v.size, dtype=int), 1, method, **kw)[0])  # type: ignore[arg-type]


# ----------------------------------------------------------------------------- ESM
def test_eesm_e1() -> None:
    assert _eff([1, 10], "eesm", beta_row=np.array([1.0])) == pytest.approx(1.69302, abs=1e-5)
    assert _eff([1, 10], "eesm", beta_row=np.array([5.0])) == pytest.approx(3.70085, abs=1e-5)


def test_esm_constant_e2() -> None:
    for g in (0.01, 1.0, 7.3, 300.0):
        for beta in (0.5, 3.0, 50.0):
            assert _eff([g] * 7, "eesm", beta_row=np.array([beta])) == pytest.approx(g, rel=1e-9)
        for qm in (2, 4, 6, 8):
            assert _eff([g] * 7, "miesm", qm_row=np.array([qm])) == pytest.approx(g, rel=1e-6)


def test_miesm_e3() -> None:
    e = _eff([1, 10], "miesm", qm_row=np.array([2]))
    assert 10 * np.log10(e) == pytest.approx(3.27, abs=0.02)


def test_esm_monotone_and_bounds_e4_e5() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        g = 10 ** (rng.uniform(-10, 30, 12) / 10)
        bump = g.copy()
        bump[rng.integers(12)] *= 3.0
        for method, kw in (("miesm", {"qm_row": np.array([4])}), ("eesm", {"beta_row": np.array([4.0])})):
            a, b = _eff(list(g), method, **kw), _eff(list(bump), method, **kw)
            assert b >= a - 1e-9 * a
            assert g.min() - 1e-12 <= a <= g.mean() + 1e-9


def test_esm_masked_shapes_and_empty() -> None:
    s = np.ones((3, 4, 2)) * np.array([1.0, 4.0])
    m = np.zeros((3, 4, 2), dtype=bool)
    m[1, :2] = True
    m[2] = True
    out = esm_masked(s, m, "mean")
    assert np.isnan(out[0]) and out[1] == pytest.approx(2.5) and out[2] == pytest.approx(2.5)
    assert np.all(np.isnan(esm_rows(np.zeros(0), np.zeros(0, int), 3, "min")))
    with pytest.raises(ValueError):
        esm_rows(np.ones(2), np.zeros(2, int), 1, "eesm")


# ----------------------------------------------------------------------------- curveset
def test_embedded_curveset_loads_and_is_reproducible() -> None:
    cs = load_curveset()
    assert cs.name == "analytic-v1" and cs.meta["method"] == "normal-approx-bicm"
    assert cs.bler.shape == (MODCODS.shape[0], 9, cs.snr_db.size)
    assert np.array_equal(cs.n_re_ref, 132 * np.array([1, 2, 4, 8, 16, 32, 64, 128, 273]))
    assert cs.eesm_beta is not None and np.all(np.isfinite(cs.eesm_beta)) and np.all(cs.eesm_beta > 0)
    gap = cs.meta["params"]["implementation_gap_db"]
    ref = build_analytic_curves(cs.snr_db, gap_db=gap)
    assert np.allclose(ref.bler, cs.bler, atol=1e-12)
    assert np.array_equal(ref.tbs, cs.tbs)


def test_curveset_sha_and_version_checked(tmp_path: Path) -> None:
    d = tmp_path / "cs"
    shutil.copytree(DATA_DIR / "analytic-v1", d)
    load_curveset(d)
    meta = json.loads((d / "curveset.json").read_text(encoding="utf-8"))
    meta["sha256"] = "0" * 64
    (d / "curveset.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(CurvesetError, match="SHA-256"):
        load_curveset(d)
    meta["format_version"] = 99
    (d / "curveset.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(CurvesetError, match="format_version"):
        load_curveset(d)
    with pytest.raises(CurvesetError, match="not found"):
        load_curveset("no-such-curveset")


def _synthetic(tmp_path: Path) -> Path:
    """Two-size curveset with NaN padding at both edges and an interior hole."""
    snr = np.arange(-20.0, 40.01, 1.0)
    m = MODCODS.shape[0]
    base = 1.0 / (1.0 + np.exp((snr - 5.0) * 2.0))
    bler = np.tile(base, (m, 2, 1))
    bler[..., :10] = np.nan  # not simulated at low SNR
    bler[..., 30] = np.nan  # interior hole
    bler[..., 40:] = np.nan  # not simulated at high SNR
    bler[..., 39] = 0.0  # last simulated point: zero errors (log10(0) trap)
    n_re = np.tile(np.array([132, 1320]), (m, 1))
    z = np.zeros((m, 2), dtype=np.int64)
    meta = {
        "name": "syn",
        "modcods": [{"id": i, "qm": int(q), "r1024": float(r)} for i, (q, r, _) in enumerate(MODCODS)],
    }
    zi = np.zeros(bler.shape, np.int64)
    arrays = {
        "snr_db": snr,
        "bler": bler,
        "errors": zi,
        "trials": zi,
        "n_re": n_re,
        "tbs": z,
        "fit_mu_db": z.astype(float),
        "fit_sigma_db": z.astype(float),
    }
    return write_curveset(tmp_path / "syn", meta, arrays)


def test_curveset_edges_never_nan(tmp_path: Path) -> None:
    cs = load_curveset(_synthetic(tmp_path))
    assert np.all(np.isfinite(cs.bler))
    x = np.array([-np.inf, -100, -20, -10.5, 5.0, 5.5, 18.5, 19.0, 19.5, 25, 100, np.inf, np.nan])
    p = cs.bler_db(x, np.zeros(x.size, int), np.full(x.size, 500))
    assert np.all(np.isfinite(p)) and np.all((p >= 0) & (p <= 1))
    assert p[0] == 1.0 and p[1] == 1.0 and p[-1] == 1.0  # −inf / far below / NaN
    assert p[-2] == 0.0 and p[-3] == 0.0 and p[9] == 0.0  # +inf / far above / beyond last point
    assert p[4] == pytest.approx(0.5, abs=1e-9)
    assert np.all(np.diff(p[:-1]) <= 1e-12)
    # interior hole was filled by log-interpolation
    assert 0 < cs.bler[0, 0, 30] < cs.bler[0, 0, 29]


@pytest.mark.parametrize("size_interp", [False, True])
def test_curveset_bler_monotone_and_finite(size_interp: bool) -> None:
    cs = load_curveset()
    x = np.linspace(-30, 50, 401)
    for mc in range(0, MODCODS.shape[0], 3):
        for n in (1, 132, 500, 5000, 36036, 1e7):
            p = cs.bler_db(x, np.full(x.size, mc), np.full(x.size, n), size_interp=size_interp)
            assert np.all(np.isfinite(p)) and np.all((p >= 0) & (p <= 1))
            assert np.all(np.diff(p) <= 1e-12)
            assert p[0] > 0.99 and p[-1] == 0.0
    with pytest.raises(ValueError):
        cs.bler_db(np.zeros(2), np.array([-1, 0]), np.ones(2))


def test_threshold_table_consistent() -> None:
    cs = load_curveset()
    mc = np.arange(MODCODS.shape[0])
    for n in (132, 2112, 36036):
        th = cs.snr_at_bler(mc, np.full(mc.size, n), 0.1)
        p = cs.bler_db(th, mc, np.full(mc.size, n))
        assert np.allclose(p, 0.1, rtol=0.02)
        thp = cs.snr_at_bler(mc, np.full(mc.size, n), 0.1, interp="probit")
        assert np.allclose(cs.bler_db(thp, mc, np.full(mc.size, n), interp="probit"), 0.1, rtol=0.02)
        # thresholds grow with efficiency within a modulation order (TBS quantization may tie them)
        for q in (2, 4, 6, 8):
            sel = np.flatnonzero(MODCODS[:, 0] == q)
            assert np.all(np.diff(th[sel]) >= -1e-9)
    # bigger block ⇒ lower 10 % threshold (steeper curve) for a fixed modcod
    assert np.all(cs.snr_at_bler(mc, 132 * 273, 0.1) <= cs.snr_at_bler(mc, 132, 0.1) + 1e-9)


# ----------------------------------------------------------------------------- component
@pytest.mark.parametrize("cls", [EsmAbstraction, EesmAbstraction])
def test_contracts(cls: type) -> None:
    assert_contracts("link_abstraction", cls)


def test_component_modes_agree_at_reference_size() -> None:
    info = make_info()
    tab, ana = EsmAbstraction(), EsmAbstraction(bler_mode="analytic")
    thr, prb = EsmAbstraction(bler_mode="threshold"), EsmAbstraction(bler_interp="probit")
    for c in (tab, ana, thr, prb):
        c.reset(info)
    cs = tab.curves
    x = np.linspace(-10, 30, 81)
    for mc in (0, 10, 25, 42):
        n_re = np.full(x.size, 2112)
        k = np.full(x.size, mc)
        a = tab.bler(x, k, n_re)
        b = ana.bler(x, k, n_re, tbs_bits=np.full(x.size, cs.tbs[mc, 4]))
        # log10 interpolation on the 0.2 dB grid underestimates steep waterfalls between nodes;
        # the probit domain is nearly exact for normal-approximation curves
        assert np.max(np.abs(a - b)) < 0.15
        assert np.max(np.abs(prb.bler(x, k, n_re) - b)) < 0.01
        t = thr.bler(x, k, n_re)
        assert set(np.unique(t)) <= {0.0, 1.0} and np.all(np.diff(t) <= 0)
    # NaN SINR and zero-size blocks → 1
    assert np.all(tab.bler(np.array([np.nan, 10.0]), np.array([3, 3]), np.array([132, 0])) == 1.0)


def test_effective_sinr_unknown_modcod_and_eesm() -> None:
    info = make_info()
    mi_, ee = EsmAbstraction(), EesmAbstraction()
    mi_.reset(info)
    ee.reset(info)
    rng = np.random.default_rng(3)
    s = 10 ** (rng.uniform(-5, 25, (4, 8, 1)) / 10)
    mask = np.ones_like(s, dtype=bool)
    for comp in (mi_, ee):
        e = comp.effective_sinr(s, mask, np.array([-1, 0, 20, 42]))
        lo = 10 * np.log10(s.reshape(4, -1).min(axis=1))
        hi = 10 * np.log10(s.reshape(4, -1).max(axis=1))
        assert np.all(e >= lo - 1e-9) and np.all(e <= hi + 1e-9)
    # EESM with β calibrated to MIESM stays close to MIESM on a frequency-selective channel
    d = mi_.effective_sinr(s, mask, np.full(4, 20)) - ee.effective_sinr(s, mask, np.full(4, 20))
    assert np.all(np.abs(d) < 1.5)


def test_resolve_modcod_and_decode() -> None:
    mc = resolve_modcod(np.array([-1, -1, 5, -1]), np.array([100, 5000, 1, 10**9]), np.array([1000, 1000, 1, 1000]))
    assert mc[2] == 5 and MODCODS[mc[0], 2] >= 0.1 and MODCODS[mc[1], 2] >= 5.0
    assert mc[3] == np.argmax(MODCODS[:, 2])
    assert np.all(resolve_modcod(np.array([-1, -1]), None, np.ones(2)) == 0)
    link = EsmAbstraction()
    p = np.full(100_000, 0.3)
    ack = link.decode(p, np.random.default_rng(0))
    assert ack.dtype == bool and abs(1 - ack.mean() - 0.3) < 0.01


def test_custom_beta_options(tmp_path: Path) -> None:
    f = tmp_path / "beta.json"
    f.write_text(json.dumps({"eesm_beta": [2.0] * MODCODS.shape[0]}), encoding="utf-8")
    a = EesmAbstraction(beta_file=str(f))
    b = EesmAbstraction(eesm_beta=2.0)
    s = np.array([[[1.0], [10.0]]])
    m = np.ones_like(s, dtype=bool)
    assert a.effective_sinr(s, m, np.array([3]))[0] == pytest.approx(b.effective_sinr(s, m, np.array([3]))[0])
    _load.cache_clear()
