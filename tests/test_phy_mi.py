"""phy/mi: BICM mutual information tables (link_abstraction.md §4.2, §6.4)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import brentq

from vektorran.phy import mi
from vektorran.phy.abstraction.analytic import bler_normal_approx

SNR = np.array([-5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0])
REF = {  # spec table, tolerance ±0.002
    2: [0.1977, 0.4859, 0.8592, 0.9967, 1.0000, 1.0000, 1.0000],
    4: [0.0843, 0.2248, 0.4829, 0.7909, 0.9821, 1.0000, 1.0000],
    6: [0.0533, 0.1406, 0.3004, 0.5281, 0.7797, 0.9669, 0.9999],
    8: [0.0394, 0.1036, 0.2195, 0.3789, 0.5715, 0.7805, 0.9521],
}


@pytest.mark.parametrize("qm", [2, 4, 6, 8])
def test_mi_reference_values(qm: int) -> None:
    assert np.allclose(mi.bicm_mi(SNR, qm), REF[qm], atol=2e-3)


@pytest.mark.parametrize("qm", [2, 4, 6, 8, 10])
def test_mi_monotone_bounds_and_inverse(qm: int) -> None:
    t = mi.bicm_table(qm)
    assert np.all(np.diff(t.mi) >= 0) and t.mi[0] > 0 and t.mi[-1] <= 1
    assert np.max(np.abs(t.cap - qm * t.mi)) < 1e-6
    assert np.all(t.var >= 0)
    # exact round trip in the strictly increasing region
    x = np.linspace(-19.0, 15.0, 57)
    x = x[mi.bicm_mi(x, qm) < t.inv_mi[-1] - 1e-9]
    assert np.allclose(mi.bicm_mi_inverse_db(mi.bicm_mi(x, qm), qm), x, atol=1e-6)
    # higher order ⇒ lower MI per bit at the same SNR
    if qm > 2:
        assert np.all(mi.bicm_table(qm).mi <= mi.bicm_table(qm - 2).mi + 1e-9)


def _mc_bicm_mi(qm: int, snr_db: float, n: int, rng: np.random.Generator) -> float:
    """Independent Monte Carlo on the 2-D constellation (Gray per axis, I bits then Q bits)."""
    mb = qm // 2
    m = 2**mb
    j = np.arange(m)
    gray = j ^ (j >> 1)
    lev = 2 * j - (m - 1)
    ii, qq = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    pts = (lev[ii] + 1j * lev[qq]).reshape(-1)
    pts = pts / np.sqrt(np.mean(np.abs(pts) ** 2))
    lab_i = (gray[ii.reshape(-1)][:, None] >> np.arange(mb)[None, ::-1]) & 1
    lab_q = (gray[qq.reshape(-1)][:, None] >> np.arange(mb)[None, ::-1]) & 1
    labels = np.concatenate([lab_i, lab_q], axis=1)  # [M², m]
    g = 10 ** (snr_db / 10)
    tx = rng.integers(0, pts.size, n)
    noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * np.sqrt(0.5 / g)
    y = pts[tx] + noise
    metric = -g * np.abs(y[:, None] - pts[None, :]) ** 2
    mx = metric.max(axis=1, keepdims=True)
    e = np.exp(metric - mx)
    s_all = e.sum(axis=1)
    tot = 0.0
    for k in range(qm):
        same = labels[:, k][None, :] == labels[tx, k][:, None]
        tot += np.mean(1 + np.log2((e * same).sum(axis=1) / s_all))
    return tot / qm


@pytest.mark.parametrize(("qm", "snr_db"), [(2, -2.0), (2, 5.0), (4, 0.0), (4, 10.0), (6, 5.0), (6, 15.0)])
def test_mi_vs_monte_carlo(qm: int, snr_db: float) -> None:
    est = _mc_bicm_mi(qm, snr_db, 200_000, np.random.default_rng(qm * 100 + int(snr_db)))
    assert abs(est - float(mi.bicm_mi(snr_db, qm))) < 4e-3


def test_shipped_table_matches_computation() -> None:
    if not mi.BICM_FILE.is_file():
        pytest.skip("bicm_mi.npz not generated")
    for qm in (2, 4):
        a, _c, v = mi.compute_raw(qm)
        with np.load(mi.BICM_FILE) as z:
            assert np.allclose(z[f"mi_{qm}"], a, atol=1e-12) and np.allclose(z[f"var_{qm}"], v, atol=1e-10)


def test_unsupported_qm() -> None:
    with pytest.raises(ValueError):
        mi.bicm_table(3)


# ----------------------------------------------------------------------------- normal approximation
@pytest.mark.parametrize(
    ("qm", "n_s", "k", "expected"), [(2, 1560, 384, -6.88), (4, 8112, 15696, 5.10), (6, 8112, 45059, 18.53)]
)
def test_normal_approx_cases(qm: int, n_s: int, k: int, expected: float) -> None:
    g = brentq(lambda x: float(bler_normal_approx(x, qm, n_s, k)) - 0.1, -19.0, 39.0)
    assert g == pytest.approx(expected, abs=0.05)


def test_normal_approx_properties() -> None:
    g = brentq(lambda x: float(bler_normal_approx(x, 2, 1560, 384)) - 0.1, -19.0, 39.0)
    assert float(bler_normal_approx(g - 0.2, 2, 1560, 384)) == pytest.approx(0.227, abs=0.01)
    assert float(bler_normal_approx(g + 0.2, 2, 1560, 384)) == pytest.approx(0.035, abs=0.01)
    x = np.linspace(-20, 40, 601)
    b = bler_normal_approx(x, 4, 2000, 3000)
    assert np.all(np.diff(b) <= 1e-12) and np.all((b >= 0) & (b <= 1))
    # longer block, same rate ⇒ steeper curve (lower BLER above, higher below the threshold)
    short, long_ = bler_normal_approx(x, 4, 500, 750), bler_normal_approx(x, 4, 5000, 7500)
    th = x[np.argmax(long_ <= 0.5)]
    assert np.all(long_[x > th + 1] <= short[x > th + 1] + 1e-12)
    assert np.all(long_[x < th - 1] >= short[x < th - 1] - 1e-12)
    assert float(bler_normal_approx(np.nan, 2, 100, 50)) == 1.0
