"""Tests of docs/specs/antenna.md §6.1–6.3 (element, LCS transform, arrays, polarization)."""

import numpy as np
import pytest

from vektorran.antenna.tr38901 import (
    Tr38901Element,
    Tr38901Panel,
    column_tilt_weights,
    element_pattern_db,
    field_lcs,
    gcs_to_lcs,
    rotation_matrix,
    ue_isotropic_gain_db,
)
from vektorran.testing import assert_contracts

O0 = np.array([[0.0, 0.0, 0.0]])


def _g(model, theta, phi, orient=O0):
    return float(model.gain_db(np.array([[theta]]), np.array([[phi]]), np.asarray(orient, float))[0, 0])


@pytest.mark.parametrize("cls", [Tr38901Element, Tr38901Panel], ids=lambda c: c.name)
def test_contracts(cls):
    res = assert_contracts("antenna", cls)
    assert all(r.passed for r in res), "\n".join(str(r) for r in res if not r.passed)


ELEMENT = [
    ((90, 0), 8.000),
    ((90, 30), 5.444),
    ((90, 32.5), 5.000),
    ((90, -32.5), 5.000),
    ((122.5, 0), 5.000),
    ((90, 60), -2.225),
    ((90, 90), -15.006),
    ((90, 180), -22.000),
    ((102, 0), 7.591),
    ((110, 0), 6.864),
    ((120, 0), 5.444),
    ((150, 0), -2.225),
    ((120, 60), -4.781),
]


@pytest.mark.parametrize(("ang", "expected"), ELEMENT)
def test_element_pattern(ang, expected):
    assert abs(float(element_pattern_db(*ang)) - expected) < 1e-3


LCS = [
    ((90, 0, 0, 0, 0), (90, 0, 0, 8.000)),
    ((100, 0, 0, 10, 0), (90, 0, 0, 8.000)),
    ((60, 0, 0, 10, 0), (50, 0, 0, 3.456)),
    ((90, 30, 30, 0, 0), (90, 0, 0, 8.000)),
    ((90, 90, 30, 0, 0), (90, 60, 0, -2.225)),
    ((90, 270, 270, 0, 0), (90, 0, 0, 8.000)),
    ((90, 0, 0, 0, 45), (90, 0, 45, 8.000)),
    ((120, 150, 150, 12, 0), (108, 0, 0, 7.080)),
    ((95, 40, 30, 10, 0), (85.1511, 9.9977, 1.7341, 7.649)),
]


@pytest.mark.parametrize(("inp", "out"), LCS)
def test_lcs_transform(inp, out):
    th, ph, psi = gcs_to_lcs(*inp)
    assert abs(float(th) - out[0]) < 1e-3 and abs(float(ph) - out[1]) < 1e-3 and abs(float(psi) - out[2]) < 1e-3
    g = _g(Tr38901Element(), inp[0], inp[1], [inp[2:]])
    assert abs(g - out[3]) < 1e-3


def test_rotation_matrix_consistent_with_lcs():
    rng = np.random.default_rng(0)
    for _ in range(50):
        a, b, c = rng.uniform(-180, 180), rng.uniform(-30, 30), rng.uniform(-45, 45)
        th, ph = rng.uniform(1, 179), rng.uniform(-180, 180)
        r = rotation_matrix(a, b, c)
        v = np.array(
            [
                np.sin(np.radians(th)) * np.cos(np.radians(ph)),
                np.sin(np.radians(th)) * np.sin(np.radians(ph)),
                np.cos(np.radians(th)),
            ]
        )
        vl = r.T @ v  # GCS -> LCS
        tl, pl, _ = gcs_to_lcs(th, ph, a, b, c)
        assert abs(np.degrees(np.arccos(np.clip(vl[2], -1, 1))) - tl) < 1e-9
        assert abs(((np.degrees(np.arctan2(vl[1], vl[0])) - pl + 180) % 360) - 180) < 1e-9
        assert np.allclose(r @ r.T, np.eye(3))


def test_extra_and_layout_downtilt():
    e = Tr38901Element(extra_downtilt_deg=10.0)
    assert abs(_g(e, 100, 0) - 8.0) < 1e-9
    assert abs(_g(Tr38901Element(), 100, 0, [[0, 10, 0]]) - 8.0) < 1e-9


COLUMN = [
    ((102, 0), 17.591),
    ((90, 0), -10.260),
    ((95, 0), 11.951),
    ((110, 0), 9.145),
    ((120, 0), 2.451),
    ((80, 0), -8.195),
    ((102, 60), 7.366),
]


@pytest.mark.parametrize(("ang", "expected"), COLUMN)
def test_column_tilt_gain(ang, expected):
    col = Tr38901Panel(m=10, n=1, p=1, elec_tilt_deg=102.0)
    assert abs(_g(col, *ang) - expected) < 1e-3


def test_column_weights_norm_and_peak():
    for m, tilt in ((4, 102.0), (10, 95.0), (8, 110.0)):
        w = column_tilt_weights(m, 0.5, tilt)
        assert abs(np.linalg.norm(w) - 1.0) < 1e-12
        col = Tr38901Panel(m=m, n=1, p=1, elec_tilt_deg=tilt, element="isotropic")
        th = np.linspace(0, 180, 18001)[None, :]
        g = col.gain_db(th, np.zeros_like(th), O0)
        assert abs(th[0, np.argmax(g)] - tilt) < 0.02
        assert abs(g.max() - 10 * np.log10(m)) < 1e-6


def test_ura_fixed_beam_gains():
    ura = Tr38901Panel(m=8, n=8, p=1, weighting="fixed_beam", beam_theta_deg=90.0)
    assert abs(_g(ura, 90, 0) - 26.062) < 1e-3
    dual = Tr38901Panel(m=4, n=8, p=2, weighting="fixed_beam", beam_theta_deg=90.0)
    assert abs(_g(dual, 90, 0) - 23.051) < 1e-3
    assert dual.n_elements == 64 and abs(np.linalg.norm(dual.weights) - 1) < 1e-12


@pytest.mark.parametrize(
    ("m", "n", "th", "ph"), [(4, 4, 100.0, 20.0), (2, 8, 95.0, -30.0), (8, 2, 110.0, 10.0), (1, 6, 90.0, 40.0)]
)
def test_generic_max_gain(m, n, th, ph):
    pan = Tr38901Panel(m=m, n=n, p=1, weighting="fixed_beam", beam_theta_deg=th, beam_phi_deg=ph)
    g = _g(pan, th, ph)
    assert abs(g - (float(element_pattern_db(th, ph)) + 10 * np.log10(m * n))) < 1e-9


def test_panel_geometry_and_steering():
    pan = Tr38901Panel(m_g=1, n_g=2, m=2, n=2, p=2, d_h=0.5, d_v=0.8)
    assert pan.n_elements == 16
    # index e = (((p*Mg + mg)*Ng + ng)*N + n)*M + m  -> e=1 is m=1, e=2 is n=1, e=4 is ng=1, e=8 is p=1
    assert np.allclose(pan.element_pos[1], [0, 0, 0.8]) and np.allclose(pan.element_pos[2], [0, 0.5, 0])
    assert np.allclose(pan.element_pos[4], [0, 1.0, 0]) and np.allclose(pan.element_pos[8], pan.element_pos[0])
    assert np.array_equal(pan.element_slant, np.repeat([45.0, -45.0], 8))
    # GCS steering with orientation equals LCS steering at the LCS angles
    orient = np.array([[30.0, 10.0, 0.0], [150.0, 5.0, 0.0]])
    th = np.array([[95.0, 100.0], [80.0, 120.0]])
    ph = np.array([[40.0, 10.0], [170.0, 100.0]])
    a = pan.steering(th, ph, orient)
    assert a.shape == (2, 2, 16) and np.allclose(np.abs(a), 1.0)
    tl, pl, _ = gcs_to_lcs(th, ph, orient[:, :1], orient[:, 1:2], orient[:, 2:])
    from vektorran.antenna.tr38901 import steering_lcs

    assert np.allclose(a, steering_lcs(tl, pl, pan.element_pos))


def test_polarization_power_and_orthogonality():
    rng = np.random.default_rng(0)
    th, ph = rng.uniform(0, 180, (3, 40)), rng.uniform(-180, 180, (3, 40))
    orient = np.column_stack([rng.uniform(0, 360, 3), rng.uniform(0, 15, 3), rng.uniform(-30, 30, 3)])
    for model in (1, 2):
        pan = Tr38901Panel(m=1, n=1, p=2, weighting="element", pol_model=model)
        ft, fp = pan.field_gcs(th, ph, orient)
        a = 10 ** (pan.gain_db(th, ph, orient) / 10)
        assert np.allclose(np.abs(ft) ** 2 + np.abs(fp) ** 2, a[..., None], rtol=1e-12, atol=1e-15)
    ft, fp = field_lcs(1.0, 90.0, 0.0, np.array([45.0, -45.0]), 2)
    assert abs(ft[0] * ft[1] + fp[0] * fp[1]) < 1e-12
    ft, fp = field_lcs(1.0, 90.0, 0.0, np.array([45.0, -45.0]), 1)
    assert abs(ft[0] * ft[1] + fp[0] * fp[1]) < 1e-12
    ft, fp = field_lcs(1.0, 90.0, 0.0, np.array([0.0]), 1)
    assert np.allclose([ft[0], fp[0]], [1.0, 0.0])


def test_ue_isotropic():
    ue = Tr38901Panel(element="isotropic", m=1, n=1, p=2, weighting="element", pol_slants_deg=[0, 90])
    th, ph = np.array([[10.0, 90.0, 170.0]]), np.array([[0.0, 120.0, -60.0]])
    assert np.allclose(ue.gain_db(th, ph, O0), 0.0)
    assert np.allclose(ue_isotropic_gain_db((2, 3)), 0.0)
    ft, fp = ue.field_gcs(th, ph, O0)
    assert np.allclose(np.abs(ft) ** 2 + np.abs(fp) ** 2, 1.0)
