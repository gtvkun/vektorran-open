"""TR 38.901 §7.8.1 large-scale calibration against 3GPP R1-165974 (``docs/specs/calibration.md``
§3, ``docs/calibration_reference.md``). Tolerance (C-3): |Δ(p)| ≤ max(1 dB, 2·s(p)) at the
5/10/50/90/95 % percentiles; KS distance to the mean reference CDF."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "calibrate.py"
_spec = importlib.util.spec_from_file_location("vektorran_calibrate", _SCRIPT)
assert _spec is not None and _spec.loader is not None
cal = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cal
_spec.loader.exec_module(cal)

KS_MAX = 0.05  # calibration.md C-3


def test_reference_file_complete() -> None:
    ref = cal.load_reference()
    for s, f in cal.CAMPAIGNS:
        for m in cal.METRICS:
            r = ref[(s, f, m)]
            assert r["p"].size == 101 and np.all(np.diff(r["mean"]) >= -1e-9), (s, f, m)
            assert np.all(r["std"] >= 0) and np.all(r["min"] <= r["max"])
    # spot values of R1-165974 (across-company mean, UMa 6 GHz, 50 %)
    r = ref[("uma", 6.0, "coupling_gain_db")]
    assert r["mean"][50] == pytest.approx(-120.348, abs=1e-3)


def test_noise_power_t1() -> None:
    assert cal.Campaign("uma", 6.0).noise_dbm == pytest.approx(-91.990, abs=1e-3)
    assert cal.Campaign("uma", 30.0).noise_dbm == pytest.approx(-85.000, abs=1e-3)


def test_compare_identity() -> None:
    p = np.arange(101.0)
    x = np.linspace(-10, 10, 101)
    ref = {"p": p, "mean": x, "std": np.zeros(101), "min": x, "max": x}
    s = np.random.default_rng(0).uniform(-10, 10, 200_000)
    c = cal.compare(s, ref)
    assert np.all(c["pass"]) and c["ks"] < 0.01


def test_uma_6ghz_one_drop() -> None:
    """Quick smoke calibration (1 drop, 570 UEs): coupling gain and SIR medians within tolerance."""
    ref = cal.load_reference()
    camp = cal.Campaign("uma", 6.0)
    s = cal.run_campaign(camp, drops=1, seed=3)
    for m in ("coupling_gain_db", "geometry_sir_db"):
        c = cal.compare(s[m], ref[("uma", 6.0, m)], percentiles=(50,))
        assert abs(c["delta"][0]) <= c["tol"][0] + 0.5, (m, c)
    assert np.all(s["geometry_sinr_db"] <= s["geometry_sir_db"] + 1e-9)


@pytest.mark.slow
@pytest.mark.parametrize(("scenario", "fc_ghz"), cal.CAMPAIGNS)
def test_large_scale_campaign(scenario: str, fc_ghz: float) -> None:
    ref = cal.load_reference()
    s = cal.run_campaign(cal.Campaign(scenario, fc_ghz), drops=20, seed=1)
    for m in cal.METRICS:
        c = cal.compare(s[m], ref[(scenario, fc_ghz, m)])
        assert np.all(c["pass"]), (m, c)
        assert c["ks"] <= KS_MAX, (m, c["ks"])
