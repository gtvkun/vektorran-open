"""Evidence behind the closed standards items (docs/standards_check.md items 31, 33–35, 67, 68):
the stored Sionna NR LDPC reference points, their fit against the analytic BLER model, and the
NOMA FTPA / SUS ε study scripts.

PT-BR: Evidência por trás dos itens de normas fechados (docs/standards_check.md itens 31, 33–35, 67, 68): os
pontos de referência LDPC do NR simulados com o Sionna e guardados no repositório, o seu ajuste contra o modelo
analítico de BLER, e os scripts de estudo do FTPA do NOMA / ε do SUS.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from vektorran.phy.abstraction.analytic import bler_normal_approx, snr_at_bler
from vektorran.phy.tables import MODCODS, crc_length, tbs_from_rate

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "validation" / "results" / "link_abstraction_sionna"


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def check() -> ModuleType:
    return _load("vektorran_link_abstraction_check", ROOT / "validation" / "link_abstraction_check.py")


@pytest.fixture(scope="module")
def gen() -> ModuleType:
    return _load("vektorran_gen_reference_bler", ROOT / "scripts" / "gen_reference_bler_sionna.py")


@pytest.fixture(scope="module")
def fit_rows(check: ModuleType) -> list[dict[str, float]]:
    return check.fit_rows(check.load_points(REF / "bler_points.csv"), n_boot=0)


def test_snr_at_bler_matches_spec_cases() -> None:
    # B1–B3 of docs/specs/link_abstraction.md §6.4 / PT: B1–B3 do docs/specs/link_abstraction.md §6.4
    assert snr_at_bler(0.1, 2, 1560, 384) == pytest.approx(-6.88, abs=0.05)
    assert snr_at_bler(0.1, 4, 8112, 15696) == pytest.approx(5.10, abs=0.05)
    assert snr_at_bler(0.1, 6, 8112, 45059) == pytest.approx(18.53, abs=0.05)
    s = snr_at_bler(0.3, 4, 2112, 3000, gap_db=1.0)
    assert float(bler_normal_approx(s, 4, 2112, 3000, 1.0)) == pytest.approx(0.3, abs=1e-3)
    with pytest.raises(ValueError):
        snr_at_bler(1.0, 2, 100, 50)
    # no bracketing: TBS + CRC cannot fit in the block (k > n_s·Qm), or a too narrow interval
    # PT: sem cercamento: TBS + CRC não cabe no bloco (k > n_s·Qm), ou intervalo estreito demais
    with pytest.raises(ValueError, match="bracket"):
        snr_at_bler(0.1, 2, 10, 40)
    with pytest.raises(ValueError, match="bracket"):
        snr_at_bler(0.1, 2, 1560, 384, lo_db=0.0, hi_db=10.0)


def test_reference_points_cover_the_grid(gen: ModuleType) -> None:
    meta = json.loads((REF / "meta.json").read_text(encoding="utf-8"))
    assert meta["versions"]["sionna"] == "2.2.1"
    assert [tuple(c) for c in meta["cases"]] == [tuple(c) for c in gen.cases()]
    with open(REF / "bler_points.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    seen = {(int(r["modcod"]), int(r["n_prb"])) for r in rows}
    assert seen == {(m, n) for m, n, _, _ in gen.cases()}
    for r in rows:
        m, nprb, n_re = int(r["modcod"]), int(r["n_prb"]), int(r["n_re"])
        qm, r1024 = MODCODS[m, 0], MODCODS[m, 1]
        assert (int(r["qm"]), float(r["r1024"])) == (int(qm), float(r1024))
        assert n_re == 132 * nprb
        assert int(r["tbs"]) == int(tbs_from_rate(n_re, r1024 / 1024.0, int(qm), 1))
        assert 0 <= int(r["errors"]) <= int(r["blocks"])


def test_reference_brackets_the_10pct_point(check: ModuleType) -> None:
    for g in check.load_points(REF / "bler_points.csv").values():
        b = g["errors"] / g["blocks"]
        assert b.max() > 0.3 and b.min() < 0.05


def test_stored_fit_reproduces(fit_rows: list[dict[str, float]]) -> None:
    with open(REF / "link_abstraction_fit.csv", newline="", encoding="utf-8") as fh:
        stored = list(csv.DictReader(fh))
    assert len(stored) == len(fit_rows)
    for s, r in zip(stored, fit_rows, strict=True):
        for k in ("snr10_ref_db", "delta_db", "err_gap1_db", "err_gap1_p01_db", "w_ref_db", "w_analytic_db"):
            assert float(s[k]) == pytest.approx(float(r[k]), abs=2e-3), k
        assert int(s["p01_extrapolated"]) == int(r["p01_extrapolated"])
        # bootstrap intervals contain the point estimates / PT: intervalos bootstrap contêm as estimativas
        assert float(s["delta_lo_db"]) <= float(s["delta_db"]) <= float(s["delta_hi_db"])
        assert float(s["snr01_lo_db"]) <= float(s["snr01_ref_db"]) <= float(s["snr01_hi_db"])


def test_documented_summary(check: ModuleType, fit_rows: list[dict[str, float]]) -> None:
    # figures quoted in link_abstraction.md §6.4/§6.5 and standards_check items 31, 34, 35
    # PT: números citados em link_abstraction.md §6.4/§6.5 e nos itens 31, 34, 35 do standards_check
    s = check.summary(fit_rows)
    documented = {
        "delta_mean_db": 0.96, "delta_min_db": 0.72, "delta_max_db": 1.22, "err_gap1_mean_db": -0.04,
        "err_gap1_max_abs_db": 0.28, "err_gap1_p01_max_abs_db": 0.30, "err_best_global_max_abs_db": 0.26,
        "err_delta_qm_max_abs_db": 0.23, "delta_qm2_db": 0.98, "delta_qm4_db": 0.94, "delta_qm6_db": 0.92,
        "delta_qm8_db": 0.98, "width_ratio_mean": 1.20, "width_ratio_min": 1.03, "width_ratio_max": 1.70,
        "p01_extrapolated_cases": 18.0,
    }  # fmt: skip
    for k, v in documented.items():
        assert s[k] == pytest.approx(v, abs=0.01), k


def test_cost_presets(check: ModuleType) -> None:
    # item 33: median of timing.csv and the documented CPU-hours / PT: mediana do timing.csv e as CPU-horas
    us = check.median_us_per_bit(REF / "timing.csv")
    assert us == pytest.approx(8.88, abs=0.01)
    spec = check.full_curveset_cost_h(us, **check.COST_PRESETS["spec"])
    red = check.full_curveset_cost_h(us, **check.COST_PRESETS["reduced"])
    assert spec["modcods"] == 34
    assert spec["hours_full"] == pytest.approx(6.7e4, rel=0.02)
    assert spec["hours_cb_approx"] == pytest.approx(1.4e4, rel=0.02)
    assert red["hours_full"] == pytest.approx(520, rel=0.02)
    assert red["hours_cb_approx"] == pytest.approx(110, rel=0.02)
    assert red["hours_full"] == pytest.approx(spec["hours_full"] * red["blocks_per_curve"] / spec["blocks_per_curve"])


def test_wilson_interval(check: ModuleType) -> None:
    lo, hi = check.wilson(np.array([0, 10, 100]), np.array([100, 100, 100]))
    assert lo[0] == pytest.approx(0.0, abs=1e-12) and 0.0 < hi[0] < 0.05
    assert lo[1] < 0.1 < hi[1]
    assert hi[2] == pytest.approx(1.0) and lo[2] < 1.0


def test_default_gap_1db_within_spec_tolerance(fit_rows: list[dict[str, float]]) -> None:
    # §6.4: ±1 dB with a fixed Δ; measured much tighter / PT: §6.4: ±1 dB com Δ fixo; medido bem mais justo
    err = np.array([r["err_gap1_db"] for r in fit_rows])
    assert np.all(np.abs(err) <= 0.5)
    assert abs(float(err.mean())) <= 0.2
    for r in fit_rows:
        assert r["k_bits"] == r["tbs"] + int(crc_length(int(r["tbs"])))


def test_noma_ftpa_rates() -> None:
    mod = _load("vektorran_noma_ftpa_study", ROOT / "validation" / "noma_ftpa_study.py")
    gs, gw = np.array([100.0]), np.array([1.0])
    rs, rw = mod.rates(gs, gw, 0.0)  # equal power / PT: potência igual
    assert rs[0] == pytest.approx(np.log2(1 + 50.0))
    assert rw[0] == pytest.approx(np.log2(1 + 0.5 / 1.5))
    rs4, rw4 = mod.rates(gs, gw, 0.4)
    assert rw4[0] > rw[0] and rs4[0] < rs[0]  # α_F moves power to the weak UE / PT: α_F leva potência ao UE fraco
    rs_c, _ = mod.rates(np.array([1e9]), np.array([1e9]), 0.0)
    assert rs_c[0] == pytest.approx(mod.SE_MAX)


def test_noma_ftpa_study_runs(tmp_path: Path) -> None:
    mod = _load("vektorran_noma_ftpa_study_main", ROOT / "validation" / "noma_ftpa_study.py")
    out = tmp_path / "noma.csv"
    assert mod.main(["--drops", "1", "--out", str(out)]) == 0
    with open(out, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [float(r["alpha_f"]) for r in rows] == list(mod.ALPHAS)
    gains = [float(r["weak_rate_gain_pct"]) for r in rows]
    assert gains == sorted(gains)  # more α_F, more power to the weak UE / PT: mais α_F, mais potência ao UE fraco


def test_study_results_back_the_defaults() -> None:
    with open(ROOT / "validation" / "results" / "noma_ftpa" / "noma_ftpa.csv", newline="", encoding="utf-8") as fh:
        noma = {float(r["alpha_f"]): r for r in csv.DictReader(fh)}
    r = noma[0.4]
    assert float(r["sum_rate_gain_pct"]) > 0 and float(r["weak_rate_gain_pct"]) > 0
    with open(ROOT / "validation" / "results" / "sus_epsilon" / "sus_epsilon.csv", newline="", encoding="utf-8") as fh:
        sus = {r["epsilon"]: r for r in csv.DictReader(fh)}
    assert set(sus) >= {"SU", "0.4"}
    assert float(sus["0.4"]["mu_rb_share"]) > 0
