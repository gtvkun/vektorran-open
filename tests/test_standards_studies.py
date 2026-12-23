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
    return check.fit_rows(check.load_points(REF / "bler_points.csv"))


def test_snr_at_bler_matches_spec_cases() -> None:
    # B1–B3 of docs/specs/link_abstraction.md §6.4 / PT: B1–B3 do docs/specs/link_abstraction.md §6.4
    assert snr_at_bler(0.1, 2, 1560, 384) == pytest.approx(-6.88, abs=0.05)
    assert snr_at_bler(0.1, 4, 8112, 15696) == pytest.approx(5.10, abs=0.05)
    assert snr_at_bler(0.1, 6, 8112, 45059) == pytest.approx(18.53, abs=0.05)
    s = snr_at_bler(0.3, 4, 2112, 3000, gap_db=1.0)
    assert float(bler_normal_approx(s, 4, 2112, 3000, 1.0)) == pytest.approx(0.3, abs=1e-3)
    with pytest.raises(ValueError):
        snr_at_bler(1.0, 2, 100, 50)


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
        for k in ("snr10_ref_db", "delta_db", "err_gap1_db", "w_ref_db", "w_analytic_db"):
            assert float(s[k]) == pytest.approx(float(r[k]), abs=2e-3), k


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


def test_study_results_back_the_defaults() -> None:
    with open(ROOT / "validation" / "results" / "noma_ftpa" / "noma_ftpa.csv", newline="", encoding="utf-8") as fh:
        noma = {float(r["alpha_f"]): r for r in csv.DictReader(fh)}
    r = noma[0.4]
    assert float(r["sum_rate_gain_pct"]) > 0 and float(r["weak_rate_gain_pct"]) > 0
    with open(ROOT / "validation" / "results" / "sus_epsilon" / "sus_epsilon.csv", newline="", encoding="utf-8") as fh:
        sus = {r["epsilon"]: r for r in csv.DictReader(fh)}
    assert set(sus) >= {"SU", "0.4"}
    assert float(sus["0.4"]["mu_rb_share"]) > 0
