"""Smoke test of the IMT-2020 spectral-efficiency evaluation (scripts/imt2020_eval.py, docs/imt2020.md).

PT-BR: Teste rápido da avaliação de eficiência espectral IMT-2020 (scripts/imt2020_eval.py, docs/imt2020.md).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("imt2020_eval", ROOT / "scripts" / "imt2020_eval.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["imt2020_eval"] = mod
    spec.loader.exec_module(mod)
    return mod


ev = _load()


def test_requirements_are_m2410_downlink():
    """M.2410-0 Tables 1-2 (DL): average SE and 5th-percentile user SE.

    PT-BR: M.2410-0 Tabelas 1-2 (DL): SE média e SE do usuário no 5º percentil.
    """
    assert ev.REQUIREMENTS == {"inh": (9.0, 0.3), "dense_urban": (7.8, 0.225), "rural": (3.3, 0.12)}


def test_overrides_build_m2412_config():
    """The overrides resolve to a valid scenario with the Table 5 configuration-A values.

    PT-BR: As sobrescritas resolvem para um cenário válido com os valores da configuração A da Tabela 5.
    """
    from vektorran.core.engine import Simulator

    env = ev.ENVIRONMENTS["dense_urban"]
    ov = ev.overrides(env, n_tx=4, n_rx=2, layers=2, n_re=ev.N_RE_OVERHEAD, smoke=True)
    sim = Simulator("3gpp_uma_mimo", seed=1, overrides=ov)
    assert sim.info.n_rb == 52  # 10 MHz at 15 kHz (TS 38.101-1 Tab. 5.3.2-1) / PT: 10 MHz a 15 kHz
    assert sim.config.carrier.fc_ghz == 4.0
    assert sim.config.carrier.bs_tx_power_dbm == 41.0
    assert sim.config.phy.n_re_per_rb == 144


@pytest.mark.parametrize("env", ["inh", "dense_urban"])
def test_smoke_evaluation(env):
    """A tiny run gives finite, positive SE values consistent with the §7.1 definitions.

    PT-BR: Uma execução mínima dá SEs finitas e positivas, consistentes com as definições do §7.1.
    """
    r = ev.evaluate(env, drops=2, slots=30, warmup=10, smoke=True)
    assert r["drops"] == 2 and r["seeds"] == [1, 2]
    assert 0.0 < r["p5_se"] <= r["p50_se"]
    # 52 PRB x 144 RE x rank 2 x 7.4 bit (256QAM, max) per 1 ms over 10 MHz bounds the SE per TRxP
    # PT: 52 PRB x 144 RE x posto 2 x 7,4 bit (256QAM, máx.) por 1 ms em 10 MHz limita a SE por TRxP
    assert 0.0 < r["avg_se"] < 52 * 144 * 2 * 7.41 / 1e-3 / 10e6
    assert set(r["geometry_pct"]) == {"coupling_gain_db", "geometry_sinr_db"}
    assert np.isfinite(r["geometry_pct"]["geometry_sinr_db"]["p50"])


def test_bit_counter_and_se_definitions():
    """Synthetic reports: warm-up slots are skipped, r_i = R_i / (T · W) and SE_avg divides by M.

    PT-BR: Relatórios sintéticos: os slots de aquecimento são ignorados, r_i = R_i / (T · W) e SE_avg divide
    por M.
    """
    from types import SimpleNamespace

    ctr = ev._BitCounter(n_ues=3, warmup=2)
    for _ in range(5):  # 2 warm-up + 3 measured slots / PT: 2 de aquecimento + 3 medidos
        ctr.on_slot(SimpleNamespace(ue={"served_bits": np.array([1000.0, 2000.0, 0.0])}))
    assert ctr.measured == 3
    np.testing.assert_allclose(ctr.bits, [3000.0, 6000.0, 0.0])
    t_s, w_hz = 3 * 1e-3, 10e6  # 3 slots of 1 ms, 10 MHz / PT: 3 slots de 1 ms, 10 MHz
    se_u, se_avg = ev.spectral_efficiency(ctr.bits, t_s, w_hz, n_trxp=2)
    np.testing.assert_allclose(se_u, [0.1, 0.2, 0.0])  # 3000 bit / (3 ms · 10 MHz) = 0.1
    # PT: 3000 bit / (3 ms · 10 MHz) = 0,1
    assert se_avg == pytest.approx(0.15)  # (0.1 + 0.2 + 0) / M, M = 2 / PT: (0,1 + 0,2 + 0) / M, M = 2


def test_warmup_must_be_shorter_than_drop():
    """``evaluate`` rejects warmup >= slots (no measured slot).

    PT-BR: ``evaluate`` rejeita warmup >= slots (nenhum slot medido).
    """
    with pytest.raises(ValueError):
        ev.evaluate("inh", drops=1, slots=10, warmup=10, smoke=True)
