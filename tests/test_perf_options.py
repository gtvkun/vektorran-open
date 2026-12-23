"""Opt-in speed/accuracy options and bit-identical internal shortcuts (benchmarks/perf, docs/performance.md).

PT-BR: Opções opcionais de velocidade/precisão e atalhos internos idênticos bit a bit (benchmarks/perf,
docs/performance.md).
"""

from __future__ import annotations

import numpy as np
import pytest

from vektorran.channel.fading.ray_base import RayFadingParams
from vektorran.channel.fading.tdl import TdlFading
from vektorran.core.engine import RxPower, Simulator
from vektorran.phy._fastnp import uclip
from vektorran.phy.mi import _interp_grid, bicm_table

HOLD = "channel.fading.params.update_period_slots"


def test_update_period_defaults_to_exact():
    """The hold is off by default for every fading model that has it.

    PT-BR: A retenção vem desligada por padrão em todo modelo de desvanecimento que a tem.
    """
    assert TdlFading.Params().update_period_slots == 1
    assert RayFadingParams().update_period_slots == 1


def test_tdl_hold_returns_same_output_within_period():
    """With ``update_period_slots = 4`` the fading output object changes exactly every 4 slots.

    PT-BR: Com ``update_period_slots = 4`` o objeto de saída do desvanecimento muda exatamente a cada 4 slots.
    """
    sim = Simulator("drl_small", overrides={HOLD: 4})
    seen = []
    for _ in range(12):
        sim.step()
        seen.append(id(sim.fading._cache))
    changes = [i for i in range(1, len(seen)) if seen[i] != seen[i - 1]]
    assert changes == [4, 8]


def _kpis(name: str, n: int, overrides: dict | None = None) -> dict[str, float]:
    sim = Simulator(name, overrides=overrides)
    for _ in range(n):
        sim.step()
    return sim.summary()


@pytest.mark.parametrize("period", [2, 4])
def test_tdl_hold_error_is_bounded(period: int):
    """Block fading of a few slots (3 km/h, 0.5 ms slots: coherence time ~40 ms) barely moves the KPIs.

    PT-BR: Desvanecimento em bloco de poucos slots (3 km/h, slots de 0,5 ms: tempo de coerência ~40 ms) quase não
    move os KPIs.
    """
    ref = _kpis("drl_small", 200)
    var = _kpis("drl_small", 200, {HOLD: period})
    assert var["mean_ue_tput_mbps"] == pytest.approx(ref["mean_ue_tput_mbps"], rel=0.05)
    assert abs(var["mean_wideband_sinr_db"] - ref["mean_wideband_sinr_db"]) < 1e-9  # large scale untouched
    # PT: grande escala intocada
    assert abs(var["mean_effective_sinr_db"] - ref["mean_effective_sinr_db"]) < 0.5


def test_ray_hold_returns_cached_output():
    """The ray-based models hold their SISO output for ``update_period_slots`` slots too.

    PT-BR: Os modelos baseados em raios também retêm a saída SISO por ``update_period_slots`` slots.
    """
    sim = Simulator(
        "drl_small",
        overrides={
            "channel.fading": {"name": "stochastic_38901", "params": {"update_period_slots": 3, "top_k_cells": 2}},
            "channel.shadowing": "lsp_coupled",
        },
    )
    outs = []
    for _ in range(7):
        sim.step()
        outs.append(id(sim.fading._cache["siso_out"][1]))
    changes = [i for i in range(1, len(outs)) if outs[i] != outs[i - 1]]
    assert changes == [3, 6]


def test_rxpower_reuses_delta_for_same_fading_output():
    """Same fading output and large scale -> ``delta`` is reused, with the same SINR as a fresh build.

    PT-BR: Mesma saída de desvanecimento e grande escala -> ``delta`` é reutilizado, com a mesma SINR de uma
    construção nova.
    """
    sim = Simulator("drl_small")
    sim.step()
    fo = sim.fading._cache
    assert fo is not None and fo.is_sparse
    cache: dict = {"version_now": sim.links.version}
    a = RxPower(sim.links.rx_rb_mw, fo, sim.info, cache)
    b = RxPower(sim.links.rx_rb_mw, fo, sim.info, cache)
    fresh = RxPower(sim.links.rx_rb_mw, fo, sim.info, {"version_now": sim.links.version})
    assert b.delta is a.delta
    serv = sim.ues.serving_cell
    act = np.ones((sim.info.n_cells, sim.info.n_rb), dtype=bool)
    act[0, ::2] = False
    for active in (None, act, np.ones_like(act)):
        np.testing.assert_array_equal(b.sinr(serv, active, sim.noise_rb_mw), fresh.sinr(serv, active, sim.noise_rb_mw))
    np.testing.assert_array_equal(a.gk, np.asarray(fo.gain, dtype=np.float64))


def test_full_load_shortcut_is_bit_identical():
    """``active`` all True takes the shortcut; it equals the general formula bit for bit.

    PT-BR: ``active`` todo True toma o atalho; ele é igual à fórmula geral bit a bit.
    """
    sim = Simulator("drl_small")
    sim.step()
    rxp = RxPower(sim.links.rx_rb_mw, sim.fading._cache, sim.info, {"version_now": sim.links.version})
    serv = sim.ues.serving_cell
    act = np.ones((sim.info.n_cells, sim.info.n_rb), dtype=bool)
    s1, i1 = rxp.signal_interference(serv, act)
    a = act.astype(float)
    tot = rxp.bg * (rxp.rx.T @ a) + rxp.S @ (rxp.delta * a[rxp.cells])
    np.testing.assert_array_equal(i1, tot - s1 * a[serv])


def test_fast_numpy_helpers_match_reference():
    """``uclip`` and the NaN/inf handling of the MI interpolation equal the public NumPy formulation.

    PT-BR: ``uclip`` e o tratamento de NaN/inf da interpolação de MI são iguais à formulação pública do NumPy.
    """
    rng = np.random.default_rng(0)
    x = rng.normal(0, 30, 2000)
    x[:20] = np.nan
    x[20:30] = np.inf
    x[30:40] = -np.inf
    np.testing.assert_array_equal(uclip(x, -5.0, 7.0), np.clip(x, -5.0, 7.0))
    k = rng.integers(-5, 40, 100)
    np.testing.assert_array_equal(uclip(k, 0, 15), np.clip(k, 0, 15))
    tab = bicm_table(4).mi
    s0, step = -20.0, 0.05
    pos = np.clip((np.nan_to_num(x, nan=s0, posinf=1e9, neginf=-1e9) - s0) / step, 0.0, tab.size - 1.0)
    i0 = np.minimum(pos.astype(np.int64), tab.size - 2)
    f = pos - i0
    ref = np.where(np.isnan(x), np.nan, tab[i0] * (1.0 - f) + tab[i0 + 1] * f)
    np.testing.assert_array_equal(_interp_grid(tab, x), ref)
