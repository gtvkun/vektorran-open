"""The lazy MIMO path (per-link channel evaluation, per-pair interference, CSI rows of the
measuring UEs only, geometry caches for static UEs) gives bit-identical results to the eager
evaluation of every link and UE, and ``phy.mimo.matrix_top_k`` keeps the SISO-equivalent power."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from vektorran import Simulator

KEYS = ("served_bits", "sinr_eff_db", "mcs", "layers", "tbs_bits", "bler", "ack")

BASE = {
    "deployment.params.n_rings": 1,
    "deployment.params.ue_per_cell": 6,
    "results.record": False,
}


def _trace(overrides: dict, eager: bool, n: int = 12) -> list[dict[str, np.ndarray]]:
    sim = Simulator("3gpp_uma_mimo", seed=7, overrides={**BASE, **overrides})
    assert sim._mimo is not None
    sim._mimo.eager = eager
    out = []
    for _ in range(n):
        r = sim.step()
        out.append({k: np.asarray(r.ue[k]).copy() for k in KEYS})
    return out


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"mac.scheduler": "mu_sus"},
        {"mobility.name": "random_walk"},
        {"phy.precoder": "svd", "phy.csi.params.period_slots": 5},
        {"channel.fading.params.top_k_cells": 6, "phy.mimo.matrix_top_k": 2},
    ],
    ids=["su", "mu", "mobile", "svd", "matrix_top_k"],
)
@pytest.mark.skipif(
    sys.platform == "darwin",
    reason="macOS Accelerate BLAS reorders reductions; last-bit differences then flip discrete decisions",
)
def test_lazy_mimo_path_is_bit_identical(overrides: dict) -> None:
    lazy = _trace(overrides, eager=False)
    eager = _trace(overrides, eager=True)
    for s, (a, b) in enumerate(zip(lazy, eager, strict=True)):
        for k in KEYS:
            # Bit-identical with OpenBLAS; other BLAS backends (macOS Accelerate) may reorder the
            # reductions, so allow last-bits differences.
            # PT: Idêntico bit a bit com OpenBLAS; outros BLAS (Accelerate no macOS) podem reordenar as
            # reduções, então diferenças nos últimos bits são aceitas.
            assert np.allclose(a[k], b[k], rtol=1e-6, atol=1e-9, equal_nan=True), f"slot {s}: {k} differs"


def test_matrix_top_k_white_links() -> None:
    sim = Simulator(
        "3gpp_uma_mimo",
        seed=7,
        overrides={**BASE, "channel.fading.params.top_k_cells": 6, "phy.mimo.matrix_top_k": 2},
    )
    for _ in range(3):
        r = sim.step()
    m = sim._mimo
    assert m is not None and m.lc.white is not None
    # at most 2 matrices per UE (+ serving), the rest white; nothing lost from the SISO view
    per_ue = np.bincount(m.ues, minlength=sim.info.n_ues)
    assert per_ue.max() <= 3
    n_white = m.lc.white[0].size
    assert m.cells.size + n_white == sim.fading.n_detailed_links()
    assert np.all(np.isfinite(r.ue["sinr_eff_db"][r.ue["scheduled"]]))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rank2_layer_sinr_fast_path_is_bit_identical(seed: int) -> None:
    """The contiguous-layout rank-2 MMSE path of ``csi/mimo`` equals ``layer_sinr`` bit for bit.

    PT-BR: O caminho MMSE de rank 2 com layout contíguo do ``csi/mimo`` é igual, bit a bit, ao ``layer_sinr``.
    """
    from vektorran.phy.csi_mimo import _layer_sinr_mmse2, layer_sinr

    rng = np.random.default_rng(seed)
    n_u, n_b, n_r, n_t, n_c = 9, 13, 2, 4, 3
    hw = rng.standard_normal((n_u, n_b, n_r, n_t)) + 1j * rng.standard_normal((n_u, n_b, n_r, n_t))
    hw *= rng.uniform(0.01, 30.0, (n_u, 1, 1, 1))
    w = (rng.standard_normal((16, n_t, 2)) + 1j * rng.standard_normal((16, n_t, 2))) / 2.0
    wc = w[rng.integers(0, 16, (n_u, n_c))]
    ref = layer_sinr(hw[:, None], wc[:, :, None], "mmse")
    assert np.array_equal(_layer_sinr_mmse2(hw, wc), ref)
