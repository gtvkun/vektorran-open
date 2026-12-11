"""Layer-3 measurement filtering (3GPP TS 38.331 §5.5.3.2) and RRC IE value sets.

``docs/specs/rrm.md`` §5:

    F_n = (1 − a)·F_{n−1} + a·M_n,      a = 1 / 2^(k/4)                     (TS 38.331 §5.5.3.2)

M_n is the L1 sample in dBm (RSRP is filtered in the logarithmic domain), F_0 = M_1 at the
first sample, k = ``filterCoefficient`` (k = 0 ⇒ no filtering). The standard assumes that k
refers to a reference sample period X; with L1 samples every ``T`` the coefficient is adapted
so that the time characteristic of the filter is preserved:

    a_eff = 1 − (1 − a)^(T / X)

(``T = X`` ⇒ ``a_eff = a``). X is a parameter of the handover component (default 200 ms, one L1
intra-frequency measurement period in FR1 without DRX: TS 38.331 V17.3.0 §5.5.3.2, TS 38.133
V17.7.0 Tab. 9.2.5.2-1).
"""

from __future__ import annotations

import numpy as np

Array = np.ndarray

#: TS 38.331 IE ``FilterCoefficient`` (fc0 … fc19).
FILTER_COEFFICIENTS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 15, 17, 19)

#: TS 38.331 IE ``TimeToTrigger`` values [ms].
TIME_TO_TRIGGER_MS: tuple[int, ...] = (0, 40, 64, 80, 100, 128, 160, 256, 320, 480, 512, 640, 1024, 1280, 2560, 5120)


def l3_coefficient(k: int) -> float:
    """a = 1/2^(k/4) (TS 38.331 §5.5.3.2)."""
    return float(2.0 ** (-float(k) / 4.0))


def effective_coefficient(k: int, sample_period_ms: float, ref_period_ms: float) -> float:
    """a_eff = 1 − (1 − a)^(T/X): same time constant for a sample period T ≠ X (rrm.md §5)."""
    a = l3_coefficient(k)
    if a >= 1.0:
        return 1.0
    return float(1.0 - (1.0 - a) ** (float(sample_period_ms) / float(ref_period_ms)))


class L3Filter:
    """[C,U] exponential filter in dB, updated column-wise (one UE = one column).

    ``value`` holds F (dBm); ``initialized[u]`` is False until the first sample of UE u
    (then F = M, TS 38.331 §5.5.3.2 "F_0 is set to M_1")."""

    def __init__(self, n_cells: int, n_ues: int, a: float):
        if not 0.0 < a <= 1.0:
            raise ValueError(f"filter coefficient a={a} must be in (0, 1]")
        self.a = float(a)
        self.value = np.zeros((n_cells, n_ues))
        self.initialized = np.zeros(n_ues, dtype=bool)

    def update(self, cols: Array, m: Array) -> Array:
        """Filter the samples ``m`` [C, K] of UEs ``cols`` [K]; returns the new F [C, K]."""
        cols = np.asarray(cols, dtype=np.int64)
        m = np.asarray(m, dtype=float)
        old = self.value[:, cols]
        new = np.where(self.initialized[cols][None, :], (1.0 - self.a) * old + self.a * m, m)
        self.value[:, cols] = new
        self.initialized[cols] = True
        return new

    def reset(self, cols: Array | None = None) -> None:
        """Forget the history of ``cols`` (all UEs if ``None``)."""
        if cols is None:
            self.initialized[:] = False
        else:
            self.initialized[np.asarray(cols, dtype=np.int64)] = False
