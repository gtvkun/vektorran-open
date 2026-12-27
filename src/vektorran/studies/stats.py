"""Small statistics helpers for multi-seed studies (no pandas).

PT-BR: Pequenos utilitários estatísticos para estudos com várias sementes (sem pandas).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def mean_ci(values: Sequence[float] | np.ndarray, level: float = 0.95) -> dict[str, float]:
    """Mean and half-width of the Student-t confidence interval over the finite values.

    ``{"mean", "ci", "std", "n"}``; ``ci`` is NaN with fewer than 2 values.

    PT-BR: Média e semiamplitude do intervalo de confiança t de Student sobre os valores finitos.

    ``{"mean", "ci", "std", "n"}``; ``ci`` é NaN com menos de 2 valores.
    """
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n == 0:
        return {"mean": math.nan, "ci": math.nan, "std": math.nan, "n": 0}
    mean = float(x.mean())
    if n < 2:
        return {"mean": mean, "ci": math.nan, "std": math.nan, "n": n}
    from scipy import stats

    std = float(x.std(ddof=1))
    half = float(stats.t.ppf(0.5 + level / 2, n - 1) * std / math.sqrt(n))
    return {"mean": mean, "ci": half, "std": std, "n": n}


def fmt_ci(d: dict[str, float], digits: int = 4) -> str:
    """``"1.234 ± 0.05"`` (or just the mean when the CI is undefined).

    PT-BR: ``"1.234 ± 0.05"`` (ou apenas a média quando o IC é indefinido).
    """
    m, h = d.get("mean", math.nan), d.get("ci", math.nan)
    if not math.isfinite(m):
        return "nan"
    if not math.isfinite(h):
        return f"{m:.{digits}g}"
    return f"{m:.{digits}g} ± {h:.2g}"
