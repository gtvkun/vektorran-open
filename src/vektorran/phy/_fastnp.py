"""Low-overhead NumPy helpers for the per-slot hot paths (bit-identical to the public calls).

``uclip`` is the ``clip`` ufunc that :func:`numpy.clip` ends up calling for floating-point arrays
with both bounds given: calling it directly skips the Python wrapper layers (``_wrapfunc`` ->
``ndarray.clip`` -> ``_methods._clip``), a few microseconds per call that add up over the
thousands of calls of one slot. For floating-point arrays with floating-point (or in-range) bounds, as in
every call site here, the results are identical; unlike :func:`numpy.clip` it does not adapt Python-int
bounds that overflow an integer array's dtype (it raises ``OverflowError``).

PT-BR: Auxiliares NumPy de baixa sobrecarga para os caminhos quentes por slot (idênticos bit a bit às chamadas
públicas).

``uclip`` é o ufunc ``clip`` que :func:`numpy.clip` acaba chamando para arrays de ponto flutuante com os dois
limites dados: chamá-lo diretamente pula as camadas de wrapper em Python (``_wrapfunc`` -> ``ndarray.clip`` ->
``_methods._clip``), alguns microssegundos por chamada que se acumulam nas milhares de chamadas de um slot. Os
resultados são idênticos para arrays de ponto flutuante com limites de ponto flutuante (ou dentro da faixa),
como em todos os usos aqui; ao contrário de :func:`numpy.clip`, ele não adapta limites int do Python que
estouram o dtype de um array inteiro (levanta ``OverflowError``).
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

import numpy as np

__all__ = ["uclip"]


def _find_clip() -> Callable[..., Any]:
    """The ``clip`` ufunc of the installed NumPy (``numpy._core`` for NumPy 2, ``numpy.core`` for 1.x).

    PT-BR: O ufunc ``clip`` do NumPy instalado (``numpy._core`` no NumPy 2, ``numpy.core`` no 1.x).
    """
    for mod in ("numpy._core.umath", "numpy.core.umath"):
        try:
            fn = getattr(importlib.import_module(mod), "clip", None)
        except ImportError:  # pragma: no cover - depends on the NumPy version / PT: depende da versão do NumPy
            continue
        if isinstance(fn, np.ufunc):
            return fn
    return np.clip  # pragma: no cover - fallback: the public function / PT: reserva: a função pública


#: ``uclip(x, lo, hi)`` == ``np.clip(x, lo, hi)`` for float arrays with both bounds (no wrapper overhead).
# PT: ``uclip(x, lo, hi)`` == ``np.clip(x, lo, hi)`` para arrays float com os dois limites (sem a sobrecarga do
# PT: wrapper).
uclip: Callable[..., Any] = _find_clip()
