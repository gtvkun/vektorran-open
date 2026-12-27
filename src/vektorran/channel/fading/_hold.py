"""Helpers of the opt-in block fading (``update_period_slots``) shared by the fading models.

A held output may be returned only while the link selection it was built for is still valid: the same
large-scale version (``links.version``) and the same serving cells (``links.serving_cell``).

PT-BR: Funções auxiliares do desvanecimento em bloco opcional (``update_period_slots``) compartilhadas pelos
modelos de desvanecimento. Uma saída retida pode ser retornada apenas enquanto a seleção de enlaces para a qual foi
construída continua válida: a mesma versão de grande escala (``links.version``) e as mesmas células servidoras
(``links.serving_cell``).
"""

from __future__ import annotations

from typing import Any

import numpy as np


def serving_copy(links: Any) -> np.ndarray | None:
    """Copy of ``links.serving_cell`` (None if the links do not provide it).

    PT-BR: Cópia de ``links.serving_cell`` (None se os enlaces não o fornecem).
    """
    serv = getattr(links, "serving_cell", None)
    return None if serv is None else np.array(serv, copy=True)


def same_serving(links: Any, snap: np.ndarray | None) -> bool:
    """True if ``links.serving_cell`` equals the snapshot ``snap`` (both absent also counts as equal).

    PT-BR: True se ``links.serving_cell`` é igual ao retrato ``snap`` (ambos ausentes também conta como igual).
    """
    serv = getattr(links, "serving_cell", None)
    if serv is None or snap is None:
        return serv is None and snap is None
    serv = np.asarray(serv)
    return serv.shape == snap.shape and bool(np.array_equal(serv, snap))
