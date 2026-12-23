"""Base class for ``link_adaptation`` components (``csi_harq_la.md`` §5).

PT-BR: Classe base dos componentes ``link_adaptation`` (``csi_harq_la.md`` §5).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from vektorran.core.component import Component
from vektorran.core.interfaces import CsiReport, LaDecision, SystemInfo


class LinkAdaptationBase(Component):
    """Provides the OLLA state ``offset_db`` [U] (zero, no update) and ``decide``.

    Subclasses implement ``rb_estimates``, ``select``, ``sinr_estimate_db`` and ``tbs`` and
    override ``modcod``/``update`` when they use curves/OLLA.

    PT-BR: Fornece o estado do OLLA ``offset_db`` [U] (zero, sem atualização) e ``decide``.

    As subclasses implementam ``rb_estimates``, ``select``, ``sinr_estimate_db`` e ``tbs`` e sobrescrevem
    ``modcod``/``update`` quando usam curvas/OLLA.
    """

    if TYPE_CHECKING:  # pragma: no cover - implemented by every subclass (see above)
        # PT: implementados por toda subclasse (ver acima)
        def select(self, csi: CsiReport, rbs: np.ndarray, layers: np.ndarray) -> np.ndarray: ...

        def tbs(self, mcs: np.ndarray, rbs: np.ndarray, layers: np.ndarray, csi: CsiReport) -> np.ndarray: ...

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        self.offset_db = np.zeros(info.n_ues)

    def modcod(self, mcs: np.ndarray) -> np.ndarray:
        return np.asarray(mcs, dtype=np.int32)

    def update(self, ue: np.ndarray, ack: np.ndarray, first_tx: np.ndarray) -> None:
        return None

    def decide(self, csi: CsiReport, rbs: np.ndarray, layers: np.ndarray) -> LaDecision:
        mcs = np.asarray(self.select(csi, rbs, layers))
        tbs = np.asarray(self.tbs(mcs, rbs, layers, csi), dtype=np.int64)
        has = rbs.any(axis=1)
        tbs = np.where(has, tbs, 0)
        mcs = np.where(has, mcs, -1).astype(np.int16)
        return LaDecision(mcs=mcs, tbs_bits=tbs, modcod=np.where(has, self.modcod(mcs), -1))
