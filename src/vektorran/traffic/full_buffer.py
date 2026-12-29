"""Full-buffer traffic (reference/minimal component): every UE always has data.

PT-BR: Tráfego com buffer cheio (componente de referência/mínimo): todo UE sempre tem dados.
"""

from __future__ import annotations

import numpy as np

from vektorran.core.component import Component
from vektorran.core.interfaces import QosArrays, SystemInfo
from vektorran.core.registry import register


@register(
    "traffic",
    "full_buffer",
    summary="Infinite backlog for every UE (buffer = inf, HOL delay = 0, 5QI 9).",
    summary_pt="Fila infinita (backlog) para todo UE (buffer = inf, atraso HOL = 0, 5QI 9).",
    references=["3GPP TR 36.814 V9.2.0 Table A.2.1.1-1 (full buffer traffic model)"],
    status="experimental",
    author="VektorRAN contributors",
)
class FullBuffer(Component):
    """Full buffer: ``pull`` always returns the requested bits.

    PT-BR: Buffer cheio: ``pull`` sempre retorna os bits pedidos.
    """

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        n = info.n_ues
        self._buffer = np.full(n, np.inf)
        self._zeros = np.zeros(n)
        self._inf = np.full(n, np.inf)
        self._qos = QosArrays.default(n)
        self._pulled = np.zeros(n)
        self._delivered = np.zeros(n)
        self._lost = np.zeros(n)
        self._requeued = np.zeros(n)

    def arrive(self, slot: int, t_s: float, dt_s: float, rng: np.random.Generator) -> None:
        return None

    def buffer_bits(self) -> np.ndarray:
        return self._buffer

    def hol_delay_s(self, t_s: float) -> np.ndarray:
        return self._zeros

    def deadline_remaining_s(self, t_s: float) -> np.ndarray:
        return self._inf

    def qos(self) -> QosArrays:
        return self._qos

    def pull(self, bits: np.ndarray, slot: int, tb_id: np.ndarray) -> np.ndarray:
        out = np.maximum(np.asarray(bits, dtype=float), 0.0)
        self._pulled += out
        return out

    def delivered(
        self, ue: np.ndarray, tb_id: np.ndarray, bits: np.ndarray, slot: int, tx_slot: np.ndarray | None = None
    ) -> None:
        np.add.at(self._delivered, ue, bits)

    def lost(self, ue: np.ndarray, tb_id: np.ndarray, bits: np.ndarray, slot: int, reason: str) -> None:
        np.add.at(self._lost, ue, bits)

    def requeue(self, ue: np.ndarray, tb_id: np.ndarray, bits: np.ndarray, slot: int) -> None:
        np.add.at(self._requeued, ue, bits)

    def stats(self) -> dict[str, np.ndarray]:
        return {
            "arrived_bits": np.full_like(self._delivered, np.inf),
            "delivered_bits": self._delivered.copy(),
            "dropped_bits": self._lost.copy(),
            "in_flight_bits": self._pulled - self._delivered - self._lost - self._requeued,
        }
