"""No HARQ (reference/minimal component): one decoding attempt per TB, feedback in the same
slot (K1 = 0), unlimited processes. A NACKed TB is not retransmitted: its data returns to
the head of the traffic queue (``requeue``) and is scheduled again as new data.

PT-BR: Sem HARQ (componente de referência/mínimo): uma tentativa de decodificação por TB, feedback no mesmo slot
(K1 = 0), processos ilimitados. Um TB com NACK não é retransmitido: seus dados voltam para o início da fila de
tráfego (``requeue``) e são escalonados de novo como dados novos.
"""

from __future__ import annotations

import numpy as np

from vektorran.core.component import Component
from vektorran.core.interfaces import HarqEvents, RetxList, SystemInfo
from vektorran.core.registry import register


@register(
    "harq",
    "none",
    summary="No HARQ: immediate ACK/NACK, no retransmission (NACKed data is requeued).",
    summary_pt="Sem HARQ: ACK/NACK imediato, sem retransmissão (dados com NACK voltam para a fila).",
    status="experimental",
    author="VektorRAN contributors",
)
class NoHarq(Component):
    """No retransmissions.

    PT-BR: Sem retransmissões.
    """

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        self._free = np.ones(info.n_ues, dtype=bool)
        self._retx = RetxList.empty(info.n_rb)
        self._tb = np.zeros(info.n_ues, dtype=np.int64)
        self._payload = np.zeros(info.n_ues)

    def free_process(self, slot: int) -> np.ndarray:
        return self._free

    def pending_retx(self, slot: int) -> RetxList:
        return self._retx

    def register_tx(
        self,
        slot: int,
        ue: np.ndarray,
        proc: np.ndarray,
        tb_id: np.ndarray,
        tbs_bits: np.ndarray,
        payload_bits: np.ndarray,
        mcs: np.ndarray,
        rbs: np.ndarray,
        layers: np.ndarray,
        is_new: np.ndarray,
    ) -> np.ndarray:
        self._tb[ue] = tb_id
        self._payload[ue] = payload_bits
        return np.zeros(len(ue), dtype=np.int32)

    def combine(self, ue: np.ndarray, proc: np.ndarray, sinr_eff_db: np.ndarray) -> np.ndarray:
        return sinr_eff_db

    def feedback(self, slot: int, ue: np.ndarray, proc: np.ndarray, ack: np.ndarray) -> HarqEvents:
        ack = np.asarray(ack, dtype=bool)
        ok, ko = ue[ack], ue[~ack]
        return HarqEvents(
            acked_ue=ok,
            acked_tb=self._tb[ok],
            acked_bits=self._payload[ok],
            failed_ue=ko[:0],
            failed_tb=ko[:0],
            failed_bits=np.zeros(0),
            requeue_ue=ko,
            requeue_tb=self._tb[ko],
            requeue_bits=self._payload[ko],
            fb_ue=ue,
            fb_ack=ack,
            fb_first_tx=np.ones(len(ue), dtype=bool),
        )
