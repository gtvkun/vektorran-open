"""NR-style downlink HARQ with N stop-and-wait processes per UE (``csi_harq_la.md`` §4).

Model
-----
* Per UE ``n_processes`` processes (TS 38.331 ``nrofHARQ-ProcessesForPDSCH``); state lives in
  ``[U, P]`` arrays (struct-of-arrays, no Python object per TB).
* A TB sent in slot t is decoded in t (engine); its ACK/NACK reaches the gNB in ``t + k1_slots``
  (TS 38.213 §9.2.3, ``dl-DataToUL-ACK``) — HARQ events (delivered / lost / requeue, OLLA
  feedback) are emitted in that slot. After ``gnb_proc_slots`` more the process is free again
  (ACK) or the TB is offered for retransmission (NACK). Minimum HARQ RTT =
  ``k1_slots + gnb_proc_slots``.
* Retransmission k (k = 1, 2, ...) uses ``rv_sequence[k mod len]`` (TS 38.214 Table 5.1.2.1-2
  order 0, 2, 3, 1). After ``max_tx`` failed transmissions the TB is dropped (``loss_reason
  = "harq"``) or its payload is returned to the head of the queue (``requeue``, RLC-AM-like).
* Soft combining of the effective SINR (``combine``):

  - ``chase`` (Chase 1985): linear sum of the per-transmission effective SINRs
    (exact for identical RBs on a frequency-flat channel; documented approximation otherwise).
  - ``ir`` (mutual-information accumulation; Frenger, Parkvall & Dahlman 2001):
    ``M = Σ_k G_k·Ī_k`` with ``G_k = N_RE·Qm·ν`` coded bits and ``Ī_k = I_Qm(γ_eff,k)`` per-bit
    BICM MI; equivalent SINR of the first transmission ``γ_eq = I_Qm1^{-1}(min(M/G_1, 1−1e−9))``.
    For links without MCS (Shannon LA, ``mcs = -1``) a Gaussian input is used: ``G_k = N_RE·ν``,
    ``Ī = log2(1+γ)`` and ``γ_eq = 2^{M/G_1} − 1``. The result is never below the current
    transmission's own SINR (the receiver may always discard old soft bits).
  - ``none``: every transmission is decoded on its own.

  With MIESM link abstraction using the same ``I_Qm``, ``I_Qm(γ_eff)`` equals the RE-average
  MI, so IR accumulation from the effective SINR is exact.
* TBs with ``tbs_bits <= 0`` do not occupy a process (returned proc ``-1``) and produce no
  feedback: a 0-bit TB is neither an ACK nor a NACK.
* ``modcod`` of a TB (needed in :class:`RetxList` for the BLER curve) is passed to
  ``register_tx(..., modcod=)`` by the engine (interfaces v1.1); Qm is then taken from the
  unified modcod table. Without it, it is captured from ``report.allocation.modcod`` in
  :meth:`observe` (default: ``modcod = mcs``) and Qm comes from ``mcs_table``.
* ``HarqEvents.acked_tx_slot`` = slot of the successful transmission (feedback slot − K1).

PT-BR: HARQ de downlink no estilo NR com N processos stop-and-wait por UE (``csi_harq_la.md`` §4).

Modelo:

* Por UE, ``n_processes`` processos (TS 38.331 ``nrofHARQ-ProcessesForPDSCH``); o estado vive em arrays
  ``[U, P]`` (struct-of-arrays, sem objeto Python por TB).
* Um TB enviado no slot t é decodificado em t (motor); seu ACK/NACK chega ao gNB em ``t + k1_slots``
  (TS 38.213 §9.2.3, ``dl-DataToUL-ACK``) — os eventos de HARQ (entregue / perdido / requeue, feedback do
  OLLA) são emitidos nesse slot. Após mais ``gnb_proc_slots`` o processo fica livre de novo (ACK) ou o TB é
  oferecido para retransmissão (NACK). RTT mínimo do HARQ = ``k1_slots + gnb_proc_slots``.
* A retransmissão k (k = 1, 2, ...) usa ``rv_sequence[k mod len]`` (TS 38.214 Tabela 5.1.2.1-2, ordem 0, 2, 3,
  1). Após ``max_tx`` transmissões com falha o TB é descartado (``loss_reason = "harq"``) ou seu payload volta
  para o início da fila (``requeue``, à la RLC-AM).
* Combinação suave da SINR efetiva (``combine``):

  - ``chase`` (Chase 1985): soma linear das SINRs efetivas de cada transmissão (exata para RBs idênticos num
    canal plano em frequência; aproximação documentada nos demais casos).
  - ``ir`` (acumulação de informação mútua; Frenger, Parkvall & Dahlman 2001): ``M = Σ_k G_k·Ī_k`` com
    ``G_k = N_RE·Qm·ν`` bits codificados e ``Ī_k = I_Qm(γ_eff,k)`` MI BICM por bit; SINR equivalente da
    primeira transmissão ``γ_eq = I_Qm1^{-1}(min(M/G_1, 1−1e−9))``. Para enlaces sem MCS (LA Shannon,
    ``mcs = -1``) usa-se entrada gaussiana: ``G_k = N_RE·ν``, ``Ī = log2(1+γ)`` e ``γ_eq = 2^{M/G_1} − 1``. O
    resultado nunca fica abaixo da SINR da própria transmissão atual (o receptor sempre pode descartar soft
    bits antigos).
  - ``none``: cada transmissão é decodificada sozinha.

  Com a abstração de enlace MIESM usando o mesmo ``I_Qm``, ``I_Qm(γ_eff)`` é igual à MI média por RE, então a
  acumulação IR a partir da SINR efetiva é exata.
* TBs com ``tbs_bits <= 0`` não ocupam processo (proc devolvido ``-1``) e não produzem feedback: um TB de 0 bit
  não é nem ACK nem NACK.
* O ``modcod`` de um TB (necessário em :class:`RetxList` para a curva de BLER) é passado pelo motor a
  ``register_tx(..., modcod=)`` (interfaces v1.1); o Qm é então tirado da tabela unificada de modcods. Sem ele,
  é capturado de ``report.allocation.modcod`` em :meth:`observe` (default: ``modcod = mcs``) e o Qm vem de
  ``mcs_table``.
* ``HarqEvents.acked_tx_slot`` = slot da transmissão bem-sucedida (slot do feedback − K1).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field, field_validator

from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import HarqEvents, RetxList, SlotReport, SystemInfo
from vektorran.core.registry import register
from vektorran.phy.harq_mi import bitwise_mi, bitwise_mi_inverse_db, qm_of_mcs
from vektorran.phy.tables import MODCODS

_IDLE, _WAIT_FB, _RETX, _HOLD = 0, 1, 2, 3

_REFS = [
    "3GPP TS 38.214 V17 §5.1.2.1 Table 5.1.2.1-2 (RV), §5.1.3.1 Tables 5.1.3.1-1/2/3 (Qm per MCS)",
    "3GPP TS 38.213 V17 §9.2.3 (PDSCH-to-HARQ-ACK timing K1)",
    "3GPP TS 38.321 V17 §5.3.2 (DL HARQ entity); TS 38.331 nrofHARQ-ProcessesForPDSCH",
    "D. Chase, 'Code combining', IEEE Trans. Commun. 33(5), 1985",
    "P. Frenger, S. Parkvall, E. Dahlman, 'Performance comparison of HARQ with Chase combining and "
    "incremental redundancy for HSDPA', IEEE VTC 2001-Fall",
    "G. Caire, G. Taricco, E. Biglieri, 'Bit-interleaved coded modulation', IEEE Trans. IT 44(3), 1998",
]


@register(
    "harq",
    "nr",
    summary="N-process DL HARQ: K1 feedback delay, RV 0-2-3-1, max_tx, Chase/IR (MI accumulation) combining.",
    description=__doc__ or "",
    references=_REFS,
    status="tested",
    version="1.0.0",
    author="VektorRAN contributors",
    examples=[
        {"combining": "chase"},
        {"combining": "none", "k1_slots": 0, "gnb_proc_slots": 0},
        {"on_max_tx_failure": "requeue", "n_processes": 2, "max_tx": 2},
        {"mcs_table": "qam256", "k1_slots": 4},
    ],
)
class NrHarq(Component):
    """Per-UE HARQ processes with soft combining.

    PT-BR: Processos HARQ por UE com combinação suave.
    """

    class Params(ParamsModel):
        n_processes: int = Field(16, ge=1, le=32, description="HARQ processes per UE (nrofHARQ-ProcessesForPDSCH).")
        k1_slots: int = Field(
            2, ge=0, le=15, description="PDSCH → HARQ-ACK delay K1.", json_schema_extra={"unit": "slot"}
        )
        gnb_proc_slots: int = Field(
            1, ge=0, le=8, description="ACK/NACK reception → process reusable.", json_schema_extra={"unit": "slot"}
        )
        max_tx: int = Field(4, ge=1, le=8, description="Maximum number of transmissions of a TB.")
        rv_sequence: tuple[int, ...] = Field((0, 2, 3, 1), description="Redundancy version per transmission.")
        combining: Literal["ir", "chase", "none"] = Field("ir", description="Soft-combining model.")
        on_max_tx_failure: Literal["drop", "requeue"] = Field(
            "drop", description="Residual failure: lose the data or return it to the queue head."
        )
        mcs_table: Literal["qam64", "qam256", "qam64_lowse", "gaussian"] = Field(
            "qam64", description="MCS table giving Qm for IR (TS 38.214 Tab. 5.1.3.1-1/2/3); gaussian = capacity."
        )

        @field_validator("rv_sequence")
        @classmethod
        def _rv_ok(cls, v: tuple[int, ...]) -> tuple[int, ...]:
            if not v or any(r not in (0, 1, 2, 3) for r in v):
                raise ValueError("rv_sequence must be a non-empty sequence of values in {0,1,2,3}")
            return v

    # ------------------------------------------------------------------ lifecycle / ciclo de vida
    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        n_u, n_p, n_b = info.n_ues, self.params.n_processes, info.n_rb
        sh = (n_u, n_p)
        self.state = np.zeros(sh, dtype=np.int8)
        self.tb_id = np.full(sh, -1, dtype=np.int64)
        self.tbs_bits = np.zeros(sh, dtype=np.int64)
        self.payload_bits = np.zeros(sh)
        self.mcs = np.full(sh, -1, dtype=np.int16)
        self.modcod = np.full(sh, -1, dtype=np.int32)
        self.layers = np.zeros(sh, dtype=np.int8)
        self.n_rb = np.zeros(sh, dtype=np.int32)
        self.rbs = np.zeros((n_u, n_p, n_b), dtype=bool)
        self.n_tx = np.zeros(sh, dtype=np.int16)
        self.t_first_tx = np.full(sh, -1, dtype=np.int64)
        self.fb_slot = np.full(sh, -1, dtype=np.int64)
        self.ready_slot = np.full(sh, -1, dtype=np.int64)
        self.ack = np.zeros(sh, dtype=bool)
        # combining state: acc = accumulated quantity after the current tx; base = before it
        # PT: estado de combinação: acc = grandeza acumulada após a tx atual; base = antes dela
        self.acc = np.zeros(sh)
        self.acc_base = np.zeros(sh)
        self.g_cur = np.zeros(sh)  # coded bits (IR) of the current transmission
        # PT: bits codificados (IR) da transmissão atual
        self.g_first = np.zeros(sh)
        self.qm_first = np.zeros(sh, dtype=np.int8)
        self.qm_cur = np.zeros(sh, dtype=np.int8)
        self._last = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, bool))

    # ------------------------------------------------------------------ queries / consultas
    def _release(self, slot: int) -> None:
        done = (self.state == _HOLD) & (self.ready_slot <= slot)
        if done.any():
            self.state[done] = _IDLE

    def free_process(self, slot: int) -> np.ndarray:
        self._release(slot)
        return (self.state == _IDLE).any(axis=1)

    def n_free(self, slot: int) -> np.ndarray:
        """[U] number of free processes (diagnostics).

        PT-BR: [U] número de processos livres (diagnóstico).
        """
        self._release(slot)
        return (self.state == _IDLE).sum(axis=1)

    def pending_retx(self, slot: int) -> RetxList:
        assert self.info is not None
        u, p = np.nonzero((self.state == _RETX) & (self.ready_slot <= slot))
        if u.size == 0:
            return RetxList.empty(self.info.n_rb)
        order = np.lexsort((u, self.t_first_tx[u, p]))
        u, p = u[order], p[order]
        rv_seq = np.asarray(self.params.rv_sequence)
        n_tx = self.n_tx[u, p].astype(np.int64)
        return RetxList(
            ue=u.astype(np.int64),
            proc=p.astype(np.int64),
            tb_id=self.tb_id[u, p].copy(),
            tbs_bits=self.tbs_bits[u, p].copy(),
            mcs=self.mcs[u, p].astype(np.int64),
            modcod=self.modcod[u, p].astype(np.int64),
            layers=self.layers[u, p].astype(np.int64),
            n_rb=self.n_rb[u, p].astype(np.int64),
            rbs=self.rbs[u, p].copy(),
            rv=rv_seq[n_tx % rv_seq.size].astype(np.int64),
            n_tx=n_tx,
            t_first_tx=self.t_first_tx[u, p].copy(),
        )

    def rv_of(self, ue: np.ndarray, proc: np.ndarray) -> np.ndarray:
        """RV used by the latest transmission of ``(ue, proc)`` [K] (-1 for proc -1).

        PT-BR: RV usada pela última transmissão de ``(ue, proc)`` [K] (-1 para proc -1).
        """
        rv_seq = np.asarray(self.params.rv_sequence)
        ue, proc = np.asarray(ue, dtype=np.int64), np.asarray(proc, dtype=np.int64)
        ok = proc >= 0
        out = np.full(ue.shape, -1, dtype=np.int64)
        n = self.n_tx[ue[ok], proc[ok]].astype(np.int64)
        out[ok] = rv_seq[(n - 1) % rv_seq.size]
        return out

    # ------------------------------------------------------------------ transmission / transmissão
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
        modcod: np.ndarray | None = None,
    ) -> np.ndarray:
        """v1.1: ``modcod`` [K] (link-abstraction curve ids) gives Qm directly
        (:data:`vektorran.phy.tables.MODCODS`); otherwise Qm comes from ``mcs`` and ``mcs_table``.

        PT-BR: v1.1: ``modcod`` [K] (ids de curva da abstração de enlace) dá o Qm diretamente
        (:data:`vektorran.phy.tables.MODCODS`); caso contrário o Qm vem de ``mcs`` e ``mcs_table``.
        """
        assert self.info is not None
        self._release(slot)
        ue = np.asarray(ue, dtype=np.int64)
        k = ue.size
        out = np.full(k, -1, dtype=np.int64)
        if k == 0:
            self._last = (ue, out, np.zeros(0, bool))
            return out
        proc = np.broadcast_to(np.asarray(proc, dtype=np.int64), (k,))
        tb_id = np.broadcast_to(np.asarray(tb_id, dtype=np.int64), (k,))
        tbs = np.broadcast_to(np.asarray(tbs_bits, dtype=np.int64), (k,))
        payload = np.broadcast_to(np.asarray(payload_bits, dtype=float), (k,))
        mcs = np.broadcast_to(np.asarray(mcs, dtype=np.int64), (k,))
        layers = np.maximum(np.broadcast_to(np.asarray(layers, dtype=np.int64), (k,)), 1)
        is_new = np.broadcast_to(np.asarray(is_new, dtype=bool), (k,))
        mc = None if modcod is None else np.broadcast_to(np.asarray(modcod, dtype=np.int64), (k,))
        rbs = np.asarray(rbs, dtype=bool)
        n_rb = rbs.sum(axis=1)

        # ---- new TBs: pick (or validate) a free process
        # PT: ---- TBs novos: escolhe (ou valida) um processo livre
        nw = np.flatnonzero(is_new & (tbs > 0))
        if nw.size:
            u = ue[nw]
            free = self.state[u] == _IDLE  # [K', P]
            given = proc[nw]
            pick = np.where(given >= 0, given, np.argmax(free, axis=1))
            ok = free[np.arange(nw.size), np.clip(pick, 0, free.shape[1] - 1)] & (pick < free.shape[1])
            if not ok.all():
                bad = u[~ok]
                raise RuntimeError(
                    f"no free HARQ process for UE(s) {bad.tolist()} in slot {slot} (scheduler ignored harq_free)"
                )
            out[nw] = pick
            p = pick
            self.tb_id[u, p] = tb_id[nw]
            self.tbs_bits[u, p] = tbs[nw]
            self.payload_bits[u, p] = payload[nw]
            self.mcs[u, p] = mcs[nw]
            self.modcod[u, p] = mcs[nw] if mc is None else mc[nw]
            self.layers[u, p] = layers[nw]
            self.n_rb[u, p] = n_rb[nw]
            self.rbs[u, p] = rbs[nw]
            self.n_tx[u, p] = 0
            self.t_first_tx[u, p] = slot
            self.acc[u, p] = 0.0
            qm = self._qm(mcs[nw], None if mc is None else mc[nw])
            self.qm_first[u, p] = qm
            self.g_first[u, p] = self._coded_bits(n_rb[nw], qm, layers[nw])

        # ---- retransmissions: find the process holding the TB
        # PT: ---- retransmissões: acha o processo que guarda o TB
        rx = np.flatnonzero(~is_new & (tbs > 0))
        if rx.size:
            u = ue[rx]
            given = proc[rx]
            by_tb = np.argmax(self.tb_id[u] == tb_id[rx][:, None], axis=1)
            p = np.where(given >= 0, given, by_tb)
            bad = (self.state[u, p] != _RETX) | (self.tb_id[u, p] != tb_id[rx])
            if bad.any():
                raise RuntimeError(f"retransmission of unknown/non-pending TB(s) {tb_id[rx][bad].tolist()}")
            out[rx] = p

        # ---- common bookkeeping of this transmission
        # PT: ---- contabilidade comum desta transmissão
        sel = np.flatnonzero(out >= 0)
        u, p = ue[sel], out[sel]
        self.n_tx[u, p] += 1
        self.state[u, p] = _WAIT_FB
        self.fb_slot[u, p] = slot + self.params.k1_slots
        qm_cur = self._qm(mcs[sel], None if mc is None else mc[sel])
        # reserved MCS (Qm only) / -1 on a retx: keep the first transmission's Qm
        # PT: MCS reservado (só Qm) / -1 numa retx: mantém o Qm da primeira transmissão
        qm_cur = np.where((qm_cur == 0) & (self.qm_first[u, p] > 0), self.qm_first[u, p], qm_cur)
        self.qm_cur[u, p] = qm_cur
        self.g_cur[u, p] = self._coded_bits(n_rb[sel], qm_cur, layers[sel])
        self.acc_base[u, p] = self.acc[u, p]
        self._last = (ue, out, is_new.copy())
        return out

    def _qm(self, mcs: np.ndarray, modcod: np.ndarray | None) -> np.ndarray:
        """Qm per transmission: from the modcod id when known (v1.1), else from the MCS table.

        PT-BR: Qm por transmissão: do id de modcod quando conhecido (v1.1), senão da tabela MCS.
        """
        q = qm_of_mcs(mcs, self.params.mcs_table)
        if modcod is None:
            return q
        ok = (modcod >= 0) & (modcod < MODCODS.shape[0])
        q_mc = MODCODS[np.clip(modcod, 0, MODCODS.shape[0] - 1), 0].astype(np.int8)
        return np.where(ok, q_mc, q).astype(np.int8)

    def _coded_bits(self, n_rb: np.ndarray, qm: np.ndarray, layers: np.ndarray) -> np.ndarray:
        assert self.info is not None
        return n_rb * self.info.n_re_per_rb * np.where(qm > 0, qm, 1) * layers.astype(float)

    def combine(self, ue: np.ndarray, proc: np.ndarray, sinr_eff_db: np.ndarray) -> np.ndarray:
        e = np.asarray(sinr_eff_db, dtype=float)
        mode = self.params.combining
        ue = np.asarray(ue, dtype=np.int64)
        proc = np.broadcast_to(np.asarray(proc, dtype=np.int64), ue.shape)
        sel = np.flatnonzero((proc >= 0) & np.isfinite(e))
        if mode == "none" or sel.size == 0:
            return e.copy()
        out = e.copy()
        u, p, ek = ue[sel], proc[sel], e[sel]
        if mode == "chase":
            acc = self.acc_base[u, p] + 10.0 ** (ek / 10.0)
            self.acc[u, p] = acc
            out[sel] = 10.0 * np.log10(np.maximum(acc, 1e-30))
            return out
        # incremental redundancy: accumulate G_k·Ī_k, invert with the first transmission's Qm
        # PT: redundância incremental: acumula G_k·Ī_k e inverte com o Qm da primeira transmissão
        mi = bitwise_mi(ek, self.qm_cur[u, p])
        acc = self.acc_base[u, p] + self.g_cur[u, p] * mi
        self.acc[u, p] = acc
        g1 = np.maximum(self.g_first[u, p], 1e-12)
        eq = bitwise_mi_inverse_db(acc / g1, self.qm_first[u, p])
        out[sel] = np.maximum(eq, ek)
        return out

    def feedback(self, slot: int, ue: np.ndarray, proc: np.ndarray, ack: np.ndarray) -> HarqEvents:
        ue = np.asarray(ue, dtype=np.int64)
        proc = np.broadcast_to(np.asarray(proc, dtype=np.int64), ue.shape)
        ack = np.broadcast_to(np.asarray(ack, dtype=bool), ue.shape)
        sel = proc >= 0
        self.ack[ue[sel], proc[sel]] = ack[sel]
        return self._mature(slot)

    def _mature(self, slot: int) -> HarqEvents:
        p_ = self.params
        u, p = np.nonzero((self.state == _WAIT_FB) & (self.fb_slot <= slot))
        if u.size == 0:
            return HarqEvents.empty()
        order = np.lexsort((p, u))
        u, p = u[order], p[order]
        a = self.ack[u, p]
        n_tx = self.n_tx[u, p]
        ready = self.fb_slot[u, p] + p_.gnb_proc_slots
        final_fail = ~a & (n_tx >= p_.max_tx)
        retx = ~a & ~final_fail
        self.state[u[a | final_fail], p[a | final_fail]] = _HOLD
        self.state[u[retx], p[retx]] = _RETX
        self.ready_slot[u, p] = ready
        fu, fp = u[final_fail], p[final_fail]
        empty_i, empty_f = np.zeros(0, np.int64), np.zeros(0)
        drop = p_.on_max_tx_failure == "drop"
        ev = HarqEvents(
            acked_ue=u[a].astype(np.int64),
            acked_tb=self.tb_id[u[a], p[a]].copy(),
            acked_bits=self.payload_bits[u[a], p[a]].copy(),
            failed_ue=fu.astype(np.int64) if drop else empty_i,
            failed_tb=self.tb_id[fu, fp].copy() if drop else empty_i,
            failed_bits=self.payload_bits[fu, fp].copy() if drop else empty_f,
            requeue_ue=empty_i if drop else fu.astype(np.int64),
            requeue_tb=empty_i if drop else self.tb_id[fu, fp].copy(),
            requeue_bits=empty_f if drop else self.payload_bits[fu, fp].copy(),
            fb_ue=u.astype(np.int64),
            fb_ack=a.copy(),
            fb_first_tx=n_tx == 1,
            acked_tx_slot=(self.fb_slot[u[a], p[a]] - p_.k1_slots).astype(np.int64),
        )
        done = a | final_fail
        self.tb_id[u[done], p[done]] = -1
        return ev

    def flush(self, ue: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Handover hook (rrm.md §7): discard every process of ``ue`` holding a TB (waiting for
        feedback or a retransmission). Returns ``(ue, tb_id, payload_bits)`` [K] of the discarded TBs
        (the engine requeues or loses them).

        PT-BR: Hook de handover (rrm.md §7): descarta todo processo de ``ue`` que guarda um TB (esperando feedback ou
        retransmissão). Devolve ``(ue, tb_id, payload_bits)`` [K] dos TBs descartados (o motor os reenfileira ou os
        perde).
        """
        ue = np.asarray(ue, dtype=np.int64)
        busy = np.isin(np.arange(self.state.shape[0]), ue)[:, None] & np.isin(self.state, (_WAIT_FB, _RETX))
        u, p = np.nonzero(busy)
        out = (u.astype(np.int64), self.tb_id[u, p].copy(), self.payload_bits[u, p].copy())
        self.state[u, p] = _IDLE
        self.tb_id[u, p] = -1
        self.n_tx[u, p] = 0
        return out

    def observe(self, report: SlotReport) -> None:
        ue, proc, is_new = self._last
        mc = getattr(report.allocation, "modcod", None)
        if mc is None or ue.size == 0:
            return
        sel = (proc >= 0) & is_new
        self.modcod[ue[sel], proc[sel]] = np.asarray(mc)[ue[sel]]
        self._last = (ue[:0], proc[:0], is_new[:0])
