"""Transport-block pipeline shared by the downlink and uplink paths (``docs/ARCHITECTURE.md``).

One slot of either link, after the per-RB (per-layer) SINR of the actual allocation is known:
new TB ids → ``traffic.pull`` → ``harq.register_tx`` → ``link_abstraction.effective_sinr`` →
``harq.combine`` → ``link_abstraction.bler`` → ``decode`` (ACK/NACK) → ``harq.feedback`` →
traffic delivered/lost/requeued → ``link_adaptation.update`` (OLLA). The link-specific physics
(how the SINR is computed, UL power control, BSR grants, TPC) stays in the paths and enters
through two hooks: ``on_new`` (before the payload is pulled) and ``on_effective`` (between the
effective SINR and the HARQ combining). The helpers below (EWMA throughput, report fields,
pending retransmissions, handover flush) are the other pieces both links share.

PT-BR: Pipeline de transport blocks compartilhado pelos caminhos de enlace de descida (DL) e de subida (UL)
(``docs/ARCHITECTURE.md``).

Um slot de qualquer enlace, depois que a SINR por RB (por camada) da alocação real é conhecida: ids dos TBs novos
→ ``traffic.pull`` → ``harq.register_tx`` → ``link_abstraction.effective_sinr`` → ``harq.combine`` →
``link_abstraction.bler`` → ``decode`` (ACK/NACK) → ``harq.feedback`` → tráfego entregue/perdido/reenfileirado →
``link_adaptation.update`` (OLLA). A física específica do enlace (como a SINR é calculada, controle de potência de
UL, concessões de BSR, TPC) fica nos caminhos e entra por dois ganchos: ``on_new`` (antes de a carga útil ser puxada) e
``on_effective`` (entre a SINR efetiva e a combinação HARQ). Os auxiliares abaixo (vazão EWMA, campos do relatório,
retransmissões pendentes, esvaziamento no handover) são as outras peças que os dois enlaces compartilham.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from vektorran.core.component import accepts
from vektorran.core.interfaces import Allocation

__all__ = [
    "TbOutcome",
    "TbPipeline",
    "ewma_throughput",
    "flush_on_handover",
    "pending_retx",
    "qos_group",
    "ue_report_fields",
]

#: ``layer_sinr(k) -> (sinr [K,B,L], mask [K,B,L])`` for the scheduled UEs ``k``.
# PT: ``layer_sinr(k) -> (sinr [K,B,L], mask [K,B,L])`` para os UEs escalonados ``k``.
LayerSinr = Callable[[np.ndarray], tuple[Any, Any]]


@dataclass
class TbOutcome:
    """Result of :meth:`TbPipeline.run` (all [U] unless noted).

    ``n_rb`` RBs per UE; ``scheduled``; ``k`` [K] scheduled UE indices; ``new`` new-TB mask;
    ``procs`` [K] HARQ processes; ``eff_db`` effective SINR after combining (nan if
    unscheduled); ``bler``; ``ack``; ``events`` (``harq.feedback``); ``served`` acknowledged bits.

    PT-BR: Resultado de :meth:`TbPipeline.run` (todos [U] salvo indicação).

    ``n_rb`` RBs por UE; ``scheduled``; ``k`` [K] índices dos UEs escalonados; ``new`` máscara de TBs novos;
    ``procs`` [K] processos HARQ; ``eff_db`` SINR efetiva após a combinação (nan se não escalonado); ``bler``;
    ``ack``; ``events`` (``harq.feedback``); ``served`` bits confirmados.
    """

    n_rb: np.ndarray
    scheduled: np.ndarray
    k: np.ndarray
    new: np.ndarray
    procs: np.ndarray
    eff_db: np.ndarray
    bler: np.ndarray
    ack: np.ndarray
    events: Any
    served: np.ndarray


class TbPipeline:
    """TB → HARQ → abstraction → ACK → traffic/OLLA for one link (see module docstring).

    The components are the link's own instances (DL or UL); the optional v1.1 keywords
    (``harq.register_tx(modcod=)``, ``traffic.delivered(tx_slot=)``) are passed only to components
    that accept them. ``next_tb`` is the link's TB id counter.

    PT-BR: TB → HARQ → abstração → ACK → tráfego/OLLA de um enlace (ver a docstring do módulo).

    Os componentes são as instâncias próprias do enlace (DL ou UL); as palavras-chave opcionais da v1.1
    (``harq.register_tx(modcod=)``, ``traffic.delivered(tx_slot=)``) são passadas apenas aos componentes que as aceitam.
    ``next_tb`` é o contador de ids de TB do enlace.
    """

    def __init__(self, harq: Any, link: Any, la: Any, traffic: Any, n_re_per_rb: int):
        self.harq, self.link, self.la, self.traffic = harq, link, la, traffic
        self.n_re_per_rb = n_re_per_rb
        self.harq_modcod = accepts(harq.register_tx, "modcod")
        self.traffic_tx_slot = accepts(traffic.delivered, "tx_slot")
        self.next_tb = 0

    def run(
        self,
        slot: int,
        alloc: Allocation,
        mask: np.ndarray,
        layer_sinr: LayerSinr,
        rng: np.random.Generator,
        on_new: Callable[[np.ndarray], Any] | None = None,
        on_effective: Callable[[np.ndarray, np.ndarray], Any] | None = None,
    ) -> TbOutcome:
        """Simulate the TBs of ``alloc`` (``mask`` [U,B] its RBs per UE) with the decode stream ``rng``.

        ``on_new(new)`` is called before the payload is pulled when a new TB is scheduled;
        ``on_effective(k, eff_db)`` with the effective SINR before the HARQ combining.

        PT-BR: Simula os TBs de ``alloc`` (``mask`` [U,B] os seus RBs por UE) com o stream de decodificação ``rng``.

        ``on_new(new)`` é chamado antes de a carga útil ser puxada quando um TB novo é escalonado;
        ``on_effective(k, eff_db)`` com a SINR efetiva antes da combinação HARQ.
        """
        harq, link, traffic = self.harq, self.link, self.traffic
        n_u = mask.shape[0]
        n_rb = mask.sum(axis=1).astype(np.int32)
        scheduled = n_rb > 0
        k = np.flatnonzero(scheduled)
        modcod = np.asarray(alloc.modcod)
        eff_db = np.full(n_u, np.nan)
        bler = np.zeros(n_u)
        tb_id = np.asarray(alloc.tb_id).copy()
        new = scheduled & ~np.asarray(alloc.is_retx, dtype=bool)
        if on_new is not None and new.any():
            on_new(new)
        if k.size:
            n_new = int(new.sum())
            tb_id[new] = np.arange(self.next_tb, self.next_tb + n_new)
            self.next_tb += n_new
            pulled = np.asarray(traffic.pull(np.where(new, alloc.tbs_bits, 0).astype(float), slot, tb_id), dtype=float)
            payload = np.where(new, pulled, 0.0)
            harq_kw = {"modcod": modcod[k]} if self.harq_modcod else {}
            procs = np.asarray(
                harq.register_tx(
                    slot, k, np.asarray(alloc.harq_proc)[k], tb_id[k], alloc.tbs_bits[k], payload[k],
                    alloc.mcs[k], mask[k], alloc.layers[k], new[k], **harq_kw,
                )
            )  # fmt: skip
            sinr_k, mask_k = layer_sinr(k)
            e = np.asarray(link.effective_sinr(sinr_k, mask_k, modcod[k]))
            if on_effective is not None:
                on_effective(k, e)
            e = np.asarray(harq.combine(k, procs, e), dtype=float)
            eff_db[k] = e
            bler[k] = link.bler(
                e, modcod[k], n_rb[k] * self.n_re_per_rb, tbs_bits=alloc.tbs_bits[k], layers=alloc.layers[k]
            )
        else:
            procs = np.zeros(0, dtype=np.int32)
        ack = np.asarray(link.decode(bler, rng), dtype=bool) & scheduled

        # HARQ feedback -> traffic / OLLA
        # PT: feedback HARQ -> tráfego / OLLA
        ev = harq.feedback(slot, k, procs, ack[k])
        if ev.acked_ue.size:
            tx_slot = getattr(ev, "acked_tx_slot", None)
            if self.traffic_tx_slot and tx_slot is not None:
                traffic.delivered(ev.acked_ue, ev.acked_tb, ev.acked_bits, slot, tx_slot=tx_slot)
            else:
                traffic.delivered(ev.acked_ue, ev.acked_tb, ev.acked_bits, slot)
        if ev.failed_ue.size:
            traffic.lost(ev.failed_ue, ev.failed_tb, ev.failed_bits, slot, "harq")
        if ev.requeue_ue.size:
            traffic.requeue(ev.requeue_ue, ev.requeue_tb, ev.requeue_bits, slot)
        if ev.fb_ue.size:
            self.la.update(ev.fb_ue, ev.fb_ack, ev.fb_first_tx)
        served = np.bincount(ev.acked_ue, weights=ev.acked_bits, minlength=n_u) if ev.acked_ue.size else np.zeros(n_u)
        return TbOutcome(n_rb, scheduled, k, new, procs, eff_db, bler, ack, ev, served)


def ewma_throughput(
    avg_bps: np.ndarray, tbs_bits: np.ndarray, served: np.ndarray, mac: Any, slot_s: float
) -> np.ndarray:
    """EWMA throughput update (``mac.tc_slots``) on the scheduled TBS or the served bits (``mac.average_on``).

    PT-BR: Atualização da vazão EWMA (``mac.tc_slots``) sobre o TBS escalonado ou os bits servidos
    (``mac.average_on``).
    """
    r = tbs_bits if mac.average_on == "scheduled" else served
    a = 1.0 / mac.tc_slots
    return (1.0 - a) * avg_bps + a * (np.asarray(r, dtype=float) / slot_s)


def qos_group(qos: Any, n_ues: int) -> np.ndarray:
    """[U] int32 traffic group of ``qos`` (zeros when the traffic model has none).

    PT-BR: [U] int32 grupo de tráfego de ``qos`` (zeros quando o modelo de tráfego não tem).
    """
    g = getattr(qos, "group", None)
    if g is None:
        return np.zeros(n_ues, dtype=np.int32)
    return np.asarray(g, dtype=np.int32)


def ue_report_fields(
    serving: np.ndarray,
    out: TbOutcome,
    alloc: Allocation,
    buffer_bits: np.ndarray,
    wideband_sinr_db: np.ndarray,
    avg_tput_bps: np.ndarray,
    group: np.ndarray,
    interrupted: np.ndarray,
) -> dict[str, Any]:
    """The ``SlotReport.ue`` fields every link reports (``docs/INTERFACES.md``).

    PT-BR: Os campos de ``SlotReport.ue`` que todo enlace reporta (``docs/INTERFACES.md``).
    """
    return {
        "serving_cell": serving,
        "n_rb": out.n_rb,
        "scheduled": out.scheduled,
        "mcs": alloc.mcs,
        "layers": alloc.layers,
        "tbs_bits": alloc.tbs_bits,
        "is_retx": alloc.is_retx,
        "ack": out.ack,
        "bler": out.bler,
        "served_bits": out.served,
        "buffer_bits": buffer_bits,
        "sinr_eff_db": out.eff_db,
        "wideband_sinr_db": wideband_sinr_db,
        "avg_tput_bps": avg_tput_bps,
        "group": group,
        "interrupted": interrupted,
    }


def pending_retx(harq: Any, slot: int, eligible: np.ndarray) -> Any:
    """Pending retransmissions of ``harq`` without those of non-eligible UEs (handover interruption).

    PT-BR: Retransmissões pendentes de ``harq`` sem as dos UEs não elegíveis (interrupção de handover).
    """
    r = harq.pending_retx(slot)
    if r.size == 0 or eligible.all():
        return r
    keep = eligible[np.asarray(r.ue, dtype=np.int64)]
    if keep.all():
        return r
    return type(r)(*(getattr(r, f.name)[keep] for f in dataclasses.fields(r)))


def flush_on_handover(harq: Any, traffic: Any, ue: np.ndarray, mode: str, slot: int) -> None:
    """HARQ of the source cell on handover (``rrm.harq_on_ho``): ``keep`` does nothing, ``drop`` requeues
    the flushed payload (PDCP-like), otherwise it is lost. Uses the optional ``harq.flush(ue)`` hook.

    PT-BR: HARQ da célula de origem no handover (``rrm.harq_on_ho``): ``keep`` não faz nada, ``drop`` reenfileira
    a carga útil esvaziada (à la PDCP), senão ele é perdido. Usa o gancho opcional ``harq.flush(ue)``.
    """
    flush = getattr(harq, "flush", None)
    if mode == "keep" or flush is None:
        return
    fu, ftb, fbits = flush(ue)
    if np.size(fu):
        if mode == "drop":
            traffic.requeue(fu, ftb, fbits, slot)
        else:
            traffic.lost(fu, ftb, fbits, slot, "handover")
