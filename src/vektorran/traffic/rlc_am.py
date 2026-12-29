"""RLC acknowledged mode (ARQ) as a traffic wrapper (kind ``traffic``, name ``rlc_am``).

Wraps any packet traffic component (``ftp3``, ``cbr``, ``voip``, ``video_ngmn``, ``xr``, ``mix``,
or a plugin built on :class:`~vektorran.traffic.queue.PacketQueue`) and replaces "a TB that
fails HARQ ``max_tx`` times is lost" by RLC AM retransmission (3GPP TS 38.322 §5.3):

* The receiving RLC entity detects the missing data when ``t-Reassembly`` expires and reports it
  in a STATUS PDU (TS 38.322 §5.2.3.2.4, §5.3.4); the transmitter then retransmits it
  (§5.3.2). Modelled as: the payload of a HARQ-failed TB is *held* and becomes available for
  retransmission ``t_reassembly_ms + status_delay_ms`` after the HARQ failure (at least the next
  slot); data pending retransmission is sent before new data (TS 38.322 §5.3.1, prioritisation
  of retransmissions over new AMD PDUs) and counts in ``buffer_bits`` and the HOL delay.
* Each segment carries its RLC retransmission count (``RETX_COUNT``, TS 38.322 §5.3.2). Data
  that fails HARQ again after ``max_retx_threshold`` RLC retransmissions is lost (reason
  ``"rlc"``, the RLC SDU = the packet, with its unsent rest) — the point where a real RLC entity
  indicates the failure to upper layers (radio link failure).
* HARQ ``requeue`` events (``harq.on_max_tx_failure = "requeue"``) and other loss reasons are
  passed to the wrapped component unchanged.
* ``groups``: with a ``mix`` inner model, only the UEs of the named traffic groups use RLC AM
  (e.g. FTP over AM, VoIP/video over UM); HARQ losses of the other UEs are passed through.

Statistics (``stats()``): the wrapped component's, with ``rlc_retx_bits`` /
``rlc_retx_segments`` (data handed to RLC retransmission), ``rlc_held_bits`` (now waiting) and
``dropped_bits_rlc`` / ``dropped_pkts_rlc`` (max retransmissions reached). Packet delays include
the ARQ delay. Wrapping ``full_buffer`` (no queue) is allowed: losses are passed through.

Simplifications: segment boundaries are the TB boundaries (no RLC PDU size / SO bookkeeping),
polling and ``t-PollRetransmit`` are not modelled (the STATUS report is assumed to arrive),
and the STATUS PDU itself takes no uplink resources.

PT-BR: Modo reconhecido do RLC (ARQ) como wrapper de tráfego (kind ``traffic``, nome ``rlc_am``).

Envolve qualquer componente de tráfego por pacotes (``ftp3``, ``cbr``, ``voip``, ``video_ngmn``, ``xr``,
``mix``, ou um plugin construído sobre :class:`~vektorran.traffic.queue.PacketQueue`) e substitui "um TB que
falha ``max_tx`` vezes no HARQ é perdido" pela retransmissão RLC AM (3GPP TS 38.322 §5.3):

* A entidade RLC receptora detecta os dados faltantes quando o ``t-Reassembly`` expira e os reporta numa STATUS
  PDU (TS 38.322 §5.2.3.2.4, §5.3.4); o transmissor então os retransmite (§5.3.2). Modelado assim: a carga útil de
  um TB que falhou no HARQ fica *retido* e se torna disponível para retransmissão
  ``t_reassembly_ms + status_delay_ms`` após a falha de HARQ (no mínimo no slot seguinte); dados pendentes de
  retransmissão são enviados antes dos dados novos (TS 38.322 §5.3.1, prioridade das retransmissões sobre novas
  AMD PDUs) e contam em ``buffer_bits`` e no atraso HOL.
* Cada segmento carrega a sua contagem de retransmissões RLC (``RETX_COUNT``, TS 38.322 §5.3.2). Dados que
  falham de novo no HARQ após ``max_retx_threshold`` retransmissões RLC são perdidos (motivo ``"rlc"``, a SDU
  RLC = o pacote, com o seu resto não enviado) — o ponto em que uma entidade RLC real indica a falha às
  camadas superiores (falha de enlace de rádio).
* Eventos ``requeue`` do HARQ (``harq.on_max_tx_failure = "requeue"``) e outros motivos de perda são passados ao
  componente envolvido sem alteração.
* ``groups``: com um modelo interno ``mix``, apenas os UEs dos grupos de tráfego nomeados usam RLC AM (p.ex. FTP
  sobre AM, VoIP/vídeo sobre UM); as perdas de HARQ dos outros UEs são repassadas.

Estatísticas (``stats()``): as do componente envolvido, com ``rlc_retx_bits`` / ``rlc_retx_segments`` (dados
entregues à retransmissão RLC), ``rlc_held_bits`` (aguardando agora) e ``dropped_bits_rlc`` /
``dropped_pkts_rlc`` (máximo de retransmissões atingido). Os atrasos de pacote incluem o atraso do ARQ.
Envolver ``full_buffer`` (sem fila) é permitido: as perdas são repassadas.

Simplificações: as fronteiras dos segmentos são as fronteiras dos TBs (sem contabilidade de tamanho de PDU RLC
/ SO), polling e ``t-PollRetransmit`` não são modelados (supõe-se que o relatório STATUS chega), e a própria
STATUS PDU não ocupa recursos de enlace de subida (UL).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from vektorran.core import registry
from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import Layout, QosArrays, SlotReport, SystemInfo
from vektorran.core.registry import register
from vektorran.traffic.queue import PacketQueue

if TYPE_CHECKING:  # pragma: no cover
    from vektorran.core.interfaces import Traffic

    class _TrafficComponent(Component, Traffic):
        """Static type of the wrapped model: a component that implements the Traffic Protocol.

        PT-BR: Tipo estático do modelo envolvido: um componente que implementa o Protocol Traffic.
        """


class InnerTraffic(BaseModel):
    """The wrapped traffic component.

    PT-BR: O componente de tráfego envolvido.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field("ftp3", description="Registered traffic component to wrap.")
    params: dict[str, Any] = Field(default_factory=dict, description="Its parameters.")

    @field_validator("name")
    @classmethod
    def _not_self(cls, v: str) -> str:
        if v == "rlc_am":
            raise ValueError("rlc_am cannot wrap itself")
        return v


@register(
    "traffic",
    "rlc_am",
    summary="RLC AM (ARQ) wrapper: HARQ-failed data is retransmitted after t-Reassembly, up to maxRetxThreshold.",
    summary_pt=(
        "Camada RLC AM (ARQ) (wrapper): dados com falha de HARQ são "
        "retransmitidos após o t-Reassembly, até maxRetxThreshold."
    ),
    description=__doc__ or "",
    references=[
        "3GPP TS 38.322 V16 §5.2.3 (AM receive/t-Reassembly), §5.3.1–5.3.4 (ARQ, RETX_COUNT, STATUS)",
        "3GPP TS 38.331 RLC-Config (t-Reassembly ms0..ms200, maxRetxThreshold t1..t32)",
    ],
    status="tested",
    version="1.0.0",
    author="VektorRAN contributors",
    examples=[
        {"inner": {"name": "ftp3", "params": {"file_size_bytes": 20000, "lambda_per_s": 20.0}}},
        {"inner": {"name": "cbr", "params": {"size_bytes": 200, "period_ms": 1.0}}, "t_reassembly_ms": 0.0},
        {"inner": {"name": "full_buffer"}},
    ],
)
class RlcAmTraffic(Component):
    """RLC AM wrapper around another traffic component (see module docstring).

    PT-BR: Wrapper RLC AM em torno de outro componente de tráfego (ver a docstring do módulo).
    """

    class Params(ParamsModel):
        inner: InnerTraffic = Field(
            default_factory=InnerTraffic,
            description="Wrapped traffic component.",
            json_schema_extra={"description_pt": "Componente de tráfego envolvido."},
        )
        t_reassembly_ms: float = Field(
            35.0,
            ge=0,
            description="Receiver t-Reassembly (TS 38.331 RLC-Config; 35 ms = default RLC config, §9.2.1).",
            json_schema_extra={
                "unit": "ms",
                "description_pt": (
                    "t-Reassembly do receptor (TS 38.331 RLC-Config; 35 ms = configuração RLC padrão, §9.2.1)."
                ),
            },
        )
        status_delay_ms: float = Field(
            0.0,
            ge=0,
            description="Extra delay of the STATUS PDU (UL transmission/processing).",
            json_schema_extra={
                "unit": "ms",
                "description_pt": "Atraso extra da STATUS PDU (transmissão/processamento no UL).",
            },
        )
        max_retx_threshold: int = Field(
            8,
            ge=0,
            description="maxRetxThreshold (TS 38.331: 1,2,3,4,6,8,16,32; 0 = no ARQ). Default t8.",
            json_schema_extra={
                "description_pt": "maxRetxThreshold (TS 38.331: 1,2,3,4,6,8,16,32; 0 = sem ARQ). Padrão t8."
            },
        )
        groups: tuple[str, ...] | None = Field(
            None,
            description="Traffic groups of a 'mix' inner model that use RLC AM (None: every UE).",
            json_schema_extra={
                "description_pt": ("Grupos de tráfego de um modelo interno 'mix' que usam RLC AM (None: todos os UEs).")
            },
        )

    params: Params

    def __init__(self, params: Any = None, **overrides: Any):
        super().__init__(params, **overrides)
        spec = self.params.inner
        self.inner = cast("_TrafficComponent", registry.create("traffic", spec.name, dict(spec.params)))
        self._tx_slot = _accepts_tx_slot(self.inner)

    # ------------------------------------------------------------------ lifecycle / ciclo de vida
    def bind(self, layout: Layout) -> None:
        super().bind(layout)
        self.inner.bind(layout)

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        self.inner.reset(info)
        self._delay_slots = max(
            1,
            math.ceil((self.params.t_reassembly_ms + self.params.status_delay_ms) * 1e-3 / info.slot_duration_s - 1e-9),
        )
        self.rlc_lost_bits = np.zeros(info.n_ues)
        self._am_ue: np.ndarray | None = None

    def _am_mask(self) -> np.ndarray | None:
        """[U] bool: UEs in AM (None = every UE).

        PT-BR: [U] bool: UEs em AM (None = todos os UEs).
        """
        names = self.params.groups
        if names is None:
            return None
        if self._am_ue is None:
            specs = getattr(self.inner, "specs", None)
            group = getattr(self.inner, "group", None)
            if specs is None or group is None:
                raise ValueError("rlc_am 'groups' needs a grouped inner model (traffic 'mix')")
            known = [g.name for g in specs]
            bad = set(names) - set(known)
            if bad:
                raise ValueError(f"rlc_am: unknown traffic groups {sorted(bad)} (inner groups: {known})")
            ids = [i for i, n in enumerate(known) if n in names]
            self._am_ue = np.isin(np.asarray(group), ids)
        return self._am_ue

    def observe(self, report: SlotReport) -> None:
        self.inner.observe(report)

    @property
    def queue(self) -> PacketQueue | None:
        q = getattr(self.inner, "queue", None)
        return q if isinstance(q, PacketQueue) else None

    def __getattr__(self, name: str) -> Any:  # extra API of the wrapped model (group, summary_by_group, ...)
        # PT: API extra do modelo envolvido (group, summary_by_group, ...)
        inner = self.__dict__.get("inner")
        if inner is None or name.startswith("__"):
            raise AttributeError(name)
        return getattr(inner, name)

    # ------------------------------------------------------------------ Traffic protocol / protocolo Traffic
    def arrive(self, slot: int, t_s: float, dt_s: float, rng: np.random.Generator) -> None:
        self.inner.arrive(slot, t_s, dt_s, rng)
        q = self.queue
        if q is not None:
            q.tick(slot)  # idempotent (drop_expired already ticks); robust for other inner models
            # PT: idempotente (drop_expired já avança o relógio); robusto para outros modelos internos

    def buffer_bits(self) -> np.ndarray:
        return self.inner.buffer_bits()

    def hol_delay_s(self, t_s: float) -> np.ndarray:
        return self.inner.hol_delay_s(t_s)

    def deadline_remaining_s(self, t_s: float) -> np.ndarray:
        return self.inner.deadline_remaining_s(t_s)

    def qos(self) -> QosArrays:
        return self.inner.qos()

    def pull(self, bits: np.ndarray, slot: int, tb_id: np.ndarray) -> np.ndarray:
        return self.inner.pull(bits, slot, tb_id)

    def delivered(
        self, ue: np.ndarray, tb_id: np.ndarray, bits: np.ndarray, slot: int, tx_slot: np.ndarray | None = None
    ) -> None:
        if self._tx_slot and tx_slot is not None:
            self.inner.delivered(ue, tb_id, bits, slot, tx_slot=tx_slot)
        else:
            self.inner.delivered(ue, tb_id, bits, slot)

    def lost(self, ue: np.ndarray, tb_id: np.ndarray, bits: np.ndarray, slot: int, reason: str) -> None:
        q = self.queue
        if reason != "harq" or q is None or self.params.max_retx_threshold <= 0:
            self.inner.lost(ue, tb_id, bits, slot, reason)
            return
        ue, tb_id, bits = np.asarray(ue), np.asarray(tb_id), np.asarray(bits)
        am = self._am_mask()
        if am is not None:
            sel = am[ue]
            if not sel.all():
                self.inner.lost(ue[~sel], tb_id[~sel], bits[~sel], slot, reason)
                ue, tb_id = ue[sel], tb_id[sel]
            if ue.size == 0:
                return
        _, gone = q.arq_hold(ue, tb_id, slot, slot + self._delay_slots, self.params.max_retx_threshold)
        self.rlc_lost_bits += gone

    def requeue(self, ue: np.ndarray, tb_id: np.ndarray, bits: np.ndarray, slot: int) -> None:
        self.inner.requeue(ue, tb_id, bits, slot)

    def stats(self) -> dict[str, np.ndarray]:
        out = dict(self.inner.stats())
        if self.queue is None and self.info is not None:
            z = np.zeros(self.info.n_ues)
            out.setdefault("rlc_retx_bits", z)
            out.setdefault("rlc_retx_segments", z.astype(np.int64))
            out.setdefault("rlc_held_bits", z)
        return out


def _accepts_tx_slot(obj: Any) -> bool:
    import inspect

    try:
        sig = inspect.signature(obj.delivered)
    except (TypeError, ValueError):
        return False
    return "tx_slot" in sig.parameters or any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values())
