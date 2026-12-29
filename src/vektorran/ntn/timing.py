"""NTN timing: K_offset on the HARQ and CSI loops and HARQ feedback disabling.

The long UE ↔ gNB round trip of a satellite link (TR 38.821 §5.3.2; e.g. 25.77 ms for LEO-600 with a
transparent payload, both links at 10° elevation; 541.46 ms for GEO) is absorbed by the cell-specific
offset ``K_offset`` (TS 38.300 §16.14.2, TS 38.213 §9.2.3): every DL→UL timing relation is extended by
it, so that the UE, which transmits ahead by its timing advance, still has time to answer.

* ``harq/nr_ntn`` (on ``harq/nr``): the HARQ-ACK of a PDSCH sent in slot ``t`` reaches the gNB in
  ``t + K1 + K_offset`` (TS 38.213 §9.2.3), on the first UL slot from there with TDD; a PUSCH
  retransmission needs ``K2 + K_offset`` after its grant (TS 38.214 §6.1.2.1). ``feedback_disabled``
  turns the HARQ feedback off for some or all processes (TS 38.321 §5.3.2, Rel-17
  ``downlinkHARQ-FeedbackDisabled``; TR 38.821 §6.2.1.1/§7.2.1.1): such a process is free in the next
  slot, has a single transmission (the residual error is left to RLC: ``on_max_tx_failure``), and gives
  no ACK/NACK to the link adaptation (no OLLA update). The NTN extension to 32 processes is
  ``n_processes: 32``.
* ``csi/ntn_delayed`` (wraps any CSI model): a CSI report measured in slot ``t`` reaches the gNB
  ``K_offset`` slots later than with the base model (the CSI reference resource keeps its relation to the
  report slot, which is shifted by K_offset), so the CSI age grows by the RTT.

``k_offset_slots: None`` computes ``K_offset = ⌈RTT_max / T_slot⌉`` from the bound layout: the largest
service-link slant range of the dropped UEs (:mod:`vektorran.ntn.geometry`), plus the feeder link for
a transparent payload (gateway at ``feeder_elevation_deg``, default 10° as in TR 38.821 §5.3.2), so the
offset covers the worst UE of the cell, as a cell-specific K_offset must.

PT-BR: Temporização NTN: K_offset nos laços de HARQ e de CSI e desabilitação do feedback de HARQ.

O longo tempo de ida e volta UE ↔ gNB de um enlace de satélite (TR 38.821 §5.3.2; p.ex. 25,77 ms para LEO-600 com
carga útil transparente, os dois enlaces a 10° de elevação; 541,46 ms para GEO) é absorvido pelo offset específico da
célula ``K_offset`` (TS 38.300 §16.14.2, TS 38.213 §9.2.3): toda relação de temporização DL→UL é estendida por ele,
de modo que o UE, que transmite adiantado pelo seu timing advance, ainda tenha tempo de responder.

* ``harq/nr_ntn`` (sobre ``harq/nr``): o HARQ-ACK de um PDSCH enviado no slot ``t`` chega ao gNB em
  ``t + K1 + K_offset`` (TS 38.213 §9.2.3), no primeiro slot UL a partir daí com TDD; uma retransmissão de PUSCH
  precisa de ``K2 + K_offset`` após o seu grant (TS 38.214 §6.1.2.1). ``feedback_disabled`` desliga o feedback de
  HARQ de alguns ou de todos os processos (TS 38.321 §5.3.2, ``downlinkHARQ-FeedbackDisabled`` da Rel-17;
  TR 38.821 §6.2.1.1/§7.2.1.1): tal processo fica livre no slot seguinte, tem uma única transmissão (o erro
  residual fica para o RLC: ``on_max_tx_failure``) e não dá ACK/NACK à adaptação de enlace (sem atualização do
  OLLA). A extensão NTN para 32 processos é ``n_processes: 32``.
* ``csi/ntn_delayed`` (envolve qualquer modelo de CSI): um relatório de CSI medido no slot ``t`` chega ao gNB
  ``K_offset`` slots mais tarde que com o modelo base (o recurso de referência da CSI mantém a sua relação com o
  slot do relatório, que é deslocado por K_offset), então a idade da CSI cresce com o RTT.

``k_offset_slots: None`` calcula ``K_offset = ⌈RTT_max / T_slot⌉`` a partir do layout ligado: a maior distância
oblíqua do enlace de serviço dos UEs distribuídos (:mod:`vektorran.ntn.geometry`), mais o enlace de alimentação
para uma carga útil transparente (gateway em ``feeder_elevation_deg``, padrão 10° como na TR 38.821 §5.3.2), de
modo que o offset cobre o pior UE da célula, como um K_offset específico da célula deve.
"""

from __future__ import annotations

import dataclasses
from collections import deque
from typing import Any, Literal, cast

import numpy as np
from pydantic import Field

from vektorran.core import registry
from vektorran.core.component import Component, ParamsModel, accepts
from vektorran.core.interfaces import Csi, CsiReport, HarqEvents, Layout, SinrMeasurement, SystemInfo
from vektorran.core.registry import register
from vektorran.ntn import geometry as geo
from vektorran.phy.harq_nr import _WAIT_FB, NrHarq

Payload = Literal["transparent", "regenerative"]

_REFS = [
    "3GPP TS 38.300 V17 §16.14.2 (NTN timing relationships, K_offset)",
    "3GPP TS 38.213 V17 §9.2.3 (PDSCH-to-HARQ-ACK timing with K_offset)",
    "3GPP TS 38.214 V17 §6.1.2.1 (PUSCH timing K2 + K_offset)",
    "3GPP TS 38.321 V17 §5.3.2 (HARQ feedback disabled per process)",
    "3GPP TR 38.821 V16.2.0 §5.3.2 (round-trip delays), §6.2.1.1, §7.2.1.1 (HARQ for NTN)",
]


def max_rtt_s(
    layout: Layout | None,
    payload: str = "transparent",
    feeder_elevation_deg: float = 10.0,
    feeder_length_m: float | None = None,
) -> float:
    """Largest UE ↔ gNB round-trip time [s] of the UEs of ``layout`` (satellites = cell positions).

    PT-BR: Maior tempo de ida e volta UE ↔ gNB [s] dos UEs de ``layout`` (satélites = posições das células).
    """
    if layout is None or np.shape(layout.cell_pos_m)[0] == 0:
        return 0.0
    cp = np.asarray(layout.cell_pos_m, dtype=float)
    h = float(np.max(cp[:, 2]))
    up = np.asarray(layout.ue_pos_m, dtype=float)
    if up.shape[0]:
        slant = float(np.max(geo.layout_geometry(cp, up)[0]))
    else:
        slant = h
    return float(geo.rtt_s(slant, h, payload, feeder_elevation_deg, feeder_length_m))


def _k_offset(
    k: int | None, layout: Layout | None, info: SystemInfo, payload: str, f_elev: float, f_km: float | None
) -> int:
    if k is not None:
        return int(k)
    rtt = max_rtt_s(layout, payload, f_elev, None if f_km is None else 1e3 * f_km)
    return geo.k_offset_slots(rtt, info.slot_duration_s)


class _TimingFields(ParamsModel):
    k_offset_slots: int | None = Field(
        None, ge=0, le=2048, description="K_offset (None: ⌈RTT_max / T_slot⌉ from the bound layout).",
        json_schema_extra={
            "unit": "slot",
            "description_pt": "K_offset (None: ⌈RTT_max / T_slot⌉ a partir do layout associado).",
        },
    )  # fmt: skip
    payload: Payload = Field(
        "transparent",
        description="Satellite payload (transparent adds the feeder link).",
        json_schema_extra={
            "description_pt": "Carga útil (payload) do satélite (o transparente acrescenta o enlace de alimentação)."
        },
    )
    feeder_elevation_deg: float = Field(
        10.0, ge=0.0, le=90.0, description="Gateway elevation of the feeder link (transparent payload).",
        json_schema_extra={
            "unit": "deg",
            "description_pt": "Elevação do gateway do enlace de alimentação (carga útil transparente).",
        },
    )  # fmt: skip
    feeder_length_km: float | None = Field(
        None,
        ge=0,
        description="Feeder-link length override (transparent payload).",
        json_schema_extra={
            "unit": "km",
            "description_pt": "Substitui o comprimento do enlace de alimentação (carga útil transparente).",
        },
    )


# ============================================================================ HARQ
@register(
    "harq",
    "nr_ntn",
    summary="NR HARQ for NTN: HARQ-ACK delay K1 + K_offset (auto from the satellite RTT), PUSCH retx K2 + K_offset, "
    "HARQ feedback disabled per process (TR 38.821 §6.2/§7.2).",
    summary_pt=(
        "HARQ do NR para NTN: atraso do HARQ-ACK K1 + K_offset (automático a partir do "
        "RTT do satélite), retx PUSCH K2 + K_offset, realimentação HARQ desabilitada por "
        "processo (TR 38.821 §6.2/§7.2)."
    ),
    description=__doc__ or "",
    references=_REFS,
    status="tested",
    author="VektorRAN contributors",
    examples=[
        {"k_offset_slots": 8},
        {"feedback_disabled": "all"},
        {"feedback_disabled": [0, 1, 2, 3], "n_processes": 8, "k_offset_slots": 4},
        {"payload": "regenerative", "n_processes": 32},
    ],
)
class NrNtnHarq(NrHarq):
    """``harq/nr`` with NTN timing (see module docstring).

    PT-BR: ``harq/nr`` com a temporização NTN (ver a docstring do módulo).
    """

    class Params(NrHarq.Params, _TimingFields):
        feedback_disabled: Literal["none", "all"] | list[int] = Field(
            "none",
            description="HARQ processes without HARQ feedback: none, all or a list of process ids.",
            json_schema_extra={
                "description_pt": ("Processos HARQ sem realimentação HARQ: none, all ou uma lista de ids de processo.")
            },
        )

    params: Params

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        p = self.params
        self.k_offset = _k_offset(
            p.k_offset_slots, self.layout, info, p.payload, p.feeder_elevation_deg, p.feeder_length_km
        )
        dis = np.zeros(p.n_processes, dtype=bool)
        if p.feedback_disabled == "all":
            dis[:] = True
        elif isinstance(p.feedback_disabled, list):
            ids = np.asarray(p.feedback_disabled, dtype=np.int64)
            if ids.size and (int(np.min(ids)) < 0 or int(np.max(ids)) >= p.n_processes):
                raise ValueError("feedback_disabled: process ids must be in [0, n_processes)")
            dis[ids] = True
        self.feedback_off = dis

    @property
    def k2(self) -> int:
        return super().k2 + int(getattr(self, "k_offset", 0))

    def _fb_slots(self, slot: int, n: int) -> np.ndarray:
        if self._link == "ul":
            return super()._fb_slots(slot, n)
        k = slot + self.params.k1_slots + self.k_offset
        if self._timing is None:
            return np.full(n, k, dtype=np.int64)
        return np.full(n, int(self._timing.next_ul(k)), dtype=np.int64)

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
        out = super().register_tx(slot, ue, proc, tb_id, tbs_bits, payload_bits, mcs, rbs, layers, is_new, modcod)
        if self.feedback_off.any():
            u = np.asarray(ue, dtype=np.int64)
            sel = (out >= 0) & self.feedback_off[np.clip(out, 0, None)]
            # no feedback: the outcome is final in the decoding slot / PT: sem feedback: o resultado é final no slot
            self.fb_slot[u[sel], out[sel]] = slot
        return out

    def _mature(self, slot: int) -> HarqEvents:
        off = self.feedback_off
        if not off.any():
            return super()._mature(slot)
        u, p = np.nonzero((self.state == _WAIT_FB) & (self.fb_slot <= slot))
        order = np.lexsort((p, u))
        u, p = u[order], p[order]
        nf = off[p]
        # a process without feedback is never retransmitted: its NACK is final
        # PT: um processo sem feedback nunca é retransmitido: o seu NACK é final
        nack = nf & ~self.ack[u, p]
        self.n_tx[u[nack], p[nack]] = np.maximum(self.n_tx[u[nack], p[nack]], self.params.max_tx)
        ev = super()._mature(slot)
        if ev.fb_ue.size == u.size and nf.any():
            keep = ~nf
            ev = dataclasses.replace(ev, fb_ue=ev.fb_ue[keep], fb_ack=ev.fb_ack[keep], fb_first_tx=ev.fb_first_tx[keep])
        # free in the next slot / PT: livre no slot seguinte
        self.ready_slot[u[nf], p[nf]] = np.minimum(self.ready_slot[u[nf], p[nf]], slot + 1)
        return ev


# ============================================================================ CSI
@register(
    "csi",
    "ntn_delayed",
    summary="Wraps a CSI model and delays its reports by K_offset (auto from the satellite RTT): the CSI age grows "
    "with the NTN round trip (TS 38.300 §16.14.2).",
    summary_pt=(
        "Envolve um modelo de CSI e atrasa seus relatórios em K_offset (automático a "
        "partir do RTT do satélite): a idade da CSI cresce com o tempo de ida e volta em "
        "NTN (TS 38.300 §16.14.2)."
    ),
    description=__doc__ or "",
    references=_REFS[:2],
    status="tested",
    author="VektorRAN contributors",
    examples=[
        {"base": {"name": "ideal", "params": {"delay_slots": 1}}, "k_offset_slots": 3},
        {"base": {"name": "cqi", "params": {"period_slots": 5}}, "extra_delay_slots": 1},
    ],
)
class NtnDelayedCsi(Component):
    """Base CSI model + K_offset report delay.

    PT-BR: Modelo de CSI base + atraso K_offset dos relatórios.
    """

    class Params(_TimingFields):
        base: dict[str, Any] = Field(
            default_factory=lambda: {"name": "cqi", "params": {}},
            description="Base CSI model {name, params}.",
            json_schema_extra={"description_pt": "Modelo de CSI base {name, params}."},
        )
        extra_delay_slots: int = Field(
            0,
            ge=0,
            le=64,
            description="Delay added on top of K_offset.",
            json_schema_extra={"unit": "slot", "description_pt": "Atraso somado ao K_offset."},
        )

    params: Params

    def __init__(self, params: Any = None, **overrides: Any):
        super().__init__(params, **overrides)
        b = self.params.base
        self.base = cast(Csi, registry.create("csi", b.get("name", "cqi"), b.get("params") or {}))
        self._base_rng = accepts(self.base.measure, "rng")

    def bind(self, layout: Layout) -> None:
        super().bind(layout)
        cast(Component, self.base).bind(layout)

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        cast(Component, self.base).reset(info)
        p = self.params
        k = _k_offset(p.k_offset_slots, self.layout, info, p.payload, p.feeder_elevation_deg, p.feeder_length_km)
        self.delay_slots = k + p.extra_delay_slots
        self._pending: deque[tuple[int, SinrMeasurement]] = deque()

    def observe(self, report: Any) -> None:
        cast(Component, self.base).observe(report)

    def set_duplex(self, duplex: Any, link: str = "dl") -> None:
        fn = getattr(self.base, "set_duplex", None)
        if callable(fn):
            fn(duplex, link=link)

    def measuring(self, slot: int) -> np.ndarray:
        fn = getattr(self.base, "measuring", None)
        if callable(fn):
            return np.asarray(fn(slot + self.delay_slots), dtype=np.int64)
        assert self.info is not None
        return np.arange(self.info.n_ues, dtype=np.int64)

    def invalidate(self, ue: np.ndarray) -> None:
        fn = getattr(self.base, "invalidate", None)
        if callable(fn):
            fn(ue)

    def measure(self, slot: int, meas: SinrMeasurement, rng: Any = None) -> None:
        d = self.delay_slots
        # the base model sees the measurement d slots later, as if made then: its own delay applies on top
        # PT: o modelo base vê a medição d slots depois, como se feita então: o seu próprio atraso se soma
        self._pending.append((slot + d, dataclasses.replace(meas, slot=slot + d)))
        while self._pending and self._pending[0][0] <= slot:
            t, m = self._pending.popleft()
            if self._base_rng:
                # mypy: optional keyword, checked by accepts(); not in the Csi Protocol
                # PT: mypy: palavra-chave opcional, verificada por accepts(); fora do Protocol Csi
                self.base.measure(t, m, rng=rng)  # type: ignore[call-arg]
            else:
                self.base.measure(t, m)

    def available(self, slot: int) -> CsiReport:
        rep = self.base.available(slot)
        if self.delay_slots == 0:
            return rep
        valid = np.asarray(rep.valid, dtype=bool)
        age = np.where(valid, np.asarray(rep.age_slots, dtype=np.int64) + self.delay_slots, rep.age_slots)
        return dataclasses.replace(rep, age_slots=age)
