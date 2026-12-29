"""Buffer status at the gNB (kind ``bsr``, ``docs/specs/uplink.md`` §7).

The UL scheduler cannot see the UE buffers; it sees what the UEs reported (TS 38.321 §5.4.5
buffer status reporting, §5.4.4 scheduling request):

* ``ideal``: the gNB knows every UE buffer exactly and instantly (upper bound).
* ``periodic``: a periodic BSR every ``period_slots`` (periodicBSR-Timer) and a *regular* BSR
  when data arrives at a UE whose known buffer is 0 — the UE first waits for its next SR
  opportunity (``sr_period_slots``), the gNB answers with a grant after ``sr_grant_delay_slots``
  and the BSR is usable ``delay_slots`` later. The value is the buffer at the trigger,
  quantized with the 5-bit Short BSR table (TS 38.321 Table 6.1.3.1-1: the gNB takes the upper
  bound of the reported interval; index 31, "> 150 000 bytes", is treated as unbounded). On
  delivery the gNB subtracts what it granted since the trigger; every new-data grant decrements
  the known buffer immediately.

PT-BR: Estado de buffer no gNB (kind ``bsr``, ``docs/specs/uplink.md`` §7).

O escalonador de UL não vê os buffers dos UEs; ele vê o que os UEs reportaram (TS 38.321 §5.4.5 buffer status
reporting, §5.4.4 scheduling request):

* ``ideal``: o gNB conhece todo buffer de UE exatamente e na hora (limite superior).
* ``periodic``: um BSR periódico a cada ``period_slots`` (periodicBSR-Timer) e um BSR *regular* quando chegam
  dados a um UE cujo buffer conhecido é 0 — o UE primeiro espera a sua próxima oportunidade de SR
  (``sr_period_slots``), o gNB responde com um grant após ``sr_grant_delay_slots`` e o BSR fica utilizável
  ``delay_slots`` depois. O valor é o buffer no gatilho, quantizado com a tabela Short BSR de 5 bits (TS 38.321
  Tabela 6.1.3.1-1: o gNB usa o limite superior do intervalo reportado; o índice 31, "> 150 000 bytes", é tratado
  como ilimitado). Na entrega o gNB subtrai o que concedeu desde o gatilho; todo grant de dados novos decrementa
  o buffer conhecido imediatamente.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import SystemInfo
from vektorran.core.registry import register

#: Upper bound [bytes] of Short BSR indices 0..30 (TS 38.321 Table 6.1.3.1-1); index 31 is "> 150 000".
# PT: Limite superior [bytes] dos índices 0..30 do Short BSR (TS 38.321 Tabela 6.1.3.1-1); o índice 31 é
# "> 150 000".
SHORT_BSR_BYTES: np.ndarray = np.array(
    [0, 10, 14, 20, 28, 38, 53, 74, 102, 142, 198, 276, 384, 535, 745, 1038, 1446, 2014, 2806, 3909,
     5446, 7587, 10570, 14726, 20516, 28581, 39818, 55474, 77284, 107669, 150000],
    dtype=np.float64,
)  # fmt: skip
SHORT_BSR_BYTES.flags.writeable = False


def short_bsr_index(buffer_bits: np.ndarray) -> np.ndarray:
    """[U] Short BSR index 0..31 of a buffer in bits (smallest index whose bound covers it).

    PT-BR: [U] índice Short BSR 0..31 de um buffer em bits (menor índice cujo limite o cobre).
    """
    b = np.ceil(np.asarray(buffer_bits, dtype=float) / 8.0)
    b = np.where(np.isfinite(b), b, np.inf)
    return np.searchsorted(SHORT_BSR_BYTES, b, side="left").astype(np.int64)


def short_bsr_bits(buffer_bits: np.ndarray) -> np.ndarray:
    """[U] value the gNB assumes after a Short BSR: upper bound of the interval, in bits (``inf``
    for index 31).

    PT-BR: [U] valor que o gNB supõe após um Short BSR: limite superior do intervalo, em bits (``inf`` para o
    índice 31).
    """
    idx = short_bsr_index(buffer_bits)
    top = SHORT_BSR_BYTES.size
    return np.where(idx >= top, np.inf, SHORT_BSR_BYTES[np.minimum(idx, top - 1)] * 8.0)


@register(
    "bsr",
    "ideal",
    summary="The gNB knows every UE buffer exactly and without delay (upper bound of BSR modelling).",
    summary_pt="O gNB conhece o buffer de cada UE com exatidão e sem atraso (limite superior da modelagem de BSR).",
    references=["3GPP TS 38.321 V17 §5.4.5 (buffer status reporting)"],
    status="tested",
    author="VektorRAN contributors",
)
class IdealBsr(Component):
    """Known buffer = actual buffer minus the grants of the current slot.

    PT-BR: Buffer conhecido = buffer real menos os grants do slot atual.
    """

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        self.known = np.zeros(info.n_ues)

    def update(self, slot: int, buffer_bits: np.ndarray) -> None:
        self.known = np.array(buffer_bits, dtype=float)

    def known_bits(self, slot: int) -> np.ndarray:
        return self.known

    def granted(self, ue: np.ndarray, bits: np.ndarray) -> None:
        ue = np.asarray(ue, dtype=np.int64)
        if ue.size:
            np.subtract.at(self.known, ue, np.asarray(bits, dtype=float))
            self.known[ue] = np.maximum(self.known[ue], 0.0)


@register(
    "bsr",
    "periodic",
    summary="Periodic + SR-triggered regular BSR with delay and Short-BSR quantization (TS 38.321).",
    summary_pt="BSR regular periódico + disparado por SR, com atraso e quantização de Short BSR (TS 38.321).",
    description=(
        "Periodic BSR every period_slots (UE u at slots with (slot - u) mod period = 0); regular BSR when data "
        "arrives with a known buffer of 0: next SR opportunity (period sr_period_slots, offset u) + "
        "sr_grant_delay_slots; every report usable delay_slots after it is sent. Values quantized with the "
        "Short BSR table (TS 38.321 Table 6.1.3.1-1, upper bound, index 31 = unbounded) or exact ('none'). "
        "Grants decrement the known buffer at once; a delivered report subtracts the grants since its trigger."
    ),
    references=[
        "3GPP TS 38.321 V17 §5.4.4 (scheduling request), §5.4.5 (buffer status reporting), §6.1.3.1 and "
        "Table 6.1.3.1-1 (Short BSR format)",
        "3GPP TS 38.331 BSR-Config (periodicBSR-Timer), SchedulingRequestResourceConfig (periodicity)",
    ],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"period_slots": 10, "delay_slots": 4}, {"quantization": "none", "sr_period_slots": 1}],
)
class PeriodicBsr(Component):
    """BSR with periodic/regular triggers, SR latency, report delay and quantization.

    PT-BR: BSR com gatilhos periódico/regular, latência de SR, atraso do relatório e quantização.
    """

    class Params(ParamsModel):
        period_slots: int = Field(
            10,
            ge=1,
            le=20480,
            description="periodicBSR-Timer.",
            json_schema_extra={"description_pt": "periodicBSR-Timer.", "unit": "slot"},
        )
        delay_slots: int = Field(
            4,
            ge=0,
            le=64,
            description="Report sent → usable by the scheduler.",
            json_schema_extra={
                "description_pt": "Do envio do relatório até poder ser usado pelo escalonador.",
                "unit": "slot",
            },
        )
        sr_period_slots: int = Field(
            10,
            ge=1,
            le=640,
            description="SR opportunity periodicity.",
            json_schema_extra={"description_pt": "Periodicidade das oportunidades de SR.", "unit": "slot"},
        )
        sr_grant_delay_slots: int = Field(
            4,
            ge=0,
            le=64,
            description="SR received → grant for the BSR.",
            json_schema_extra={"description_pt": "Da recepção do SR até a concessão para o BSR.", "unit": "slot"},
        )
        quantization: Literal["short", "none"] = Field(
            "short",
            description="Short BSR table or exact value.",
            json_schema_extra={"description_pt": "Tabela de Short BSR ou valor exato."},
        )

    params: Params

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        n = info.n_ues
        self.known = np.zeros(n)
        self.granted_total = np.zeros(n)
        self.pend_slot = np.full(n, -1, dtype=np.int64)
        self.pend_value = np.zeros(n)
        self.pend_granted = np.zeros(n)
        self._u = np.arange(n)

    def _quant(self, bits: np.ndarray) -> np.ndarray:
        return short_bsr_bits(bits) if self.params.quantization == "short" else np.asarray(bits, dtype=float)

    def update(self, slot: int, buffer_bits: np.ndarray) -> None:
        p = self.params
        buf = np.asarray(buffer_bits, dtype=float)
        # delivery of pending reports
        # PT: entrega dos relatórios pendentes
        due = (self.pend_slot >= 0) & (self.pend_slot <= slot)
        if due.any():
            since = self.granted_total[due] - self.pend_granted[due]
            self.known[due] = np.maximum(self.pend_value[due] - since, 0.0)
            self.pend_slot[due] = -1
        # periodic trigger (per-UE offset spreads the reports)
        # PT: gatilho periódico (o offset por UE espalha os relatórios)
        # A report already in flight is not replaced (one pending report per UE), except that an
        # in-flight empty report does not block the regular trigger below.
        # PT: Um relatório já em trânsito não é substituído (um relatório pendente por UE), exceto que um relatório
        # PT: vazio em
        # PT: trânsito não bloqueia o gatilho regular abaixo.
        free = self.pend_slot < 0
        per = ((slot - self._u) % p.period_slots == 0) & free
        # regular trigger: new data, gNB believes the buffer is empty, no non-empty report pending -> SR
        # PT: gatilho regular: dados novos, o gNB acredita que o buffer está vazio, nenhum relatório não vazio
        # PT: pendente -> SR
        reg = (buf > 0) & (self.known <= 0) & (free | (self.pend_value <= 0)) & ~per
        if per.any():
            self.pend_slot[per] = slot + p.delay_slots
            self.pend_value[per] = self._quant(buf[per])
            self.pend_granted[per] = self.granted_total[per]
        if reg.any():
            wait = (self._u[reg] - slot) % p.sr_period_slots
            self.pend_slot[reg] = slot + wait + p.sr_grant_delay_slots + p.delay_slots
            self.pend_value[reg] = self._quant(buf[reg])
            self.pend_granted[reg] = self.granted_total[reg]
        # zero-delay reports are usable in the same slot
        # PT: relatórios com atraso zero são utilizáveis no mesmo slot
        now = (self.pend_slot >= 0) & (self.pend_slot <= slot)
        if now.any():
            self.known[now] = self.pend_value[now]
            self.pend_slot[now] = -1

    def known_bits(self, slot: int) -> np.ndarray:
        return self.known

    def granted(self, ue: np.ndarray, bits: np.ndarray) -> None:
        ue = np.asarray(ue, dtype=np.int64)
        if ue.size == 0:
            return
        b = np.asarray(bits, dtype=float)
        np.add.at(self.granted_total, ue, b)
        np.subtract.at(self.known, ue, b)
        self.known[ue] = np.maximum(self.known[ue], 0.0)
