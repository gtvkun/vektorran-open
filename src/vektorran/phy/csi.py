"""Ideal (optionally periodic and delayed) CSI (reference/minimal component).

Reports the measured per-RB SINR itself (mode ``ideal_sinr`` of ``csi_harq_la.md`` §3: no
CQI quantization, rank 1, no PMI). A measurement taken in slot t is usable from slot
``t + delay_slots`` on; UEs measure every ``period_slots`` slots (offset 0). Before the
first usable report ``valid = False`` and the SINR is 0 (UE not schedulable).

PT-BR: CSI ideal (opcionalmente periódica e atrasada) (componente de referência/mínimo).

Reporta a própria SINR medida por RB (modo ``ideal_sinr`` de ``csi_harq_la.md`` §3: sem quantização de CQI,
rank 1, sem PMI). Uma medição feita no slot t pode ser usada a partir do slot ``t + delay_slots``; os UEs
medem a cada ``period_slots`` slots (offset 0). Antes do primeiro relatório utilizável ``valid = False`` e a
SINR é 0 (UE não escalonável).
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import CsiReport, SinrMeasurement, SystemInfo
from vektorran.core.registry import register


@register(
    "csi",
    "ideal",
    summary="Ideal per-RB SINR reports (no CQI quantization), with period and delay.",
    summary_pt="Relatórios ideais de SINR por RB (sem quantização de CQI), com período e atraso.",
    references=["3GPP TS 38.214 V17 §5.2 (CSI reporting framework; periodicity/delay semantics)"],
    status="experimental",
    author="VektorRAN contributors",
    examples=[{"delay_slots": 0}, {"delay_slots": 3, "period_slots": 5}],
)
class IdealCsi(Component):
    """Ideal SINR CSI.

    PT-BR: CSI de SINR ideal.
    """

    class Params(ParamsModel):
        delay_slots: int = Field(
            0,
            ge=0,
            le=64,
            description="Measurement-to-use delay.",
            json_schema_extra={"description_pt": "Atraso entre a medição e o uso.", "unit": "slot"},
        )
        period_slots: int = Field(
            1,
            ge=1,
            le=320,
            description="Report periodicity.",
            json_schema_extra={"description_pt": "Periodicidade dos relatórios.", "unit": "slot"},
        )

    params: Params

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        p = self.params
        self._hist: deque[tuple[int, np.ndarray]] = deque(maxlen=p.delay_slots // p.period_slots + 2)
        n = info.n_ues
        self._ones = np.ones(n, dtype=np.int8)
        self._last_slot = -1
        self._timing: Any = None
        self.__dict__.pop("_blocked", None)
        self._invalid = CsiReport(
            ri=self._ones,
            age_slots=np.full(n, -1),
            valid=np.zeros(n, dtype=bool),
            sinr_rb_lin=np.zeros((n, info.n_rb)),
            pmi=np.full(n, -1),
        )

    def set_duplex(self, duplex: Any, link: str = "dl") -> None:
        """TDD hook (``csi_harq_la.md`` §4.3): DL measurements only in DL slots (an occasion in a
        non-DL slot moves to the next DL slot), usable from the first UL slot ``≥ t + delay``.
        FDD, ``None`` and ``link = "ul"`` (SRS, measured by the gNB) keep the plain timing.

        PT-BR: Gancho de TDD (``csi_harq_la.md`` §4.3): medições de DL apenas em slots DL (uma ocasião num slot sem DL
        vai para o próximo slot DL), usáveis a partir do primeiro slot UL ``≥ t + atraso``. FDD, ``None`` e
        ``link = "ul"`` (SRS, medido pelo gNB) mantêm a temporização simples.
        """
        from vektorran.uplink.duplex import SlotTiming

        t = SlotTiming(duplex)
        self._timing = None if (t.fdd or link != "dl") else t
        if self._timing is not None:
            p = self.params
            self._hist = deque(self._hist, maxlen=(p.delay_slots + (t.P or 64)) // p.period_slots + 2)

    def measure(self, slot: int, meas: SinrMeasurement) -> None:
        self._last_slot = slot
        t, per = self._timing, self.params.period_slots
        if t is None:
            if slot % per == 0:
                self._hist.append((slot, meas.sinr_rb_lin))
            return
        if t.dl_active(slot) and (slot % per) <= slot - t.dl_run_start(slot):
            self._hist.append((slot, meas.sinr_rb_lin))

    def invalidate(self, ue: np.ndarray) -> None:
        """Handover hook: reports of ``ue`` measured up to now are discarded (valid=False until a
        later measurement is usable).

        PT-BR: Gancho de handover: os relatórios de ``ue`` medidos até agora são descartados (valid=False até que uma
        medição posterior possa ser usada).
        """
        ue = np.asarray(ue, dtype=np.int64)
        if ue.size == 0:
            return
        if not hasattr(self, "_blocked"):
            self._blocked = np.full(self.info.n_ues if self.info else 0, -1, dtype=np.int64)
        self._blocked[ue] = self._last_slot

    def available(self, slot: int) -> CsiReport:
        rep = self._available(slot)
        blocked = getattr(self, "_blocked", None)
        if blocked is None or not rep.valid.any():
            return rep
        t_meas = slot - np.asarray(rep.age_slots)
        bad = rep.valid & (t_meas <= blocked)
        if not bad.any():
            return rep
        s = np.array(rep.sinr_rb_lin, dtype=float)
        s[bad] = 0.0
        return CsiReport(ri=rep.ri, age_slots=np.where(bad, -1, rep.age_slots), valid=rep.valid & ~bad,
                         sinr_rb_lin=s, pmi=rep.pmi)  # fmt: skip

    def _available(self, slot: int) -> CsiReport:
        limit = slot - self.params.delay_slots
        t = self._timing
        for t_meas, sinr in reversed(self._hist):
            if t_meas <= limit if t is None else int(t.next_ul(t_meas + self.params.delay_slots)) <= slot:
                n = sinr.shape[0]
                return CsiReport(
                    ri=self._ones,
                    age_slots=np.full(n, slot - t_meas),
                    valid=np.ones(n, dtype=bool),
                    sinr_rb_lin=sinr,
                    pmi=np.full(n, -1),
                )
        return self._invalid
