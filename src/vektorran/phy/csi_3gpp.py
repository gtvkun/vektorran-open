"""Realistic CSI: wideband/sub-band CQI by BLER target, periodicity, offset and delay
(``docs/specs/csi_harq_la.md`` §3, ``docs/specs/link_abstraction.md`` §7).

* UE u measures in slot t if ``(t − offset_u) mod period == 0``; the report is usable at the
  gNB from ``t + delay_slots`` on; the latest delivered report wins. ``delay_slots = None``
  (default) gives 4·2^μ slots = 4 ms, the CSI reference resource offset n_CSI_ref of
  TS 38.214 V17.5.0 §5.2.2.5 (periodic / semi-persistent report, one resource).
* CQI wideband / per sub-band = highest CQI whose modcod has BLER ≤ target on the CSI
  reference resource (ESM over the band's RBs, AWGN curves of the link abstraction).
* Sub-band CQI is sent as the 2-bit differential of TS 38.214 Tab. 5.2.2.1-1 and
  reconstructed at the gNB (≥2 → +2, ≤−1 → −1), unless ``subband_differential=False``.
* Rank 1, no PMI in v1 (``ri = 1``, ``pmi = -1``).
* Before the first report: ``valid = False``, ``cqi_wb = cqi_before_first_report``.
* Modes: ``3gpp`` (CQI only), ``ideal_sinr`` (+ unquantized wideband effective SINR
  ``sinr_eff_db``), ``perfect`` (period 1, delay 0, offsets 0, + per-RB SINR: upper bound).

PT-BR: CSI realista: CQI de banda larga/sub-banda por alvo de BLER, periodicidade, offset e atraso
(``docs/specs/csi_harq_la.md`` §3, ``docs/specs/link_abstraction.md`` §7).

* O UE u mede no slot t se ``(t − offset_u) mod period == 0``; o relatório pode ser usado no gNB a partir de
  ``t + delay_slots``; vale o último relatório entregue. ``delay_slots = None`` (padrão) dá 4·2^μ slots = 4 ms,
  o offset do recurso de referência de CSI n_CSI_ref da TS 38.214 V17.5.0 §5.2.2.5 (relatório periódico /
  semi-persistente, um recurso).
* CQI de banda larga / por sub-banda = maior CQI cujo modcod tem BLER ≤ alvo no recurso de referência de CSI (ESM
  sobre os RBs da banda, curvas AWGN da abstração de enlace).
* O CQI de sub-banda é enviado como o diferencial de 2 bits da TS 38.214 Tab. 5.2.2.1-1 e reconstruído no gNB
  (≥2 → +2, ≤−1 → −1), a menos que ``subband_differential=False``.
* Rank 1, sem PMI na v1 (``ri = 1``, ``pmi = -1``).
* Antes do primeiro relatório: ``valid = False``, ``cqi_wb = cqi_before_first_report``.
* Modos: ``3gpp`` (apenas CQI), ``ideal_sinr`` (+ SINR efetiva de banda larga não quantizada ``sinr_eff_db``),
  ``perfect`` (período 1, atraso 0, offsets 0, + SINR por RB: limite superior).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import CsiReport, SinrMeasurement, SystemInfo
from vektorran.core.registry import register
from vektorran.phy.abstraction.curveset import DEFAULT_CURVESET, load_curveset
from vektorran.phy.cqi import CqiMapper, default_subband_size, differential_decode, differential_encode

__all__ = ["CqiCsi"]


@dataclass
class _Pending:
    t_meas: int
    t_avail: int
    ue: np.ndarray
    cqi_wb: np.ndarray
    cqi_sb: np.ndarray | None
    sinr_eff_db: np.ndarray | None
    sinr_rb: np.ndarray | None
    ri: np.ndarray | None = None
    pmi: np.ndarray | None = None


@register(
    "csi",
    "cqi",
    summary="3GPP-like CQI reports (wideband + differential sub-band) chosen by BLER target, with period/offset/delay.",
    summary_pt=(
        "Relatórios de CQI no estilo 3GPP (banda larga + sub-banda diferencial) "
        "escolhidos pela BLER alvo, com período/offset/atraso."
    ),
    description=(
        "CQI = highest index whose modcod meets the BLER target (0.1 tables 1/2, 1e-5 table 3) on the CSI "
        "reference resource, using the MIESM/EESM effective SINR and the AWGN curves of the link abstraction. "
        "Sub-band sizes per TS 38.214 Tab. 5.2.1.4-2; rank 1 / no PMI in v1."
    ),
    references=[
        "3GPP TS 38.214 V17 §5.2.1.4 (Tab. 5.2.1.4-2), §5.2.2.1 (Tab. 5.2.2.1-1..-4), §5.2.2.5",
        "3GPP TS 38.331 CSI-ReportConfig / CSI-ReportPeriodicityAndOffset",
        "K. Brueninghaus et al., IEEE PIMRC 2005 (ESM)",
    ],
    status="tested",
    author="VektorRAN contributors",
    examples=[
        {"delay_slots": 0, "period_slots": 1},
        {"mode": "ideal_sinr", "period_slots": 5, "delay_slots": 2},
        {"mode": "perfect"},
        {"cqi_table": 2, "esm": "eesm", "offset_mode": "zero"},
    ],
)
class CqiCsi(Component):
    """CQI-based CSI reporting.

    PT-BR: Relatório de CSI baseado em CQI.
    """

    class Params(ParamsModel):
        period_slots: int = Field(
            10, ge=1, le=320, description="Report periodicity (TS 38.331: 4,5,8,10,16,20,40,80,160,320).",
            json_schema_extra={
                "description_pt": "Periodicidade dos relatórios (TS 38.331: 4,5,8,10,16,20,40,80,160,320).",
                "unit": "slot",
            },
        )  # fmt: skip
        offset_mode: Literal["staggered", "zero"] = Field(
            "staggered",
            description="Per-UE report offset: u mod period ('staggered') or 0.",
            json_schema_extra={"description_pt": "Offset do relatório por UE: u mod período ('staggered') ou 0."},
        )
        delay_slots: int | None = Field(
            None, ge=0, le=256,
            description="Measurement-to-use delay (None: n_CSI_ref = 4·2^μ slots = 4 ms, TS 38.214 §5.2.2.5).",
            json_schema_extra={
                "description_pt": (
                    "Atraso entre medição e uso (None: n_CSI_ref = 4·2^μ slots = 4 ms, TS 38.214 "
                    "§5.2.2.5)."
                ),
                "unit": "slot",
            },
        )  # fmt: skip
        mode: Literal["3gpp", "ideal_sinr", "perfect"] = Field(
            "3gpp",
            description="Report contents/timing.",
            json_schema_extra={"description_pt": "Conteúdo/temporização do relatório."},
        )
        cqi_table: int = Field(
            1,
            ge=1,
            le=3,
            description="CQI table (TS 38.214 Tab. 5.2.2.1-2/-3/-4).",
            json_schema_extra={"description_pt": "Tabela de CQI (TS 38.214 Tabela 5.2.2.1-2/-3/-4)."},
        )
        bler_target: float | None = Field(
            None,
            gt=0,
            le=0.5,
            description="BLER target (None: 0.1 / 1e-5 tab. 3).",
            json_schema_extra={"description_pt": "BLER alvo (None: 0.1 / 1e-5 na tab. 3)."},
        )
        report_subband: bool = Field(
            True,
            description="Report sub-band CQI (needs ≥ 24 RBs).",
            json_schema_extra={"description_pt": "Reporta CQI por sub-banda (exige ≥ 24 RBs)."},
        )
        subband_size_prb: int | None = Field(
            None, ge=1, le=64, description="Sub-band size (None: TS 38.214 Tab. 5.2.1.4-2 smaller value).",
            json_schema_extra={
                "description_pt": "Tamanho da sub-banda (None: menor valor da TS 38.214 Tabela 5.2.1.4-2).",
                "unit": "PRB",
            },
        )  # fmt: skip
        subband_differential: bool = Field(
            True,
            description="2-bit differential sub-band CQI (Tab. 5.2.2.1-1).",
            json_schema_extra={"description_pt": "CQI de sub-banda diferencial de 2 bits (Tabela 5.2.2.1-1)."},
        )
        esm: Literal["miesm", "eesm"] = Field(
            "miesm",
            description="Effective SINR mapping for the CQI choice.",
            json_schema_extra={"description_pt": "Mapeamento de SINR efetiva usado na escolha do CQI."},
        )
        curveset: str = Field(
            DEFAULT_CURVESET,
            description="BLER curveset used for the CQI choice.",
            json_schema_extra={"description_pt": "Curveset de BLER usado na escolha do CQI."},
        )
        bler_interp: Literal["log", "probit"] = Field(
            "probit",
            description="Curve interpolation domain (probit or log10 BLER).",
            json_schema_extra={"description_pt": "Domínio de interpolação das curvas (probit ou log10 da BLER)."},
        )
        cqi_before_first_report: int = Field(
            1,
            ge=0,
            le=15,
            description="CQI assumed before the first report.",
            json_schema_extra={"description_pt": "CQI assumido antes do primeiro relatório."},
        )
        include_sinr: bool = Field(
            False,
            description="Also deliver per-RB SINR (research; always on in 'perfect').",
            json_schema_extra={"description_pt": "Entrega também a SINR por RB (pesquisa; sempre ativo em 'perfect')."},
        )

    params: Params

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        p = self.params
        n_u, n_b = info.n_ues, info.n_rb
        self._perfect = p.mode == "perfect"
        self._period = 1 if self._perfect else p.period_slots
        self._delay = 0 if self._perfect else self.default_delay(info) if p.delay_slots is None else p.delay_slots
        zero = self._perfect or p.offset_mode == "zero"
        self.offset = np.zeros(n_u, dtype=np.int64) if zero else np.arange(n_u, dtype=np.int64) % self._period
        sb = p.subband_size_prb if p.subband_size_prb is not None else default_subband_size(n_b)
        self.subband_size = sb if (p.report_subband and sb is not None and sb < n_b) else None
        self.n_subbands = -(-n_b // self.subband_size) if self.subband_size else 0
        curves = load_curveset(p.curveset)
        self.mapper = CqiMapper(
            curves, p.cqi_table, p.bler_target, p.esm, nre_prb=info.n_re_per_rb, interp=p.bler_interp
        )
        self._with_sinr = self._perfect or p.include_sinr
        self._with_eff = p.mode in ("ideal_sinr", "perfect")
        # gNB state
        # PT: estado do gNB
        c0 = p.cqi_before_first_report
        self._cqi_wb = np.full(n_u, c0, dtype=np.int16)
        self._cqi_sb = np.full((n_u, self.n_subbands), c0, dtype=np.int16) if self.subband_size else None
        self._sinr_eff = np.full(n_u, np.nan) if self._with_eff else None
        self._sinr_rb = np.zeros((n_u, n_b)) if self._with_sinr else None
        self._ri = np.ones(n_u, dtype=np.int8)
        self._pmi = np.full((n_u, self._pmi_width()), -1, dtype=np.int64)
        self._t_meas = np.full(n_u, -1, dtype=np.int64)
        self._valid = np.zeros(n_u, dtype=bool)
        self._queue: deque[_Pending] = deque()
        self._timing: Any = None

    def set_duplex(self, duplex: Any, link: str = "dl") -> None:
        """TDD hook (``csi_harq_la.md`` §4.3): a DL CSI-RS occasion that falls in a non-DL slot
        is measured in the next DL slot, and the report is usable from the first UL slot (PUCCH)
        ``≥ t + delay``. FDD, ``None`` and ``link = "ul"`` keep the plain timing.

        PT-BR: Gancho de TDD (``csi_harq_la.md`` §4.3): uma ocasião de CSI-RS de DL que cai num slot sem DL é medida no
        próximo slot DL, e o relatório pode ser usado a partir do primeiro slot UL (PUCCH) ``≥ t + atraso``. FDD,
        ``None`` e ``link = "ul"`` mantêm a temporização simples.
        """
        from vektorran.uplink.duplex import SlotTiming

        t = SlotTiming(duplex)
        self._timing = None if (t.fdd or link != "dl") else t

    @staticmethod
    def default_delay(info: SystemInfo) -> int:
        """Default measurement-to-use delay: n_CSI_ref = 4·2^μ slots (4 ms) for periodic /
        semi-persistent CSI with one resource (TS 38.214 V17.5.0 §5.2.2.5).

        PT-BR: Atraso padrão entre medição e uso: n_CSI_ref = 4·2^μ slots (4 ms) para CSI periódica / semi-persistente
        com um recurso (TS 38.214 V17.5.0 §5.2.2.5).
        """
        return 4 * 2 ** int(info.numerology)

    # ------------------------------------------------------------------ measurement / medição
    def measure(self, slot: int, meas: SinrMeasurement, rng: Any = None) -> None:
        """Measure the UEs whose report instance is ``slot`` (``rng`` reserved for optional
        CQI measurement error — not used in v1).

        PT-BR: Mede os UEs cuja instância de relatório é ``slot`` (``rng`` reservado para um erro opcional de medição de
        CQI — não usado na v1).
        """
        ue = self.measuring(slot)
        if ue.size == 0:
            return
        s = np.asarray(meas.sinr_rb_lin, dtype=np.float64)
        s = np.broadcast_to(s, (s.shape[0], self.info.n_rb))[ue] if self.info is not None else s[ue]
        self._enqueue(slot, ue, s)

    def measuring(self, slot: int) -> np.ndarray:
        """UEs whose report instance is ``slot``.

        PT-BR: UEs cuja instância de relatório é ``slot``.
        """
        t = getattr(self, "_timing", None)
        if t is None:
            return np.flatnonzero((slot - self.offset) % self._period == 0)
        if not t.dl_active(slot):
            return np.zeros(0, dtype=np.int64)
        s0 = t.dl_run_start(slot)  # occasions in the non-DL slots before slot move here
        # PT: as ocasiões dos slots sem DL anteriores a slot vêm para cá
        k = (slot - self.offset) % self._period
        return np.flatnonzero(k <= slot - s0)

    def _pmi_width(self) -> int:
        """Columns of the PMI state (1 = wideband; subclasses with sub-band PMI override).

        PT-BR: Colunas do estado de PMI (1 = banda larga; subclasses com PMI de sub-banda sobrescrevem).
        """
        return 1

    def report_values(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Report contents of a per-RB SINR matrix ``s`` [U',B] (linear) as the gNB would receive
        them: wideband CQI [U'], reconstructed sub-band CQI [U',S] (or None) and the unquantized
        wideband effective SINR [U'] in dB (or None if the mode does not report it). Also used by
        ``csi/predictive`` to compute the *fresh* (unaged) report at the time of use.

        PT-BR: Conteúdo do relatório de uma matriz de SINR por RB ``s`` [U',B] (linear) como o gNB o receberia: CQI
        de banda larga [U'], CQI de sub-banda reconstruído [U',S] (ou None) e a SINR efetiva de banda larga não
        quantizada [U'] em dB (ou None se o modo não a reporta). Usado também por ``csi/predictive`` para calcular o
        relatório *fresco* (sem envelhecimento) no instante de uso.
        """
        cqi_wb, cqi_sb, eff_wb = self.mapper.cqi_matrix(s, self.subband_size)
        if cqi_sb is not None and self.params.subband_differential:
            cqi_sb = differential_decode(differential_encode(cqi_sb, cqi_wb), cqi_wb)
        eff = None
        if self._with_eff:
            # unquantized wideband effective SINR with the modulation of the reported CQI
            # PT: SINR efetiva de banda larga não quantizada com a modulação do CQI reportado
            col = np.clip(cqi_wb.astype(np.int64) - 1, 0, 14)
            eff = eff_wb[np.arange(cqi_wb.shape[0]), col]
        return cqi_wb, cqi_sb, eff

    def _enqueue(
        self, slot: int, ue: np.ndarray, s: np.ndarray, ri: np.ndarray | None = None, pmi: np.ndarray | None = None
    ) -> None:
        """CQI of the measuring UEs ``ue`` from their per-RB (per-layer) SINR ``s`` [U',B], queued
        for delivery with optional RI [U'] / PMI [U'] or [U',S] (MIMO models).

        PT-BR: CQI dos UEs medidores ``ue`` a partir da SINR por RB (por camada) ``s`` [U',B], enfileirado para entrega
        com RI [U'] / PMI [U'] ou [U',S] opcionais (modelos MIMO).
        """
        cqi_wb, cqi_sb, eff = self.report_values(s)
        self._queue.append(
            _Pending(
                slot,
                self._report_slot(slot),
                ue,
                cqi_wb,
                cqi_sb,
                eff,
                np.array(s) if self._with_sinr else None,
                ri,
                pmi,
            )
        )

    def _report_slot(self, slot: int) -> int:
        """Slot from which a measurement of ``slot`` is usable (TDD: first UL slot ≥ slot + delay).

        PT-BR: Slot a partir do qual uma medição de ``slot`` pode ser usada (TDD: primeiro slot UL ≥ slot + atraso).
        """
        t = getattr(self, "_timing", None)
        return slot + self._delay if t is None else int(t.next_ul(slot + self._delay))

    # ------------------------------------------------------------------ delivery / entrega
    def invalidate(self, ue: np.ndarray) -> None:
        """Handover hook (rrm.md §7): the reports of ``ue`` become invalid until a report measured
        after now arrives; reports still in flight (measured on the old cell) are discarded.

        PT-BR: Gancho de handover (rrm.md §7): os relatórios de ``ue`` ficam inválidos até chegar um relatório medido
        depois de agora; relatórios ainda em trânsito (medidos na célula antiga) são descartados.
        """
        ue = np.asarray(ue, dtype=np.int64)
        if ue.size == 0:
            return
        self._valid[ue] = False
        self._cqi_wb[ue] = self.params.cqi_before_first_report
        if self._cqi_sb is not None:
            self._cqi_sb[ue] = self.params.cqi_before_first_report
        self._ri[ue] = 1
        self._pmi[ue] = -1
        for r in self._queue:
            keep = ~np.isin(r.ue, ue)
            if keep.all():
                continue
            r.ue = r.ue[keep]
            r.cqi_wb = r.cqi_wb[keep]
            for f in ("cqi_sb", "sinr_eff_db", "sinr_rb", "ri", "pmi"):
                v = getattr(r, f)
                if v is not None:
                    setattr(r, f, v[keep])

    def available(self, slot: int) -> CsiReport:
        while self._queue and self._queue[0].t_avail <= slot:
            r = self._queue.popleft()
            self._cqi_wb[r.ue] = r.cqi_wb
            if self._cqi_sb is not None and r.cqi_sb is not None:
                self._cqi_sb[r.ue] = r.cqi_sb
            if self._sinr_eff is not None and r.sinr_eff_db is not None:
                self._sinr_eff[r.ue] = r.sinr_eff_db
            if self._sinr_rb is not None and r.sinr_rb is not None:
                self._sinr_rb[r.ue] = r.sinr_rb
            if r.ri is not None:
                self._ri[r.ue] = r.ri
            if r.pmi is not None:
                self._pmi[r.ue] = r.pmi.reshape(r.ue.size, -1)
            self._t_meas[r.ue] = r.t_meas
            self._valid[r.ue] = True
        age = np.where(self._valid, slot - self._t_meas, -1)
        return CsiReport(
            ri=self._ri.copy(),
            age_slots=age,
            valid=self._valid.copy(),
            cqi_wb=self._cqi_wb.copy(),
            cqi_sb=None if self._cqi_sb is None else self._cqi_sb.copy(),
            pmi=self._pmi[:, 0].copy() if self._pmi.shape[1] == 1 else self._pmi.copy(),
            sinr_eff_db=None if self._sinr_eff is None else self._sinr_eff.copy(),
            sinr_rb_lin=None if self._sinr_rb is None else self._sinr_rb.copy(),
            subband_size_rb=self.subband_size,
        )


@register(
    "csi",
    "beam_cqi",
    summary="cqi on the best-beam SINR (dft_grid or cellscan_grid beams) of the whitened channel (single-pol MIMO).",
    summary_pt=(
        "cqi sobre a SINR do melhor feixe (feixes dft_grid ou cellscan_grid) do "
        "canal branqueado (MIMO com polarização única)."
    ),
    description=(
        "Same reports as csi/cqi, but the per-RB measurement SINR is Σ_r |hw_b v*|² with v* the wideband-best "
        "oversampled DFT beam of the measured channel (the beam the dft_grid precoder would use), instead of the "
        "port-averaged ‖hw_b‖²/T. Needs the MIMO path with a single-polarized port layout (phy.mimo.n_pol = 1)."
    ),
    references=["3GPP TS 38.214 V17 §5.2.2.1 (CQI on a beamformed CSI reference resource)"],
    status="experimental",
    author="VektorRAN contributors",
    examples=[{"delay_slots": 0, "period_slots": 1}],
)
class BeamCqiCsi(CqiCsi):
    """CQI on the SINR of the best beam of a DFT or cell-scan grid.

    At each report instance the beam is searched again on the *whitened* channel ``h_white`` (maximum
    SINR), and the per-RB SINR ``Σ_r |h_white,r · v|²`` of that beam feeds the usual CQI chain. This is an
    idealised beam-aware CQI: it is not tied to the beam a precoder actually uses. The ``cellscan_grid``
    precoder chooses on the *unwhitened* channel (maximum power) and holds its beam for ``period_slots``, so
    the CQI can be on a different (better-SINR) beam than the transmitted one; link adaptation (OLLA) absorbs
    the bias. Without ``h_white`` (non-MIMO path) it falls back to ``CqiCsi``.

    PT-BR: CQI sobre a SINR do melhor feixe de uma grade DFT ou de varredura de célula. Em cada instância de relatório
    o feixe é buscado de novo sobre o canal *branqueado* ``h_white`` (máxima SINR), e a SINR por RB
    ``Σ_r |h_white,r · v|²`` desse feixe alimenta a cadeia usual de CQI. É um CQI idealizado ciente do feixe: não
    está ligado ao feixe que um pré-codificador de fato usa. O pré-codificador ``cellscan_grid`` escolhe sobre o canal
    *não branqueado* (máxima potência) e mantém seu feixe por ``period_slots``, de modo que o CQI pode estar num feixe
    diferente (de SINR melhor) do transmitido; a adaptação de enlace (OLLA) absorve o viés. Sem ``h_white``
    (caminho não-MIMO) recai em ``CqiCsi``.
    """

    class Params(CqiCsi.Params):
        beams: Literal["dft", "cellscan"] = Field(
            "dft",
            description="Beam set searched: oversampled DFT grid (dft_grid) or cell-scan grid (cellscan_grid).",
            json_schema_extra={
                "description_pt": (
                    "Conjunto de feixes buscado: grade DFT sobreamostrada (dft_grid) ou "
                    "grade de varredura da célula (cellscan_grid)."
                )
            },
        )
        d_h: float = Field(
            0.5,
            gt=0,
            le=10,
            description="cellscan: horizontal element spacing (wavelengths).",
            json_schema_extra={
                "description_pt": "cellscan: espaçamento horizontal entre elementos (comprimentos de onda)."
            },
        )
        d_v: float = Field(
            0.5,
            gt=0,
            le=10,
            description="cellscan: vertical element spacing (wavelengths).",
            json_schema_extra={
                "description_pt": "cellscan: espaçamento vertical entre elementos (comprimentos de onda)."
            },
        )

    params: Params

    def measure(self, slot: int, meas: SinrMeasurement, rng: Any = None) -> None:
        hw = getattr(meas, "h_white", None)
        if hw is None or self.info is None or self.info.ports is None:
            super().measure(slot, meas, rng)
            return
        from vektorran.antenna.codebook import cellscan_grid, dft_grid
        from vektorran.phy.precoding.components import best_dft_beam

        ue = self.measuring(slot)
        if ue.size == 0:
            return
        h = np.asarray(hw)[ue]
        if h.ndim == 3:
            h = h[:, None]
        pt, p = self.info.ports, self.params
        grid = dft_grid(pt) if p.beams == "dft" else cellscan_grid(int(pt.n1), int(pt.n2), p.d_h, p.d_v, int(pt.n_pol))
        v = grid.T[best_dft_beam(h, grid)]  # [U',T]
        sb = np.sum(np.abs(np.einsum("ubrt,ut->ubr", h, v)) ** 2, axis=2)  # [U',B']
        self._enqueue(slot, ue, np.broadcast_to(sb, (ue.size, self.info.n_rb)).astype(np.float64))
