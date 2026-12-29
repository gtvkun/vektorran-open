"""Uplink metric (kind ``metric``, ``docs/specs/uplink.md`` §10).

Reads the UL slot report — the report itself with ``link: ul`` (``extra["link"] == "ul"``) or
``report.extra["ul_report"]`` with ``link: both`` — and summarizes UL throughput and spectral
efficiency (ITU-R M.2412 §7.1.1–7.1.2 definitions: average SE = cell throughput / bandwidth,
5th-percentile user SE = 5 % UE throughput / bandwidth), the effective PUSCH SINR, the UE
transmit power and power-headroom distributions and the UL BLER.

PT-BR: Métrica de enlace de subida (UL, kind ``metric``, ``docs/specs/uplink.md`` §10).

Lê o relatório de slot de UL — o próprio relatório com ``link: ul`` (``extra["link"] == "ul"``) ou
``report.extra["ul_report"]`` com ``link: both`` — e resume a vazão de UL e a eficiência espectral (definições
da ITU-R M.2412 §7.1.1–7.1.2: SE média = vazão da célula / largura de banda, SE do usuário no 5º percentil =
vazão do UE em 5 % / largura de banda), a SINR efetiva do PUSCH, as distribuições de potência de transmissão e de
headroom de potência do UE e a BLER de UL.
"""

from __future__ import annotations

import numpy as np

from vektorran.core.component import Component
from vektorran.core.interfaces import SlotReport, SystemInfo
from vektorran.core.registry import register

_P_BINS = np.arange(-60.0, 40.25, 0.25)  # tx power histogram [dBm] / PT: histograma de potência de tx [dBm]
_PH_BINS = np.arange(-40.0, 80.25, 0.25)  # headroom histogram [dB] / PT: histograma de headroom [dB]


def ul_report_of(report: SlotReport) -> SlotReport | None:
    """The UL report carried by ``report`` (itself with ``link: ul``), or ``None``.

    PT-BR: O relatório de UL carregado por ``report`` (ele mesmo com ``link: ul``), ou ``None``.
    """
    if report.extra.get("link") == "ul":
        return report
    r = report.extra.get("ul_report")
    return r if isinstance(r, SlotReport) else None


def _hist_percentile(h: np.ndarray, edges: np.ndarray, q: float) -> float:
    n = h.sum()
    if n <= 0:
        return float("nan")
    cdf = np.cumsum(h) / n
    i = int(np.searchsorted(cdf, q / 100.0, side="left"))
    i = min(i, h.size - 1)
    # lower edge of the bin (0.25 dB resolution)
    # PT: borda inferior do bin (resolução de 0.25 dB)
    return float(edges[i])


@register(
    "metric",
    "uplink",
    summary="UL throughput and spectral efficiency, PUSCH SINR, UE Tx power and PHR distributions, UL BLER.",
    summary_pt=(
        "Distribuições de vazão e eficiência espectral UL, SINR do PUSCH, potência de Tx e PHR do UE, e BLER UL."
    ),
    description=(
        "ul_mean/p5/p50/p95_ue_tput_mbps, ul_mean_cell_tput_mbps, ul_avg_se_bps_hz (per cell), "
        "ul_p5_user_se_bps_hz, ul_mean/p5/p50_sinr_eff_db (per-UE mean over its transmissions), "
        "ul_tx_power_p5/p50/p95_dbm and ul_power_limited_frac (transmissions at P_CMAX), "
        "ul_phr_p5/p50/p95_db (all UE-slots of UL slots), ul_initial_bler, ul_bler, ul_slot_fraction, "
        "ul_mean_iot_db. Zero UL slots → ul_slot_fraction = 0 and NaN statistics."
    ),
    references=[
        "ITU-R M.2412-0 §7.1.1 (5th percentile user spectral efficiency), §7.1.2 (average spectral efficiency)",
        "ITU-R M.2410-0 §4.3, §4.4 (UL spectral-efficiency requirements)",
        "3GPP TS 38.213 V17 §7.7 (power headroom)",
    ],
    status="tested",
    author="VektorRAN contributors",
)
class UplinkMetric(Component):
    """Accumulates the UL reports (see module docstring).

    PT-BR: Acumula os relatórios de UL (ver a docstring do módulo).
    """

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        n_u, n_c = info.n_ues, info.n_cells
        self.bits = np.zeros(n_u)
        self.cell_bits = np.zeros(n_c)
        self.n_slots = 0
        self.n_ul = 0
        self.n_rb_ul = info.n_rb
        self.eff_sum = np.zeros(n_u)
        self.eff_n = np.zeros(n_u)
        self.h_p = np.zeros(_P_BINS.size - 1)
        self.h_ph = np.zeros(_PH_BINS.size - 1)
        self.n_tx = 0
        self.n_cap = 0
        self.tb = np.zeros(2)
        self.nack = np.zeros(2)
        self.iot_sum = 0.0

    def on_slot(self, report: SlotReport) -> None:
        self.n_slots += 1
        r = ul_report_of(report)
        if r is None:
            return
        ue = r.ue
        self.bits += ue["served_bits"]
        self.cell_bits += r.cell["served_bits"]
        self.n_rb_ul = int(r.allocation.rb_owner.shape[1])
        if not r.extra.get("ul_active", True):
            return
        self.n_ul += 1
        eff = np.asarray(ue["sinr_eff_db"], dtype=float)
        ok = np.isfinite(eff)
        self.eff_sum[ok] += eff[ok]
        self.eff_n[ok] += 1
        p = np.asarray(ue.get("tx_power_dbm", np.full(eff.shape, np.nan)), dtype=float)
        pk = p[np.isfinite(p)]
        if pk.size:
            self.h_p += np.histogram(np.clip(pk, _P_BINS[0], _P_BINS[-1] - 1e-9), _P_BINS)[0]
            self.n_tx += pk.size
        ph = np.asarray(ue.get("phr_db", np.full(eff.shape, np.nan)), dtype=float)
        ph = ph[np.isfinite(ph)]
        if ph.size:
            self.h_ph += np.histogram(np.clip(ph, _PH_BINS[0], _PH_BINS[-1] - 1e-9), _PH_BINS)[0]
        # power limited = a transmission whose type-1 headroom is ≤ 0 (sent at P_CMAX)
        # PT: limitado em potência = uma transmissão cujo headroom tipo 1 é ≤ 0 (enviada em P_CMAX)
        lim = np.asarray(ue.get("phr_db", np.zeros(eff.shape)), dtype=float)
        sch = np.asarray(ue["scheduled"], dtype=bool)
        self.n_cap += int(np.sum(sch & (lim <= 1e-9)))
        sch &= np.asarray(ue["tbs_bits"]) > 0
        if sch.any():
            retx = np.asarray(ue["is_retx"], dtype=bool)[sch]
            nack = ~np.asarray(ue["ack"], dtype=bool)[sch]
            for i, m in enumerate((~retx, retx)):
                self.tb[i] += m.sum()
                self.nack[i] += (nack & m).sum()
        iot = r.cell.get("iot_db")
        if iot is not None:
            self.iot_sum += float(np.mean(iot))

    def summary(self) -> dict[str, float]:
        assert self.info is not None
        nan = float("nan")
        dur = max(self.n_slots, 1) * self.info.slot_duration_s
        t = self.bits / dur / 1e6
        bw_hz = self.info.bandwidth_hz * self.n_rb_ul / max(self.info.n_rb, 1)
        cell = self.cell_bits / dur
        out = {
            "ul_slot_fraction": self.n_ul / max(self.n_slots, 1),
            "ul_mean_ue_tput_mbps": float(t.mean()) if t.size else 0.0,
            "ul_p5_ue_tput_mbps": float(np.percentile(t, 5)) if t.size else 0.0,
            "ul_p50_ue_tput_mbps": float(np.percentile(t, 50)) if t.size else 0.0,
            "ul_p95_ue_tput_mbps": float(np.percentile(t, 95)) if t.size else 0.0,
            "ul_mean_cell_tput_mbps": float(cell.mean() / 1e6) if cell.size else 0.0,
            "ul_avg_se_bps_hz": float(cell.mean() / bw_hz) if cell.size else 0.0,
            "ul_p5_user_se_bps_hz": float(np.percentile(t, 5) * 1e6 / bw_hz) if t.size else 0.0,
        }
        has = self.eff_n > 0
        m = self.eff_sum[has] / self.eff_n[has]
        out["ul_mean_sinr_eff_db"] = float(m.mean()) if m.size else nan
        out["ul_p5_sinr_eff_db"] = float(np.percentile(m, 5)) if m.size else nan
        out["ul_p50_sinr_eff_db"] = float(np.percentile(m, 50)) if m.size else nan
        for q in (5, 50, 95):
            out[f"ul_tx_power_p{q}_dbm"] = _hist_percentile(self.h_p, _P_BINS, q)
        out["ul_power_limited_frac"] = self.n_cap / self.n_tx if self.n_tx else nan
        for q in (5, 50, 95):
            out[f"ul_phr_p{q}_db"] = _hist_percentile(self.h_ph, _PH_BINS, q)
        out["ul_initial_bler"] = float(self.nack[0] / self.tb[0]) if self.tb[0] else nan
        out["ul_bler"] = float(self.nack.sum() / self.tb.sum()) if self.tb.sum() else nan
        out["ul_mean_iot_db"] = self.iot_sum / self.n_ul if self.n_ul else nan
        return out
