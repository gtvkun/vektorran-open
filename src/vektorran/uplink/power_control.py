"""PUSCH power control (kind ``ul_power_control``, ``docs/specs/uplink.md`` §3).

TS 38.213 §7.1.1 (one carrier, one BWP, Δ_TF = 0, one closed-loop index l = 0):

    P_PUSCH(i) = min{ P_CMAX, P_O_PUSCH + 10·log10(2^μ · M_RB(i)) + α·PL + Δ_TF + f(i) }   [dBm]

The power spectral density per PRB requested by the open + closed loop is therefore
``PSD = P_O + 10·log10(2^μ) + α·PL + f`` and the UE is *power limited* when
``PSD + 10·log10(M_RB) > P_CMAX`` (then every PRB gets ``P_CMAX − 10·log10(M_RB)``).
Closed loop, accumulation mode (TS 38.213 §7.1.1, Table 7.1.1-1): ``f(i) = f(i−1) + δ`` with
δ ∈ {−1, 0, +1, +3} dB; positive commands are not accumulated while the UE transmits at
P_CMAX and negative ones while it transmits at its minimum power. The gNB rule that picks δ is
not standardized; here it steers the measured PUSCH SINR to ``sinr_target_db``.
Power headroom (TS 38.213 §7.7.1, type 1): ``PH = P_CMAX − {P_O + 10·log10(2^μ·M_RB) + α·PL + f}``
for an actual PUSCH, ``P_CMAX − {P_O + α·PL + f}`` (reference format) without one.

PT-BR: Controle de potência do PUSCH (kind ``ul_power_control``, ``docs/specs/uplink.md`` §3).

TS 38.213 §7.1.1 (uma portadora, uma BWP, Δ_TF = 0, um índice de malha fechada l = 0):

    P_PUSCH(i) = min{ P_CMAX, P_O_PUSCH + 10·log10(2^μ · M_RB(i)) + α·PL + Δ_TF + f(i) }   [dBm]

A densidade espectral de potência por PRB pedida pela malha aberta + fechada é portanto
``PSD = P_O + 10·log10(2^μ) + α·PL + f`` e o UE fica *limitado em potência* quando
``PSD + 10·log10(M_RB) > P_CMAX`` (então todo PRB recebe ``P_CMAX − 10·log10(M_RB)``). Malha fechada, modo de
acumulação (TS 38.213 §7.1.1, Tabela 7.1.1-1): ``f(i) = f(i−1) + δ`` com δ ∈ {−1, 0, +1, +3} dB; comandos
positivos não são acumulados enquanto o UE transmite em P_CMAX e os negativos enquanto transmite na potência
mínima. A regra do gNB que escolhe δ não é padronizada; aqui ela leva a SINR medida do PUSCH a
``sinr_target_db``. Headroom de potência (TS 38.213 §7.7.1, tipo 1):
``PH = P_CMAX − {P_O + 10·log10(2^μ·M_RB) + α·PL + f}`` para um PUSCH real, ``P_CMAX − {P_O + α·PL + f}``
(formato de referência) sem PUSCH.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import SystemInfo
from vektorran.core.registry import register

#: TPC command → accumulated δ [dB] (TS 38.213 Table 7.1.1-1, accumulation column).
# PT: Comando TPC → δ acumulado [dB] (TS 38.213 Tabela 7.1.1-1, coluna de acumulação).
TPC_ACCUMULATED_DB: tuple[float, ...] = (-1.0, 0.0, 1.0, 3.0)


@register(
    "ul_power_control",
    "fractional",
    summary="TS 38.213 §7.1.1 PUSCH power: open loop P0 + α·PL (fractional pathloss compensation), P_CMAX cap, "
    "optional TPC accumulation; type-1 power headroom.",
    summary_pt=(
        "Potência do PUSCH conforme TS 38.213 §7.1.1: malha aberta P0 + α·PL "
        "(compensação fracionária da perda de percurso), limite P_CMAX, "
        "acumulação TPC opcional; power headroom tipo 1."
    ),
    description=(
        "PSD per PRB = P0 + 10log10(2^mu) + alpha*PL + f; P = min(P_CMAX, PSD + 10log10(M_RB)), floored at p_min_dbm. "
        "Closed loop 'accumulated': delta in {-1,0,+1,+3} dB from the PUSCH SINR error vs sinr_target_db; no "
        "positive accumulation at P_CMAX, no negative at p_min_dbm. PH = P_CMAX - (PSD + 10log10 M_RB), or the "
        "reference-format PH without PUSCH."
    ),
    references=[
        "3GPP TS 38.213 V17 §7.1.1 (PUSCH power control, Table 7.1.1-1 TPC accumulation)",
        "3GPP TS 38.213 V17 §7.7.1 (type-1 power headroom)",
        "3GPP TS 38.101-1 §6.2.1 (UE power class 3: 23 dBm)",
        "ITU-R M.2412-0 §8.4 (UL power-control parameters of the IMT-2020 evaluation)",
    ],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"alpha": 1.0, "p0_dbm": -106.0}, {"alpha": 0.8, "p0_dbm": -87.0, "closed_loop": "accumulated"}],
)
class FractionalPowerControl(Component):
    """Open-loop fractional pathloss compensation + optional closed-loop TPC accumulation.

    PT-BR: Compensação fracionária da perda de percurso em malha aberta + acumulação TPC opcional em malha fechada.
    """

    class Params(ParamsModel):
        p0_dbm: float = Field(
            -87.0,
            ge=-202.0,
            le=24.0,
            description="P_O_PUSCH (nominal + UE-specific).",
            json_schema_extra={"description_pt": "P_O_PUSCH (nominal + específico do UE).", "unit": "dBm"},
        )
        alpha: float = Field(
            0.8,
            ge=0.0,
            le=1.0,
            description="Pathloss compensation factor α (TS 38.213: 0, 0.4, 0.5, ..., 1).",
            json_schema_extra={
                "description_pt": "Fator α de compensação da perda de percurso (TS 38.213: 0, 0.4, 0.5, ..., 1)."
            },
        )
        p_cmax_dbm: float = Field(
            23.0,
            le=40.0,
            description="Configured maximum UE power.",
            json_schema_extra={"description_pt": "Potência máxima configurada do UE.", "unit": "dBm"},
        )
        p_min_dbm: float = Field(
            -40.0,
            description="Minimum UE output power.",
            json_schema_extra={"description_pt": "Potência mínima de saída do UE.", "unit": "dBm"},
        )
        closed_loop: Literal["off", "accumulated"] = Field(
            "off", description="TPC accumulation f(i).", json_schema_extra={"description_pt": "Acumulação TPC f(i)."}
        )
        sinr_target_db: float = Field(
            10.0,
            description="Closed loop: target PUSCH SINR of the gNB rule.",
            json_schema_extra={"description_pt": "Malha fechada: SINR alvo do PUSCH na regra do gNB.", "unit": "dB"},
        )
        hysteresis_db: float = Field(
            1.0,
            ge=0.0,
            description="Closed loop: no command while |error| ≤ this.",
            json_schema_extra={
                "description_pt": "Malha fechada: nenhum comando enquanto |erro| ≤ este valor.",
                "unit": "dB",
            },
        )
        big_step_db: float = Field(
            3.0,
            ge=0.0,
            description="Closed loop: error above this gives +3 dB.",
            json_schema_extra={"description_pt": "Malha fechada: erro acima deste valor gera +3 dB.", "unit": "dB"},
        )

    params: Params

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        n = info.n_ues
        self.f_db = np.zeros(n)
        self.last_p_dbm = np.full(n, np.nan)
        self._mu_db = 10.0 * np.log10(2.0 ** int(info.numerology))

    # ------------------------------------------------------------------ open loop / malha aberta
    def psd_dbm(self, pl_db: np.ndarray) -> np.ndarray:
        p = self.params
        return p.p0_dbm + self._mu_db + p.alpha * np.asarray(pl_db, dtype=float) + self.f_db

    def tx_power_dbm(self, pl_db: np.ndarray, n_rb: np.ndarray) -> np.ndarray:
        p = self.params
        n = np.asarray(n_rb, dtype=float)
        has = n > 0
        req = self.psd_dbm(pl_db) + 10.0 * np.log10(np.maximum(n, 1.0))
        out = np.where(has, np.clip(req, p.p_min_dbm, p.p_cmax_dbm), np.nan)
        self.last_p_dbm = np.where(has, out, self.last_p_dbm)
        return out

    def headroom_db(self, pl_db: np.ndarray, n_rb: np.ndarray) -> np.ndarray:
        p = self.params
        n = np.asarray(n_rb, dtype=float)
        actual = p.p_cmax_dbm - (self.psd_dbm(pl_db) + 10.0 * np.log10(np.maximum(n, 1.0)))
        virtual = p.p_cmax_dbm - (p.p0_dbm + p.alpha * np.asarray(pl_db, dtype=float) + self.f_db)
        return np.where(n > 0, actual, virtual)

    # ------------------------------------------------------------------ closed loop / malha fechada
    def tpc(self, ue: np.ndarray, sinr_db: np.ndarray) -> None:
        p = self.params
        if p.closed_loop == "off":
            return
        ue = np.asarray(ue, dtype=np.int64)
        s = np.asarray(sinr_db, dtype=float)
        ok = np.isfinite(s)
        ue, s = ue[ok], s[ok]
        if ue.size == 0:
            return
        err = p.sinr_target_db - s
        delta = np.where(err > p.big_step_db, 3.0, np.where(err > p.hysteresis_db, 1.0, 0.0))
        delta = np.where(err < -p.hysteresis_db, -1.0, delta)
        last = self.last_p_dbm[ue]
        delta = np.where((delta > 0) & (last >= p.p_cmax_dbm - 1e-9), 0.0, delta)
        delta = np.where((delta < 0) & (last <= p.p_min_dbm + 1e-9), 0.0, delta)
        np.add.at(self.f_db, ue, delta)

    def reset_closed_loop(self, ue: np.ndarray | None = None) -> None:
        """f = 0 (e.g. after a serving-cell change, TS 38.213 §7.1.1 reset of the accumulation).

        PT-BR: f = 0 (p.ex. após uma troca de célula servidora, reset da acumulação da TS 38.213 §7.1.1).
        """
        if ue is None:
            self.f_db[:] = 0.0
        else:
            self.f_db[np.asarray(ue, dtype=np.int64)] = 0.0
