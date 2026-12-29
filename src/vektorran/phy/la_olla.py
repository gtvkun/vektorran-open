"""MCS/TBS link adaptation with Outer-Loop Link Adaptation (``docs/specs/csi_harq_la.md`` §5).

SINR estimate from the CSI (§5.2), per RB:
* per-RB SINR if the report carries ``sinr_rb_lin`` (ideal/perfect CSI);
* else the unquantized wideband ``sinr_eff_db`` (mode ``ideal_sinr``);
* else γ_th(CQI): SNR at which the CQI's modcod reaches the CQI BLER target on the
  reference resource (sub-band CQI → per sub-band, with the sub-band's N_RE).
OLLA (Nakamura, Awad & Vadgama, WPMC 2002; Pedersen et al., VTC 2007-Fall):
γ_adj = γ_est + Δ_u; first-transmission ACK → Δ += s_up, NACK → Δ −= s_down, clipped to
±Δ_max, with s_up = s_down·BLER_T/(1 − BLER_T) so that the first-transmission BLER converges
to BLER_T. Anti-windup (``anti_windup``, default on): the last MCS given to each UE by
``decide`` is stored; an ACK does not raise Δ while that MCS is the top MCS of the table (a
larger Δ cannot buy a higher MCS, it only delays the reaction to the next fade), and a NACK
does not lower Δ while it is MCS 0.
MCS (§5.4): among the valid MCS whose BLER at ESM(γ_adj over the allocated RBs) with the
allocation's block size is ≤ BLER_T, and whose first-transmission effective code rate
(TBS + CRC)/(N_RE·Qm·ν) ≤ 0.95 (TS 38.214 §5.1.3.1), the one with the largest TBS (ties →
lowest index; this keeps TBS non-decreasing in SINR although MCS-table efficiency is not
strictly monotonic). If none qualifies → MCS 0. TBS per TS 38.214 §5.1.3.2.

PT-BR: Adaptação de enlace MCS/TBS com Outer-Loop Link Adaptation (``docs/specs/csi_harq_la.md`` §5).

Estimativa de SINR a partir da CSI (§5.2), por RB:

* SINR por RB se o relatório trouxer ``sinr_rb_lin`` (CSI ideal/perfeita);
* senão a ``sinr_eff_db`` de banda larga não quantizada (modo ``ideal_sinr``);
* senão γ_th(CQI): SNR na qual o modcod do CQI atinge o alvo de BLER do CQI no recurso de referência (CQI de
  sub-banda → por sub-banda, com o N_RE da sub-banda).

OLLA (Nakamura, Awad & Vadgama, WPMC 2002; Pedersen et al., VTC 2007-Fall): γ_adj = γ_est + Δ_u; ACK da
primeira transmissão → Δ += s_up, NACK → Δ −= s_down, cortado em ±Δ_max, com s_up = s_down·BLER_T/(1 − BLER_T)
para que a BLER da primeira transmissão convirja para BLER_T. Anti-windup (``anti_windup``, ligado por
padrão): o último MCS dado a cada UE por ``decide`` é guardado; um ACK não aumenta Δ enquanto esse MCS for o
MCS mais alto da tabela (um Δ maior não compra um MCS mais alto, atrasa apenas a reação ao próximo desvanecimento),
e um NACK não diminui Δ enquanto ele for o MCS 0.

MCS (§5.4): entre os MCS válidos cuja BLER em ESM(γ_adj sobre os RBs alocados) com o tamanho de bloco da
alocação é ≤ BLER_T, e cuja taxa de código efetiva da primeira transmissão (TBS + CRC)/(N_RE·Qm·ν) ≤ 0.95
(TS 38.214 §5.1.3.1), o de maior TBS (empates → menor índice; isso mantém o TBS não decrescente em SINR embora
a eficiência da tabela MCS não seja estritamente monótona). Se nenhum se qualificar → MCS 0. TBS conforme a
TS 38.214 §5.1.3.2.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field

from vektorran.core.component import ParamsModel
from vektorran.core.interfaces import CsiReport, LaDecision, RbEstimate, SystemInfo
from vektorran.core.registry import register
from vektorran.phy._fastnp import uclip
from vektorran.phy.abstraction.curveset import DEFAULT_CURVESET, load_curveset
from vektorran.phy.abstraction.esm import esm_rows, lin2db_safe, miesm_rows_multi
from vektorran.phy.cqi import default_bler_target, subband_index
from vektorran.phy.la_base import LinkAdaptationBase
from vektorran.phy.tables import (
    CQI_TO_MODCOD,
    MCS_TABLES,
    MCS_TO_MODCOD,
    MCS_VALID_MAX,
    bits_per_rb_table,
    crc_length,
    tbs,
)

__all__ = ["OllaLinkAdaptation"]

_GAMMA_MIN_DB, _GAMMA_MAX_DB = -50.0, 60.0
_CQI0_BACKOFF_DB = 10.0


@register(
    "link_adaptation",
    "olla",
    summary="MCS by BLER target on the ESM of the CSI estimate (CQI or SINR) + OLLA offset; TBS per TS 38.214.",
    summary_pt=(
        "MCS pela BLER alvo sobre a ESM da estimativa de CSI (CQI ou SINR) + offset OLLA; TBS conforme TS 38.214."
    ),
    description=(
        "γ_adj = γ_est(CSI) + Δ_OLLA per RB; MCS = largest-TBS MCS with BLER(ESM(γ_adj), modcod, N_RE) ≤ BLER_T "
        "and code rate ≤ 0.95; OLLA updates Δ with first-transmission ACK/NACK (s_up = s_down·T/(1−T))."
    ),
    references=[
        "M. Nakamura, Y. Awad, S. Vadgama, 'Adaptive control of link adaptation for high speed downlink packet "
        "access (HSDPA) in W-CDMA', Proc. WPMC 2002",
        "K. I. Pedersen et al., 'Frequency domain scheduling for OFDMA with limited and noisy channel feedback', "
        "IEEE VTC 2007-Fall",
        "3GPP TS 38.214 V17 §5.1.3.1 (MCS tables, 0.95 code-rate limit), §5.1.3.2 (TBS), §5.2.2.1 (CQI)",
    ],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"olla_enabled": False}, {"mcs_table": 2, "selection": "threshold"}, {"esm": "eesm"}],
)
class OllaLinkAdaptation(LinkAdaptationBase):
    """CSI-driven MCS selection with OLLA.

    PT-BR: Seleção de MCS guiada pela CSI com OLLA.
    """

    class Params(ParamsModel):
        mcs_table: int = Field(
            1,
            ge=1,
            le=4,
            description="MCS table: 1..3 = TS 38.214 Tab. 5.1.3.1-1/-2/-3; 4 = PUSCH Tab. 6.1.4.1-1.",
            json_schema_extra={
                "description_pt": "Tabela de MCS: 1..3 = TS 38.214 Tabela 5.1.3.1-1/-2/-3; 4 = PUSCH Tabela 6.1.4.1-1."
            },
        )
        cqi_table: int | None = Field(
            None,
            ge=1,
            le=3,
            description="CQI table of the reports (None: = mcs_table).",
            json_schema_extra={"description_pt": "Tabela de CQI dos relatórios (None: = mcs_table)."},
        )
        cqi_bler_target: float | None = Field(
            None,
            gt=0,
            le=0.5,
            description="BLER target of the CQI (None: 0.1/1e-5).",
            json_schema_extra={"description_pt": "BLER alvo do CQI (None: 0.1/1e-5)."},
        )
        estimate: Literal["auto", "cqi", "sinr"] = Field(
            "auto",
            description="SINR estimate source: per-RB SINR > sinr_eff_db > CQI ('auto').",
            json_schema_extra={
                "description_pt": "Fonte da estimativa de SINR: SINR por RB > sinr_eff_db > CQI ('auto')."
            },
        )
        olla_enabled: bool = Field(
            True,
            description="Apply the outer loop.",
            json_schema_extra={"description_pt": "Aplica a malha externa (outer loop)."},
        )
        bler_target: float = Field(
            0.1,
            gt=0,
            lt=0.5,
            description="First-transmission BLER target BLER_T.",
            json_schema_extra={"description_pt": "BLER alvo BLER_T da primeira transmissão."},
        )
        s_down_db: float = Field(
            0.5,
            ge=0.01,
            le=2,
            description="OLLA step on NACK.",
            json_schema_extra={"description_pt": "Passo do OLLA a cada NACK.", "unit": "dB"},
        )
        offset_max_db: float = Field(
            10.0,
            ge=0,
            le=20,
            description="|Δ| limit.",
            json_schema_extra={"description_pt": "Limite de |Δ|.", "unit": "dB"},
        )
        offset_init_db: float = Field(
            0.0,
            ge=-20,
            le=20,
            description="Initial Δ.",
            json_schema_extra={"description_pt": "Δ inicial.", "unit": "dB"},
        )
        esm: Literal["miesm", "eesm"] = Field(
            "miesm",
            description="ESM over the allocated RBs.",
            json_schema_extra={"description_pt": "ESM sobre os RBs alocados."},
        )
        curveset: str = Field(
            DEFAULT_CURVESET, description="BLER curveset.", json_schema_extra={"description_pt": "Curveset de BLER."}
        )
        selection: Literal["bler", "threshold"] = Field(
            "bler",
            description="'bler': BLER(γ_eff) ≤ T; 'threshold': γ_eff ≥ γ_th(MCS) (same curves).",
            json_schema_extra={
                "description_pt": "'bler': BLER(γ_eff) ≤ T; 'threshold': γ_eff ≥ γ_th(MCS) (mesmas curvas)."
            },
        )
        max_code_rate: float = Field(
            0.95,
            gt=0,
            le=1,
            description="Max effective code rate of a first transmission.",
            json_schema_extra={"description_pt": "Taxa de código efetiva máxima de uma primeira transmissão."},
        )
        cqi0_policy: Literal["ineligible", "lowest_mcs"] = Field(
            "ineligible",
            description="Wideband CQI 0: no new data (TBS 0) or MCS 0.",
            json_schema_extra={"description_pt": "CQI 0 de banda larga: sem dados novos (TBS 0) ou MCS 0."},
        )
        size_interp: bool = Field(
            False,
            description="Interpolate BLER curves in log(N_RE).",
            json_schema_extra={"description_pt": "Interpola as curvas de BLER em log(N_RE)."},
        )
        bler_interp: Literal["log", "probit"] = Field(
            "probit",
            description="Curve interpolation domain (probit or log10 BLER).",
            json_schema_extra={"description_pt": "Domínio de interpolação das curvas (probit ou log10 da BLER)."},
        )
        anti_windup: bool = Field(
            True,
            description="No OLLA up-step at the top MCS and no down-step at MCS 0 (last MCS of decide).",
            json_schema_extra={
                "description_pt": (
                    "Sem passo de subida do OLLA no MCS máximo nem de descida no MCS 0 (último MCS de decide)."
                )
            },
        )

    params: Params

    # ------------------------------------------------------------------ setup / configuração
    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        p = self.params
        self.offset_db = np.full(info.n_ues, float(np.clip(p.offset_init_db, -p.offset_max_db, p.offset_max_db)))
        self.last_mcs = np.full(info.n_ues, -1, dtype=np.int16)  # last MCS chosen by decide (-1 = none)
        # PT: último MCS escolhido por decide (-1 = nenhum)
        self.curves = load_curveset(p.curveset)
        self.nre = int(min(156, info.n_re_per_rb))
        t = p.mcs_table
        self._cand = np.arange(MCS_VALID_MAX[t] + 1)
        self._mc = MCS_TO_MODCOD[t][self._cand]
        self._qm = MCS_TABLES[t][self._cand, 0].astype(np.int64)
        self._r = MCS_TABLES[t][self._cand, 1] / 1024.0
        self._bits = bits_per_rb_table(t, layers_max=max(8, info.max_layers), nre_prb=self.nre)
        self.s_up_db = p.s_down_db * p.bler_target / (1.0 - p.bler_target)
        beta = self.curves.eesm_beta
        if p.esm == "eesm" and beta is None:
            raise ValueError("curveset has no EESM β")
        self._beta = None if beta is None else beta[self._mc]
        # per-RB provisional MCS: thresholds at the wideband reference size (ν = 1)
        # PT: MCS provisório por RB: limiares no tamanho de referência de banda larga (ν = 1)
        th = self.curves.snr_at_bler(self._mc, self.nre * info.n_rb, p.bler_target, interp=p.bler_interp)
        order = np.argsort(th, kind="stable")
        self._th_sorted = th[order]
        eff = self._qm * self._r
        best = np.empty(order.size, dtype=np.int64)
        cur = -1
        for i, m in enumerate(order):  # best (largest efficiency) MCS reachable up to threshold i
            # PT: melhor MCS (maior eficiência) alcançável até o limiar i
            if cur < 0 or eff[m] > eff[cur] + 1e-12:
                cur = int(m)
            best[i] = cur
        self._best_upto = best
        # CQI → SINR thresholds
        # PT: limiares CQI → SINR
        # MCS table 4 (PUSCH) has no CQI table of its own: CQI table 1
        # PT: a tabela MCS 4 (PUSCH) não tem tabela CQI própria: tabela CQI 1
        ct = p.cqi_table if p.cqi_table is not None else (p.mcs_table if p.mcs_table <= 3 else 1)
        self._cqi_mc = CQI_TO_MODCOD[ct]
        self._cqi_target = p.cqi_bler_target if p.cqi_bler_target is not None else default_bler_target(ct)
        # per-run caches (pure functions of the parameters: results are unchanged)
        # PT: caches por execução (funções puras dos parâmetros: os resultados não mudam)
        self._cqi_tab: dict[bytes, np.ndarray] = {}  # N_RE values -> γ_th [15, K] / PT: valores de N_RE -> γ_th [15, K]
        self._tbs_tab: dict[int, np.ndarray] = {}  # ν -> TBS [B+1, n_c] / PT: ν -> TBS [B+1, n_c]

    # ------------------------------------------------------------------ estimates / estimativas
    def _gamma_db(self, csi: CsiReport) -> tuple[np.ndarray, np.ndarray]:
        """(γ_est [U,B] dB, wideband-CQI-0 flag [U]).

        PT-BR: (γ_est [U,B] dB, flag de CQI de banda larga 0 [U]).
        """
        g, cqi0 = self._gamma_at(csi, slice(None), slice(None))
        return np.ascontiguousarray(g), cqi0  # broadcast views → own copy / PT: views difundidas → cópia própria

    def _gamma_at(
        self, csi: CsiReport, rows: np.ndarray | slice, cols: np.ndarray | slice
    ) -> tuple[np.ndarray, np.ndarray]:
        """(γ_est [N] dB at the entries (``rows``, ``cols``) of the [U,B] grid, wideband-CQI-0
        flag [U]); two full slices give the whole [U,B] grid. Element by element the same value
        as the full [U,B] estimate, so callers that only need the allocated RBs skip the rest of
        the grid.

        PT-BR: (γ_est [N] dB nas entradas (``rows``, ``cols``) da grade [U,B], flag de CQI de banda larga 0 [U]); dois
        slices completos dão a grade [U,B] inteira. Elemento a elemento o mesmo valor da estimativa [U,B] completa, de
        modo que quem precisa apenas dos RBs alocados pula o resto da grade.
        """
        assert self.info is not None, "reset(info) must be called first"
        n_u, n_b = self.info.n_ues, self.info.n_rb
        src = self.params.estimate
        no_cqi0 = np.zeros(n_u, dtype=bool)
        if src in ("auto", "sinr") and csi.sinr_rb_lin is not None:
            g = lin2db_safe(np.broadcast_to(csi.sinr_rb_lin, (n_u, n_b))[rows, cols])
            return np.clip(np.nan_to_num(g, nan=_GAMMA_MIN_DB), _GAMMA_MIN_DB, _GAMMA_MAX_DB), no_cqi0
        if src in ("auto", "sinr") and csi.sinr_eff_db is not None:
            e = np.asarray(csi.sinr_eff_db, dtype=np.float64)
            if csi.cqi_wb is not None:  # fall back to the CQI where no unquantized value exists
                # PT: recai no CQI onde não existe valor não quantizado
                e = np.where(np.isfinite(e), e, self._cqi_gamma(csi.cqi_wb[:, None], n_b * self.nre)[:, 0])
            e = np.clip(np.nan_to_num(e, nan=_GAMMA_MIN_DB), _GAMMA_MIN_DB, _GAMMA_MAX_DB)
            return np.broadcast_to(e[:, None], (n_u, n_b))[rows, cols], no_cqi0
        if csi.cqi_wb is None:
            raise ValueError("CSI report has neither sinr_rb_lin, sinr_eff_db nor cqi_wb")
        cqi_wb = np.asarray(csi.cqi_wb, dtype=np.int64)
        if csi.cqi_sb is not None and csi.subband_size_rb:
            sb, size = subband_index(n_b, int(csi.subband_size_rb))
            g_sb = self._cqi_gamma(np.asarray(csi.cqi_sb, dtype=np.int64), (size * self.nre)[None, :])  # [U,S]
            g = g_sb[:, sb] if isinstance(rows, slice) else g_sb[rows, sb[cols]]
        else:
            g = np.broadcast_to(self._cqi_gamma(cqi_wb[:, None], n_b * self.nre), (n_u, n_b))[rows, cols]
        return g, cqi_wb == 0

    def _cqi_gamma(self, q: np.ndarray, n_re: np.ndarray | int) -> np.ndarray:
        """γ_th(CQI) [dB] for CQI ``q`` on a block of ``n_re`` REs (broadcast). The curve lookup
        runs once per distinct N_RE (cached for the run) and is then gathered by CQI index.

        PT-BR: γ_th(CQI) [dB] para o CQI ``q`` num bloco de ``n_re`` REs (com broadcasting). A consulta às curvas é
        feita uma vez por N_RE distinto (em cache durante a execução) e depois é reunida pelo índice do CQI.
        """
        q = np.asarray(q, dtype=np.int64)
        qq = uclip(q, 1, 15)
        n = np.asarray(n_re)
        un, inv = np.unique(n, return_inverse=True)
        key = un.tobytes() + str(un.dtype).encode()
        tab = self._cqi_tab.get(key)
        if tab is None:
            tab = self.curves.snr_at_bler(
                self._cqi_mc[np.arange(1, 16)][:, None], un[None, :], self._cqi_target, interp=self.params.bler_interp
            )  # [15, K]: CQI 1..15 / PT: [15, K]: CQI 1..15
            self._cqi_tab[key] = tab
        g = tab[qq - 1, inv.reshape(n.shape)]
        return np.where(q <= 0, g - _CQI0_BACKOFF_DB, g)

    def _adj_db(self, csi: CsiReport) -> tuple[np.ndarray, np.ndarray]:
        g, cqi0 = self._gamma_db(csi)
        if self.params.olla_enabled:
            g = g + self.offset_db[:, None]
        return g, cqi0

    def _tbs_table(self, nu: int) -> np.ndarray:
        """TBS [B+1, n_c] of every RB count × candidate MCS for ``nu`` layers (cached).

        PT-BR: TBS [B+1, n_c] de cada número de RBs × MCS candidato para ``nu`` camadas (em cache).
        """
        t = self._tbs_tab.get(nu)
        if t is None:
            assert self.info is not None
            n_rb = np.arange(self.info.n_rb + 1)
            t = tbs(n_rb[:, None], self._cand[None, :], np.full((n_rb.size, 1), nu), self.params.mcs_table,
                    nre_prb=self.nre)  # fmt: skip
            self._tbs_tab[nu] = t
        return t

    def rb_estimates(self, csi: CsiReport, layers: np.ndarray) -> RbEstimate:
        g, cqi0 = self._adj_db(csi)
        idx = np.searchsorted(self._th_sorted, g, side="right") - 1
        mcs = np.where(idx >= 0, self._best_upto[np.maximum(idx, 0)], 0)
        if self.params.cqi0_policy == "ineligible":
            mcs = np.where(cqi0[:, None], -1, mcs)
        nu = uclip(np.asarray(layers, dtype=np.int64), 1, self._bits.shape[1])
        nu = np.broadcast_to(nu.reshape(-1, 1) if nu.ndim else nu, g.shape)
        bits = np.where(mcs >= 0, self._bits[np.maximum(mcs, 0), nu - 1], 0.0)
        return RbEstimate(sinr_db=g, mcs=mcs.astype(np.int16), bits=bits)

    # ------------------------------------------------------------------ selection / seleção
    def _select(self, csi: CsiReport, rbs: np.ndarray, layers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(MCS [U] (-1 without RBs / CQI-0 ineligible), ESM of γ_adj with the chosen Qm [U] dB).

        PT-BR: (MCS [U] (-1 sem RBs / inelegível por CQI 0), ESM de γ_adj com o Qm escolhido [U] dB).
        """
        rbs = np.asarray(rbs, dtype=bool)
        n_u = rbs.shape[0]
        n_rb = rbs.sum(axis=1)
        nu = np.maximum(np.broadcast_to(np.asarray(layers, dtype=np.int64), (n_u,)), 1)
        mcs_out = np.full(n_u, -1, dtype=np.int16)
        chosen_out = np.full(n_u, np.nan)
        # only the UEs with RBs are evaluated (every step below is row-wise)
        # PT: apenas os UEs com RBs são avaliados (todo passo abaixo é por linha)
        act = np.flatnonzero(n_rb > 0)
        rows_u, cols = np.nonzero(rbs)
        g, cqi0 = self._gamma_at(csi, rows_u, cols)
        if act.size == 0:
            return mcs_out, chosen_out
        if self.params.olla_enabled:
            g = g + self.offset_db[rows_u]
        vals = 10.0 ** (g / 10.0)
        ra = np.cumsum(n_rb > 0)[rows_u] - 1  # compact row index of each entry / PT: índice compacto de cada entrada
        n_a = act.size
        nr, nua = n_rb[act], nu[act]
        n_sym = (self.nre * nr * nua).astype(np.float64)
        n_c = self._cand.size
        if self.params.esm == "miesm":
            (eff_lin,) = miesm_rows_multi(vals, [(ra, n_a)], self._qm)
            eff_db = lin2db_safe(eff_lin)
        else:
            assert self._beta is not None
            eff_db = np.empty((n_a, n_c))
            for i in range(n_c):
                eff_db[:, i] = lin2db_safe(esm_rows(vals, ra, n_a, "eesm", beta_row=np.full(n_a, self._beta[i])))
        mc = np.broadcast_to(self._mc[None, :], (n_a, n_c))
        ns = n_sym[:, None]
        if self.params.selection == "bler":
            p = self.curves.bler_db(eff_db, mc, ns, size_interp=self.params.size_interp, interp=self.params.bler_interp)
            ok = p <= self.params.bler_target
            robust = -p
        else:
            th = self.curves.snr_at_bler(
                mc, ns, self.params.bler_target, size_interp=self.params.size_interp, interp=self.params.bler_interp
            )
            margin = np.nan_to_num(eff_db, nan=-np.inf) - th
            ok = margin >= 0
            robust = margin
        tb = np.empty((n_a, n_c), dtype=np.int64)
        for v in np.unique(nua):
            sel = nua == v
            tb[sel] = self._tbs_table(int(v))[nr[sel]]
        coded = np.maximum(ns * self._qm[None, :], 1.0)
        ok &= (tb + crc_length(tb)) / coded <= self.params.max_code_rate
        score = np.where(ok, tb, -1)
        # largest TBS; among equal TBS the most robust MCS (lowest BLER / largest SNR margin)
        # PT: maior TBS; entre TBS iguais, o MCS mais robusto (menor BLER / maior margem de SNR)
        best = ok & (score == score.max(axis=1, keepdims=True))
        mcs = np.where(ok.any(axis=1), np.argmax(np.where(best, robust, -np.inf), axis=1), 0)
        has = np.ones(n_a, dtype=bool)
        if self.params.cqi0_policy == "ineligible":
            has &= ~cqi0[act]
        mcs = np.where(has, self._cand[mcs], -1)
        mcs_out[act] = mcs
        chosen_out[act] = eff_db[np.arange(n_a), np.maximum(mcs, 0)]
        return mcs_out, chosen_out

    def select(self, csi: CsiReport, rbs: np.ndarray, layers: np.ndarray) -> np.ndarray:
        return self._select(csi, rbs, layers)[0]

    def decide(self, csi: CsiReport, rbs: np.ndarray, layers: np.ndarray) -> LaDecision:
        dec = super().decide(csi, rbs, layers)
        has = np.asarray(dec.mcs) >= 0
        self.last_mcs[has] = np.asarray(dec.mcs)[has]
        return dec

    def sinr_estimate_db(self, csi: CsiReport, rbs: np.ndarray) -> np.ndarray:
        return self._select(csi, rbs, np.ones(np.asarray(rbs).shape[0], dtype=np.int64))[1]

    def tbs(self, mcs: np.ndarray, rbs: np.ndarray, layers: np.ndarray, csi: CsiReport) -> np.ndarray:
        n_rb = np.asarray(rbs, dtype=bool).sum(axis=1)
        nu = np.maximum(np.asarray(layers, dtype=np.int64), 1)
        return tbs(n_rb, np.asarray(mcs, dtype=np.int64), nu, self.params.mcs_table, nre_prb=self.nre)

    def modcod(self, mcs: np.ndarray) -> np.ndarray:
        m = np.asarray(mcs, dtype=np.int64)
        table = MCS_TO_MODCOD[self.params.mcs_table]
        return np.where((m >= 0) & (m < table.size), table[np.clip(m, 0, table.size - 1)], -1).astype(np.int32)

    # ------------------------------------------------------------------ OLLA
    def update(self, ue: np.ndarray, ack: np.ndarray, first_tx: np.ndarray) -> None:
        if not self.params.olla_enabled:
            return
        ue = np.asarray(ue, dtype=np.int64)
        sel = np.asarray(first_tx, dtype=bool)
        u, a = ue[sel], np.asarray(ack, dtype=bool)[sel]
        if u.size == 0:
            return
        step = np.where(a, self.s_up_db, -self.params.s_down_db)
        if self.params.anti_windup:
            last = self.last_mcs[u]
            step = np.where((a & (last >= self._cand[-1])) | (~a & (last == 0)), 0.0, step)
        lim = self.params.offset_max_db
        if np.unique(u).size == u.size:
            self.offset_db[u] = np.clip(self.offset_db[u] + step, -lim, lim)
        else:  # several feedbacks of one UE in the same call: apply in order
            # PT: vários feedbacks de um UE na mesma chamada: aplicar em ordem
            for ui, si in zip(u, step, strict=True):
                self.offset_db[ui] = min(max(self.offset_db[ui] + si, -lim), lim)

    def reset_offset(self, ue: np.ndarray | None = None) -> None:
        """Reset Δ (e.g. after a handover, ``reset_on_handover``); ``None`` = every UE.

        PT-BR: Zera Δ (p.ex. após um handover, ``reset_on_handover``); ``None`` = todos os UEs.
        """
        init = float(np.clip(self.params.offset_init_db, -self.params.offset_max_db, self.params.offset_max_db))
        if ue is None:
            self.offset_db[:] = init
        else:
            self.offset_db[np.asarray(ue, dtype=np.int64)] = init
