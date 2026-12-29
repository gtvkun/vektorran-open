"""Registered ``link_abstraction`` components: MIESM (default) and EESM with BLER curvesets
(``docs/specs/link_abstraction.md`` §4–§5).

* ``effective_sinr``: ESM over the allocated RBs × layers of each TB (modcod → Qm for MIESM,
  β(modcod) from the curveset for EESM). Unknown modcod (-1) → Gaussian-capacity average.
* ``bler``: ``table`` (curveset, default), ``analytic`` (normal approximation with the
  actual TBS) or ``threshold`` (0/1 at the BLER-target SNR). Block size = ``n_re · layers``.
  A modcod of -1 (e.g. Shannon link adaptation) is resolved to the lowest-efficiency modcod
  whose efficiency ≥ TBS/(N_RE·ν). Output always in [0, 1], never NaN (NaN SINR → 1).
* ``decode``: ACK = U(0,1) ≥ BLER, drawing one uniform per entry (common random numbers).

``harq_state`` is accepted and ignored: HARQ combining is applied by the ``harq`` component
through ``combine`` (combined effective SINR) before ``bler`` is called.

PT-BR: Componentes ``link_abstraction`` registrados: MIESM (padrão) e EESM com curvesets de BLER
(``docs/specs/link_abstraction.md`` §4–§5).

* ``effective_sinr``: ESM sobre os RBs × camadas alocados de cada TB (modcod → Qm para MIESM, β(modcod) do
  curveset para EESM). Modcod desconhecido (-1) → média de capacidade gaussiana.
* ``bler``: ``table`` (curveset, padrão), ``analytic`` (aproximação normal com o TBS real) ou ``threshold``
  (0/1 na SNR do alvo de BLER). Tamanho do bloco = ``n_re · layers``. Um modcod -1 (p.ex. adaptação de enlace
  Shannon) é resolvido para o modcod de menor eficiência cuja eficiência ≥ TBS/(N_RE·ν). Saída sempre em
  [0, 1], nunca NaN (SINR NaN → 1).
* ``decode``: ACK = U(0,1) ≥ BLER, sorteando um uniforme por entrada (números aleatórios comuns).

``harq_state`` é aceito e ignorado: a combinação HARQ é aplicada pelo componente ``harq`` através de
``combine`` (SINR efetiva combinada) antes de ``bler`` ser chamado.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import SystemInfo
from vektorran.core.registry import register
from vektorran.phy.abstraction.analytic import bler_normal_approx
from vektorran.phy.abstraction.curveset import DEFAULT_CURVESET, CurveSet, load_curveset
from vektorran.phy.abstraction.esm import esm_masked, lin2db_safe
from vektorran.phy.tables import MODCODS, crc_length, tbs_from_rate

__all__ = ["EesmAbstraction", "EsmAbstraction", "resolve_modcod"]

_REFS = [
    "K. Brueninghaus et al., 'Link performance models for system level simulations of broadband radio "
    "access systems', IEEE PIMRC 2005 (MIESM/EESM)",
    "Ericsson, R1-031303, 'System-level evaluation of OFDM - further considerations', 3GPP RAN1#35, 2003 (EESM)",
    "IEEE 802.16m-08/004r5, Evaluation Methodology Document, 2009 (PHY abstraction)",
    "G. Caire, G. Taricco, E. Biglieri, 'Bit-interleaved coded modulation', IEEE Trans. IT 44(3), 1998",
    "Y. Polyanskiy, H. V. Poor, S. Verdu, 'Channel coding rate in the finite blocklength regime', "
    "IEEE Trans. IT 56(5), 2010 (analytic curves)",
    "3GPP TS 38.214 V17 §5.1.3 (MCS/TBS), §5.2.2.1 (CQI)",
]

_EFF = MODCODS[:, 2]
_QM = MODCODS[:, 0].astype(np.int64)
_RATE = MODCODS[:, 1] / 1024.0


def resolve_modcod(modcod: np.ndarray, tbs_bits: np.ndarray | None, n_symbols: np.ndarray) -> np.ndarray:
    """Replace modcod -1 by the lowest-efficiency modcod with efficiency ≥ TBS/n_symbols
    (highest if none; lowest if no TBS is known).

    PT-BR: Substitui o modcod -1 pelo modcod de menor eficiência com eficiência ≥ TBS/n_symbols (o mais alto se nenhum;
    o mais baixo se nenhum TBS for conhecido).
    """
    mc = np.asarray(modcod, dtype=np.int64).copy()
    bad = mc < 0
    if not bad.any():
        return mc
    if tbs_bits is None:
        mc[bad] = 0
        return mc
    rate = np.asarray(tbs_bits, dtype=np.float64)[bad] / np.maximum(np.asarray(n_symbols, dtype=np.float64)[bad], 1.0)
    order = np.argsort(_EFF, kind="stable")
    i = np.searchsorted(_EFF[order], rate - 1e-12, side="left")
    mc[bad] = order[np.minimum(i, order.size - 1)]
    return mc


@register(
    "link_abstraction",
    "miesm",
    summary="MIESM (BICM mutual information) effective SINR + AWGN BLER curves (analytic curveset embedded).",
    summary_pt=(
        "SINR efetiva por MIESM (informação mútua BICM) + curvas de BLER em AWGN (curveset analítico embutido)."
    ),
    description=(
        "Effective SINR by mutual-information ESM with exact BICM MI tables (Gauss-Hermite); BLER by "
        "log-linear interpolation of AWGN curves per modcod and block size (curveset 'analytic-v1': "
        "finite-blocklength normal approximation, 1 dB implementation gap), or analytic/threshold modes."
    ),
    references=_REFS,
    status="tested",
    author="VektorRAN contributors",
    examples=[{"bler_mode": "analytic"}, {"bler_mode": "threshold"}, {"esm": "eesm", "size_interp": True}],
)
class EsmAbstraction(Component):
    """Effective-SINR-mapping link abstraction (MIESM by default).

    PT-BR: Abstração de enlace por mapeamento de SINR efetiva (MIESM por padrão).
    """

    class Params(ParamsModel):
        esm: Literal["miesm", "eesm", "mean", "min"] = Field(
            "miesm",
            description="Effective SINR mapping.",
            json_schema_extra={"description_pt": "Mapeamento de SINR efetiva."},
        )
        alpha1: float = Field(
            1.0,
            gt=0,
            le=5,
            description="MIESM calibration α₁ (γ/α₁ inside I_m).",
            json_schema_extra={"description_pt": "Calibração α₁ do MIESM (γ/α₁ dentro de I_m)."},
        )
        alpha2: float = Field(
            1.0,
            gt=0,
            le=5,
            description="MIESM calibration α₂ (scales γ_eff).",
            json_schema_extra={"description_pt": "Calibração α₂ do MIESM (escala γ_eff)."},
        )
        curveset: str = Field(
            DEFAULT_CURVESET,
            description="Embedded curveset name or directory.",
            json_schema_extra={"description_pt": "Nome do curveset embutido ou diretório."},
        )
        beta_file: str | None = Field(
            None,
            description="JSON with 'eesm_beta' [M] overriding the curveset β.",
            json_schema_extra={"description_pt": "JSON com 'eesm_beta' [M] que substitui o β do curveset."},
        )
        eesm_beta: float | None = Field(
            None,
            gt=0,
            description="Single EESM β for every modcod (overrides).",
            json_schema_extra={"description_pt": "β único do EESM para todos os modcods (tem precedência)."},
        )
        bler_mode: Literal["table", "analytic", "threshold"] = Field(
            "table", description="BLER model.", json_schema_extra={"description_pt": "Modelo de BLER."}
        )
        implementation_gap_db: float = Field(
            1.0,
            ge=0,
            le=3,
            description="Gap Δ of the analytic mode.",
            json_schema_extra={"description_pt": "Gap Δ do modo analítico.", "unit": "dB"},
        )
        threshold_bler: float = Field(
            0.1,
            gt=0,
            lt=1,
            description="BLER defining γ_th in 'threshold' mode.",
            json_schema_extra={"description_pt": "BLER que define γ_th no modo 'threshold'."},
        )
        size_interp: bool = Field(
            False,
            description="Interpolate curves in log(N_RE) between reference sizes.",
            json_schema_extra={"description_pt": "Interpola as curvas em log(N_RE) entre os tamanhos de referência."},
        )
        bler_interp: Literal["log", "probit"] = Field(
            "probit",
            description="SNR interpolation domain of the curves: probit (default) or log10(BLER) (spec).",
            json_schema_extra={
                "description_pt": "Domínio de interpolação das curvas em SNR: probit (padrão) ou log10(BLER) (spec)."
            },
        )
        zero_below: float = Field(
            1e-5,
            ge=0,
            lt=1e-2,
            description="BLER values below this are set to 0.",
            json_schema_extra={"description_pt": "Valores de BLER abaixo deste limiar são zerados."},
        )

    params: Params

    def __init__(self, params: Any = None, **overrides: Any) -> None:
        super().__init__(params, **overrides)
        self.curves: CurveSet = load_curveset(self.params.curveset)
        self._beta = self._betas()

    def _betas(self) -> np.ndarray:
        p = self.params
        if p.eesm_beta is not None:
            return np.full(MODCODS.shape[0], float(p.eesm_beta))
        if p.beta_file is not None:
            raw = json.loads(Path(p.beta_file).read_text(encoding="utf-8"))["eesm_beta"]
            b = np.array([np.nan if v is None else float(v) for v in raw])
            if b.size != MODCODS.shape[0]:
                raise ValueError("beta_file must list one β per unified modcod")
        else:
            b = self.curves.eesm_beta if self.curves.eesm_beta is not None else np.full(MODCODS.shape[0], np.nan)
        if p.esm == "eesm" and not np.all(np.isfinite(b)):
            # fall back to the nearest calibrated β of the same modulation order
            # PT: recai no β calibrado mais próximo da mesma ordem de modulação
            ok = np.isfinite(b)
            if not ok.any():
                raise ValueError("no EESM β available: set eesm_beta or beta_file")
            for i in np.flatnonzero(~ok):
                cand = np.flatnonzero(ok & (_QM == _QM[i])) if (ok & (_QM == _QM[i])).any() else np.flatnonzero(ok)
                b[i] = b[cand[np.argmin(np.abs(_EFF[cand] - _EFF[i]))]]
        return b

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)

    # ------------------------------------------------------------------ ESM
    def effective_sinr(self, sinr_layer_lin: np.ndarray, mask: np.ndarray, modcod: np.ndarray) -> np.ndarray:
        mask = np.asarray(mask, dtype=bool)
        n = mask.shape[0]
        mc = np.broadcast_to(np.asarray(modcod, dtype=np.int64), (n,))
        known = mc >= 0
        out = np.full(n, np.nan)
        p = self.params
        if known.any():
            idx = np.flatnonzero(known)
            s = np.broadcast_to(sinr_layer_lin, mask.shape)
            eff = esm_masked(
                s[idx],
                mask[idx],
                p.esm,
                qm_row=_QM[mc[idx]],
                beta_row=self._beta[mc[idx]],
                alpha1=p.alpha1,
                alpha2=p.alpha2,
            )
            out[idx] = eff
        if (~known).any():
            idx = np.flatnonzero(~known)
            out[idx] = esm_masked(np.broadcast_to(sinr_layer_lin, mask.shape)[idx], mask[idx], "capacity")
        return lin2db_safe(out)

    # ------------------------------------------------------------------ BLER
    def bler(
        self,
        sinr_eff_db: np.ndarray,
        modcod: np.ndarray,
        n_re: np.ndarray,
        harq_state: Any = None,
        *,
        tbs_bits: np.ndarray | None = None,
        layers: np.ndarray | None = None,
    ) -> np.ndarray:
        x = np.asarray(sinr_eff_db, dtype=np.float64)
        shape = x.shape
        nu = np.maximum(np.broadcast_to(np.asarray(layers if layers is not None else 1), shape), 1)
        n_sym = np.broadcast_to(np.asarray(n_re, dtype=np.float64), shape) * nu
        mc = resolve_modcod(np.broadcast_to(np.asarray(modcod), shape), tbs_bits, n_sym)
        p = self.params
        if p.bler_mode == "table":
            out = self.curves.bler_db(
                x, mc, n_sym, size_interp=p.size_interp, zero_below=p.zero_below, interp=p.bler_interp
            )
        elif p.bler_mode == "threshold":
            th = self.curves.snr_at_bler(mc, n_sym, p.threshold_bler, size_interp=p.size_interp, interp=p.bler_interp)
            out = np.where(np.nan_to_num(x, nan=-np.inf) >= th, 0.0, 1.0)
        else:
            if tbs_bits is None:
                tb = tbs_from_rate(n_sym, _RATE[mc], _QM[mc], 1)
            else:
                tb = np.broadcast_to(np.asarray(tbs_bits, dtype=np.int64), shape)
            k = tb + crc_length(tb)
            out = bler_normal_approx(x, _QM[mc], n_sym, k, p.implementation_gap_db)
            out = np.where(out < p.zero_below, 0.0, out)
        out = np.where(n_sym <= 0, 1.0, out)
        return np.clip(np.nan_to_num(out, nan=1.0), 0.0, 1.0)

    def decode(self, p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        p = np.asarray(p, dtype=np.float64)
        return rng.random(p.shape) >= p


@register(
    "link_abstraction",
    "eesm",
    summary="EESM effective SINR (β per modcod calibrated to MIESM) + AWGN BLER curves.",
    summary_pt="SINR efetiva por EESM (β por modcod calibrado pelo MIESM) + curvas de BLER em AWGN.",
    references=_REFS,
    status="tested",
    author="VektorRAN contributors",
    examples=[{"bler_mode": "analytic"}, {"eesm_beta": 5.0}],
)
class EesmAbstraction(EsmAbstraction):
    """Exponential effective SINR mapping link abstraction.

    PT-BR: Abstração de enlace por mapeamento exponencial de SINR efetiva.
    """

    class Params(EsmAbstraction.Params):
        esm: Literal["miesm", "eesm", "mean", "min"] = Field(
            "eesm",
            description="Effective SINR mapping.",
            json_schema_extra={"description_pt": "Mapeamento de SINR efetiva."},
        )

    params: Params
