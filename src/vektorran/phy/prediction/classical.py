"""Classical CSI predictors (``docs/specs/csi_prediction.md`` §5.1).

* ``none`` — no prediction: the aged report is used as is (default; ``csi/predictive``
  bypasses it, so the run is bit-exact with the plain CSI model).
* ``last_value`` — the same estimate, but computed through the prediction pipeline.
* ``linear`` — first-order extrapolation from the last two reports.
* ``ar`` — AR(p) by Yule–Walker on the report history, iterated to the horizon.
* ``wiener`` — direct h-step linear MMSE (Wiener) predictor from the same autocovariances.
* ``kalman`` — Kalman filter on a local-level + AR(1) state model, with the time step in
  slots (handles any report period and horizon).

All work on real (dB / CQI) and complex (channel coefficient) features; the autocovariances
are estimated online from the last ``history`` reports (per UE or pooled over UEs).

PT-BR: Preditores clássicos de CSI (``docs/specs/csi_prediction.md`` §5.1).

* ``none`` — sem predição: o relatório envelhecido é usado como está (padrão; ``csi/predictive`` o contorna, então a
  execução é idêntica bit a bit à do modelo de CSI puro).
* ``last_value`` — a mesma estimativa, mas calculada pelo pipeline de predição.
* ``linear`` — extrapolação de primeira ordem a partir dos dois últimos relatórios.
* ``ar`` — AR(p) por Yule–Walker sobre o histórico de relatórios, iterado até o horizonte.
* ``wiener`` — preditor linear MMSE (Wiener) direto de h passos a partir das mesmas autocovariâncias.
* ``kalman`` — filtro de Kalman num modelo de estado nível local + AR(1), com o passo de tempo em slots (aceita
  qualquer período de relatório e horizonte).

Todos funcionam com atributos reais (dB / CQI) e complexos (coeficientes de canal); as autocovariâncias são
estimadas online a partir dos últimos ``history`` relatórios (por UE ou agregadas sobre os UEs).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field

from vektorran.core.interfaces import SystemInfo
from vektorran.core.registry import register
from vektorran.phy.prediction.base import CsiPredictorBase, solve_toeplitz

__all__ = ["ArPredictor", "KalmanPredictor", "LastValuePredictor", "LinearPredictor", "NoPredictor", "WienerPredictor"]

_MAX_STEPS = 64

_REFS_AR = [
    "P. J. Brockwell, R. A. Davis, 'Time Series: Theory and Methods', 2nd ed., Springer 1991, §3.6, §5.1 "
    "(Yule-Walker, best linear predictor)",
    "A. Duel-Hallen, 'Fading channel prediction for mobile radio adaptive transmission systems', "
    "Proc. IEEE 95(12), 2007",
]


def _interp_steps(preds: list[np.ndarray], hs: np.ndarray) -> np.ndarray:
    """Linear interpolation of integer-step forecasts ``preds[h]`` [K,F] at fractional ``hs``.

    PT-BR: Interpolação linear das previsões em passos inteiros ``preds[h]`` [K,F] no ``hs`` fracionário.
    """
    stack = np.stack(preds, axis=0)  # [H+1,K,F]
    hs = np.clip(hs, 0.0, len(preds) - 1)
    lo = np.floor(hs).astype(np.int64)
    hi = np.minimum(lo + 1, len(preds) - 1)
    f = (hs - lo)[:, None]
    k = np.arange(hs.size)
    return (1.0 - f) * stack[lo, k] + f * stack[hi, k]


@register(
    "csi_predictor",
    "none",
    summary="No prediction: the aged report is used as is (default; bypassed by csi/predictive, bit-exact).",
    summary_pt=(
        "Sem predição: o relatório envelhecido é usado como está (padrão; "
        "contornado por csi/predictive, bit a bit idêntico)."
    ),
    references=["3GPP TS 38.214 V17 §5.2.2.5 (CSI reference resource timing)"],
    status="tested",
    author="VektorRAN contributors",
)
class NoPredictor(CsiPredictorBase):
    """Zero-order hold (no prediction).

    PT-BR: Retenção de ordem zero (sem predição).
    """


@register(
    "csi_predictor",
    "last_value",
    summary="Last delivered report (zero-order hold) computed through the prediction pipeline (baseline).",
    summary_pt="Último relatório entregue (retenção de ordem zero) calculado pelo pipeline de predição (referência).",
    references=["3GPP TR 38.843 V18 §6.2.2 (CSI prediction: 'sample-and-hold' baseline)"],
    status="tested",
    author="VektorRAN contributors",
)
class LastValuePredictor(NoPredictor):
    """Explicit last-value baseline (same output as ``none``, but not bypassed).

    PT-BR: Baseline explícito do último valor (mesma saída de ``none``, mas sem contorno).
    """


@register(
    "csi_predictor",
    "linear",
    summary="Linear extrapolation from the last two reports (optionally damped / clamped).",
    summary_pt="Extrapolação linear a partir dos dois últimos relatórios (opcionalmente amortecida / limitada).",
    references=["A. Duel-Hallen, Proc. IEEE 95(12), 2007 (extrapolation baselines)"],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"damping": 0.5, "max_steps": 1.0}],
)
class LinearPredictor(CsiPredictorBase):
    """x̂(n+h) = x(n) + d·h·(x(n) − x(n−1)), h in report steps (clamped at ``max_steps``).

    PT-BR: x̂(n+h) = x(n) + d·h·(x(n) − x(n−1)), h em passos de relatório (limitado a ``max_steps``).
    """

    class Params(CsiPredictorBase.Params):
        damping: float = Field(
            1.0,
            ge=0.0,
            le=1.0,
            description="Slope factor d.",
            json_schema_extra={"description_pt": "Fator de inclinação d."},
        )
        max_steps: float = Field(
            2.0,
            ge=0.0,
            le=16.0,
            description="Horizon clamp (report steps).",
            json_schema_extra={"description_pt": "Limite do horizonte (em passos de relatório)."},
        )

    params: Params

    min_history = 2

    def _forecast(self, ue: np.ndarray, t_target: np.ndarray) -> np.ndarray:
        xw, _, _ = self.window(ue, 2)
        h = np.minimum(self.horizon_steps(ue, t_target), self.params.max_steps)
        return xw[:, 1] + self.params.damping * h[:, None] * (xw[:, 1] - xw[:, 0])


class _YwBase(CsiPredictorBase):
    """Shared parameters of the Yule–Walker based predictors.

    PT-BR: Parâmetros comuns dos preditores baseados em Yule–Walker.
    """

    class Params(CsiPredictorBase.Params):
        order: int = Field(
            4,
            ge=1,
            le=32,
            description="Model order p (reports).",
            json_schema_extra={"description_pt": "Ordem p do modelo (em relatórios)."},
        )
        pooling: Literal["ue", "all"] = Field(
            "ue",
            description="Autocovariance per UE ('ue', pooled fallback while short) or pooled over UEs.",
            json_schema_extra={
                "description_pt": (
                    "Autocovariância por UE ('ue', agregada enquanto o histórico é curto) ou agregada entre UEs."
                )
            },
        )
        min_fit: int | None = Field(
            None,
            ge=2,
            le=1024,
            description="Reports before a per-UE fit (None: 2p+4).",
            json_schema_extra={"description_pt": "Relatórios antes de um ajuste por UE (None: 2p+4)."},
        )
        ridge: float = Field(
            1e-3,
            ge=0.0,
            le=1.0,
            description="Diagonal loading (fraction of r(0)).",
            json_schema_extra={"description_pt": "Carregamento diagonal (fração de r(0))."},
        )
        demean: Literal["auto", "window", "none"] = Field(
            "auto",
            description="Remove the history mean ('auto': for real features, not for complex coefficients).",
            json_schema_extra={
                "description_pt": (
                    "Remove a média do histórico ('auto': para atributos reais, não para coeficientes complexos)."
                )
            },
        )

    params: Params

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        p = self.params
        self._min_fit = min(p.min_fit if p.min_fit is not None else 2 * p.order + 4, p.history)
        self.min_history = min(self._min_fit, 2)

    def _demean(self) -> bool:
        d = self.params.demean
        return d == "window" or (d == "auto" and self._x is not None and not np.iscomplexobj(self._x))

    def _acov(self, ue: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
        """Per-UE autocovariances where enough history exists, else the pooled estimate of
        the UEs that have it (else of all the given UEs).

        PT-BR: Autocovariâncias por UE onde há histórico suficiente; senão a estimativa agregada dos UEs que o
        têm (senão de todos os UEs dados).
        """
        dm = self._demean()
        r, mean = self.autocov(ue, max_lag, demean=dm)
        enough = self.count[ue] >= self._min_fit
        if self.params.pooling == "ue" and enough.all():
            return r, mean
        src = np.flatnonzero(self.count >= self._min_fit)
        rp, _ = self.autocov(src if src.size else ue, max_lag, pooled=True, demean=dm)
        if self.params.pooling == "all":
            return np.broadcast_to(rp[:1], r.shape).copy(), mean
        r[~enough] = rp[0]
        return r, mean


@register(
    "csi_predictor",
    "ar",
    summary="AR(p) predictor: least-squares / Yule-Walker fit on the report history (per UE / pooled), iterated.",
    summary_pt=(
        "Preditor AR(p): ajuste por mínimos quadrados / Yule-Walker sobre o "
        "histórico de relatórios (por UE / agregado), iterado."
    ),
    description=(
        "z = x − window mean (real features); 'ls': a = (Σφᴴφ + λI)⁻¹ Σφᴴz(n+1) over the history window "
        "(covariance method), 'yw': a = R⁻¹ r with R[i,j] = r(i−j) (biased estimates, diagonal loading); "
        "ẑ(n+1) = Σ a_k z(n+1−k) iterated; fractional horizons interpolate between integer steps. "
        "`coeffs` fixes the coefficients (e.g. from `vektor csi train --model ar`)."
    ),
    references=_REFS_AR,
    status="tested",
    author="VektorRAN contributors",
    examples=[{"order": 2}, {"order": 6, "pooling": "all"}, {"method": "yw"}, {"coeffs": [0.6, 0.2]}],
)
class ArPredictor(_YwBase):
    """AR(p) predictor (least-squares or Yule–Walker fit).

    PT-BR: Preditor AR(p) (ajuste por mínimos quadrados ou Yule–Walker).
    """

    class Params(_YwBase.Params):
        method: Literal["ls", "yw"] = Field(
            "ls",
            description="Fit: least squares / covariance method ('ls') or Yule-Walker ('yw').",
            json_schema_extra={
                "description_pt": "Ajuste: mínimos quadrados / método da covariância ('ls') ou Yule-Walker ('yw')."
            },
        )
        coeffs: list[float] | None = Field(
            None,
            description="Fixed AR coefficients a_1..a_p (None: fit online).",
            json_schema_extra={"description_pt": "Coeficientes AR fixos a_1..a_p (None: ajuste online)."},
        )

    params: Params

    def coefficients(self, ue: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """AR coefficients [K,p] and removed means [K,F] of ``ue``.

        PT-BR: Coeficientes AR [K,p] e médias removidas [K,F] de ``ue``.
        """
        p = self.params
        dm = self._demean()
        if p.coeffs is not None:
            _, mean = self.autocov(ue, 0, demean=dm)
            a = np.broadcast_to(np.asarray(p.coeffs, dtype=float), (ue.size, len(p.coeffs)))
            return a, mean
        if p.method == "yw":
            r, mean = self._acov(ue, p.order)
            return solve_toeplitz(r, r[:, 1 : p.order + 1], p.ridge), mean
        a_mat, b, mean = self.lagged_normal_eq(ue, p.order, 1, dm)
        enough = self.count[ue] >= self._min_fit
        if p.pooling == "all" or not enough.all():
            src = np.flatnonzero(self.count >= self._min_fit)
            ap, bp, _ = self.lagged_normal_eq(src if src.size else ue, p.order, 1, dm)
            ap, bp = ap.sum(axis=0), bp.sum(axis=0)
            sel = np.ones(ue.size, dtype=bool) if p.pooling == "all" else ~enough
            a_mat[sel], b[sel] = ap, bp
        tr = np.real(np.trace(a_mat, axis1=1, axis2=2)) / p.order
        a_mat = a_mat + (p.ridge * tr + 1e-12)[:, None, None] * np.eye(p.order)[None]
        return np.linalg.solve(a_mat, b[..., None])[..., 0], mean

    def _forecast(self, ue: np.ndarray, t_target: np.ndarray) -> np.ndarray:
        a, mean = self.coefficients(ue)
        order = a.shape[1]
        xw, _, ok = self.window(ue, order)
        z = (xw - mean[:, None, :]) * ok[..., None]
        hs = np.minimum(self.horizon_steps(ue, t_target), _MAX_STEPS)
        n_steps = int(np.ceil(hs.max())) if hs.size else 0
        hist = [z[:, i] for i in range(order)]  # oldest first / PT: mais antigo primeiro
        preds = [hist[-1]]
        for _ in range(n_steps):
            nxt = sum(a[:, k, None] * hist[-1 - k] for k in range(order))
            hist.append(nxt)
            preds.append(nxt)
        return mean + _interp_steps(preds, hs)


@register(
    "csi_predictor",
    "wiener",
    summary="Direct h-step Wiener (linear MMSE) predictor from the online autocovariances of the reports.",
    summary_pt=(
        "Preditor de Wiener (MMSE linear) direto de h passos a partir das autocovariâncias online dos relatórios."
    ),
    description=(
        "For each integer horizon h: a_h = R⁻¹ [r(h) … r(h+p−1)]ᵀ, x̂(n+h) = mean + Σ a_h,k z(n−k); "
        "fractional horizons interpolate; h = 0 returns the last report."
    ),
    references=[
        "N. Wiener, 'Extrapolation, Interpolation, and Smoothing of Stationary Time Series', MIT Press 1949",
        "S. M. Kay, 'Fundamentals of Statistical Signal Processing: Estimation Theory', Prentice Hall 1993, §12",
        *_REFS_AR[:1],
    ],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"order": 2}, {"order": 8, "history": 64, "pooling": "all"}],
)
class WienerPredictor(_YwBase):
    """Direct multi-step linear MMSE predictor.

    PT-BR: Preditor linear MMSE direto de múltiplos passos.
    """

    def _forecast(self, ue: np.ndarray, t_target: np.ndarray) -> np.ndarray:
        p = self.params.order
        hs = np.minimum(self.horizon_steps(ue, t_target), _MAX_STEPS)
        n_steps = int(np.ceil(hs.max())) if hs.size else 0
        r, mean = self._acov(ue, p + n_steps)
        xw, _, ok = self.window(ue, p)
        z = ((xw - mean[:, None, :]) * ok[..., None])[:, ::-1]  # newest first / PT: mais novo primeiro
        preds = [z[:, 0]]
        for h in range(1, n_steps + 1):
            a = solve_toeplitz(r, r[:, h : h + p], self.params.ridge)  # [K,p]
            preds.append(np.einsum("kp,kpf->kf", a, z))
        return mean + _interp_steps(preds, hs)


@register(
    "csi_predictor",
    "kalman",
    summary="Kalman filter on a local-level + AR(1) model (time step = slot): x = m + z + v.",
    summary_pt="Filtro de Kalman sobre um modelo de nível local + AR(1) (passo de tempo = slot): x = m + z + v.",
    description=(
        "State [m, z]: m(t+Δ) = m(t) + w_m (var q_level·Δ), z(t+Δ) = ρ^Δ z(t) + w_z (var σ_z²(1−ρ^2Δ)), "
        "report x = m + z + v (var r_meas). ρ (per slot) and σ_z² are estimated online from the lag-1 "
        "autocorrelation of the reports when not given. Forecast at t: m̂ + ρ^(t−t_k) ẑ."
    ),
    references=[
        "R. E. Kalman, 'A new approach to linear filtering and prediction problems', J. Basic Eng. 82, 1960",
        "A. C. Harvey, 'Forecasting, Structural Time Series Models and the Kalman Filter', Cambridge 1989, §2-§3",
        "K. E. Baddour, N. C. Beaulieu, 'Autoregressive modeling for fading channel simulation', IEEE TWC 4(4), 2005",
    ],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"rho": 0.95, "var_fast": 4.0}, {"q_level": 0.01, "r_meas": 0.5, "pooling": "all"}],
)
class KalmanPredictor(CsiPredictorBase):
    """Local-level + AR(1) Kalman predictor.

    PT-BR: Preditor de Kalman nível local + AR(1).
    """

    class Params(CsiPredictorBase.Params):
        rho: float | None = Field(
            None,
            ge=0.0,
            lt=1.0,
            description="AR(1) coefficient per slot of z (None: estimate online).",
            json_schema_extra={"description_pt": "Coeficiente AR(1) de z por slot (None: estimado online)."},
        )
        var_fast: float | None = Field(
            None,
            gt=0.0,
            description="Stationary variance σ_z² (None: estimate online).",
            json_schema_extra={"description_pt": "Variância estacionária σ_z² (None: estimada online)."},
        )
        q_level: float = Field(
            1e-3,
            ge=0.0,
            description="Level random-walk variance per slot.",
            json_schema_extra={"description_pt": "Variância do passeio aleatório do nível por slot."},
        )
        r_meas: float = Field(
            0.1,
            ge=0.0,
            description="Report (measurement / quantization) noise variance.",
            json_schema_extra={"description_pt": "Variância do ruído do relatório (medição / quantização)."},
        )
        pooling: Literal["ue", "all"] = Field(
            "ue",
            description="Online estimates per UE or pooled over UEs.",
            json_schema_extra={"description_pt": "Estimativas online por UE ou agregadas entre UEs."},
        )
        min_fit: int = Field(
            12,
            ge=3,
            le=1024,
            description="Reports before a per-UE estimate.",
            json_schema_extra={"description_pt": "Relatórios antes de uma estimativa por UE."},
        )

    params: Params

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        n = info.n_ues
        self._rho = np.full(n, 0.9 if self.params.rho is None else self.params.rho)
        self._vz = np.full(n, 4.0 if self.params.var_fast is None else self.params.var_fast)
        self._p = np.zeros((n, 2, 2))
        self._ts = np.zeros(n, dtype=np.int64)

    def _on_alloc(self, n_f: int) -> None:
        assert self._x is not None
        self._m = np.zeros((self.n_ues, n_f), dtype=self._x.dtype)
        self._z = np.zeros((self.n_ues, n_f), dtype=self._x.dtype)

    def _estimate(self, ue: np.ndarray) -> None:
        """Online ρ (per slot) and σ_z² from lag-1 autocovariances.

        PT-BR: ρ (por slot) e σ_z² online a partir das autocovariâncias de lag 1.
        """
        p = self.params
        if p.rho is not None and p.var_fast is not None:
            return
        cand = np.flatnonzero(self.count >= p.min_fit)
        if cand.size == 0:
            return
        r, _ = self.autocov(cand, 1, pooled=p.pooling == "all")
        r0 = np.maximum(np.real(r[:, 0]), 1e-12)
        rho_step = np.clip(np.real(r[:, 1]) / r0, 0.0, 0.999)
        step = self.step_slots(cand)
        if p.pooling == "all":
            step = np.full_like(step, np.median(step))
        if p.rho is None:
            self._rho[cand] = rho_step ** (1.0 / step)
        if p.var_fast is None:
            self._vz[cand] = np.maximum(r0 - p.r_meas, 1e-6)
        if p.pooling == "ue":
            short = np.setdiff1d(ue, cand)
            if short.size:
                if p.rho is None:
                    self._rho[short] = np.median(self._rho[cand])
                if p.var_fast is None:
                    self._vz[short] = np.median(self._vz[cand])
        else:
            self._rho[:] = self._rho[cand[0]]
            self._vz[:] = self._vz[cand[0]]

    def _on_update(self, ue: np.ndarray, t_meas: np.ndarray, x: np.ndarray) -> None:
        p = self.params
        self._estimate(ue)
        first = self.count[ue] == 1
        if first.any():
            u = ue[first]
            self._m[u] = x[first]
            self._z[u] = 0.0
            v = self._vz[u]
            self._p[u] = np.stack([np.stack([v, 0 * v], -1), np.stack([0 * v, v], -1)], -2)
            self._ts[u] = t_meas[first]
        rest = ~first
        if not rest.any():
            return
        u, y = ue[rest], x[rest]
        dt = np.maximum(t_meas[rest] - self._ts[u], 0).astype(float)
        a = self._rho[u] ** dt
        # time update / PT: atualização temporal
        self._z[u] *= a[:, None]
        pm = self._p[u]
        p00 = pm[:, 0, 0] + p.q_level * dt
        p01 = pm[:, 0, 1] * a
        p11 = pm[:, 1, 1] * a * a + self._vz[u] * (1.0 - a * a)
        # measurement update, H = [1, 1] / PT: atualização de medição, H = [1, 1]
        s = p00 + 2.0 * p01 + p11 + p.r_meas
        k0 = (p00 + p01) / s
        k1 = (p01 + p11) / s
        innov = y - self._m[u] - self._z[u]
        self._m[u] += k0[:, None] * innov
        self._z[u] += k1[:, None] * innov
        h0, h1 = p00 + p01, p01 + p11
        n00 = p00 - k0 * h0
        n01 = p01 - k0 * h1
        n11 = p11 - k1 * h1
        self._p[u] = np.stack([np.stack([n00, n01], -1), np.stack([n01, n11], -1)], -2)
        self._ts[u] = t_meas[rest]

    def innovation_var(self, ue: np.ndarray, dt: float) -> np.ndarray:
        """Predicted report variance S = H P⁻ Hᵀ + r for a step of ``dt`` slots (diagnostics).

        PT-BR: Variância prevista do relatório S = H P⁻ Hᵀ + r para um passo de ``dt`` slots (diagnóstico).
        """
        a = self._rho[ue] ** dt
        pm = self._p[ue]
        p00 = pm[:, 0, 0] + self.params.q_level * dt
        p01 = pm[:, 0, 1] * a
        p11 = pm[:, 1, 1] * a * a + self._vz[ue] * (1.0 - a * a)
        return p00 + 2.0 * p01 + p11 + self.params.r_meas

    def _forecast(self, ue: np.ndarray, t_target: np.ndarray) -> np.ndarray:
        dt = np.maximum(t_target - self._ts[ue], 0).astype(float)
        return self._m[ue] + (self._rho[ue] ** dt)[:, None] * self._z[ue]

    def _on_forget(self, ue: np.ndarray) -> None:
        if self._x is not None:
            self._m[ue] = 0.0
            self._z[ue] = 0.0
