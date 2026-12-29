"""Base class of the ``csi_predictor`` kind (``docs/specs/csi_prediction.md`` §4).

A predictor receives the CSI reports delivered to the gNB (``update``), one feature row per
UE (real: SINR in dB / CQI; complex: channel coefficients), and forecasts the value at the
time of use (``predict``). :class:`CsiPredictorBase` keeps a per-UE ring buffer of the last
``history`` reports and their measurement slots, so a subclass only implements
:meth:`CsiPredictorBase._forecast`. Helpers give aligned windows (:meth:`window`), the
horizon in report steps (:meth:`horizon_steps`) and pooled / per-UE autocovariances
(:meth:`autocov`), all vectorized over UEs.

PT-BR: Classe base do kind ``csi_predictor`` (``docs/specs/csi_prediction.md`` §4).

Um preditor recebe os relatórios de CSI entregues ao gNB (``update``), uma linha de atributos por UE (real: SINR em dB
/ CQI; complexa: coeficientes de canal), e prevê o valor no instante de uso (``predict``).
:class:`CsiPredictorBase` mantém um buffer circular por UE com os últimos ``history`` relatórios e seus slots de
medição, de modo que uma subclasse implementa apenas :meth:`CsiPredictorBase._forecast`. Funções auxiliares dão
janelas alinhadas (:meth:`window`), o horizonte em passos de relatório (:meth:`horizon_steps`) e autocovariâncias
agregadas / por UE (:meth:`autocov`), todas vetorizadas sobre os UEs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import SystemInfo

__all__ = ["CsiPredictorBase", "solve_toeplitz"]


def solve_toeplitz(r: np.ndarray, rhs: np.ndarray, ridge: float = 1e-3) -> np.ndarray:
    """Solve the Hermitian Toeplitz systems ``R a = rhs`` row-wise, with ``R[i,j] = r(i−j)``
    built from the autocovariances ``r`` [K,≥p] (lag 0..p−1) and ``rhs`` [K,p]; a ridge
    ``ridge·r(0)`` on the diagonal keeps short, noisy estimates well conditioned.

    PT-BR: Resolve linha a linha os sistemas de Toeplitz hermitianos ``R a = rhs``, com ``R[i,j] = r(i−j)``
    montada a partir das autocovariâncias ``r`` [K,≥p] (lags 0..p−1) e ``rhs`` [K,p]; um ridge ``ridge·r(0)`` na
    diagonal mantém bem condicionadas as estimativas curtas e ruidosas.
    """
    _, p = rhs.shape
    i, j = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    lag = np.abs(i - j)
    big = r[:, lag]  # [K,p,p]
    big = np.where((i < j)[None], np.conj(big), big)
    big = big + (ridge * np.real(r[:, 0]) + 1e-12)[:, None, None] * np.eye(p)[None]
    return np.linalg.solve(big, rhs[..., None])[..., 0]


class CsiPredictorBase(Component):
    """History-keeping base class (see module docstring). Subclasses override
    :meth:`_forecast` and optionally :meth:`_on_update` / :meth:`_on_forget`.

    PT-BR: Classe base que guarda o histórico (ver a docstring do módulo). As subclasses sobrescrevem
    :meth:`_forecast` e, opcionalmente, :meth:`_on_update` / :meth:`_on_forget`.
    """

    class Params(ParamsModel):
        history: int = Field(
            32,
            ge=2,
            le=1024,
            description="Reports kept per UE (ring buffer).",
            json_schema_extra={"description_pt": "Relatórios mantidos por UE (buffer circular)."},
        )

    params: Params

    #: Reports needed before :meth:`_forecast` is used (fewer: last value).
    # PT: Relatórios necessários antes de usar :meth:`_forecast` (menos: último valor).
    min_history: int = 1

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        n = info.n_ues
        self.n_ues = n
        self._w = int(self.params.history)
        self._x: np.ndarray | None = None
        self._t = np.zeros((n, self._w), dtype=np.int64)
        self.count = np.zeros(n, dtype=np.int64)

    # ------------------------------------------------------------------ history / histórico
    def _alloc(self, n_f: int, dtype: Any) -> None:
        self._x = np.zeros((self.n_ues, self._w, n_f), dtype=dtype)
        self.count[:] = 0
        self._on_alloc(n_f)

    def update(self, ue: Any, t_meas: Any, x: Any) -> None:
        """Store the reports ``x`` [K,F] of UEs ``ue`` [K] measured at slots ``t_meas`` [K].

        PT-BR: Guarda os relatórios ``x`` [K,F] dos UEs ``ue`` [K] medidos nos slots ``t_meas`` [K].
        """
        ue = np.asarray(ue, dtype=np.int64).reshape(-1)
        if ue.size == 0:
            return
        x = np.asarray(x)
        x = x.reshape(ue.size, -1)
        dt = np.complex128 if np.iscomplexobj(x) else np.float64
        if self._x is None or self._x.shape[2] != x.shape[1] or self._x.dtype != dt:
            self._alloc(x.shape[1], dt)
        assert self._x is not None
        t = np.broadcast_to(np.asarray(t_meas, dtype=np.int64), ue.shape)
        pos = self.count[ue] % self._w
        self._x[ue, pos] = x
        self._t[ue, pos] = t
        self.count[ue] += 1
        self._on_update(ue, t, x.astype(dt, copy=False))

    def forget(self, ue: Any) -> None:
        """Drop the history of ``ue`` (handover / reset of the report chain).

        PT-BR: Descarta o histórico de ``ue`` (handover / reinício da cadeia de relatórios).
        """
        ue = np.asarray(ue, dtype=np.int64).reshape(-1)
        if ue.size:
            self.count[ue] = 0
            self._on_forget(ue)

    def window(self, ue: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Last ``n`` reports of ``ue``, oldest first: values [K,n,F], slots [K,n] and a mask
        [K,n] of the entries that exist (missing ones are left-padded with the oldest value).

        PT-BR: Últimos ``n`` relatórios de ``ue``, do mais antigo ao mais novo: valores [K,n,F], slots [K,n] e uma
        máscara [K,n] das entradas que existem (as ausentes são preenchidas à esquerda com o valor mais antigo).
        """
        assert self._x is not None
        n = min(int(n), self._w)
        c = self.count[ue]
        idx = c[:, None] - n + np.arange(n)[None, :]
        ok = idx >= 0
        oldest = np.maximum(c - np.minimum(c, n), 0)
        idx = np.where(ok, idx, oldest[:, None])
        pos = idx % self._w
        return self._x[ue[:, None], pos], self._t[ue[:, None], pos], ok

    def last(self, ue: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Latest report [K,F] and its measurement slot [K].

        PT-BR: Relatório mais recente [K,F] e o seu slot de medição [K].
        """
        assert self._x is not None
        pos = (self.count[ue] - 1) % self._w
        return self._x[ue, pos], self._t[ue, pos]

    def step_slots(self, ue: np.ndarray) -> np.ndarray:
        """Report spacing [K] in slots (last two reports; 1 with a single report).

        PT-BR: Espaçamento dos relatórios [K] em slots (dois últimos relatórios; 1 com um único relatório).
        """
        _, t, ok = self.window(ue, 2)
        d = t[:, 1] - t[:, 0]
        return np.where(ok[:, 0] & (d > 0), d, 1).astype(np.float64)

    def horizon_steps(self, ue: np.ndarray, t_target: np.ndarray) -> np.ndarray:
        """Horizon from the latest report to ``t_target`` in report steps (≥ 0, fractional).

        PT-BR: Horizonte do relatório mais recente até ``t_target`` em passos de relatório (≥ 0, fracionário).
        """
        _, t_last = self.last(ue)
        return np.maximum(t_target - t_last, 0) / self.step_slots(ue)

    def lagged_normal_eq(
        self, ue: np.ndarray, order: int, horizon: int = 1, demean: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Least-squares (covariance-method) normal equations of the regression of z(n+h) on
        z(n), …, z(n−p+1) over the history window of each UE, pooled over the F columns:
        A [K,p,p] = Σ φ^H φ, b [K,p] = Σ φ^H z(n+h), and the removed means [K,F].

        PT-BR: Equações normais de mínimos quadrados (método da covariância) da regressão de z(n+h) sobre z(n), …,
        z(n−p+1) na janela de histórico de cada UE, agregadas sobre as F colunas: A [K,p,p] = Σ φ^H φ, b [K,p] =
        Σ φ^H z(n+h), e as médias removidas [K,F].
        """
        xw, _, ok = self.window(ue, self._w)
        m = ok[..., None]
        cnt = np.maximum(ok.sum(axis=1), 1)
        mean = (xw * m).sum(axis=1) / cnt[:, None] if demean else np.zeros(xw[:, 0].shape, dtype=xw.dtype)
        z = (xw - mean[:, None, :]) * m
        n = z.shape[1]
        p, h = int(order), int(horizon)
        k = ue.size
        a_mat = np.zeros((k, p, p), dtype=z.dtype)
        b = np.zeros((k, p), dtype=z.dtype)
        if n - h - p + 1 <= 0:
            return a_mat, b, mean
        y = z[:, p - 1 + h :, :]
        cols = [z[:, p - 1 - j : n - h - j, :] for j in range(p)]
        for i in range(p):
            ci = np.conj(cols[i])
            b[:, i] = np.sum(ci * y, axis=(1, 2))
            for j in range(i, p):
                a_mat[:, i, j] = np.sum(ci * cols[j], axis=(1, 2))
                a_mat[:, j, i] = np.conj(a_mat[:, i, j])
        return a_mat, b, mean

    def autocov(
        self, ue: np.ndarray, max_lag: int, pooled: bool = False, demean: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        """Biased autocovariance estimates r(0..max_lag) [K,max_lag+1] (per UE, averaged over
        the F columns; ``pooled`` = one estimate over all the given UEs, broadcast) and the
        window means [K,F] that were removed (zeros if ``demean`` is False). Uses the whole history
        window (reports spaced uniformly in time are assumed, as for periodic CSI).

        PT-BR: Estimativas enviesadas de autocovariância r(0..max_lag) [K,max_lag+1] (por UE, média sobre as F
        colunas; ``pooled`` = uma estimativa sobre todos os UEs dados, difundida) e as médias da janela [K,F] que
        foram removidas (zeros se ``demean`` for False). Usa a janela inteira do histórico (supõe relatórios
        uniformemente espaçados no tempo, como na CSI periódica).
        """
        xw, _, ok = self.window(ue, self._w)
        m = ok[..., None]
        cnt = np.maximum(ok.sum(axis=1), 1)
        mean = (xw * m).sum(axis=1) / cnt[:, None]
        if not demean:
            mean = np.zeros_like(mean)
        z = (xw - mean[:, None, :]) * m
        n = z.shape[1]
        n_f = z.shape[2]
        r = np.zeros((ue.size, max_lag + 1), dtype=z.dtype)
        for k in range(min(max_lag, n - 1) + 1):
            r[:, k] = np.sum(z[:, k:, :] * np.conj(z[:, : n - k, :]), axis=(1, 2))
        if pooled:
            tot = r.sum(axis=0, keepdims=True) / max(float(cnt.sum() * n_f), 1.0)
            return np.broadcast_to(tot, r.shape).copy(), mean
        return r / (cnt[:, None] * n_f), mean

    # ------------------------------------------------------------------ prediction / predição
    def predict(self, ue: Any, t_target: Any) -> np.ndarray:
        """Forecast [K,F] for UEs ``ue`` at slots ``t_target`` (scalar or [K]). UEs without
        history get 0; UEs with fewer than ``min_history`` reports get their last value.

        PT-BR: Previsão [K,F] para os UEs ``ue`` nos slots ``t_target`` (escalar ou [K]). UEs sem histórico recebem
        0; UEs com menos de ``min_history`` relatórios recebem o último valor.
        """
        ue = np.asarray(ue, dtype=np.int64).reshape(-1)
        if self._x is None:
            return np.zeros((ue.size, 1))
        t = np.broadcast_to(np.asarray(t_target, dtype=np.int64), ue.shape)
        out = np.zeros((ue.size, self._x.shape[2]), dtype=self._x.dtype)
        has = self.count[ue] > 0
        if has.any():
            u = ue[has]
            out[has] = self.last(u)[0]
            full = self.count[u] >= self.min_history
            if full.any():
                out[np.flatnonzero(has)[full]] = self._forecast(u[full], t[has][full])
        return out

    def _forecast(self, ue: np.ndarray, t_target: np.ndarray) -> np.ndarray:
        """Subclass hook: forecast [K,F] for UEs with ≥ ``min_history`` reports.

        PT-BR: Gancho da subclasse: previsão [K,F] para UEs com ≥ ``min_history`` relatórios.
        """
        return self.last(ue)[0]

    def _on_alloc(self, n_f: int) -> None:
        """Called when the feature width / dtype is (re)allocated.

        PT-BR: Chamado quando a largura / tipo dos atributos é (re)alocado.
        """

    def _on_update(self, ue: np.ndarray, t_meas: np.ndarray, x: np.ndarray) -> None:
        """Called after new reports were stored.

        PT-BR: Chamado depois que novos relatórios foram guardados.
        """

    def _on_forget(self, ue: np.ndarray) -> None:
        """Called after the history of ``ue`` was dropped.

        PT-BR: Chamado depois que o histórico de ``ue`` foi descartado.
        """
