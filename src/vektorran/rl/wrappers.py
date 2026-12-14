"""Gymnasium wrappers (``docs/specs/rl.md`` §6.1, §11).

* :class:`LagrangianWrapper` — CMDP by Lagrangian relaxation (RCPO, Tessler et al. 2019):
  ``r̃_t = r_t − Σ_k λ_k (c_k,t − d_k)`` with ``λ_k ← max(0, λ_k + η (Ĉ_k − d_k))`` at the end
  of every episode (or every ``update_every`` steps), Ĉ_k = mean cost since the last update
  (Altman 1999). Costs come from ``info["costs"]`` (``delay``, ``drop``, ``gbr``);
  ``info["lambda"]`` exposes λ. With SB3, :meth:`update_lambdas` can also be called from a
  callback.
* :class:`ScalarizeReward` — reward = w · ``info["reward_vec"]`` (multi-objective → scalar).

PT-BR: Wrappers do Gymnasium (``docs/specs/rl.md`` §6.1, §11).

* :class:`LagrangianWrapper` — CMDP por relaxação lagrangiana (RCPO, Tessler et al. 2019):
  ``r̃_t = r_t − Σ_k λ_k (c_k,t − d_k)`` com ``λ_k ← max(0, λ_k + η (Ĉ_k − d_k))`` no fim de cada episódio (ou a
  cada ``update_every`` passos), Ĉ_k = custo médio desde a última atualização (Altman 1999). Os custos vêm de
  ``info["costs"]`` (``delay``, ``drop``, ``gbr``); ``info["lambda"]`` expõe λ. Com SB3, :meth:`update_lambdas`
  também pode ser chamado de um callback.
* :class:`ScalarizeReward` — recompensa = w · ``info["reward_vec"]`` (multiobjetivo → escalar).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import gymnasium as gym
import numpy as np


class LagrangianWrapper(gym.Wrapper):
    def __init__(
        self,
        env: gym.Env,
        thresholds: Mapping[str, float],
        lr: float = 0.05,
        lambda_init: float | Mapping[str, float] = 0.0,
        update_every: int | None = None,
    ):
        super().__init__(env)
        self.names = list(thresholds)
        self.d = np.array([float(thresholds[k]) for k in self.names])
        if isinstance(lambda_init, Mapping):
            self.lam = np.array([float(lambda_init.get(k, 0.0)) for k in self.names])
        else:
            self.lam = np.full(len(self.names), float(lambda_init))
        self.lr = float(lr)
        self.update_every = update_every
        self._sum = np.zeros(len(self.names))
        self._n = 0

    def reset(self, **kwargs: Any) -> tuple[Any, dict]:
        obs, info = self.env.reset(**kwargs)
        info["lambda"] = self.lambdas
        return obs, info

    @property
    def lambdas(self) -> dict[str, float]:
        return {k: float(v) for k, v in zip(self.names, self.lam, strict=True)}

    def update_lambdas(self) -> None:
        """λ ← max(0, λ + η (Ĉ − d)) with Ĉ the mean cost since the last update.

        PT-BR: λ ← max(0, λ + η (Ĉ − d)) com Ĉ o custo médio desde a última atualização.
        """
        if self._n == 0:
            return
        c_hat = self._sum / self._n
        self.lam = np.maximum(0.0, self.lam + self.lr * (c_hat - self.d))
        self._sum[:] = 0.0
        self._n = 0

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict]:
        obs, r, term, trunc, info = self.env.step(action)
        costs = info.get("costs", {})
        c = np.array([float(costs.get(k, 0.0)) for k in self.names])
        self._sum += c
        self._n += 1
        r_tilde = float(r) - float(np.dot(self.lam, c - self.d))
        info["reward_unconstrained"] = float(r)
        if term or trunc or (self.update_every and self._n >= self.update_every):
            self.update_lambdas()
        info["lambda"] = self.lambdas
        return obs, r_tilde, term, trunc, info


class ScalarizeReward(gym.Wrapper):
    """reward = Σ_k w_k · reward_vec_k (weights by term name, or an array in term order).

    PT-BR: recompensa = Σ_k w_k · reward_vec_k (pesos por nome de termo, ou um array na ordem dos termos).
    """

    def __init__(self, env: gym.Env, weights: Mapping[str, float] | np.ndarray | list[float]):
        super().__init__(env)
        names = list(getattr(env.unwrapped, "core").reward_names)  # noqa: B009
        if isinstance(weights, Mapping):
            unknown = set(weights) - set(names)
            if unknown:
                raise ValueError(f"unknown reward terms {sorted(unknown)}; the env computes {names}")
            self.w = np.array([float(weights.get(n, 0.0)) for n in names])
        else:
            self.w = np.asarray(weights, dtype=float)
            if self.w.shape != (len(names),):
                raise ValueError(f"weights must have {len(names)} entries ({names})")

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict]:
        obs, _r, term, trunc, info = self.env.step(action)
        vec = np.asarray(info["reward_vec"], dtype=float)
        vec = vec.mean(axis=0) if vec.ndim == 2 else vec
        return obs, float(self.w @ vec), term, trunc, info
