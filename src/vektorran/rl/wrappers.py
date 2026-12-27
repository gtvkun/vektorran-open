"""Gymnasium wrappers (``docs/specs/rl.md`` §6.1, §11).

* :class:`LagrangianWrapper` — CMDP by Lagrangian relaxation (RCPO, Tessler et al. 2019):
  ``r̃_t = r_t − Σ_k λ_k (c_k,t − d_k)`` with ``λ_k ← max(0, λ_k + η (Ĉ_k − d_k))`` at the end
  of every episode (or every ``update_every`` steps), Ĉ_k = mean cost since the last update
  (Altman 1999). Costs come from ``info["costs"]`` (``delay``, ``drop``, ``gbr``);
  ``info["lambda"]`` exposes λ. With SB3, :meth:`update_lambdas` can also be called from a
  callback. Episode statistics (``info["episode_costs"]``, ``info["skipped_slots_total"]``) come
  with the last step.
* :class:`ScalarizeReward` — reward = w · ``info["reward_vec"]`` (multi-objective → scalar).
* :class:`SeedCycle` — successive episodes cycle through a fixed list of seeds (training seeds;
  with ``reset_cache=len(seeds)`` every reset after the first round is a cheap snapshot restore).
* :class:`RunningObsNorm` — observation normalization ``clip((o − μ)/√(σ² + ε), ±c)`` with
  running statistics (:class:`RunningMeanStd`, Welford). The padding UE slots
  (``info["ue_ids"] == -1``) do not update the statistics. :meth:`RunningObsNorm.save` writes the
  ``obs_norm.npz`` read by :func:`vektorran.rl.sb3.load_policy`.
* :class:`RunningRewardScale` — reward divided by the running standard deviation of the
  discounted return (as ``VecNormalize(norm_reward=True)``).
* :class:`FlattenDictAction` — a ``Dict`` of ``Box`` actions (joint DL+UL mode) as one flat
  ``Box`` for libraries without ``Dict`` actions (SB3).

PT-BR: Wrappers do Gymnasium (``docs/specs/rl.md`` §6.1, §11).

* :class:`LagrangianWrapper` — CMDP por relaxação lagrangiana (RCPO, Tessler et al. 2019):
  ``r̃_t = r_t − Σ_k λ_k (c_k,t − d_k)`` com ``λ_k ← max(0, λ_k + η (Ĉ_k − d_k))`` no fim de cada episódio (ou a
  cada ``update_every`` passos), Ĉ_k = custo médio desde a última atualização (Altman 1999). Os custos vêm de
  ``info["costs"]`` (``delay``, ``drop``, ``gbr``); ``info["lambda"]`` expõe λ. Com SB3, :meth:`update_lambdas`
  também pode ser chamado de um callback. As estatísticas do episódio (``info["episode_costs"]``,
  ``info["skipped_slots_total"]``) vêm com o último passo.
* :class:`ScalarizeReward` — recompensa = w · ``info["reward_vec"]`` (multiobjetivo → escalar).
* :class:`SeedCycle` — episódios sucessivos percorrem uma lista fixa de sementes (sementes de treinamento; com
  ``reset_cache=len(seeds)`` todo reset após a primeira volta é uma restauração barata de snapshot).
* :class:`RunningObsNorm` — normalização de observação ``clip((o − μ)/√(σ² + ε), ±c)`` com estatísticas
  correntes (:class:`RunningMeanStd`, Welford). As posições de UE de preenchimento (``info["ue_ids"] == -1``) não
  atualizam as estatísticas. :meth:`RunningObsNorm.save` grava o ``obs_norm.npz`` lido por
  :func:`vektorran.rl.sb3.load_policy`.
* :class:`RunningRewardScale` — recompensa dividida pelo desvio padrão corrente do retorno descontado (como o
  ``VecNormalize(norm_reward=True)``).
* :class:`FlattenDictAction` — um ``Dict`` de ações ``Box`` (modo conjunto DL+UL) como um único ``Box`` plano,
  para bibliotecas sem ações ``Dict`` (SB3).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class LagrangianWrapper(gym.Wrapper):
    """CMDP by Lagrangian relaxation (see module docstring).

    PT-BR: CMDP por relaxação lagrangiana (ver a docstring do módulo).
    """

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
        self._ep_sum = np.zeros(len(self.names))
        self._ep_n = 0
        self._ep_skipped = 0

    def reset(self, **kwargs: Any) -> tuple[Any, dict]:
        obs, info = self.env.reset(**kwargs)
        self._ep_sum[:] = 0.0
        self._ep_n = 0
        self._ep_skipped = 0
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
        self._ep_sum += c
        self._ep_n += 1
        self._ep_skipped += int(info.get("skipped_slots", 0))
        r_tilde = float(r) - float(np.dot(self.lam, c - self.d))
        info["reward_unconstrained"] = float(r)
        if term or trunc:
            # mean cost per decision of the episode (the constraint the λ track), TDD slots skipped
            # PT: custo médio por decisão do episódio (a restrição que os λ seguem), slots TDD pulados
            info["episode_costs"] = {k: float(v) for k, v in zip(self.names, self._ep_sum / self._ep_n, strict=True)}
            info["skipped_slots_total"] = self._ep_skipped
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


class SeedCycle(gym.Wrapper):
    """``reset`` ignores the caller's seed and uses ``seeds[k % len(seeds)]`` (``k`` = episode
    counter, from ``start``; kept in ``.k`` for checkpoints).

    PT-BR: ``reset`` ignora a semente do chamador e usa ``seeds[k % len(seeds)]`` (``k`` = contador de episódios, a
    partir de ``start``; guardado em ``.k`` para checkpoints).
    """

    def __init__(self, env: gym.Env, seeds: Any, start: int = 0):
        super().__init__(env)
        self.seeds = [int(s) for s in seeds]
        if not self.seeds:
            raise ValueError("SeedCycle needs at least one seed")
        self.k = int(start)

    def reset(self, **kwargs: Any) -> tuple[Any, dict]:
        kwargs["seed"] = self.seeds[self.k % len(self.seeds)]
        self.k += 1
        return self.env.reset(**kwargs)


# ============================================================================ normalization / normalização
class RunningMeanStd:
    """Element-wise running mean / variance (Welford / Chan et al. parallel update) with an
    optional mask: masked-out elements neither update nor use the statistics of other elements.
    ``count`` is per element; ``var`` is the population variance (1 before any sample).

    PT-BR: Média / variância correntes por elemento (atualização paralela de Welford / Chan et al.) com máscara
    opcional: elementos fora da máscara não atualizam as estatísticas. ``count`` é por elemento; ``var`` é a variância
    populacional (1 antes de qualquer amostra).
    """

    def __init__(self, shape: tuple[int, ...] = ()):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.m2 = np.zeros(shape, dtype=np.float64)
        self.count = np.zeros(shape, dtype=np.float64)

    @property
    def var(self) -> np.ndarray:
        return np.where(self.count > 0, self.m2 / np.maximum(self.count, 1.0), 1.0)

    def update(self, x: Any, mask: np.ndarray | None = None) -> None:
        """Add one sample ``x`` (shape of the statistics), or a batch ``[n, *shape]``.

        PT-BR: Acrescenta uma amostra ``x`` (forma das estatísticas), ou um lote ``[n, *shape]``.
        """
        x = np.asarray(x, dtype=np.float64)
        if x.shape == self.mean.shape:
            x = x[None]
            mask = None if mask is None else np.asarray(mask, dtype=bool)[None]
        w = np.ones(x.shape, dtype=np.float64) if mask is None else np.broadcast_to(mask, x.shape).astype(np.float64)
        n_b = w.sum(axis=0)
        if not np.any(n_b > 0):
            return
        mean_b = np.where(n_b > 0, (w * x).sum(axis=0) / np.maximum(n_b, 1.0), 0.0)
        m2_b = (w * (x - mean_b) ** 2).sum(axis=0)
        n = self.count + n_b
        delta = mean_b - self.mean
        safe = np.maximum(n, 1.0)
        self.mean = self.mean + delta * n_b / safe
        self.m2 = self.m2 + m2_b + delta**2 * self.count * n_b / safe
        self.count = n

    def state(self) -> dict[str, np.ndarray]:
        return {"mean": self.mean.copy(), "m2": self.m2.copy(), "count": self.count.copy()}

    def load_state(self, st: Mapping[str, Any]) -> None:
        self.mean = np.asarray(st["mean"], dtype=np.float64).copy()
        self.m2 = np.asarray(st["m2"], dtype=np.float64).copy()
        self.count = np.asarray(st["count"], dtype=np.float64).copy()


def padding_mask(ue_ids: Any, shape: tuple[int, ...]) -> np.ndarray | None:
    """Element mask (True = real UE) of an observation of ``shape`` from ``info["ue_ids"]`` when the
    observation is organized by UE slot: leading axes equal to the UE slots (``[U, F]``,
    ``[C_a, U, F]``, ``[U, B, F]``) or the flattened rows of one (``[U·F]``, ``[C_a, U·F]``);
    ``None`` otherwise (graphs, other layouts).

    PT-BR: Máscara por elemento (True = UE real) de uma observação de forma ``shape`` a partir de ``info["ue_ids"]``
    quando a observação é organizada por posição de UE: eixos iniciais iguais às posições (``[U, F]``, ``[C_a, U, F]``,
    ``[U, B, F]``) ou as linhas achatadas de uma delas (``[U·F]``, ``[C_a, U·F]``); ``None`` caso contrário (grafos,
    outros layouts).
    """
    if ue_ids is None:
        return None
    ids = np.asarray(ue_ids)
    valid = ids >= 0
    k = ids.ndim
    if k == 0 or len(shape) < k:
        return None
    if len(shape) > k and tuple(shape[:k]) == ids.shape:
        return np.broadcast_to(valid.reshape(valid.shape + (1,) * (len(shape) - k)), shape)
    if len(shape) == k and tuple(shape[:-1]) == ids.shape[:-1] and shape[-1] % ids.shape[-1] == 0:
        return np.repeat(valid, shape[-1] // ids.shape[-1], axis=-1)
    return None


class RunningObsNorm(gym.Wrapper):
    """Normalize ``Box`` observations (or every ``Box`` of a ``Dict``, e.g. the joint DL+UL mode)
    with running statistics: ``clip((o − μ)/√(σ² + ε), ±clip)``.

    ``mask_padding`` (default True): the UE slots with ``info["ue_ids"] == -1`` (see
    :func:`padding_mask`) do not update the statistics, so a slot that is rarely occupied is not
    dominated by its zero padding. The transform itself is the same for every element (padding
    included), so it can be reproduced from the statistics alone at deployment (ONNX,
    :class:`~vektorran.rl.sb3.NormalizedPolicy`). ``training=False`` freezes the statistics
    (evaluation). :meth:`save` writes ``mean``/``var``/``clip``/``eps`` to an ``npz`` that
    :func:`vektorran.rl.sb3.load_policy` reads (``<model>_obs_norm.npz``).

    PT-BR: Normaliza observações ``Box`` (ou cada ``Box`` de um ``Dict``, ex.: o modo conjunto DL+UL) com estatísticas
    correntes: ``clip((o − μ)/√(σ² + ε), ±clip)``. ``mask_padding`` (padrão True): as posições de UE com
    ``info["ue_ids"] == -1`` (ver :func:`padding_mask`) não atualizam as estatísticas, para que uma posição raramente
    ocupada não seja dominada pelo seu preenchimento zero. A transformação em si é a mesma para todo elemento
    (preenchimento incluído), então pode ser reproduzida apenas com as estatísticas na implantação (ONNX,
    :class:`~vektorran.rl.sb3.NormalizedPolicy`). ``training=False`` congela as estatísticas (avaliação). :meth:`save`
    grava ``mean``/``var``/``clip``/``eps`` num ``npz`` que :func:`vektorran.rl.sb3.load_policy` lê
    (``<modelo>_obs_norm.npz``).
    """

    def __init__(
        self, env: gym.Env, clip: float = 10.0, eps: float = 1e-8, mask_padding: bool = True, training: bool = True
    ):
        super().__init__(env)
        space = env.observation_space
        boxes: dict[str | None, Any]
        if isinstance(space, spaces.Box):
            self._keys: list[str | None] = [None]
            boxes = {None: space}
        elif isinstance(space, spaces.Dict) and all(isinstance(s, spaces.Box) for s in space.spaces.values()):
            self._keys = list(space.spaces)
            boxes = {k: s for k, s in space.spaces.items()}
        else:
            raise TypeError(f"RunningObsNorm needs a Box or a Dict of Box observation space, got {space}")
        self.rms = {k: RunningMeanStd(tuple(b.shape)) for k, b in boxes.items()}
        self.clip = float(clip)
        self.eps = float(eps)
        self.mask_padding = bool(mask_padding)
        self.training = bool(training)
        self.observation_space = self._norm_space(space)

    def _norm_space(self, space: spaces.Space) -> spaces.Space:
        c = self.clip
        if isinstance(space, spaces.Dict):
            return spaces.Dict({k: spaces.Box(-c, c, s.shape, dtype=np.float32) for k, s in space.spaces.items()})
        return spaces.Box(-c, c, space.shape, dtype=np.float32)

    def _process(self, obs: Any, info: Mapping[str, Any]) -> Any:
        out: dict[Any, np.ndarray] = {}
        for k in self._keys:
            x = np.asarray(obs if k is None else obs[k], dtype=np.float64)
            m = padding_mask(info.get("ue_ids"), x.shape) if self.mask_padding else None
            rms = self.rms[k]
            if self.training:
                rms.update(x, m)
            y = np.clip((x - rms.mean) / np.sqrt(rms.var + self.eps), -self.clip, self.clip)
            out[k] = y.astype(np.float32)
        return out[None] if self._keys == [None] else out

    def normalize(self, obs: Any, ue_ids: Any = None) -> Any:
        """Normalize ``obs`` with the current statistics, without updating them.

        PT-BR: Normaliza ``obs`` com as estatísticas atuais, sem atualizá-las.
        """
        training, self.training = self.training, False
        try:
            return self._process(obs, {"ue_ids": ue_ids})
        finally:
            self.training = training

    def reset(self, **kwargs: Any) -> tuple[Any, dict]:
        obs, info = self.env.reset(**kwargs)
        return self._process(obs, info), info

    def step(self, action: Any) -> tuple[Any, SupportsFloat, bool, bool, dict]:
        obs, r, term, trunc, info = self.env.step(action)
        return self._process(obs, info), r, term, trunc, info

    def save(self, path: str | Path) -> Path:
        """Statistics as ``npz`` (no pickle); a ``Dict`` space stores ``<key>/mean`` etc.

        PT-BR: Estatísticas em ``npz`` (sem pickle); um espaço ``Dict`` guarda ``<chave>/mean`` etc.
        """
        arrs: dict[str, Any] = {"clip": self.clip, "eps": self.eps}
        for k, rms in self.rms.items():
            pre = "" if k is None else f"{k}/"
            arrs[pre + "mean"] = rms.mean.astype(np.float32)
            arrs[pre + "var"] = rms.var.astype(np.float32)
            arrs[pre + "count"] = rms.count
        path = Path(path)
        np.savez(path, **arrs)
        return path if path.suffix == ".npz" else path.with_name(path.name + ".npz")

    def load(self, path: str | Path) -> None:
        """Load statistics written by :meth:`save` (``count`` keeps further updates consistent).

        PT-BR: Carrega estatísticas gravadas por :meth:`save` (``count`` mantém as atualizações seguintes coerentes).
        """
        d = np.load(path)
        for k, rms in self.rms.items():
            pre = "" if k is None else f"{k}/"
            count = d[pre + "count"] if pre + "count" in d else np.ones_like(d[pre + "mean"], dtype=np.float64)
            var = np.asarray(d[pre + "var"], dtype=np.float64)
            rms.load_state({"mean": d[pre + "mean"], "m2": var * count, "count": count})
        self.clip = float(d["clip"])
        self.eps = float(d["eps"])


class RunningRewardScale(gym.Wrapper):
    """``r / √(Var[G] + ε)`` with ``G_t = γ G_{t−1} + r_t`` the running discounted return (reset at
    the end of an episode); ``gamma=0`` scales by the standard deviation of the immediate reward.
    The unscaled reward is in ``info["reward_raw"]``. ``training=False`` freezes the statistics.

    PT-BR: ``r / √(Var[G] + ε)`` com ``G_t = γ G_{t−1} + r_t`` o retorno descontado corrente (zerado no fim de um
    episódio); ``gamma=0`` escala pelo desvio padrão da recompensa imediata. A recompensa sem escala fica em
    ``info["reward_raw"]``. ``training=False`` congela as estatísticas.
    """

    def __init__(self, env: gym.Env, gamma: float = 0.99, eps: float = 1e-8, clip: float = 10.0, training: bool = True):
        super().__init__(env)
        self.gamma = float(gamma)
        self.eps = float(eps)
        self.clip = float(clip)
        self.training = bool(training)
        self.rms = RunningMeanStd(())
        self._ret = 0.0

    def reset(self, **kwargs: Any) -> tuple[Any, dict]:
        self._ret = 0.0
        return self.env.reset(**kwargs)

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict]:
        obs, r, term, trunc, info = self.env.step(action)
        if self.training:
            self._ret = self.gamma * self._ret + float(r)
            self.rms.update(np.asarray(self._ret))
        info["reward_raw"] = float(r)
        scaled = float(np.clip(float(r) / np.sqrt(float(self.rms.var) + self.eps), -self.clip, self.clip))
        if term or trunc:
            self._ret = 0.0
        return obs, scaled, term, trunc, info


class FlattenDictAction(gym.ActionWrapper):
    """A ``Dict`` of ``Box`` actions as one flat ``Box`` (keys in space order, each flattened), e.g.
    the joint DL+UL action ``{"dl": [U], "ul": [U]}`` → ``Box([2U])``. The zero action stays the
    zero action, so a PF-residual start (``pf_residual_init``) keeps working.

    PT-BR: Um ``Dict`` de ações ``Box`` como um único ``Box`` plano (chaves na ordem do espaço, cada uma achatada),
    ex.: a ação conjunta DL+UL ``{"dl": [U], "ul": [U]}`` → ``Box([2U])``. A ação zero continua sendo a ação zero,
    então um início residual-PF (``pf_residual_init``) continua funcionando.
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        space = env.action_space
        if not (isinstance(space, spaces.Dict) and all(isinstance(s, spaces.Box) for s in space.spaces.values())):
            raise TypeError(f"FlattenDictAction needs a Dict of Box action space, got {space}")
        boxes: dict[str, Any] = dict(space.spaces)  # every value is a Box (checked above) / PT: todo valor é Box
        self._parts = [(k, s.shape, int(np.prod(s.shape))) for k, s in boxes.items()]
        low = np.concatenate([np.asarray(s.low, dtype=np.float32).reshape(-1) for s in boxes.values()])
        high = np.concatenate([np.asarray(s.high, dtype=np.float32).reshape(-1) for s in boxes.values()])
        self.action_space = spaces.Box(low, high, dtype=np.float32)

    def action(self, action: Any) -> dict[str, np.ndarray]:
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        out, i = {}, 0
        for k, shape, n in self._parts:
            out[k] = a[i : i + n].reshape(shape)
            i += n
        return out
