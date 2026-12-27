"""Gymnasium environment ``VektorRAN/Scheduling-v0`` (``docs/specs/rl.md`` §2).

::

    import gymnasium as gym
    import vektorran.rl  # registers the environment

    env = gym.make("VektorRAN/Scheduling-v0", scenario="drl_small", action="scores",
                   observation="ue_features", reward={"pf_utility": 1.0, "throughput": 0.5},
                   agent_cells=[0], episode_slots=500, warmup_slots=50)
    obs, info = env.reset(seed=123)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

One step = ``decision_period`` slots of the agent cell(s). ``terminated`` is always False
(continuing task); ``truncated`` is True after ``episode_slots`` slots. With several agent
cells (``agent_cells=[...]`` or ``"all"``: centralized agent) observations and actions get a
leading dimension ``C_a`` and the reward is the mean of the cell rewards. ``info``:
``action_mask``, ``reward_terms``, ``reward_vec`` (multi-objective), ``costs`` (CMDP),
``invalid_actions``, ``rb_owner``, ``t``, ``slot``, ``slot_type`` (duplex type of the next
decision slot), ``ue_ids`` (global UE of every observation/action slot, ``-1`` = padding) and
``skipped_slots`` (TDD slots without DL simulated since the last decision). With
``decision_period > 1`` the reward is the sum (``reward_aggregation="mean"``: the mean) of the
per-slot rewards and the costs are their mean. ``reset(seed)`` reproduces channels and
traffic (common random numbers); ``options={"scenario_overrides": {...}}`` changes the scenario
(domain randomization) and ``options={"warmup_policy": ...}`` runs the warm-up with a policy.
``action_masks()`` serves ``sb3_contrib.MaskablePPO``.

PT-BR: Ambiente Gymnasium ``VektorRAN/Scheduling-v0`` (``docs/specs/rl.md`` §2). Exemplo: ver acima.

Um passo = ``decision_period`` slots da(s) célula(s) agente. ``terminated`` é sempre False (tarefa contínua);
``truncated`` é True após ``episode_slots`` slots. Com várias células agente (``agent_cells=[...]`` ou
``"all"``: agente centralizado) observações e ações ganham uma dimensão inicial ``C_a`` e a recompensa é a média
das recompensas das células. ``info``: ``action_mask``, ``reward_terms``, ``reward_vec`` (multiobjetivo),
``costs`` (CMDP), ``invalid_actions``, ``rb_owner``, ``t``, ``slot``, ``slot_type`` (tipo de duplexação do slot
da próxima decisão), ``ue_ids`` (UE global de cada posição da observação/ação, ``-1`` = preenchimento) e
``skipped_slots`` (slots TDD sem DL simulados desde a última decisão). Com ``decision_period > 1`` a recompensa é a
soma (``reward_aggregation="mean"``: a média) das recompensas por slot e os custos são a média delas.
``reset(seed)`` reproduz canais e tráfego (números aleatórios comuns); ``options={"scenario_overrides": {...}}``
muda o cenário (randomização de domínio) e ``options={"warmup_policy": ...}`` executa o aquecimento com uma política.
``action_masks()`` atende o ``sb3_contrib.MaskablePPO``.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from vektorran.rl.core import SchedulingCore


def stack_space(space: spaces.Space, n: int) -> spaces.Space:
    """Space of ``n`` stacked per-cell elements (leading dimension ``n``).

    PT-BR: Espaço de ``n`` elementos por célula empilhados (dimensão inicial ``n``).
    """
    if n == 1:
        return space
    if isinstance(space, spaces.Box):
        return spaces.Box(
            np.broadcast_to(space.low, (n, *space.shape)),
            np.broadcast_to(space.high, (n, *space.shape)),
            dtype=space.dtype,
        )
    if isinstance(space, spaces.Discrete):
        return spaces.MultiDiscrete(np.full(n, space.n, dtype=np.int64))
    if isinstance(space, spaces.MultiDiscrete):
        return spaces.MultiDiscrete(np.broadcast_to(space.nvec, (n, *space.nvec.shape)).copy())
    if isinstance(space, spaces.MultiBinary):
        return spaces.MultiBinary([n, *np.atleast_1d(space.n)])
    if isinstance(space, spaces.Dict):
        return spaces.Dict({k: stack_space(s, n) for k, s in space.spaces.items()})
    raise TypeError(f"cannot stack {space}")


def stack(items: list[Any], space: spaces.Space) -> Any:
    if len(items) == 1:
        return items[0]
    if isinstance(space, spaces.Dict):
        return {k: np.stack([np.asarray(x[k]) for x in items]) for k in space.spaces}
    return np.stack([np.asarray(x) for x in items])


def split(action: Any, n: int, space: spaces.Space) -> list[Any]:
    if n == 1:
        return [action]
    if isinstance(space, spaces.Dict):
        return [{k: np.asarray(action[k])[i] for k in space.spaces} for i in range(n)]
    a = np.asarray(action)
    return [a[i] for i in range(n)]


class VektorRanEnv(gym.Env):
    """Single-agent (one or several centralized cells) scheduling environment.

    PT-BR: Ambiente de escalonamento de agente único (uma ou várias células centralizadas).
    """

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(self, scenario: Any = "drl_small", **kwargs: Any):
        super().__init__()
        self.core = SchedulingCore(scenario, **kwargs)
        n = self.core.n_agents
        self._obs1 = self.core.observation_space()
        self._act1 = self.core.action_space()
        self.observation_space = stack_space(self._obs1, n)
        self.action_space = stack_space(self._act1, n)
        self._mask: list[Any] = []
        self._episode = 0  # reset counter: keys the scheduler cache / PT: contador de resets: chave do cache

    # ------------------------------------------------------------------ API
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Any, dict]:
        super().reset(seed=seed)
        sim_seed = int(seed) if seed is not None else int(self.np_random.integers(0, 2**31 - 1))
        opts = options or {}
        obs, info = self.core.reset(sim_seed, opts.get("scenario_overrides"), opts.get("warmup_policy"))
        self._episode += 1
        return self._obs(obs), self._info(info)

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict]:
        obs, rew, truncated, info = self.core.step(split(action, self.core.n_agents, self.action_space))
        return self._obs(obs), float(rew.mean()), False, bool(truncated), self._info(info)

    def step_scheduler(self, scheduler: Any, name: str = "") -> tuple[Any, float, bool, bool, dict]:
        """Step where the agent cells use ``scheduler`` (component or spec) — baselines and
        behaviour policies; ``info["equivalent_action"]`` is the matching action.

        PT-BR: Passo em que as células agente usam ``scheduler`` (componente ou especificação) — referências e políticas
        de comportamento; ``info["equivalent_action"]`` é a ação correspondente.
        """
        if isinstance(scheduler, str | dict):
            name = name or (scheduler if isinstance(scheduler, str) else scheduler["name"])
            scheduler = self._scheduler_cache(scheduler)
        obs, rew, truncated, info = self.core.step_scheduler(scheduler, name)
        info = self._info(info)
        info["equivalent_action"] = stack(info["equivalent_action"], self._act1)
        return self._obs(obs), float(rew.mean()), False, bool(truncated), info

    def _scheduler_cache(self, spec: Any) -> Any:
        # per episode: a scheduler keeps state (averages), so a repeated seed needs a fresh one
        # PT: por episódio: um escalonador tem estado (médias), então uma semente repetida precisa de um novo
        key = (self._episode, repr(spec))
        cache = getattr(self, "_sched_cache", None)
        if cache is None or cache[0] != key:
            self._sched_cache = (key, self.core.make_scheduler(spec))
        return self._sched_cache[1]

    def action_masks(self) -> np.ndarray:
        """Flattened mask (MaskablePPO convention); all True for modes without a mask.

        PT-BR: Máscara achatada (convenção do MaskablePPO); toda True para modos sem máscara.
        """
        m = [x for x in self._mask if x is not None]
        if not m:
            return np.ones(_flat_n(self.action_space), dtype=bool)
        return np.concatenate([np.asarray(x, dtype=bool).reshape(-1) for x in m])

    def episode_metrics(self) -> dict[str, float]:
        return self.core.episode_metrics()

    # ------------------------------------------------------------------ helpers / auxiliares
    def _obs(self, obs: list[Any]) -> Any:
        return stack(obs, self._obs1)

    def _info(self, info: dict[str, Any]) -> dict[str, Any]:
        self._mask = list(info.get("action_mask") or [])
        m = [x for x in self._mask if x is not None]
        out = dict(info)
        out["action_mask"] = (m[0] if len(m) == 1 else np.stack(m)) if m else None
        if "reward_vec" in out and self.core.n_agents == 1:
            out["reward_vec"] = out["reward_vec"][0]
            out["cost_vec"] = out["cost_vec"][0]
            out["invalid_actions"] = int(out["invalid_actions"][0])
            if out.get("rb_owner") is not None:
                out["rb_owner"] = out["rb_owner"][0]
        if "ue_ids" in out:
            ids = out["ue_ids"]
            out["ue_ids"] = ids[0] if self.core.n_agents == 1 else np.stack(ids)
        if "ul_action_mask" in out:  # joint DL+UL mode / PT: modo conjunto DL+UL
            um = [x for x in out["ul_action_mask"] if x is not None]
            out["ul_action_mask"] = (um[0] if len(um) == 1 else np.stack(um)) if um else None
            if self.core.n_agents == 1 and "ul_invalid_actions" in out:
                out["ul_invalid_actions"] = int(out["ul_invalid_actions"][0])
        if out.get("action_mask") is None:
            out.pop("action_mask")
        return out


def _flat_n(space: spaces.Space) -> int:
    if isinstance(space, spaces.Discrete):
        return int(space.n)
    if isinstance(space, spaces.MultiDiscrete):
        return int(np.sum(space.nvec))
    return int(spaces.flatdim(space))


def make_env(scenario: Any = "drl_small", n_envs: int = 1, vectorization: str = "sync", **kwargs: Any) -> Any:
    """One environment, or ``n_envs`` in a ``gymnasium.vector`` Sync/AsyncVectorEnv.

    ``AsyncVectorEnv`` uses subprocesses (``spawn`` on Windows: call it under
    ``if __name__ == "__main__":``). Episode seeds are not managed (gymnasium's ``s + i`` or
    unseeded); for training use :func:`vektorran.rl.vec.make_vec_env` (disjoint seed shards,
    SB3 backend, worker errors).

    PT-BR: Um ambiente, ou ``n_envs`` num Sync/AsyncVectorEnv do ``gymnasium.vector``. O ``AsyncVectorEnv`` usa
    subprocessos (``spawn`` no Windows: chame-o sob ``if __name__ == "__main__":``). As sementes de episódio não são
    gerenciadas (``s + i`` do gymnasium ou sem semente); para treinar use :func:`vektorran.rl.vec.make_vec_env`
    (fatias disjuntas de sementes, backend SB3, erros de worker).
    """
    if n_envs == 1 and vectorization == "none":
        return VektorRanEnv(scenario, **kwargs)
    fns = [lambda: VektorRanEnv(scenario, **kwargs) for _ in range(n_envs)]
    if vectorization == "async":
        return gym.vector.AsyncVectorEnv(fns)
    if vectorization == "sync":
        return gym.vector.SyncVectorEnv(fns)
    return VektorRanEnv(scenario, **kwargs)
