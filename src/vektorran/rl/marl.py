"""Parameter-shared multi-agent training with single-agent libraries (``docs/specs/rl.md`` §3).

:class:`ParallelVecEnv` exposes a PettingZoo ``ParallelEnv`` whose agents all have the same
spaces (e.g. :class:`~vektorran.rl.parallel.VektorRanParallelEnv`) as a Stable-Baselines3
``VecEnv`` with one sub-environment per agent: one ``step`` of the vector env is one step of the
parallel env, and every agent's transition goes into the same replay buffer / rollout — the
standard parameter-sharing recipe (Gupta, Egorov & Kochenderfer 2017; Terry et al. 2020).
Episodes end for all agents together (truncation); the next episode starts automatically with
the next seed of ``seeds`` (``terminal_observation`` is stored in the infos, as SB3 expects).
The per-agent infos of the parallel env (``ue_ids``, ``slot_type``, ``skipped_slots``,
``action_mask``) are passed through; the reset ones go to ``reset_infos`` (SB3 ≥ 2.0) and the
episode summary ``info["episode"]`` also has ``skipped`` (TDD slots without DL simulated in the
episode). ``env_method("action_masks")`` returns one mask per agent (``sb3_contrib``
``MaskablePPO`` with parameter sharing).

::

    from vektorran.rl.parallel import VektorRanParallelEnv
    from vektorran.rl.marl import ParallelVecEnv
    venv = ParallelVecEnv(VektorRanParallelEnv("bench_multicell", agent_cells=[0, 1, 2]), seeds=range(900))
    model = SAC("MlpPolicy", venv)          # one shared actor/critic for the three cells

PT-BR: Treino multiagente com parâmetros compartilhados usando bibliotecas de agente único (``docs/specs/rl.md`` §3).

:class:`ParallelVecEnv` expõe um ``ParallelEnv`` do PettingZoo cujos agentes têm todos os mesmos espaços (ex.:
:class:`~vektorran.rl.parallel.VektorRanParallelEnv`) como um ``VecEnv`` do Stable-Baselines3 com um
subambiente por agente: um ``step`` do ambiente vetorial é um passo do ambiente paralelo, e a transição de cada
agente vai para o mesmo replay buffer / rollout — a receita padrão de compartilhamento de parâmetros (Gupta,
Egorov & Kochenderfer 2017; Terry et al. 2020). Os episódios terminam juntos para todos os agentes (truncamento);
o próximo episódio começa automaticamente com a próxima semente de ``seeds`` (``terminal_observation`` fica nos
infos, como o SB3 espera). Os infos por agente do ambiente paralelo (``ue_ids``, ``slot_type``, ``skipped_slots``,
``action_mask``) são repassados; os do reset vão para ``reset_infos`` (SB3 ≥ 2.0) e o resumo do episódio
``info["episode"]`` também tem ``skipped`` (slots TDD sem DL simulados no episódio). ``env_method("action_masks")``
devolve uma máscara por agente (``MaskablePPO`` do ``sb3_contrib`` com compartilhamento de parâmetros). Exemplo: ver
acima.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnv


class ParallelVecEnv(VecEnv):
    """SB3 ``VecEnv`` view of a PettingZoo ``ParallelEnv`` (one sub-env per agent).

    PT-BR: Visão ``VecEnv`` do SB3 de um ``ParallelEnv`` do PettingZoo (um subambiente por agente).
    """

    def __init__(self, penv: Any, seeds: Iterable[int] | None = None):
        self.penv = penv
        self.agents: list[str] = list(penv.possible_agents)
        a0 = self.agents[0]
        super().__init__(len(self.agents), penv.observation_space(a0), penv.action_space(a0))
        self._seeds = iter(seeds) if seeds is not None else None
        self._actions: np.ndarray | None = None
        self._ret = np.zeros(self.num_envs)
        self._len = 0
        self._skipped = 0
        self._masks: list[Any] = [None] * self.num_envs
        self.render_mode = None

    # ------------------------------------------------------------------ helpers / auxiliares
    def _next_seed(self) -> int | None:
        if self._seeds is None:
            return None
        try:
            return int(next(self._seeds))
        except StopIteration:
            return None

    def _stack(self, obs: dict[str, Any]) -> np.ndarray:
        return np.stack([np.asarray(obs[a]) for a in self.agents])

    def _keep_masks(self, infos: dict[str, Any]) -> None:
        self._masks = [infos.get(a, {}).get("action_mask") for a in self.agents]

    def action_masks(self) -> list[np.ndarray]:
        """Flattened action mask of every agent (all True for modes without a mask).

        PT-BR: Máscara de ação achatada de cada agente (toda True para modos sem máscara).
        """
        from vektorran.rl.env import _flat_n

        n = _flat_n(self.action_space)
        return [np.ones(n, dtype=bool) if m is None else np.asarray(m, dtype=bool).reshape(-1) for m in self._masks]

    # ------------------------------------------------------------------ VecEnv API / API do VecEnv
    def reset(self) -> np.ndarray:
        obs, infos = self.penv.reset(seed=self._next_seed())
        self._ret[:] = 0.0
        self._len = 0
        self._skipped = 0
        self.reset_infos = [dict(infos.get(a, {})) for a in self.agents]
        self._keep_masks(infos)
        return self._stack(obs)

    def step_async(self, actions: np.ndarray) -> None:
        self._actions = np.asarray(actions)

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        assert self._actions is not None
        acts = {a: self._actions[i] for i, a in enumerate(self.agents)}
        obs, rew, term, trunc, infos = self.penv.step(acts)
        r = np.array([rew[a] for a in self.agents], dtype=np.float32)
        self._ret += r
        self._len += 1
        self._skipped += int(infos.get(self.agents[0], {}).get("skipped_slots", 0))
        self._keep_masks(infos)
        done = any(term.values()) or any(trunc.values())
        o = self._stack(obs)
        out_infos: list[dict] = []
        for i, a in enumerate(self.agents):
            d = dict(infos.get(a, {}))
            if done:
                d["terminal_observation"] = o[i]
                d["TimeLimit.truncated"] = bool(trunc[a]) and not bool(term[a])
                d["episode"] = {"r": float(self._ret[i]), "l": self._len, "skipped": self._skipped}
            out_infos.append(d)
        if done:
            o = self.reset()
        return o, r, np.full(self.num_envs, done), out_infos

    def close(self) -> None:
        self.penv.close()

    def get_attr(self, attr_name: str, indices: Any = None) -> list[Any]:
        value = getattr(self.penv, attr_name, None) if attr_name == "render_mode" else getattr(self.penv, attr_name)
        return [value] * len(self._idx(indices))

    def set_attr(self, attr_name: str, value: Any, indices: Any = None) -> None:
        setattr(self.penv, attr_name, value)

    def env_method(self, method_name: str, *args: Any, indices: Any = None, **kwargs: Any) -> list[Any]:
        idx = self._idx(indices)
        if method_name == "action_masks":  # one mask per agent / PT: uma máscara por agente
            masks = self.action_masks()
            return [masks[i] for i in idx]
        res = getattr(self.penv, method_name)(*args, **kwargs)
        return [res] * len(idx)

    def env_is_wrapped(self, wrapper_class: type, indices: Any = None) -> list[bool]:
        return [False] * len(self._idx(indices))

    def seed(self, seed: int | None = None) -> Sequence[int | None]:  # type: ignore[override]
        if seed is not None:
            self._seeds = iter(range(int(seed), int(seed) + 10**6))
        return [seed] * self.num_envs

    def _idx(self, indices: Any) -> list[int]:
        if indices is None:
            return list(range(self.num_envs))
        if isinstance(indices, int):
            return [indices]
        return list(indices)
