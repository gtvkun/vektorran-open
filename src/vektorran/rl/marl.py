"""Parameter-shared multi-agent training with single-agent libraries (``docs/specs/rl.md`` §3).

:class:`ParallelVecEnv` exposes a PettingZoo ``ParallelEnv`` whose agents all have the same
spaces (e.g. :class:`~vektorran.rl.parallel.VektorRanParallelEnv`) as a Stable-Baselines3
``VecEnv`` with one sub-environment per agent: one ``step`` of the vector env is one step of the
parallel env, and every agent's transition goes into the same replay buffer / rollout — the
standard parameter-sharing recipe (Gupta, Egorov & Kochenderfer 2017; Terry et al. 2020).
Episodes end for all agents together (truncation); the next episode starts automatically with
the next seed of ``seeds`` (``terminal_observation`` is stored in the infos, as SB3 expects).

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
infos, como o SB3 espera). Exemplo: ver acima.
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

    # ------------------------------------------------------------------ VecEnv API / API do VecEnv
    def reset(self) -> np.ndarray:
        obs, _ = self.penv.reset(seed=self._next_seed())
        self._ret[:] = 0.0
        self._len = 0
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
        done = any(term.values()) or any(trunc.values())
        o = self._stack(obs)
        out_infos: list[dict] = []
        for i, a in enumerate(self.agents):
            d = dict(infos.get(a, {}))
            if done:
                d["terminal_observation"] = o[i]
                d["TimeLimit.truncated"] = bool(trunc[a]) and not bool(term[a])
                d["episode"] = {"r": float(self._ret[i]), "l": self._len}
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
        res = getattr(self.penv, method_name)(*args, **kwargs)
        return [res] * len(self._idx(indices))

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
