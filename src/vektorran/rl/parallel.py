"""PettingZoo ``ParallelEnv`` for multi-cell scheduling (``docs/specs/rl.md`` §3).

Agents ``"cell_<c>"`` for ``c`` in ``agent_cells`` (default: every cell); all act every
decision step. Spaces are the per-cell spaces of the single-agent environment. Reward per agent
(``reward_scope``): ``"local"`` (own cell), ``"global"`` (mean over agents) or ``"mixed"``:
``r_c = (1−ρ)·r_local,c + ρ·mean_c' r_local,c'`` (``rho``, default 0.5). ``neighbor_obs=k``
adds, for observations that are arrays, ``k`` rows describing the ``k`` most interfering agent
cells (large-scale received power at the cell's UEs): their RB occupancy in the previous slot
and their load — enabling interference coordination; the observation becomes a ``Dict``
``{"own": ..., "neighbors": [k, B+1]}``.

RLlib: ``ParallelPettingZooEnv(VektorRanParallelEnv(...))`` with a shared policy.

PT-BR: ``ParallelEnv`` do PettingZoo para escalonamento multicelular (``docs/specs/rl.md`` §3).

Agentes ``"cell_<c>"`` para ``c`` em ``agent_cells`` (padrão: todas as células); todos agem a cada passo de
decisão. Os espaços são os espaços por célula do ambiente de agente único. Recompensa por agente
(``reward_scope``): ``"local"`` (própria célula), ``"global"`` (média sobre os agentes) ou ``"mixed"``:
``r_c = (1−ρ)·r_local,c + ρ·mean_c' r_local,c'`` (``rho``, padrão 0,5). ``neighbor_obs=k`` acrescenta, para
observações em array, ``k`` linhas descrevendo as ``k`` células agente mais interferentes (potência recebida de
grande escala nos UEs da célula): sua ocupação de RBs no slot anterior e sua carga — permitindo coordenação de
interferência; a observação se torna um ``Dict`` ``{"own": ..., "neighbors": [k, B+1]}``.

RLlib: ``ParallelPettingZooEnv(VektorRanParallelEnv(...))`` com uma política compartilhada.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from vektorran.rl.core import SchedulingCore


class VektorRanParallelEnv(ParallelEnv):
    metadata = {"name": "vektorran_scheduling_v0", "render_modes": []}

    def __init__(
        self,
        scenario: Any = "drl_small",
        *,
        agent_cells: Any = "all",
        reward_scope: str = "local",
        rho: float = 0.5,
        neighbor_obs: int = 0,
        **kwargs: Any,
    ):
        if reward_scope not in ("local", "global", "mixed"):
            raise ValueError("reward_scope must be local, global or mixed")
        self.core = SchedulingCore(scenario, agent_cells=agent_cells, **kwargs)
        self.reward_scope = reward_scope
        self.rho = float(rho)
        self.k_nb = int(min(neighbor_obs, max(self.core.n_agents - 1, 0)))
        self.possible_agents = [f"cell_{c}" for c in self.core.agent_cells]
        self.agents: list[str] = []
        self._obs1 = self.core.observation_space()
        self._act1 = self.core.action_space()
        if self.k_nb:
            nb = self.core.info.n_rb
            self._obs1 = spaces.Dict(
                {"own": self._obs1, "neighbors": spaces.Box(0.0, 1.0, (self.k_nb, nb + 1), dtype=np.float32)}
            )

    @functools.cache  # noqa: B019
    def observation_space(self, agent: str) -> spaces.Space:
        return self._obs1

    @functools.cache  # noqa: B019
    def action_space(self, agent: str) -> spaces.Space:
        return self._act1

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[dict, dict]:
        if seed is None:
            seed = int(np.random.SeedSequence().generate_state(1)[0] >> 1)
        opts = options or {}
        obs, info = self.core.reset(int(seed), opts.get("scenario_overrides"), opts.get("warmup_policy"))
        self.agents = list(self.possible_agents)
        masks = info["action_mask"]
        infos = {}
        for i, a in enumerate(self.agents):
            d: dict[str, Any] = {"ue_ids": info["ue_ids"][i], "slot_type": info["slot_type"]}
            if masks[i] is not None:
                d["action_mask"] = masks[i]
            infos[a] = d
        return self._obs(obs), infos

    def step(self, actions: dict[str, Any]) -> tuple[dict, dict, dict, dict, dict]:
        acts = [actions[a] for a in self.possible_agents]
        obs, rew, truncated, info = self.core.step(acts)
        if self.reward_scope == "global":
            rew = np.full_like(rew, rew.mean())
        elif self.reward_scope == "mixed":
            rew = (1.0 - self.rho) * rew + self.rho * rew.mean()
        agents = self.possible_agents
        o = self._obs(obs)
        rewards = {a: float(rew[i]) for i, a in enumerate(agents)}
        terms = dict.fromkeys(agents, False)
        truncs = dict.fromkeys(agents, bool(truncated))
        infos = {}
        for i, a in enumerate(agents):
            d = {
                "reward_vec": info["reward_vec"][i],
                "cost_vec": info["cost_vec"][i],
                "invalid_actions": int(info["invalid_actions"][i]),
                "ue_ids": info["ue_ids"][i],
                "slot_type": info["slot_type"],
                "skipped_slots": info["skipped_slots"],
            }
            if info["action_mask"][i] is not None:
                d["action_mask"] = info["action_mask"][i]
            infos[a] = d
        if truncated:
            self.agents = []
        return o, rewards, terms, truncs, infos

    def _obs(self, obs: list[Any]) -> dict[str, Any]:
        if not self.k_nb:
            return {a: obs[i] for i, a in enumerate(self.possible_agents)}
        nb = self._neighbors()
        return {a: {"own": obs[i], "neighbors": nb[i]} for i, a in enumerate(self.possible_agents)}

    def _neighbors(self) -> list[np.ndarray]:
        core = self.core
        sim = core.sim
        cells = np.asarray(core.agent_cells)
        rx = np.asarray(sim.links.rx_rb_mw, dtype=float)  # [C, U]
        serv = np.asarray(core.ctx.serving_cell)
        last = core.last_report
        occ = (
            (np.asarray(last.allocation.rb_owner) >= 0).astype(np.float32)
            if last is not None
            else np.zeros((sim.info.n_cells, sim.info.n_rb), dtype=np.float32)
        )
        load = np.bincount(serv, minlength=sim.info.n_cells)[: sim.info.n_cells] / max(core.u_max, 1)
        out = []
        for c in cells:
            u = serv == c
            strength = rx[cells][:, u].sum(axis=1) if u.any() else rx[cells].sum(axis=1)
            strength = np.where(cells == c, -np.inf, strength)
            top = cells[np.argsort(-strength, kind="stable")[: self.k_nb]]
            out.append(np.concatenate([occ[top], np.minimum(load[top], 1.0)[:, None]], axis=1).astype(np.float32))
        return out

    def render(self) -> None:  # pragma: no cover
        return None

    def close(self) -> None:
        return None
