"""Offline RL datasets (``docs/specs/rl.md`` §10).

Format ``vektorran-offline-v1``: a single compressed ``.npz`` (NumPy only, no extra
dependency) with the episode layout of Minari (Farama) — per episode ``T+1`` observations and
``T`` actions/rewards — concatenated over episodes:

==========================  ======================================================================
key                         content
==========================  ======================================================================
``observations``            ``[ΣT+E, ...]`` (Dict observations: one key ``observations/<k>`` each)
``actions``                 ``[ΣT, ...]`` action of the env's action mode actually applied, or the
                            **equivalent** action when the behaviour policy is a scheduler
                            (exact for ``rb_discrete``, neutral otherwise; ``action_is_equivalent``)
``rewards``                 ``[ΣT]`` float32
``reward_vec``              ``[ΣT, K]`` reward terms (``meta.reward_names``)
``costs``                   ``[ΣT, 3]`` CMDP costs (``meta.cost_names``)
``terminations``            ``[ΣT]`` bool (always False: continuing task)
``truncations``             ``[ΣT]`` bool (True at the last step of each episode)
``action_mask``             ``[ΣT, ...]`` mask before the step (modes with a mask)
``rb_owner``                ``[ΣT, (C_a,) B]`` actual allocation of the agent cell(s) (behaviour
                            cloning in any action mode)
``action_is_equivalent``    ``[ΣT]`` bool
``episode_lengths``         ``[E]`` int64; ``episode_seeds`` ``[E]``
``meta``                    JSON string: ``dataset_id`` (``vektorran/<scenario>/<behavior>-v0``),
                            ``format``, versions, env configuration, behaviour policy, spaces
==========================  ======================================================================

:func:`load_dataset` returns an :class:`OfflineDataset` with ``episodes()`` and
``transitions()`` (``obs, actions, rewards, next_obs, terminals, timeouts`` — D4RL style).
Behaviour policies: any scheduler spec (``"proportional_fair"``, ``"round_robin"``,
``"mlwdf"``...), ``"random_valid"``, ``"pf_eps"`` (PF with probability ε of a random valid
action), a callable ``obs -> action`` or an object with ``predict``.

PT-BR: Conjuntos de dados de RL offline (``docs/specs/rl.md`` §10).

Formato ``vektorran-offline-v1``: um único ``.npz`` comprimido (apenas NumPy, sem dependência extra) com o layout de
episódios do Minari (Farama) — por episódio ``T+1`` observações e ``T`` ações/recompensas — concatenado sobre os
episódios. As chaves estão na tabela acima: observações, ações (a ação aplicada ou, quando a política de
comportamento é um escalonador, a ação **equivalente**), recompensas, termos de recompensa, custos de CMDP,
terminações (sempre False: tarefa contínua), truncamentos, máscara de ação, alocação real (``rb_owner``),
comprimentos e sementes dos episódios e ``meta`` (JSON com ``dataset_id``, formato, versões, configuração do
ambiente, política de comportamento e espaços).

:func:`load_dataset` retorna um :class:`OfflineDataset` com ``episodes()`` e ``transitions()`` (``obs, actions,
rewards, next_obs, terminals, timeouts`` — estilo D4RL). Políticas de comportamento: qualquer especificação de
escalonador (``"proportional_fair"``, ``"round_robin"``, ``"mlwdf"``...), ``"random_valid"``, ``"pf_eps"`` (PF
com probabilidade ε de uma ação válida aleatória), um callable ``obs -> action`` ou um objeto com ``predict``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

FORMAT = "vektorran-offline-v1"


def random_valid_action(env: Any, rng: np.random.Generator) -> Any:
    """A uniformly random action respecting the current mask (if any).

    PT-BR: Uma ação uniformemente aleatória que respeita a máscara atual (se houver).
    """
    base = env.unwrapped
    space = base.action_space
    masks = [m for m in base._mask if m is not None]
    if not masks:
        space.seed(int(rng.integers(2**31 - 1)))
        return space.sample()
    out: list[Any] = []
    for m in masks:
        m = np.asarray(m, dtype=bool)
        if m.ndim == 1:  # Discrete
            out.append(int(rng.choice(np.flatnonzero(m))))
        else:  # [B, n] per-RB choices / PT: [B, n] escolhas por RB
            out.append(np.array([int(rng.choice(np.flatnonzero(row))) for row in m], dtype=np.int64))
    return out[0] if len(out) == 1 else np.stack(out)


def _flat_obs(obs: Any) -> dict[str, np.ndarray]:
    if isinstance(obs, Mapping):
        return {f"observations/{k}": np.asarray(v) for k, v in obs.items()}
    return {"observations": np.asarray(obs)}


def record_dataset(
    env: Any,
    behavior: Any,
    episodes: int,
    path: str | Path,
    *,
    seeds: Iterable[int] | None = None,
    epsilon: float = 0.1,
    rng_seed: int = 0,
) -> Path:
    """Record ``episodes`` episodes of ``behavior`` on ``env`` (a ``VektorRanEnv``) to ``path``.

    PT-BR: Grava ``episodes`` episódios de ``behavior`` em ``env`` (um ``VektorRanEnv``) em ``path``.
    """
    from vektorran import __version__
    from vektorran.core.interfaces import INTERFACE_VERSION
    from vektorran.rl.evaluation import _actor
    from vektorran.rl.rewards import COST_NAMES

    base = env.unwrapped
    core = base.core
    seeds = list(seeds) if seeds is not None else list(range(episodes))
    if len(seeds) < episodes:
        raise ValueError("need one seed per episode")
    rng = np.random.default_rng(rng_seed)
    label = (
        behavior
        if isinstance(behavior, str)
        else (behavior.get("name") if isinstance(behavior, Mapping) else type(behavior).__name__)
    )
    is_sched = isinstance(behavior, str | Mapping) and behavior not in ("random_valid", "pf_eps")
    actor = None if is_sched or behavior in ("random_valid", "pf_eps") else _actor(behavior, base)
    cols: dict[str, list[Any]] = {}
    lengths, ep_seeds = [], []

    def put(key: str, v: Any) -> None:
        cols.setdefault(key, []).append(np.asarray(v))

    for e in range(episodes):
        obs, info = env.reset(seed=int(seeds[e]))
        for k, v in _flat_obs(obs).items():
            put(k, v)
        n = 0
        while True:
            mask = info.get("action_mask")
            if is_sched or (behavior == "pf_eps" and rng.random() >= epsilon):
                obs, r, term, trunc, info = base.step_scheduler(
                    "proportional_fair" if behavior == "pf_eps" else behavior
                )
                a, eq = info["equivalent_action"], True
            else:
                a = random_valid_action(env, rng) if actor is None else actor(obs)
                obs, r, term, trunc, info = env.step(a)
                eq = False
            if isinstance(a, Mapping):
                for k, v in a.items():
                    put(f"actions/{k}", v)
            else:
                put("actions", a)
            put("rewards", np.float32(r))
            put("reward_vec", info["reward_vec"])
            put("costs", info["cost_vec"])
            put("terminations", bool(term))
            put("truncations", bool(trunc))
            put("action_is_equivalent", eq)
            if info.get("rb_owner") is not None:
                put("rb_owner", info["rb_owner"])
            if mask is not None:
                put("action_mask", mask)
            for k, v in _flat_obs(obs).items():
                put(k, v)
            n += 1
            if term or trunc:
                break
        lengths.append(n)
        ep_seeds.append(int(seeds[e]))
    conf = {k: v for k, v in core.conf.items()}
    scen = core.scenario if isinstance(core.scenario, str) else core.sim.config.name
    meta = {
        "format": FORMAT,
        "dataset_id": f"vektorran/{Path(str(scen)).stem}/{label}-v0",
        "vektorran_version": __version__,
        "interface_version": INTERFACE_VERSION,
        "scenario": str(scen),
        "scenario_name": core.sim.config.name,
        "env_config": json.loads(json.dumps(conf, default=str)),
        "agent_cells": core.agent_cells,
        "u_max": core.u_max,
        "behavior": str(label),
        "epsilon": epsilon if behavior == "pf_eps" else None,
        "reward_names": core.reward_names,
        "cost_names": list(COST_NAMES),
        "observation_space": repr(base.observation_space),
        "action_space": repr(base.action_space),
        "episodes": episodes,
    }
    arrays = {k: np.stack(v) for k, v in cols.items()}
    arrays["episode_lengths"] = np.asarray(lengths, dtype=np.int64)
    arrays["episode_seeds"] = np.asarray(ep_seeds, dtype=np.int64)
    arrays["meta"] = np.asarray(json.dumps(meta))
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **cast(dict[str, Any], arrays))
    return path


@dataclass
class OfflineDataset:
    arrays: dict[str, np.ndarray]
    meta: dict[str, Any]

    @property
    def episode_lengths(self) -> np.ndarray:
        return self.arrays["episode_lengths"]

    def _obs_keys(self) -> list[str]:
        return [k for k in self.arrays if k == "observations" or k.startswith("observations/")]

    def _act_keys(self) -> list[str]:
        return [k for k in self.arrays if k == "actions" or k.startswith("actions/")]

    def episodes(self) -> Iterator[dict[str, Any]]:
        """One dict per episode (observations have T+1 entries).

        PT-BR: Um dict por episódio (as observações têm T+1 entradas).
        """
        o0 = a0 = 0
        step_keys = [k for k in self.arrays if k not in ("episode_lengths", "episode_seeds", "meta")]
        step_keys = [k for k in step_keys if k not in self._obs_keys()]
        for t in self.episode_lengths.tolist():
            ep = {k: self.arrays[k][o0 : o0 + t + 1] for k in self._obs_keys()}
            ep.update({k: self.arrays[k][a0 : a0 + t] for k in step_keys})
            yield ep
            o0 += t + 1
            a0 += t

    def transitions(self) -> dict[str, np.ndarray]:
        """Flat transitions ``obs, actions, rewards, next_obs, terminals, timeouts`` (array
        observations/actions only).

        PT-BR: Transições planas ``obs, actions, rewards, next_obs, terminals, timeouts`` (apenas observações/ações em
        array).
        """
        if "observations" not in self.arrays or "actions" not in self.arrays:
            raise ValueError("transitions() needs array (non-Dict) observations and actions")
        obs, nxt = [], []
        o0 = 0
        for t in self.episode_lengths.tolist():
            obs.append(self.arrays["observations"][o0 : o0 + t])
            nxt.append(self.arrays["observations"][o0 + 1 : o0 + t + 1])
            o0 += t + 1
        return {
            "obs": np.concatenate(obs),
            "actions": self.arrays["actions"],
            "rewards": self.arrays["rewards"],
            "next_obs": np.concatenate(nxt),
            "terminals": self.arrays["terminations"],
            "timeouts": self.arrays["truncations"],
        }


def load_dataset(path: str | Path) -> OfflineDataset:
    with np.load(Path(path), allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(str(arrays["meta"]))
    if meta.get("format") != FORMAT:
        raise ValueError(f"unknown dataset format {meta.get('format')!r}")
    return OfflineDataset(arrays=arrays, meta=meta)
