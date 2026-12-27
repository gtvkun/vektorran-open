"""Reinforcement learning for scheduler research (``docs/specs/rl.md``; extra ``[rl]``).

Importing this package registers the Gymnasium environment ``VektorRAN/Scheduling-v0``
(when ``gymnasium`` is installed). Building blocks (catalog kinds, NumPy only):

* ``action`` — :mod:`.actions`: ``scores`` (DDPG/TD3/SAC; ``pf_mult`` a=0 ⇒ PF), ``rb_discrete``
  (MultiDiscrete + mask), ``rule_choice`` (DQN/PPO), ``metric_weights``, ``la_offset``,
  ``hierarchical``;
* ``observation`` — :mod:`.observations`: ``ue_features``, ``ue_rb_tensor``, ``graph``;
* ``reward`` — :mod:`.rewards`: ``throughput``, ``pf_utility``, ``alpha_utility``, ``jain``,
  ``delay_violation``, ``delay_norm``, ``drops``, ``gbr_deficit``, ``bler``, ``rb_usage``, ``invalid``.

Environments and tools (lazy attributes): :class:`VektorRanEnv` (Gymnasium),
:class:`VektorRanParallelEnv` (PettingZoo), :func:`make_env`,
:func:`make_vec_env` (N parallel envs for gymnasium / SB3, :mod:`.vec`), :func:`evaluate`,
:class:`LagrangianWrapper`, :class:`ScalarizeReward`, :func:`record_dataset`,
:func:`load_dataset`, :func:`to_onnx`, :func:`load_model` (SB3 checkpoints, :mod:`.sb3`);
scheduler ``onnx`` (:mod:`.onnx_scheduler`).

Developing your own DRL scheduler (``vektor new drl-scheduler <name>``): base classes for your
observation, reward and action (:mod:`.extend`), contract checks (:mod:`vektorran.testing.rl`),
debugging helpers (:mod:`.debug`), evaluation on a benchmark protocol against every baseline
(:mod:`.harness`, ``vektor rl evaluate <model> --bench <name>``), training-run reader behind the
GUI training monitor (:mod:`.monitor`), per-UE shared actors for SB3 (:mod:`.policies`).

PT-BR: Aprendizado por reforço para pesquisa em escalonadores. Para desenvolver o seu próprio
escalonador DRL (``vektor new drl-scheduler <nome>``): classes base de observação, recompensa e
ação (:mod:`.extend`), verificações de contrato (:mod:`vektorran.testing.rl`), depuração
(:mod:`.debug`), avaliação num protocolo de benchmark contra todas as referências
(:mod:`.harness`), ambientes paralelos para treinamento (:func:`make_vec_env`,
:mod:`.vec`), leitura de execuções de treinamento para o monitor da GUI (:mod:`.monitor`) e atores
por UE compartilhados para o SB3 (:mod:`.policies`).
"""

from __future__ import annotations

import importlib
from typing import Any

ENV_ID = "VektorRAN/Scheduling-v0"

_LAZY = {
    "VektorRanEnv": "vektorran.rl.env",
    "VektorRanParallelEnv": "vektorran.rl.parallel",
    "SchedulingCore": "vektorran.rl.core",
    "make_env": "vektorran.rl.env",
    "evaluate": "vektorran.rl.evaluation",
    "EvalResult": "vektorran.rl.evaluation",
    "LagrangianWrapper": "vektorran.rl.wrappers",
    "ScalarizeReward": "vektorran.rl.wrappers",
    "record_dataset": "vektorran.rl.dataset",
    "load_dataset": "vektorran.rl.dataset",
    "to_onnx": "vektorran.rl.export",
    "OnnxScheduler": "vektorran.rl.onnx_scheduler",
    "graph_to_pyg": "vektorran.rl.observations",
    "cell_view": "vektorran.rl.view",
    "load_model": "vektorran.rl.sb3",
    "make_vec_env": "vektorran.rl.vec",
    "make_env_fns": "vektorran.rl.vec",
    "VecEnvWorkerError": "vektorran.rl.vec",
}


def __getattr__(name: str) -> Any:
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module 'vektorran.rl' has no attribute {name!r}")
    return getattr(importlib.import_module(mod), name)


def register_envs() -> bool:
    """Register ``VektorRAN/Scheduling-v0`` with Gymnasium (False if it is not installed).

    PT-BR: Registra ``VektorRAN/Scheduling-v0`` no Gymnasium (False se ele não estiver instalado).
    """
    try:
        import gymnasium
    except ImportError:
        return False
    if ENV_ID not in gymnasium.registry:
        gymnasium.register(id=ENV_ID, entry_point="vektorran.rl.env:VektorRanEnv")
    return True


register_envs()

__all__ = ["ENV_ID", "register_envs", *sorted(_LAZY)]
