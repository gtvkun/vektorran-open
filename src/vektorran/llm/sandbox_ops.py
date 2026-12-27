"""Child side of ``design-reward``: short DRL training with a candidate reward (runs ONLY in the sandbox).

:func:`train_reward` is the ``llm_reward`` operation of :mod:`vektorran.mcp.sandbox`: the candidate reward
plugin has already been imported under the audit hook by the sandbox child, this function trains the
scaffold's agent (``vektor new drl-scheduler`` → ``agent.py``: ``custom`` = its pure-PyTorch DDPG, or the SB3
algorithms ``ddpg``/``td3``/``sac``/``ppo``) on that reward, records reward statistics during training and
evaluates the deterministic policy on the evaluation seeds. The parent re-validates every number it gets
back (the child ran untrusted code).

PT-BR: Lado do filho do ``design-reward``: treinamento DRL curto com uma recompensa candidata (executado SOMENTE no
sandbox).

:func:`train_reward` é a operação ``llm_reward`` de :mod:`vektorran.mcp.sandbox`: o plugin da recompensa candidata
já foi importado sob o audit hook pelo filho do sandbox; esta função treina o agente do scaffold (``vektor new
drl-scheduler`` → ``agent.py``: ``custom`` = o DDPG em PyTorch puro dele, ou os algoritmos SB3
``ddpg``/``td3``/``sac``/``ppo``) com essa recompensa, registra estatísticas da recompensa durante o treino e
avalia a política determinística nas sementes de avaliação. O pai revalida todo número que recebe de volta (o
filho rodou código não confiável).
"""

from __future__ import annotations

import importlib.util
import math
from typing import Any

import numpy as np

__all__ = ["train_reward"]

#: Per-episode KPIs recorded during training (for the reward reflection).
#: PT-BR: KPIs por episódio registrados durante o treinamento (para a reflexão da recompensa).
EPISODE_KPIS = ("tput_mean_mbps", "tput_p5_mbps", "cell_tput_mbps", "jain", "bler", "delay_violation")


def _recorder(env: Any) -> Any:
    import gymnasium as gym

    class Recorder(gym.Wrapper):
        """Keep every step reward and per-episode KPIs. PT-BR: Guarda toda recompensa de passo e KPIs por episódio."""

        def __init__(self, inner: Any):
            super().__init__(inner)
            self.rewards: list[float] = []
            self.episodes: list[dict[str, float]] = []
            self._ep: list[float] = []

        def step(self, action: Any) -> Any:
            obs, r, term, trunc, info = self.env.step(action)
            self.rewards.append(float(r))
            self._ep.append(float(r))
            if term or trunc:
                base: Any = self.env.unwrapped  # a VektorRanEnv / PT: um VektorRanEnv
                m = base.episode_metrics()
                row = {k: float(m[k]) for k in EPISODE_KPIS if k in m}
                row["reward_mean"] = float(np.mean(self._ep)) if self._ep else 0.0
                self.episodes.append(row)
                self._ep = []
            return obs, r, term, trunc, info

    return Recorder(env)


def _stats(rewards: list[float], episodes: list[dict[str, float]]) -> dict[str, Any]:
    r = np.asarray(rewards, dtype=float)
    fin = r[np.isfinite(r)]
    out: dict[str, Any] = {"n_steps": int(r.size), "n_episodes": len(episodes), "non_finite": int(r.size - fin.size)}
    if fin.size:
        out.update(mean=float(fin.mean()), std=float(fin.std()), min=float(fin.min()), max=float(fin.max()))
        out["quarters"] = [float(q.mean()) if q.size else math.nan for q in np.array_split(fin, 4)]
    corr: dict[str, float] = {}
    if len(episodes) >= 3:
        x = np.array([e["reward_mean"] for e in episodes])
        for k in EPISODE_KPIS:
            y = np.array([e.get(k, math.nan) for e in episodes])
            if np.all(np.isfinite(y)) and x.std() > 0 and y.std() > 0:
                corr[k] = float(np.corrcoef(x, y)[0, 1])
    out["corr_episode_reward_vs_kpi"] = corr
    out["episodes"] = episodes[-50:]
    return out


def train_reward(payload: dict[str, Any]) -> dict[str, Any]:  # pragma: no cover - runs in the sandbox child
    """Train on reward ``payload["reward"]`` and evaluate (see module docstring).

    PT-BR: Treina com a recompensa ``payload["reward"]`` e avalia (ver a docstring do módulo).
    """
    import torch

    from vektorran.rl.env import VektorRanEnv
    from vektorran.rl.evaluation import run_episode
    from vektorran.rl.wrappers import SeedCycle

    torch.set_num_threads(1)
    torch.manual_seed(int(payload.get("seed", 0)))
    reward: dict[str, float] = {str(payload["reward"]): 1.0}
    reward.update({str(k): float(v) for k, v in (payload.get("extra_reward") or {}).items()})
    env_kw = dict(payload.get("env") or {})
    env_kw.update(
        reward=reward,
        episode_slots=int(payload["episode_slots"]),
        warmup_slots=int(payload["warmup_slots"]),
    )
    env = VektorRanEnv(payload["scenario"], **env_kw)
    rec = _recorder(SeedCycle(env, [int(s) for s in payload["train_seeds"]]))
    spec = importlib.util.spec_from_file_location("vektor_llm_agent", payload["agent"])
    if spec is None or spec.loader is None:
        raise ImportError("cannot load the scaffold agent")
    agent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(agent)
    steps = int(payload["steps"])
    overrides = {"learning_starts": max(16, min(1000, steps // 5))} if payload["algo"] != "ppo" else {}
    model = agent.make_agent(payload["algo"], rec, seed=int(payload.get("seed", 0)), quick=True, **overrides)
    if hasattr(model, "set_env"):
        model.set_env(rec)
    model.learn(steps)
    stats = _stats(rec.rewards, rec.episodes)
    eval_env = VektorRanEnv(payload["scenario"], **env_kw)
    kpis: dict[str, list[float]] = {}
    for s in payload["eval_seeds"]:
        m = run_episode(eval_env, model, int(s))
        for k, v in m.items():
            kpis.setdefault(k, []).append(float(v))
    return {"ok": True, "kpis": kpis, "train": stats}
