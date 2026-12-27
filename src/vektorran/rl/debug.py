"""Debugging helpers for a DRL scheduler: inspect observations and rewards, check that actions
matter, and decompose the reward per term.

* :func:`inspect_env` — run a few steps (random, neutral or your policy) and dump, per step, the
  observation statistics and every reward term; :class:`Inspection` lists the problems found
  (NaN/inf, values outside the space, constant or always-zero features, reward terms that
  dominate or never move, reward scale far from order 1).
* :func:`action_sensitivity` — at real states of the environment, how often does a random
  action change the allocation compared with the neutral action, and how many RBs change?
  Zero means the agent cannot influence the scheduler (a bug in your action mapping).
* :func:`reward_decomposition` — per-term contribution ``w_k · r_k`` over an episode, for your
  policy and for baselines (which term drives the return, and how it compares to PF).

The CLI exposes them as ``vektor rl inspect`` (see ``vektor rl inspect --help``).

PT-BR: Ferramentas de depuração para um escalonador DRL: inspecionar observações e
recompensas, conferir se as ações importam e decompor a recompensa por termo.
:func:`inspect_env` executa alguns passos e registra estatísticas da observação e cada termo de
recompensa, apontando problemas (NaN/inf, valores fora do espaço, atributos constantes,
termos dominantes ou parados, escala longe da ordem de 1). :func:`action_sensitivity` mede, em
estados reais, com que frequência uma ação aleatória muda a alocação em relação à ação neutra.
:func:`reward_decomposition` dá a contribuição ``w_k · r_k`` de cada termo num episódio, para a
sua política e para as referências. A CLI expõe tudo como ``vektor rl inspect``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["Inspection", "action_sensitivity", "inspect_env", "reward_decomposition"]


def _make_env(env: Any, **kwargs: Any) -> Any:
    if isinstance(env, str):
        from vektorran.rl.env import VektorRanEnv

        return VektorRanEnv(env, **kwargs)
    return env


def _weights(core: Any) -> dict[str, float]:
    """Effective weight ``scale · w_k`` of every reward term (before clipping).

    PT-BR: Peso efetivo ``scale · w_k`` de cada termo de recompensa (antes do recorte).
    """
    rs = core.rewards
    return {n: rs.scale * w for n, w in zip(rs.names, rs.weights, strict=True)}


def _is_scheduler(name: Any) -> bool:
    from vektorran.core import registry
    from vektorran.core.registry import UnknownComponentError

    if not isinstance(name, str) or name in ("neutral", "random"):
        return False
    try:
        registry.get("scheduler", name)
    except UnknownComponentError:
        return False
    return True


def _actor(env: Any, policy: Any) -> Any:
    """``obs -> action``: ``"random"``, ``"neutral"`` or a policy (``predict`` / callable).

    PT-BR: ``obs -> ação``: ``"random"``, ``"neutral"`` ou uma política (``predict`` / função).
    """
    if policy is None or policy == "neutral":
        core = env.unwrapped.core
        neutral = core.action.neutral()
        return lambda _o: neutral if core.n_agents == 1 else np.stack([neutral] * core.n_agents)
    if policy == "random":
        return lambda _o: env.action_space.sample()
    if hasattr(policy, "predict"):
        return lambda o: policy.predict(o, deterministic=True)[0]
    return policy


@dataclass
class Inspection:
    """Result of :func:`inspect_env`: per-step ``rows`` and the ``problems`` found.

    PT-BR: Resultado de :func:`inspect_env`: ``rows`` por passo e os ``problems`` encontrados.
    """

    rows: list[dict[str, Any]]
    feature_names: list[str]
    obs: np.ndarray  # [T, ...] observations / PT: observações
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def feature_table(self) -> list[dict[str, Any]]:
        """Min / mean / max / fraction of zeros of every observation column (per-UE layouts:
        columns are features, rows pooled over UE slots).

        PT-BR: Mín / média / máx / fração de zeros de cada coluna da observação (layouts por UE:
        colunas são atributos, linhas agregadas sobre as posições de UE).
        """
        x = self.obs.reshape(self.obs.shape[0], -1)
        f = len(self.feature_names)
        if f and x.shape[1] % f == 0:
            x = x.reshape(-1, f)
            names = self.feature_names
        else:
            names = [f"x{i}" for i in range(x.shape[1])]
        return [
            {"feature": n, "min": float(np.nanmin(c)), "mean": float(np.nanmean(c)), "max": float(np.nanmax(c)),
             "zeros": float(np.mean(c == 0)), "std": float(np.nanstd(c))}
            for n, c in zip(names, x.T, strict=True)
        ]  # fmt: skip

    def to_text(self) -> str:
        lines = [f"{len(self.rows)} steps; observation shape {tuple(self.obs.shape[1:])}", ""]
        lines.append(f"{'feature':<16}{'min':>9}{'mean':>9}{'max':>9}{'std':>9}{'zeros':>8}")
        for r in self.feature_table():
            lines.append(
                f"{r['feature'][:15]:<16}{r['min']:>9.3g}{r['mean']:>9.3g}{r['max']:>9.3g}{r['std']:>9.3g}{r['zeros']:>8.2f}"
            )
        terms = [k for k in self.rows[0] if k.startswith("w·")] if self.rows else []
        if terms:
            lines += ["", f"{'reward term':<22}{'mean':>10}{'std':>10}{'min':>10}{'max':>10}"]
            for k in [*terms, "reward"]:
                v = np.array([r[k] for r in self.rows], dtype=float)
                lines.append(f"{k[:21]:<22}{v.mean():>10.4g}{v.std():>10.4g}{v.min():>10.4g}{v.max():>10.4g}")
        lines += ["", "problems:" if self.problems else "no problems found"]
        lines += [f"  - {p}" for p in self.problems]
        return "\n".join(lines)


def inspect_env(
    env: Any, policy: Any = "random", steps: int = 50, seed: int = 0, max_reward: float = 50.0, **env_kwargs: Any
) -> Inspection:
    """Run ``steps`` decisions and check observations and rewards (see module docstring).

    ``env``: a ``VektorRanEnv`` or a scenario name / YAML path (``env_kwargs`` are passed on).

    PT-BR: Executa ``steps`` decisões e confere observações e recompensas. ``env``: um
    ``VektorRanEnv`` ou nome de cenário / caminho YAML (``env_kwargs`` são repassados).
    """
    env = _make_env(env, **env_kwargs)
    core = env.unwrapped.core
    env.action_space.seed(seed)
    act = _actor(env, policy)
    obs, _ = env.reset(seed=seed)
    weights = _weights(core)
    rows, all_obs = [], [np.asarray(obs, dtype=np.float64)]
    problems: list[str] = []
    space = env.observation_space
    for t in range(steps):
        o2, r, term, trunc, info = env.step(act(obs))
        x = np.asarray(o2, dtype=np.float64)
        row: dict[str, Any] = {"t": t, "reward": float(r)}
        for k, v in info.get("reward_terms", {}).items():
            row[k] = float(v)
            if weights.get(k, 1.0) != 0:  # zero-weight terms are inactive / PT: termos com peso 0 estão inativos
                row[f"w·{k}"] = float(weights.get(k, 1.0)) * float(v)
        row["obs_nan"] = int(np.sum(~np.isfinite(x)))
        row["obs_min"], row["obs_max"] = float(np.nanmin(x)), float(np.nanmax(x))
        rows.append(row)
        if row["obs_nan"] and not any("NaN" in p for p in problems):
            problems.append(f"step {t}: observation has {row['obs_nan']} NaN/inf values")
        if hasattr(space, "contains") and not space.contains(np.asarray(o2, dtype=space.dtype)):
            if not any("outside" in p for p in problems):
                problems.append(
                    f"step {t}: observation outside its space (min {row['obs_min']:.3g}, max {row['obs_max']:.3g})"
                )
        if not np.isfinite(r):
            problems.append(f"step {t}: reward is {r}")
        all_obs.append(x)
        obs = o2
        if term or trunc:
            obs, _ = env.reset(seed=seed + t + 1)
    names = list(getattr(core.observation, "features", None) or [])
    ins = Inspection(rows, names, np.stack(all_obs))
    for f in ins.feature_table():
        if f["std"] == 0 and f["zeros"] < 1:
            problems.append(f"feature {f['feature']!r} is constant ({f['mean']:.3g}): it carries no information")
        elif f["zeros"] == 1:
            problems.append(f"feature {f['feature']!r} is always 0")
    rew = np.array([r["reward"] for r in rows])
    if rew.size and np.abs(rew).max() > max_reward:
        problems.append(f"|reward| reaches {np.abs(rew).max():.3g}: scale terms to order 1 per step")
    if rew.size > 1 and rew.std() == 0:
        problems.append("the reward never changes")
    terms = [k for k in (rows[0] if rows else {}) if k.startswith("w·")]
    if len(terms) > 1:
        share = {k: float(np.mean(np.abs([r[k] for r in rows]))) for k in terms}
        tot = sum(share.values()) or 1.0
        for k, s in share.items():
            if s / tot > 0.95:
                problems.append(f"term {k[2:]!r} is {100 * s / tot:.0f} % of |reward|: the others barely matter")
            elif s == 0:
                problems.append(f"term {k[2:]!r} is always 0")
    ins.problems = problems
    return ins


def action_sensitivity(
    env: Any, n_states: int = 20, n_actions: int = 5, seed: int = 0, **env_kwargs: Any
) -> dict[str, float]:
    """How much random actions change the allocation of the agent cells vs the neutral action.

    Returns ``changed_fraction`` (pairs state/action whose allocation differs) and
    ``rb_changed`` (mean fraction of RBs with a different owner). States come from a
    neutral-action rollout; the environment state is not modified by the probes.

    PT-BR: Quanto ações aleatórias mudam a alocação das células agentes em relação à ação
    neutra. Retorna ``changed_fraction`` (pares estado/ação cuja alocação difere) e
    ``rb_changed`` (fração média de RBs com outro dono). Os estados vêm de um rollout com a ação
    neutra; as sondagens não mudam o estado do ambiente.
    """
    from vektorran.rl.materialize import Materializer

    env = _make_env(env, **env_kwargs)
    core = env.unwrapped.core
    env.action_space.seed(seed)
    neutral = _actor(env, "neutral")
    obs, _ = env.reset(seed=seed)
    space = core.action.space(core.info)
    space.seed(seed)
    changed = 0
    rb = []
    total = 0

    def alloc(a: Any) -> np.ndarray:
        m = Materializer()
        m.reset(core.info)
        dec = [core.action.to_scheduler(a, core.ctx, view=v) for v in core.views]
        return np.asarray(m.allocate_decisions(core.ctx, dec).rb_owner)[core.agent_cells]

    for _ in range(n_states):
        base = alloc(core.action.neutral())
        for _ in range(n_actions):
            other = alloc(space.sample())
            diff = float(np.mean(base != other))
            rb.append(diff)
            changed += int(diff > 0)
            total += 1
        obs, _r, term, trunc, _ = env.step(neutral(obs))
        if term or trunc:
            obs, _ = env.reset(seed=seed + 1)
    return {"changed_fraction": changed / max(total, 1), "rb_changed": float(np.mean(rb)) if rb else 0.0}


def reward_decomposition(
    env: Any, policies: dict[str, Any] | None = None, seed: int = 0, **env_kwargs: Any
) -> list[dict[str, Any]]:
    """Per-term return ``Σ_t w_k · r_k`` over one episode for each policy (``"neutral"``,
    ``"random"``, a scheduler name such as ``"proportional_fair"``, or a policy object).

    PT-BR: Retorno por termo ``Σ_t w_k · r_k`` num episódio para cada política (``"neutral"``,
    ``"random"``, nome de escalonador como ``"proportional_fair"`` ou um objeto política).
    """
    env = _make_env(env, **env_kwargs)
    core = env.unwrapped.core
    weights = _weights(core)
    policies = policies or {"neutral": "neutral", "proportional_fair": "proportional_fair", "random": "random"}
    out = []
    for label, pol in policies.items():
        is_sched = _is_scheduler(pol)
        env.action_space.seed(seed)
        obs, _ = env.reset(seed=seed)
        sums: dict[str, float] = {}
        ret = 0.0
        sched = core.make_scheduler(pol) if is_sched else None
        act = None if is_sched else _actor(env, pol)
        done = False
        while not done:
            if sched is not None:
                obs, r, term, trunc, info = env.unwrapped.step_scheduler(sched)
            else:
                assert act is not None
                obs, r, term, trunc, info = env.step(act(obs))
            ret += float(r)
            for k, v in info.get("reward_terms", {}).items():
                sums[k] = sums.get(k, 0.0) + float(weights.get(k, 1.0)) * float(v)
            done = term or trunc
        out.append({"policy": label, "return": ret, **sums})
    return out
