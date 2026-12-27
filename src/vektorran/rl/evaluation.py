"""Paired evaluation of a policy against classic schedulers (``docs/specs/rl.md`` §7).

Every policy (the learned one and each baseline scheduler) runs one episode per evaluation
seed; with the same seed all of them see the same channels and traffic arrivals (common random
numbers), so differences are compared **per seed** (paired), with bootstrap confidence intervals
(10⁴ resamples by default). Evaluation seeds (default 1000–1019) must be disjoint from the
training seeds.

``policy`` may be a scheduler spec (``"proportional_fair"``, ``{"name": ..., "params": ...}``),
an object with ``predict(obs, deterministic=True)`` (Stable-Baselines3; ``action_masks=`` is
passed when accepted, e.g. MaskablePPO) or a callable ``obs -> action``.

PT-BR: Avaliação pareada de uma política contra escalonadores clássicos (``docs/specs/rl.md`` §7).

Cada política (a aprendida e cada escalonador de referência) executa um episódio por semente de avaliação; com a
mesma semente todas veem os mesmos canais e chegadas de tráfego (números aleatórios comuns), então as diferenças
são comparadas **por semente** (pareadas), com intervalos de confiança bootstrap (10⁴ reamostragens por padrão).
As sementes de avaliação (padrão 1000–1019) devem ser disjuntas das sementes de treinamento.

``policy`` pode ser uma especificação de escalonador (``"proportional_fair"``, ``{"name": ..., "params": ...}``), um
objeto com ``predict(obs, deterministic=True)`` (Stable-Baselines3; ``action_masks=`` é passado quando aceito,
ex.: MaskablePPO) ou um callable ``obs -> action``.
"""

from __future__ import annotations

import inspect
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

DEFAULT_METRICS: tuple[str, ...] = ("return", "tput_mean_mbps", "tput_p5_mbps", "cell_tput_mbps", "jain", "bler")


def bootstrap_ci(x: np.ndarray, n_boot: int = 10_000, ci: float = 0.95, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean of ``x``.

    PT-BR: IC bootstrap por percentis da média de ``x``.
    """
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        m = float(x.mean()) if x.size else float("nan")
        return m, m
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, (n_boot, x.size))].mean(axis=1)
    a = (1.0 - ci) / 2.0
    return float(np.quantile(means, a)), float(np.quantile(means, 1.0 - a))


@dataclass
class EvalResult:
    """Per-seed metrics of every policy + summary statistics.

    PT-BR: Métricas por semente de cada política + estatísticas resumidas.
    """

    seeds: list[int]
    metrics: dict[str, dict[str, list[float]]]  # policy -> metric -> per seed / PT: política -> métrica -> por semente
    reference: str
    n_boot: int = 10_000
    ci: float = 0.95
    inference_us: dict[str, list[float]] = field(default_factory=dict)

    def summary(self, metrics: Sequence[str] = DEFAULT_METRICS) -> list[dict[str, Any]]:
        """Rows ``{policy, metric, mean, ci_low, ci_high, diff, diff_ci_low, diff_ci_high}``;
        ``diff`` is the paired difference to the reference policy.

        PT-BR: Linhas ``{policy, metric, mean, ci_low, ci_high, diff, diff_ci_low, diff_ci_high}``; ``diff`` é a
        diferença pareada para a política de referência.
        """
        rows = []
        ref = self.metrics[self.reference]
        for pol, mets in self.metrics.items():
            for m in metrics:
                x = np.asarray(mets[m], dtype=float)
                lo, hi = bootstrap_ci(x, self.n_boot, self.ci)
                d = x - np.asarray(ref[m], dtype=float)
                dlo, dhi = bootstrap_ci(d, self.n_boot, self.ci)
                rows.append(
                    {
                        "policy": pol,
                        "metric": m,
                        "mean": float(x.mean()),
                        "ci_low": lo,
                        "ci_high": hi,
                        "diff": float(d.mean()),
                        "diff_ci_low": dlo,
                        "diff_ci_high": dhi,
                    }
                )
        return rows

    def to_markdown(self, metrics: Sequence[str] = DEFAULT_METRICS) -> str:
        pct = round(self.ci * 100)
        head = "| policy | " + " | ".join(metrics) + " |"
        sep = "|---" * (len(metrics) + 1) + "|"
        rows = {(r["policy"], r["metric"]): r for r in self.summary(metrics)}
        lines = [
            f"{len(self.seeds)} seeds; mean [{pct}% CI]; diff = paired difference to `{self.reference}` [{pct}% CI]",
            "",
            head,
            sep,
        ]
        for pol in self.metrics:
            cells = []
            for m in metrics:
                r = rows[(pol, m)]
                s = f"{r['mean']:.4g} [{r['ci_low']:.4g}, {r['ci_high']:.4g}]"
                if pol != self.reference:
                    s += f"<br>diff {r['diff']:+.3g} [{r['diff_ci_low']:+.3g}, {r['diff_ci_high']:+.3g}]"
                cells.append(s)
            lines.append(f"| {pol} | " + " | ".join(cells) + " |")
        if self.inference_us:
            lines.append("")
            for pol, t in self.inference_us.items():
                a = np.asarray(t)
                lines.append(
                    f"inference `{pol}`: p50 {np.percentile(a, 50):.1f} us, p99 {np.percentile(a, 99):.1f} us per step"
                )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seeds": self.seeds,
            "reference": self.reference,
            "metrics": self.metrics,
            "summary": self.summary(),
            "inference_us_p99": {k: float(np.percentile(v, 99)) for k, v in self.inference_us.items() if v},
        }


def _label(policy: Any) -> str:
    if isinstance(policy, str):
        return policy
    if isinstance(policy, Mapping):
        return str(policy.get("name"))
    return type(policy).__name__


def _actor(policy: Any, env: Any) -> Any:
    if hasattr(policy, "predict"):
        kw = "action_masks" in inspect.signature(policy.predict).parameters

        def act(obs: Any) -> Any:
            if kw:
                return policy.predict(obs, deterministic=True, action_masks=env.action_masks())[0]
            return policy.predict(obs, deterministic=True)[0]

        return act
    if callable(policy):
        return policy
    raise TypeError(f"cannot evaluate {policy!r}")


def run_episode(env: Any, policy: Any, seed: int, times: list[float] | None = None) -> dict[str, float]:
    """One episode of ``policy`` on ``env`` (a :class:`~vektorran.rl.env.VektorRanEnv`).

    PT-BR: Um episódio de ``policy`` em ``env`` (um :class:`~vektorran.rl.env.VektorRanEnv`).
    """
    base = env.unwrapped
    obs, _ = env.reset(seed=int(seed))
    sched = isinstance(policy, str | Mapping)
    act = None if sched else _actor(policy, base)
    while True:
        if sched:
            obs, _, term, trunc, _ = base.step_scheduler(policy)
        else:
            assert act is not None
            t0 = time.perf_counter()
            a = act(obs)
            if times is not None:
                times.append((time.perf_counter() - t0) * 1e6)
            obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            break
    return base.episode_metrics()


def evaluate(
    policy: Any = None,
    env: Any = None,
    *,
    baselines: Iterable[Any] = ("proportional_fair", "round_robin"),
    seeds: Iterable[int] = range(1000, 1020),
    reference: str | None = None,
    name: str | None = None,
    env_kwargs: Mapping[str, Any] | None = None,
    n_boot: int = 10_000,
    ci: float = 0.95,
) -> EvalResult:
    """Evaluate ``policy`` and ``baselines`` on the same seeds (see module docstring).

    ``env``: a ``VektorRanEnv`` (or wrapper); default ``VektorRanEnv(**env_kwargs)``.
    ``reference``: label of the policy the paired differences are taken against (default: the
    first baseline).

    PT-BR: Avalia ``policy`` e ``baselines`` nas mesmas sementes (ver a docstring do módulo). ``env``: um
    ``VektorRanEnv`` (ou wrapper); padrão ``VektorRanEnv(**env_kwargs)``. ``reference``: rótulo da política contra a
    qual as diferenças pareadas são tomadas (padrão: a primeira referência).
    """
    if env is None:
        from vektorran.rl.env import VektorRanEnv

        env = VektorRanEnv(**dict(env_kwargs or {}))
    seeds = [int(s) for s in seeds]
    pols: list[tuple[str, Any]] = []
    if policy is not None:
        pols.append((name or _label(policy), policy))
    pols += [(_label(b), b) for b in baselines]
    out: dict[str, dict[str, list[float]]] = {}
    times: dict[str, list[float]] = {}
    for label, pol in pols:
        res: dict[str, list[float]] = {}
        t: list[float] = []
        for s in seeds:
            m = run_episode(env, pol, s, t)
            for k, v in m.items():
                res.setdefault(k, []).append(float(v))
        out[label] = res
        if t:
            times[label] = t
    ref = reference or (pols[1][0] if policy is not None and len(pols) > 1 else pols[0][0])
    return EvalResult(seeds=seeds, metrics=out, reference=ref, n_boot=n_boot, ci=ci, inference_us=times)
