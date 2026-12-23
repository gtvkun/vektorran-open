"""DRL benchmark suite (``catalog/bench/*.yaml``, ``docs/benchmark_drl.md``).

A benchmark scenario carries, in its ``rl:`` section, the environment defaults (action,
observation, reward, agent cells, episode length) and a ``benchmark:`` block with the evaluation
protocol: ``version``, ``env`` (``gymnasium`` or ``pettingzoo``), inclusive seed ranges
``train_seeds`` / ``val_seeds`` / ``eval_seeds`` (disjoint), ``primary_metric``, ``metrics`` and
``baselines``. :func:`load_benchmark` returns it as a :class:`BenchSpec`; :func:`make_env` builds
the environment of the protocol.

::

    from vektorran.rl.bench import load_benchmark
    spec = load_benchmark("bench_fullbuffer_7")
    env = spec.make_env()                       # VektorRanEnv with the benchmark defaults
    res = spec.evaluate(model, name="TD3")      # paired evaluation on spec.eval_seeds

PT-BR: Suíte de benchmark de DRL (``catalog/bench/*.yaml``, ``docs/benchmark_drl.md``).

Um cenário de benchmark traz, na sua seção ``rl:``, os padrões do ambiente (ação, observação, recompensa, células
agente, duração do episódio) e um bloco ``benchmark:`` com o protocolo de avaliação: ``version``, ``env``
(``gymnasium`` ou ``pettingzoo``), faixas inclusivas de sementes ``train_seeds`` / ``val_seeds`` / ``eval_seeds``
(disjuntas), ``primary_metric``, ``metrics`` e ``baselines``. :func:`load_benchmark` o devolve como
:class:`BenchSpec`; :func:`make_env` monta o ambiente do protocolo. Exemplo: ver acima.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

#: Benchmark scenarios shipped in ``catalog/bench/`` (version 1, kept unchanged for reproducibility).
#: PT-BR: Cenários de benchmark distribuídos em ``catalog/bench/`` (versão 1, mantida inalterada para
#: reprodutibilidade).
BENCHMARKS: tuple[str, ...] = ("bench_fullbuffer_7", "bench_qos_mixed", "bench_mobility", "bench_multicell")
#: Version 2 (recalibrated fairness weight, κ = 0.5, standard CSI delay / handover times).
#: PT-BR: Versão 2 (peso de justiça recalibrado, κ = 0,5, atraso de CSI / tempos de handover padrão).
BENCHMARKS_V2: tuple[str, ...] = tuple(f"{b}_v2" for b in BENCHMARKS)


def _seed_range(x: Any) -> list[int]:
    if isinstance(x, list | tuple) and len(x) == 2 and all(isinstance(v, int) for v in x) and x[1] >= x[0]:
        return list(range(int(x[0]), int(x[1]) + 1))
    return [int(v) for v in x]


@dataclass
class BenchSpec:
    """Evaluation protocol of one benchmark scenario (see module docstring).

    PT-BR: Protocolo de avaliação de um cenário de benchmark (ver a docstring do módulo).
    """

    name: str
    version: int
    env: str
    train_seeds: list[int]
    val_seeds: list[int]
    eval_seeds: list[int]
    primary_metric: str
    metrics: list[str]
    baselines: list[str]
    rl: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    config_hash: str = ""
    #: Name or YAML path the spec was loaded from (used to build the environment).
    #: PT-BR: Nome ou caminho YAML de onde a spec foi carregada (usado para montar o ambiente).
    source: str = ""

    @property
    def multi_agent(self) -> bool:
        return self.env == "pettingzoo"

    def make_env(self, *, parallel: bool | None = None, **kwargs: Any) -> Any:
        """The benchmark environment: :class:`~vektorran.rl.env.VektorRanEnv` (single-agent, or
        centralized over the agent cells), or with ``parallel=True`` (default for
        ``env: pettingzoo``) :class:`~vektorran.rl.parallel.VektorRanParallelEnv` with the
        protocol's ``reward_scope`` / ``rho``. ``kwargs`` override the environment defaults.

        PT-BR: O ambiente do benchmark: :class:`~vektorran.rl.env.VektorRanEnv` (agente único, ou centralizado sobre as
        células agente), ou, com ``parallel=True`` (padrão para ``env: pettingzoo``),
        :class:`~vektorran.rl.parallel.VektorRanParallelEnv` com o ``reward_scope`` / ``rho`` do protocolo. ``kwargs``
        sobrescrevem os padrões do ambiente.
        """
        parallel = self.multi_agent if parallel is None else parallel
        if parallel:
            from vektorran.rl.parallel import VektorRanParallelEnv

            kw: dict[str, Any] = {k: self.extra[k] for k in ("reward_scope", "rho", "neighbor_obs") if k in self.extra}
            kw.update(kwargs)
            kw.setdefault("agent_cells", self.rl.get("agent_cells", "all"))
            return VektorRanParallelEnv(self.source or self.name, **kw)
        from vektorran.rl.env import VektorRanEnv

        return VektorRanEnv(self.source or self.name, **kwargs)

    def evaluate(self, policy: Any = None, *, name: str | None = None, seeds: Any = None, **kwargs: Any) -> Any:
        """:func:`vektorran.rl.evaluate` on the evaluation seeds with the benchmark baselines
        (reference ``proportional_fair``). For multi-agent benchmarks ``policy`` acts on the
        centralized environment: obs ``[C_a, ...]`` → action ``[C_a, ...]`` (see
        :func:`shared_policy`).

        PT-BR: :func:`vektorran.rl.evaluate` nas sementes de avaliação com as referências do benchmark (referência
        ``proportional_fair``). Em benchmarks multiagente ``policy`` age sobre o ambiente centralizado: obs
        ``[C_a, ...]`` → ação ``[C_a, ...]`` (ver :func:`shared_policy`).
        """
        from vektorran.rl.evaluation import evaluate

        kwargs.setdefault("baselines", self.baselines)
        kwargs.setdefault("reference", "proportional_fair")
        return evaluate(
            policy,
            kwargs.pop("env", None) or self.make_env(parallel=False),
            name=name,
            seeds=self.eval_seeds if seeds is None else seeds,
            **kwargs,
        )


def load_benchmark(name: str | Any) -> BenchSpec:
    """Read the ``rl.benchmark`` block of a (benchmark) scenario (catalog name or YAML path).

    PT-BR: Lê o bloco ``rl.benchmark`` de um cenário (de benchmark): nome do catálogo ou caminho YAML.
    """
    name = str(name)
    from vektorran.core.config import load_scenario

    cfg = load_scenario(name)
    rl = dict(cfg.rl or {})
    b = dict(rl.pop("benchmark", None) or {})
    if not b:
        raise ValueError(f"scenario {name!r} has no rl.benchmark block")
    known = {"version", "env", "train_seeds", "val_seeds", "eval_seeds", "primary_metric", "metrics", "baselines"}
    spec = BenchSpec(
        name=cfg.name,
        version=int(b.get("version", 1)),
        env=str(b.get("env", "gymnasium")),
        train_seeds=_seed_range(b.get("train_seeds", [0, 899])),
        val_seeds=_seed_range(b.get("val_seeds", [900, 904])),
        eval_seeds=_seed_range(b.get("eval_seeds", [1000, 1019])),
        primary_metric=str(b.get("primary_metric", "return")),
        metrics=list(b.get("metrics", ["return"])),
        baselines=list(b.get("baselines", ["proportional_fair"])),
        rl=rl,
        extra={k: v for k, v in b.items() if k not in known},
        source=name,
    )
    sets = [set(spec.train_seeds), set(spec.val_seeds), set(spec.eval_seeds)]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise ValueError(f"{name}: train/val/eval seeds must be disjoint")
    dump = cfg.model_dump(mode="json", exclude={"lineage", "plugins"})
    spec.config_hash = hashlib.sha256(json.dumps(dump, sort_keys=True, default=str).encode()).hexdigest()[:12]
    return spec


def shared_policy(predict: Any) -> Any:
    """Apply a per-cell policy ``predict(obs_cell) -> action_cell`` row by row to the stacked
    observation of a centralized multi-cell environment (parameter sharing at evaluation).

    PT-BR: Aplica uma política por célula ``predict(obs_cell) -> action_cell`` linha a linha à observação empilhada de
    um
    ambiente multicelular centralizado (compartilhamento de parâmetros na avaliação).
    """
    import numpy as np

    def act(obs: Any) -> Any:
        o = np.asarray(obs)
        return np.stack([np.asarray(predict(o[i])) for i in range(o.shape[0])])

    return act
