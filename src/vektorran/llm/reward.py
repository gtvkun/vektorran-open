"""Eureka-style reward design: ``vektor llm design-reward`` (``docs/specs/llm_design.md`` §7).

Reference: Y. J. Ma et al., "Eureka: Human-level reward design via coding large language models",
arXiv:2310.12931, 2023; ICLR 2024.

For iteration ``i = 1..iterations``:

1. The LLM receives the natural-language objective, the documentation of ``CellSlot`` / the environment and
   (from ``i = 2``) the best reward so far with its *reward reflection*; it samples ``samples`` candidate
   :class:`~vektorran.rl.extend.CellRewardTerm` classes.
2. Each candidate is checked statically, passes the reward contract tests in the sandbox, and is then used as
   the **only** training reward of a short run of the scaffold's agent (``custom`` TorchDDPG by default, or
   SB3 ``ddpg``/``td3``/``sac``/``ppo``) — training and evaluation run inside the subprocess sandbox
   (operation ``llm_reward``).
3. The fitness is **fixed by the human**, not by the candidate: the weighted paired relative gain of the
   trained policy over proportional fair on the target KPIs (evaluation seeds disjoint from training seeds;
   PF is evaluated in this process).
4. The reflection — fitness, KPIs vs PF, reward statistics during training (per quarter), and the
   correlation between the episode reward and each KPI — is stored and fed back to the LLM.

PT-BR: Projeto de recompensa no estilo Eureka: ``vektor llm design-reward`` (``docs/specs/llm_design.md`` §7).
Referência: Y. J. Ma et al., ICLR 2024.

Para a iteração ``i = 1..iterations``: 1. O LLM recebe o objetivo em linguagem natural, a documentação de
``CellSlot`` / do ambiente e (a partir de ``i = 2``) a melhor recompensa até agora com a sua *reflexão*; ele
amostra ``samples`` classes candidatas de :class:`~vektorran.rl.extend.CellRewardTerm`. 2. Cada candidato passa
pela verificação estática e pelos testes de contrato de recompensa no sandbox, e então é usado como a **única**
recompensa de treinamento de uma execução curta do agente do scaffold (TorchDDPG ``custom`` por padrão, ou SB3) —
treinamento e avaliação são executados dentro do sandbox em subprocesso (operação ``llm_reward``). 3. A aptidão é
**fixada pelo humano**, não pelo candidato: o ganho relativo pareado ponderado da política treinada sobre o proportional
fair nos KPIs alvo (sementes de avaliação disjuntas das de treinamento; o PF é avaliado neste processo). 4. A reflexão —
aptidão, KPIs vs PF, estatísticas da recompensa no treinamento (por quarto) e a correlação entre a recompensa do
episódio e cada KPI — é guardada e retornada ao LLM.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from vektorran.llm.client import Budget, BudgetExceeded, LLMClient, LLMError, ask
from vektorran.llm.codegen import extract_code, program_hash, reward_plugin, static_problems
from vektorran.llm.db import ProgramDB
from vektorran.llm.evolve import EvalOutcome, paired_score
from vektorran.llm.prompts import SYSTEM, reward_prompt

__all__ = ["RewardDesignConfig", "RewardEvalConfig", "RewardEvaluator", "design_reward", "reflection_text"]

Progress = Callable[[str], None]
ALGOS = ("custom", "ddpg", "td3", "sac", "ppo")


@dataclass
class RewardEvalConfig:
    """Short training + evaluation on which reward candidates are scored.

    PT-BR: Treinamento + avaliação curtos em que as recompensas candidatas são pontuadas.
    """

    scenario: str = "drl_fullbuffer"
    algo: str = "custom"
    steps: int = 2000
    episode_slots: int = 100
    warmup_slots: int = 20
    train_seeds: list[int] = field(default_factory=lambda: list(range(8)))
    eval_seeds: list[int] = field(default_factory=lambda: [1000, 1001])
    objective: dict[str, float] = field(default_factory=lambda: {"tput_p5_mbps": 1.0, "tput_mean_mbps": 1.0})
    extra_reward: dict[str, float] = field(default_factory=dict)
    env: dict[str, Any] = field(default_factory=dict)
    seed: int = 0
    contracts: bool = True
    timeout_s: float = 1800.0


@dataclass
class RewardDesignConfig:
    """Search parameters of ``design-reward``.

    PT-BR: Parâmetros de busca do ``design-reward``.
    """

    objective_text: str = "maximize the 5th-percentile user throughput without losing mean throughput"
    iterations: int = 3
    samples: int = 2
    max_tokens_per_call: int = 8000
    eval: RewardEvalConfig = field(default_factory=RewardEvalConfig)

    def identity(self) -> dict[str, Any]:
        d = asdict(self)
        d["eval"].pop("timeout_s", None)
        d.pop("iterations", None)
        return d


def _agent_file(workdir: Path) -> Path:
    """The scaffold's ``agent.py`` (trusted template of ``vektor new drl-scheduler``) in ``workdir``.

    PT-BR: O ``agent.py`` do scaffold (modelo confiável do ``vektor new drl-scheduler``) em ``workdir``.
    """
    p = workdir / "agent.py"
    if not p.is_file():
        tmpl = resources.files("vektorran.cli") / "templates" / "drl_scheduler" / "agent.py.tmpl"
        p.write_text(tmpl.read_text(encoding="utf-8").replace("{{name}}", "llm_reward"), encoding="utf-8")
    return p


def _num(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v


def _clean_kpis(raw: Any) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    if isinstance(raw, Mapping):
        for k, v in list(raw.items())[:100]:
            if isinstance(v, list):
                out[str(k)[:64]] = [_num(x) for x in v[:1000]]
    return out


def _clean_train(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, Any] = {}
    for k in ("n_steps", "n_episodes", "non_finite"):
        out[k] = int(_num(raw.get(k, 0)) if math.isfinite(_num(raw.get(k, 0))) else 0)
    for k in ("mean", "std", "min", "max"):
        if k in raw:
            out[k] = _num(raw[k])
    if isinstance(raw.get("quarters"), list):
        out["quarters"] = [_num(x) for x in raw["quarters"][:4]]
    corr = raw.get("corr_episode_reward_vs_kpi")
    if isinstance(corr, Mapping):
        out["corr_episode_reward_vs_kpi"] = {str(k)[:64]: _num(v) for k, v in list(corr.items())[:20]}
    return out


def reflection_text(score: float | None, metrics: Mapping[str, Any], train: Mapping[str, Any]) -> str:
    """The reward reflection fed back to the LLM (plain text; Eureka §3.3).

    PT-BR: A reflexão da recompensa retornada ao LLM (texto simples; Eureka §3.3).
    """
    lines = ["Reward reflection:"]
    if score is not None:
        lines.append(f"fitness {score:+.4f} (weighted mean relative gain over proportional fair on the eval seeds)")
    for k in metrics.get("rel", {}):
        c = sum(metrics["cand"][k]) / len(metrics["cand"][k])
        r = sum(metrics["ref"][k]) / len(metrics["ref"][k])
        lo, hi = metrics["ci"][k]
        lines.append(f"  {k}: agent {c:.4g} vs PF {r:.4g} ({metrics['rel'][k]:+.2%}, 95% CI [{lo:+.2%}, {hi:+.2%}])")
    if train:
        lines.append(
            f"training: {train.get('n_steps', 0)} steps, {train.get('n_episodes', 0)} episodes; reward per step "
            f"mean {train.get('mean', math.nan):.4g}, std {train.get('std', math.nan):.4g}, "
            f"min {train.get('min', math.nan):.4g}, max {train.get('max', math.nan):.4g}, "
            f"non-finite {train.get('non_finite', 0)}"
        )
        q = train.get("quarters")
        if q:
            lines.append("  reward per step by quarter of training: " + ", ".join(f"{x:.4g}" for x in q))
        corr = train.get("corr_episode_reward_vs_kpi") or {}
        if corr:
            lines.append(
                "  correlation of the episode reward with: " + ", ".join(f"{k} {v:+.2f}" for k, v in corr.items())
            )
        elif train.get("n_episodes", 0) < 3:
            lines.append("  (fewer than 3 training episodes: no reward/KPI correlation)")
    return "\n".join(lines)


class RewardEvaluator:
    """Validate a ``Reward`` candidate and score it by a short sandboxed training (see module docstring).

    PT-BR: Valida um candidato ``Reward`` e o pontua por um treinamento curto no sandbox (ver a docstring do módulo).
    """

    def __init__(self, cfg: RewardEvalConfig, workdir: str | Path, db: ProgramDB | None = None):
        if cfg.algo not in ALGOS:
            raise ValueError(f"algo must be one of {', '.join(ALGOS)}")
        self.cfg = cfg
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.db = db

    def baseline(self) -> dict[str, list[float]]:
        """PF episode metrics on the evaluation seeds (this process; cached in the database).

        PT-BR: Métricas de episódio do PF nas sementes de avaliação (este processo; em cache no banco).
        """
        import json

        c = self.cfg
        key = "pf:" + json.dumps(
            [c.scenario, c.episode_slots, c.warmup_slots, c.eval_seeds, c.env], sort_keys=True, default=str
        )
        got = self.db.cache_get(key) if self.db is not None else None
        if got is None:
            from vektorran.rl.env import VektorRanEnv
            from vektorran.rl.evaluation import run_episode

            env = VektorRanEnv(c.scenario, episode_slots=c.episode_slots, warmup_slots=c.warmup_slots, **c.env)
            got = {}
            for s in c.eval_seeds:
                for k, v in run_episode(env, "proportional_fair", int(s)).items():
                    got.setdefault(k, []).append(float(v))
            if self.db is not None:
                self.db.cache_set(key, got)
        return {k: [float(x) for x in v] for k, v in got.items()}

    def evaluate(self, source: str, name: str, author: str = "") -> tuple[EvalOutcome, dict[str, Any]]:
        """``(outcome, train_stats)``; the outcome's metrics hold the KPIs of agent and PF.

        PT-BR: ``(outcome, train_stats)``; as métricas do resultado têm os KPIs do agente e do PF.
        """
        from vektorran.mcp.sandbox import SandboxError, run_contracts_sandboxed, run_sandboxed

        c = self.cfg
        plugin = reward_plugin(source, name, author=author)
        problems = static_problems(plugin)
        if problems:
            return EvalOutcome("rejected", error="static check: " + "; ".join(problems[:12])), {}
        path = self.workdir / f"{name}.py"
        path.write_text(plugin, encoding="utf-8")
        if c.contracts:
            rep = run_contracts_sandboxed("reward", name, path, min(c.timeout_s, 300.0))
            if not rep.get("ok"):
                bad = [
                    f"{r.get('check')}: {str(r.get('message', ''))[:300]}"
                    for r in rep.get("results", [])
                    if not r.get("passed") and r.get("severity") == "required"
                ]
                return EvalOutcome("rejected", error="contracts: " + ("; ".join(bad[:6]) or str(rep.get("error")))), {}
        agent = _agent_file(self.workdir)
        payload = {
            "plugins": [str(path.resolve())],
            "reward": name,
            "agent": str(agent.resolve()),
            "scenario": c.scenario,
            "algo": c.algo,
            "steps": int(c.steps),
            "episode_slots": int(c.episode_slots),
            "warmup_slots": int(c.warmup_slots),
            "train_seeds": [int(s) for s in c.train_seeds],
            "eval_seeds": [int(s) for s in c.eval_seeds],
            "extra_reward": dict(c.extra_reward),
            "env": dict(c.env),
            "seed": int(c.seed),
        }
        try:
            out = run_sandboxed("llm_reward", payload, c.timeout_s, read_roots=[self.workdir.resolve()])
        except SandboxError as exc:
            return EvalOutcome("failed", error=f"sandbox: {exc}"), {}
        if not isinstance(out, Mapping) or out.get("ok") is not True:
            err = out.get("error") if isinstance(out, Mapping) else "malformed result"
            return EvalOutcome("failed", error=f"training: {str(err)[:3000]}"), {}
        train = _clean_train(out.get("train"))
        kpis = _clean_kpis(out.get("kpis"))
        try:
            score, metrics = paired_score(kpis, self.baseline(), c.objective)
        except (KeyError, ValueError) as exc:
            return EvalOutcome("failed", error=str(exc)), train
        metrics["train"] = train
        return EvalOutcome("ok", score, metrics), train


def design_reward(
    cfg: RewardDesignConfig,
    client: LLMClient,
    run_dir: str | Path,
    budget: Budget | None = None,
    *,
    evaluator: RewardEvaluator | None = None,
    env_doc: str = "",
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Run (or resume) the reward search in ``run_dir``; returns a summary dict.

    PT-BR: Executa (ou retoma) a busca de recompensa em ``run_dir``; retorna um dict de resumo.
    """
    say = progress or (lambda _m: None)
    budget = (budget or Budget()).start()
    run_dir = Path(run_dir)
    db = ProgramDB(run_dir / "programs.sqlite")
    try:
        db.bind("design-reward", cfg.identity())
        ev = evaluator or RewardEvaluator(cfg.eval, run_dir / "programs", db)
        stopped = "done"
        total = int(cfg.iterations) * int(cfg.samples)
        try:
            while (done := db.count("reward")) < total:
                it = 1 + done // max(1, int(cfg.samples))
                best = db.best("reward")
                prev = [r for r in db.all("reward") if r.generation < it]
                history = [
                    f"#{r.id} iter {r.generation}: {r.status}"
                    + (f", fitness {r.score:+.4f}" if r.score is not None else f" ({str(r.error)[:120]})")
                    for r in prev
                ]
                view = (
                    None
                    if best is None
                    else {"source": best.source, "score": best.score, "reflection": best.reflection}
                )
                prompt = reward_prompt(cfg.objective_text, env_doc, view, history)
                try:
                    resp = ask(client, budget, SYSTEM, prompt, cfg.max_tokens_per_call)
                except LLMError as exc:
                    stopped = f"llm error: {exc}"
                    break
                parents = [best.id] if best is not None else []
                src = extract_code(resp.text, "Reward")
                if src is None:
                    db.add(
                        kind="reward",
                        source=resp.text[:20000],
                        hash="",
                        status="no_code",
                        generation=it,
                        parents=parents,
                        llm=client.name,
                        error="no code block defining class Reward",
                    )
                    say(f"iter {it}: reply without a Reward class")
                    continue
                h = program_hash(src)
                dup = db.find_hash(h)
                if dup is not None:
                    db.add(
                        kind="reward",
                        source=src,
                        hash=h,
                        status="duplicate",
                        generation=it,
                        parents=parents,
                        llm=client.name,
                        name=dup.name,
                        error=f"duplicate of #{dup.id}",
                    )
                    say(f"iter {it}: duplicate of #{dup.id}")
                    continue
                name = f"llm_r_{h[:12]}"
                out, train = ev.evaluate(src, name, author=client.name)
                refl = reflection_text(out.score, out.metrics, train) if out.status == "ok" else None
                pid = db.add(
                    kind="reward",
                    source=src,
                    hash=h,
                    status=out.status,
                    generation=it,
                    parents=parents,
                    llm=client.name,
                    name=name,
                    score=out.score,
                    metrics=out.metrics,
                    error=out.error,
                    reflection=refl,
                )
                if out.status == "ok":
                    say(f"iter {it}: #{pid} {name} fitness {out.score:+.4f}")
                else:
                    say(f"iter {it}: #{pid} {out.status}: {str(out.error)[:200]}")
        except BudgetExceeded as exc:
            stopped = f"budget: {exc}"
        usage = db.add_usage(budget.usage())
        best = db.best("reward")
        counts: dict[str, int] = {}
        for r in db.all("reward"):
            counts[r.status] = counts.get(r.status, 0) + 1
        return {
            "run_dir": str(run_dir),
            "stopped": stopped,
            "programs": counts,
            "usage_this_run": budget.usage(),
            "usage_total": usage,
            "best": None
            if best is None
            else {
                "id": best.id,
                "name": best.name,
                "score": best.score,
                "plugin": str(run_dir / "programs" / f"{best.name}.py"),
            },
        }
    finally:
        db.close()
