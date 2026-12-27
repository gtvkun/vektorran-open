"""FunSearch-style evolution of scheduling metrics: ``vektor llm evolve-scheduler`` (``llm_design.md`` §6).

Reference: B. Romera-Paredes et al., "Mathematical discoveries from program search with large language
models", Nature 625, 468–475, 2024.

Loop (one *proposal* = one LLM call):

1. **Seed** — generation 0 is proportional fair written as a ``metric(v)`` program (score ≈ 0).
2. **Select** — the ``top_k`` best evaluated programs of the database become the parents; with probability
   ``crossover_rate`` (and ≥ 2 parents) the operator is ``crossover``, else ``mutation``.
3. **Propose** — a "best-shot" prompt (parents sorted worst → best, with their scores) asks the LLM for a
   better ``metric``; the code block of the reply is extracted and deduplicated by normalized-AST hash.
4. **Validate** — static check of the whole plugin, then the scheduler contract tests in the subprocess
   sandbox (:func:`vektorran.mcp.sandbox.run_contracts_sandboxed`).
5. **Evaluate** — short runs of the candidate in the sandbox (:func:`vektorran.mcp.sandbox.run_job_sandboxed`,
   one isolated process per seed) and of proportional fair (built-in, computed once and cached), with the same
   seeds (common random numbers). Score = ``Σ_k w_k · mean_seeds((c_k − pf_k) / |pf_k|)``: the weighted paired
   relative gain over PF on the objective KPIs; per-KPI bootstrap CIs are stored with it.
6. **Store** — source, parents, operator, score, metrics and the model are written to the
   :class:`~vektorran.llm.db.ProgramDB`; running the command again on the same folder resumes.

The best program is exported with :func:`export_scheduler` as a ``vektor new``-style component folder
(module + contract test + example scenario).

PT-BR: Evolução de métricas de escalonamento no estilo FunSearch: ``vektor llm evolve-scheduler``
(``llm_design.md`` §6). Referência: B. Romera-Paredes et al., Nature 625, 468–475, 2024.

Laço (uma *proposta* = uma chamada ao LLM): 1. **Semente** — a geração 0 é o proportional fair escrito como um
programa ``metric(v)`` (nota ≈ 0). 2. **Seleção** — os ``top_k`` melhores programas avaliados do banco se tornam os
pais; com probabilidade ``crossover_rate`` (e ≥ 2 pais) o operador é ``crossover``, senão ``mutation``. 3.
**Proposta** — um prompt "best-shot" (pais do pior ao melhor, com as notas) pede ao LLM um ``metric`` melhor; o
bloco de código da resposta é extraído e deduplicado pelo hash da AST normalizada. 4. **Validação** — verificação
estática do plugin inteiro, depois os testes de contrato de escalonador no sandbox em subprocesso. 5.
**Avaliação** — execuções curtas do candidato no sandbox (um processo isolado por semente) e do proportional fair
(embutido, calculado uma vez e guardado em cache), com as mesmas sementes (números aleatórios comuns). Nota =
``Σ_k w_k · média_sementes((c_k − pf_k) / |pf_k|)``: o ganho relativo pareado ponderado sobre o PF nos KPIs do
objetivo; ICs bootstrap por KPI são guardados junto. 6. **Registro** — código, pais, operador, nota, métricas e o
modelo vão para o :class:`~vektorran.llm.db.ProgramDB`; executar o comando de novo na mesma pasta retoma.

O melhor programa é exportado com :func:`export_scheduler` como uma pasta de componente no estilo ``vektor new``
(módulo + teste de contrato + cenário de exemplo).
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from vektorran.llm.client import Budget, BudgetExceeded, LLMClient, LLMError, ask
from vektorran.llm.codegen import extract_code, program_hash, scheduler_plugin, static_problems
from vektorran.llm.db import ProgramDB
from vektorran.llm.prompts import SYSTEM, scheduler_prompt

__all__ = [
    "PF_PROGRAM",
    "EvalOutcome",
    "EvolveConfig",
    "SchedulerEvalConfig",
    "SchedulerEvaluator",
    "evolve_scheduler",
    "export_scheduler",
    "paired_score",
]

PF_PROGRAM = '''import numpy as np


def metric(v):
    """Proportional fair: estimated rate per RB over the EWMA throughput."""
    return v.rate_rb_bps / (v.avg_tput_bps[:, None] + 1.0)
'''

Progress = Callable[[str], None]


@dataclass
class SchedulerEvalConfig:
    """Short benchmark on which candidates are scored (part of the run's identity in the database).

    PT-BR: Cenário de avaliação curto em que os candidatos são pontuados (parte da identidade da execução no banco).
    """

    scenario: str = "minimal"
    seeds: list[int] = field(default_factory=lambda: [1, 2, 3])
    slots: int = 200
    overrides: dict[str, Any] = field(default_factory=dict)
    objective: dict[str, float] = field(default_factory=lambda: {"p5_ue_tput_mbps": 1.0, "mean_ue_tput_mbps": 1.0})
    contracts: bool = True
    timeout_s: float = 300.0
    workers: int = 2


@dataclass
class EvolveConfig:
    """Search parameters of ``evolve-scheduler``.

    PT-BR: Parâmetros de busca do ``evolve-scheduler``.
    """

    generations: int = 3
    candidates_per_generation: int = 2
    top_k: int = 2
    crossover_rate: float = 0.3
    seed: int = 0
    max_tokens_per_call: int = 8000
    eval: SchedulerEvalConfig = field(default_factory=SchedulerEvalConfig)

    def identity(self) -> dict[str, Any]:
        """What must match when a run is resumed (everything but the budget and the model).

        PT-BR: O que precisa coincidir quando uma execução é retomada (tudo menos o orçamento e o modelo).
        """
        d = asdict(self)
        d["eval"].pop("workers", None)
        d["eval"].pop("timeout_s", None)
        d.pop("generations", None)  # may be raised to continue a run / PT: pode ser aumentado para continuar
        return d


@dataclass
class EvalOutcome:
    """Result of validating + evaluating one candidate.

    PT-BR: Resultado de validar + avaliar um candidato.
    """

    status: str  # ok | rejected | failed
    score: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


def paired_score(
    cand: Mapping[str, Sequence[float]], ref: Mapping[str, Sequence[float]], objective: Mapping[str, float]
) -> tuple[float, dict[str, Any]]:
    """Weighted paired relative gain of ``cand`` over ``ref`` (per-seed lists of each KPI).

    Returns ``(score, metrics)`` with ``metrics = {"rel", "diff", "ci", "cand", "ref"}``; ``ci`` is the 95 %
    bootstrap CI of the mean relative gain of each KPI.

    PT-BR: Ganho relativo pareado ponderado de ``cand`` sobre ``ref`` (listas por semente de cada KPI). Retorna
    ``(score, metrics)`` com ``metrics = {"rel", "diff", "ci", "cand", "ref"}``; ``ci`` é o IC bootstrap de 95 %
    da média do ganho relativo de cada KPI.
    """
    from vektorran.rl.evaluation import bootstrap_ci

    out: dict[str, Any] = {"rel": {}, "diff": {}, "ci": {}, "cand": {}, "ref": {}}
    score = 0.0
    for k, w in objective.items():
        if k not in cand or k not in ref:
            raise KeyError(f"KPI {k!r} missing (available: {', '.join(sorted(set(cand) & set(ref)))})")
        c = np.asarray(cand[k], dtype=float)
        r = np.asarray(ref[k], dtype=float)
        if c.shape != r.shape or c.size == 0:
            raise ValueError(f"KPI {k!r}: {c.size} candidate values vs {r.size} reference values")
        rel = (c - r) / np.maximum(np.abs(r), 1e-9)
        if not np.all(np.isfinite(rel)):
            raise ValueError(f"KPI {k!r}: non-finite values")
        out["rel"][k] = float(rel.mean())
        out["diff"][k] = float((c - r).mean())
        out["ci"][k] = list(bootstrap_ci(rel, n_boot=2000))
        out["cand"][k] = [float(x) for x in c]
        out["ref"][k] = [float(x) for x in r]
        score += float(w) * float(rel.mean())
    return score, out


def _key(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:24]


class SchedulerEvaluator:
    """Validate and score one ``metric(v)`` program (static check → contracts → paired runs vs PF).

    Candidate code only runs in the subprocess sandbox; PF runs in this process (built-in component).
    ``db`` (optional) caches the PF summaries per job.

    PT-BR: Valida e pontua um programa ``metric(v)`` (verificação estática → contratos → execuções pareadas vs PF).
    O código candidato é executado apenas no sandbox em subprocesso; o PF é executado neste processo (componente
    embutido). ``db`` (opcional) guarda em cache os resumos do PF por job.
    """

    def __init__(self, cfg: SchedulerEvalConfig, workdir: str | Path, db: ProgramDB | None = None):
        self.cfg = cfg
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.db = db
        self._jobs: list[dict[str, Any]] | None = None

    def base_jobs(self) -> list[dict[str, Any]]:
        """PF study jobs (one per seed); candidate jobs are copies with another scheduler.

        PT-BR: Jobs de estudo do PF (um por semente); os jobs do candidato são cópias com outro escalonador.
        """
        if self._jobs is None:
            from vektorran.studies.runner import Variant, make_jobs

            c = self.cfg
            jobs, _, _ = make_jobs(
                c.scenario,
                [Variant("proportional_fair", {"mac.scheduler": "proportional_fair"})],
                [int(s) for s in c.seeds],
                int(c.slots),
                dict(c.overrides),
            )
            self._jobs = jobs
        return self._jobs

    def baseline(self) -> dict[str, list[float]]:
        """PF summary per KPI and seed (cached in the database).

        PT-BR: Resumo do PF por KPI e semente (em cache no banco).
        """
        from vektorran.studies.runner import execute_job

        per: dict[str, list[float]] = {}
        for j in self.base_jobs():
            key = "pf:" + _key({"config": j["config"], "seed": j["seed"], "slots": j["slots"]})
            summ = self.db.cache_get(key) if self.db is not None else None
            if summ is None:
                rec = execute_job(j)
                if rec.get("error"):
                    raise RuntimeError(f"proportional fair failed on seed {j['seed']}: {rec['error']}")
                summ = rec["summary"]
                if self.db is not None:
                    self.db.cache_set(key, summ)
            for k, v in summ.items():
                per.setdefault(k, []).append(float(v))
        return per

    def plugin_path(self, name: str) -> Path:
        return self.workdir / f"{name}.py"

    def evaluate(self, source: str, name: str, author: str = "") -> EvalOutcome:
        from vektorran.mcp.sandbox import run_contracts_sandboxed, run_job_sandboxed

        c = self.cfg
        plugin = scheduler_plugin(source, name, author=author)
        problems = static_problems(plugin)
        if problems:
            return EvalOutcome("rejected", error="static check: " + "; ".join(problems[:12]))
        path = self.plugin_path(name)
        path.write_text(plugin, encoding="utf-8")
        if c.contracts:
            rep = run_contracts_sandboxed("scheduler", name, path, c.timeout_s)
            if not rep.get("ok"):
                bad = [
                    f"{r.get('check')}: {str(r.get('message', ''))[:300]}"
                    for r in rep.get("results", [])
                    if not r.get("passed") and r.get("severity") == "required"
                ]
                return EvalOutcome("rejected", error="contracts: " + ("; ".join(bad[:6]) or str(rep.get("error"))))
        ref = self.baseline()
        jobs = []
        for j in self.base_jobs():
            cj = copy.deepcopy(j)
            cj["label"] = name
            cj["config"]["mac"]["scheduler"] = {"name": name, "params": {}}
            cj["plugins"] = [str(path.resolve())]
            jobs.append(cj)
        roots = [path.resolve().parent]
        with ThreadPoolExecutor(max(1, min(int(c.workers), len(jobs)))) as ex:
            recs = list(ex.map(lambda jb: run_job_sandboxed(jb, c.timeout_s, roots), jobs))
        errs = [f"seed {r.get('seed')}: {r['error']}" for r in recs if r.get("error")]
        if errs:
            return EvalOutcome("failed", error="; ".join(errs)[:4000])
        cand: dict[str, list[float]] = {}
        for r in recs:
            for k, v in r["summary"].items():
                cand.setdefault(k, []).append(float(v))
        try:
            score, metrics = paired_score(cand, ref, c.objective)
        except (KeyError, ValueError) as exc:
            return EvalOutcome("failed", error=str(exc))
        metrics["seeds"] = [int(s) for s in c.seeds]
        return EvalOutcome("ok", score, metrics)


def _parents_view(db: ProgramDB, k: int) -> list[Any]:
    return db.top(k, kind="scheduler")


def evolve_scheduler(
    cfg: EvolveConfig,
    client: LLMClient,
    run_dir: str | Path,
    budget: Budget | None = None,
    *,
    evaluator: SchedulerEvaluator | None = None,
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Run (or resume) the search in ``run_dir``; returns a summary dict (see module docstring).

    Stops after ``generations × candidates_per_generation`` proposals in total, or earlier when the
    ``budget`` is exhausted (the summary's ``stopped`` says why).

    PT-BR: Executa (ou retoma) a busca em ``run_dir``; retorna um dict de resumo (ver a docstring do módulo). Para
    depois de ``generations × candidates_per_generation`` propostas no total, ou antes quando o ``budget`` acaba (o
    ``stopped`` do resumo diz por quê).
    """
    say = progress or (lambda _m: None)
    budget = (budget or Budget()).start()
    run_dir = Path(run_dir)
    db = ProgramDB(run_dir / "programs.sqlite")
    try:
        resumed = db.bind("evolve-scheduler", cfg.identity())
        ev = evaluator or SchedulerEvaluator(cfg.eval, run_dir / "programs", db)
        stopped = "done"
        if db.count("scheduler", ["seed"]) == 0:
            say("generation 0: evaluating the proportional-fair seed program")
            _store(db, ev, PF_PROGRAM, 0, [], "seed", client.name, say)
        elif resumed:
            say(f"resuming {run_dir} ({db.count('scheduler')} programs)")
        total = int(cfg.generations) * int(cfg.candidates_per_generation)
        try:
            while (done := db.count("scheduler", ["mutation", "crossover"])) < total:
                budget.check()
                gen = 1 + done // max(1, int(cfg.candidates_per_generation))
                parents = _parents_view(db, cfg.top_k)
                rng = np.random.default_rng([int(cfg.seed), done])
                op = "crossover" if len(parents) > 1 and rng.random() < cfg.crossover_rate else "mutation"
                if op == "mutation":
                    parents = parents[:1] + [p for p in parents[1:] if rng.random() < 0.5]
                view = [{"source": p.source, "score": p.score, "metrics": p.metrics} for p in parents]
                prompt = scheduler_prompt(_objective_text(cfg.eval), view, op)
                try:
                    resp = ask(client, budget, SYSTEM, prompt, cfg.max_tokens_per_call)
                except LLMError as exc:
                    stopped = f"llm error: {exc}"
                    break
                src = extract_code(resp.text, "metric")
                pids = [p.id for p in parents]
                if src is None:
                    db.add(
                        kind="scheduler",
                        source=resp.text[:20000],
                        hash="",
                        status="no_code",
                        generation=gen,
                        parents=pids,
                        operator=op,
                        llm=client.name,
                        error="no code block defining metric(v)",
                    )
                    say(f"gen {gen} ({op}): reply without a metric(v) code block")
                    continue
                _store(db, ev, src, gen, pids, op, client.name, say)
        except BudgetExceeded as exc:
            stopped = f"budget: {exc}"
        usage = db.add_usage(budget.usage())
        best = db.best("scheduler")
        counts: dict[str, int] = {}
        for r in db.all("scheduler"):
            counts[r.status] = counts.get(r.status, 0) + 1
        return {
            "run_dir": str(run_dir),
            "stopped": stopped,
            "programs": counts,
            "usage_this_run": budget.usage(),
            "usage_total": usage,
            "best": None
            if best is None
            else {"id": best.id, "name": best.name, "score": best.score, "rel": best.metrics.get("rel", {})},
        }
    finally:
        db.close()


def _objective_text(c: SchedulerEvalConfig) -> str:
    terms = " + ".join(f"{w:g}*{k}" for k, w in c.objective.items())
    return f"maximize {terms} on scenario {c.scenario!r}, seeds {list(c.seeds)}, {c.slots} slots"


def _store(
    db: ProgramDB,
    ev: SchedulerEvaluator,
    src: str,
    gen: int,
    parents: list[int],
    op: str,
    llm: str,
    say: Progress,
) -> int:
    h = program_hash(src)
    dup = db.find_hash(h)
    if dup is not None:
        say(f"gen {gen} ({op}): duplicate of program #{dup.id}")
        return db.add(
            kind="scheduler",
            source=src,
            hash=h,
            status="duplicate",
            generation=gen,
            parents=parents,
            operator=op,
            llm=llm,
            name=dup.name,
            score=None,
            error=f"duplicate of #{dup.id}",
        )
    name = f"llm_{h[:12]}"
    out = ev.evaluate(src, name, author=llm)
    pid = db.add(
        kind="scheduler",
        source=src,
        hash=h,
        status=out.status,
        generation=gen,
        parents=parents,
        operator=op,
        llm=llm,
        name=name,
        score=out.score,
        metrics=out.metrics,
        error=out.error,
    )
    if out.status == "ok":
        rel = ", ".join(f"{k} {v:+.2%}" for k, v in out.metrics.get("rel", {}).items())
        say(f"gen {gen} ({op}): #{pid} {name} score {out.score:+.4f} ({rel})")
    else:
        say(f"gen {gen} ({op}): #{pid} {out.status}: {str(out.error)[:200]}")
    return pid


def export_scheduler(
    run_dir: str | Path, name: str, out_dir: str | Path = ".", program_id: int | None = None
) -> dict[str, Path]:
    """Write the best (or ``program_id``) program as a component folder ``out_dir/name/`` (``vektor new`` layout).

    The folder holds ``<name>.py`` (the evolved metric + a registered scheduler, status ``experimental``),
    ``test_<name>.py`` (contract tests) and ``example.yaml``. Use it like any plugin
    (``vektor compare --plugin <name>/<name>.py --schedulers proportional_fair,<name>``).

    PT-BR: Escreve o melhor programa (ou ``program_id``) como uma pasta de componente ``out_dir/name/`` (layout do
    ``vektor new``): ``<name>.py`` (a métrica evoluída + um escalonador registrado, estado ``experimental``),
    ``test_<name>.py`` (testes de contrato) e ``example.yaml``. Use como qualquer plugin.
    """
    from vektorran.cli.scaffold import camel, generate

    with ProgramDB(Path(run_dir) / "programs.sqlite") as db:
        rec = db.get(program_id) if program_id is not None else db.best("scheduler")
        cfg = db.get_meta("config", {}) or {}
    if rec is None or rec.status != "ok":
        raise ValueError("no evaluated program to export" if rec is None else f"program #{rec.id} is {rec.status}")
    files = generate("scheduler", "proportional_fair", name, Path(out_dir))
    scen = (cfg.get("eval") or {}).get("scenario", "?")
    summary = f"LLM-evolved metric (program {rec.id}, score {rec.score:+.4f} vs PF on {scen})."
    plugin = scheduler_plugin(rec.source, name, cls=camel(name), summary=summary, author=rec.llm)
    problems = static_problems(plugin)
    if problems:  # pragma: no cover - the same check passed during the search
        # PT: a mesma verificação passou durante a busca
        raise ValueError("static check failed: " + "; ".join(problems))
    files["module"].write_text(plugin, encoding="utf-8")
    return files
