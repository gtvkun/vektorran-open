"""Evaluate *your* policy on a benchmark protocol against every baseline (paired 95 % CIs).

The benchmark (``catalog/bench/*.yaml``) fixes the network, the traffic, the reward, the
episode, the seeds and the baselines. You bring the policy and, if it uses them, your own
observation and action (taken from your project's ``env.yaml``, or from the JSON sidecar of an
ONNX actor). Everything runs on the same evaluation seeds (common random numbers), so every
difference is paired::

    from vektorran.rl.harness import evaluate_on_bench
    rep = evaluate_on_bench("runs/ddpg/best_model.zip", "bench_fullbuffer_7_v2",
                            env_config="env.yaml", out="eval/")
    print(rep.markdown)

``policy`` can be an SB3 checkpoint (``.zip``; a frozen ``<stem>_obs_norm.npz`` next to it is
applied), an ONNX actor (``.onnx``, :func:`vektorran.rl.export.to_onnx`), a Python object with
``predict(obs, deterministic=True)``, a callable ``obs -> action``, or a string
``"file.py:name"`` / ``"package.module:name"`` naming one of those. Baseline results do not depend
on your policy; they are cached per benchmark configuration (``cache_dir``), so only the first
evaluation pays for them.

Outputs in ``out``: ``report.md`` (tables), ``paired.csv`` (difference to every baseline, per
metric, with CI), ``summary.csv`` (mean and CI of every policy and metric), ``per_seed.csv`` and
``paired.png``.

PT-BR: Avalia a *sua* política no protocolo de um benchmark contra todas as referências (ICs de
95 % pareados). O benchmark fixa rede, tráfego, recompensa, episódio, sementes e referências.
O usuário fornece a política e, se ela usar, a sua observação e ação (do ``env.yaml`` do seu projeto ou
do JSON ao lado de um ator ONNX). Tudo é executado nas mesmas sementes de avaliação, então toda
diferença é pareada. ``policy`` pode ser um checkpoint SB3 (``.zip``), um ator ONNX (``.onnx``),
um objeto com ``predict``, uma função ``obs -> ação`` ou uma string ``"arquivo.py:nome"``. Os
resultados das referências não dependem da sua política e ficam em cache por configuração do
benchmark. Saídas em ``out``: ``report.md``, ``paired.csv``, ``summary.csv``, ``per_seed.csv`` e
``paired.png``.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from vektorran.rl.evaluation import bootstrap_ci, run_episode

__all__ = ["BenchReport", "OnnxPolicy", "bench_env", "evaluate_on_bench", "load_any_policy", "parse_seeds"]


# ============================================================================ policies / políticas
class OnnxPolicy:
    """An ONNX actor (input ``obs`` [batch, ...] → ``action``) with an SB3-like ``predict``.

    PT-BR: Um ator ONNX (entrada ``obs`` [lote, ...] → ``action``) com ``predict`` no estilo SB3.
    """

    def __init__(self, path: str | Path):
        import onnxruntime as ort

        self.path = Path(path)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(self.path), so, providers=["CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0].name
        sc = Path(str(self.path) + ".json")
        self.meta: dict[str, Any] = json.loads(sc.read_text(encoding="utf-8")) if sc.is_file() else {}

    def predict(self, obs: Any, state: Any = None, episode_start: Any = None, deterministic: bool = True) -> Any:
        x = np.asarray(obs, dtype=np.float32)
        single = x.ndim == len(self.sess.get_inputs()[0].shape) - 1
        out = self.sess.run(None, {self.input: x[None] if single else x})[0]
        return (out[0] if single else out), None


def load_any_policy(policy: Any, algo: str | None = None) -> tuple[Any, str]:
    """``(policy object, default label)`` from any accepted form (see module docstring).

    PT-BR: ``(objeto política, rótulo padrão)`` a partir de qualquer forma aceita (ver docstring do módulo).
    """
    if not isinstance(policy, str | Path):
        return policy, getattr(policy, "name", None) or type(policy).__name__
    s = str(policy)
    p = Path(s)
    if p.suffix.lower() == ".zip" and p.is_file():
        from vektorran.rl.sb3 import load_policy

        return load_policy(p, algo=algo or _algo_of(p)), p.stem
    if p.suffix.lower() == ".onnx" and p.is_file():
        return OnnxPolicy(p), p.stem
    if ":" in s and not (len(s) > 1 and s[1] == ":" and s.count(":") == 1):  # skip a bare Windows drive "C:\\..."
        # PT: ignora uma unidade de disco do Windows isolada "C:\\..."
        mod_part, _, attr = s.rpartition(":")
        from vektorran.core.registry import import_path

        obj = getattr(import_path(mod_part), attr)
        if isinstance(obj, type):
            obj = obj()
        return obj, attr
    raise ValueError(f"cannot interpret policy {s!r}: expected .zip, .onnx, 'file.py:name' or 'module:name'")


def _algo_of(path: Path) -> str | None:
    """Algorithm of an SB3 checkpoint: file name, else ``run.json`` / ``agent.json`` next to it.

    PT-BR: Algoritmo de um checkpoint SB3: nome do arquivo, senão ``run.json`` / ``agent.json`` ao lado dele.
    """
    from vektorran.rl.sb3 import infer_algo

    a = infer_algo(path)
    if a:
        return a
    for meta in ("agent.json", "run.json"):
        f = path.parent / meta
        if f.is_file():
            got = json.loads(f.read_text(encoding="utf-8")).get("algo")
            if got:
                return str(got)
    return None


# ============================================================================ seeds / sementes
def parse_seeds(seeds: Any, spec: Any) -> list[int]:
    """``"eval"`` / ``"val"`` (the protocol's sets), ``"eval:5"`` (first 5), ``"1000-1004"``,
    ``"1,2,3"``, an int ``n`` (first ``n`` evaluation seeds) or a list.

    PT-BR: ``"eval"`` / ``"val"`` (conjuntos do protocolo), ``"eval:5"`` (5 primeiras),
    ``"1000-1004"``, ``"1,2,3"``, um inteiro ``n`` (``n`` primeiras de avaliação) ou uma lista.
    """
    if seeds is None:
        return list(spec.eval_seeds)
    if isinstance(seeds, int):
        return list(spec.eval_seeds[:seeds])
    if isinstance(seeds, Sequence) and not isinstance(seeds, str):
        return [int(x) for x in seeds]
    s = str(seeds).strip()
    base, _, n = s.partition(":")
    if base in ("eval", "val"):
        lst = list(spec.eval_seeds if base == "eval" else spec.val_seeds)
        return lst[: int(n)] if n else lst
    if "-" in s and "," not in s:
        a, b = (int(x) for x in s.split("-"))
        return list(range(a, b + 1))
    return [int(x) for x in s.split(",") if x.strip()]


# ============================================================================ report / relatório
@dataclass
class BenchReport:
    """Result of :func:`evaluate_on_bench`.

    PT-BR: Resultado de :func:`evaluate_on_bench`.
    """

    bench: str
    name: str
    seeds: list[int]
    metrics: list[str]
    primary: str
    per_seed: dict[str, dict[str, list[float]]]  # policy -> metric -> values / PT: política -> métrica -> valores
    paired: list[dict[str, Any]] = field(default_factory=list)
    summary: list[dict[str, Any]] = field(default_factory=list)
    files: dict[str, str] = field(default_factory=dict)

    @property
    def markdown(self) -> str:
        return _markdown(self)


def _summaries(per_seed: dict[str, dict[str, list[float]]], metrics: list[str], name: str) -> tuple[list, list]:
    summary, paired = [], []
    for pol, mets in per_seed.items():
        for m in metrics:
            x = np.asarray(mets.get(m, []), dtype=float)
            if x.size == 0 or not np.isfinite(x).any():
                continue
            lo, hi = bootstrap_ci(x[np.isfinite(x)])
            summary.append({"policy": pol, "metric": m, "mean": float(np.nanmean(x)), "ci_low": lo, "ci_high": hi})
    agent = per_seed[name]
    for pol, mets in per_seed.items():
        if pol == name:
            continue
        for m in metrics:
            a = np.asarray(agent.get(m, []), dtype=float)
            b = np.asarray(mets.get(m, []), dtype=float)
            ok = np.isfinite(a) & np.isfinite(b)
            if a.size == 0 or a.size != b.size or not ok.any():
                continue
            d = a[ok] - b[ok]
            lo, hi = bootstrap_ci(d)
            paired.append({"baseline": pol, "metric": m, "diff": float(d.mean()), "ci_low": lo, "ci_high": hi,
                           "significant": bool(lo > 0 or hi < 0)})  # fmt: skip
    return summary, paired


def _markdown(r: BenchReport) -> str:
    idx = {(s["policy"], s["metric"]): s for s in r.summary}
    lines = [
        f"# {r.name} on {r.bench}",
        "",
        f"{len(r.seeds)} seeds ({r.seeds[0]}-{r.seeds[-1]}); mean [95 % bootstrap CI]. "
        f"Paired difference = {r.name} - baseline on the same seeds; **bold** when the CI excludes 0.",
        "",
        "| policy | " + " | ".join(r.metrics) + " |",
        "|---" * (len(r.metrics) + 1) + "|",
    ]
    for pol in r.per_seed:
        cells = []
        for m in r.metrics:
            s = idx.get((pol, m))
            cells.append("-" if s is None else f"{s['mean']:.4g} [{s['ci_low']:.4g}, {s['ci_high']:.4g}]")
        lines.append(f"| {pol} | " + " | ".join(cells) + " |")
    lines += ["", f"## Paired difference of {r.name} to each baseline", ""]
    lines += ["| baseline | " + " | ".join(r.metrics) + " |", "|---" * (len(r.metrics) + 1) + "|"]
    pidx = {(p["baseline"], p["metric"]): p for p in r.paired}
    for pol in r.per_seed:
        if pol == r.name:
            continue
        cells = []
        for m in r.metrics:
            p = pidx.get((pol, m))
            if p is None:
                cells.append("-")
                continue
            t = f"{p['diff']:+.3g} [{p['ci_low']:+.3g}, {p['ci_high']:+.3g}]"
            cells.append(f"**{t}**" if p["significant"] else t)
        lines.append(f"| {pol} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _figure(r: BenchReport, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [p for p in r.paired if p["metric"] == r.primary]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6.0, 0.45 * len(rows) + 1.4))
    for i, p in enumerate(rows):
        color = "#257de0" if p["significant"] and p["diff"] > 0 else ("#d1495b" if p["significant"] else "#8c8c8c")
        ax.plot([p["ci_low"], p["ci_high"]], [i, i], color=color, linewidth=2.2)
        ax.plot(p["diff"], i, "o", color=color, ms=6)
    ax.axvline(0, color="#666666", linestyle="--", linewidth=1)
    ax.set_yticks(range(len(rows)), [p["baseline"] for p in rows], fontsize=8)
    ax.set_xlabel(f"Δ {r.primary}: {r.name} − baseline (paired, 95 % CI)", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"{r.name} on {r.bench} ({len(r.seeds)} seeds)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _write(r: BenchReport, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(r.markdown, encoding="utf-8")
    for fname, rows in (("paired.csv", r.paired), ("summary.csv", r.summary)):
        if rows:
            with open(out / fname, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    with open(out / "per_seed.csv", "w", newline="", encoding="utf-8") as fh:
        cw = csv.writer(fh)
        cw.writerow(["policy", "seed", *r.metrics])
        for pol, mets in r.per_seed.items():
            for i, s in enumerate(r.seeds):
                cw.writerow([pol, s, *[mets.get(m, [np.nan] * len(r.seeds))[i] for m in r.metrics]])
    _figure(r, out / "paired.png")
    r.files = {k: str(out / k) for k in ("report.md", "paired.csv", "summary.csv", "per_seed.csv", "paired.png")}


# ============================================================================ evaluation / avaliação
def _baseline_key(spec: Any) -> str:
    """Hash of everything that changes baseline results (not the agent's observation/action).

    PT-BR: Hash de tudo o que muda o resultado das referências (não a observação/ação do agente).
    """
    from vektorran import __version__
    from vektorran.core.config import load_scenario

    cfg = load_scenario(spec.source or spec.name)
    dump = cfg.model_dump(mode="json", exclude={"lineage", "plugins"})
    rl = dict(dump.get("rl") or {})
    for k in ("observation", "action", "u_max"):
        rl.pop(k, None)
    dump["rl"] = rl
    blob = json.dumps({"cfg": dump, "version": __version__}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def default_cache_dir() -> Path:
    """``~/.cache/vektorran/bench`` (``VEKTORRAN_CACHE`` overrides ``~/.cache/vektorran``).

    PT-BR: ``~/.cache/vektorran/bench`` (``VEKTORRAN_CACHE`` substitui ``~/.cache/vektorran``).
    """
    import os

    root = os.environ.get("VEKTORRAN_CACHE")
    return (Path(root) if root else Path.home() / ".cache" / "vektorran") / "bench"


def _scheduler_spec(name: str) -> Any:
    if name.startswith("gpf_b"):  # generalized PF r / R̄^β (benchmark v2 extra baselines)
        # PT: PF generalizado r / R̄^β (referências extras do benchmark v2)
        return {"name": "proportional_fair", "params": {"beta": float(name[5:])}}
    return name


def _baseline_metrics(spec: Any, name: str, seeds: list[int], cache: Path | None, env_kw: dict) -> dict:
    f = None
    if cache is not None:
        f = cache / f"{spec.name}_{_baseline_key(spec)}" / f"{name}.json"
        if f.is_file():
            got = json.loads(f.read_text(encoding="utf-8"))
            if all(str(s) in got for s in seeds):
                return _stack([got[str(s)] for s in seeds])
    env = spec.make_env(parallel=False, **env_kw)
    sched = _scheduler_spec(name)
    per = {s: run_episode(env, sched, s) for s in seeds}
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        old = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
        old.update({str(s): m for s, m in per.items()})
        f.write_text(json.dumps(old, default=float), encoding="utf-8")
    return _stack([per[s] for s in seeds])


def _stack(rows: list[dict[str, float]]) -> dict[str, list[float]]:
    keys = rows[0].keys() if rows else []
    return {k: [float(r[k]) for r in rows] for k in keys}


def _agent_env_kwargs(env_config: Any, policy: Any) -> dict[str, Any]:
    """Observation/action of the agent: from ``env_config`` (YAML with an ``rl:`` section) or
    from an ONNX sidecar.

    PT-BR: Observação/ação do agente: do ``env_config`` (YAML com seção ``rl:``) ou do JSON do ONNX.
    """
    kw: dict[str, Any] = {}
    if env_config is not None:
        from vektorran.core.config import load_scenario

        rl = dict(load_scenario(str(env_config)).rl or {})  # also imports the YAML's plugins
        # PT: também importa os plugins do YAML
        for k in ("observation", "action", "u_max"):
            if rl.get(k) is not None:
                kw[k] = rl[k]
    elif isinstance(policy, OnnxPolicy) and policy.meta:
        for k in ("observation", "action", "u_max"):
            if policy.meta.get(k) is not None:
                kw[k] = policy.meta[k]
    return kw


def bench_env(bench: str, env_config: str | Path | None = None, policy: Any = None, **env_kwargs: Any) -> Any:
    """The benchmark's evaluation environment (its reward, seeds and episode) with the agent's
    observation and action taken from ``env_config`` (or from an ONNX ``policy``'s sidecar).

    PT-BR: O ambiente de avaliação do benchmark (recompensa, sementes e episódio dele) com a
    observação e a ação do agente tiradas de ``env_config`` (ou do JSON de uma ``policy`` ONNX).
    """
    from vektorran.rl.bench import load_benchmark

    spec = load_benchmark(bench)
    return spec.make_env(parallel=False, **{**_agent_env_kwargs(env_config, policy), **env_kwargs})


def evaluate_on_bench(
    policy: Any,
    bench: str,
    *,
    name: str | None = None,
    seeds: Any = "eval",
    env_config: str | Path | None = None,
    baselines: Sequence[str] | None = None,
    extra_baselines: Sequence[str] = (),
    out: str | Path | None = None,
    cache_dir: str | Path | bool | None = None,
    algo: str | None = None,
    episode_slots: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> BenchReport:
    """Evaluate ``policy`` and the baselines of ``bench`` on the same seeds (see module docstring).

    ``baselines``: default the protocol's; ``extra_baselines`` adds more (e.g. ``"gpf_b2"``).
    ``cache_dir``: ``None`` = :func:`default_cache_dir`, ``False`` = no cache.
    ``episode_slots``: shorter episodes for smoke tests (changes the protocol; the cache key too).

    PT-BR: Avalia ``policy`` e as referências de ``bench`` nas mesmas sementes. ``baselines``:
    padrão do protocolo; ``extra_baselines`` acrescenta outras (ex.: ``"gpf_b2"``). ``cache_dir``:
    ``None`` = :func:`default_cache_dir`, ``False`` = sem cache. ``episode_slots``: episódios mais
    curtos para testes rápidos (muda o protocolo e a chave do cache).
    """
    from vektorran.rl.bench import load_benchmark, shared_policy

    say = progress or (lambda _m: None)
    spec = load_benchmark(bench)
    pol, label = load_any_policy(policy, algo)
    name = name or label
    seed_list = parse_seeds(seeds, spec)
    env_kw: dict[str, Any] = {}
    if episode_slots is not None:
        env_kw = {"episode_slots": int(episode_slots), "warmup_slots": min(int(episode_slots), 50)}
    # ``True`` (allowed by the annotation) means the default folder, as ``None``
    # PT: ``True`` (permitido pela anotação) significa a pasta padrão, como ``None``
    if cache_dir is False:
        cache = None
    elif isinstance(cache_dir, (str, Path)) and cache_dir:
        cache = Path(cache_dir)
    else:
        cache = default_cache_dir()
    if env_kw and cache is not None:
        cache = cache / f"short_{env_kw['episode_slots']}"
    agent_env = spec.make_env(parallel=False, **{**_agent_env_kwargs(env_config, pol), **env_kw})
    act: Any = pol
    if spec.multi_agent:
        act = shared_policy(lambda o: np.asarray(pol.predict(o, deterministic=True)[0]) if hasattr(pol, "predict")
                            else np.asarray(pol(o)))  # fmt: skip
    say(f"{name}: {len(seed_list)} seeds")
    per_seed: dict[str, dict[str, list[float]]] = {name: _stack([run_episode(agent_env, act, s) for s in seed_list])}
    for b in [*(baselines if baselines is not None else spec.baselines), *extra_baselines]:
        say(f"baseline {b}")
        per_seed[b] = _baseline_metrics(spec, b, seed_list, cache, env_kw)
    metrics = [m for m in spec.metrics if m in per_seed[name]]
    summary, paired = _summaries(per_seed, metrics, name)
    rep = BenchReport(spec.name, name, seed_list, metrics, spec.primary_metric, per_seed, paired, summary)
    if out is not None:
        _write(rep, Path(out))
    return rep
