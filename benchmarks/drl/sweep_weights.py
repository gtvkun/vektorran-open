"""Calibration of the fairness weight of a trade-off benchmark (``docs/benchmark_drl.md``, v2).

Runs a family of fixed rules — round robin and the generalized PF ``M = r / R̄^β`` for a grid of
β (β = 0 is Max C/I, β = 1 is PF) — on calibration seeds that are disjoint from the validation
and evaluation seeds, records the per-episode sum of each reward term, and computes the return
``Σ_t (throughput + w·jain)`` of every rule for a grid of weights ``w``. A weight is useful for a
benchmark when the best fixed rule is *not* PF and beats it clearly: then there is headroom for a
learned (state-dependent) policy, and the optimum is not a trivial known rule.

    python benchmarks/drl/sweep_weights.py --bench bench_fullbuffer_7_v2 --out sweep.json --jobs 4
    python benchmarks/drl/sweep_weights.py --report sweep.json

PT-BR: Calibração do peso de justiça de um benchmark de compromisso (``docs/benchmark_drl.md``, v2).

Roda uma família de regras fixas — round robin e o PF generalizado ``M = r / R̄^β`` para uma grade de β (β = 0 é o
Max C/I, β = 1 é o PF) — em sementes de calibração disjuntas das de validação e avaliação, registra a soma por
episódio de cada termo da recompensa e calcula o retorno ``Σ_t (throughput + w·jain)`` de cada regra para uma
grade de pesos ``w``. Um peso é útil para um benchmark quando a melhor regra fixa *não* é o PF e o supera com
folga: então há espaço para uma política aprendida (dependente do estado), e o ótimo não é uma regra conhecida
trivial. Uso: ver os comandos acima.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

BETAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0)
WEIGHTS = (0.0, 0.3, 0.6, 1.0, 1.5, 2.0, 3.0, 5.0)
SEEDS = tuple(range(800, 810))  # inside train_seeds, disjoint from val (900+) and eval (1000+)
# PT: dentro de train_seeds, disjuntas de val (900+) e eval (1000+)


def policies() -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = [("round_robin", "round_robin")]
    out += [(f"gpf_b{b:g}", {"name": "proportional_fair", "params": {"beta": b}}) for b in BETAS]
    return out


def run_one(bench: str, label: str, seeds: list[int]) -> list[dict[str, float]]:
    import torch

    from vektorran.rl.bench import load_benchmark

    torch.set_num_threads(1)
    spec = load_benchmark(bench)
    env = spec.make_env(parallel=False)
    base = env.unwrapped
    pol = dict(policies())[label]
    rows = []
    for s in seeds:
        base.reset(seed=int(s))
        acc: dict[str, float] = {}
        while True:
            _, _, term, trunc, info = base.step_scheduler(pol)
            for k, v in info["reward_terms"].items():
                acc[k] = acc.get(k, 0.0) + float(v)
            if term or trunc:
                break
        m = base.episode_metrics()
        rows.append({"seed": int(s), **{f"sum_{k}": v for k, v in acc.items()}, **m})
    return rows


def report(path: Path) -> str:
    d = json.loads(path.read_text(encoding="utf-8"))
    rows = d["rows"]
    labels = list(rows)
    tput = {k: np.array([r["sum_throughput"] for r in v]) for k, v in rows.items()}
    jain = {k: np.array([r["sum_jain"] for r in v]) for k, v in rows.items()}
    lines = [f"bench {d['bench']}, {len(d['seeds'])} calibration seeds; return = Σ throughput + w·Σ jain", ""]
    lines.append("| rule | Σ throughput | Σ Jain | " + " | ".join(f"w={w:g}" for w in WEIGHTS) + " |")
    lines.append("|---" * (3 + len(WEIGHTS)) + "|")
    for k in labels:
        cells = [f"{tput[k].mean():.1f}", f"{jain[k].mean():.1f}"]
        cells += [f"{(tput[k] + w * jain[k]).mean():.1f}" for w in WEIGHTS]
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    lines += ["", "| w | best rule | best − PF [paired 95 % CI] | PF − Max C/I | PF − RR |", "|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    for w in WEIGHTS:
        ret = {k: tput[k] + w * jain[k] for k in labels}
        best = max(labels, key=lambda k: ret[k].mean())
        diff = ret[best] - ret["gpf_b1"]
        boot = rng.choice(diff, (10_000, diff.size)).mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        lines.append(
            f"| {w:g} | {best} | {diff.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] | "
            f"{(ret['gpf_b1'] - ret['gpf_b0']).mean():+.1f} | {(ret['gpf_b1'] - ret['round_robin']).mean():+.1f} |"
        )
    return "\n".join(lines)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default="bench_fullbuffer_7_v2")
    ap.add_argument("--out", default=None)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--one", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--report", default=None)
    a = ap.parse_args()
    if a.report:
        print(report(Path(a.report)))
        return
    if a.one:
        print(json.dumps(run_one(a.bench, a.one, list(SEEDS))))
        return
    labels = [k for k, _ in policies()]
    rows: dict[str, Any] = {}
    pending = list(labels)
    running: list[tuple[str, subprocess.Popen[str]]] = []
    while pending or running:
        while pending and len(running) < a.jobs:
            k = pending.pop(0)
            cmd = [sys.executable, __file__, "--bench", a.bench, "--one", k]
            running.append((k, subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)))
        k, p = running.pop(0)
        out, _ = p.communicate()
        rows[k] = json.loads(out.strip().splitlines()[-1])
        print(f"done {k}", flush=True)
    out_path = Path(a.out or f"sweep_{a.bench}.json")
    out_path.write_text(json.dumps({"bench": a.bench, "seeds": list(SEEDS), "rows": rows}), encoding="utf-8")
    print(report(out_path))


if __name__ == "__main__":
    main()
