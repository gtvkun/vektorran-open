"""Evaluate one policy (a baseline scheduler or a trained run) on the evaluation seeds of a
benchmark and write its per-seed metrics as JSON (merged by ``report.py``).

    python benchmarks/drl/evaluate.py --bench bench_fullbuffer_7 --policy proportional_fair --out pf.json
    python benchmarks/drl/evaluate.py --bench bench_fullbuffer_7 --policy td3 \
        --run-dir benchmarks/drl/results/runs/bench_fullbuffer_7/td3 --out td3.json

PT-BR: Avalia uma política (um escalonador de referência ou uma execução treinada) nas sementes de avaliação de um
benchmark e escreve suas métricas por semente em JSON (combinadas por ``report.py``). Uso: ver os comandos acima.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import eval_policy


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--policy", required=True, help="scheduler name, or ddpg/td3/sac/ppo with --run-dir")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--which", default="best", choices=["best", "final"])
    ap.add_argument("--seeds", default=None, help="comma-separated seeds (default: the benchmark eval seeds)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else None
    d = eval_policy(
        a.bench, a.policy, Path(a.out), run_dir=Path(a.run_dir) if a.run_dir else None, which=a.which,
        quick=a.quick, seeds=seeds,
    )  # fmt: skip
    print(f"{a.bench} {d['policy']}: return {sum(d['metrics']['return']) / len(d['metrics']['return']):.4g}")


if __name__ == "__main__":
    main()
