"""Train one DRL agent on one benchmark scenario (``docs/benchmark_drl.md``).

    python benchmarks/drl/train.py --bench bench_fullbuffer_7 --algo td3 --steps 40000 \
        --out benchmarks/drl/results/runs/bench_fullbuffer_7/td3

Writes the best (validation) and final checkpoints with their frozen observation normalization,
``val_curve.csv`` (learning curve on the validation seeds), ``progress.csv`` + TensorBoard logs
and ``run.json``. ``--hp '{"learning_rate": 3e-4}'`` overrides hyperparameters.

PT-BR: Treina um agente de DRL num cenário de benchmark (``docs/benchmark_drl.md``). Uso: ver o comando acima.

Escreve o melhor checkpoint (de validação) e o final com sua normalização de observação congelada,
``val_curve.csv`` (curva de aprendizado nas sementes de validação), ``progress.csv`` + logs do TensorBoard e
``run.json``. ``--hp '{"learning_rate": 3e-4}'`` sobrescreve hiperparâmetros.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ALGOS_V2, train_run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--algo", choices=ALGOS_V2, required=True)
    ap.add_argument("--steps", type=int, default=40_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=10_000, help="validation period (steps)")
    ap.add_argument("--val-seeds", type=int, default=3, help="number of validation seeds used")
    ap.add_argument("--hp", default="{}", help="JSON dict of hyperparameter overrides")
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true", help="CI smoke run (tiny episodes)")
    a = ap.parse_args()
    info = train_run(
        a.bench, a.algo, a.steps, Path(a.out), seed=a.seed, hp_override=json.loads(a.hp),
        eval_every=a.eval_every, n_val=a.val_seeds, quick=a.quick,
    )  # fmt: skip
    print(json.dumps({k: v for k, v in info.items() if k != "hp"}))


if __name__ == "__main__":
    main()
