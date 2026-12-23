"""Aggregate RL step throughput with ``n`` environments in subprocesses (``gymnasium`` AsyncVectorEnv).

DRL on a large scenario is usually limited by the simulator, and one simulator uses one core: running
``n`` environments in parallel multiplies the transitions per second until the cores (or the memory
bandwidth) run out. BLAS is limited to one thread per process.

Usage::

    python benchmarks/perf/parallel_envs.py 3gpp_uma --envs 1 2 4 --steps 60
    python benchmarks/perf/parallel_envs.py 3gpp_uma --set channel.fading.params.update_period_slots=4

PT-BR: Vazão agregada de passos de RL com ``n`` ambientes em subprocessos (``gymnasium`` AsyncVectorEnv).

DRL num cenário grande normalmente é limitado pelo simulador, e um simulador usa um núcleo: rodar ``n`` ambientes
em paralelo multiplica as transições por segundo até acabarem os núcleos (ou a banda de memória). O BLAS fica
limitado a uma thread por processo.
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Any


def measure(name: str, n_envs: int, steps: int, overrides: dict[str, Any]) -> float:
    """Transitions per second (all environments) of ``steps`` vector steps after reset.

    PT-BR: Transições por segundo (todos os ambientes) de ``steps`` passos vetoriais após o reset.
    """
    import numpy as np

    from vektorran.rl.env import make_env

    env = make_env(name, n_envs=n_envs, vectorization="async")
    opts = {"scenario_overrides": overrides} if overrides else None
    env.reset(seed=list(range(n_envs)), options=opts)
    act = np.zeros(env.action_space.shape, dtype=np.float32)
    for _ in range(3):
        env.step(act)
    t0 = time.perf_counter()
    for _ in range(steps):
        env.step(act)
    dt = time.perf_counter() - t0
    env.close()
    return n_envs * steps / dt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scenario")
    ap.add_argument("--envs", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)
    import yaml

    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    ov = {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in args.set)}
    print(f"| {args.scenario} envs | transitions/s | per env |")
    print("|---:|---:|---:|")
    for n in args.envs:
        tps = measure(args.scenario, n, args.steps, ov)
        print(f"| {n} | {tps:.1f} | {tps / n:.1f} |", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
