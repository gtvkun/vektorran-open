"""Benchmark: slots/s of a scenario (default: minimal_dense = 21 cells, 210 UEs, 50 RBs).

Usage: python scripts/bench.py [scenario] [--slots N] [--repeat R] [--record] [--scheduler NAME]

``--repeat R`` times R consecutive blocks of N slots and reports the fastest block (wall clock)
and the process CPU time of that block: on a busy machine the best block and the CPU time are
far more stable than a single wall-clock measurement.

PT-BR: Avaliação de desempenho: slots/s de um cenário (padrão: minimal_dense = 21 células, 210 UEs, 50 RBs).

Uso: python scripts/bench.py [scenario] [--slots N] [--repeat R] [--record] [--scheduler NOME]

``--repeat R`` cronometra R blocos consecutivos de N slots e reporta o bloco mais rápido (relógio de parede) e o
tempo de CPU do processo nesse bloco: numa máquina ocupada o melhor bloco e o tempo de CPU são bem mais estáveis
que uma única medição de relógio de parede.
"""

from __future__ import annotations

import argparse
import time

from vektorran import Simulator


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", nargs="?", default="minimal_dense")
    ap.add_argument("--slots", type=int, default=2000)
    ap.add_argument("--repeat", type=int, default=1, help="timed blocks of --slots slots (best one is reported)")
    ap.add_argument("--record", action="store_true", help="record per-slot arrays")
    ap.add_argument("--scheduler", default=None)
    a = ap.parse_args()
    ov = {"results.record": a.record}
    if a.scheduler:
        ov["mac.scheduler"] = a.scheduler
    t0 = time.perf_counter()
    sim = Simulator(a.scenario, overrides=ov)
    t_init = time.perf_counter() - t0
    for _ in range(20):  # warm-up / PT: aquecimento
        sim.step()
    best_wall, best_cpu = float("inf"), float("inf")
    for _ in range(max(1, a.repeat)):
        t0, c0 = time.perf_counter(), time.process_time()
        for _ in range(a.slots):
            sim.step()
        dt, dc = time.perf_counter() - t0, time.process_time() - c0
        if dt < best_wall:
            best_wall, best_cpu = dt, dc
    i = sim.info
    print(
        f"{a.scenario}: C={i.n_cells} U={i.n_ues} B={i.n_rb} scheduler={sim.config.mac.scheduler.name} "
        f"record={a.record} | init {t_init:.3f} s | {a.slots / best_wall:.0f} slots/s "
        f"({1e3 * best_wall / a.slots:.3f} ms/slot, CPU {1e3 * best_cpu / a.slots:.3f} ms/slot)"
    )


if __name__ == "__main__":
    main()
