"""Benchmark: slots/s of a scenario (default: minimal_dense = 21 cells, 210 UEs, 50 RBs).

Usage: python scripts/bench.py [scenario] [--slots N] [--record]

PT-BR: Benchmark: slots/s de um cenário (default: minimal_dense = 21 células, 210 UEs, 50 RBs).

Uso: python scripts/bench.py [scenario] [--slots N] [--record]
"""

from __future__ import annotations

import argparse
import time

from vektorran import Simulator


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", nargs="?", default="minimal_dense")
    ap.add_argument("--slots", type=int, default=2000)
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
    t0 = time.perf_counter()
    for _ in range(a.slots):
        sim.step()
    dt = time.perf_counter() - t0
    i = sim.info
    print(
        f"{a.scenario}: C={i.n_cells} U={i.n_ues} B={i.n_rb} scheduler={sim.config.mac.scheduler.name} "
        f"record={a.record} | init {t_init:.3f} s | {a.slots / dt:.0f} slots/s ({1e3 * dt / a.slots:.3f} ms/slot)"
    )


if __name__ == "__main__":
    main()
