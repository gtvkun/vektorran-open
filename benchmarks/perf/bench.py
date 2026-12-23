"""Throughput benchmark of catalog scenarios: construction time and slots per second.

Runs each scenario (``Simulator`` path and, optionally, the RL environment step path) for a fixed
number of slots after a short warm-up and prints a Markdown table. ``--profile DIR`` additionally
writes a cProfile ``.prof`` file and a text top-40 (cumulative and total time) per scenario.

Usage::

    python benchmarks/perf/bench.py                      # default set
    python benchmarks/perf/bench.py 3gpp_uma --slots 50 --profile out/
    python benchmarks/perf/bench.py --rl drl_small --rl 3gpp_uma

PT-BR: Benchmark de vazão de cenários do catálogo: tempo de construção e slots por segundo.

Roda cada cenário (caminho ``Simulator`` e, opcionalmente, o passo do ambiente de RL) por um número
fixo de slots após um aquecimento curto e imprime uma tabela Markdown. ``--profile DIR`` também grava
um arquivo ``.prof`` do cProfile e um top-40 em texto (tempo cumulativo e total) por cenário.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import time
from pathlib import Path
from typing import Any

#: Default scenario set and the slots measured for each (large ones get fewer slots).
# PT: Conjunto padrão de cenários e os slots medidos para cada um (os grandes têm menos slots).
DEFAULT: dict[str, int] = {
    "minimal": 300,
    "drl_small": 300,
    "3gpp_uma": 60,
    "3gpp_uma_mimo": 40,
    "3gpp_uma_cdl": 30,
    "3gpp_umi_fr2": 60,
    "3gpp_uma_ca": 40,
    "slicing_embb_urllc": 100,
}


def _sim_runner(name: str, overrides: dict[str, Any]) -> tuple[float, Any]:
    """Build a ``Simulator`` and return (construction seconds, step callable).

    PT-BR: Constrói um ``Simulator`` e devolve (segundos de construção, função de passo).
    """
    from vektorran.core.engine import Simulator

    t0 = time.perf_counter()
    sim = Simulator(name, overrides=overrides or None)
    return time.perf_counter() - t0, sim.step


def _rl_runner(name: str, overrides: dict[str, Any]) -> tuple[float, Any]:
    """Build the RL environment, reset it and return (construction+reset seconds, step callable).

    The step uses a constant zero action (exactly PF for the score scheduler).

    PT-BR: Constrói o ambiente de RL, faz o reset e devolve (segundos de construção+reset, função de
    passo). O passo usa uma ação constante nula (exatamente PF para o escalonador score).
    """
    import numpy as np

    from vektorran.rl.env import VektorRanEnv

    t0 = time.perf_counter()
    env = VektorRanEnv(name)
    env.reset(seed=1, options={"scenario_overrides": overrides} if overrides else None)
    dt = time.perf_counter() - t0
    act = np.zeros(env.action_space.shape, dtype=np.float32)

    def step() -> None:
        _, _, term, trunc, _ = env.step(act)
        if term or trunc:
            env.reset(seed=1, options={"scenario_overrides": overrides} if overrides else None)

    return dt, step


def measure(
    name: str,
    n: int,
    rl: bool = False,
    warm: int = 3,
    profile: Path | None = None,
    overrides: dict[str, Any] | None = None,
    repeat: int = 1,
) -> dict[str, Any]:
    """Measure one scenario; returns a row dict (name, mode, init_s, slots_per_s, top hotspots).

    ``repeat`` > 1 times ``repeat`` consecutive blocks of ``n`` slots and keeps the fastest (robust to
    background load on a shared machine). ``sps`` is based on the process CPU time (``time.process_time``,
    insensitive to other processes competing for the cores; the simulator is single-threaded), ``sps_wall``
    on the wall-clock time.

    PT-BR: Mede um cenário; devolve um dicionário de linha (nome, modo, init_s, slots_por_s, hotspots).
    ``repeat`` > 1 cronometra ``repeat`` blocos consecutivos de ``n`` slots e fica com o mais rápido (robusto a
    carga de fundo numa máquina compartilhada). ``sps`` usa o tempo de CPU do processo (``time.process_time``,
    insensível a outros processos disputando os núcleos; o simulador é single-thread), ``sps_wall`` o tempo de
    relógio.
    """
    init_s, step = (_rl_runner if rl else _sim_runner)(name, overrides or {})
    for _ in range(warm):
        step()
    prof = cProfile.Profile() if profile is not None else None
    best = best_wall = float("inf")
    for _ in range(max(1, repeat)):
        t0, c0 = time.perf_counter(), time.process_time()
        if prof is not None:
            prof.enable()
        for _ in range(n):
            step()
        if prof is not None:
            prof.disable()
        best = min(best, time.process_time() - c0)
        best_wall = min(best_wall, time.perf_counter() - t0)
    row: dict[str, Any] = {"name": name, "mode": "rl" if rl else "sim", "init_s": init_s, "n": n}
    row["sps"], row["sps_wall"] = n / max(best, 1e-9), n / best_wall
    if prof is not None and profile is not None:
        profile.mkdir(parents=True, exist_ok=True)
        tag = f"{name}_{row['mode']}"
        prof.dump_stats(str(profile / f"{tag}.prof"))
        buf = io.StringIO()
        st = pstats.Stats(prof, stream=buf)
        st.sort_stats("tottime").print_stats(40)
        st.sort_stats("cumulative").print_stats(40)
        (profile / f"{tag}.txt").write_text(buf.getvalue(), encoding="utf-8")
        # three largest self-time functions for the table / PT: as três maiores funções por tempo próprio
        st2 = pstats.Stats(prof)
        items = sorted(st2.stats.items(), key=lambda kv: kv[1][2], reverse=True)  # type: ignore[attr-defined]
        tot = sum(v[2] for _, v in items) or 1.0
        row["top"] = ", ".join(f"{Path(k[0]).stem}:{k[2]} {100 * v[2] / tot:.0f}%" for k, v in items[:3])
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scenarios", nargs="*", help="scenario names (default: the standard set)")
    ap.add_argument("--slots", type=int, default=None, help="slots per scenario (default: per-scenario)")
    ap.add_argument("--rl", action="append", default=[], help="also time the RL env step of this scenario")
    ap.add_argument("--profile", type=Path, default=None, help="write cProfile output to this directory")
    ap.add_argument("--repeat", type=int, default=1, help="timed blocks per scenario (the fastest is kept)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="scenario override (YAML value)")
    args = ap.parse_args(argv)
    import yaml

    ov = {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in args.set)}
    names = args.scenarios or ([] if args.rl else list(DEFAULT))
    kw: dict[str, Any] = {"profile": args.profile, "overrides": ov, "repeat": args.repeat}
    rows = [measure(n, args.slots or DEFAULT.get(n, 50), **kw) for n in names]
    rows += [measure(n, args.slots or DEFAULT.get(n, 50), rl=True, **kw) for n in args.rl]
    print("| scenario | path | init [s] | slots/s (CPU) | slots/s (wall) | top self-time |")
    print("|---|---|---:|---:|---:|---|")
    for r in rows:
        print(
            f"| {r['name']} | {r['mode']} | {r['init_s']:.2f} | {r['sps']:.1f} | {r['sps_wall']:.1f} | "
            f"{r.get('top', '')} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
