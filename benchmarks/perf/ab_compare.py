"""A/B speed comparison of two source trees (e.g. before/after a change) on a noisy machine.

Each round runs ``bench.py`` once per tree in two fresh subprocesses (``PYTHONPATH`` pointing at the tree's
``src``) **at the same time**, so that both see the same machine conditions (thermal state, other jobs,
memory bandwidth). The speed-up is the median over the rounds of the paired ratio B/A of slots/s (CPU
time); the A and B columns are the medians of the rounds. Sequential A-then-B runs were measured to be
biased by up to ±10 % on a laptop with background load; paired runs agree within a few percent.

Usage::

    python benchmarks/perf/ab_compare.py --a /path/to/base/src --b src --rounds 3 3gpp_uma drl_small
    python benchmarks/perf/ab_compare.py --a base/src --b src --rl drl_small --rl 3gpp_uma
    python benchmarks/perf/ab_compare.py --a src --b src --set-b channel.fading.params.update_period_slots=4 3gpp_uma

PT-BR: Comparação A/B de velocidade entre duas árvores de código (p.ex. antes/depois de uma mudança) numa máquina
ruidosa.

Cada rodada executa ``bench.py`` uma vez por árvore em dois subprocessos novos (``PYTHONPATH`` apontando para o
``src`` da árvore) **ao mesmo tempo**, para que os dois vejam as mesmas condições da máquina (estado térmico, outros
jobs, banda de memória). O ganho é a mediana, sobre as rodadas, da razão pareada B/A de slots/s (tempo de CPU); as
colunas A e B são as medianas das rodadas. Execuções sequenciais A-depois-B mostraram viés de até ±10 % num
notebook com carga de fundo; execuções pareadas concordam dentro de poucos por cento.
"""

from __future__ import annotations

import argparse
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

BENCH = Path(__file__).with_name("bench.py")
_ROW = re.compile(r"^\| (\S+) \| (sim|rl) \| [\d.]+ \| ([\d.]+) \| ([\d.]+) \|")


def start_tree(src: str, args: list[str]) -> subprocess.Popen[str]:
    """Start one ``bench.py`` run with ``src`` on ``PYTHONPATH``.

    PT-BR: Inicia uma execução do ``bench.py`` com ``src`` no ``PYTHONPATH``.
    """
    env = dict(os.environ, PYTHONPATH=str(Path(src).resolve()))
    return subprocess.Popen([sys.executable, str(BENCH), *args], env=env, stdout=subprocess.PIPE, text=True)


def parse(stdout: str) -> dict[tuple[str, str], float]:
    """slots/s (CPU) per (scenario, path) from the table printed by ``bench.py``.

    PT-BR: slots/s (CPU) por (cenário, caminho) a partir da tabela impressa pelo ``bench.py``.
    """
    res: dict[tuple[str, str], float] = {}
    for line in stdout.splitlines():
        m = _ROW.match(line)
        if m:
            res[(m.group(1), m.group(2))] = float(m.group(3))
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--a", required=True, help="src directory of tree A (reference)")
    ap.add_argument("--b", required=True, help="src directory of tree B (candidate)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--rl", action="append", default=[])
    ap.add_argument("--set-b", action="append", default=[], metavar="KEY=VALUE", help="override for tree B only")
    ap.add_argument("scenarios", nargs="*")
    args = ap.parse_args(argv)
    # one pair of processes per scenario: both measure the same scenario at the same time (a process that
    # finishes early would leave the other one alone on the machine)
    # PT: um par de processos por cenário: os dois medem o mesmo cenário ao mesmo tempo (um processo que
    # PT: termina antes deixaria o outro sozinho na máquina)
    items = [[s] for s in args.scenarios] + [["--rl", r] for r in args.rl]
    b_extra = [x for s in args.set_b for x in ("--set", s)]
    runs: list[tuple[dict[tuple[str, str], float], dict[tuple[str, str], float]]] = []
    for i in range(args.rounds):
        ra: dict[tuple[str, str], float] = {}
        rb: dict[tuple[str, str], float] = {}
        for item in items:
            bargs = [*item, "--repeat", str(args.repeat)]
            pa = start_tree(args.a, bargs)
            pb = start_tree(args.b, bargs + b_extra)
            out_a, _ = pa.communicate()
            out_b, _ = pb.communicate()
            if pa.returncode or pb.returncode:
                raise SystemExit(f"bench.py failed (A: {pa.returncode}, B: {pb.returncode})")
            ra.update(parse(out_a))
            rb.update(parse(out_b))
        runs.append((ra, rb))
        print(f"round {i + 1}/{args.rounds} done", file=sys.stderr, flush=True)
    print("| scenario | path | A slots/s | B slots/s | speed-up (median B/A) | min–max B/A |")
    print("|---|---|---:|---:|---:|---|")
    for k in runs[0][0]:
        a = [ra[k] for ra, _ in runs]
        b = [rb.get(k, float("nan")) for _, rb in runs]
        ratio = [y / x for x, y in zip(a, b, strict=True)]
        print(
            f"| {k[0]} | {k[1]} | {statistics.median(a):.1f} | {statistics.median(b):.1f} | "
            f"{statistics.median(ratio):.2f}x | {min(ratio):.2f}–{max(ratio):.2f} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
