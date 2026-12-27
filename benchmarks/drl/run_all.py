"""Reproduce the DRL benchmark (``docs/benchmark_drl.md``): training (with the small learning-rate
search), evaluation on the held-out seeds and the report (CSV tables + PNG figures).

    python benchmarks/drl/run_all.py                 # everything (≈ 3–4 h on a 4-core laptop CPU)
    python benchmarks/drl/run_all.py --quick         # CI smoke run (tiny episodes, a few minutes)
    python benchmarks/drl/run_all.py --phase report  # rebuild tables/figures from results/

Phases (``--phase``, default ``all``):

* ``train`` — the runs of :data:`RUNS`. On ``bench_fullbuffer_7`` every algorithm is trained
  with each learning rate of :data:`common.HP_GRID` (the small search); the configuration with
  the best validation score is the one evaluated (``selected.json``). The other benchmarks use
  the default learning rate of each algorithm (:data:`common.ALGO_DEFAULTS`).
* ``eval`` — every baseline and every selected trained run on the 20 evaluation seeds, one
  process per (benchmark, policy): the best validation checkpoint (label ``<algo>``) and the
  last checkpoint (``<algo>-final``).
* ``report`` — ``report.py``.

Processes run in parallel (``--jobs``) with ``subprocess`` (no fork: Windows-safe), one CPU
thread each. Results go to ``benchmarks/drl/results/`` (``--quick``: ``results_quick/``).

PT-BR: Reproduz o benchmark de DRL (``docs/benchmark_drl.md``): treinamento (com a pequena busca de taxa de
aprendizado), avaliação nas sementes reservadas e o relatório (tabelas CSV + figuras PNG). Uso: ver os comandos acima
(tudo: ≈ 3–4 h numa CPU de notebook de 4 núcleos; ``--quick``: poucos minutos).

Fases (``--phase``, padrão ``all``):

* ``train`` — as execuções de :data:`RUNS`. Em ``bench_fullbuffer_7`` cada algoritmo é treinado com cada taxa de
  aprendizado de :data:`common.HP_GRID` (a pequena busca); a configuração com a melhor pontuação de validação é a
  avaliada (``selected.json``). Os outros benchmarks usam a taxa de aprendizado padrão de cada algoritmo
  (:data:`common.ALGO_DEFAULTS`).
* ``eval`` — toda referência e toda execução treinada selecionada nas 20 sementes de avaliação, um processo por
  (benchmark, política): o melhor checkpoint de validação (rótulo ``<algo>``) e o último checkpoint
  (``<algo>-final``).
* ``report`` — ``report.py``.

Os processos rodam em paralelo (``--jobs``) com ``subprocess`` (sem fork: seguro no Windows), uma thread de CPU
cada. Os resultados vão para ``benchmarks/drl/results/`` (``--quick``: ``results_quick/``).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import ALGOS, HP_GRID  # noqa: E402

SEARCH_BENCH = "bench_fullbuffer_7"
#: (benchmark, algorithm, training steps) of the reference run; SEARCH_BENCH runs are repeated
#: for every configuration of HP_GRID.
#: PT-BR: (benchmark, algoritmo, passos de treinamento) da execução de referência; as execuções de SEARCH_BENCH são
#: repetidas para cada configuração de HP_GRID.
RUNS: list[tuple[str, str, int]] = [
    *[(SEARCH_BENCH, a, 25_000) for a in ALGOS],
    *[("bench_qos_mixed", a, 25_000) for a in ALGOS],
    ("bench_mobility", "sac", 25_000),
    ("bench_multicell", "sac", 15_000),  # 3 transitions (one per agent cell) per step
    # PT: 3 transições (uma por célula agente) por passo
]
BENCHES = ["bench_fullbuffer_7", "bench_qos_mixed", "bench_mobility", "bench_multicell"]
BASELINES = ["round_robin", "proportional_fair", "max_ci", "mlwdf", "exp_rule", "log_rule"]


def tag_of(hp: dict) -> str:
    return "_".join(f"{'lr' if k == 'learning_rate' else k}{v}" for k, v in hp.items())


def run_dirs(res: Path, bench: str, algo: str) -> list[tuple[Path, dict]]:
    """Run directories (and hyperparameter overrides) of one (benchmark, algorithm).

    PT-BR: Diretórios de execução (e sobrescritas de hiperparâmetros) de um (benchmark, algoritmo).
    """
    base = res / "runs" / bench
    if bench == SEARCH_BENCH:
        return [(base / f"{algo}_{tag_of(hp)}", hp) for hp in HP_GRID[algo]]
    return [(base / algo, {})]


def run_pool(cmds: list[tuple[list[str], Path]], jobs: int) -> None:
    """Run ``(argv, log_file)`` commands, at most ``jobs`` at a time.

    PT-BR: Roda os comandos ``(argv, log_file)``, no máximo ``jobs`` ao mesmo tempo.
    """
    pending = list(cmds)
    running: list[tuple[subprocess.Popen, Path, float, object]] = []
    while pending or running:
        while pending and len(running) < jobs:
            argv, log = pending.pop(0)
            log.parent.mkdir(parents=True, exist_ok=True)
            fh = open(log, "a", encoding="utf-8")  # append: a resumed training continues its log
            # PT: append: um treinamento retomado continua seu log
            proc = subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT, cwd=HERE)
            running.append((proc, log, time.time(), fh))
            print(f"started {' '.join(argv[2:])}", flush=True)
        for item in list(running):
            p, log, t0, fh = item
            if p.poll() is not None:
                fh.close()  # type: ignore[attr-defined]
                running.remove(item)
                status = "ok" if p.returncode == 0 else f"FAILED ({p.returncode}, see {log})"
                print(f"finished in {time.time() - t0:.0f} s: {log} {status}", flush=True)
        time.sleep(1.0)


def select(res: Path) -> dict[str, dict[str, str]]:
    """Selected run directory per (benchmark, algorithm): best validation score (``run.json``).

    PT-BR: Diretório de execução selecionado por (benchmark, algoritmo): melhor pontuação de validação (``run.json``).
    """
    sel: dict[str, dict[str, str]] = {}
    rows = []
    for bench, algo, _ in RUNS:
        best = None
        for d, hp in run_dirs(res, bench, algo):
            rj = d / "run.json"
            if not rj.is_file():
                continue
            info = json.loads(rj.read_text(encoding="utf-8"))
            rows.append({"bench": bench, "algo": algo, "run": d.name, **hp, "best_val": info["best_val"]})
            if best is None or info["best_val"] > best[1]:
                best = (d, info["best_val"])
        if best is not None:
            sel.setdefault(bench, {})[algo] = best[0].relative_to(res).as_posix()
    (res / "selected.json").write_text(json.dumps({"selected": sel, "runs": rows}, indent=1), encoding="utf-8")
    return sel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", default="all", choices=["all", "train", "eval", "report"])
    ap.add_argument("--quick", action="store_true", help="CI smoke run (tiny episodes and budgets)")
    ap.add_argument("--jobs", type=int, default=None, help="parallel processes (default 14, quick 4)")
    ap.add_argument("--steps-scale", type=float, default=1.0, help="multiply the training steps of RUNS")
    ap.add_argument("--eval-every", type=int, default=None, help="validation period (default 5000 steps)")
    ap.add_argument("--force", action="store_true", help="re-run finished trainings / existing evaluations")
    ap.add_argument("--baselines-only", action="store_true", help="eval phase: only the baseline schedulers")
    a = ap.parse_args()
    q = a.quick
    res = HERE / ("results_quick" if q else "results")
    jobs = a.jobs or (4 if q else 14)
    every = a.eval_every or (60 if q else 5_000)
    py = sys.executable
    qf = ["--quick"] if q else []
    phases = ["train", "eval", "report"] if a.phase == "all" else [a.phase]

    if "train" in phases:
        cmds = []
        for bench, algo, steps in RUNS:
            n = 120 if q else int(steps * a.steps_scale)
            for d, hp in run_dirs(res, bench, algo):
                argv = [py, "train.py", "--bench", bench, "--algo", algo, "--steps", str(n), "--eval-every", str(every),
                        "--hp", json.dumps(hp), "--out", str(d), *qf]  # fmt: skip
                if a.force or not (d / "run.json").is_file():  # resumable: skip finished runs
                    # PT: retomável: pula execuções terminadas
                    cmds.append((argv, d / "train.log"))
        run_pool(cmds, jobs)

    if "eval" in phases:
        sel = {} if a.baselines_only else select(res)
        cmds = []
        for bench in BENCHES:
            for pol in BASELINES:
                out = res / "eval" / bench / f"{pol}.json"
                cmds.append(
                    (
                        [py, "evaluate.py", "--bench", bench, "--policy", pol, "--out", str(out), *qf],
                        out.with_suffix(".log"),
                    )
                )
            for algo, rel in sel.get(bench, {}).items():
                # best validation checkpoint (model selection) and last checkpoint (what training ended with)
                # PT: melhor checkpoint de validação (seleção de modelo) e último checkpoint (com o que o treinamento
                # terminou)
                for which, name in (("best", algo), ("final", f"{algo}-final")):
                    out = res / "eval" / bench / f"{name}.json"
                    argv = [py, "evaluate.py", "--bench", bench, "--policy", name, "--run-dir", str(res / rel),
                            "--which", which, "--out", str(out), *qf]  # fmt: skip
                    cmds.append((argv, out.with_suffix(".log")))
        if not a.force:  # resumable: keep evaluations that are already there
            # PT: retomável: mantém as avaliações que já existem
            cmds = [c for c in cmds if not Path(c[0][c[0].index("--out") + 1]).is_file()]
        run_pool(cmds, jobs)

    if "report" in phases:
        pub = [] if q else ["--publish"]
        subprocess.run([py, "report.py", "--results", str(res), *pub], cwd=HERE, check=True)


if __name__ == "__main__":
    main()
