"""Benchmark v2 of the DRL schedulers: reference protocol + baselines; bring your own agent
(``docs/benchmark_drl.md``, section "Benchmark v2").

    python benchmarks/drl/run_v2.py --phase baselines   # every baseline on every v2 benchmark
    python benchmarks/drl/run_v2.py --phase report      # report_v2.py (tables + figures)
    python benchmarks/drl/run_v2.py --phase demo        # SHORT training demo (3000 steps, TD3)
    python benchmarks/drl/run_v2.py --quick             # CI smoke run of every phase

v2 does not ship trained agents: the protocol (``catalog/bench/*_v2.yaml``: scenario, reward,
seeds, metrics) and the baseline results are the reference, and you evaluate your own agent
against them with ``vektor rl evaluate <model> --bench <name>`` (or ``evaluate.py`` of a
``vektor new drl-scheduler`` project). The ``demo`` phase trains TD3 with the per-UE shared
actor for a few thousand steps only: it shows the tooling end to end and is a smoke test, not a
benchmark result (it is not included in the report).

Differences from v1 (``run_all.py``, kept unchanged to reproduce v1): recalibrated fairness
weight, κ = 0.5, standard CSI delay and handover times, and the generalized-PF rules of the
calibration sweep (``sweep_weights.py``) as extra baselines. Every phase is resumable: existing
evaluation files are skipped unless ``--force``. At most ``--jobs`` processes (default 3) run at a
time. Results: ``benchmarks/drl/results/v2/`` (``--quick``: ``results_quick/v2/``).

PT-BR: Benchmark v2 dos escalonadores DRL: protocolo de referência + referências; traga o seu
próprio agente. O v2 não distribui agentes treinados: o protocolo e os resultados das referências
são a referência, e você avalia o seu agente contra eles com ``vektor rl evaluate <modelo>
--bench <nome>``. A fase ``demo`` treina TD3 por poucos milhares de passos só para mostrar as
ferramentas de ponta a ponta (teste rápido, não é resultado de benchmark).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_all import run_pool  # noqa: E402

FB = "bench_fullbuffer_7_v2"
QOS = "bench_qos_mixed_v2"
MOB = "bench_mobility_v2"
MC = "bench_multicell_v2"
BENCHES = [FB, QOS, MOB, MC]
BASELINES = ["round_robin", "proportional_fair", "max_ci", "mlwdf", "exp_rule", "log_rule"]
#: Fixed generalized-PF rules r / R̄^β of the calibration sweep (sweep_weights.py): β = 5 is the
#: best fixed rule of the family for the v2 weight, β = 2 the start of its plateau.
#: PT-BR: Regras PF generalizadas fixas da varredura de calibração.
GPF = {FB: ["gpf_b2", "gpf_b5"], MOB: ["gpf_b2", "gpf_b5"], MC: ["gpf_b2", "gpf_b5"]}
#: Training demo (usage example and smoke test, not a result).
#: PT-BR: Demonstração de treinamento (exemplo de uso e teste rápido, não é resultado).
DEMO = {"bench": FB, "algo": "td3", "steps": 3000, "eval_every": 1000, "seed": 0, "eval_seeds": 5}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", default="all", choices=["all", "baselines", "report", "demo"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", default=None, help="comma-separated benchmarks to restrict the baselines to")
    a = ap.parse_args()
    q = a.quick
    res = HERE / ("results_quick" if q else "results") / "v2"
    py = sys.executable
    qf = ["--quick"] if q else []
    only = set(a.only.split(",")) if a.only else None
    phases = ["baselines", "report", "demo"] if a.phase == "all" else [a.phase]

    if "baselines" in phases:
        cmds = []
        for bench in BENCHES:
            if only is not None and bench not in only:
                continue
            for pol in [*BASELINES, *GPF.get(bench, [])]:
                out = res / "eval" / bench / f"{pol}.json"
                if a.force or not out.is_file():
                    argv = [py, "evaluate.py", "--bench", bench, "--policy", pol, "--out", str(out), *qf]
                    cmds.append((argv, out.with_suffix(".log")))
        run_pool(cmds, a.jobs)

    if "report" in phases:
        import subprocess

        pub = [] if q else ["--publish"]
        subprocess.run([py, "report_v2.py", "--results", str(res), *pub], cwd=HERE, check=True)

    if "demo" in phases:
        d = res / "demo" / f"{DEMO['algo']}_s{DEMO['seed']}"
        steps, every = (120, 60) if q else (DEMO["steps"], DEMO["eval_every"])
        if a.force or not (d / "run.json").is_file():
            argv = [py, "train.py", "--bench", DEMO["bench"], "--algo", DEMO["algo"], "--steps", str(steps),
                    "--eval-every", str(every), "--val-seeds", "2", "--seed", str(DEMO["seed"]), "--out", str(d),
                    *qf]  # fmt: skip
            run_pool([(argv, d / "train.log")], 1)
        from vektorran.rl.bench import load_benchmark

        seeds = load_benchmark(DEMO["bench"]).eval_seeds[: 2 if q else DEMO["eval_seeds"]]
        out = d / "eval.json"
        argv = [py, "evaluate.py", "--bench", DEMO["bench"], "--policy", f"{DEMO['algo']}-s{DEMO['seed']}",
                "--run-dir", str(d), "--seeds", ",".join(map(str, seeds)), "--out", str(out), *qf]  # fmt: skip
        run_pool([(argv, d / "eval.log")], 1)
        got = json.loads(out.read_text(encoding="utf-8"))["metrics"]["return"]
        pf_f = res / "eval" / DEMO["bench"] / "proportional_fair.json"
        msg = f"demo {DEMO['algo']} ({steps} steps): mean return {sum(got) / len(got):.3f} on {len(seeds)} seeds"
        if pf_f.is_file():
            pf = json.loads(pf_f.read_text(encoding="utf-8"))
            by_seed = dict(zip(pf["seeds"], pf["metrics"]["return"], strict=True))
            if all(s in by_seed for s in seeds):
                diff = sum(g - by_seed[s] for g, s in zip(got, seeds, strict=True)) / len(seeds)
                msg += f"; paired difference to PF {diff:+.3f}"
        print(msg + " (usage demo, not a benchmark result)")


if __name__ == "__main__":
    main()
