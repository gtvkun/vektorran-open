"""Benchmark v2 of the DRL schedulers (``docs/benchmark_drl.md``, section "Benchmark v2").

    python benchmarks/drl/run_v2.py --phase train     # main runs: 3 training seeds per agent
    python benchmarks/drl/run_v2.py --phase eval      # baselines + every run on the eval seeds
    python benchmarks/drl/run_v2.py --phase report    # report_v2.py (tables + figures)
    python benchmarks/drl/run_v2.py --phase package   # zip the trained models (GitHub release)
    python benchmarks/drl/run_v2.py --quick           # CI smoke run of every phase

Differences from v1 (``run_all.py``, kept unchanged to reproduce v1): the ``*_v2`` benchmark
scenarios (recalibrated fairness weight, κ = 0.5, standard CSI delay and handover times), the
per-UE shared actor for TD3/SAC, MaskablePPO on ``rb_discrete``, 100k training steps, three
training seeds per agent (results are reported across seeds), three one-hyperparameter tuning
variants, and the best fixed generalized-PF rule of the calibration sweep
(``sweep_weights.py``) as an extra baseline. Policies trained on ``bench_fullbuffer_7_v2`` are
also evaluated, without retraining, on ``bench_mobility_v2`` and ``bench_multicell_v2`` (label
suffix ``xfer``).

Every phase is resumable: finished trainings (``run.json``) and existing evaluation files are
skipped unless ``--force``. At most ``--jobs`` processes (default 6) run at a time, one CPU
thread each. Results: ``benchmarks/drl/results/v2/`` (``--quick``: ``results_quick/v2/``).
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_all import run_pool  # noqa: E402

FB = "bench_fullbuffer_7_v2"
QOS = "bench_qos_mixed_v2"
MOB = "bench_mobility_v2"
MC = "bench_multicell_v2"
BENCHES = [FB, QOS, MOB, MC]
SEEDS = [0, 1, 2]
STEPS = 100_000
#: Training runs (benchmark, algorithm, tag, hyperparameter overrides, seed) in queue order
#: (resumable). SAC and TD3 (per-UE shared actor) first with three seeds, then PPO-rule and
#: MaskablePPO, then one-hyperparameter tuning variants (one seed, same budget). Not retrained in
#: v2 for lack of CPU time: DDPG (TD3 is its corrected form; both behaved alike in v1) and the
#: QoS benchmark (its v2 baselines are evaluated).
RUNS: list[tuple[str, str, str, dict, int]] = [
    *[(FB, a, "", {}, 0) for a in ("sac", "td3", "ppo", "maskppo")],
    *[(FB, a, "", {}, s) for s in (1, 2) for a in ("sac", "td3")],
    *[(FB, a, "", {}, s) for a in ("ppo", "maskppo") for s in (1, 2)],
    (FB, "sac", "g0.99", {"gamma": 0.99}, 0),
    (FB, "td3", "n0.1", {"noise": 0.1}, 0),
    (FB, "sac", "set128", {"set_arch": [128, 128]}, 0),
]
EVAL_EVERY = 20_000
N_VAL = 3
BASELINES = ["round_robin", "proportional_fair", "max_ci", "mlwdf", "exp_rule", "log_rule"]
#: Fixed generalized-PF rules of the calibration sweep (sweep_weights.py): β = 5 is the best
#: fixed rule of the family for the v2 weight, β = 2 the start of its plateau.
GPF = {FB: ["gpf_b2", "gpf_b5"], MOB: ["gpf_b2", "gpf_b5"], MC: ["gpf_b2", "gpf_b5"]}
#: Zero-shot transfer: the selected checkpoints of these agents trained on FB, evaluated on MOB and MC.
TRANSFER = {MOB: FB, MC: FB}
TRANSFER_ALGOS = ("sac", "td3")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", default="all", choices=["all", "train", "eval", "report", "package"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", default=None, help="comma-separated benchmarks to restrict train/eval to")
    a = ap.parse_args()
    q = a.quick
    res = HERE / ("results_quick" if q else "results") / "v2"
    py = sys.executable
    qf = ["--quick"] if q else []
    only = set(a.only.split(",")) if a.only else None
    seeds = SEEDS[:1] if q else SEEDS
    runs = [r for r in RUNS if only is None or r[0] in only]

    def run_dir(bench: str, algo: str, tag: str, seed: int) -> Path:
        return res / "runs" / bench / f"{algo}{'_' + tag if tag else ''}_s{seed}"

    phases = ["train", "eval", "report", "package"] if a.phase == "all" else [a.phase]

    def train_cmd(bench: str, algo: str, steps: int, seed: int, hp: dict, d: Path) -> tuple[list[str], Path]:
        argv = [py, "train.py", "--bench", bench, "--algo", algo, "--steps", str(120 if q else steps),
                "--eval-every", str(60 if q else EVAL_EVERY), "--val-seeds", str(N_VAL), "--seed", str(seed),
                "--hp", json.dumps(hp), "--out", str(d), *qf]  # fmt: skip
        return argv, d / "train.log"

    def eval_cmds(trained: bool) -> list[tuple[list[str], Path]]:
        cmds = []
        for bench in BENCHES:
            if only is not None and bench not in only:
                continue
            for pol in [*BASELINES, *GPF.get(bench, [])]:
                out = res / "eval" / bench / f"{pol}.json"
                argv = [py, "evaluate.py", "--bench", bench, "--policy", pol, "--out", str(out), *qf]
                cmds.append((argv, out.with_suffix(".log")))
            src = TRANSFER.get(bench, bench)
            for b, algo, tag, _hp, seed in RUNS if trained else []:
                if b != src or (src != bench and (tag or algo not in TRANSFER_ALGOS)):
                    continue
                d = run_dir(src, algo, tag, seed)
                if seed not in seeds or not (d / "run.json").is_file():
                    continue
                xfer = "-xfer" if src != bench else ""
                for which, suffix in (("best", ""), ("final", "-final"))[: 1 if xfer else 2]:
                    name = f"{algo}{tag}-s{seed}{xfer}{suffix}"
                    out = res / "eval" / bench / f"{name}.json"
                    argv = [py, "evaluate.py", "--bench", bench, "--policy", name, "--run-dir", str(d),
                            "--which", which, "--out", str(out), *qf]  # fmt: skip
                    cmds.append((argv, out.with_suffix(".log")))
        if not a.force:
            cmds = [c for c in cmds if not Path(c[0][c[0].index("--out") + 1]).is_file()]
        return cmds

    if "train" in phases:
        cmds = []
        for bench, algo, tag, hp, seed in runs:
            if seed in seeds:
                d = run_dir(bench, algo, tag, seed)
                if a.force or not (d / "run.json").is_file():  # unfinished runs resume from ckpt.json
                    cmds.append(train_cmd(bench, algo, STEPS, seed, hp, d))
        if "eval" in phases:  # baselines fill the slots between the first and the second wave
            cmds = cmds[: a.jobs] + eval_cmds(trained=False) + cmds[a.jobs :]
        run_pool(cmds, a.jobs)

    if "eval" in phases:
        run_pool(eval_cmds(trained=True), a.jobs)

    if "report" in phases:
        import subprocess

        pub = [] if q else ["--publish"]
        subprocess.run([py, "report_v2.py", "--results", str(res), *pub], cwd=HERE, check=True)

    if "package" in phases:
        rel = HERE / "release"
        rel.mkdir(exist_ok=True)
        out = rel / ("vektorran_drl_benchmark_v2_models_quick.zip" if q else "vektorran_drl_benchmark_v2_models.zip")
        n = 0
        with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for d in sorted((res / "runs").glob("*/*")):
                for f in sorted(d.iterdir()):
                    if f.suffix in (".zip", ".npz", ".csv", ".json") and not f.name.startswith("ckpt"):
                        z.write(f, f"v2/{d.parent.name}/{d.name}/{f.name}")
                        n += 1
        print(f"{out}: {n} files")


if __name__ == "__main__":
    main()
