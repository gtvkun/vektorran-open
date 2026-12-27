"""Evaluate a policy against classic schedulers with common random numbers and paired
bootstrap confidence intervals, record an offline dataset and run an exported ONNX actor as a
scheduler.

    python examples/rl/evaluate.py                                   # baselines only
    python examples/rl/evaluate.py --model runs/ddpg_scores/ddpg_scores.zip --algo ddpg
    python examples/rl/evaluate.py --onnx runs/ddpg_scores/actor.onnx
    python examples/rl/evaluate.py --dataset runs/pf_dataset --behavior proportional_fair

PT-BR: Avalia uma política contra escalonadores clássicos com números aleatórios comuns e intervalos de confiança
bootstrap pareados, grava um conjunto de dados offline e executa um ator ONNX exportado como escalonador. Uso: ver os
comandos acima.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import vektorran.rl  # noqa: F401
from vektorran.core.engine import Simulator
from vektorran.rl import evaluate
from vektorran.rl.dataset import record_dataset
from vektorran.rl.env import VektorRanEnv


def _train_kwargs() -> dict:
    spec = importlib.util.spec_from_file_location("train_ddpg_scores", Path(__file__).with_name("train_ddpg_scores.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(mod.ENV_KWARGS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="Stable-Baselines3 .zip")
    ap.add_argument("--algo", default="ddpg", help="SB3 class of --model (ddpg, td3, sac, ppo)")
    ap.add_argument("--onnx", help="exported actor: run it as scheduler/onnx in the full simulator")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--dataset", help="record an offline dataset here (npz)")
    ap.add_argument("--behavior", default="proportional_fair")
    ap.add_argument("--episodes", type=int, default=5)
    args = ap.parse_args()

    kw = _train_kwargs()
    env = VektorRanEnv(**kw)
    policy = None
    if args.model:
        from vektorran.rl.sb3 import load_model

        policy = load_model(args.model, args.algo)
    res = evaluate(
        policy,
        env,
        name=args.algo.upper() if policy is not None else None,
        baselines=["round_robin", "proportional_fair", "max_ci", "mlwdf"],
        seeds=range(1000, 1000 + args.seeds),
        reference="round_robin",
    )
    print(res.to_markdown())

    if args.onnx:
        sched = {"name": "onnx", "params": {"model_path": args.onnx, "cells": env.unwrapped.core.agent_cells}}
        sim = Simulator(kw["scenario"], seed=1000, overrides={"mac.scheduler": sched})
        sim.run(500)
        print("scheduler/onnx:", sim.summary().get("mean_cell_tput_mbps"), "Mbit/s mean cell throughput")
        print("inference:", sim.scheduler.inference_stats())

    if args.dataset:
        path = record_dataset(env, args.behavior, args.episodes, args.dataset, seeds=range(args.episodes))
        print(f"dataset written to {path}")
    return None


if __name__ == "__main__":
    sys.exit(main())
