"""Train a DDPG (or TD3) scheduler with continuous per-UE scores on ``drl_fullbuffer`` and compare it
with round robin, proportional fair and Max C/I on held-out seeds (paired, bootstrap CIs).

Action ``scores`` with ``score_map="pf_mult"``: M[u,b] = PF[u,b]·exp(3·a_u), a ∈ [-1,1]^U_max, so
the (tanh) actor starts close to proportional fair and learns how to deviate from it.
Observation ``ue_features`` (fixed physical normalization). Agent cell 0; the 20 other cells use
proportional fair. Traffic: full buffer (throughput/fairness trade-off); reward = cell
throughput (fraction of the slot capacity) + PF utility increment; γ = 0 by default (the
throughput term is immediate and the PF term is potential-based), exploration noise σ = 0.1.

Reference run (``python examples/rl/train_ddpg_scores.py``: 5000 steps in 144 s on a laptop CPU,
seed 0; 10 evaluation seeds 1000-1009, mean [95 % bootstrap CI], paired difference to RR):

    policy   return  cell tput [Mbit/s]               Jain   5%-ile UE tput [Mbit/s]
    DDPG     103.6   16.49  (diff +1.26 [-2.45, +4.70])  0.50   0.41  (diff -1.26 [-2.22, -0.54])
    RR        98.5   15.23                               0.72   1.67
    PF       119.6   18.38  (diff +3.15 [+2.67, +3.64])  0.73   2.05
    Max C/I  166.3   26.60  (diff +11.4 [+9.15, +13.8])  0.39   0.31

5000 steps are a smoke budget: the actor drifts from PF towards channel-aware (unfair)
allocations but does not beat PF yet, and its gain over RR is not significant. Train longer
(``--steps 50000``) and over several training seeds for research results.

    pip install "vektorran[rl]"
    python examples/rl/train_ddpg_scores.py                         # 5000 steps, ~5 min on a laptop CPU
    python examples/rl/train_ddpg_scores.py --algo td3 --steps 20000 --out runs/td3

The trained actor is exported to ONNX (``<out>/actor.onnx``) and can then run in any scenario as
``mac: {scheduler: {name: onnx, params: {model_path: ..., cells: [0]}}}``.

PT-BR: Treina um escalonador DDPG (ou TD3) com pontuações contínuas por UE em ``drl_fullbuffer`` e o compara com round
robin, proportional fair e Max C/I em sementes reservadas (pareado, ICs bootstrap).

Ação ``scores`` com ``score_map="pf_mult"``: M[u,b] = PF[u,b]·exp(3·a_u), a ∈ [-1,1]^U_max, de modo que o ator
(tanh) começa perto do proportional fair e aprende a se afastar dele. Observação ``ue_features`` (normalização
física fixa). Célula agente 0; as outras 20 células usam proportional fair. Tráfego: buffer cheio (compromisso
vazão/justiça); recompensa = vazão da célula (fração da capacidade do slot) + incremento da utilidade PF; γ = 0
por padrão (o termo de vazão é imediato e o termo PF é baseado em potencial), ruído de exploração σ = 0,1.

A tabela acima é a execução de referência (5000 passos em 144 s numa CPU de notebook, semente 0; 10 sementes de
avaliação 1000-1009, média [IC bootstrap de 95 %], diferença pareada para o RR). 5000 passos são um orçamento de
teste rápido: o ator deriva do PF para alocações cientes do canal (injustas), mas ainda não supera o PF, e seu
ganho sobre o RR não é significativo. Para resultados de pesquisa, treine por mais tempo (``--steps 50000``) e
com várias sementes de treino.

O ator treinado é exportado para ONNX (``<out>/actor.onnx``) e pode então ser executado em qualquer cenário como
``mac: {scheduler: {name: onnx, params: {model_path: ..., cells: [0]}}}``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import vektorran.rl  # noqa: F401  (registers VektorRAN/Scheduling-v0)
from vektorran.rl import evaluate
from vektorran.rl.env import VektorRanEnv

# The catalog scenario `drl_fullbuffer` carries the whole RL setting in its `rl:` section
# (action, observation, reward, agent cell, episode length); keyword arguments would override it.
# PT: O cenário de catálogo `drl_fullbuffer` traz toda a configuração de RL na sua seção `rl:` (ação, observação,
# recompensa, célula agente, duração do episódio); argumentos nomeados a sobrescreveriam.
ENV_KWARGS = {"scenario": "drl_fullbuffer"}
TRAIN_SEEDS = range(0, 1000)
EVAL_SEEDS = range(1000, 1010)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", choices=["ddpg", "td3"], default="ddpg")
    ap.add_argument("--steps", type=int, default=5000, help="training environment steps (slots)")
    ap.add_argument("--eval-seeds", type=int, default=len(EVAL_SEEDS))
    ap.add_argument("--out", default="runs/ddpg_scores")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gamma", type=float, default=0.0, help="discount (throughput reward is immediate)")
    ap.add_argument("--noise", type=float, default=0.1, help="std of the Gaussian exploration noise")
    args = ap.parse_args()

    import torch
    from stable_baselines3 import DDPG, TD3
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.noise import NormalActionNoise

    torch.set_num_threads(1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    env = Monitor(VektorRanEnv(**ENV_KWARGS))
    # training episodes use seeds 0..999 (disjoint from the evaluation seeds 1000..)
    # PT: os episódios de treinamento usam as sementes 0..999 (disjuntas das sementes de avaliação 1000..)
    seeds = iter(TRAIN_SEEDS)
    reset = env.reset
    env.reset = lambda **kw: reset(**{**kw, "seed": next(seeds)})  # type: ignore[method-assign]

    n_act = env.action_space.shape[0]
    algo = {"ddpg": DDPG, "td3": TD3}[args.algo]
    model = algo(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        buffer_size=50_000,
        learning_starts=300,
        batch_size=128,
        gamma=args.gamma,
        train_freq=1,
        gradient_steps=1,
        action_noise=NormalActionNoise(np.zeros(n_act), args.noise * np.ones(n_act)),
        policy_kwargs={"net_arch": [128, 128]},
        seed=args.seed,
        verbose=0,
    )
    t0 = time.perf_counter()
    model.learn(total_timesteps=args.steps, progress_bar=False)
    t_train = time.perf_counter() - t0
    print(f"trained {args.algo.upper()} for {args.steps} steps in {t_train:.0f} s ({args.steps / t_train:.1f} steps/s)")
    model.save(out / f"{args.algo}_scores")

    eval_env = VektorRanEnv(**ENV_KWARGS)
    res = evaluate(
        model,
        eval_env,
        name=args.algo.upper(),
        baselines=["round_robin", "proportional_fair", "max_ci"],
        seeds=list(EVAL_SEEDS)[: args.eval_seeds],
        reference="round_robin",
    )
    md = res.to_markdown()
    print(md)
    (out / "results.md").write_text(md, encoding="utf-8")
    (out / "results.json").write_text(json.dumps(res.to_dict(), indent=1), encoding="utf-8")

    try:
        from vektorran.rl.export import to_onnx

        info = to_onnx(model, eval_env, out / "actor.onnx")
        print(f"ONNX actor: {info['path']} (max |torch - onnx| = {info['max_abs_err']:.2e})")
    except ImportError as exc:  # onnx / onnxruntime not installed / PT: onnx / onnxruntime não instalados
        print(f"ONNX export skipped: {exc}")


if __name__ == "__main__":
    main()
