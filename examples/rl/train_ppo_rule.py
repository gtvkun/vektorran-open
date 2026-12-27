"""PPO that selects, every 10 slots, which classic rule schedules cell 0 of ``drl_small``
(action ``rule_choice``: RR, PF, Max C/I, M-LWDF, EXP rule, LOG rule) — a DQN/PPO-style
"rule selection" agent (Comşa et al., IEEE TNSM 2018). Vectorized training with 4 environments
(``SyncVectorEnv``-like ``DummyVecEnv``; use ``--async`` for subprocesses).

    python examples/rl/train_ppo_rule.py --steps 4000

PT-BR: PPO que escolhe, a cada 10 slots, qual regra clássica escalona a célula 0 de ``drl_small`` (ação
``rule_choice``: RR, PF, Max C/I, M-LWDF, regra EXP, regra LOG) — um agente de "seleção de regra" no estilo
DQN/PPO (Comşa et al., IEEE TNSM 2018). Treinamento vetorizado com 4 ambientes (``DummyVecEnv`` parecido com
``SyncVectorEnv``; use ``--async`` para subprocessos). Uso: ver o comando acima.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import vektorran.rl  # noqa: F401
from vektorran.rl import evaluate
from vektorran.rl.env import VektorRanEnv

ENV_KWARGS = {
    "scenario": "drl_small",
    "action": {"name": "rule_choice", "params": {"rules": ["round_robin", "proportional_fair", "max_ci", "mlwdf"]}},
    "observation": {"name": "ue_features", "params": {"flatten": True}},
    "reward": {"pf_utility": 1.0, "throughput": 1.0, "delay_violation": 0.5},
    "decision_period": 10,
    "episode_slots": 500,
    "warmup_slots": 100,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=4000, help="PPO decisions (×10 slots each)")
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--async", dest="use_async", action="store_true", help="SubprocVecEnv (spawn on Windows)")
    ap.add_argument("--eval-seeds", type=int, default=5)
    ap.add_argument("--out", default="runs/ppo_rule")
    args = ap.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    venv = make_vec_env(
        VektorRanEnv,
        n_envs=args.n_envs,
        seed=0,  # training seeds 0, 1, 2, ... (evaluation uses 1000+)
        # PT: sementes de treinamento 0, 1, 2, ... (a avaliação usa 1000+)
        env_kwargs=ENV_KWARGS,
        vec_env_cls=SubprocVecEnv if args.use_async else DummyVecEnv,
    )
    model = PPO("MlpPolicy", venv, n_steps=128, batch_size=128, gamma=0.95, ent_coef=0.01, seed=0, verbose=1)
    model.learn(total_timesteps=args.steps)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "ppo_rule")
    venv.close()

    res = evaluate(
        model,
        VektorRanEnv(**ENV_KWARGS),
        name="PPO-rule",
        baselines=["proportional_fair", "round_robin", "mlwdf"],
        seeds=range(1000, 1000 + args.eval_seeds),
    )
    print(res.to_markdown())


if __name__ == "__main__":
    main()
