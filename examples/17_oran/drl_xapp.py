"""Tutorial 17 — skeleton of a DRL xApp: a Gymnasium agent on the O-RAN-style near-RT RIC (docs/specs/oran.md).

``vektorran.oran.env.XAppEnv`` makes one environment step = one control period: the action (``Box(-1, 1, (S,))``,
shares ``softmax(2a)`` of the slices of cell 0) becomes a ``SliceQuotaControl``, the simulator runs until the next
KPM report, and the observation (``Box(0, 1, (S·7,))``) and the reward (delay SLA of the slices, minus how far
their budgets were overshot, + served share of the cell's demand) come from that report. Replace ``policy`` below with your agent; with ``--train`` and Stable-Baselines3 installed
(``pip install vektorran[rl]``) a DDPG agent is trained for ``--train-steps`` control periods.

    python examples/17_oran/drl_xapp.py                       # random vs fixed policies, 3 episodes of 20 periods
    python examples/17_oran/drl_xapp.py --quick               # 1 short episode (smoke test)
    python examples/17_oran/drl_xapp.py --train --train-steps 2000

PT-BR: Tutorial 17 — esqueleto de um xApp de DRL: um agente do Gymnasium no RIC near-RT no estilo O-RAN
(docs/specs/oran.md).

``vektorran.oran.env.XAppEnv`` faz com que um passo do ambiente seja um período de controle: a ação
(``Box(-1, 1, (S,))``, frações ``softmax(2a)`` das fatias da célula 0) vira um ``SliceQuotaControl``, o simulador
executa até o próximo relatório KPM, e a observação (``Box(0, 1, (S·7,))``) e a recompensa (SLA de atraso das
fatias, menos o quanto os orçamentos foram ultrapassados, + parcela atendida da demanda da célula) vêm desse
relatório. Substitua ``policy`` abaixo pelo seu agente; com ``--train`` e o
Stable-Baselines3 instalado (``pip install vektorran[rl]``), um agente DDPG é treinado por ``--train-steps``
períodos de controle. Comandos de exemplo acima.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable

import numpy as np

from vektorran.oran.env import XAppEnv


def episode(env: XAppEnv, policy: Callable[[np.ndarray], np.ndarray], seed: int) -> tuple[float, int]:
    """Return and length of one episode of ``policy``.

    PT-BR: Retorno e duração de um episódio da ``policy``.
    """
    obs, _ = env.reset(seed=seed)
    ret, k, done = 0.0, 0, False
    while not done:
        obs, r, term, trunc, _ = env.step(policy(obs))
        ret, k, done = ret + r, k + 1, term or trunc
    return ret, k


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--periods", type=int, default=20, help="control periods per episode")
    ap.add_argument("--period-ms", type=float, default=20.0)
    ap.add_argument("--train", action="store_true", help="train a DDPG agent (Stable-Baselines3)")
    ap.add_argument("--train-steps", type=int, default=2000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    episodes, periods = (1, 4) if a.quick else (a.episodes, a.periods)
    # 3 cells (one site) keep the example fast / PT: 3 células (um site) mantêm o exemplo rápido
    env = XAppEnv(
        "drl_slicing",
        cell=0,
        period_ms=a.period_ms,
        control_delay_slots=2,
        episode_reports=periods,
        overrides={"deployment": {"params": {"n_rings": 0}}},
    )
    obs_shape, act_shape = env.observation_space.shape, env.action_space.shape
    print(f"XAppEnv: obs {obs_shape}, action {act_shape}, slices {env.node_info.slice_names}")
    print(f"period {a.period_ms:g} ms = {env.agent.period_slots} slots, control delay 2 slots, {periods} periods\n")

    rng = np.random.default_rng(0)
    policies: dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "random": lambda obs: rng.uniform(-1, 1, env.action_space.shape),
        "equal shares": lambda obs: np.zeros(env.action_space.shape),
        "URLLC first": lambda obs: np.array([-0.5, 0.5]),
    }
    if a.train:
        from stable_baselines3 import DDPG  # [rl] extra / PT: extra [rl]

        model = DDPG("MlpPolicy", env, learning_starts=min(200, a.train_steps // 4), seed=0, verbose=0)
        model.learn(total_timesteps=a.train_steps)
        policies["DDPG"] = lambda obs: model.predict(obs, deterministic=True)[0]

    print("| policy | mean episode return | periods |")
    print("|---|---|---|")
    for name, pol in policies.items():
        res = [episode(env, pol, seed=100 + e) for e in range(episodes)]
        print(f"| {name} | {np.mean([r for r, _ in res]):.3f} | {res[0][1]} |")


if __name__ == "__main__":
    main()
