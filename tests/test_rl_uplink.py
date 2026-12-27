"""RL environment on the uplink (``link: ul``, docs/specs/uplink.md §9): the neutral action is
proportional fair slot by slot, and ``ul_ue_features`` exposes PHR and BSR.

PT-BR: Ambiente de RL no enlace de subida (UL, ``link: ul``, docs/specs/uplink.md §9): a ação neutra é proportional fair
slot a slot, e ``ul_ue_features`` expõe PHR e BSR.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from vektorran import Simulator
from vektorran.rl.env import VektorRanEnv
from vektorran.rl.ul_observations import UL_FEATURES

UL = {"link": "ul"}


def test_ul_neutral_action_reproduces_pf_bit_exact():
    env = VektorRanEnv(
        "drl_small",
        overrides=UL,
        observation="ul_ue_features",
        agent_cells=[0, 1],
        episode_slots=40,
        warmup_slots=5,
        default_scheduler="proportional_fair",
    )
    got = []
    env.core.sim.add_observer(lambda r: got.append((r.allocation.rb_owner.copy(), r.ue["served_bits"].copy())))
    env.reset(seed=11)
    assert env.core.ctx.link == "ul"
    zero = np.zeros(env.action_space.shape, dtype=np.float32)
    while not env.step(zero)[3]:
        pass
    sim = Simulator(
        "drl_small", seed=11, overrides={**UL, "mac.scheduler": "proportional_fair", "results.record": False}
    )
    ref = []
    sim.add_observer(lambda r: ref.append((r.allocation.rb_owner.copy(), r.ue["served_bits"].copy())))
    sim.run(45)
    assert len(got) == len(ref) == 45
    for (a, sa), (b, sb) in zip(got, ref, strict=True):
        assert np.array_equal(a, b)
        assert np.array_equal(sa, sb)
    assert sum(float(s.sum()) for _, s in ref) > 0


def test_ul_observation_has_phr_and_bsr():
    env = VektorRanEnv("drl_small", overrides=UL, observation="ul_ue_features", episode_slots=10, warmup_slots=3)
    obs, _ = env.reset(seed=3)
    names = env.core.observation.features
    assert names[-2:] == UL_FEATURES
    assert env.observation_space.contains(obs)
    x = np.asarray(obs)
    valid = x[:, 0] > 0
    phr = x[valid, names.index("phr")]
    assert np.all((phr >= 0) & (phr <= 1)) and np.ptp(phr) > 0, "PHR column must vary across UEs"
    ctx = env.core.ctx
    assert ctx.phr_db is not None and ctx.bsr_bits is not None
