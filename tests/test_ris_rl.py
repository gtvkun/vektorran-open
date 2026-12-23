"""RL action ``ris_phase`` (``docs/specs/ris.md`` §6): scheduling action + agent-controlled RIS phases.

PT-BR: Ação de RL ``ris_phase`` (``docs/specs/ris.md`` §6): ação de escalonamento + fases da RIS controladas pelo
agente.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from vektorran.rl.env import VektorRanEnv
from vektorran.testing import assert_contracts


def _env(**kw: object) -> VektorRanEnv:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return VektorRanEnv("6g_ris_drl", episode_slots=6, warmup_slots=2, **kw)


def test_ris_phase_action_commands_the_panel_of_the_agent_cell():
    env = _env()
    obs, _ = env.reset(seed=5)
    assert env.observation_space.contains(obs)
    space = env.action_space
    assert set(space.spaces) == {"sched", "ris"}
    assert space["ris"].shape == (1, 256)
    sim = env.core.sim
    act = env.core.neutral()
    assert space.contains(act)
    act["ris"] = np.full((1, 256), 0.5, dtype=np.float32)  # θ = π/2 on every element / PT: θ = π/2 em todo elemento
    before = sim.ris.reconfigurations
    _, r, _, _, _ = env.step(act)
    assert np.isfinite(r)
    np.testing.assert_allclose(sim.ris.control.phases(0), np.pi / 2)
    # the next decision slot has begun: the command is applied there (one-slot latency)
    # PT: o próximo slot de decisão já começou: o comando é aplicado nele (latência de um slot)
    assert sim.ris.reconfigurations == before + 1
    np.testing.assert_allclose(np.asarray(sim.ris.phases[0]), np.pi / 2)
    _, r, _, _, _ = env.step(space.sample())
    assert np.isfinite(r)
    assert sim.ris.reconfigurations == before + 2


def test_ris_phase_beam_mode():
    env = _env(action={"name": "ris_phase", "params": {"mode": "beam"}})
    env.reset(seed=1)
    assert env.action_space["ris"].nvec.tolist() == [256]
    a = env.core.neutral()
    a["ris"] = np.array([17])
    env.step(a)
    from vektorran.ris.control import dft_beam_phases

    np.testing.assert_allclose(env.core.sim.ris.control.phases(0), dft_beam_phases(env.core.sim.ris.panels[0], 17))


def test_ris_phase_needs_external_control():
    with pytest.raises(ValueError, match="external"):
        _env(overrides={"ris.control": "aligned"})


def test_ris_phase_contracts():
    assert_contracts("action", "ris_phase")


def test_ris_phase_flattens_for_ddpg():
    """``FlattenDictAction`` turns ``{ris, sched}`` into one Box; the zero action = PF + zero phases.

    PT-BR: ``FlattenDictAction`` transforma ``{ris, sched}`` num único Box; a ação zero = PF + fases zero.
    """
    from vektorran.rl.wrappers import FlattenDictAction

    env = FlattenDictAction(_env())
    env.reset(seed=2)
    assert env.action_space.shape == (256 + 8,)
    _, r, _, _, _ = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
    assert np.isfinite(r)
    np.testing.assert_array_equal(env.unwrapped.core.sim.ris.control.phases(0), np.zeros(256))
