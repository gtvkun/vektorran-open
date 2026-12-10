"""RL environment, action/observation/reward components (docs/specs/rl.md §4–§7, §12)."""

from __future__ import annotations

import time

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

from gymnasium.utils.env_checker import check_env  # noqa: E402

import vektorran.rl  # noqa: E402  (registers the environment)
from vektorran.core import registry  # noqa: E402
from vektorran.core.engine import Simulator  # noqa: E402
from vektorran.core.interfaces import QosArrays  # noqa: E402
from vektorran.rl.env import VektorRanEnv  # noqa: E402
from vektorran.rl.materialize import Materializer  # noqa: E402
from vektorran.rl.view import cell_view  # noqa: E402
from vektorran.testing.fixtures import make_context, make_info  # noqa: E402

ALL_TERMS = {
    "pf_utility": 1.0,
    "throughput": 1.0,
    "alpha_utility": 0.1,
    "jain": 0.1,
    "delay_violation": 1.0,
    "delay_norm": 1.0,
    "drops": 1.0,
    "gbr_deficit": 1.0,
    "bler": 1.0,
    "rb_usage": 0.1,
    "invalid": 1.0,
}
ACTIONS = [
    "scores",
    {"name": "scores", "params": {"score_shape": "ue_rb"}},
    {"name": "scores", "params": {"score_map": "raw"}},
    {"name": "scores", "params": {"score_map": "softmax_share"}},
    "rb_discrete",
    "rule_choice",
    "metric_weights",
    "la_offset",
    "hierarchical",
]
OBSERVATIONS = ["ue_features", "ue_rb_tensor", "graph"]


def small_env(**kw):
    kw.setdefault("episode_slots", 20)
    kw.setdefault("warmup_slots", 5)
    return VektorRanEnv("minimal", **kw)


# ----------------------------------------------------------------------------- API
def test_registered_on_import():
    assert vektorran.rl.ENV_ID in gym.registry
    env = gym.make(vektorran.rl.ENV_ID, scenario="minimal", episode_slots=3, warmup_slots=0)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    env.close()


def test_catalog_lists_rl_kinds():
    for kind in ("action", "observation", "reward"):
        assert registry.catalog(kind), kind
    assert registry.get("scheduler", "onnx") is not None


@pytest.mark.parametrize("action", ACTIONS, ids=lambda a: a if isinstance(a, str) else str(a["params"]))
def test_check_env_all_action_modes(action):
    env = small_env(action=action, reward=ALL_TERMS)
    check_env(env, skip_render_check=True)


@pytest.mark.parametrize("observation", OBSERVATIONS)
def test_check_env_all_observations(observation):
    env = small_env(observation=observation, action="rb_discrete")
    check_env(env, skip_render_check=True)


def test_observation_in_space_random_steps():
    """O1 (shortened): observations stay in their space under random actions."""
    for ob in OBSERVATIONS:
        env = small_env(observation=ob, action="scores", episode_slots=60)
        obs, _ = env.reset(seed=3)
        for _ in range(60):
            assert env.observation_space.contains(obs)
            obs, *_ = env.step(env.action_space.sample())


def test_truncation_and_termination():
    env = small_env(episode_slots=7, decision_period=2)
    env.reset(seed=1)
    flags = []
    for _ in range(4):
        _, _, term, trunc, info = env.step(env.action_space.sample())
        flags.append((term, trunc))
    assert flags == [(False, False), (False, False), (False, False), (False, True)]
    assert info["t"] == 8


def test_multi_cell_centralized_shapes():
    env = small_env(agent_cells=[0, 4, 9], action="rb_discrete")
    obs, info = env.reset(seed=2)
    assert obs.shape[0] == 3 and env.action_space.shape == (3, env.core.info.n_rb)
    assert info["action_mask"].shape[0] == 3
    _, _r, _, _, info = env.step(env.action_space.sample())
    assert info["reward_vec"].shape == (3, 1)
    check_env(env, skip_render_check=True)


# ----------------------------------------------------------------------------- neutral = PF
@pytest.mark.parametrize(
    ("action", "cells"),
    [
        ("scores", [0]),
        ({"name": "scores", "params": {"score_shape": "ue_rb"}}, [0, 5]),
        ("la_offset", [0]),
        ("scores", "all"),
    ],
)
def test_neutral_action_reproduces_pf_bit_exact(action, cells):
    """§12.5 / A3: scores=0 (pf_mult) ⇒ allocations identical to proportional_fair, slot by slot."""
    env = VektorRanEnv(
        "drl_small",
        action=action,
        agent_cells=cells,
        episode_slots=60,
        warmup_slots=5,
        default_scheduler="proportional_fair",
    )
    got = []
    env.core.sim.add_observer(lambda r: got.append((r.allocation.rb_owner.copy(), r.ue["served_bits"].copy())))
    env.reset(seed=11)
    zero = np.zeros(env.action_space.shape, dtype=np.float32)
    while not env.step(zero)[3]:
        pass
    sim = Simulator("drl_small", seed=11, overrides={"mac.scheduler": "proportional_fair", "results.record": False})
    ref = []
    sim.add_observer(lambda r: ref.append((r.allocation.rb_owner.copy(), r.ue["served_bits"].copy())))
    sim.run(65)
    assert len(got) == len(ref) == 65
    for (a, sa), (b, sb) in zip(got, ref, strict=True):
        assert np.array_equal(a, b)
        assert np.array_equal(sa, sb)


# ----------------------------------------------------------------------------- determinism / CRN
def _episode(env, seed, actions):
    obs, _ = env.reset(seed=seed)
    out = [np.asarray(obs).copy()]
    rew = []
    for a in actions:
        obs, r, _, trunc, _ = env.step(a)
        out.append(np.asarray(obs).copy())
        rew.append(r)
        if trunc:
            break
    return out, rew


def test_determinism_same_seed_same_actions():
    env = VektorRanEnv("drl_small", episode_slots=30, warmup_slots=5, reward=ALL_TERMS)
    env.action_space.seed(0)
    acts = [env.action_space.sample() for _ in range(30)]
    o1, r1 = _episode(env, 5, acts)
    o2, r2 = _episode(env, 5, acts)
    assert all(np.array_equal(a, b) for a, b in zip(o1, o2, strict=True))
    assert r1 == r2
    o3, _ = _episode(env, 6, acts)
    assert not all(np.array_equal(a, b) for a, b in zip(o1, o3, strict=True))


def test_common_random_numbers_independent_of_policy():
    """§7: same seed ⇒ same fading and traffic arrivals whatever the policy."""
    env = VektorRanEnv("drl_small", episode_slots=40, warmup_slots=2)

    def trace(policy):
        env.reset(seed=21)
        sim = env.core.sim
        fad, arr = [], []
        orig = sim.fading.channel

        def spy(*a, **k):
            fo = orig(*a, **k)
            fad.append(np.array(fo.gain, copy=True))
            return fo

        sim.fading.channel = spy
        while True:
            before = sim.traffic.stats()["arrived_bits"]
            _, _, _, trunc, _ = policy()
            arr.append(sim.traffic.stats()["arrived_bits"] - before)
            if trunc:
                break
        return fad, arr

    rng = np.random.default_rng(0)
    f1, a1 = trace(lambda: env.step_scheduler("round_robin"))
    f2, a2 = trace(lambda: env.step(rng.uniform(-1, 1, env.action_space.shape).astype(np.float32)))
    assert len(f1) == len(f2) > 0
    assert all(np.array_equal(x, y) for x, y in zip(f1, f2, strict=True))
    assert np.array_equal(a1, a2)


# ----------------------------------------------------------------------------- actions (A1–A6)
def _ctx(n_ues=2, n_rb=3, buffer=1e6, **kw):
    info = make_info(n_cells=1, n_ues=n_ues, n_rb=n_rb)
    ctx = make_context(info, seed=1, buffer_bits=np.full(n_ues, buffer), sinr_db_range=(10.0, 20.0), **kw)
    return info, ctx


def _action(name, info, **params):
    a = registry.create("action", name, params)
    a.reset(info)
    return a


def _alloc(ctx, decision):
    m = Materializer()
    m.reset(ctx.info)
    return m.allocate_decisions(ctx, [decision])


def test_a1_rb_discrete_owners():
    info, ctx = _ctx()
    act = _action("rb_discrete", info, u_max=2)
    d = act.to_scheduler(np.array([0, 1, 2]), ctx)
    alloc = _alloc(ctx, d)
    assert alloc.rb_owner[0].tolist() == [0, 1, -1]
    assert d.invalid == 0


def test_a2_rb_discrete_invalid_fallback():
    info, ctx = _ctx()
    act = _action("rb_discrete", info, u_max=4)
    d = act.to_scheduler(np.array([3, 0, 1]), ctx)  # slot 3 is padding (2 UEs)
    assert d.invalid == 1
    alloc = _alloc(ctx, d)
    pf = registry.create("scheduler", "proportional_fair", {"buffer_aware": False})
    pf.reset(info)
    expect = pf.allocate(ctx).rb_owner[0, 0]
    assert alloc.rb_owner[0].tolist() == [expect, 0, 1]
    act_e = _action("rb_discrete", info, u_max=4, invalid_policy="empty")
    assert _alloc(ctx, act_e.to_scheduler(np.array([3, 0, 1]), ctx)).rb_owner[0].tolist() == [-1, 0, 1]


def test_a4_metric_weights_pf_equivalent():
    info = make_info(n_cells=3, n_ues=12, n_rb=8)
    ctx = make_context(info, seed=4)
    pf = registry.create("scheduler", "proportional_fair")
    pf.reset(info)
    ref = pf.allocate(ctx).rb_owner
    act = _action("metric_weights", info, u_max=8)
    m = Materializer()
    m.reset(info)
    decs = [act.to_scheduler(act.neutral(), ctx, view=cell_view(ctx.serving_cell, c, 8)) for c in range(3)]
    assert np.array_equal(m.allocate_decisions(ctx, decs).rb_owner, ref)


def test_a5_rule_choice_equals_rule():
    info = make_info(n_cells=3, n_ues=12, n_rb=8)
    ctx = make_context(info, seed=5)
    act = _action("rule_choice", info, u_max=8)
    k = act.labels.index("mlwdf")
    m = Materializer()
    m.reset(info)
    decs = [act.to_scheduler(k, ctx, view=cell_view(ctx.serving_cell, c, 8)) for c in range(3)]
    ref = registry.create("scheduler", "mlwdf")
    ref.reset(info)
    assert np.array_equal(m.allocate_decisions(ctx, decs).rb_owner, ref.allocate(ctx).rb_owner)


def test_a6_mask_excludes_ues_without_buffer_or_harq():
    info = make_info(n_cells=1, n_ues=4, n_rb=5)
    ctx = make_context(
        info,
        seed=2,
        buffer_bits=np.array([1e5, 0.0, 1e5, 1e5]),
        harq_free=np.array([True, True, False, True]),
        sinr_db_range=(5.0, 15.0),
    )
    act = _action("rb_discrete", info, u_max=6)
    m = act.mask(ctx)
    assert m.shape == (5, 7)
    assert m[:, 0].all() and m[:, 3].all()
    assert not m[:, 1].any() and not m[:, 2].any()  # no buffer / no free HARQ process
    assert not m[:, 4:6].any()  # padding
    assert m[:, 6].all()  # "empty" always allowed


def test_masks_valid_in_env_and_masked_actions_never_invalid():
    env = small_env(action="rb_discrete", episode_slots=30)
    _, info = env.reset(seed=4)
    rng = np.random.default_rng(0)
    for _ in range(30):
        mask = info["action_mask"]
        assert mask.dtype == bool and mask[:, -1].all()
        flat = env.action_masks()
        assert flat.shape == (int(np.sum(env.action_space.nvec)),)
        a = np.array([rng.choice(np.flatnonzero(row)) for row in mask])
        _, _, _, trunc, info = env.step(a)
        assert info["invalid_actions"] == 0
        if trunc:
            break


def test_softmax_share_quotas():
    info, ctx = _ctx(n_ues=3, n_rb=10)
    act = _action("scores", info, u_max=4, score_map="softmax_share", kappa=1.0)
    d = act.to_scheduler(np.array([1.0, 0.0, -1.0, 0.0]), ctx)
    counts = np.bincount(d.owner[d.owner >= 0], minlength=3)
    z = np.exp([1.0, 0.0, -1.0])
    q = z / z.sum() * 10
    assert counts.sum() == 10 and np.all(np.abs(counts - q) < 1.0)


# ----------------------------------------------------------------------------- observations
def test_observation_padding_and_normalization():
    """O2, O3: padding rows are 0; R̄ = 0 → 0; 1e8 B buffer → 1."""
    info = make_info(n_cells=1, n_ues=2, n_rb=4)
    ctx = make_context(info, seed=0, buffer_bits=np.array([8e8, 0.0]))
    ctx.avg_tput_bps = np.array([0.0, 1e6])
    ctx.qos = QosArrays.default(2)
    obs = registry.create("observation", "ue_features", {"u_max": 5})
    obs.reset(info)
    x = obs.observe(ctx, None)
    f = list(obs.features)
    assert x.shape == (5, len(f)) and x.dtype == np.float32
    assert np.all(x[2:] == 0)
    assert x[0, f.index("avg_tput")] == 0.0
    assert x[0, f.index("buffer")] == pytest.approx(1.0)
    assert x[:2, f.index("valid")].tolist() == [1.0, 1.0]
    assert np.all((x >= 0) & (x <= 1))


# ----------------------------------------------------------------------------- rewards / wrappers
def test_reward_vector_and_costs():
    env = VektorRanEnv("drl_small", episode_slots=5, warmup_slots=3, reward=ALL_TERMS)
    env.reset(seed=1)
    _, r, _, _, info = env.step(env.action_space.sample())
    assert info["reward_vec"].shape == (len(ALL_TERMS),)
    assert set(info["reward_terms"]) == set(ALL_TERMS)
    w = np.array(list(ALL_TERMS.values()))
    assert r == pytest.approx(float(w @ info["reward_vec"]))
    assert set(info["costs"]) == {"delay", "drop", "gbr"}
    assert 0.0 <= info["reward_terms"]["throughput"] <= 1.0


def test_reward_from_yaml_rl_section(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text(
        "extends: minimal\nrl:\n  action: rule_choice\n  reward: {throughput: 2.0}\n  episode_slots: 4\n"
        "  warmup_slots: 0\n",
        encoding="utf-8",
    )
    env = VektorRanEnv(str(p))
    assert isinstance(env.action_space, gym.spaces.Discrete)
    assert env.core.reward_names == ["throughput"]
    env = VektorRanEnv(str(p), action="scores")  # keyword arguments override the YAML
    assert isinstance(env.action_space, gym.spaces.Box)


class _CostEnv(gym.Env):
    observation_space = gym.spaces.Box(0, 1, (1,), dtype=np.float32)
    action_space = gym.spaces.Discrete(2)

    def __init__(self):
        self.c = 0.3
        self.t = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return np.zeros(1, np.float32), {}

    def step(self, a):
        self.t += 1
        return np.zeros(1, np.float32), 1.0, False, self.t >= 10, {"costs": {"delay": self.c}}


def test_lagrangian_wrapper_spec_example():
    """§6.1: c = 0.3, d = 0.1, η = 0.05 → λ_n = 0.01·n; then c = 0.05 → −0.0025 per episode, ≥ 0."""
    from vektorran.rl.wrappers import LagrangianWrapper

    env = LagrangianWrapper(_CostEnv(), {"delay": 0.1}, lr=0.05)
    for _ in range(4):
        env.reset()
        while not env.step(0)[3]:
            pass
    assert env.lambdas["delay"] == pytest.approx(0.04)
    env.unwrapped.c = 0.05
    lam = []
    for _ in range(20):
        env.reset()
        while True:
            _, _r, _, trunc, info = env.step(0)
            if trunc:
                break
        lam.append(info["lambda"]["delay"])
    assert lam[0] == pytest.approx(0.0375)
    assert min(lam) == 0.0 and all(x >= 0 for x in lam)


def test_scalarize_reward():
    from vektorran.rl.wrappers import ScalarizeReward

    env = ScalarizeReward(small_env(reward={"throughput": 1.0, "jain": 1.0}), {"jain": 1.0})
    env.reset(seed=0)
    _, r, _, _, info = env.step(env.action_space.sample())
    assert r == pytest.approx(info["reward_vec"][1])


# ----------------------------------------------------------------------------- vector envs / evaluation
def test_sync_vector_env():
    from vektorran.rl.env import make_env

    venv = make_env("minimal", n_envs=2, vectorization="sync", episode_slots=5, warmup_slots=0)
    obs, _ = venv.reset(seed=[1, 2])
    assert obs.shape[0] == 2
    for _ in range(6):
        obs, _r, _term, _trunc, _info = venv.step(venv.action_space.sample())
    venv.close()


@pytest.mark.slow
def test_async_vector_env_windows_spawn():
    from vektorran.rl.env import make_env

    venv = make_env("minimal", n_envs=2, vectorization="async", episode_slots=5, warmup_slots=0)
    obs, _ = venv.reset(seed=[1, 2])
    obs, r, *_ = venv.step(venv.action_space.sample())
    assert obs.shape[0] == 2 and r.shape == (2,)
    venv.close()


def test_evaluate_paired_table():
    from vektorran.rl import evaluate

    env = small_env(episode_slots=10)
    res = evaluate(lambda obs: np.zeros(env.action_space.shape, np.float32), env, seeds=[1, 2, 3], n_boot=200)
    md = res.to_markdown()
    assert "proportional_fair" in md and "round_robin" in md
    # the neutral policy is PF: paired differences are exactly 0
    rows = {(r["policy"], r["metric"]): r for r in res.summary()}
    assert rows[("function", "tput_mean_mbps")]["diff"] == 0.0
    assert res.inference_us["function"]


def test_benchmark_env_steps_per_second(capsys):
    """§12.6: report env steps/s on drl_small (1 agent cell, 21 cells simulated)."""
    env = VektorRanEnv("drl_small", episode_slots=10_000, warmup_slots=0)
    env.reset(seed=0)
    a = np.zeros(env.action_space.shape, np.float32)
    for _ in range(10):
        env.step(a)
    n = 100
    t0 = time.perf_counter()
    for _ in range(n):
        env.step(a)
    sps = n / (time.perf_counter() - t0)
    with capsys.disabled():
        print(f"\n[benchmark] drl_small env steps/s: {sps:.1f}")
    assert sps > 2.0
