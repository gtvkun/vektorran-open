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
    ("action", "cells", "extra"),
    [
        ("scores", [0], {}),
        ({"name": "scores", "params": {"score_shape": "ue_rb"}}, [0, 5], {}),
        ("la_offset", [0], {}),
        ("scores", "all", {}),
        ("scores", [0, 3], {"ue_slots": "persistent", "decision_period": 3}),
        ("metric_weights", [0], {"decision_period": 4}),
    ],
)
def test_neutral_action_reproduces_pf_bit_exact(action, cells, extra):
    """§12.5 / A3: scores=0 (pf_mult) ⇒ allocations identical to proportional_fair, slot by slot."""
    env = VektorRanEnv(
        "drl_small",
        action=action,
        agent_cells=cells,
        episode_slots=60,
        warmup_slots=5,
        default_scheduler="proportional_fair",
        **extra,
    )
    got = []
    env.core.sim.add_observer(lambda r: got.append((r.allocation.rb_owner.copy(), r.ue["served_bits"].copy())))
    env.reset(seed=11)
    zero = np.broadcast_to(env.core.action.neutral(), env.action_space.shape).astype(np.float32)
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


# ----------------------------------------------------------------------------- held actions / UE identity
def _force_handover(sim, slot, moves):
    """Schedule ``moves`` ({ue: new cell}) as a serving-cell change at the start of ``slot``."""

    def cb(s, _payload):
        new = np.array(s.ues.serving_cell, copy=True)
        for u, c in moves.items():
            new[u] = c
        s._set_serving(new)

    sim.events.schedule(slot, cb, payload=None)


def _spy_decisions(core):
    rec = []
    orig = core.action.to_scheduler

    def spy(action, ctx, *, view=None):
        d = orig(action, ctx, view=view)
        rec.append((ctx, view, d))
        return d

    core.action.to_scheduler = spy
    return rec


def _handover_setup(**kw):
    from vektorran.rl.core import SchedulingCore

    core = SchedulingCore(
        "drl_small",
        action="scores",
        agent_cells=[0],
        decision_period=4,
        episode_slots=40,
        warmup_slots=5,
        default_scheduler="proportional_fair",
        **kw,
    )
    core.reset(seed=3)
    v = core.views[0]
    m = v.members
    assert m.size >= 3, "scenario must give cell 0 at least 3 UEs"
    serv = np.asarray(core.ctx.serving_cell)
    cand = np.flatnonzero(serv == 1)
    later = cand[cand > m.max()]  # a newcomer after every UE of cell 0 / PT: um novo UE após todos os da célula 0
    z = int(later[0] if later.size else cand[0])
    return core, v, m, z


def test_held_action_follows_ue_identity_across_handover():
    """COR-05: a UE of lower index leaves cell 0 mid-period; the held action stays with its UE."""
    from vektorran.rl.actions import pf_rows

    core, v, m, z = _handover_setup()
    y, x = int(m[0]), int(m[-1])
    p = int(np.flatnonzero(v.ues == x)[0])
    a = np.zeros(core.u_max, dtype=np.float32)
    a[p], a[0] = 1.0, -1.0
    _force_handover(core.sim, core.sim.slot + 1, {y: 1, z: 0})
    rec = _spy_decisions(core)
    _, _, _, info = core.step([a])
    assert len(rec) == 4
    kappa = core.action.params.kappa
    for k, (ctx, view, d) in enumerate(rec):
        rows = {int(u): i for i, u in enumerate(d.ues)}
        pf = pf_rows(ctx, d.ues)
        assert view.ues[p] == x  # identity kept / PT: identidade mantida
        assert np.allclose(d.metric[rows[x]], pf[rows[x]] * np.exp(kappa))
        if k == 0:
            assert y in rows and z not in rows
            continue
        # the UE that left is dropped, the UE that entered gets PF (neutral)
        # PT: o UE que saiu é descartado, o que entrou recebe PF (neutro)
        assert y not in rows and not view.valid[0]
        assert z in rows and z in view.overflow
        assert np.array_equal(d.metric[rows[z]], pf[rows[z]])
        # without identity mapping the action row p would now hit another UE
        # PT: sem mapeamento por identidade a linha p da ação atingiria outro UE
        assert cell_view(ctx.serving_cell, 0, core.u_max).ues[p] != x
    # next decision: sorted slots (default), the newcomer is visible
    # PT: próxima decisão: posições ordenadas (padrão), o novo UE fica visível
    ids = info["ue_ids"][0]
    assert z in ids and y not in ids and np.array_equal(ids, core.views[0].ues)


def test_persistent_ue_slots_keep_positions():
    """DRL-02: with ue_slots='persistent' a UE keeps its slot; the newcomer takes the freed one."""
    core, v, m, z = _handover_setup(ue_slots="persistent")
    y = int(m[0])
    before = v.ues.copy()
    _force_handover(core.sim, core.sim.slot + 1, {y: 1, z: 0})
    _, _, _, info = core.step([np.zeros(core.u_max, dtype=np.float32)])
    after = info["ue_ids"][0]
    stay = (before >= 0) & (before != y)
    assert np.array_equal(after[stay], before[stay])
    assert after[0] == z  # lowest free slot / PT: menor posição livre


def test_cell_view_persistent_and_hold_view_unit():
    serv = np.array([0, 1, 0, 0, 1, 0])
    v0 = cell_view(serv, 0, 4)
    assert v0.ues.tolist() == [0, 2, 3, 5]
    serv2 = np.array([1, 0, 0, 0, 1, 0])  # UE 0 leaves, UE 1 enters / PT: UE 0 sai, UE 1 entra
    assert cell_view(serv2, 0, 4).ues.tolist() == [1, 2, 3, 5]
    vp = cell_view(serv2, 0, 4, prev=v0)
    assert vp.ues.tolist() == [1, 2, 3, 5] and vp.overflow.size == 0
    serv3 = np.array([1, 0, 1, 0, 0, 0])  # UE 2 leaves, UE 4 enters, cell full / PT: célula cheia
    vp3 = cell_view(serv3, 0, 4, prev=vp)
    assert vp3.ues.tolist() == [1, 4, 3, 5]
    from vektorran.rl.view import hold_view

    h = hold_view(v0, serv3)
    assert h.ues.tolist() == [-1, -1, 3, 5] and h.valid.tolist() == [False, False, True, True]
    assert sorted(h.overflow.tolist()) == [1, 4]


@pytest.mark.parametrize("mode", ["scores", "la_offset", "metric_weights", "hierarchical", "rb_discrete"])
def test_actions_follow_slot_order_not_global_order(mode):
    """DRL-02: per-UE action rows are applied by slot (view.ues), whatever the UE order."""
    from vektorran.rl.view import CellView, ordered_ues

    info = make_info(n_cells=1, n_ues=4, n_rb=6)
    ctx = make_context(info, seed=2, buffer_bits=np.full(4, 1e6), sinr_db_range=(5.0, 25.0))
    params = {"u_max": 5}
    if mode == "metric_weights":
        params["per_ue"] = True
    act = _action(mode, info, **params)
    ues = np.array([3, -1, 0, 2, -1])  # holes + permuted; UE 1 is overflow
    view = CellView(cell=0, ues=ues, valid=ues >= 0, overflow=np.array([1]))
    assert ordered_ues(view, ctx.serving_cell).tolist() == [3, 0, 2, 1]
    rng = np.random.default_rng(0)
    neutral = act.neutral()
    if mode == "rb_discrete":
        a = np.array([0, 2, 3, 0, 2, 3])  # slots 0/2/3 -> UEs 3/0/2
        d = act.to_scheduler(a, ctx, view=view)
        assert d.owner.tolist() == [3, 0, 2, 3, 0, 2]
        return
    if mode == "hierarchical":
        a = {"high": 0, "low": rng.uniform(-1, 1, 5).astype(np.float32)}
    else:
        a = rng.uniform(-1, 1, np.shape(neutral)).astype(np.float32)
    d = act.to_scheduler(a, ctx, view=view)
    # reference: same UEs in a compact view in the same slot order
    # PT: referência: os mesmos UEs numa visão compacta na mesma ordem de posições
    comp = CellView(
        cell=0, ues=np.array([3, 0, 2, -1, -1]), valid=np.array([1, 1, 1, 0, 0], bool), overflow=np.array([1])
    )
    if mode == "hierarchical":
        ac = {"high": 0, "low": np.array([a["low"][0], a["low"][2], a["low"][3], 0, 0], np.float32)}
    else:
        ac = np.array(neutral, copy=True)
        ac[:3] = np.asarray(a)[[0, 2, 3]]
    act2 = _action(mode, info, **params)
    d2 = act2.to_scheduler(ac, ctx, view=comp)
    assert d.ues.tolist() == d2.ues.tolist() == [3, 0, 2, 1]
    if d.metric is not None:
        assert np.array_equal(d.metric, d2.metric)
    if d.la_offset_db is not None:
        assert np.array_equal(d.la_offset_db, d2.la_offset_db)
        assert d.la_offset_db[3] == 0.0  # overflow UE: neutral / PT: UE excedente: neutro


def test_metric_weights_symmetric_box():
    """DRL-05: metric_weights acts in Box(-1, 1); a = neutral() gives the PF weights (1, -1, 0, ...)."""
    info = make_info(n_cells=1, n_ues=3, n_rb=4)
    act = _action("metric_weights", info, u_max=4)
    sp = act.space(info)
    assert np.all(sp.low == -1.0) and np.all(sp.high == 1.0)
    w = act.weights(act.neutral())
    assert w[0] == 1.0 and w[1] == -1.0 and not w[2:].any()
    legacy = _action("metric_weights", info, u_max=4, normalized=False)
    assert np.all(legacy.space(info).low == -2.0)
    assert np.array_equal(legacy.weights(legacy.neutral()), w)


# ----------------------------------------------------------------------------- TDD / episode semantics
TDD = {"uplink": {"duplex": {"name": "tdd", "params": {"pattern": "DDDSU", "special": "dl"}}}}


def test_tdd_skips_ul_slots_and_neutral_is_pf():
    """DRL-01: UL slots are simulated between decisions, never observed; neutral = PF bit-exact."""
    env = VektorRanEnv(
        "drl_small",
        overrides=TDD,
        observation={"name": "ue_features", "params": {"slot_type": True}},
        episode_slots=20,
        warmup_slots=3,
        default_scheduler="proportional_fair",
    )
    got = []
    env.core.sim.add_observer(lambda r: got.append((r.allocation.rb_owner.copy(), r.ue["served_bits"].copy())))
    obs, info = env.reset(seed=5)
    types, skipped = [info["slot_type"]], 0
    col = env.core.observation.features.index("slot_type")
    zero = np.zeros(env.action_space.shape, dtype=np.float32)
    while True:
        obs, _, _, trunc, info = env.step(zero)
        types.append(info["slot_type"])
        skipped += info["skipped_slots"]
        valid = obs[:, 0] > 0
        assert np.all(obs[valid, col] > 0)  # never a U slot / PT: nunca um slot U
        if trunc:
            break
    assert "U" not in types and skipped > 0 and info["t"] == 20
    sim = Simulator(
        "drl_small", seed=5, overrides={**TDD, "mac.scheduler": "proportional_fair", "results.record": False}
    )
    ref = []
    sim.add_observer(lambda r: ref.append((r.allocation.rb_owner.copy(), r.ue["served_bits"].copy())))
    sim.run(len(got))
    for (a, sa), (b, sb) in zip(got, ref, strict=True):
        assert np.array_equal(a, b)
        assert np.array_equal(sa, sb)


def test_tdd_without_skip_reports_slot_type():
    env = VektorRanEnv("drl_small", overrides=TDD, skip_non_dl=False, episode_slots=10, warmup_slots=0)
    _, info = env.reset(seed=1)
    types = [info["slot_type"]]
    for _ in range(9):
        types.append(env.step(env.action_space.sample())[4]["slot_type"])
    assert "U" in types


def test_reward_aggregation_and_warmup_policy():
    """DRL-03: reward_aggregation='mean' divides the summed reward by decision_period; warm-up with a policy."""
    kw = {"episode_slots": 8, "warmup_slots": 4, "decision_period": 4, "reward": {"throughput": 1.0}}
    a = VektorRanEnv("drl_small", **kw)
    b = VektorRanEnv("drl_small", reward_aggregation="mean", **kw)
    zero = np.zeros(a.action_space.shape, dtype=np.float32)
    a.reset(seed=2)
    b.reset(seed=2)
    ra, rb = a.step(zero)[1], b.step(zero)[1]
    assert rb == pytest.approx(ra / 4)
    calls = []

    def policy(obs, info):
        calls.append(info["t"])
        return [np.zeros(a.core.u_max, dtype=np.float32)]

    _, info = a.reset(seed=2, options={"warmup_policy": policy})
    assert len(calls) == 1 and info["t"] == 0  # 4 warm-up slots = 1 decision / PT: 1 decisão
    assert a.core.stats["slots"] == 0
    with pytest.raises(ValueError, match="warmup_policy"):
        VektorRanEnv("drl_small", warmup_policy="bogus", **kw)


def test_pf_modulation_action_follows_slot_order():
    """extend.PfModulationAction: rows are taken by slot (view.valid), holes and permutations allowed."""
    from vektorran.rl.extend import PfModulationAction
    from vektorran.rl.view import CellView

    class Mod(PfModulationAction):
        def modulate(self, a, pf, ctx, view):
            return pf * np.exp(2.0 * a)[:, None]

    info = make_info(n_cells=1, n_ues=4, n_rb=6)
    ctx = make_context(info, seed=2, buffer_bits=np.full(4, 1e6), sinr_db_range=(5.0, 25.0))
    act = Mod({"u_max": 5})
    act.reset(info)
    a = np.array([0.5, 0.9, -0.3, 0.7, -0.8], dtype=np.float32)
    ues = np.array([3, -1, 0, 2, -1])
    holes = CellView(cell=0, ues=ues, valid=ues >= 0, overflow=np.array([1]))
    comp = CellView(
        cell=0, ues=np.array([3, 0, 2, -1, -1]), valid=np.array([1, 1, 1, 0, 0], bool), overflow=np.array([1])
    )
    d = act.to_scheduler(a, ctx, view=holes)
    d2 = act.to_scheduler(np.array([0.5, -0.3, 0.7, 0.0, 0.0], np.float32), ctx, view=comp)
    assert d.ues.tolist() == d2.ues.tolist() == [3, 0, 2, 1]
    assert np.array_equal(d.metric, d2.metric)


def test_onnx_scheduler_persistent_slots_match_training(tmp_path):
    """scheduler/onnx with ue_slots='persistent' keeps the previous view: same allocations as the env."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    torch = pytest.importorskip("torch")
    from vektorran.rl.export import to_onnx

    fb = {"traffic": {"name": "full_buffer"}}  # busy cell from slot 0 / PT: célula ocupada desde o slot 0
    kw = {"episode_slots": 30, "warmup_slots": 0, "default_scheduler": "proportional_fair", "overrides": fb}
    env = VektorRanEnv("drl_small", ue_slots="persistent", **kw)
    n_in = int(np.prod(env.observation_space.shape))
    torch.manual_seed(1)
    lin = torch.nn.Linear(n_in, env.core.u_max)
    torch.nn.init.normal_(lin.weight, std=3.0)  # saturated scores: the slot order matters
    # PT: pontuações saturadas: a ordem das posições importa
    actor = torch.nn.Sequential(torch.nn.Flatten(), lin, torch.nn.Tanh()).eval()
    to_onnx(actor, env, tmp_path / "actor.onnx")

    obs, _ = env.reset(seed=4)
    serv = np.asarray(env.core.ctx.serving_cell)
    m = np.flatnonzero(serv == 0)
    later = np.flatnonzero((serv == 1) & (np.arange(serv.size) > m.max()))
    moves = {int(m[0]): 1, **({int(later[0]): 0} if later.size else {})}
    _force_handover(env.core.sim, 5, moves)
    got = []
    env.core.sim.add_observer(lambda r: got.append(r.allocation.rb_owner[0].copy()))
    while True:
        with torch.no_grad():
            a = actor(torch.as_tensor(obs[None])).numpy()[0]
        obs, _, _, trunc, _ = env.step(a)
        if trunc:
            break

    def run(ue_slots):
        p = {"model_path": str(tmp_path / "actor.onnx"), "cells": [0], "ue_slots": ue_slots}
        sim = Simulator(
            "drl_small",
            seed=4,
            overrides={**fb, "mac.scheduler": {"name": "onnx", "params": p}, "results.record": False},
        )
        _force_handover(sim, 5, moves)
        ref = []
        sim.add_observer(lambda r: ref.append(r.allocation.rb_owner[0].copy()))
        sim.run(30)
        return ref

    ref = run("persistent")
    assert len(got) == len(ref) == 30
    assert all(np.array_equal(x, y) for x, y in zip(got, ref, strict=True))
    # the sorted assignment sees another slot order after the handover: decisions differ
    # PT: a atribuição ordenada vê outra ordem de posições após o handover: as decisões diferem
    alt = run("sorted")
    assert all(np.array_equal(x, y) for x, y in zip(got[:5], alt[:5], strict=True))
    assert any(not np.array_equal(x, y) for x, y in zip(got[5:], alt[5:], strict=True))
    with pytest.raises(ValueError, match="ue_slots"):
        run("bogus")
