"""RL throughput and DRL tooling (WP10): post-warm-up snapshots, joint DL+UL action,
observation/reward normalizers, SB3 checkpoint loading without monkeypatch, MARL infos.

PT-BR: Vazão do RL e ferramentas de DRL (WP10): snapshots pós-aquecimento, ação conjunta DL+UL,
normalizadores de observação/recompensa, carga de checkpoint SB3 sem monkeypatch, infos do MARL.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from vektorran import Simulator
from vektorran.rl.env import VektorRanEnv
from vektorran.rl.wrappers import (
    FlattenDictAction,
    LagrangianWrapper,
    RunningMeanStd,
    RunningObsNorm,
    RunningRewardScale,
    SeedCycle,
    padding_mask,
)

TDD = {"uplink": {"duplex": {"name": "tdd", "params": {"pattern": "DDDSU", "special": "dl"}}}}


def _rollout(env, seed, n=12):
    """Observations, rewards, infos, allocations and metrics of one episode with fixed random actions.

    PT-BR: Observações, recompensas, infos, alocações e métricas de um episódio com ações aleatórias fixas.
    """
    rec = []

    def obs_fn(r):
        rec.append((r.allocation.rb_owner.copy(), r.ue["served_bits"].copy()))

    env.core.sim.add_observer(obs_fn)
    obs, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    out = {"obs": [np.asarray(obs).copy()], "rew": [], "ids": [np.asarray(info["ue_ids"]).copy()]}
    for _ in range(n):
        a = rng.uniform(-1, 1, env.action_space.shape).astype(np.float32)
        obs, r, _, trunc, info = env.step(a)
        out["obs"].append(np.asarray(obs).copy())
        out["rew"].append(float(r))
        out["ids"].append(np.asarray(info["ue_ids"]).copy())
        if trunc:
            break
    env.core.sim.remove_observer(obs_fn)
    out["alloc"] = rec[-len(out["rew"]) :]
    out["metrics"] = env.episode_metrics()
    return out


def _same(a, b):
    assert len(a["obs"]) == len(b["obs"])
    for x, y in zip(a["obs"], b["obs"], strict=True):
        assert np.array_equal(x, y)
    for x, y in zip(a["ids"], b["ids"], strict=True):
        assert np.array_equal(x, y)
    assert a["rew"] == b["rew"]
    for (o1, s1), (o2, s2) in zip(a["alloc"], b["alloc"], strict=True):
        assert np.array_equal(o1, o2) and np.array_equal(s1, s2)
    assert a["metrics"].keys() == b["metrics"].keys()
    for k in a["metrics"]:
        assert np.array_equal(a["metrics"][k], b["metrics"][k], equal_nan=True), k


# ============================================================================ snapshots (PERF-04)
@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"overrides": TDD, "observation": {"name": "ue_features", "params": {"slot_type": True}}},
        {"warmup_policy": "neutral", "decision_period": 2},
    ],
    ids=["fdd", "tdd", "neutral_warmup"],
)
def test_snapshot_reset_equals_cold_reset(kw):
    """A reset restored from a post-warm-up snapshot gives exactly the episode of a cold reset.

    PT-BR: Um reset restaurado de um snapshot pós-aquecimento dá exatamente o episódio de um reset a frio.
    """
    base = {"episode_slots": 12, "warmup_slots": 6, **kw}
    cold = VektorRanEnv("drl_small", **base)
    ref = {s: _rollout(cold, s) for s in (3, 4)}
    env = VektorRanEnv("drl_small", reset_cache=2, **base)
    for s in (3, 4, 3, 4):
        _same(_rollout(env, s), ref[s])
    assert env.core.cache_info() == {"hits": 2, "misses": 2, "size": 2, "maxsize": 2}


def test_snapshot_cache_lru_and_options():
    env = VektorRanEnv("drl_small", reset_cache=1, episode_slots=4, warmup_slots=3)
    for s in (1, 2, 1):
        env.reset(seed=s)
    assert env.core.cache_info()["hits"] == 0 and env.core.cache_info()["size"] == 1  # 1 was evicted
    env.reset(seed=1)
    assert env.core.cache_info()["hits"] == 1
    # a callable warm-up policy is never cached; changing the scenario drops the snapshots
    # PT: uma política de aquecimento chamável nunca entra no cache; mudar o cenário descarta os snapshots
    env.reset(seed=1, options={"warmup_policy": lambda obs, info: [env.core.neutral()]})
    assert env.core.cache_info()["hits"] == 1
    env.reset(seed=1, options={"scenario_overrides": {"traffic": {"name": "full_buffer"}}})
    assert env.core.cache_info()["size"] == 1
    env.core.clear_cache()
    assert env.core.cache_info()["size"] == 0
    with pytest.raises(ValueError, match="reset_cache"):
        VektorRanEnv("drl_small", reset_cache=-1)


def test_snapshot_keeps_external_observers_and_neutral_is_pf():
    """Observers stay attached across restored resets, and the neutral action is still PF bit-exact.

    PT-BR: Observadores continuam ligados nos resets restaurados, e a ação neutra continua sendo o PF bit a bit.
    """
    env = VektorRanEnv(
        "drl_small", reset_cache=1, episode_slots=8, warmup_slots=5, default_scheduler="proportional_fair"
    )
    got = []
    env.core.sim.add_observer(lambda r: got.append((r.allocation.rb_owner.copy(), r.ue["served_bits"].copy())))
    env.reset(seed=9)
    env.reset(seed=9)  # restored / PT: restaurado
    assert env.core.cache_info()["hits"] == 1
    got.clear()  # the observer does not see the warm-up of a restored episode / PT: não vê o aquecimento restaurado
    zero = np.zeros(env.action_space.shape, dtype=np.float32)
    while not env.step(zero)[3]:
        pass
    sim = Simulator("drl_small", seed=9, overrides={"mac.scheduler": "proportional_fair", "results.record": False})
    ref = []
    sim.add_observer(lambda r: ref.append((r.allocation.rb_owner.copy(), r.ue["served_bits"].copy())))
    sim.run(13)
    assert len(got) == 8
    for (a, sa), (b, sb) in zip(got, ref[5:], strict=True):
        assert np.array_equal(a, b) and np.array_equal(sa, sb)


def test_seed_cycle_wrapper():
    env = SeedCycle(VektorRanEnv("drl_small", episode_slots=2, warmup_slots=1), [7, 8], start=1)
    assert env.reset(seed=123)[1]["seed"] == 8
    assert env.reset()[1]["seed"] == 7 and env.k == 3


# ============================================================================ joint DL+UL action (DRL-01)
def _record_both(lst):
    def fn(r):
        u = r.extra["ul_report"]
        lst.append((r.allocation.rb_owner.copy(), r.ue["served_bits"].copy(), u.allocation.rb_owner.copy(),
                    u.ue["served_bits"].copy()))  # fmt: skip

    return fn


@pytest.mark.parametrize("extra", [{}, TDD], ids=["fdd", "tdd"])
def test_joint_ul_neutral_reproduces_pf_bit_exact(extra):
    ov = {"link": "both", **extra}
    env = VektorRanEnv("drl_small", overrides=ov, joint_ul=True, agent_cells="all", episode_slots=15,
                       warmup_slots=3, default_scheduler="proportional_fair")  # fmt: skip
    assert set(env.action_space.spaces) == {"dl", "ul"} and set(env.observation_space.spaces) == {"dl", "ul"}
    got = []
    env.core.sim.add_observer(_record_both(got))
    obs, info = env.reset(seed=7)
    assert env.observation_space.contains(obs) and "ul_active" in info and "ul_action_mask" in info
    n = env.core.neutral()
    neutral = {k: np.stack([np.asarray(n[k], dtype=np.float32)] * env.core.n_agents) for k in ("dl", "ul")}
    flags = []
    while True:
        obs, _, _, trunc, info = env.step(neutral)
        flags.append((info["dl_active"], info["ul_active"]))
        assert np.isfinite(info["reward_dl"]) and np.isfinite(info["reward_ul"])
        if trunc:
            break
    if extra:  # TDD: decisions on D/S and U slots, never both directions in the same slot
        # PT: TDD: decisões em slots D/S e U, nunca as duas direções no mesmo slot
        assert any(not d for d, _ in flags) and any(not u for _, u in flags)
    pf = {**ov, "mac.scheduler": "proportional_fair", "results.record": False}
    sim = Simulator("drl_small", seed=7, overrides=pf)
    ref = []
    sim.add_observer(_record_both(ref))
    sim.run(len(got))
    for a, b in zip(got, ref, strict=True):
        for x, y in zip(a, b, strict=True):
            assert np.array_equal(x, y)
    if not extra:  # FDD: the UL carries traffic within the short episode / PT: FDD: o UL tem tráfego no episódio curto
        assert sum(float(g[3].sum()) for g in got) > 0, "the UL must carry traffic"
        assert env.episode_metrics()["ul_cell_tput_mbps"] > 0


def test_joint_ul_actions_change_ul_and_flatten_wrapper():
    env = VektorRanEnv("drl_small", overrides={"link": "both"}, joint_ul=True, agent_cells="all", episode_slots=10,
                       warmup_slots=30, ul_action="rb_discrete")  # fmt: skip
    assert env.action_space["ul"].__class__.__name__ == "MultiDiscrete"
    owners = []
    for fill in ("empty", "first"):
        env.reset(seed=2)
        rec = []
        env.core.sim.add_observer(_record_both(rec))
        for _ in range(8):
            a = env.action_space.sample()
            a["dl"] = np.zeros_like(a["dl"])
            # u_max = leave every UL RB empty; 0 = first UE slot (PF fallback when invalid)
            # PT: u_max = deixa todo RB de UL vazio; 0 = primeira posição de UE (PF como alternativa se inválida)
            a["ul"] = np.full_like(a["ul"], env.core.u_max if fill == "empty" else 0)
            env.step(a)
        owners.append(np.stack([r[2] for r in rec]))
        env.core.sim.remove_observer(env.core.sim._observers[-1])
    assert (owners[1] >= 0).any(), "the UL must be scheduled"
    assert not np.array_equal(owners[0], owners[1]), "UL actions must change the UL allocation"
    box = VektorRanEnv("drl_small", overrides={"link": "both"}, joint_ul=True, episode_slots=2, warmup_slots=1)
    flat = FlattenDictAction(box)
    n_dl = int(np.prod(box.action_space["dl"].shape))
    assert flat.action_space.shape == (n_dl + int(np.prod(box.action_space["ul"].shape)),)
    split = flat.action(np.arange(flat.action_space.shape[0], dtype=np.float32))
    assert split["dl"][0] == 0 and split["ul"][0] == n_dl
    flat.reset(seed=1)
    flat.step(np.zeros(flat.action_space.shape, dtype=np.float32))
    with pytest.raises(TypeError):
        FlattenDictAction(VektorRanEnv("drl_small", episode_slots=2, warmup_slots=1))
    with pytest.raises(ValueError, match="joint_ul"):
        VektorRanEnv("drl_small", joint_ul=True)
    with pytest.raises(ValueError, match="dict"):
        box.reset(seed=1)
        box.step(np.zeros(3))


# ============================================================================ normalizers (DRL-06)
def test_running_mean_std_matches_numpy_with_mask():
    rng = np.random.default_rng(0)
    x = rng.normal(2.0, 3.0, (200, 5))
    m = rng.random((200, 5)) < 0.7
    rms = RunningMeanStd((5,))
    for i in range(0, 200, 7):  # uneven batches / PT: lotes desiguais
        rms.update(x[i : i + 7], m[i : i + 7])
    for j in range(5):
        assert rms.count[j] == m[:, j].sum()
        assert np.isclose(rms.mean[j], x[m[:, j], j].mean())
        assert np.isclose(rms.var[j], x[m[:, j], j].var())
    single = RunningMeanStd((5,))
    for row in x:
        single.update(row)
    assert np.allclose(single.mean, x.mean(axis=0)) and np.allclose(single.var, x.var(axis=0))


def test_padding_mask_layouts():
    ids = np.array([3, 5, -1])
    assert padding_mask(ids, (3, 2)).tolist() == [[True, True], [True, True], [False, False]]
    assert padding_mask(ids, (6,)).tolist() == [True, True, True, True, False, False]
    assert padding_mask(np.stack([ids, ids]), (2, 6)).shape == (2, 6)
    assert padding_mask(ids, (7,)) is None and padding_mask(None, (3,)) is None


def test_running_obs_norm_padding_save_and_load_policy(tmp_path):
    from vektorran.rl.sb3 import NormalizedPolicy

    env = RunningObsNorm(VektorRanEnv("drl_small", episode_slots=10, warmup_slots=2))
    obs, info = env.reset(seed=1)
    for _ in range(10):
        obs, *_rest, info = env.step(env.action_space.sample())
    assert env.observation_space.contains(obs)
    rms = env.rms[None]
    pad = padding_mask(info["ue_ids"], rms.mean.shape)
    assert pad is not None and rms.count.max() == 11
    assert (rms.count[~pad] <= rms.count.max()).all() and np.isfinite(rms.var).all()
    raw = env.unwrapped.core.observe()[0]
    path = env.save(tmp_path / "x_obs_norm.npz")
    pol = NormalizedPolicy(None, **{k: np.load(path)[k] for k in ("mean", "var")}, clip=env.clip, eps=env.eps)
    assert np.allclose(pol.normalize(raw), env.normalize(raw, info["ue_ids"]))
    other = RunningObsNorm(VektorRanEnv("drl_small", episode_slots=10, warmup_slots=2), training=False)
    other.load(path)
    assert np.allclose(other.rms[None].mean, rms.mean) and np.allclose(other.rms[None].var, rms.var)
    with pytest.raises(TypeError):
        RunningObsNorm(VektorRanEnv("drl_small", observation="graph"))


def test_running_obs_norm_dict_and_reward_scale():
    env = VektorRanEnv("drl_small", overrides={"link": "both"}, joint_ul=True, episode_slots=5, warmup_slots=2)
    wrapped = RunningRewardScale(RunningObsNorm(env), gamma=0.0)
    obs, _ = wrapped.reset(seed=3)
    assert set(obs) == {"dl", "ul"}
    rewards = []
    for _ in range(5):
        obs, r, _, _, info = wrapped.step(env.action_space.sample())
        rewards.append(info["reward_raw"])
    raw = np.array(rewards)
    assert np.isclose(r, np.clip(raw[-1] / np.sqrt(raw.var() + 1e-8), -10, 10), rtol=1e-6)


def test_lagrangian_episode_statistics():
    env = LagrangianWrapper(
        VektorRanEnv("drl_small", overrides=TDD, episode_slots=6, warmup_slots=2), thresholds={"delay": 0.1}
    )
    env.reset(seed=1)
    while True:
        _, _, _, trunc, info = env.step(env.action_space.sample())
        if trunc:
            break
    assert set(info["episode_costs"]) == {"delay"} and info["skipped_slots_total"] > 0


# ============================================================================ SB3 / MARL (ARQ-07)
def test_load_model_without_global_patch(tmp_path):
    pytest.importorskip("stable_baselines3")
    import torch

    from vektorran.rl import sb3 as rl_sb3

    env = VektorRanEnv("drl_small", episode_slots=4, warmup_slots=2)
    model = rl_sb3.make_model("td3", env, net_arch=(8,))
    model.save(tmp_path / "td3_x")
    load = torch.load
    back = rl_sb3.load_model(tmp_path / "td3_x.zip")
    assert torch.load is load, "torch.load must not be patched"
    assert not hasattr(rl_sb3, "_in_memory_torch_load")
    obs, _ = env.reset(seed=0)
    assert np.allclose(back.predict(obs, deterministic=True)[0], model.predict(obs, deterministic=True)[0])


def test_parallel_vec_env_infos_and_masks():
    pytest.importorskip("stable_baselines3")
    pytest.importorskip("pettingzoo")
    from vektorran.rl.marl import ParallelVecEnv
    from vektorran.rl.parallel import VektorRanParallelEnv

    penv = VektorRanParallelEnv("drl_small", action="rb_discrete", agent_cells=[0, 1], overrides=TDD,
                                episode_slots=4, warmup_slots=2)  # fmt: skip
    venv = ParallelVecEnv(penv, seeds=range(5))
    venv.reset()
    assert len(venv.reset_infos) == 2 and "ue_ids" in venv.reset_infos[0]
    masks = venv.env_method("action_masks")
    assert len(masks) == 2 and masks[0].dtype == bool and masks[0].any()
    for _ in range(4):
        acts = np.stack([venv.action_space.sample() for _ in range(2)])
        _, _, done, infos = venv.step(acts)
    assert done.all() and "skipped" in infos[0]["episode"] and infos[0]["episode"]["skipped"] > 0
    assert "slot_type" in infos[0] and "ue_ids" in infos[0]
