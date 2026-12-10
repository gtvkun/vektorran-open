"""PettingZoo env, ONNX export/scheduler and offline datasets (docs/specs/rl.md §3, §9, §10)."""

from __future__ import annotations

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

from vektorran.core.engine import Simulator  # noqa: E402
from vektorran.rl.env import VektorRanEnv  # noqa: E402


# ----------------------------------------------------------------------------- PettingZoo
def test_parallel_api():
    pytest.importorskip("pettingzoo")
    from pettingzoo.test import parallel_api_test

    from vektorran.rl.parallel import VektorRanParallelEnv

    env = VektorRanParallelEnv("minimal", agent_cells=[0, 1, 2], episode_slots=30, warmup_slots=0)
    parallel_api_test(env, num_cycles=100)


@pytest.mark.parametrize("scope", ["local", "global", "mixed"])
def test_parallel_reward_scope_and_neighbors(scope):
    pytest.importorskip("pettingzoo")
    from vektorran.rl.parallel import VektorRanParallelEnv

    env = VektorRanParallelEnv(
        "minimal",
        agent_cells=[0, 1, 2, 3],
        episode_slots=5,
        warmup_slots=0,
        reward_scope=scope,
        neighbor_obs=2,
        reward={"throughput": 1.0},
    )
    obs, _ = env.reset(seed=3)
    assert obs["cell_0"]["neighbors"].shape == (2, env.core.info.n_rb + 1)
    acts = {a: env.action_space(a).sample() for a in env.agents}
    _, rew, _, _, infos = env.step(acts)
    local = np.array([infos[a]["reward_vec"][0] for a in env.possible_agents])
    r = np.array([rew[a] for a in env.possible_agents])
    expect = {"local": local, "global": np.full(4, local.mean()), "mixed": 0.5 * local + 0.5 * local.mean()}[scope]
    np.testing.assert_allclose(r, expect, rtol=1e-6)  # reward_vec is float32


# ----------------------------------------------------------------------------- ONNX
def _onnx_deps():
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")


def test_onnx_roundtrip_torch_module_and_scheduler(tmp_path):
    """Export a torch actor, run it as `scheduler/onnx` without torch: same allocations as the env
    driven by the torch policy."""
    _onnx_deps()
    import torch

    from vektorran.rl.export import to_onnx

    env = VektorRanEnv("drl_small", episode_slots=40, warmup_slots=0, default_scheduler="proportional_fair")
    n_in = int(np.prod(env.observation_space.shape))
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Flatten(), torch.nn.Linear(n_in, 32), torch.nn.Tanh(), torch.nn.Linear(32, env.core.u_max)
    )
    actor = torch.nn.Sequential(net, torch.nn.Tanh()).eval()
    out = to_onnx(actor, env, tmp_path / "actor.onnx")
    assert out["max_abs_err"] <= 1e-5

    got = []
    env.core.sim.add_observer(lambda r: got.append(r.allocation.rb_owner.copy()))
    obs, _ = env.reset(seed=3)
    while True:
        with torch.no_grad():
            a = actor(torch.as_tensor(obs[None])).numpy()[0]
        obs, _, _, trunc, _ = env.step(a)
        if trunc:
            break
    sched = {"name": "onnx", "params": {"model_path": str(tmp_path / "actor.onnx"), "cells": [0]}}
    sim = Simulator("drl_small", seed=3, overrides={"mac.scheduler": sched, "results.record": False})
    ref = []
    sim.add_observer(lambda r: ref.append(r.allocation.rb_owner.copy()))
    sim.run(40)
    # float32 network: ONNX Runtime and torch agree to ~1e-7; decisions are identical
    assert len(got) == len(ref) == 40
    same = np.mean([np.array_equal(a[0], b[0]) for a, b in zip(got, ref, strict=True)])
    assert same == 1.0
    stats = sim.scheduler.inference_stats()
    assert stats["n"] == 40 and stats["p99_us"] > 0 and stats["budget_us"] == pytest.approx(100.0)


def test_onnx_export_sb3_td3_and_ppo(tmp_path):
    _onnx_deps()
    sb3 = pytest.importorskip("stable_baselines3")
    from vektorran.rl.export import to_onnx

    env = VektorRanEnv("minimal", episode_slots=10, warmup_slots=0)
    td3 = sb3.TD3("MlpPolicy", env, learning_starts=10, verbose=0, seed=0)
    assert to_onnx(td3, env, tmp_path / "td3.onnx")["max_abs_err"] <= 1e-5
    env_d = VektorRanEnv("minimal", episode_slots=10, warmup_slots=0, action="rule_choice")
    ppo = sb3.PPO("MlpPolicy", env_d, n_steps=16, batch_size=16, verbose=0, seed=0)
    assert to_onnx(ppo, env_d, tmp_path / "ppo.onnx")["max_abs_err"] == 0.0


def test_onnx_scheduler_without_model_is_pf():
    pytest.importorskip("onnxruntime")
    a = Simulator("minimal", seed=2, overrides={"mac.scheduler": "onnx", "results.record": False})
    b = Simulator("minimal", seed=2, overrides={"results.record": False})
    ra, rb = [], []
    a.add_observer(lambda r: ra.append(r.allocation.rb_owner.copy()))
    b.add_observer(lambda r: rb.append(r.allocation.rb_owner.copy()))
    a.run(10)
    b.run(10)
    assert all(np.array_equal(x, y) for x, y in zip(ra, rb, strict=True))


# ----------------------------------------------------------------------------- datasets
def test_dataset_roundtrip_and_replay(tmp_path):
    """Record PF as behaviour policy in rb_discrete mode; replaying the recorded (equivalent)
    actions reproduces the rewards and allocations exactly."""
    from vektorran.rl.dataset import load_dataset, record_dataset

    env = VektorRanEnv("drl_small", action="rb_discrete", episode_slots=25, warmup_slots=5, reward="throughput")
    path = record_dataset(env, "proportional_fair", 2, tmp_path / "pf", seeds=[7, 8])
    ds = load_dataset(path)
    assert ds.meta["dataset_id"] == "vektorran/drl_small/proportional_fair-v0"
    assert ds.episode_lengths.tolist() == [25, 25]
    assert ds.arrays["observations"].shape[0] == 52 and ds.arrays["actions"].shape == (50, env.core.info.n_rb)
    assert ds.arrays["action_is_equivalent"].all()
    tr = ds.transitions()
    assert tr["obs"].shape == tr["next_obs"].shape and tr["timeouts"].sum() == 2
    for ep, seed in zip(ds.episodes(), [7, 8], strict=True):
        obs, _ = env.reset(seed=seed)
        np.testing.assert_array_equal(obs, ep["observations"][0])
        for t in range(25):
            obs, r, _, _, info = env.step(ep["actions"][t])
            assert r == pytest.approx(float(ep["rewards"][t]), rel=1e-6, abs=1e-12)
            np.testing.assert_array_equal(info["rb_owner"], ep["rb_owner"][t])
            np.testing.assert_array_equal(obs, ep["observations"][t + 1])


@pytest.mark.parametrize("behavior", ["random_valid", "pf_eps", "round_robin"])
def test_dataset_behaviors(tmp_path, behavior):
    from vektorran.rl.dataset import load_dataset, record_dataset

    env = VektorRanEnv("minimal", action="rb_discrete", episode_slots=6, warmup_slots=0)
    ds = load_dataset(record_dataset(env, behavior, 1, tmp_path / behavior, seeds=[1]))
    assert ds.arrays["rewards"].shape == (6,)
    assert ds.arrays["action_mask"].shape == (6, env.core.info.n_rb, env.core.u_max + 1)
    if behavior == "random_valid":
        a, m = ds.arrays["actions"], ds.arrays["action_mask"]
        assert np.take_along_axis(m, a[..., None], axis=2).all()


def test_dataset_dict_observation(tmp_path):
    from vektorran.rl.dataset import load_dataset, record_dataset

    env = VektorRanEnv("minimal", observation="graph", episode_slots=4, warmup_slots=0)
    ds = load_dataset(record_dataset(env, "proportional_fair", 1, tmp_path / "g", seeds=[0]))
    assert ds.arrays["observations/x_ue"].shape[0] == 5
    ep = next(ds.episodes())
    assert ep["observations/edge_index_ue_rb"].shape[0] == 5


def test_sb3_save_load_roundtrip(tmp_path):
    """SB3 checkpoints reload with recent torch (zip members are read into memory)."""
    pytest.importorskip("stable_baselines3")
    from vektorran.rl.sb3 import infer_algo, load_model, make_model

    env = VektorRanEnv("drl_fullbuffer", episode_slots=5, warmup_slots=1)
    model = make_model("td3", env, learning_starts=1)
    model.learn(4)
    model.save(tmp_path / "td3_test")
    assert infer_algo(tmp_path / "td3_test.zip") == "td3"
    loaded = load_model(tmp_path / "td3_test.zip")
    obs, _ = env.reset(seed=0)
    np.testing.assert_allclose(
        loaded.predict(obs, deterministic=True)[0], model.predict(obs, deterministic=True)[0], atol=1e-6
    )


def test_cli_rl_commands(tmp_path):
    pytest.importorskip("stable_baselines3")
    from typer.testing import CliRunner

    from vektorran.cli.main import app

    runner = CliRunner()
    env = ["--env", "episode_slots=5", "--env", "warmup_slots=1"]
    res = runner.invoke(
        app, ["rl", "train", "--algo", "td3", "--steps", "6", "--eval-seeds", "1", "--baselines", "pf",
              "--no-onnx", "--out", str(tmp_path / "m"), *env],
    )  # fmt: skip
    assert res.exit_code == 0, res.output + str(res.exception)
    assert (tmp_path / "m" / "td3.zip").is_file() and (tmp_path / "m" / "results.md").is_file()
    res = runner.invoke(
        app, ["rl", "evaluate", "--model", str(tmp_path / "m" / "td3.zip"), "--seeds", "1", "--baselines", "rr", *env]
    )
    assert res.exit_code == 0, res.output + str(res.exception)
    assert "TD3" in res.output and "round_robin" in res.output
    res = runner.invoke(
        app, ["rl", "record-dataset", "--out", str(tmp_path / "d.npz"), "--behavior", "rr", "--episodes", "1", *env]
    )
    assert res.exit_code == 0, res.output + str(res.exception)
    assert (tmp_path / "d.npz").is_file()
    assert runner.invoke(app, ["rl", "train", "--algo", "dqnn", *env]).exit_code == 2
