"""DRL benchmark suite: bench scenarios, relative observations, episode QoS metrics, parameter
sharing VecEnv and the normalized-policy loader (docs/benchmark_drl.md)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from vektorran.core import registry
from vektorran.core.config import load_scenario
from vektorran.core.engine import Simulator
from vektorran.core.interfaces import QosArrays
from vektorran.rl.bench import BENCHMARKS, BENCHMARKS_V2, load_benchmark, shared_policy
from vektorran.rl.env import VektorRanEnv
from vektorran.rl.observations import REL_FEATURES, UE_FEATURES
from vektorran.testing.fixtures import make_context, make_info

SHORT = {"episode_slots": 12, "warmup_slots": 4}


@pytest.mark.parametrize("name", BENCHMARKS)
def test_bench_scenarios_load_with_disjoint_seeds(name):
    cfg = load_scenario(name)  # bare name resolves to catalog/bench/
    assert cfg.name == name
    spec = load_benchmark(name)
    assert spec.version == 1
    assert len(spec.eval_seeds) == 20 and spec.eval_seeds[0] == 1000
    assert not set(spec.train_seeds) & set(spec.eval_seeds)
    assert not set(spec.val_seeds) & set(spec.eval_seeds)
    assert "proportional_fair" in spec.baselines and spec.primary_metric in spec.metrics
    assert len(spec.config_hash) == 12


@pytest.mark.parametrize("name", BENCHMARKS_V2)
def test_bench_v2_scenarios(name):
    """v2: version 2, κ = 0.5, same seeds as v1, explicit reward terms (no inherited extras),
    standard CSI delay (component default) and handover times."""
    spec = load_benchmark(name)
    assert spec.version == 2 and spec.eval_seeds == load_benchmark(name[:-3]).eval_seeds
    cfg = load_scenario(name)
    assert cfg.rl["action"]["params"]["kappa"] == 0.5
    w = {k: v for k, v in cfg.rl["reward"].items() if v}
    if "qos" in name:
        assert w == {"throughput": 1.0, "delay_norm": 1.0, "gbr_deficit": 0.5, "drops": 1.0}
    else:
        assert w == {"throughput": 1.0, "jain": 1.0}
    assert cfg.phy.csi.params.get("delay_slots") is None  # 4·2^μ slots (TS 38.214 §5.2.2.5)
    if "mobility" in name:
        assert cfg.rrm.handover.params["prep_delay_ms"] == 40.0
        assert cfg.rrm.handover.params["interruption_ms"] == 40.0


def test_set_policies_equivariant_and_pf_start():
    sb3 = pytest.importorskip("stable_baselines3")
    import torch as th

    from vektorran.rl.policies import SetSACPolicy, SetTD3Policy

    env = VektorRanEnv("bench_fullbuffer_7_v2", **SHORT)
    u = env.action_space.shape[0]
    f = env.observation_space.shape[0] // u
    rng = np.random.default_rng(0)
    x = rng.random((u, f)).astype(np.float32)
    perm = rng.permutation(u)
    kw = {"n_ues": u, "set_arch": [16, 16], "net_arch": [16]}
    for cls, pol in ((sb3.TD3, SetTD3Policy), (sb3.SAC, SetSACPolicy)):
        m = cls(pol, env, policy_kwargs=kw, buffer_size=100, seed=0, device="cpu")
        a = m.predict(x.reshape(-1), deterministic=True)[0]
        b = m.predict(x[perm].reshape(-1), deterministic=True)[0]
        assert np.allclose(a[perm], b, atol=1e-5)
        with th.no_grad():
            h = pol.head(m.actor)
            h.weight.zero_()
            h.bias.zero_()
        assert np.allclose(m.predict(x.reshape(-1), deterministic=True)[0], 0.0)  # a = 0 is PF


def test_maskable_ppo_rb_discrete(tmp_path):
    pytest.importorskip("sb3_contrib")
    from sb3_contrib import MaskablePPO

    from vektorran.rl.sb3 import NormalizedPolicy, load_model

    env = VektorRanEnv("bench_fullbuffer_7_v2", action="rb_discrete", **SHORT)
    model = MaskablePPO("MlpPolicy", env, n_steps=16, batch_size=8, n_epochs=1, seed=0, device="cpu",
                        policy_kwargs={"net_arch": [16]})  # fmt: skip
    model.learn(16)
    model.save(tmp_path / "maskppo_best")
    pol = NormalizedPolicy(load_model(tmp_path / "maskppo_best.zip"))
    obs, _ = env.reset(seed=2)
    mask = env.action_masks()
    a, _ = pol.predict(obs, deterministic=True, action_masks=mask)
    nb, k = env.action_space.nvec.size, int(env.action_space.nvec[0])
    assert a.shape == (nb,) and mask.reshape(nb, k)[np.arange(nb), a].all()


def test_load_benchmark_rejects_plain_scenario():
    with pytest.raises(ValueError, match=r"no rl\.benchmark"):
        load_benchmark("drl_small")


def test_relative_features_and_columns():
    info = make_info(n_cells=1, n_ues=3, n_rb=4)
    ctx = make_context(info, seed=0)
    ctx.avg_tput_bps = np.array([1e6, 2e6, 4e6])
    ctx.qos = QosArrays.default(3)
    obs = registry.create("observation", "ue_features", {"u_max": 5, "relative": True})
    obs.reset(info)
    x = obs.observe(ctx, None)
    f = list(obs.features)
    assert f == list(UE_FEATURES + REL_FEATURES) and x.shape == (5, len(f))
    assert np.all(x[3:] == 0) and np.all((x >= 0) & (x <= 1))
    assert x[:3, f.index("tput_rel")].tolist() == pytest.approx([0.25, 0.5, 1.0])
    assert x[0, f.index("cell_load")] == pytest.approx(3 / 5)
    assert x[:3, f.index("pf_rel")].max() == pytest.approx(1.0)
    sub = registry.create("observation", "ue_features", {"u_max": 5, "relative": True, "columns": ["pf_rel", "valid"]})
    sub.reset(info)
    y = sub.observe(ctx, None)
    assert y.shape == (5, 2) and np.array_equal(y[:, 0], x[:, f.index("pf_rel")])
    bad = registry.create("observation", "ue_features", {"columns": ["nope"]})
    with pytest.raises(ValueError, match="unknown columns"):
        bad.reset(info)


def test_bench_neutral_action_is_pf_bit_exact():
    """The benchmark observation does not change the action semantics: a = 0 is PF."""
    env = VektorRanEnv("bench_fullbuffer_7", default_scheduler="proportional_fair", **SHORT)
    got = []
    env.core.sim.add_observer(lambda r: got.append(r.allocation.rb_owner.copy()))
    env.reset(seed=3)
    assert env.observation_space.shape == (env.core.u_max * 14,)
    zero = np.zeros(env.action_space.shape, dtype=np.float32)
    while not env.step(zero)[3]:
        pass
    sim = Simulator(
        "bench_fullbuffer_7", seed=3, overrides={"mac.scheduler": "proportional_fair", "results.record": False}
    )
    ref = []
    sim.add_observer(lambda r: ref.append(r.allocation.rb_owner.copy()))
    sim.run(16)
    assert len(got) == len(ref) == 16
    assert all(np.array_equal(a, b) for a, b in zip(got, ref, strict=True))


def test_episode_qos_metrics():
    env = VektorRanEnv("bench_qos_mixed", episode_slots=40, warmup_slots=40)
    env.reset(seed=1)
    while not env.step_scheduler("mlwdf")[3]:
        pass
    m = env.episode_metrics()
    for k in ("delay_p95_ms", "plr", "pdb_violation_ratio", "pf_utility"):
        assert k in m
    assert np.isfinite(m["delay_p95_ms"]) and m["delay_p95_ms"] > 0
    assert 0.0 <= m["plr"] <= 1.0
    full = VektorRanEnv("bench_fullbuffer_7", **SHORT)
    full.reset(seed=1)
    while not full.step_scheduler("proportional_fair")[3]:
        pass
    assert np.isnan(full.episode_metrics()["delay_p95_ms"])


def test_parallel_vec_env_shared_policy():
    pytest.importorskip("stable_baselines3")
    pytest.importorskip("pettingzoo")
    from vektorran.rl.marl import ParallelVecEnv

    spec = load_benchmark("bench_multicell")
    venv = ParallelVecEnv(spec.make_env(parallel=True, **SHORT), seeds=iter([5, 6]))
    assert venv.num_envs == 3
    obs = venv.reset()
    assert obs.shape == (3, *venv.observation_space.shape)
    done = np.zeros(3, bool)
    n = 0
    while not done.any():
        obs, _r, done, infos = venv.step(np.zeros((3, *venv.action_space.shape), np.float32))
        n += 1
    assert n == SHORT["episode_slots"] and done.all()
    assert "terminal_observation" in infos[0] and infos[0]["TimeLimit.truncated"]
    # centralized evaluation of a per-cell policy
    act = shared_policy(lambda o: np.zeros(venv.action_space.shape, np.float32))
    cen = spec.make_env(parallel=False, **SHORT)
    o, _ = cen.reset(seed=1)
    assert act(o).shape == cen.action_space.shape


def test_normalized_policy_roundtrip(tmp_path):
    sb3 = pytest.importorskip("stable_baselines3")
    from vektorran.rl.sb3 import NormalizedPolicy, load_policy

    env = VektorRanEnv("bench_fullbuffer_7", **SHORT)
    model = sb3.TD3("MlpPolicy", env, learning_starts=10, policy_kwargs={"net_arch": [8]}, seed=0, device="cpu")
    model.save(tmp_path / "td3_best")
    d = env.observation_space.shape[0]
    np.savez(tmp_path / "td3_best_obs_norm.npz", mean=np.full(d, 0.5), var=np.full(d, 4.0), clip=10.0, eps=1e-8)
    pol = load_policy(tmp_path / "td3_best.zip")
    assert isinstance(pol, NormalizedPolicy)
    o = np.ones(d, np.float32)
    assert np.allclose(pol.normalize(o), 0.25, atol=1e-6)
    a, _ = pol.predict(o, deterministic=True)
    assert a.shape == env.action_space.shape


@pytest.mark.slow
def test_run_all_quick():
    """benchmarks/drl/run_all.py --quick: train, evaluate and report end to end (tiny budgets)."""
    import subprocess
    import sys
    from pathlib import Path

    pytest.importorskip("stable_baselines3")
    pytest.importorskip("matplotlib")
    here = Path(__file__).resolve().parents[1] / "benchmarks" / "drl"
    if not here.is_dir():
        pytest.skip("benchmarks/ not available")
    p = subprocess.run(
        [sys.executable, "run_all.py", "--quick", "--force"], cwd=here, capture_output=True, text=True, timeout=3600
    )
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    res = here / "results_quick"
    assert (res / "tables" / "summary.csv").is_file()
    assert (res / "figures" / "fig_primary.png").is_file()


@pytest.mark.slow
def test_run_v2_quick():
    """benchmarks/drl/run_v2.py --quick: train (3 seeds → 1), evaluate, report and package."""
    import subprocess
    import sys
    from pathlib import Path

    pytest.importorskip("stable_baselines3")
    pytest.importorskip("sb3_contrib")
    pytest.importorskip("matplotlib")
    here = Path(__file__).resolve().parents[1] / "benchmarks" / "drl"
    if not here.is_dir():
        pytest.skip("benchmarks/ not available")
    for phase in ("train", "eval", "report", "package"):
        p = subprocess.run(
            [sys.executable, "run_v2.py", "--quick", "--force", "--jobs", "4", "--phase", phase, "--only",
             "bench_fullbuffer_7_v2"],
            cwd=here, capture_output=True, text=True, timeout=3600,
        )  # fmt: skip
        assert p.returncode == 0, phase + p.stdout[-3000:] + p.stderr[-3000:]
    res = here / "results_quick" / "v2"
    assert (res / "tables" / "bench_fullbuffer_7_v2_agents.csv").is_file()
    assert (res / "figures" / "fig_v2_primary.png").is_file()
    assert (here / "release" / "vektorran_drl_benchmark_v2_models_quick.zip").is_file()
