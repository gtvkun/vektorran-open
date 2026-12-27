"""Parallel training environments (``vektorran.rl.vec``): seed shards, reproducibility, vector
vs single env, subprocess workers (``spawn``), worker errors, ``close()``, SB3 backend, CLI.

PT-BR: Ambientes de treinamento paralelos (``vektorran.rl.vec``): fatias de sementes, reprodutibilidade, vetorial vs
ambiente único, workers em subprocessos (``spawn``), erros de worker, ``close()``, backend SB3, CLI.
"""

from __future__ import annotations

import json
import pickle
import sys

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

import cloudpickle  # noqa: E402

from vektorran.rl import vec as vec_mod  # noqa: E402
from vektorran.rl.vec import (  # noqa: E402
    EnvFactory,
    VecEnvAttributeError,
    VecEnvWorkerError,
    make_env_fns,
    make_vec_env,
    seed_shards,
)

# tiny episodes: a reset (warm-up) and a few steps per episode / PT: episódios minúsculos
SHORT = {"episode_slots": 4, "warmup_slots": 2}
# helpers of this module travel by value to spawned workers
# PT: os auxiliares deste módulo viajam por valor para os workers criados com spawn
cloudpickle.register_pickle_by_value(sys.modules[__name__])


class FailAt(gym.Wrapper):
    """Raises ``ValueError`` at step ``at`` of sub-environment 1 (worker-error tests).

    PT-BR: Levanta ``ValueError`` no passo ``at`` do subambiente 1 (testes de erro de worker).
    """

    def __init__(self, env, at=2):
        super().__init__(env)
        self.n, self.at = 0, at

    def step(self, action):
        self.n += 1
        if self.n >= self.at and self.env.get_wrapper_attr("seeds")[0] == SHARD1_FIRST:
            raise ValueError("injected failure")
        return self.env.step(action)


SHARD1_FIRST = seed_shards(2, seed=0)[1][0]


def _actions(space, n_envs, steps, seed=0):
    """Fixed per-env action sequences [steps][n_envs, ...]. PT-BR: Sequências fixas de ações por ambiente."""
    rng = np.random.default_rng(seed)
    return [rng.uniform(-1, 1, (n_envs, *space.shape)).astype(np.float32) for _ in range(steps)]


def _rollout_vec(venv, acts):
    obs, _ = venv.reset()
    out = [np.asarray(obs).copy()]
    rews = []
    for a in acts:
        obs, r, _, _, _ = venv.step(a)
        out.append(np.asarray(obs).copy())
        rews.append(np.asarray(r).copy())
    return np.stack(out), np.stack(rews)


# ============================================================================ seeds / sementes
def test_seed_shards_disjoint_deterministic():
    a = seed_shards(4, seed=7)
    assert a == seed_shards(4, seed=7)
    flat = [s for sh in a for s in sh]
    assert sorted(flat) == list(range(1000)) and len(set(flat)) == 1000
    assert [len(s) for s in a] == [250] * 4
    assert a != seed_shards(4, seed=8)
    assert seed_shards(2, seeds=[5, 6, 7], shuffle=False) == [[5, 7], [6]]
    with pytest.raises(ValueError):
        seed_shards(3, seeds=[1, 2])
    with pytest.raises(ValueError):
        seed_shards(0)


def test_factories_picklable_and_space_seed_independent_of_n():
    f2 = make_env_fns("drl_small", 2, seed=3, **SHORT)
    f4 = make_env_fns("drl_small", 4, seed=3, **SHORT)
    assert all(isinstance(f, EnvFactory) for f in f2)
    assert [f.space_seed for f in f2] == [f.space_seed for f in f4[:2]]
    assert len({f.space_seed for f in f4}) == 4
    back = pickle.loads(pickle.dumps(f2[1]))
    assert back == f2[1]
    p = make_env_fns("drl_small", 2, seed=3, seed_pool=6, **SHORT)
    assert len(set(p[0].seeds) | set(p[1].seeds)) == 6 and not set(p[0].seeds) & set(p[1].seeds)
    assert p[0].env_kwargs["reset_cache"] == 3
    with pytest.raises(ValueError):
        make_env_fns("drl_small", 4, seed_pool=2)
    with pytest.raises(ValueError):
        make_env_fns("drl_small", 2, start=[0, 1, 2])


def test_seed_validation():
    with pytest.raises(ValueError, match="repeat"):
        make_env_fns("drl_small", 2, seeds=[1, 2, 2, 3])
    with pytest.warns(UserWarning, match="evaluation seeds"):
        make_env_fns("drl_small", 2, seeds=range(990, 1010))


def test_worker_thread_limits(monkeypatch):
    import os
    import types

    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setenv("MKL_NUM_THREADS", "3")
    with vec_mod._worker_threads(1):
        assert os.environ["OMP_NUM_THREADS"] == "1" and os.environ["MKL_NUM_THREADS"] == "3"
    assert "OMP_NUM_THREADS" not in os.environ and os.environ["MKL_NUM_THREADS"] == "3"
    # threadpoolctl only in a worker, never in the process that made the factories
    # PT: threadpoolctl apenas num worker, nunca no processo que fez as fábricas
    calls = []
    fake = types.SimpleNamespace(threadpool_limits=lambda limits: calls.append(limits) or "limit")
    monkeypatch.setitem(sys.modules, "threadpoolctl", fake)
    f = make_env_fns("drl_small", 1, threads=1, **SHORT)[0]
    assert f.creator_pid == os.getpid()
    f().close()
    assert calls == []
    monkeypatch.setattr(vec_mod, "_THREAD_LIMIT", None)  # restored after the test / PT: restaurado após o teste
    vec_mod._limit_threads(1)
    assert calls == [1]


def test_monitor_file_like_sb3(tmp_path):
    assert vec_mod._monitor_file("a/monitor.csv") == "a/monitor.csv"
    assert vec_mod._monitor_file("a/run") == "a/run.monitor.csv"
    assert vec_mod._monitor_file(str(tmp_path)).endswith("monitor.csv")


# ============================================================================ sync / síncrono
@pytest.mark.slow
def test_sync_reproducible_envs_differ_and_env0_matches_single():
    v1 = make_vec_env("drl_small", 2, seed=0, vectorization="sync", **SHORT)
    v2 = make_vec_env("drl_small", 2, seed=0, vectorization="sync", **SHORT)
    acts = _actions(v1.single_action_space, 2, 9)  # crosses two autoresets / PT: cruza dois autoresets
    o1, r1 = _rollout_vec(v1, acts)
    o2, r2 = _rollout_vec(v2, acts)
    assert np.array_equal(o1, o2) and np.array_equal(r1, r2)
    assert not np.array_equal(o1[:, 0], o1[:, 1])  # distinct seeds / PT: sementes distintas
    seeds = v1.get_attr("episode_seed")
    assert seeds[0] != seeds[1]
    v1.close()
    v2.close()
    # env 0 of the vector env == the same factory stepped alone (no autoreset steps)
    # PT: o ambiente 0 do vetorial == a mesma fábrica sozinha (sem passos de autoreset)
    single = make_env_fns("drl_small", 2, seed=0, **SHORT)[0]()
    obs, _ = single.reset()
    assert np.array_equal(obs, o1[0, 0])
    for t in range(SHORT["episode_slots"]):
        obs, r, _, trunc, _ = single.step(acts[t][0])
        assert np.array_equal(obs, o1[t + 1, 0]) and r == r1[t, 0]
    assert trunc
    single.close()
    v3 = make_vec_env("drl_small", 2, seed=1, vectorization="sync", **SHORT)
    o3, _ = _rollout_vec(v3, acts[:1])
    assert not np.array_equal(o3[0], o1[0])
    v3.close()


def test_reset_seed_ignored_unless_honored(monkeypatch):
    monkeypatch.setattr(vec_mod, "_SEED_WARNED", False)
    v = make_vec_env("drl_small", 2, seed=0, vectorization="sync", **SHORT)
    with pytest.warns(UserWarning, match="ignored"):
        v.reset(seed=1234)
    shard = seed_shards(2, seed=0)
    assert list(v.get_attr("episode_seed")) == [shard[0][0], shard[1][0]]
    v.close()
    v = make_vec_env("drl_small", 2, seed=0, vectorization="sync", honor_reset_seed=True, **SHORT)
    v.reset(seed=1234)
    assert list(v.get_attr("episode_seed")) == [1234, 1235]
    v.close()


def test_gymnasium_monitor_records_episodes():
    if getattr(getattr(gym.wrappers, "vector", None), "RecordEpisodeStatistics", None) is None:
        pytest.skip("needs gymnasium >= 1.0")
    v = make_vec_env("drl_small", 1, seed=0, monitor=True, **SHORT)
    v.reset()
    info = {}
    for a in _actions(v.single_action_space, 1, SHORT["episode_slots"]):
        _, _, _, _, info = v.step(a)
    assert "episode" in info and int(info["episode"]["l"][0]) == SHORT["episode_slots"]
    v.close()
    with pytest.raises(ValueError):
        make_vec_env("drl_small", 1, monitor="x.csv", **SHORT)


def test_seed_pool_restores_from_snapshots():
    v = make_vec_env("drl_small", 2, seed=0, vectorization="sync", seed_pool=2, **SHORT)
    acts = _actions(v.single_action_space, 2, 3 * SHORT["episode_slots"])
    _rollout_vec(v, acts)
    stats = [e.unwrapped.core.cache_info() for e in v.envs]
    assert all(s["maxsize"] == 1 and s["hits"] >= 1 for s in stats)
    v.close()


# ============================================================================ subprocesses / subprocessos
@pytest.mark.slow
def test_async_spawn_matches_sync_and_closes():
    vs = make_vec_env("drl_small", 2, seed=0, vectorization="sync", **SHORT)
    acts = _actions(vs.single_action_space, 2, 6)
    o_s, r_s = _rollout_vec(vs, acts)
    vs.close()
    va = make_vec_env("drl_small", 2, seed=0, vectorization="async", start_method="spawn", **SHORT)
    procs = list(va.processes)
    o_a, r_a = _rollout_vec(va, acts)
    assert np.array_equal(o_s, o_a) and np.array_equal(r_s, r_a)
    va.close()
    assert not any(p.is_alive() for p in procs)


@pytest.mark.slow
def test_async_worker_error_propagates():
    v = make_vec_env("drl_small", 2, seed=0, vectorization="async", start_method="spawn", wrappers=(FailAt,), **SHORT)
    procs = list(v.processes)
    v.reset()
    with pytest.raises(VecEnvWorkerError, match=r"sub-environment 1 .*injected failure"):
        for a in _actions(v.single_action_space, 2, 4):
            v.step(a)
    v.close()
    assert not any(p.is_alive() for p in procs)


def test_construction_error_is_clear():
    with pytest.raises(VecEnvWorkerError, match=r"sub-environment 0 .*construction.*nope"):
        make_vec_env("drl_small", 2, vectorization="sync", observation="nope")
    with pytest.raises(ValueError):
        make_vec_env("drl_small", 2, backend="nope")
    with pytest.raises(ValueError):
        make_vec_env("drl_small", 2, vectorization="nope")


# ============================================================================ SB3
@pytest.mark.slow
def test_sb3_subproc_equals_dummy_errors_and_close(tmp_path):
    pytest.importorskip("stable_baselines3")
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    from vektorran.rl.monitor import read_csv

    d = make_vec_env("drl_small", 2, seed=0, backend="sb3", vectorization="sync", **SHORT)
    s = make_vec_env("drl_small", 2, seed=0, backend="sb3", vectorization="async", start_method="spawn",
                     monitor=tmp_path / "monitor.csv", **SHORT)  # fmt: skip
    assert isinstance(d, DummyVecEnv) and isinstance(s.venv, SubprocVecEnv)
    acts = _actions(d.action_space, 2, 6)
    od, os_ = d.reset(), s.reset()
    assert np.array_equal(od, os_)
    for a in acts:
        od, rd, dd, _ = d.step(a)
        os_, rs, ds, _ = s.step(a)
        # DummyVecEnv stores rewards as float32, SubprocVecEnv as float64 (SB3 itself)
        # PT: o DummyVecEnv guarda recompensas em float32, o SubprocVecEnv em float64 (do próprio SB3)
        assert np.array_equal(od, os_) and np.array_equal(rd, rs.astype(np.float32)) and np.array_equal(dd, ds)
    assert s.get_attr("k") == d.get_attr("k") == [2, 2]
    assert s.env_is_wrapped(gym.Wrapper) == [True, True]
    assert s.has_attr("episode_seed")
    procs = list(s.venv.processes)
    s.close()
    s.close()  # idempotent / PT: idempotente
    d.close()
    assert not any(p.is_alive() for p in procs)
    mon = read_csv(tmp_path / "monitor.csv")
    assert len(mon["r"]) == 2 and set(mon["l"]) == {4.0}
    m2 = make_vec_env("drl_small", 2, seed=0, backend="sb3", vectorization="sync", monitor=tmp_path / "monitor.csv",
                      monitor_append=True, **SHORT)  # fmt: skip
    m2.reset()
    for a in acts[:4]:
        m2.step(a)
    m2.close()
    assert len(read_csv(tmp_path / "monitor.csv")["r"]) == 4  # appended / PT: acrescentado
    # worker error: message with env index, seed and traceback; workers are reaped
    # PT: erro de worker: mensagem com índice, semente e traceback; workers são recolhidos
    e = make_vec_env("drl_small", 2, seed=0, backend="sb3", start_method="spawn", wrappers=(FailAt,), **SHORT)
    procs = list(e.processes)
    e.reset()
    with pytest.raises(VecEnvWorkerError, match=r"sub-environment 1 .*episode seed \d+.*injected failure"):
        for a in acts:
            e.step(a)
    e.close()
    assert not any(p.is_alive() for p in procs)
    with pytest.raises(VecEnvWorkerError, match="construction"):
        make_vec_env("drl_small", 2, backend="sb3", start_method="spawn", observation="nope")


def test_sb3_dummy_honor_reset_seed():
    pytest.importorskip("stable_baselines3")
    d = make_vec_env("drl_small", 2, seed=0, backend="sb3", vectorization="sync", honor_reset_seed=True, **SHORT)
    d.seed(50)
    d.reset()
    assert d.get_attr("episode_seed") == [50, 51]
    d.close()


@pytest.mark.slow
def test_sb3_pipes_stay_in_sync_after_worker_errors():
    pytest.importorskip("stable_baselines3")
    s = make_vec_env("drl_small", 3, seed=0, backend="sb3", start_method="spawn", **SHORT)
    procs = list(s.processes)
    with pytest.raises(AttributeError, match="missing"):
        s.get_attr("missing")
    with pytest.raises(VecEnvAttributeError):
        s.env_method("missing")
    assert s.has_attr("missing") is False and s.has_attr("episode_seed") is True
    assert s.get_attr("k") == [0, 0, 0]  # fresh replies, not stale errors / PT: respostas novas, não erros velhos
    assert s.reset().shape[0] == 3
    assert s.get_attr("k") == [1, 1, 1]
    s.close()
    assert not any(p.is_alive() for p in procs)


@pytest.mark.slow
def test_sb3_train_with_n_envs(tmp_path):
    pytest.importorskip("stable_baselines3")
    from vektorran.rl.sb3 import train

    info = train({"scenario": "drl_small", **SHORT}, "ppo", 64, tmp_path, onnx=False, n_envs=2, n_steps=16,
                 batch_size=16, n_epochs=1)  # fmt: skip
    assert info["path"].is_file() and info["model"].num_timesteps >= 64
    assert (tmp_path / "monitor.csv").is_file()


# ============================================================================ CLI / benchmark
@pytest.mark.slow
def test_cli_rl_bench():
    from typer.testing import CliRunner

    from vektorran.cli.main import app

    r = CliRunner().invoke(
        app,
        ["rl", "bench", "-s", "drl_small", "--n-envs", "1,2", "--seconds", "0.5", "--json",
         "--env", "episode_slots=4", "--env", "warmup_slots=2"],
    )  # fmt: skip
    assert r.exit_code == 0, r.output
    rows = json.loads(r.stdout[r.stdout.index("[") :])
    assert [x["n_envs"] for x in rows] == [1, 2] and all(x["steps_per_s"] > 0 for x in rows)
    assert rows[0]["speedup"] == 1.0
    bad = CliRunner().invoke(app, ["rl", "bench", "--n-envs", "0"])
    assert bad.exit_code != 0
