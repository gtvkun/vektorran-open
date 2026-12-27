"""DRL-scheduler developer kit: extension base classes, RL contract checks, debugging helpers,
benchmark evaluation harness, training monitor, ``vektor new drl-scheduler`` scaffold.

PT-BR: Kit de desenvolvimento de escalonadores DRL: classes base de extensão, verificações de
contrato de RL, ferramentas de depuração, harness de avaliação, monitor de treinamento e o gerador
``vektor new drl-scheduler``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from pydantic import Field

from vektorran.core.registry import register
from vektorran.rl.extend import CellRewardTerm, PerUeObservation, PfModulationAction
from vektorran.testing.rl import (
    assert_rl_contracts,
    check_action_changes_allocation,
    check_neutral_is_pf,
    check_reward,
)

BENCH = "bench_fullbuffer_7_v2"
SHORT = {"episode_slots": 6, "warmup_slots": 4}


# ============================================================================ components used in the tests
@register("observation", "devkit_t_obs", summary="test: starvation counter", status="experimental")
class _Obs(PerUeObservation):
    FEATURES = ("starved",)

    def reset(self, info):
        super().reset(info)
        self.idle = np.zeros(info.n_ues)

    def ue_features(self, ctx, last_report, view):
        if last_report is not None:
            self.idle = np.where(np.asarray(last_report.ue["served_bits"]) > 0, 0.0, self.idle + 1)
        return view.gather(self.idle / 10.0)[:, None]  # may exceed 1: clipped by the base


@register("reward", "devkit_t_rew", summary="test: unserved fraction", status="experimental")
class _Rew(CellRewardTerm):
    def value(self, s):
        return -float(np.mean(s.served_bits == 0)) if s.n else 0.0


@register("reward", "devkit_t_huge", summary="test: badly scaled reward", status="experimental")
class _Huge(CellRewardTerm):
    def value(self, s):
        return float(s.served_bits.sum())  # bits, not normalized


@register("action", "devkit_t_act", summary="test: PF modulation", status="experimental")
class _Act(PfModulationAction):
    class Params(PfModulationAction.Params):
        kappa: float = Field(0.5, gt=0)

    def modulate(self, a, pf, ctx, view):
        return pf * np.exp(self.params.kappa * a)[:, None]


@register("action", "devkit_t_bad", summary="test: neutral is not PF", status="experimental")
class _Bad(PfModulationAction):
    def modulate(self, a, pf, ctx, view):
        return np.ones_like(pf) + a[:, None]  # ignores PF


@register("action", "devkit_t_dead", summary="test: action ignored", status="experimental")
class _Dead(PfModulationAction):
    def modulate(self, a, pf, ctx, view):
        return pf


# ============================================================================ extension API + contracts
def test_extension_classes_pass_contracts():
    for kind, cls, params in (
        ("observation", _Obs, {"base_columns": ["valid", "cqi_wb", "pf_rel"]}),
        ("observation", _Obs, {"flatten": False}),
        ("reward", _Rew, None),
        ("action", _Act, {"kappa": 1.0}),
    ):
        assert assert_rl_contracts(kind, cls, params)


def test_per_ue_observation_layout():
    from vektorran.testing import make_context, make_info

    info = make_info()
    o = _Obs({"base_columns": ["valid", "pf_rel"], "flatten": False})
    o.reset(info)
    x = o.observe(make_context(info, seed=1), None)
    assert x.shape == (o.u_max, 3) and o.features == ("valid", "pf_rel", "starved")
    assert x.dtype == np.float32 and x.min() >= 0 and x.max() <= 1
    with pytest.raises(ValueError, match="unknown base_columns"):
        _Obs({"base_columns": ["nope"]}).reset(info)


def test_checks_catch_broken_components():
    with pytest.raises(AssertionError, match="differs from PF"):
        check_neutral_is_pf(_Bad)
    with pytest.raises(AssertionError, match="cannot influence"):
        check_action_changes_allocation(_Dead)
    with pytest.raises(AssertionError, match="normalize"):
        check_reward(_Huge)
    # the built-in scores/pf_mult action is PF at a = 0
    check_neutral_is_pf("scores", {"score_map": "pf_mult", "kappa": 0.5})


def test_custom_components_from_yaml(tmp_path):
    """Plugins listed in a scenario YAML are selectable by name in its rl: section."""
    from vektorran.testing.rl import check_env_neutral_is_pf

    plug = tmp_path / "my_parts.py"
    plug.write_text(
        "import numpy as np\n"
        "from vektorran.core.registry import register\n"
        "from vektorran.rl.extend import PfModulationAction\n"
        "@register('action', 'devkit_yaml_act', summary='t', status='experimental')\n"
        "class A(PfModulationAction):\n"
        "    def modulate(self, a, pf, ctx, view):\n"
        "        return pf * np.exp(a)[:, None]\n",
        encoding="utf-8",
    )
    env_yaml = tmp_path / "env.yaml"
    env_yaml.write_text(
        f"extends: {BENCH}\nname: devkit_yaml\nplugins: [my_parts.py]\n"
        "rl:\n  action: devkit_yaml_act\n  observation: {name: devkit_t_obs, params: {base_columns: [valid]}}\n"
        "  reward: {devkit_t_rew: 0.5}\n",
        encoding="utf-8",
    )
    from vektorran.rl.env import VektorRanEnv

    env = VektorRanEnv(str(env_yaml), **SHORT)
    obs, _ = env.reset(seed=1)
    assert obs.shape == (env.unwrapped.core.u_max * 2,)
    _, _, _, _, info = env.step(env.action_space.sample())
    assert "devkit_t_rew" in info["reward_terms"] and "throughput" in info["reward_terms"]
    check_env_neutral_is_pf(env_yaml, slots=4)


# ============================================================================ debugging helpers
def test_debug_helpers():
    from vektorran.rl.debug import action_sensitivity, inspect_env, reward_decomposition

    ins = inspect_env(BENCH, policy="random", steps=6, **SHORT)
    assert len(ins.rows) == 6 and {"reward", "w·throughput", "w·jain"} <= set(ins.rows[0])
    assert not [p for p in ins.problems if "NaN" in p or "outside" in p]
    assert "reward term" in ins.to_text() and ins.feature_table()[0]["feature"] == "valid"
    assert any("retx_pending" in p for p in ins.problems)  # always 0 in so few slots
    sens = action_sensitivity(BENCH, n_states=2, n_actions=3, **SHORT)
    assert sens["changed_fraction"] > 0 and 0 < sens["rb_changed"] <= 1
    rows = {r["policy"]: r for r in reward_decomposition(BENCH, **SHORT)}
    assert rows["neutral"]["return"] == pytest.approx(rows["proportional_fair"]["return"])
    assert rows["neutral"]["throughput"] + rows["neutral"]["jain"] == pytest.approx(rows["neutral"]["return"])


# ============================================================================ evaluation harness
def test_parse_seeds():
    from vektorran.rl.bench import load_benchmark
    from vektorran.rl.harness import parse_seeds

    spec = load_benchmark(BENCH)
    assert parse_seeds("eval", spec) == spec.eval_seeds
    assert parse_seeds("val:2", spec) == spec.val_seeds[:2]
    assert parse_seeds("1000-1002", spec) == [1000, 1001, 1002]
    assert parse_seeds("5,7", spec) == [5, 7]
    assert parse_seeds(3, spec) == spec.eval_seeds[:3]


@pytest.mark.slow
def test_evaluate_on_bench_report(tmp_path):
    from vektorran.rl.harness import evaluate_on_bench

    def zero(obs):
        return np.zeros(12, dtype=np.float32)  # a = 0 is PF

    kw = dict(seeds=[1000, 1001], baselines=["proportional_fair", "round_robin"], extra_baselines=["gpf_b2"],
              episode_slots=6, cache_dir=tmp_path / "cache")  # fmt: skip
    rep = evaluate_on_bench(zero, BENCH, name="zero", out=tmp_path / "out", **kw)
    for f in ("report.md", "paired.csv", "summary.csv", "per_seed.csv", "paired.png"):
        assert (tmp_path / "out" / f).is_file()
    pf = next(p for p in rep.paired if p["baseline"] == "proportional_fair" and p["metric"] == "return")
    assert pf["diff"] == pytest.approx(0.0, abs=1e-9) and not pf["significant"]
    assert {p["baseline"] for p in rep.paired} == {"proportional_fair", "round_robin", "gpf_b2"}
    assert "| gpf_b2 |" in rep.markdown
    # baselines are cached per benchmark configuration
    assert len(list((tmp_path / "cache").rglob("*.json"))) == 3
    rep2 = evaluate_on_bench(zero, BENCH, name="zero", **kw)
    assert rep2.per_seed["round_robin"]["return"] == rep.per_seed["round_robin"]["return"]


def test_load_any_policy_forms(tmp_path):
    from vektorran.rl.harness import load_any_policy

    f = tmp_path / "pol.py"
    f.write_text(
        "import numpy as np\nclass Pol:\n    def predict(self, obs, deterministic=True):\n"
        "        return np.zeros(12, dtype=np.float32), None\n",
        encoding="utf-8",
    )
    pol, label = load_any_policy(f"{f}:Pol")
    assert label == "Pol" and pol.predict(None)[0].shape == (12,)
    with pytest.raises(ValueError, match="cannot interpret"):
        load_any_policy("nothing_here")


@pytest.mark.slow
def test_cli_rl_evaluate_bench(tmp_path):
    from typer.testing import CliRunner

    from vektorran.cli.main import app

    f = tmp_path / "pol.py"
    f.write_text("import numpy as np\ndef act(obs):\n    return np.zeros(12, dtype=np.float32)\n", encoding="utf-8")
    out = tmp_path / "rep"
    r = CliRunner().invoke(
        app,
        ["rl", "evaluate", f"{f}:act", "--bench", BENCH, "--seeds", "1000", "--episode-slots", "6", "--out", str(out)],
        env={"VEKTORRAN_CACHE": str(tmp_path / "cache")},
    )
    assert r.exit_code == 0, r.output
    assert (out / "report.md").is_file() and "Paired difference" in r.output
    r = CliRunner().invoke(app, ["rl", "evaluate", f"{f}:act"])
    assert r.exit_code == 2


def test_cli_rl_inspect(tmp_path):
    from typer.testing import CliRunner

    from vektorran.cli.main import app

    dump = tmp_path / "rows.csv"
    r = CliRunner().invoke(
        app, ["rl", "inspect", BENCH, "--steps", "4", "--episode-slots", "4", "--dump", str(dump), "--no-decompose"]
    )
    assert r.exit_code == 0, r.output
    assert "action sensitivity" in r.output and dump.is_file()


# ============================================================================ training monitor
def _fake_run(root: Path) -> Path:
    run = root / "runs" / "ddpg_s0"
    run.mkdir(parents=True)
    (run / "val_curve.csv").write_text("step,wall_s,return,pf_return,diff\n100,1,1.0,1.5,-0.5\n200,2,2.0,1.5,0.5\n")
    (run / "progress_part0.csv").write_text("time/total_timesteps,train/actor_loss\n50,0.3\n")
    (run / "progress.csv").write_text("time/total_timesteps,train/actor_loss\n150,0.2\n")
    (run / "monitor.csv").write_text('#{"t_start": 0}\nr,l,t\n3.0,40,1.0\n4.0,40,2.0\n')
    (run / "agent.json").write_text(json.dumps({"algo": "ddpg", "bench": BENCH, "env": "env.yaml"}))
    return run


def test_monitor_reads_runs(tmp_path):
    from vektorran.rl.monitor import find_runs, read_run, run_models

    run = _fake_run(tmp_path)
    assert find_runs(tmp_path) == [run]
    d = read_run(run)
    assert list(d["val"]["step"]) == [100, 200] and list(d["val"]["diff"]) == [-0.5, 0.5]
    assert list(d["progress"]["train/actor_loss"]) == [0.3, 0.2]
    assert list(d["episodes"]["step"]) == [40, 80] and d["meta"]["algo"] == "ddpg"
    assert run_models(run) == []


def test_monitor_inspect_decisions(tmp_path):
    from vektorran.rl.monitor import inspect_decisions

    run = _fake_run(tmp_path)
    (run / "agent.json").write_text(json.dumps({"algo": "ddpg", "bench": BENCH, "episode_slots": 5, "warmup_slots": 4}))
    d = inspect_decisions(lambda o: np.zeros(12, dtype=np.float32), seed=3, slots=5, run=run)
    assert d["owner"].shape == (5, d["n_rb"]) and d["action"].shape == (5, d["u_max"])
    assert (d["owner"] >= -1).all() and (d["owner"] < d["u_max"]).all()
    assert (d["owner"] >= 0).any() and np.isfinite(d["pf"][d["valid"]]).all()
    assert len(d["slot_type"]) == 5 and d["skipped"].shape == (5,)
    assert (d["ue"][d["valid"]] >= 0).all() and (d["ue"][~d["valid"]] == -1).all()


def test_gui_training_monitor(tmp_path):
    pytest.importorskip("panel")
    from vektorran.gui.rl_monitor import TrainingMonitor

    _fake_run(tmp_path)
    m = TrainingMonitor(tmp_path / "runs")
    assert list(m.run.options) == ["ddpg_s0"]
    assert list(m.s_val.data["step"]) == [100, 200] and len(m.s_ep.data["ret"]) == 2
    assert m.loss_sel.value == ["train/actor_loss"] and "ddpg" in m.info.object
    m.evaluate()
    assert "select a model" in m.eval_out.object


# ============================================================================ scaffold
def test_scaffold_generates_project(tmp_path):
    from vektorran.cli.drl_scaffold import generate_drl_project

    root = generate_drl_project("my_sched", tmp_path)
    names = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    expected = {"env.yaml", "observation.py", "reward.py", "action.py", "agent.py", "train.py", "evaluate.py",
                "export_onnx.py", "tests/test_contracts.py", "README.md", "README.pt-BR.md", ".gitignore"}  # fmt: skip
    assert expected <= names
    txt = (root / "env.yaml").read_text(encoding="utf-8")
    assert f"extends: {BENCH}" in txt and "my_sched_obs" in txt and "{{" not in txt
    assert "class MySchedAction(PfModulationAction)" in (root / "action.py").read_text(encoding="utf-8")
    for f in ("observation.py", "reward.py", "action.py", "agent.py", "train.py", "evaluate.py", "export_onnx.py"):
        compile((root / f).read_text(encoding="utf-8"), f, "exec")
    with pytest.raises(FileExistsError):
        generate_drl_project("my_sched", tmp_path)
    with pytest.raises(ValueError, match="invalid name"):
        generate_drl_project("My-Sched", tmp_path)
    with pytest.raises(ValueError, match="single-agent"):
        generate_drl_project("other", tmp_path, bench="bench_multicell_v2")


def test_cli_new_drl_scheduler(tmp_path):
    from typer.testing import CliRunner

    from vektorran.cli.main import app

    r = CliRunner().invoke(app, ["new", "drl-scheduler", "cli_sched", "--dir", str(tmp_path)])
    assert r.exit_code == 0, r.output
    assert (tmp_path / "cli_sched" / "train.py").is_file() and "python train.py --quick" in r.output
    assert CliRunner().invoke(app, ["new", "scheduler"]).exit_code == 2  # --from/--name still required


def test_scaffold_torch_ddpg_obs_norm_and_mask(tmp_path):
    """The pure-PyTorch DDPG of the scaffold: running observation normalization (saved, exported)
    and the action mask of action.py (masked entries stored as the neutral action).

    PT-BR: O DDPG em PyTorch puro do gerador: normalização corrente de observação (salva, exportada)
    e a máscara de ação de action.py (entradas mascaradas guardadas como a ação neutra).
    """
    torch = pytest.importorskip("torch")
    from vektorran.cli.drl_scaffold import generate_drl_project
    from vektorran.core.registry import import_path
    from vektorran.rl.env import VektorRanEnv

    root = generate_drl_project("ddpg_t_sched", tmp_path)
    agent_mod = import_path(root / "agent.py")
    env = VektorRanEnv(str(root / "env.yaml"), episode_slots=10, warmup_slots=3)
    agent = agent_mod.make_agent("custom", env, seed=0, quick=True, learning_starts=5, batch_size=8)
    assert agent.obs_rms is not None
    agent.set_env(env)
    agent.learn(25)
    _, info = env.reset(seed=1)
    assert "action_mask" in info and info["action_mask"].dtype == bool
    b = agent.buffer
    assert b.n == 25 and np.all(b.a[: b.n][b.m[: b.n] == 0] == 0.0), "masked entries must be neutral"
    assert agent.obs_rms.count.max() == 26  # first reset + one observation per step / PT: 1º reset + uma por passo
    path = tmp_path / "a.pt"
    agent.save(path, with_buffer=True)
    back = agent_mod.TorchDDPG.load(path)
    obs = env.reset(seed=2)[0]
    assert np.allclose(back.predict(obs)[0], agent.predict(obs)[0])
    assert np.allclose(back.buffer.m[: b.n], b.m[: b.n])
    with torch.no_grad():
        exp = agent.export_module()(torch.as_tensor(obs[None])).numpy()[0]
    assert np.allclose(exp, agent.predict(obs)[0], atol=1e-6)


@pytest.mark.slow
def test_scaffold_end_to_end(tmp_path):
    """Scaffold → contract tests → quick training → evaluation → ONNX export → ONNX evaluation."""
    from vektorran.cli.drl_scaffold import generate_drl_project

    root = generate_drl_project("e2e_sched", tmp_path)
    env = {"VEKTORRAN_CACHE": str(tmp_path / "cache"), "PYTHONIOENCODING": "utf-8"}
    import os

    env = {**os.environ, **env}

    def run(*args):
        r = subprocess.run([sys.executable, *args], cwd=root, env=env, capture_output=True, text=True, timeout=1800)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        return r.stdout

    run("-m", "pytest", "tests", "-q", "-p", "no:cacheprovider")
    out = run("train.py", "--quick")
    assert "done: best validation return" in out
    curve = (root / "runs" / "ddpg_s0_quick" / "val_curve.csv").read_text().splitlines()
    assert curve[0].startswith("step,") and len(curve) == 3
    assert "already trained" in run("train.py", "--quick")  # resume logic: nothing left to do
    # parallel training envs (subprocesses, spawn on Windows) / PT: ambientes de treinamento paralelos
    vec = root / "runs" / "vec"
    assert "2 env(s)" in run("train.py", "--quick", "--n-envs", "2", "--out", str(vec))
    assert len((vec / "val_curve.csv").read_text().splitlines()) == 3
    assert len(json.loads((vec / "ckpt.json").read_text())["episodes"]) == 2
    assert (vec / "monitor.csv").read_text().count("\n") > 2
    # resuming with another number of envs is refused / PT: retomar com outro número de ambientes é recusado
    r = subprocess.run([sys.executable, "train.py", "--quick", "--out", str(vec)], cwd=root, env=env,
                       capture_output=True, text=True, timeout=600)  # fmt: skip
    assert r.returncode != 0 and "resume with --n-envs 2" in r.stderr
    model = root / "runs" / "ddpg_s0_quick" / "best_model.zip"
    run("evaluate.py", str(model), "--quick")
    assert (root / "eval" / "ddpg_s0_quick" / "paired.csv").is_file()
    run("export_onnx.py", str(model))
    run("evaluate.py", str(model.with_suffix(".onnx")), "--quick")
