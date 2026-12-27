"""LLM-assisted design loops (``docs/specs/llm_design.md`` §9): mock backend only, no network.

PT-BR: Laços de projeto assistidos por LLM (``docs/specs/llm_design.md`` §9): apenas o backend mock, sem rede.
"""

from __future__ import annotations

import json
import sys
import types

import pytest
from typer.testing import CliRunner

from vektorran.llm.client import (
    AnthropicClient,
    Budget,
    BudgetExceeded,
    LLMError,
    LLMResponse,
    OpenAICompatClient,
    ask,
    make_client,
    safe_url,
)
from vektorran.llm.codegen import extract_code, program_hash, reward_plugin, scheduler_plugin, static_problems
from vektorran.llm.db import ProgramDB
from vektorran.llm.evolve import (
    PF_PROGRAM,
    EvalOutcome,
    EvolveConfig,
    SchedulerEvalConfig,
    SchedulerEvaluator,
    evolve_scheduler,
    export_scheduler,
)
from vektorran.llm.mock import CANNED_REWARDS, CANNED_SCHEDULERS, MockClient
from vektorran.llm.reward import RewardDesignConfig, RewardEvalConfig, RewardEvaluator, design_reward
from vektorran.mcp.sandbox import check_source

MALICIOUS = """import os


def metric(v):
    os.system("echo pwned")
    return v.rate_rb_bps
"""

SNEAKY = """import numpy as np


def metric(v):
    f = open("secrets.txt")
    return v.rate_rb_bps
"""

HANG = """import numpy as np


def metric(v):
    while True:
        pass
"""

FAST = SchedulerEvalConfig(seeds=[1, 2], slots=40, timeout_s=120.0)


class FakeEvaluator(SchedulerEvaluator):
    """Scores programs by their hash (no simulation): for loop-logic tests.

    PT-BR: Pontua programas pelo hash (sem simulação): para testes da lógica do laço.
    """

    def __init__(self, tmp):
        super().__init__(FAST, tmp)
        self.calls = 0

    def evaluate(self, source, name, author=""):
        self.calls += 1
        if static_problems(scheduler_plugin(source, name)):
            return EvalOutcome("rejected", error="static")
        return EvalOutcome("ok", int(program_hash(source)[:4], 16) / 65535.0, {"rel": {"x": 0.0}})


_MACOS_KNOWN = pytest.mark.skipif(
    sys.platform == "darwin",
    reason="known issue: sandboxed LLM-loop evaluation fails on macOS CI runners (under investigation)",
)


# ============================================================================ clients / budget
def test_mock_is_deterministic_and_offline():
    a, b = MockClient(seed=3), MockClient(seed=3)
    prompt = "TASK: scheduler_metric\n<data>\n" + PF_PROGRAM + "\n</data>"
    outs_a = [a.complete("s", prompt).text for _ in range(5)]
    outs_b = [b.complete("s", prompt).text for _ in range(5)]
    assert outs_a == outs_b
    assert extract_code(outs_a[0], "metric") == CANNED_SCHEDULERS[0].rstrip() + "\n"
    mutated = extract_code(outs_a[-1], "metric")  # past the canned list: mutation of the parent
    # PT: além da lista pronta: mutação do pai
    assert mutated is not None and mutated != PF_PROGRAM
    r = MockClient().complete("s", "TASK: reward_term\n...")
    assert extract_code(r.text, "Reward") == CANNED_REWARDS[0].rstrip() + "\n"


def test_budget_limits():
    c = MockClient()
    b = Budget(max_calls=2)
    ask(c, b, "s", "TASK: scheduler_metric")
    ask(c, b, "s", "TASK: scheduler_metric")
    with pytest.raises(BudgetExceeded, match="max_calls"):
        ask(c, b, "s", "TASK: scheduler_metric")
    assert c.calls == 2  # the third call never reached the model / PT: a terceira chamada nunca chegou ao modelo
    b = Budget(max_tokens=50)
    assert b.output_cap(8000) == 50
    ask(c, b, "s", "TASK: scheduler_metric " + "x" * 400)
    with pytest.raises(BudgetExceeded, match="max_tokens"):
        b.check()
    b = Budget(wall_time_s=0.0).start()
    with pytest.raises(BudgetExceeded, match="wall_time_s"):
        b.check()


def test_budget_stops_the_loop_cleanly(tmp_path):
    ev = FakeEvaluator(tmp_path / "p")
    cfg = EvolveConfig(generations=5, candidates_per_generation=2, eval=FAST)
    out = evolve_scheduler(cfg, MockClient(), tmp_path, Budget(max_calls=3), evaluator=ev)
    assert out["stopped"].startswith("budget: max_calls=3")
    assert out["usage_this_run"]["calls"] == 3
    with ProgramDB(tmp_path / "programs.sqlite") as db:
        assert db.count("scheduler", ["mutation", "crossover"]) == 3
        assert db.get_meta("usage")["calls"] == 3
    out = evolve_scheduler(cfg, MockClient(), tmp_path, Budget(max_tokens=1), evaluator=ev)
    assert out["stopped"].startswith("budget: max_tokens")


def test_openai_compatible_client_keeps_the_key_out(monkeypatch, tmp_path):
    seen = {}

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            body = {"model": "m", "choices": [{"message": {"content": "```python\n" + PF_PROGRAM + "```"}}]}
            body["usage"] = {"prompt_tokens": 11, "completion_tokens": 7}
            return json.dumps(body).encode()

    def fake_urlopen(req, timeout):
        seen["url"], seen["auth"] = req.full_url, req.headers.get("Authorization")
        return Resp()

    monkeypatch.setenv("VK_TEST_KEY", "sk-secret-123")
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    c = make_client("openai", "llama3", base_url="http://user:pw@localhost:11434/v1?x=1", api_key_env="VK_TEST_KEY")
    assert isinstance(c, OpenAICompatClient)
    r = c.complete("sys", "TASK: scheduler_metric", max_tokens=100)
    assert (r.input_tokens, r.output_tokens) == (11, 7) and extract_code(r.text, "metric")
    assert seen["auth"] == "Bearer sk-secret-123" and seen["url"].endswith("/chat/completions")
    assert safe_url("http://user:pw@localhost:11434/v1?key=abc") == "http://localhost:11434/v1"
    # the key never reaches the database or the summary / PT: a chave nunca chega ao banco nem ao resumo
    ev = FakeEvaluator(tmp_path / "p")
    out = evolve_scheduler(EvolveConfig(1, 1, eval=FAST), c, tmp_path, evaluator=ev)
    assert "sk-secret-123" not in json.dumps(out)
    assert b"sk-secret-123" not in (tmp_path / "programs.sqlite").read_bytes()


def test_anthropic_client_with_a_fake_sdk():
    calls = []

    def create(**kw):
        calls.append(kw)
        block = types.SimpleNamespace(type="text", text="```python\n" + PF_PROGRAM + "```")
        usage = types.SimpleNamespace(input_tokens=5, output_tokens=9)
        stop = "refusal" if kw["messages"][0]["content"] == "refuse" else "end_turn"
        return types.SimpleNamespace(content=[block], usage=usage, stop_reason=stop, model=kw["model"])

    msgs = types.SimpleNamespace(create=create)
    sdk = types.SimpleNamespace(messages=msgs, beta=types.SimpleNamespace(messages=msgs))
    c = AnthropicClient(sdk_client=sdk)
    r = c.complete("sys", "hello", max_tokens=123)
    assert c.name == "anthropic:claude-opus-5-6" and (r.input_tokens, r.output_tokens) == (5, 9)
    assert calls[0]["thinking"] == {"type": "adaptive"} and calls[0]["max_tokens"] == 123
    assert calls[0]["fallbacks"] == "default"
    with pytest.raises(LLMError, match="refusal"):
        c.complete("sys", "refuse")
    with pytest.raises(LLMError, match="unknown provider"):
        make_client("nope")


# ============================================================================ code handling / código
def test_extract_hash_and_static_check():
    text = "Idea...\n```python\nx = 1\n```\nBetter:\n```python\n" + PF_PROGRAM + "```\n"
    assert extract_code(text, "metric") == PF_PROGRAM
    assert extract_code("no code here", "metric") is None
    # comments, docstrings and formatting do not change the hash / PT: comentários, docstrings e formatação não
    # PT: mudam o hash
    variant = PF_PROGRAM.replace('"""Proportional fair: estimated rate per RB over the EWMA throughput."""', "# pf")
    assert program_hash(variant) == program_hash(PF_PROGRAM)
    assert not static_problems(scheduler_plugin(PF_PROGRAM, "llm_abc"))
    assert not static_problems(reward_plugin(CANNED_REWARDS[0], "llm_r_abc"))
    assert static_problems(scheduler_plugin(MALICIOUS, "llm_x"))
    assert static_problems(scheduler_plugin(SNEAKY, "llm_y"))
    # generated code may use the program API, never the loop's own tooling
    # PT: código gerado pode usar a API de programas, nunca as ferramentas do próprio laço
    assert not check_source("from vektorran.llm.program import MetricView\n")
    for mod in ("client", "db", "evolve", "reward", "sandbox_ops", "mock"):
        assert check_source(f"from vektorran.llm.{mod} import ask\n"), mod
    assert check_source("from vektorran.llm import client\n")


# ============================================================================ end to end (real sandbox)
@_MACOS_KNOWN
def test_one_iteration_end_to_end_and_export(tmp_path):
    cfg = EvolveConfig(generations=1, candidates_per_generation=1, eval=FAST)
    out = evolve_scheduler(cfg, MockClient(), tmp_path / "run")
    if out["programs"] != {"ok": 2}:
        # Surface the sandbox errors (helps diagnose platform-specific failures).
        # PT: Mostra os erros do sandbox (ajuda a diagnosticar falhas específicas de plataforma).
        with ProgramDB(tmp_path / "run" / "programs.sqlite") as db:
            errors = [r.error for r in db.all("scheduler") if r.error]
        pytest.fail(f"programs={out['programs']}; errors={errors}")
    assert out["stopped"] == "done"
    with ProgramDB(tmp_path / "run" / "programs.sqlite") as db:
        seed, child = db.all("scheduler")
        assert (seed.operator, child.operator) == ("seed", "mutation") and child.parents == [seed.id]
        assert abs(seed.score) < 1e-6  # the PF seed ties with PF / PT: a semente PF empata com o PF
        assert set(child.metrics["rel"]) == {"p5_ue_tput_mbps", "mean_ue_tput_mbps"}
        assert len(child.metrics["cand"]["p5_ue_tput_mbps"]) == 2
    files = export_scheduler(tmp_path / "run", "my_evolved", tmp_path / "export")
    src = files["module"].read_text(encoding="utf-8")
    assert '"my_evolved"' in src and "class MyEvolved(CandidateScheduler)" in src
    assert not check_source(src)  # usable as an MCP workspace component / PT: utilizável como componente do MCP
    assert files["test"].is_file() and files["example"].is_file()


def test_sandbox_rejects_malicious_candidates(tmp_path):
    canned = [MALICIOUS, SNEAKY, HANG]
    cfg = EvolveConfig(
        generations=1,
        candidates_per_generation=3,
        eval=SchedulerEvalConfig(seeds=[1], slots=20, contracts=False, timeout_s=20.0),
    )
    ev = SchedulerEvaluator(cfg.eval, tmp_path / "programs")
    ev.baseline = lambda: {"p5_ue_tput_mbps": [1.0], "mean_ue_tput_mbps": [1.0]}  # skip the PF runs
    # PT: pula as execuções do PF
    out = evolve_scheduler(cfg, MockClient(programs=canned), tmp_path, evaluator=ev)
    with ProgramDB(tmp_path / "programs.sqlite") as db:
        recs = {r.source: r for r in db.all("scheduler") if r.operator != "seed"}
    assert recs[MALICIOUS].status == "rejected" and "'os'" in recs[MALICIOUS].error
    assert recs[SNEAKY].status == "rejected" and "'open'" in recs[SNEAKY].error
    # nothing of a rejected program is written to disk / PT: nada de um programa rejeitado vai para o disco
    assert not (tmp_path / "programs" / f"{recs[MALICIOUS].name}.py").exists()
    # resource abuse: the sandbox kills the endless loop at its timeout
    # PT: abuso de recursos: o sandbox mata o laço infinito no seu timeout
    assert recs[HANG].status == "failed" and "timeout" in recs[HANG].error
    assert out["programs"]["rejected"] == 2


def test_database_persistence_and_resume(tmp_path):
    ev = FakeEvaluator(tmp_path / "p")
    cfg = EvolveConfig(generations=1, candidates_per_generation=2, eval=FAST)
    evolve_scheduler(cfg, MockClient(), tmp_path, evaluator=ev)
    assert ev.calls == 3  # seed + 2 proposals / PT: semente + 2 propostas
    cfg2 = EvolveConfig(generations=2, candidates_per_generation=2, eval=FAST)
    msgs: list[str] = []
    evolve_scheduler(cfg2, MockClient(seed=1, programs=[]), tmp_path, evaluator=ev, progress=msgs.append)
    assert any("resuming" in m for m in msgs)
    assert ev.calls == 5  # the seed is not evaluated again / PT: a semente não é avaliada de novo
    with ProgramDB(tmp_path / "programs.sqlite") as db:
        assert db.count("scheduler", ["seed"]) == 1 and db.count("scheduler") == 5
        assert [r.generation for r in db.all("scheduler")] == [0, 1, 1, 2, 2]
        assert db.get_meta("usage")["invocations"] == 2
        best = db.best("scheduler")
        assert best is not None and best.score == max(r.score for r in db.all() if r.score is not None)
        dump = db.to_json()
    assert len(dump["programs"]) == 5 and dump["meta"]["loop"] == "evolve-scheduler"
    # nothing left to do: a third call proposes nothing / PT: nada a fazer: uma terceira chamada não propõe nada
    assert evolve_scheduler(cfg2, MockClient(), tmp_path, evaluator=ev)["usage_this_run"]["calls"] == 0
    other = EvolveConfig(2, 2, eval=SchedulerEvalConfig(scenario="minimal_dense"))
    with pytest.raises(ValueError, match="configuration differs"):
        evolve_scheduler(other, MockClient(), tmp_path, evaluator=ev)
    with pytest.raises(ValueError, match="belongs to"):
        design_reward(RewardDesignConfig(), MockClient(), tmp_path)


# ============================================================================ reward design / recompensa
class FakeRewardEvaluator(RewardEvaluator):
    def __init__(self, tmp):
        super().__init__(RewardEvalConfig(), tmp)

    def evaluate(self, source, name, author=""):
        metrics = {
            "rel": {"tput_p5_mbps": 0.1},
            "cand": {"tput_p5_mbps": [1.1]},
            "ref": {"tput_p5_mbps": [1.0]},
            "ci": {"tput_p5_mbps": [0.1, 0.1]},
        }
        train = {"n_steps": 10, "n_episodes": 1, "mean": 0.5, "std": 0.1, "min": 0.0, "max": 1.0, "non_finite": 0}
        return EvalOutcome("ok", 0.1 + 0.01 * len(source) / 1000, metrics), train


class SpyClient(MockClient):
    def __init__(self):
        super().__init__()
        self.prompts: list[str] = []

    def complete(self, system, prompt, *, max_tokens=8000) -> LLMResponse:
        self.prompts.append(prompt)
        return super().complete(system, prompt, max_tokens=max_tokens)


def test_reward_loop_feeds_the_reflection_back(tmp_path):
    spy = SpyClient()
    cfg = RewardDesignConfig("maximize cell-edge throughput", iterations=2, samples=2)
    out = design_reward(cfg, spy, tmp_path, evaluator=FakeRewardEvaluator(tmp_path / "p"), env_doc="ENV NOTES")
    assert out["stopped"] == "done" and len(spy.prompts) == 4
    assert all(p.startswith("TASK: reward_term") and "maximize cell-edge throughput" in p for p in spy.prompts)
    assert "ENV NOTES" in spy.prompts[0] and "Reward reflection" not in spy.prompts[0]
    assert "Reward reflection" in spy.prompts[2] and "tput_p5_mbps: agent 1.1 vs PF 1" in spy.prompts[2]
    with ProgramDB(tmp_path / "programs.sqlite") as db:
        recs = db.all("reward")
    assert [r.generation for r in recs] == [1, 1, 2, 2] and recs[2].parents
    assert all(r.reflection and "training: 10 steps" in r.reflection for r in recs if r.status == "ok")


def test_reward_candidate_rejected_statically(tmp_path):
    bad = CANNED_REWARDS[0].replace("return float(", "open('x')\n        return float(")
    ev = RewardEvaluator(RewardEvalConfig(), tmp_path)
    out, train = ev.evaluate(bad, "llm_r_bad")
    assert out.status == "rejected" and "'open'" in str(out.error) and train == {}


@pytest.mark.slow
def test_reward_design_end_to_end_in_the_sandbox(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    ev = RewardEvalConfig(steps=40, episode_slots=20, warmup_slots=10, train_seeds=[0, 1], eval_seeds=[1000])
    cfg = RewardDesignConfig(iterations=1, samples=1, eval=ev)
    out = design_reward(cfg, MockClient(), tmp_path)
    assert out["programs"] == {"ok": 1}, out
    with ProgramDB(tmp_path / "programs.sqlite") as db:
        rec = db.all("reward")[0]
    assert rec.metrics["train"]["n_steps"] == 40 and "Reward reflection" in str(rec.reflection)


# ============================================================================ CLI
@_MACOS_KNOWN
def test_cli_evolve_show_export(tmp_path):
    from vektorran.cli.main import app

    runner = CliRunner()
    run = tmp_path / "run"
    args = ["llm", "evolve-scheduler", "-o", str(run), "--generations", "1", "--candidates", "1", "--seeds", "1"]
    args += ["--slots", "30", "--no-contracts", "--json", "--max-calls", "5"]
    res = runner.invoke(app, args)
    assert res.exit_code == 0, res.output + str(res.exception)
    summary = json.loads(res.stdout[res.stdout.index("{") :])
    assert summary["programs"] == {"ok": 2}
    res = runner.invoke(app, ["llm", "show", str(run)])
    assert res.exit_code == 0 and "evolve-scheduler" in res.output
    res = runner.invoke(app, ["llm", "show", str(run), "--source", "1"])
    assert "def metric(v)" in res.output
    res = runner.invoke(app, ["llm", "export", str(run), "cli_evolved", "--out", str(tmp_path)])
    assert res.exit_code == 0 and (tmp_path / "cli_evolved" / "cli_evolved.py").is_file()
    assert runner.invoke(app, ["llm", "evolve-scheduler", "--provider", "nope", "-o", str(run)]).exit_code == 2
    assert runner.invoke(app, ["llm", "show", str(tmp_path / "missing")]).exit_code == 2
