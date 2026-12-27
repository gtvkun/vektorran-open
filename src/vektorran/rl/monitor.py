"""Read training runs and inspect a policy's decisions (logic behind the GUI "Training monitor").

A *run folder* is what ``train.py`` of a ``vektor new drl-scheduler`` project (or
``benchmarks/drl/train.py``) writes: ``val_curve.csv`` (validation return vs step),
``progress.csv`` / ``progress_part*.csv`` (algorithm statistics), ``monitor.csv`` (training
episodes), ``agent.json`` (algorithm, benchmark, env.yaml) and the models.

* :func:`find_runs` / :func:`read_run` — the curves of every run under a folder (no pandas);
* :func:`policy_vs_pf` — current policy vs proportional fair on validation seeds;
* :func:`inspect_decisions` — per-slot allocation of the agent cell (RB → UE), the agent's
  action per UE and the PF metric, for a loaded model on a chosen seed.

PT-BR: Lê execuções de treinamento e inspeciona as decisões de uma política (lógica por trás da aba
"Training monitor" da GUI). Uma *pasta de execução* é o que o ``train.py`` de um projeto
``vektor new drl-scheduler`` (ou ``benchmarks/drl/train.py``) grava: ``val_curve.csv``,
``progress.csv``, ``monitor.csv``, ``agent.json`` e os modelos. :func:`find_runs` /
:func:`read_run` leem as curvas; :func:`policy_vs_pf` compara a política atual com o PF nas
sementes de validação; :func:`inspect_decisions` dá, slot a slot, a alocação da célula agente
(RB → UE), a ação do agente por UE e a métrica PF, para um modelo carregado numa semente escolhida.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["find_runs", "inspect_decisions", "policy_vs_pf", "read_csv", "read_run", "run_models"]

_MARKERS = ("val_curve.csv", "progress.csv", "monitor.csv", "agent.json")


def find_runs(root: str | Path, max_depth: int = 4) -> list[Path]:
    """Run folders under ``root`` (newest first).

    PT-BR: Pastas de execução sob ``root`` (mais recentes primeiro).
    """
    root = Path(root)
    if not root.is_dir():
        return []
    found = set()
    for m in _MARKERS:
        for depth in range(max_depth + 1):
            for f in root.glob("/".join(["*"] * depth + [m])):
                found.add(f.parent)
    return sorted(found, key=lambda p: max((p / m).stat().st_mtime for m in _MARKERS if (p / m).exists()), reverse=True)


def read_csv(path: str | Path, comment: str = "#") -> dict[str, np.ndarray]:
    """Numeric columns of a CSV (non-numeric cells become NaN; ``#`` lines skipped).

    PT-BR: Colunas numéricas de um CSV (células não numéricas se tornam NaN; linhas ``#`` ignoradas).
    """
    path = Path(path)
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.reader(line for line in fh if not line.startswith(comment)) if r]
    if len(rows) < 2:
        return {}
    head, body = rows[0], rows[1:]

    def num(x: str) -> float:
        try:
            return float(x)
        except ValueError:
            return np.nan

    return {h: np.array([num(r[i]) if i < len(r) else np.nan for r in body]) for i, h in enumerate(head)}


def read_run(run: str | Path) -> dict[str, Any]:
    """Curves of a run: ``val`` (validation), ``progress`` (parts concatenated), ``episodes``
    (training episode return vs cumulative steps) and ``meta`` (agent.json / run.json).

    PT-BR: Curvas de uma execução: ``val`` (validação), ``progress`` (partes concatenadas),
    ``episodes`` (retorno dos episódios de treinamento vs passos acumulados) e ``meta``.
    """
    run = Path(run)
    val = read_csv(run / "val_curve.csv")
    if "steps" in val and "step" not in val:
        val["step"] = val.pop("steps")
    parts = [*sorted(run.glob("progress_part*.csv")), run / "progress.csv"]
    prog: dict[str, list[np.ndarray]] = {}
    for p in parts:
        for k, v in read_csv(p).items():
            prog.setdefault(k, []).append(v)
    n = {k: sum(len(x) for x in v) for k, v in prog.items()}
    longest = max(n.values()) if n else 0
    progress = {k: np.concatenate(v) for k, v in prog.items() if n[k] == longest}
    mon = read_csv(run / "monitor.csv")
    episodes = {}
    if "r" in mon and "l" in mon:
        episodes = {"step": np.cumsum(mon["l"]), "return": mon["r"]}
    meta: dict[str, Any] = {}
    for m in ("agent.json", "run.json"):
        if (run / m).is_file():
            try:
                meta.update(json.loads((run / m).read_text(encoding="utf-8")))
            except json.JSONDecodeError:
                pass
    return {"val": val, "progress": progress, "episodes": episodes, "meta": meta, "path": run}


def run_models(run: str | Path) -> list[Path]:
    """Model files of a run (best first). PT-BR: Arquivos de modelo de uma execução (melhor primeiro)."""
    run = Path(run)
    files = [p for ext in ("*.zip", "*.pt", "*.onnx") for p in run.glob(ext) if not p.name.startswith("ckpt")]
    return sorted(files, key=lambda p: (not p.stem.startswith("best"), p.name))


def _project(run: Path, meta: dict[str, Any]) -> tuple[str, Path | None, dict[str, Any]]:
    """(bench, env.yaml, short-episode kwargs) of a run from its metadata.

    PT-BR: (bench, env.yaml, kwargs de episódio curto) de uma execução a partir dos metadados.
    """
    bench = meta.get("bench")
    if not bench:
        raise ValueError(f"{run}: no 'bench' in agent.json (not a vektor new drl-scheduler run?)")
    env_cfg = None
    if meta.get("env"):
        for base in (run.parent.parent, run.parent, run):
            if (base / meta["env"]).is_file():
                env_cfg = base / meta["env"]
                break
    short = {k: int(meta[k]) for k in ("episode_slots", "warmup_slots") if meta.get(k)}
    return str(bench), env_cfg, short


def _load(model: str | Path, meta: dict[str, Any]) -> Any:
    from vektorran.rl.harness import load_any_policy

    model = Path(model)
    if model.suffix == ".pt":  # pure-PyTorch agent of a project / PT-BR: agente PyTorch de um projeto
        from vektorran.core.registry import import_path

        for base in (model.parent.parent.parent, model.parent.parent):
            if (base / "agent.py").is_file():
                return import_path(base / "agent.py").load_agent(model)
        raise ValueError(f"{model}: .pt models need the project's agent.py")
    return load_any_policy(model, meta.get("algo"))[0]


def policy_vs_pf(model: str | Path, n_seeds: int = 3) -> dict[str, Any]:
    """Validation return of ``model`` and of PF on the first ``n_seeds`` validation seeds.

    PT-BR: Retorno de validação de ``model`` e do PF nas primeiras ``n_seeds`` sementes de validação.
    """
    from vektorran.rl.harness import evaluate_on_bench

    model = Path(model)
    meta = read_run(model.parent)["meta"]
    bench, env_cfg, short = _project(model.parent, meta)
    rep = evaluate_on_bench(
        _load(model, meta),
        bench,
        name=model.stem,
        seeds=f"val:{n_seeds}",
        env_config=env_cfg,
        baselines=["proportional_fair"],
        episode_slots=short.get("episode_slots"),
    )
    return {"markdown": rep.markdown, "paired": rep.paired, "summary": rep.summary}


def inspect_decisions(model: str | Path | Any, seed: int, slots: int = 50, run: str | Path | None = None) -> dict:
    """Run ``model`` for ``slots`` decisions on ``seed`` and record, per slot, the agent cell's
    RB owners (as UE slot index, -1 = empty), the action per UE slot, the mean PF metric per UE
    slot, the reward, the global UE of every slot (``info["ue_ids"]``), the duplex type of the
    decision slot (``info["slot_type"]``) and the TDD slots without DL simulated before the next
    decision (``info["skipped_slots"]``).

    PT-BR: Executa ``model`` por ``slots`` decisões em ``seed`` e registra, por slot, os donos dos RBs
    da célula agente (como índice de posição de UE, -1 = vazio), a ação por posição de UE, a
    métrica PF média por posição de UE, a recompensa, o UE global de cada posição
    (``info["ue_ids"]``), o tipo de duplexação do slot da decisão (``info["slot_type"]``) e os slots
    TDD sem DL simulados antes da próxima decisão (``info["skipped_slots"]``).
    """
    from vektorran.rl.actions import pf_rows
    from vektorran.rl.evaluation import _actor
    from vektorran.rl.harness import bench_env

    if isinstance(model, str | Path):
        model = Path(model)
        run = run or model.parent
        meta = read_run(run)["meta"]
        policy = _load(model, meta)
    else:
        meta = read_run(run)["meta"] if run else {}
        policy = model
    bench, env_cfg, short = _project(Path(run or "."), meta)
    env = bench_env(bench, env_cfg, **({**short, "episode_slots": max(slots, short.get("episode_slots", 0))}))
    core = env.unwrapped.core
    act = _actor(policy, env.unwrapped)
    obs, info = env.reset(seed=int(seed))
    u_max, n_rb = core.u_max, core.info.n_rb
    owner = np.full((slots, n_rb), -1, dtype=np.int64)
    action = np.full((slots, u_max), np.nan)
    pf = np.full((slots, u_max), np.nan)
    valid = np.zeros((slots, u_max), dtype=bool)
    ue_ids = np.full((slots, u_max), -1, dtype=np.int64)
    reward = np.full(slots, np.nan)
    skipped = np.zeros(slots, dtype=np.int64)
    slot_type: list[str] = []
    t = 0
    for t in range(slots):
        view = core.views[0]
        ids = np.asarray(info.get("ue_ids", view.ues)).reshape(-1)[:u_max]
        a = np.asarray(act(obs), dtype=float).reshape(-1)
        if a.size == u_max:
            action[t] = a
        valid[t], ue_ids[t] = ids >= 0, ids
        slot_type.append(str(info.get("slot_type", "F")))
        if view.valid.any():
            pf[t, view.valid] = pf_rows(core.ctx, view.members).mean(axis=1)
        obs, r, term, trunc, info = env.step(a.reshape(env.action_space.shape) if a.size else a)
        reward[t] = float(r)
        skipped[t] = int(info.get("skipped_slots", 0))
        slot_of = {int(u): i for i, u in enumerate(ids) if u >= 0}
        own = np.asarray(info.get("rb_owner", np.full(n_rb, -1))).reshape(-1)[:n_rb]
        owner[t] = [slot_of.get(int(u), -1) if u >= 0 else -1 for u in own]
        if term or trunc:
            t += 1
            break
    else:
        t = slots
    return {"owner": owner[:t], "action": action[:t], "pf": pf[:t], "valid": valid[:t], "ue": ue_ids[:t],
            "reward": reward[:t], "slot_type": slot_type[:t], "skipped": skipped[:t], "u_max": u_max,
            "n_rb": n_rb, "bench": bench}  # fmt: skip
