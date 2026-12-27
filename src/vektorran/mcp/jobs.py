"""Asynchronous simulation jobs of the MCP server (one job = one tool call: run/compare/sweep).

PT-BR: Jobs assíncronos de simulação do servidor MCP (um job = uma chamada de ferramenta: run/compare/sweep).
"""

from __future__ import annotations

import functools
import json
import secrets
import threading
import time
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vektorran.studies.runner import StudyResult, Variant, execute_job, make_executor


@dataclass
class Job:
    run_id: str
    tool: str
    scenario: str
    variants: list[Variant]
    seeds: list[int]
    baseline: str | None
    folder: Path
    inputs: dict[str, Any]
    futures: list[Future] = field(default_factory=list)
    records: list[dict[str, Any] | None] = field(default_factory=list)
    created: float = field(default_factory=time.time)
    finished: float | None = None
    cancelled: bool = False

    @property
    def n_total(self) -> int:
        return len(self.futures)

    @property
    def n_done(self) -> int:
        return sum(r is not None for r in self.records)

    @property
    def status(self) -> str:
        if self.cancelled:
            return "cancelled"
        if self.n_done < self.n_total or self.finished is None:
            return "running" if any(f.running() or f.done() for f in self.futures) else "queued"
        return self.final_status()

    def final_status(self) -> str:
        return "failed" if all(r is not None and "error" in r for r in self.records) else "done"

    def result(self) -> StudyResult:
        runs = [r for r in self.records if r is not None]
        return StudyResult(self.scenario, self.variants, self.seeds, runs, self.baseline)


class JobManager:
    """Queue of simulation runs executed in a spawn process pool (``mode="process"``) or in
    threads (``mode="thread"``, used by tests and small hosts).

    PT-BR: Fila de execuções de simulação executadas num pool de processos spawn (``mode="process"``) ou em threads
    (``mode="thread"``, usado por testes e hosts pequenos).
    """

    def __init__(self, runs_dir: Path, max_workers: int = 2, mode: str = "process"):
        self.runs_dir = Path(runs_dir)
        self.max_workers = max(1, int(max_workers))
        self.mode = mode
        self.jobs: dict[str, Job] = {}
        self.cpu_used_s = 0.0
        self._ex: Executor | None = None
        self._lock = threading.Lock()

    @property
    def executor(self) -> Executor:
        if self._ex is None:
            self._ex = (
                make_executor(self.max_workers) if self.mode == "process" else ThreadPoolExecutor(self.max_workers)
            )
        return self._ex

    def shutdown(self) -> None:
        if self._ex is not None:
            self._ex.shutdown(wait=False, cancel_futures=True)
            self._ex = None

    def new_id(self, tool: str) -> str:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        return f"{tool}-{stamp}-{secrets.token_hex(3)}"

    def active(self) -> int:
        return sum(j.status in ("queued", "running") for j in self.jobs.values())

    def submit(self, job: Job, study_jobs: list[dict[str, Any]]) -> Job:
        job.folder.mkdir(parents=True, exist_ok=True)
        (job.folder / "job.json").write_text(
            json.dumps(
                {
                    "run_id": job.run_id,
                    "origin": "mcp",
                    "tool": job.tool,
                    "input": job.inputs,
                    "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        job.records = [None] * len(study_jobs)
        self.jobs[job.run_id] = job
        for i, sj in enumerate(study_jobs):
            fut = self.executor.submit(execute_job, sj)
            fut.add_done_callback(functools.partial(self._done, job, i))
            job.futures.append(fut)
        return job

    def _done(self, job: Job, i: int, fut: Future) -> None:
        if fut.cancelled():
            rec: dict[str, Any] = {"label": "?", "seed": -1, "error": "cancelled"}
        else:
            exc = fut.exception()
            rec = fut.result() if exc is None else {"label": "?", "seed": -1, "error": repr(exc)}
        with self._lock:
            job.records[i] = rec
            self.cpu_used_s += float(rec.get("wall_s", 0.0))
            if job.n_done == job.n_total and job.finished is None:
                self._persist(job)
                job.finished = time.time()  # set last: `wait` returns once results are on disk
                # PT: definido por último: `wait` retorna assim que os resultados estão no disco

    def _persist(self, job: Job) -> None:
        try:
            res = job.result()
            if res.runs and all(r.get("label") != "?" for r in res.runs):
                data = res.to_dict()
            else:
                data = {"runs": [r for r in job.records if r is not None]}
            data.update(run_id=job.run_id, status="cancelled" if job.cancelled else job.final_status(), origin="mcp")
            (job.folder / "summary.json").write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        except Exception:  # pragma: no cover - persisting must never kill the callback thread
            pass

    def wait(self, run_id: str, timeout: float) -> Job:
        job = self.jobs[run_id]
        deadline = time.time() + timeout
        while job.finished is None and time.time() < deadline and not job.cancelled:
            time.sleep(0.05)
        return job

    def cancel(self, run_id: str) -> Job:
        job = self.jobs[run_id]
        n = sum(f.cancel() for f in job.futures)
        job.cancelled = n > 0 or job.n_done < job.n_total
        return job
