"""Program database of the design loops: programs, scores, lineage, cached baselines (SQLite).

One file per run (``<run>/programs.sqlite``). Every candidate is stored — accepted, rejected by the static
check, failed in the sandbox or duplicated — with its source, parents, operator (``seed``, ``mutation``,
``crossover``, ``sample``), score, metrics and the model that wrote it. A loop started again on the same
file resumes where it stopped (same configuration required). No credentials are ever stored: the LLM
column holds ``provider:model`` and a sanitized ``base_url`` only.

PT-BR: Banco de programas dos laços de projeto: programas, notas, linhagem, referências em cache (SQLite).

Um arquivo por execução (``<run>/programs.sqlite``). Todo candidato é guardado — aceito, rejeitado pela
verificação estática, com falha no sandbox ou duplicado — com o seu código, pais, operador (``seed``,
``mutation``, ``crossover``, ``sample``), nota, métricas e o modelo que o escreveu. Um laço iniciado de novo no
mesmo arquivo retoma de onde parou (mesma configuração exigida). Nenhuma credencial é guardada: a coluna do LLM
tem apenas ``provedor:modelo`` e uma ``base_url`` sanitizada.
"""

from __future__ import annotations

import json
import math
import sqlite3
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["ProgramDB", "ProgramRecord"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS programs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    hash TEXT NOT NULL,
    kind TEXT NOT NULL,
    generation INTEGER NOT NULL,
    parents TEXT NOT NULL,
    operator TEXT NOT NULL,
    name TEXT NOT NULL,
    source TEXT NOT NULL,
    status TEXT NOT NULL,
    score REAL,
    metrics TEXT NOT NULL,
    error TEXT,
    reflection TEXT,
    llm TEXT NOT NULL,
    created REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS programs_hash ON programs (hash);
CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

#: Statuses: ``ok`` (evaluated), ``rejected`` (static check / contracts), ``failed`` (sandbox or evaluation
#: error), ``duplicate`` (same normalized AST as an earlier program), ``no_code`` (no code block in the reply).
#: PT-BR: Estados: ``ok`` (avaliado), ``rejected`` (verificação estática / contratos), ``failed`` (erro no sandbox
#: ou na avaliação), ``duplicate`` (mesma AST normalizada de um programa anterior), ``no_code`` (resposta sem bloco
#: de código).
STATUSES = ("ok", "rejected", "failed", "duplicate", "no_code")


@dataclass
class ProgramRecord:
    """One row of the ``programs`` table.

    PT-BR: Uma linha da tabela ``programs``.
    """

    id: int
    hash: str
    kind: str
    generation: int
    parents: list[int]
    operator: str
    name: str
    source: str
    status: str
    score: float | None
    metrics: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    reflection: str | None = None
    llm: str = ""
    created: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _finite(x: float | None) -> float | None:
    return None if x is None or not math.isfinite(float(x)) else float(x)


class ProgramDB:
    """SQLite store of one design run (see module docstring).

    PT-BR: Armazenamento SQLite de uma execução de projeto (ver a docstring do módulo).
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(str(self.path))
        self._con.executescript(_SCHEMA)
        self._con.commit()

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> ProgramDB:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ meta
    def get_meta(self, key: str, default: Any = None) -> Any:
        row = self._con.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return default if row is None else json.loads(row[0])

    def set_meta(self, key: str, value: Any) -> None:
        self._con.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, json.dumps(value, default=str)),
        )
        self._con.commit()

    def bind(self, loop: str, config: Mapping[str, Any]) -> bool:
        """Attach the run to ``loop`` + ``config``; ``True`` when resuming an existing run.

        Raises ``ValueError`` if the file belongs to another loop or to a different configuration.

        PT-BR: Associa a execução a ``loop`` + ``config``; ``True`` ao retomar uma execução existente. Levanta
        ``ValueError`` se o arquivo pertence a outro laço ou a uma configuração diferente.
        """
        cfg = json.loads(json.dumps(dict(config), default=str))
        old_loop, old_cfg = self.get_meta("loop"), self.get_meta("config")
        if old_loop is None:
            self.set_meta("loop", loop)
            self.set_meta("config", cfg)
            self.set_meta("created", time.time())
            return False
        if old_loop != loop:
            raise ValueError(f"{self.path} belongs to a {old_loop!r} run, not {loop!r}")
        if old_cfg != cfg:
            diff = sorted(k for k in set(cfg) | set(old_cfg or {}) if (old_cfg or {}).get(k) != cfg.get(k))
            raise ValueError(f"{self.path}: configuration differs from the stored run ({', '.join(diff)})")
        return True

    def add_usage(self, usage: Mapping[str, Any]) -> dict[str, Any]:
        """Add one invocation's LLM usage to the cumulative totals; returns them.

        PT-BR: Soma o uso de LLM de uma invocação aos totais acumulados; retorna-os.
        """
        tot = dict(self.get_meta("usage", {}) or {})
        for k in ("calls", "tokens"):
            tot[k] = int(tot.get(k, 0)) + int(usage.get(k, 0))
        tot["elapsed_s"] = round(float(tot.get("elapsed_s", 0.0)) + float(usage.get("elapsed_s", 0.0)), 3)
        tot["invocations"] = int(tot.get("invocations", 0)) + 1
        self.set_meta("usage", tot)
        return tot

    # ------------------------------------------------------------------ programs / programas
    def add(
        self,
        *,
        kind: str,
        source: str,
        hash: str,
        status: str,
        name: str = "",
        generation: int = 0,
        parents: Sequence[int] = (),
        operator: str = "sample",
        score: float | None = None,
        metrics: Mapping[str, Any] | None = None,
        error: str | None = None,
        reflection: str | None = None,
        llm: str = "",
    ) -> int:
        if status not in STATUSES:
            raise ValueError(f"unknown status {status!r}")
        cur = self._con.execute(
            "INSERT INTO programs (hash, kind, generation, parents, operator, name, source, status, score, metrics,"
            " error, reflection, llm, created) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                hash,
                kind,
                int(generation),
                json.dumps([int(p) for p in parents]),
                operator,
                name,
                source,
                status,
                _finite(score),
                json.dumps(dict(metrics or {}), default=str),
                None if error is None else str(error)[:4000],
                reflection,
                llm,
                time.time(),
            ),
        )
        self._con.commit()
        return int(cur.lastrowid or 0)

    def update(self, pid: int, **fields: Any) -> None:
        allowed = {"status", "score", "metrics", "error", "reflection", "name"}
        bad = set(fields) - allowed
        if bad:
            raise ValueError(f"cannot update {sorted(bad)}")
        for k, v in fields.items():
            if k == "metrics":
                v = json.dumps(dict(v), default=str)
            elif k == "score":
                v = _finite(v)
            self._con.execute(f"UPDATE programs SET {k} = ? WHERE id = ?", (v, int(pid)))
        self._con.commit()

    def _rows(self, where: str = "", args: Sequence[Any] = (), order: str = "id") -> Iterator[ProgramRecord]:
        sql = "SELECT * FROM programs" + (f" WHERE {where}" if where else "") + f" ORDER BY {order}"
        cols = [d[1] for d in self._con.execute("PRAGMA table_info(programs)").fetchall()]
        for row in self._con.execute(sql, tuple(args)).fetchall():
            d = dict(zip(cols, row, strict=True))
            d["parents"] = json.loads(d["parents"])
            d["metrics"] = json.loads(d["metrics"])
            yield ProgramRecord(**d)

    def get(self, pid: int) -> ProgramRecord:
        for r in self._rows("id = ?", (int(pid),)):
            return r
        raise KeyError(pid)

    def all(self, kind: str | None = None) -> list[ProgramRecord]:
        return list(self._rows("kind = ?", (kind,)) if kind else self._rows())

    def top(self, k: int, kind: str | None = None) -> list[ProgramRecord]:
        """Best ``k`` evaluated programs (status ``ok``), highest score first.

        PT-BR: Os ``k`` melhores programas avaliados (estado ``ok``), maior pontuação primeiro.
        """
        where, args = "status = 'ok' AND score IS NOT NULL", []
        if kind:
            where += " AND kind = ?"
            args.append(kind)
        return list(self._rows(where, args, "score DESC, id ASC"))[: max(0, int(k))]

    def best(self, kind: str | None = None) -> ProgramRecord | None:
        t = self.top(1, kind)
        return t[0] if t else None

    def find_hash(self, h: str) -> ProgramRecord | None:
        for r in self._rows("hash = ? AND status != 'duplicate'", (h,)):
            return r
        return None

    def count(self, kind: str | None = None, operators: Sequence[str] | None = None) -> int:
        n = 0
        for r in self.all(kind):
            if operators is None or r.operator in operators:
                n += 1
        return n

    # ------------------------------------------------------------------ cache
    def cache_get(self, key: str) -> Any:
        row = self._con.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
        return None if row is None else json.loads(row[0])

    def cache_set(self, key: str, value: Any) -> None:
        self._con.execute(
            "INSERT INTO cache (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, json.dumps(value, default=str)),
        )
        self._con.commit()

    # ------------------------------------------------------------------ export
    def to_json(self) -> dict[str, Any]:
        """Everything as plain JSON (``vektor llm show --json``).

        PT-BR: Tudo como JSON simples (``vektor llm show --json``).
        """
        meta = {k: json.loads(v) for k, v in self._con.execute("SELECT key, value FROM meta").fetchall()}
        return {"meta": meta, "programs": [r.to_dict() for r in self.all()]}
