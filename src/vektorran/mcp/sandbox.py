"""Static checks and sandboxed contract tests for (LLM-)generated components (llm_mcp.md §3, §5).

* :func:`check_source` — AST verification before anything is imported: imports only from an
  allowlist, no ``open``/``exec``/``eval``/``compile``/``__import__``/..., no dunder attribute
  access (except ``__init__``), size limit.
* :func:`run_contracts_sandboxed` — runs ``python -I -m vektorran.mcp.sandbox`` in a temporary
  working directory with a timeout, sockets disabled and (POSIX) CPU/memory rlimits; returns
  the contract report as JSON. (Windows: no Job Object limits yet — timeout only.)

PT-BR: Verificações estáticas e testes de contrato isolados para componentes gerados (por LLM) (llm_mcp.md §3, §5).

* :func:`check_source` — verificação de AST antes de qualquer import: imports só de uma lista permitida, sem
  ``open``/``exec``/``eval``/``compile``/``__import__``/..., sem acesso a atributos dunder (exceto
  ``__init__``), limite de tamanho.
* :func:`run_contracts_sandboxed` — roda ``python -I -m vektorran.mcp.sandbox`` num diretório de trabalho
  temporário com timeout, sockets desabilitados e (POSIX) rlimits de CPU/memória; devolve o relatório de
  contrato como JSON. (Windows: ainda sem limites de Job Object — só timeout.)
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ALLOWED_IMPORTS = (
    "__future__",
    "numpy",
    "scipy",
    "math",
    "typing",
    "dataclasses",
    "pydantic",
    "vektorran",
    "collections",
    "functools",
    "itertools",
    "enum",
)
FORBIDDEN_NAMES = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "__import__",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "breakpoint",
        "input",
        "memoryview",
    }
)
ALLOWED_DUNDERS = frozenset({"__init__"})


def check_source(source: str, max_lines: int = 400) -> list[str]:
    """Problems found in ``source`` (empty list = accepted).

    PT-BR: Problemas encontrados em ``source`` (lista vazia = aceito).
    """
    problems: list[str] = []
    n_lines = source.count("\n") + 1
    if n_lines > max_lines:
        problems.append(f"too long: {n_lines} lines > {max_lines}")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [*problems, f"syntax error: {exc}"]

    def allowed(mod: str) -> bool:
        return any(mod == a or mod.startswith(a + ".") for a in ALLOWED_IMPORTS)

    for node in ast.walk(tree):
        line = getattr(node, "lineno", "?")
        if isinstance(node, ast.Import):
            for a in node.names:
                if not allowed(a.name):
                    problems.append(f"line {line}: import of {a.name!r} not allowed")
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                problems.append(f"line {line}: relative imports not allowed")
            elif not allowed(node.module or ""):
                problems.append(f"line {line}: import from {node.module!r} not allowed")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"line {line}: use of {node.id!r} not allowed")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr not in ALLOWED_DUNDERS:
            problems.append(f"line {line}: dunder attribute {node.attr!r} not allowed")
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value.startswith("__")
            and (node.value.endswith("__") and node.value not in ALLOWED_DUNDERS)
        ):
            problems.append(f"line {line}: dunder string {node.value!r} not allowed")
    return problems


def run_contracts_sandboxed(kind: str, name: str, module_path: str | Path | None, timeout_s: float = 120.0) -> dict:
    """Run the contract tests of ``kind/name`` (after importing ``module_path``) in a subprocess.

    PT-BR: Roda os testes de contrato de ``kind/name`` (após importar ``module_path``) num subprocesso.
    """
    cmd = [sys.executable, "-I", "-m", "vektorran.mcp.sandbox", kind, name]
    if module_path is not None:
        cmd.append(str(Path(module_path).resolve()))
    env = {k: v for k, v in os.environ.items() if k.upper() in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "HOME")}
    env["VEKTORRAN_SANDBOX"] = "1"
    with tempfile.TemporaryDirectory(prefix="vektor_sandbox_") as tmp:
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, cwd=tmp, env=env)
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"timeout after {timeout_s:.0f} s", "results": []}
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    if proc.returncode not in (0, 1) or not lines:
        return {"ok": False, "error": (proc.stderr or proc.stdout)[-2000:], "results": []}
    return json.loads(lines[-1])


def _child(argv: list[str]) -> int:  # pragma: no cover - runs in the subprocess
    import socket

    def _no_net(*_a: Any, **_k: Any) -> Any:
        raise PermissionError("network access is disabled in the sandbox")

    socket.socket = _no_net  # type: ignore[assignment,misc]
    socket.create_connection = _no_net  # type: ignore[assignment]
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (300, 300))
        resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    except (ImportError, ValueError, OSError):
        pass
    kind, name = argv[0], argv[1]
    from vektorran.core import registry
    from vektorran.testing.contracts import run_contracts

    try:
        if len(argv) > 2:
            registry.import_path(argv[2])
        results = run_contracts(kind, name)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}", "results": []}))
        return 1
    failed = [r for r in results if not r.passed and r.severity == "required"]
    out = {
        "ok": not failed,
        "passed": sum(r.passed for r in results),
        "failed": len(failed),
        "warnings": sum((not r.passed and r.severity != "required") for r in results),
        "results": [
            {"check": r.check, "passed": r.passed, "severity": r.severity, "message": r.message, "params": r.params}
            for r in results
        ],
    }
    print(json.dumps(out, default=str))
    return 0 if not failed else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(_child(sys.argv[1:]))
