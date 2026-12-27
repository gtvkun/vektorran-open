"""Checks and isolated execution for untrusted (e.g. LLM-generated) components (llm_mcp.md §3, §5).

Threat model: the MCP client is an LLM that may be prompt-injected, so every workspace
component is hostile code. Two layers:

1. :func:`check_source` — static AST check before anything is written or imported. It is
   **defense in depth, not the boundary**: an allowlist of a dynamic language cannot be complete.
   It blocks the escape paths we know about (``vektorran.core.registry.import_path``,
   ``numpy.load``/``save``/``ctypeslib``, ``scipy.io``, module objects re-exported by our own
   modules, string annotations that pydantic would ``eval``, private attributes, ...).
2. :func:`run_sandboxed` — **the boundary**: workspace code is only ever imported in a separate
   ``python -I`` process with a minimal environment (no inherited secrets, ``stdin`` closed),
   a temporary working directory, a timeout, CPU/memory limits (POSIX ``rlimit``; Windows Job
   Object, which also forbids child processes) and an audit hook (PEP 578) that blocks process
   creation, networking, ``ctypes`` and file access outside the allowed folders. The MCP server
   process never imports workspace code.

Residual risk (see docs/mcp.md): the child runs as the same OS user; an audit hook is not a
kernel sandbox, and a bug in a C extension can bypass it. For untrusted clients run the server
in a container/VM or as an unprivileged user.

PT-BR: Verificações e execução isolada para componentes não confiáveis (p.ex. gerados por LLM) (llm_mcp.md §3,
§5).

Modelo de ameaça: o cliente MCP é um LLM que pode sofrer injeção de prompt, então todo componente do workspace é
código hostil. Duas camadas:

1. :func:`check_source` — verificação estática de AST antes de qualquer escrita ou import. É **defesa em
   profundidade, não a fronteira**: uma lista permitida de uma linguagem dinâmica não tem como ser completa. Ela
   bloqueia as rotas de fuga conhecidas (``vektorran.core.registry.import_path``, ``numpy.load``/``save``/
   ``ctypeslib``, ``scipy.io``, objetos de módulo reexportados pelos nossos módulos, anotações em string que o
   pydantic avaliaria com ``eval``, atributos privados, ...).
2. :func:`run_sandboxed` — **a fronteira**: código do workspace é importado apenas num processo ``python -I``
   separado, com ambiente mínimo (sem segredos herdados, ``stdin`` fechado), diretório de trabalho temporário,
   timeout, limites de CPU/memória (``rlimit`` no POSIX; Job Object no Windows, que também proíbe processos
   filhos) e um audit hook (PEP 578) que bloqueia criação de processos, rede, ``ctypes`` e acesso a arquivos
   fora das pastas permitidas. O processo do servidor MCP nunca importa código do workspace.

Risco residual (ver docs/mcp.md): o filho executa como o mesmo usuário do SO; um audit hook não é um sandbox de
kernel, e um bug numa extensão C pode contorná-lo. Para clientes não confiáveis execute o servidor num
contêiner/VM ou como um usuário sem privilégios.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import types
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

# ============================================================================ static check / verificação estática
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
#: Submodules that are never importable, even below an allowed package (file I/O, native code,
#: code loading, our own tooling).
# PT: submódulos nunca importáveis, mesmo abaixo de um pacote permitido (E/S de arquivos, código nativo,
# PT: carregamento de código, as nossas ferramentas).
DENIED_MODULES = (
    "numpy.lib",
    "numpy.ctypeslib",
    "numpy.f2py",
    "numpy.distutils",
    "numpy.testing",
    "scipy.io",
    "scipy.datasets",
    "scipy.misc",
    "pydantic.v1",
    "vektorran.__main__",
    "vektorran.cli",
    "vektorran.mcp",
    "vektorran.gui",
    "vektorran.studies",
    "vektorran.testing",
    "vektorran.core.config",
    "vektorran.core.engine",
    "vektorran.core.results",
    "vektorran.rl.bench",
    "vektorran.rl.core",
    "vektorran.rl.dataset",
    "vektorran.rl.debug",
    "vektorran.rl.env",
    "vektorran.rl.evaluation",
    "vektorran.rl.export",
    "vektorran.rl.harness",
    "vektorran.rl.monitor",
    "vektorran.rl.onnx_scheduler",
    "vektorran.rl.parallel",
    "vektorran.rl.sb3",
    "vektorran.phy.prediction.dataset",
    "vektorran.phy.prediction.evaluation",
    "vektorran.phy.prediction.training",
    # LLM design loops: only ``vektorran.llm.program`` (the public API of evolved programs) is importable
    # PT: laços de projeto com LLM: apenas ``vektorran.llm.program`` (a API pública dos programas evoluídos) é
    # PT: importável
    "vektorran.llm.client",
    "vektorran.llm.codegen",
    "vektorran.llm.db",
    "vektorran.llm.evolve",
    "vektorran.llm.mock",
    "vektorran.llm.prompts",
    "vektorran.llm.reward",
    "vektorran.llm.sandbox_ops",
)
#: Names importable from ``vektorran.core.registry`` (``import_path``/``load_plugins`` run code).
# PT: nomes importáveis de ``vektorran.core.registry`` (``import_path``/``load_plugins`` executam código).
REGISTRY_NAMES = frozenset({"register", "get", "create", "get_card", "catalog", "canonical_name", "kinds"})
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
        "help",
        "exit",
        "quit",
    }
)
#: Attribute names never accessible (file I/O, code loading, module objects, frames).
# PT: nomes de atributo nunca acessíveis (E/S de arquivos, carregamento de código, objetos de módulo, frames).
FORBIDDEN_ATTRS = frozenset(
    {
        # code loading
        # PT: carregamento de código
        "import_path",
        "load_plugins",
        "import_module",
        "import_string",
        "ImportString",
        "exec_module",
        "load_module",
        "LowLevelCallable",
        "get_type_hints",
        "ForwardRef",
        # modules reachable as attributes
        # PT: módulos alcançáveis como atributos
        "os",
        "sys",
        "io",
        "subprocess",
        "importlib",
        "builtins",
        "ctypes",
        "ctypeslib",
        "socket",
        "shutil",
        "pathlib",
        "pickle",
        "marshal",
        "yaml",
        "json",
        "registry",
        "config",
        "engine",
        "lib",
        "f2py",
        "distutils",
        "testing",
        "datasets",
        "misc",
        "v1",
        # file I/O
        # PT: E/S de arquivos
        "Path",
        "load",
        "loads",
        "save",
        "savez",
        "savez_compressed",
        "savetxt",
        "loadtxt",
        "genfromtxt",
        "fromfile",
        "tofile",
        "fromregex",
        "memmap",
        "DataSource",
        "dump",
        "dumps",
        "read_text",
        "read_bytes",
        "write_text",
        "write_bytes",
        "unlink",
        "rmdir",
        "system",
        "popen",
        # frames and code objects
        # PT: frames e objetos de código
        "f_globals",
        "f_locals",
        "f_builtins",
        "f_back",
        "f_code",
        "gi_frame",
        "gi_code",
        "cr_frame",
        "cr_code",
        "ag_frame",
        "tb_frame",
        "tb_next",
        "co_code",
    }
)
ALLOWED_DUNDERS = frozenset({"__init__"})
#: Receivers whose private (``_x``) attributes may be used.
# PT: receptores cujos atributos privados (``_x``) podem ser usados.
_PRIVATE_OK = frozenset({"self", "cls"})


def _module_allowed(mod: str) -> str | None:
    """``None`` if ``mod`` may be imported, else the reason.

    PT-BR: ``None`` se ``mod`` pode ser importado, senão o motivo.
    """
    if not any(mod == a or mod.startswith(a + ".") for a in ALLOWED_IMPORTS):
        return "not allowed"
    if any(part.startswith("_") for part in mod.split(".")[1:]):
        return "private module"
    if any(mod == d or mod.startswith(d + ".") for d in DENIED_MODULES):
        return "denied module"
    return None


def _check_vektorran_name(mod: str, name: str) -> str | None:
    """Inspect ``from <vektorran module> import <name>`` (our own, trusted, code is imported here).

    PT-BR: Inspeciona ``from <módulo vektorran> import <name>`` (o nosso próprio código, confiável, é importado
    aqui).
    """
    if mod == "vektorran.core.registry" and name not in REGISTRY_NAMES:
        return f"only {sorted(REGISTRY_NAMES)} may be imported from vektorran.core.registry"
    try:
        obj = getattr(importlib.import_module(mod), name)
    except (ImportError, AttributeError) as exc:
        return f"cannot import {name!r} from {mod!r}: {exc}"
    if isinstance(obj, types.ModuleType):
        return "importing a module object is not allowed (import classes/functions by name)"
    origin = getattr(obj, "__module__", None) or mod
    if origin != mod and _module_allowed(origin):
        return f"{name!r} comes from {origin!r}, which is not allowed"
    if origin == "vektorran.core.registry" and name not in REGISTRY_NAMES:
        return f"{name!r} (from vektorran.core.registry) is not allowed"
    return None


def _check_tree(tree: ast.AST, problems: list[str], where: str = "", depth: int = 0) -> None:
    for node in ast.walk(tree):
        line = f"line {getattr(node, 'lineno', '?')}{where}"
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] == "vektorran":
                    problems.append(f"{line}: use `from vektorran.<module> import <Name>`, not `import {a.name}`")
                elif why := _module_allowed(a.name):
                    problems.append(f"{line}: import of {a.name!r} {why}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:
                problems.append(f"{line}: relative imports not allowed")
            elif why := _module_allowed(mod):
                problems.append(f"{line}: import from {mod!r} {why}")
            else:
                for a in node.names:
                    why = _check_from_name(mod, a.name)
                    if why:
                        problems.append(f"{line}: {why}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"{line}: use of {node.id!r} not allowed")
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("__") and attr not in ALLOWED_DUNDERS:
                problems.append(f"{line}: dunder attribute {attr!r} not allowed")
            elif attr in FORBIDDEN_ATTRS:
                problems.append(f"{line}: attribute {attr!r} not allowed")
            elif attr.startswith("_") and not attr.startswith("__") and not _private_ok(node.value):
                problems.append(f"{line}: private attribute {attr!r} not allowed (only on self/cls)")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
            if "__" in text and text not in ALLOWED_DUNDERS:
                problems.append(f"{line}: string containing '__' not allowed")
            elif depth < 2 and len(text) < 2000:
                # strings may be evaluated later (pydantic/typing forward references): check them as code
                # PT: strings podem ser avaliadas depois (referências adiantadas de pydantic/typing): verificá-las
                # PT: como código
                try:
                    sub = ast.parse(text.strip(), mode="eval")
                except (SyntaxError, ValueError):
                    continue
                _check_tree(sub, problems, f"{where} (inside a string)", depth + 1)


def _check_from_name(mod: str, name: str) -> str | None:
    """Reason why ``from mod import name`` is rejected (``None`` = accepted).

    PT-BR: Motivo pelo qual ``from mod import name`` é rejeitado (``None`` = aceito).
    """
    if name == "*":
        return "`import *` not allowed"
    if mod == "__future__":
        return None
    if name.startswith("_"):
        return f"private name {name!r} not allowed"
    if name in FORBIDDEN_ATTRS or name in FORBIDDEN_NAMES:
        return f"import of {name!r} not allowed"
    if _is_submodule(mod, name):
        why = _module_allowed(f"{mod}.{name}")
        if why:
            return f"import of {mod}.{name} {why}"
    if mod.split(".")[0] == "vektorran":
        return _check_vektorran_name(mod, name)
    return None


def _is_submodule(mod: str, name: str) -> bool:
    try:
        return importlib.util.find_spec(f"{mod}.{name}") is not None
    except (ImportError, ValueError, AttributeError):
        return False


def _private_ok(value: ast.expr) -> bool:
    if isinstance(value, ast.Name) and value.id in _PRIVATE_OK:
        return True
    return isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "super"


def check_source(source: str, max_lines: int = 400) -> list[str]:
    """Problems found in ``source`` (empty list = accepted). Defense in depth only (module docstring).

    PT-BR: Problemas encontrados em ``source`` (lista vazia = aceito). Apenas defesa em profundidade (docstring do
    módulo).
    """
    problems: list[str] = []
    n_lines = source.count("\n") + 1
    if n_lines > max_lines:
        problems.append(f"too long: {n_lines} lines > {max_lines}")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [*problems, f"syntax error: {exc}"]
    _check_tree(tree, problems)
    return list(dict.fromkeys(problems))


# ============================================================================ subprocess sandbox / subprocesso
#: Environment variables passed to the child (everything else, e.g. API keys and tokens, is dropped).
# PT: variáveis de ambiente passadas ao filho (todo o resto, p.ex. chaves de API e tokens, é descartado).
_ENV_KEEP = ("PATH", "SYSTEMROOT", "WINDIR", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "LANG", "LC_ALL")
DEFAULT_MEMORY_BYTES = 4 << 30


class SandboxError(RuntimeError):
    """The sandboxed child failed to produce a result (crash, timeout, limit).

    PT-BR: O filho isolado não produziu um resultado (falha, timeout, limite).
    """


def child_env(tmp: str | Path) -> dict[str, str]:
    """Minimal environment for the child: no tokens/keys/home directories are inherited.

    PT-BR: Ambiente mínimo para o filho: nenhum token/chave/diretório home é herdado.
    """
    env = {k: v for k, v in os.environ.items() if k.upper() in _ENV_KEEP}
    env.update(
        TEMP=str(tmp),
        TMP=str(tmp),
        TMPDIR=str(tmp),
        HOME=str(tmp),
        USERPROFILE=str(tmp),
        VEKTORRAN_SANDBOX="1",
        PYTHONIOENCODING="utf-8",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    if sys.platform == "win32":
        env["VEKTORRAN_SANDBOX_JOB"] = "1"
    return env


def _windows_job(proc: subprocess.Popen, memory_bytes: int, cpu_s: float) -> Any:  # pragma: no cover - Windows
    """Put ``proc`` in a Job Object: memory and CPU-time limits, no child processes, killed on close.

    PT-BR: Coloca ``proc`` num Job Object: limites de memória e tempo de CPU, sem processos filhos, morto ao
    fechar.
    """
    if sys.platform != "win32":  # only called on Windows / PT: só chamada no Windows
        raise OSError("Job Objects exist only on Windows")
    import ctypes
    from ctypes import wintypes

    class _Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _Io(ctypes.Structure):
        _fields_ = [
            (n, ctypes.c_ulonglong)
            for n in ("Read", "Write", "Other", "ReadBytes", "WriteBytes", "OtherBytes")  # IO_COUNTERS
            # PT: IO_COUNTERS
        ]

    class _Extended(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _Basic),
            ("IoInfo", _Io),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = k32.CreateJobObjectW(None, None)
    if not job:
        raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")
    info = _Extended()
    # PROCESS_TIME | ACTIVE_PROCESS | PROCESS_MEMORY | DIE_ON_UNHANDLED_EXCEPTION | KILL_ON_JOB_CLOSE
    # PT: limite de tempo de CPU, de processos ativos e de memória; morre em exceção não tratada e ao fechar o job
    info.BasicLimitInformation.LimitFlags = 0x2 | 0x8 | 0x100 | 0x400 | 0x2000
    info.BasicLimitInformation.PerProcessUserTimeLimit = int(cpu_s * 10_000_000)  # 100 ns units
    # PT: unidades de 100 ns
    info.BasicLimitInformation.ActiveProcessLimit = 1
    info.ProcessMemoryLimit = int(memory_bytes)
    if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
        k32.CloseHandle(job)
        raise OSError(ctypes.get_last_error(), "SetInformationJobObject failed")
    # mypy: Popen._handle is a private Windows attribute, absent from the stubs (unchecked on other platforms)
    # PT: mypy: Popen._handle é um atributo privado do Windows, ausente dos stubs (não verificado em outras plataformas)
    if not k32.AssignProcessToJobObject(job, int(proc._handle)):  # type: ignore[attr-defined, unused-ignore]
        k32.CloseHandle(job)
        raise OSError(ctypes.get_last_error(), "AssignProcessToJobObject failed")
    return (k32, job)


def run_sandboxed(
    op: str,
    payload: Mapping[str, Any],
    timeout_s: float = 120.0,
    *,
    read_roots: Iterable[str | Path] = (),
    write_roots: Iterable[str | Path] = (),
    memory_bytes: int = DEFAULT_MEMORY_BYTES,
) -> dict[str, Any]:
    """Run ``op`` of :func:`_child` on ``payload`` in an isolated ``python -I`` process; returns its JSON result.

    ``read_roots``/``write_roots``: extra folders the child may read/write (the Python installation and
    its own temporary folder are always readable). Raises :class:`SandboxError` on crash/timeout.

    PT-BR: Executa ``op`` de :func:`_child` sobre ``payload`` num processo ``python -I`` isolado; retorna o seu
    resultado JSON.

    ``read_roots``/``write_roots``: pastas extras que o filho pode ler/escrever (a instalação do Python e a sua
    própria pasta temporária são sempre legíveis). Levanta :class:`SandboxError` em falha/timeout.
    """
    with tempfile.TemporaryDirectory(prefix="vektor_sandbox_") as base:
        work = Path(base) / "work"  # child's cwd/TEMP (writable)
        # PT: cwd/TEMP do filho (gravável)
        io_dir = Path(base) / "io"  # payload/result: opened by trusted code only
        # PT: payload/resultado: abertos apenas por código confiável
        work.mkdir()
        io_dir.mkdir()
        spec = {
            "op": op,
            "payload": dict(payload),
            "read_roots": [str(Path(p).resolve()) for p in read_roots],
            "write_roots": [str(work.resolve())] + [str(Path(p).resolve()) for p in write_roots],
            "cpu_s": float(timeout_s),
            "memory_bytes": int(memory_bytes),
            "result": str(io_dir / "result.json"),
        }
        spec_path = io_dir / "spec.json"
        spec_path.write_text(json.dumps(spec, default=str), encoding="utf-8")
        cmd = [sys.executable, "-I", "-m", "vektorran.mcp.sandbox", str(spec_path)]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with open(io_dir / "stderr.txt", "wb") as err:
            # stdin=DEVNULL: never let the child inherit the MCP stdio pipe (hangs/steals messages on Windows)
            # PT: stdin=DEVNULL: nunca deixar o filho herdar o pipe stdio do MCP (trava/rouba mensagens no Windows)
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=err,
                cwd=work,
                env=child_env(work),
                creationflags=flags,
                close_fds=True,
            )
            job = None
            try:
                if sys.platform == "win32":  # pragma: no cover - Windows
                    job = _windows_job(proc, memory_bytes, timeout_s)
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise SandboxError(f"timeout after {timeout_s:.0f} s") from None
            except BaseException:
                proc.kill()
                proc.wait()
                raise
            finally:
                if job is not None:  # pragma: no cover - Windows
                    job[0].CloseHandle(job[1])
        res = io_dir / "result.json"
        if res.is_file() and res.stat().st_size:
            if res.stat().st_size > 64 << 20:
                raise SandboxError("result too large")
            return json.loads(res.read_text(encoding="utf-8"))
        tail = (io_dir / "stderr.txt").read_bytes()[-3000:].decode("utf-8", "replace")
        raise SandboxError(f"sandboxed process exited with code {proc.returncode}: {tail}")


def run_contracts_sandboxed(kind: str, name: str, module_path: str | Path | None, timeout_s: float = 120.0) -> dict:
    """Run the contract tests of ``kind/name`` (after importing ``module_path``) in the sandbox.

    PT-BR: Executa os testes de contrato de ``kind/name`` (após importar ``module_path``) no sandbox.
    """
    roots = [Path(module_path).resolve().parent] if module_path is not None else []
    payload = {"kind": kind, "name": name, "plugins": [str(Path(module_path).resolve())] if module_path else []}
    try:
        return run_sandboxed("contracts", payload, timeout_s, read_roots=roots)
    except SandboxError as exc:
        return {"ok": False, "error": str(exc), "results": []}


def run_job_sandboxed(
    job: Mapping[str, Any], timeout_s: float, read_roots: Iterable[str | Path] = ()
) -> dict[str, Any]:
    """Execute one study job (:func:`vektorran.studies.runner.execute_job`) in the sandbox.

    PT-BR: Executa um job de estudo (:func:`vektorran.studies.runner.execute_job`) no sandbox.
    """
    import time

    writes = [job["out_dir"]] if job.get("out_dir") else []
    for w in writes:
        Path(w).mkdir(parents=True, exist_ok=True)
    head = {"label": job.get("label", "?"), "seed": job.get("seed", -1), "out_dir": job.get("out_dir")}
    t0 = time.perf_counter()
    try:
        rec = run_sandboxed("job", {"job": dict(job)}, timeout_s, read_roots=read_roots, write_roots=writes)
    except SandboxError as exc:
        rec = {"error": f"sandbox: {exc}"}
    # the record comes from untrusted code: keep only plain fields, and use the time measured here
    # PT: o registro vem de código não confiável: manter apenas campos simples, e usar o tempo medido aqui
    out: dict[str, Any] = dict(head, wall_s=time.perf_counter() - t0)
    if not isinstance(rec, Mapping):
        return dict(out, error="sandbox: malformed result")
    summary = rec.get("summary")
    if isinstance(summary, Mapping):
        vals = {}
        for k, v in list(summary.items())[:500]:
            try:
                vals[str(k)[:200]] = float(v)
            except (TypeError, ValueError):
                continue
        out["summary"] = vals
    for k in ("n_ues", "n_cells", "n_rb"):
        if isinstance(rec.get(k), int):
            out[k] = rec[k]
    for k in ("error", "traceback"):
        if rec.get(k) is not None:
            out[k] = str(rec[k])[:4000]
    if isinstance(rec.get("files"), Mapping):
        out["files"] = {str(k): str(v) for k, v in rec["files"].items()}
    if "summary" not in out and "error" not in out:
        out["error"] = "sandbox: no summary"
    return out


def job_plugins(job: Mapping[str, Any]) -> list[str]:
    """Every plugin a study job would import (explicit ones and those listed in its config).

    PT-BR: Todo plugin que um job de estudo importaria (os explícitos e os listados na sua config).
    """
    out = [str(p) for p in job.get("plugins") or []]
    out += [str(p) for p in (job.get("config") or {}).get("plugins") or [] if str(p) not in out]
    return out


class SandboxedExecutor(Executor):
    """Executor for MCP study jobs: jobs with plugins run in :func:`run_job_sandboxed` (one isolated
    process each); jobs that only use built-in components go to ``trusted`` (a process/thread pool).

    PT-BR: Executor para jobs de estudo do MCP: jobs com plugins são executados em :func:`run_job_sandboxed` (um
    processo isolado cada); jobs que usam apenas componentes embutidos vão para ``trusted`` (um pool de
    processos/threads).
    """

    def __init__(
        self,
        trusted: Callable[[], Executor],
        max_workers: int,
        timeout_s: float,
        read_roots: Iterable[str | Path] = (),
    ):
        self._make_trusted = trusted
        self._trusted: Executor | None = None
        self._threads = ThreadPoolExecutor(max(1, int(max_workers)), thread_name_prefix="vektor-sandbox")
        self._timeout = float(timeout_s)
        self._roots = [str(r) for r in read_roots]
        self._lock = threading.Lock()

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future:
        job = args[0] if args else kwargs.get("job")
        if isinstance(job, Mapping) and job_plugins(job):
            return self._threads.submit(run_job_sandboxed, dict(job), self._timeout, self._roots)
        with self._lock:
            if self._trusted is None:
                self._trusted = self._make_trusted()
        return self._trusted.submit(fn, *args, **kwargs)

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        self._threads.shutdown(wait=wait, cancel_futures=cancel_futures)
        if self._trusted is not None:
            self._trusted.shutdown(wait=wait, cancel_futures=cancel_futures)
            self._trusted = None


# ============================================================================ child side / lado do filho
#: Audit events that are always refused once untrusted code may run.
# PT: eventos de auditoria sempre recusados quando código não confiável pode ser executado.
_BLOCKED_EVENTS = frozenset(
    {
        "os.system",
        "os.exec",
        "os.posix_spawn",
        "os.spawn",
        "os.fork",
        "os.forkpty",
        "os.startfile",
        "os.kill",
        "os.killpg",
        "os.putenv",
        "os.unsetenv",
        "os.chmod",
        "os.chown",
        "os.link",
        "os.symlink",
        "os.truncate",
        "subprocess.Popen",
        "_winapi.CreateProcess",
        "pty.spawn",
        "socket.__new__",
        "socket.connect",
        "socket.bind",
        "socket.getaddrinfo",
        "socket.gethostbyname",
        "socket.sendto",
        "urllib.Request",
        "http.client.connect",
        "ftplib.connect",
        "smtplib.connect",
        "webbrowser.open",
        "ctypes.dlsym",
        "ctypes.call_function",
        "ctypes.cdata",
        "ctypes.cdata/buffer",
        "ctypes.addressof",
        "ctypes.string_at",
        "ctypes.wstring_at",
        "ctypes.create_string_buffer",
        "ctypes.create_unicode_buffer",
        "ctypes.set_errno",
        "ctypes.set_exception",
        "ctypes.PyObj_FromPtr",
        "winreg.OpenKey",
        "winreg.CreateKey",
        "winreg.SetValue",
        "winreg.DeleteKey",
        "winreg.ConnectRegistry",
        "msvcrt.open_osfhandle",
        "msvcrt.get_osfhandle",
        "sys.setprofile",
        "sys.settrace",
        "code.__new__",
        "function.__new__",
        "pickle.find_class",
        "gc.get_referrers",
        "gc.get_referents",
        "gc.get_objects",
    }
)
_WRITE_EVENTS = frozenset(
    {"os.remove", "os.rename", "os.rmdir", "os.mkdir", "shutil.rmtree", "shutil.move", "shutil.copyfile", "os.utime"}
)
_LIST_EVENTS = frozenset({"os.listdir", "os.scandir", "glob.glob", "glob.glob/2", "os.walk"})


def _under(path: Any, roots: tuple[str, ...]) -> bool:
    if isinstance(path, int):  # already-open file descriptor
        # PT: descritor de arquivo já aberto
        return True
    try:
        p = os.path.normcase(os.path.realpath(os.fsdecode(path)))
    except (TypeError, ValueError, OSError):
        return False
    return any(p == r or p.startswith(r.rstrip(os.sep) + os.sep) for r in roots)


def install_guard(read_roots: Iterable[str], write_roots: Iterable[str]) -> None:
    """Install the PEP 578 audit hook (irreversible for this process).

    PT-BR: Instala o audit hook da PEP 578 (irreversível para este processo).
    """
    norm = lambda rs: tuple(os.path.normcase(os.path.realpath(r)) for r in rs)  # noqa: E731
    writes = norm(write_roots)
    reads = norm(read_roots) + writes
    devnull = os.path.normcase(os.devnull)

    def hook(event: str, args: tuple) -> None:
        if event in _BLOCKED_EVENTS or event.startswith("winreg."):
            raise PermissionError(f"sandbox: {event} is not allowed")
        if event == "open":
            path, mode, flags = (*tuple(args), None, None)[:3]
            if isinstance(path, (str, bytes)) and os.path.normcase(os.fsdecode(path)) == devnull:
                return
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC)
            )
            if not _under(path, writes if writing else reads):
                raise PermissionError(f"sandbox: {'write' if writing else 'read'} access to {path!r} denied")
        elif event in _WRITE_EVENTS:
            if not all(_under(a, writes) for a in args[:2] if isinstance(a, (str, bytes, os.PathLike))):
                raise PermissionError(f"sandbox: {event} outside the sandbox folders denied")
        elif event in _LIST_EVENTS:
            if args and isinstance(args[0], (str, bytes, os.PathLike)) and not _under(args[0], reads):
                raise PermissionError(f"sandbox: listing {args[0]!r} denied")
        elif event == "ctypes.dlopen":
            name = args[0] if args else None
            if not (isinstance(name, str) and os.path.isabs(name) and _under(name, reads)):
                raise PermissionError(f"sandbox: loading native library {name!r} denied")

    sys.addaudithook(hook)


def _python_roots() -> list[str]:
    import site
    import sysconfig

    roots = {sys.prefix, sys.base_prefix, sys.exec_prefix, os.path.dirname(sys.executable)}
    roots.update(p for p in sysconfig.get_paths().values() if p)
    try:
        roots.update(site.getsitepackages())
    except AttributeError:  # pragma: no cover
        pass
    roots.update(p for p in sys.path if p and os.path.isdir(p))
    import vektorran

    roots.add(str(Path(vektorran.__file__).resolve().parent))
    if os.name == "posix":  # entropy and the process's own /proc entry (environment already minimal)
        # PT: entropia e a entrada /proc do próprio processo (ambiente já mínimo)
        roots.update(p for p in ("/dev/urandom", "/dev/random", "/proc/self") if os.path.exists(p))
    return sorted(roots)


def _set_limits(cpu_s: float, memory_bytes: int) -> None:  # pragma: no cover - runs in the subprocess
    if sys.platform == "win32":  # Windows: Job Object set by the parent / PT: Windows: Job Object definido pelo pai
        return
    try:
        import resource
    except ImportError:  # Windows: Job Object set by the parent
        # PT: Windows: Job Object definido pelo pai
        return
    for res, val in (
        (resource.RLIMIT_CPU, int(cpu_s) + 1),
        (resource.RLIMIT_AS, int(memory_bytes)),
        (resource.RLIMIT_FSIZE, 2 << 30),
        (resource.RLIMIT_CORE, 0),
    ):
        try:
            resource.setrlimit(res, (val, val))
        except (ValueError, OSError):
            pass


def _wait_for_job() -> None:  # pragma: no cover - Windows only, runs in the subprocess
    """Refuse to run untrusted code until the parent has put this process in its Job Object.

    PT-BR: Recusa-se a executar código não confiável até o pai ter colocado este processo no seu Job Object.
    """
    if sys.platform != "win32" or os.environ.get("VEKTORRAN_SANDBOX_JOB") != "1":
        return
    import ctypes
    import time
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
    flag = wintypes.BOOL(False)
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if k32.IsProcessInJob(k32.GetCurrentProcess(), None, ctypes.byref(flag)) and flag.value:
            return
        time.sleep(0.02)
    raise SystemExit("sandbox: not running inside the Job Object")


def _preimport(op: str) -> None:  # pragma: no cover - runs in the subprocess
    """Import trusted code before the guard (only what ``op`` needs: imports are slow).

    PT-BR: Importa código confiável antes da guarda (apenas o que ``op`` precisa: imports são lentos).
    """
    mods = {
        "contracts": ("vektorran.testing.contracts",),
        "job": ("vektorran.core.engine", "vektorran.studies.runner", "xarray", "pandas"),
        "llm_reward": (
            "torch",
            "torch.optim",
            "torch._dynamo",  # lazily imported by the optimizers; it writes os.environ (blocked by the guard)
            # PT: importado sob demanda pelos otimizadores; escreve em os.environ (bloqueado pela guarda)
            "torch._inductor.utils",
            "gymnasium",
            "stable_baselines3",
            "vektorran.core.engine",
            "vektorran.rl.env",
            "vektorran.rl.evaluation",
            "vektorran.rl.wrappers",
            "vektorran.rl.sb3",
            "vektorran.llm.sandbox_ops",
        ),
        "oran": (
            "vektorran.core.engine",
            "vektorran.mcp.tools",
            "vektorran.oran.ric",
            "vektorran.oran.xapps",
            "vektorran.oran.service",
        ),
    }.get(op, ("vektorran.core.engine", "vektorran.studies.runner", "vektorran.mcp.tools"))
    for mod in ("numpy", *mods):
        try:
            importlib.import_module(mod)
        except ImportError:  # optional dependency missing
            # PT: dependência opcional ausente
            pass
    if op == "job":  # backends imported lazily when results are saved
        # PT: backends importados tardiamente ao salvar resultados
        for mod in ("netCDF4", "h5netcdf", "scipy.io.netcdf", "xarray.backends.api"):
            try:
                importlib.import_module(mod)
            except Exception:  # optional backend
                # PT: backend opcional
                pass
    from vektorran.core import registry

    registry.load_plugins()


def _op_contracts(payload: dict[str, Any]) -> dict[str, Any]:  # pragma: no cover - runs in the subprocess
    from vektorran.testing.contracts import run_contracts

    results = run_contracts(payload["kind"], payload["name"])
    failed = [r for r in results if not r.passed and r.severity == "required"]
    return {
        "ok": not failed,
        "passed": sum(r.passed for r in results),
        "failed": len(failed),
        "warnings": sum((not r.passed and r.severity != "required") for r in results),
        "results": [
            {"check": r.check, "passed": r.passed, "severity": r.severity, "message": r.message, "params": r.params}
            for r in results
        ],
    }


def _op_job(payload: dict[str, Any]) -> dict[str, Any]:  # pragma: no cover - runs in the subprocess
    from vektorran.studies.runner import execute_job

    job = dict(payload["job"])
    job["plugins"] = []  # already imported under the guard
    # PT: já importados sob a guarda
    return execute_job(job)


def _tools(payload: dict[str, Any]) -> Any:  # pragma: no cover - runs in the subprocess
    from vektorran.mcp.config import Limits
    from vektorran.mcp.tools import VektorTools

    return VektorTools(payload["workspace"], Limits(**payload["limits"]), executor="thread")


def _op_validate(payload: dict[str, Any]) -> dict[str, Any]:  # pragma: no cover - runs in the subprocess
    return _tools(payload)._validate_local(payload["raw"], bool(payload.get("dry_run")))


def _op_resolve(payload: dict[str, Any]) -> dict[str, Any]:  # pragma: no cover - runs in the subprocess
    cfg = _tools(payload)._load_local(payload["raw"])
    return {"lineage": cfg.lineage, "resolved_config": cfg.resolved()}


def _op_plan(payload: dict[str, Any]) -> dict[str, Any]:  # pragma: no cover - runs in the subprocess
    return _tools(payload)._plan_local(payload)


def _op_oran(payload: dict[str, Any]) -> dict[str, Any]:  # pragma: no cover - runs in the subprocess
    return _tools(payload)._oran_local(payload)


def _op_llm_reward(payload: dict[str, Any]) -> dict[str, Any]:  # pragma: no cover - runs in the subprocess
    from vektorran.llm.sandbox_ops import train_reward

    return train_reward(payload)


_OPS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "contracts": _op_contracts,
    "job": _op_job,
    "validate": _op_validate,
    "resolve": _op_resolve,
    "plan": _op_plan,
    "oran": _op_oran,
    "llm_reward": _op_llm_reward,
}


def _child(argv: list[str]) -> int:  # pragma: no cover - runs in the subprocess
    spec = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    out = open(spec["result"], "w", encoding="utf-8")  # opened before the guard
    # PT: aberto antes da guarda
    try:
        sys.stdin = None
        _set_limits(spec["cpu_s"], spec["memory_bytes"])
        _wait_for_job()
        _preimport(spec["op"])
        from vektorran.core import registry

        payload = spec["payload"]
        plugins = payload.get("plugins") or (payload.get("job") and job_plugins(payload["job"])) or []
        install_guard(_python_roots() + spec["read_roots"], spec["write_roots"])
        for p in plugins:
            registry.import_path(p)
        result = _OPS[spec["op"]](payload)
        code = 0
    except BaseException as exc:  # report everything to the parent
        # PT: relatar tudo ao pai
        code = 1
        exc_code = getattr(exc, "code", None)
        if isinstance(exc_code, str):  # ToolError
            # PT: ToolError / StudyError: manter o erro estruturado
            msg = getattr(exc, "message", None) or str(exc)
            result = {"error": {"code": exc_code, "message": msg, "details": getattr(exc, "details", {}) or {}}}
        else:
            result = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "results": []}
    out.write(json.dumps(result, default=str))
    out.close()
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(_child(sys.argv[1:]))
