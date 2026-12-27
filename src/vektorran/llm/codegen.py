"""From LLM text to a checked plugin file (``docs/specs/llm_design.md`` §4).

* :func:`extract_code` — the Python code block of a reply (the last fenced block that defines the
  expected function/class).
* :func:`program_hash` — hash of the normalized AST (comments, docstrings and formatting ignored), used to
  skip duplicates.
* :func:`scheduler_plugin` / :func:`reward_plugin` — the candidate plus a fixed wrapper that registers it.
* :func:`static_problems` — :func:`vektorran.mcp.sandbox.check_source` on the **whole** plugin file. The
  plugin is then only imported inside :func:`vektorran.mcp.sandbox.run_sandboxed`, never in this process.

PT-BR: Do texto do LLM a um arquivo de plugin verificado (``docs/specs/llm_design.md`` §4).

* :func:`extract_code` — o bloco de código Python de uma resposta (o último bloco cercado que define a
  função/classe esperada).
* :func:`program_hash` — hash da AST normalizada (comentários, docstrings e formatação ignorados), usado para
  pular duplicatas.
* :func:`scheduler_plugin` / :func:`reward_plugin` — o candidato mais um wrapper fixo que o registra.
* :func:`static_problems` — :func:`vektorran.mcp.sandbox.check_source` sobre o arquivo de plugin **inteiro**. O
  plugin depois é importado apenas dentro de :func:`vektorran.mcp.sandbox.run_sandboxed`, nunca neste processo.
"""

from __future__ import annotations

import ast
import hashlib
import re

__all__ = ["extract_code", "program_hash", "reward_plugin", "scheduler_plugin", "static_problems"]

_FENCE = re.compile(r"```[ \t]*(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
#: Longest candidate accepted (characters) before any parsing.
#: PT-BR: Maior candidato aceito (caracteres) antes de qualquer análise.
MAX_SOURCE_CHARS = 40_000


def extract_code(text: str, must_define: str) -> str | None:
    """Code of the reply that defines ``must_define`` (``"metric"`` or ``"Reward"``), else ``None``.

    Fenced blocks are tried last to first; a reply without fences is accepted if it parses as a whole.

    PT-BR: Código da resposta que define ``must_define`` (``"metric"`` ou ``"Reward"``), senão ``None``. Os blocos
    cercados são tentados do último ao primeiro; uma resposta sem cercas é aceita se ela inteira for analisável.
    """
    blocks = _FENCE.findall(text or "")
    for src in [*reversed(blocks), *([] if blocks else [text or ""])]:
        src = src.strip("\n")
        if not src.strip() or len(src) > MAX_SOURCE_CHARS:
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef | ast.ClassDef)}
        if must_define in names:
            return src + "\n"
    return None


def program_hash(source: str) -> str:
    """SHA-256 (16 hex digits) of the normalized AST; falls back to the stripped text.

    PT-BR: SHA-256 (16 dígitos hex) da AST normalizada; recorre ao texto sem espaços nas pontas.
    """
    try:
        tree = ast.parse(source)
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if (
                isinstance(body, list)
                and body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                setattr(node, "body", body[1:] or [ast.Pass()])  # noqa: B010 - ast.AST has no typed `body`
                # PT: ast.AST não tem `body` tipado
        key = ast.dump(tree, annotate_fields=False, include_attributes=False)
    except SyntaxError:
        key = source.strip()
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _summary(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9 ,.:;=+\-()/%]", " ", text)[:160].strip()


def scheduler_plugin(source: str, name: str, *, cls: str = "LlmCandidate", summary: str = "", author: str = "") -> str:
    """Plugin module: the candidate ``metric(v)`` + a registered :class:`~vektorran.llm.program.CandidateScheduler`.

    PT-BR: Módulo de plugin: o candidato ``metric(v)`` + um
    :class:`~vektorran.llm.program.CandidateScheduler` registrado.
    """
    s = _summary(summary or "LLM-evolved scheduling metric (vektor llm evolve-scheduler).")
    return (
        source.rstrip()
        + "\n\n\n# ---- wrapper added by vektor llm (not generated) / PT: wrapper adicionado pelo vektor llm\n"
        + "from vektorran.core.registry import register  # noqa: E402\n"
        + "from vektorran.llm.program import CandidateScheduler  # noqa: E402\n\n"
        + "evolved_metric = metric\n\n\n"
        + f'@register(\n    "scheduler",\n    "{name}",\n    summary="{s}",\n'
        + '    references=["B. Romera-Paredes et al., Nature 625, 468-475, 2024 (FunSearch)"],\n'
        + f'    author="{_summary(author)}",\n    status="experimental",\n)\n'
        + f"class {cls}(CandidateScheduler):\n"
        + f'    """{s}"""\n\n'
        + "    def score(self, v):\n"
        + "        return evolved_metric(v)\n"
    )


def reward_plugin(source: str, name: str, *, summary: str = "", author: str = "") -> str:
    """Plugin module: the candidate ``class Reward(CellRewardTerm)`` registered as reward ``name``.

    PT-BR: Módulo de plugin: o candidato ``class Reward(CellRewardTerm)`` registrado como recompensa ``name``.
    """
    s = _summary(summary or "LLM-designed reward term (vektor llm design-reward).")
    return (
        source.rstrip()
        + "\n\n\n# ---- wrapper added by vektor llm (not generated) / PT: wrapper adicionado pelo vektor llm\n"
        + "from vektorran.core.registry import register  # noqa: E402\n\n"
        + f'RegisteredReward = register(\n    "reward",\n    "{name}",\n    summary="{s}",\n'
        + '    references=["Y. J. Ma et al., Eureka, ICLR 2024 (arXiv:2310.12931)"],\n'
        + f'    author="{_summary(author)}",\n    status="experimental",\n    requires_extra="rl",\n)(Reward)\n'
    )


def static_problems(plugin_source: str, max_lines: int = 400) -> list[str]:
    """Static check of the whole plugin (empty = accepted). Defense in depth; the sandbox is the boundary.

    PT-BR: Verificação estática do plugin inteiro (vazia = aceito). Defesa em profundidade; o sandbox é a fronteira.
    """
    from vektorran.mcp.sandbox import check_source

    return check_source(plugin_source, max_lines=max_lines + 30)
