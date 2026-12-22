"""Shared pytest setup for the whole suite.

* Redirects the per-user folders that VektorRAN writes to (``VEKTORRAN_CACHE`` for the
  benchmark baselines, ``VEKTORRAN_WORKSPACE`` for the MCP/GUI workspace) to a temporary folder,
  one per test session (and per ``pytest-xdist`` worker), so the tests never touch ``~`` and
  parallel workers never share a cache. Variables already set by the caller are kept.
* Forces a non-interactive Matplotlib backend and English CLI help, so the output does not
  depend on the machine.

PT-BR: Configuração comum do pytest para toda a suíte.

* Redireciona as pastas por usuário em que o VektorRAN escreve (``VEKTORRAN_CACHE`` para as
  baselines do benchmark, ``VEKTORRAN_WORKSPACE`` para o workspace do MCP/GUI) para uma pasta
  temporária, uma por sessão de teste (e por worker do ``pytest-xdist``), para que os testes nunca
  mexam em ``~`` e workers paralelos nunca compartilhem cache. Variáveis já definidas por quem
  chamou são mantidas.
* Força um backend não interativo do Matplotlib e a ajuda da CLI em inglês, para que a saída não
  dependa da máquina.
"""

from __future__ import annotations

import os
import shutil
import tempfile

import pytest

_TMP_ROOT: str | None = None


def pytest_configure(config: pytest.Config) -> None:
    """Set the isolated environment before any test module is imported.

    PT-BR: Define o ambiente isolado antes de qualquer módulo de teste ser importado.
    """
    global _TMP_ROOT
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    _TMP_ROOT = tempfile.mkdtemp(prefix=f"vektorran_tests_{worker}_")
    os.environ.setdefault("VEKTORRAN_CACHE", os.path.join(_TMP_ROOT, "cache"))
    os.environ.setdefault("VEKTORRAN_WORKSPACE", os.path.join(_TMP_ROOT, "workspace"))
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("VEKTORRAN_LANG", "en")


def pytest_unconfigure(config: pytest.Config) -> None:
    """Remove the session folder (best effort; Windows may still hold a file open).

    PT-BR: Remove a pasta da sessão (melhor esforço; o Windows pode ainda manter um arquivo aberto).
    """
    if _TMP_ROOT:
        shutil.rmtree(_TMP_ROOT, ignore_errors=True)
