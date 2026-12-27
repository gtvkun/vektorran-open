"""New component: scaffold, import, contract tests + smoke run, and ``pytest`` on its folder.

PT-BR: Novo componente: geração do esqueleto (scaffold), importação, testes de contrato + execução rápida de
verificação (smoke) e ``pytest`` na pasta do componente.
"""

from __future__ import annotations

import json
import subprocess
import sys
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from vektorran.core import registry
from vektorran.gui.i18n import t as _t


# ============================================================================ new component / novo componente
def create_component(kind: str, base: str, name: str, out_dir: str | Path) -> dict[str, dict[str, str]]:
    """Run the ``vektor new`` scaffold; returns ``{role: {"path", "content"}}``
    (roles ``module``, ``test``, ``example``).

    PT-BR: Executa o gerador de esqueleto do ``vektor new``; devolve ``{role: {"path", "content"}}`` (papéis
    ``module``, ``test``, ``example``).
    """
    from vektorran.cli.scaffold import generate

    files = generate(kind, base, name, Path(out_dir))
    return {k: {"path": str(p.resolve()), "content": p.read_text(encoding="utf-8")} for k, p in files.items()}


def import_component_file(path: str | Path, reload: bool = True) -> None:
    """Import (or re-import after edits) a component ``.py`` file, registering its components.

    PT-BR: Importa (ou reimporta após edições) um arquivo ``.py`` de componente, registrando os seus componentes.
    """
    p = Path(path).resolve()
    if reload:
        for modname, mod in list(sys.modules.items()):
            f = getattr(mod, "__file__", None)
            if modname.startswith("vektorran_plugin_") and f and Path(f).resolve() == p:
                del sys.modules[modname]
    registry.import_path(p)


def test_component(
    kind: str,
    name: str,
    module_path: str | Path | None = None,
    smoke_scenario: str | Path | None = None,
    smoke_slots: int = 5,
    lang: str | None = None,
) -> dict[str, Any]:
    """Contract tests of ``kind/name`` (after (re)importing ``module_path``) plus an optional
    smoke run of ``smoke_scenario``. Returns ``{"results": [...], "passed", "failed",
    "warnings", "ok", "smoke": {"ok", "message"} | None, "error"}``. ``lang`` is the language of the messages.

    PT-BR: Testes de contrato de ``kind/name`` (após (re)importar ``module_path``) e, opcionalmente, uma execução
    rápida de verificação (smoke) de ``smoke_scenario``. Devolve ``{"results": [...], "passed", "failed",
    "warnings", "ok", "smoke": {"ok", "message"} | None, "error"}``. ``lang`` define o idioma das mensagens.
    """
    from vektorran.testing.contracts import run_contracts

    out: dict[str, Any] = {"results": [], "passed": 0, "failed": 0, "warnings": 0, "ok": False, "smoke": None}
    try:
        if module_path is not None:
            import_component_file(module_path)
        card = registry.get_card(kind, name)
        miss = registry.missing_extra(card.requires_extra)
        if miss:
            out["error"] = _t("be.skipped_extra", lang, extra=card.requires_extra, missing=", ".join(miss))
            return out
        res = run_contracts(kind, name)
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc()
        return out
    out["results"] = [
        {
            "check": r.check,
            "status": "PASS" if r.passed else ("FAIL" if r.severity == "required" else "WARN"),
            "severity": r.severity,
            "message": r.message,
            "params": json.dumps(r.params) if r.params else "",
        }
        for r in res
    ]
    out["failed"] = sum(1 for r in res if not r.passed and r.severity == "required")
    out["warnings"] = sum(1 for r in res if not r.passed and r.severity != "required")
    out["passed"] = len(res) - out["failed"] - out["warnings"]
    out["ok"] = out["failed"] == 0
    if smoke_scenario is not None:
        try:
            from vektorran.core.engine import Simulator

            sim = Simulator(str(smoke_scenario), overrides={"results.record": False})
            for _ in range(int(smoke_slots)):
                sim.step()
            out["smoke"] = {
                "ok": True,
                "message": _t("be.smoke_ok", lang, n=smoke_slots, summary=_short_summary(sim.summary())),
            }
        except Exception as exc:
            out["smoke"] = {"ok": False, "message": f"{type(exc).__name__}: {exc}"}
            out["ok"] = False
    return out


def _short_summary(s: Mapping[str, float]) -> str:
    keys = [k for k in ("mean_ue_tput_mbps", "p5_ue_tput_mbps", "jain_index") if k in s]
    return ", ".join(f"{k}={s[k]:.3g}" for k in keys)


def run_pytest(folder: str | Path, timeout: float = 600, lang: str | None = None) -> dict[str, Any]:
    """Run ``pytest -q`` on a generated component folder in a subprocess (``lang``: language of the timeout message).

    PT-BR: Executa ``pytest -q`` em um subprocesso, na pasta de um componente gerado (``lang``: idioma da mensagem de
    tempo esgotado).
    """
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(folder)],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(folder),
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "returncode": None, "output": _t("be.timeout", lang, seconds=timeout)}
    return {"ok": proc.returncode == 0, "returncode": proc.returncode, "output": proc.stdout + proc.stderr}
