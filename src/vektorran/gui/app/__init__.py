"""VektorRAN Panel application (``vektor gui``; needs ``pip install 'vektorran[gui]'``).

Tabs: Catalog, Scenario editor, New component, Run, Compare, Results, Training monitor
(:mod:`vektorran.gui.rl_monitor`). All logic lives in
:mod:`vektorran.gui.backend`; this module only builds widgets and plots (Bokeh, shipped
with Panel).

``build_app(workspace=None)`` returns the root Panel object (one per browser session);
``serve(port=5006, show=True, workspace=None)`` starts the server.

Package layout: :mod:`~vektorran.gui.app.common` (styles and widget helpers), one mixin per tab
(:mod:`~vektorran.gui.app.tab_catalog`, ``tab_editor``, ``tab_new``, ``tab_run``, ``tab_compare``,
``tab_results``) and :mod:`~vektorran.gui.app.session` (:class:`VektorApp`, which combines them).

PT-BR: Aplicação Panel do VektorRAN (``vektor gui``; precisa de ``pip install 'vektorran[gui]'``).

Abas: Catalog, Scenario editor, New component, Run, Compare, Results, Training monitor. Toda a lógica fica em
:mod:`vektorran.gui.backend`; este módulo só monta widgets e gráficos (Bokeh, distribuído com o Panel).

``build_app(workspace=None)`` devolve o objeto Panel raiz (um por sessão de navegador);
``serve(port=5006, show=True, workspace=None)`` inicia o servidor.

Organização do pacote: :mod:`~vektorran.gui.app.common` (estilos e auxiliares de widgets), um mixin por aba
(:mod:`~vektorran.gui.app.tab_catalog`, ``tab_editor``, ``tab_new``, ``tab_run``, ``tab_compare``, ``tab_results``)
e :mod:`~vektorran.gui.app.session` (:class:`VektorApp`, que os combina).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    import panel as pn
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    from vektorran.core.registry import MissingExtraError

    raise MissingExtraError("gui", "panel") from exc

from vektorran.gui.app.common import CSS, LABEL, PALETTE, STATUS_COLORS, ParamsForm, card_html, tree_html
from vektorran.gui.app.session import VektorApp


def build_app(workspace: str | Path | None = None) -> Any:
    """Build the GUI for one session and return its root Panel object.

    PT-BR: Monta a GUI para uma sessão e devolve o seu objeto Panel raiz.
    """
    pn.extension("tabulator", "codeeditor", notifications=True, sizing_mode="stretch_width")
    app = VektorApp(workspace)
    root: Any = app.root  # access from tests / notebooks / PT: acesso por testes / notebooks
    root.vektor_app = app  # access from tests / notebooks / PT: acesso por testes / notebooks
    return app.root


def serve(port: int = 5006, show: bool = True, workspace: str | Path | None = None, **kwargs: Any) -> Any:
    """Start the Panel server (blocking unless ``threaded=True`` is passed).

    PT-BR: Inicia o servidor Panel (bloqueante, a menos que ``threaded=True`` seja passado).
    """
    return pn.serve(
        lambda: build_app(workspace),
        port=port,
        show=show,
        title="VektorRAN",
        **kwargs,
    )


__all__ = [
    "CSS",
    "LABEL",
    "PALETTE",
    "STATUS_COLORS",
    "ParamsForm",
    "VektorApp",
    "build_app",
    "card_html",
    "serve",
    "tree_html",
]
