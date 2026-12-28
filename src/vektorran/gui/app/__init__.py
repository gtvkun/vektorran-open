"""VektorRAN Panel application (``vektor gui``; needs ``pip install 'vektorran[gui]'``).

Tabs: Catalog, Scenario editor, New component, Run, Compare, Results, Training monitor
(:mod:`vektorran.gui.rl_monitor`). All logic lives in
:mod:`vektorran.gui.backend`; this module only builds widgets and plots (Bokeh, shipped
with Panel).

``build_app(workspace=None, lang=None)`` returns the root Panel object (one per browser session);
``serve(port=5006, show=True, workspace=None, lang=None)`` starts the server. The interface is in English or Brazilian
Portuguese (:mod:`vektorran.gui.i18n`): the URL query ``?lang=pt|en`` wins over ``lang`` (``vektor gui --lang``),
which wins over ``$VEKTOR_LANG``; the default is English. The ``EN | PT-BR`` selector in the header reloads the page
with ``?lang=``.

Package layout: :mod:`~vektorran.gui.app.theme` (light theme: tokens and per-widget stylesheets),
:mod:`~vektorran.gui.app.common` (card styles and widget helpers), one mixin per tab
(:mod:`~vektorran.gui.app.tab_catalog`, ``tab_editor``, ``tab_new``, ``tab_run``, ``tab_compare``,
``tab_results``) and :mod:`~vektorran.gui.app.session` (:class:`VektorApp`, which combines them).

PT-BR: Aplicação Panel do VektorRAN (``vektor gui``; requer ``pip install 'vektorran[gui]'``).

Abas: Catálogo, Editor de cenários, Novo componente, Execução, Comparação, Resultados e Monitor de treinamento
(:mod:`vektorran.gui.rl_monitor`). Toda a lógica fica em :mod:`vektorran.gui.backend`; este módulo apenas monta os
widgets e os gráficos (Bokeh, distribuído com o Panel).

``build_app(workspace=None, lang=None)`` devolve o objeto Panel raiz (um por sessão do navegador);
``serve(port=5006, show=True, workspace=None, lang=None)`` inicia o servidor. A interface está disponível em inglês
ou em português do Brasil (:mod:`vektorran.gui.i18n`): a query de URL ``?lang=pt|en`` tem prioridade sobre ``lang``
(``vektor gui --lang``), que por sua vez tem prioridade sobre ``$VEKTOR_LANG``; o padrão é o inglês. O seletor
``EN | PT-BR`` no cabeçalho recarrega a página com ``?lang=``.

Organização do pacote: :mod:`~vektorran.gui.app.theme` (tema claro: tokens e folhas de estilo por widget),
:mod:`~vektorran.gui.app.common` (estilos das fichas e auxiliares de widgets), um mixin por aba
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
from vektorran.gui.app.theme import PAGE_CSS, VektorDesign
from vektorran.gui.i18n import normalize_lang, resolve_lang


def _query_lang() -> str | None:
    """Language from the URL query ``?lang=`` of the current session (``None`` outside a server).

    PT-BR: Idioma indicado na query de URL ``?lang=`` da sessão atual (``None`` fora de um servidor).
    """
    try:
        args = pn.state.session_args or {}
    except Exception:  # no session / PT: sem sessão
        return None
    vals = args.get("lang") or []
    return normalize_lang(vals[0]) if vals else None


def build_app(workspace: str | Path | None = None, lang: str | None = None) -> Any:
    """Build the GUI for one session and return its root Panel object.

    The language is ``?lang=`` of the URL, else ``lang``, else ``$VEKTOR_LANG``, else English. The light theme
    (:mod:`~vektorran.gui.app.theme`) is scoped to the returned root: ``pn.config.design`` is not changed, so other
    Panel objects of the process (a notebook, tests) keep their look; the page background CSS is added only under a
    server session, where Panel keeps ``pn.config`` per session. ``pn.extension`` is still called (Tabulator,
    code editor, notifications, ``sizing_mode="stretch_width"``), as before.

    PT-BR: Monta a GUI de uma sessão e devolve o seu objeto Panel raiz. O idioma é dado pelo ``?lang=`` da URL; na
    falta dele, por ``lang``; depois, por ``$VEKTOR_LANG``; por fim, adota-se o inglês. O tema claro
    (:mod:`~vektorran.gui.app.theme`) fica restrito à raiz devolvida: ``pn.config.design`` não é alterado; assim, os
    demais objetos Panel do processo (um notebook, os testes) mantêm a sua aparência. O CSS do fundo da página só é
    acrescentado numa sessão de servidor, em que o Panel guarda o ``pn.config`` por sessão. A chamada a
    ``pn.extension`` continua a ocorrer (Tabulator, editor de código, notificações, ``sizing_mode="stretch_width"``),
    como antes.
    """
    pn.extension("tabulator", "codeeditor", notifications=True, sizing_mode="stretch_width")
    doc = pn.state.curdoc
    if doc is not None and doc.session_context is not None:
        # page background: per-session config under a server only / PT: fundo da página: config por sessão, só no
        # servidor
        if PAGE_CSS not in pn.config.global_css:
            pn.config.global_css = [*pn.config.global_css, PAGE_CSS]
    app = VektorApp(workspace, lang=resolve_lang(_query_lang(), lang))
    root: Any = app.root  # access from tests / notebooks / PT: acesso por testes / notebooks
    root.vektor_app = app  # access from tests / notebooks / PT: acesso por testes / notebooks
    return app.root


def serve(
    port: int = 5006,
    show: bool = True,
    workspace: str | Path | None = None,
    lang: str | None = None,
    **kwargs: Any,
) -> Any:
    """Start the Panel server (blocking unless ``threaded=True`` is passed); ``lang`` is the default language of
    the sessions (a ``?lang=`` in the URL overrides it).

    PT-BR: Inicia o servidor Panel (bloqueante, a menos que se passe ``threaded=True``); ``lang`` é o idioma padrão
    das sessões (um ``?lang=`` na URL tem prioridade).
    """
    return pn.serve(
        lambda: build_app(workspace, lang),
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
    "VektorDesign",
    "build_app",
    "card_html",
    "serve",
    "tree_html",
]
