"""Shared pieces of the Panel app: styles, small widget / HTML / figure helpers, :class:`ParamsForm` and the
base of the tab mixins.

PT-BR: Elementos compartilhados da aplicação Panel: estilos, pequenas funções auxiliares para widgets, HTML e
figuras, :class:`ParamsForm` e a base dos mixins de aba.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

try:
    import panel as pn
    from bokeh.models import ColumnDataSource, HoverTool
    from bokeh.palettes import Category10_10
    from bokeh.plotting import figure
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    from vektorran.core.registry import MissingExtraError

    raise MissingExtraError("gui", "panel") from exc

from vektorran.gui import backend as be
from vektorran.gui.i18n import t as _t

STATUS_COLORS = {"validated": "#1a7f37", "tested": "#0969da", "experimental": "#9a6700"}
PALETTE = list(Category10_10)
CSS = """
.vk-card {border:1px solid #d0d7de;border-radius:8px;padding:8px 12px;margin:6px 0;background:#fff}
.vk-card h4 {margin:2px 0 4px 0;font-size:15px}
.vk-badge {display:inline-block;padding:1px 7px;border-radius:10px;color:#fff;font-size:11px;margin-left:6px}
.vk-kind {display:inline-block;padding:1px 7px;border-radius:10px;background:#eaeef2;font-size:11px;margin-left:6px}
.vk-muted {color:#57606a;font-size:12px}
.vk-card table {border-collapse:collapse;font-size:12px;margin-top:4px}
.vk-card td,.vk-card th {border:1px solid #e1e4e8;padding:2px 6px;text-align:left;vertical-align:top}
.vk-tree ul {margin:0 0 0 18px;padding:0}
.vk-err {color:#cf222e}
"""


# ============================================================================ helpers
#: Panel >= 1.5 labels widgets with ``label`` (``name`` is deprecated); older versions use ``name``.
# PT: auxiliares — o Panel >= 1.5 rotula widgets com ``label`` (``name`` está obsoleto); versões antigas usam ``name``.
LABEL = "label" if "label" in pn.widgets.Select.param else "name"


def _w(cls: Any, label: str | None, **kw: Any) -> Any:
    """Widget ``cls`` with a label (version-independent; ``button_type`` -> ``color`` when supported).

    PT-BR: Widget ``cls`` com um rótulo (independente da versão; ``button_type`` -> ``color`` quando suportado).
    """
    if "button_type" in kw and "color" in cls.param:
        kw["color"] = kw.pop("button_type")
    if label is not None:
        kw[LABEL] = label
    return cls(**kw)


def _badge(status: str, lang: str | None = None) -> str:
    label = _t(f"status.{status}", lang) if status in STATUS_COLORS else status
    return f'<span class="vk-badge" style="background:{STATUS_COLORS.get(status, "#666")}">{_esc(label)}</span>'


def _esc(x: Any) -> str:
    return html.escape("" if x is None else str(x))


def card_html(c: dict[str, Any], lang: str | None = None) -> str:
    """HTML card of a component (summary, params table, references, lineage), labels in ``lang``.

    PT-BR: Ficha HTML de um componente (resumo, tabela de parâmetros, referências e linhagem), com os rótulos no
    idioma ``lang``.
    """
    rows = "".join(
        f"<tr><td><b>{_esc(p['name'])}</b></td><td>{_esc(p['type'])}</td><td>{_esc(p['default'])}</td>"
        f"<td>{_esc(p['unit'])}</td><td>{_esc(p['range'])}</td><td>{_esc(p['description'])}</td></tr>"
        for p in c["params"]
    )
    table = (
        "<table><tr>"
        + "".join(
            f"<th>{_esc(_t('card.th_' + h, lang))}</th>"
            for h in ("param", "type", "default", "unit", "range", "description")
        )
        + f"</tr>{rows}</table>"
        if rows
        else f'<span class="vk-muted">{_esc(_t("card.no_params", lang))}</span>'
    )
    refs = "".join(f"<li>{_esc(r)}</li>" for r in c["references"]) or (
        f"<li class='vk-muted'>{_esc(_t('card.no_refs', lang))}</li>"
    )
    lineage = " &rarr; ".join(_esc(x) for x in c["lineage"])
    extra = ""
    if c.get("requires_extra"):
        ok = (
            _esc(_t("card.installed", lang))
            if c["available"]
            else f"<span class='vk-err'>{_esc(_t('card.not_installed', lang))}</span>"
        )
        extra = " &middot; " + _t("card.needs_extra", lang, extra=_esc(c["requires_extra"]), status=ok)
    author = " &middot; " + _esc(_t("card.author", lang, author=c["author"])) if c.get("author") else ""
    return (
        f'<div class="vk-card"><h4>{_esc(c["name"])}<span class="vk-kind">{_esc(c["kind"])}</span>'
        f'{_badge(c["status"], lang)}<span class="vk-muted"> v{_esc(c["version"])}</span></h4>'
        f"<div>{_esc(c['summary'])}</div>"
        f'<div class="vk-muted">{_t("common.lineage", lang, lineage=lineage)}{extra}{author}</div>'
        f"<details><summary>{_esc(_t('card.params_and_refs', lang, n=len(c['params'])))}</summary>{table}"
        f"<div><b>{_esc(_t('card.references', lang))}</b><ul>{refs}</ul></div>"
        f'<div class="vk-muted">{_esc(c.get("class_path"))}</div></details></div>'
    )


def tree_html(tree: dict[str, list[str]], descr: dict[str, str]) -> str:
    def node(n: str) -> str:
        kids = "".join(node(k) for k in sorted(tree.get(n, [])))
        d = f' <span class="vk-muted">{_esc(descr.get(n, ""))}</span>'
        return f"<li><b>{_esc(n)}</b>{d}{'<ul>' + kids + '</ul>' if kids else ''}</li>"

    return '<div class="vk-tree"><ul>' + "".join(node(r) for r in sorted(tree.get("", []))) + "</ul></div>"


def _cdf_figure(title: str, xlabel: str, height: int = 300) -> Any:
    f = figure(title=title, height=height, sizing_mode="stretch_width", x_axis_label=xlabel, y_axis_label="CDF")
    y_range: Any = f.y_range  # a DataRange1d at run time / PT: um DataRange1d em tempo de execução
    y_range.start, y_range.end = 0, 1.02
    return f


def _line_figure(title: str, xlabel: str, ylabel: str, height: int = 260) -> Any:
    return figure(title=title, height=height, sizing_mode="stretch_width", x_axis_label=xlabel, y_axis_label=ylabel)


def _cdf_data(values: Any) -> dict[str, Any]:
    x, y = be.ecdf(np.asarray(values, dtype=float)) if values is not None and len(values) else (np.zeros(0),) * 2
    return {"x": x, "y": y}


def _layout_figure(height: int = 420, lang: str | None = None) -> tuple[Any, dict[str, ColumnDataSource]]:
    f = figure(title=_t("layout.title", lang), height=height, sizing_mode="stretch_width", match_aspect=True)
    src = {
        "serv": ColumnDataSource({"xs": [], "ys": []}),
        "bore": ColumnDataSource({"xs": [], "ys": []}),
        "cells": ColumnDataSource({"x": [], "y": [], "id": []}),
        "ues": ColumnDataSource({"x": [], "y": [], "id": [], "serving": []}),
    }
    f.multi_line("xs", "ys", source=src["serv"], color="#8c959f", alpha=0.35, line_width=1)
    f.multi_line("xs", "ys", source=src["bore"], color="#cf222e", line_width=2)
    f.scatter("x", "y", source=src["ues"], size=5, color="#0969da", alpha=0.8, legend_label=_t("layout.ue", lang))
    f.scatter(
        "x", "y", source=src["cells"], size=10, marker="triangle", color="#cf222e", legend_label=_t("layout.cell", lang)
    )
    f.add_tools(HoverTool(tooltips=[("id", "@id"), (_t("layout.serving", lang), "@serving")]))
    f.legend.location = "top_left"
    f.xaxis.axis_label, f.yaxis.axis_label = "x [m]", "y [m]"
    return f, src


def _update_layout(src: dict[str, ColumnDataSource], lay: dict[str, Any] | None) -> None:
    if not lay:
        return
    n_c, n_u = len(lay["cell_x"]), len(lay["ue_x"])
    srv = lay["serving"] if lay["serving"] is not None else np.full(n_u, -1)
    src["cells"].data = {"x": lay["cell_x"], "y": lay["cell_y"], "id": list(range(n_c))}
    src["ues"].data = {"x": lay["ue_x"], "y": lay["ue_y"], "id": list(range(n_u)), "serving": list(map(int, srv))}
    src["serv"].data = {"xs": lay["serving_xs"], "ys": lay["serving_ys"]}
    ok = np.isfinite(lay["cell_azimuth_deg"])
    src["bore"].data = {
        "xs": [x for x, o in zip(lay["boresight_xs"], ok, strict=True) if o],
        "ys": [y for y, o in zip(lay["boresight_ys"], ok, strict=True) if o],
    }


def _param_widget(spec: be.WidgetSpec, value: Any, lang: str | None = None) -> Any:
    """Panel widget for a :class:`~vektorran.gui.backend.WidgetSpec` (tooltip = description; labels in ``lang``).

    PT-BR: Widget Panel para um :class:`~vektorran.gui.backend.WidgetSpec` (dica de contexto = descrição; rótulos no
    idioma ``lang``).
    """
    unit = f" [{spec.unit}]" if spec.unit else ""
    label = f"{spec.name}{unit}"
    desc = (spec.description + (f" ({spec.range_text})" if spec.range_text else "")).strip() or None
    kw: dict[str, Any] = {LABEL: label, "description": desc, "sizing_mode": "stretch_width"}
    v = spec.format(value)
    if spec.widget == "bool":
        kw.pop("description")
        return pn.widgets.Checkbox(value=bool(v), **kw)
    if spec.widget == "select":
        opts = {(_t("common.none", lang) if o is None else str(o)): o for o in spec.options}
        val = value if value in spec.options else spec.options[0]
        return pn.widgets.Select(options=opts, value=val, **kw)
    if spec.nullable or spec.widget in ("yaml", "text"):
        ph = _t("common.empty_none", lang) if spec.nullable else ""
        return pn.widgets.TextInput(value="" if v is None else str(v), placeholder=ph, **kw)
    bounds: dict[str, Any] = {}
    if spec.start is not None and not spec.start_exclusive:
        bounds["start"] = spec.start if spec.widget == "float" else int(spec.start)
    if spec.end is not None and not spec.end_exclusive:
        bounds["end"] = spec.end if spec.widget == "float" else int(spec.end)
    if spec.widget == "int":
        return pn.widgets.IntInput(value=None if v is None else int(v), **bounds, **kw)
    return pn.widgets.FloatInput(value=None if v is None else float(v), **bounds, **kw)


class ParamsForm:
    """Widgets of a list of WidgetSpecs; ``values()`` parses them (raising on errors).

    PT-BR: Widgets de uma lista de WidgetSpecs; ``values()`` converte os valores (e levanta erro se forem inválidos).
    """

    def __init__(
        self,
        specs: list[be.WidgetSpec],
        values: dict[str, Any] | None = None,
        ncols: int = 2,
        lang: str | None = None,
    ):
        values = values or {}
        self.specs = specs
        self.lang = lang
        self.widgets = {s.name: _param_widget(s, values.get(s.name, s.default), lang) for s in specs}
        self.panel = pn.GridBox(*self.widgets.values(), ncols=ncols, sizing_mode="stretch_width")

    def values(self) -> dict[str, Any]:
        out, errs = {}, []
        for s in self.specs:
            try:
                out[s.name] = s.parse(self.widgets[s.name].value, self.lang)
            except ValueError as exc:
                errs.append(str(exc))
        if errs:
            raise ValueError("; ".join(errs))
        return out


def _html(obj: str = "", **kw: Any) -> Any:
    """HTML pane that carries the app stylesheet :data:`CSS`. Panel renders every pane in its own shadow DOM, so a
    ``<style>`` element elsewhere in the page never reaches the ``vk-*`` classes of the cards; a per-pane
    stylesheet does.

    PT-BR: Painel HTML que leva a folha de estilos :data:`CSS` da aplicação. O Panel renderiza cada painel no seu
    próprio shadow DOM; por isso, um elemento ``<style>`` em outro ponto da página nunca alcança as classes ``vk-*``
    das fichas, ao passo que uma folha de estilos própria do painel alcança.
    """
    return pn.pane.HTML(obj, stylesheets=[CSS], **kw)


def _alert(text: str, kind: str = "info") -> Any:
    return pn.pane.Alert(text, alert_type=kind, sizing_mode="stretch_width")


def _notify(msg: str, kind: str = "info") -> None:
    notif = getattr(pn.state, "notifications", None)
    if notif is not None:
        getattr(notif, kind if kind in ("info", "success", "warning", "error") else "info")(msg, duration=4000)


def _df(rows: list[dict[str, Any]]) -> Any:
    import pandas as pd

    return pd.DataFrame(rows)


def _scenario_options(workspace: Path, lang: str | None = None) -> dict[str, str]:
    opts = {}
    for s in be.list_scenarios(workspace):
        label = s["name"] if s["origin"] == "catalog" else f"{s['name']} {_t('common.workspace_suffix', lang)}"
        opts[label] = s["ref"]
    return opts


class _TabBase:
    """Base of the tab mixins of :class:`~vektorran.gui.app.VektorApp`: one session's state is shared by all tabs.

    PT-BR: Base dos mixins de aba do :class:`~vektorran.gui.app.VektorApp`: o estado de uma sessão é compartilhado
    por todas as abas.
    """

    # session state, set in VektorApp.__init__
    # PT: estado da sessão, definido em VektorApp.__init__
    ws: Path
    lang: str
    job: be.RunJob | None
    cmp_task: be.Task | None
    cmp_result: be.CompareResult | None
    loaded: dict[str, Any] | None
    created: dict[str, Any] | None
    _run_cb: Any
    _cmp_cb: Any
    if TYPE_CHECKING:  # pragma: no cover
        # widgets created by the other tabs (Panel objects, untyped)
        # PT: widgets criados pelas outras abas (objetos Panel, sem anotação de tipo)
        def __getattr__(self, name: str) -> Any: ...

    def tr(self, key: str, **fmt: Any) -> str:
        """Text of ``key`` in the session language (:func:`vektorran.gui.i18n.t`).

        PT-BR: Texto de ``key`` no idioma da sessão (:func:`vektorran.gui.i18n.t`).
        """
        return _t(key, self.lang, **fmt)

    def titles(self, *cols: str) -> dict[str, str]:
        """Tabulator ``titles`` (column -> translated header) for columns whose key is ``table.<col>``.

        PT-BR: ``titles`` do Tabulator (coluna -> cabeçalho traduzido) para colunas cuja chave é ``table.<col>``.
        """
        return {c: self.tr(f"table.{c}") for c in cols}
