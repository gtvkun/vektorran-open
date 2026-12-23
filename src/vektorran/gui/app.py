"""VektorRAN Panel application (``vektor gui``; needs ``pip install 'vektorran[gui]'``).

Tabs: Catalog, Scenario editor, New component, Run, Compare, Results, Training monitor
(:mod:`vektorran.gui.rl_monitor`). All logic lives in
:mod:`vektorran.gui.backend`; this module only builds widgets and plots (Bokeh, shipped
with Panel).

``build_app(workspace=None)`` returns the root Panel object (one per browser session);
``serve(port=5006, show=True, workspace=None)`` starts the server.

PT-BR: Aplicação Panel do VektorRAN (``vektor gui``; precisa de ``pip install 'vektorran[gui]'``).

Abas: Catalog, Scenario editor, New component, Run, Compare, Results, Training monitor. Toda a lógica fica em
:mod:`vektorran.gui.backend`; este módulo só monta widgets e gráficos (Bokeh, distribuído com o Panel).

``build_app(workspace=None)`` devolve o objeto Panel raiz (um por sessão de navegador);
``serve(port=5006, show=True, workspace=None)`` inicia o servidor.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import numpy as np

try:
    import panel as pn
    from bokeh.models import ColumnDataSource, HoverTool
    from bokeh.palettes import Category10_10
    from bokeh.plotting import figure
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    from vektorran.core.registry import MissingExtraError

    raise MissingExtraError("gui", "panel") from exc

from vektorran.core.config import COMPONENT_FIELDS
from vektorran.core.interfaces import KINDS
from vektorran.gui import backend as be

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


def _badge(status: str) -> str:
    return f'<span class="vk-badge" style="background:{STATUS_COLORS.get(status, "#666")}">{status}</span>'


def _esc(x: Any) -> str:
    return html.escape("" if x is None else str(x))


def card_html(c: dict[str, Any]) -> str:
    """HTML card of a component (summary, params table, references, lineage).

    PT-BR: Ficha HTML de um componente (resumo, tabela de parâmetros, referências, linhagem).
    """
    rows = "".join(
        f"<tr><td><b>{_esc(p['name'])}</b></td><td>{_esc(p['type'])}</td><td>{_esc(p['default'])}</td>"
        f"<td>{_esc(p['unit'])}</td><td>{_esc(p['range'])}</td><td>{_esc(p['description'])}</td></tr>"
        for p in c["params"]
    )
    table = (
        "<table><tr><th>param</th><th>type</th><th>default</th><th>unit</th><th>range</th><th>description</th></tr>"
        f"{rows}</table>"
        if rows
        else '<span class="vk-muted">no parameters</span>'
    )
    refs = "".join(f"<li>{_esc(r)}</li>" for r in c["references"]) or "<li class='vk-muted'>none</li>"
    lineage = " &rarr; ".join(_esc(x) for x in c["lineage"])
    extra = ""
    if c.get("requires_extra"):
        ok = "installed" if c["available"] else "<span class='vk-err'>not installed</span>"
        extra = f" &middot; needs extra [{_esc(c['requires_extra'])}] ({ok})"
    return (
        f'<div class="vk-card"><h4>{_esc(c["name"])}<span class="vk-kind">{_esc(c["kind"])}</span>'
        f'{_badge(c["status"])}<span class="vk-muted"> v{_esc(c["version"])}</span></h4>'
        f"<div>{_esc(c['summary'])}</div>"
        f'<div class="vk-muted">lineage: {lineage}{extra}'
        f"{' &middot; author: ' + _esc(c['author']) if c.get('author') else ''}</div>"
        f"<details><summary>parameters ({len(c['params'])}) and references</summary>{table}"
        f"<div><b>References</b><ul>{refs}</ul></div>"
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


def _layout_figure(height: int = 420) -> tuple[Any, dict[str, ColumnDataSource]]:
    f = figure(
        title="Layout (cells, UEs, serving links)", height=height, sizing_mode="stretch_width", match_aspect=True
    )
    src = {
        "serv": ColumnDataSource({"xs": [], "ys": []}),
        "bore": ColumnDataSource({"xs": [], "ys": []}),
        "cells": ColumnDataSource({"x": [], "y": [], "id": []}),
        "ues": ColumnDataSource({"x": [], "y": [], "id": [], "serving": []}),
    }
    f.multi_line("xs", "ys", source=src["serv"], color="#8c959f", alpha=0.35, line_width=1)
    f.multi_line("xs", "ys", source=src["bore"], color="#cf222e", line_width=2)
    f.scatter("x", "y", source=src["ues"], size=5, color="#0969da", alpha=0.8, legend_label="UE")
    f.scatter("x", "y", source=src["cells"], size=10, marker="triangle", color="#cf222e", legend_label="cell")
    f.add_tools(HoverTool(tooltips=[("id", "@id"), ("serving", "@serving")]))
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


def _param_widget(spec: be.WidgetSpec, value: Any) -> Any:
    """Panel widget for a :class:`~vektorran.gui.backend.WidgetSpec` (tooltip = description).

    PT-BR: Widget Panel para um :class:`~vektorran.gui.backend.WidgetSpec` (tooltip = descrição).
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
        opts = {("(none)" if o is None else str(o)): o for o in spec.options}
        val = value if value in spec.options else spec.options[0]
        return pn.widgets.Select(options=opts, value=val, **kw)
    if spec.nullable or spec.widget in ("yaml", "text"):
        ph = "empty = None" if spec.nullable else ""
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

    PT-BR: Widgets de uma lista de WidgetSpecs; ``values()`` os interpreta (gerando erro se inválidos).
    """

    def __init__(self, specs: list[be.WidgetSpec], values: dict[str, Any] | None = None, ncols: int = 2):
        values = values or {}
        self.specs = specs
        self.widgets = {s.name: _param_widget(s, values.get(s.name, s.default)) for s in specs}
        self.panel = pn.GridBox(*self.widgets.values(), ncols=ncols, sizing_mode="stretch_width")

    def values(self) -> dict[str, Any]:
        out, errs = {}, []
        for s in self.specs:
            try:
                out[s.name] = s.parse(self.widgets[s.name].value)
            except ValueError as exc:
                errs.append(str(exc))
        if errs:
            raise ValueError("; ".join(errs))
        return out


def _alert(text: str, kind: str = "info") -> Any:
    return pn.pane.Alert(text, alert_type=kind, sizing_mode="stretch_width")


def _notify(msg: str, kind: str = "info") -> None:
    notif = getattr(pn.state, "notifications", None)
    if notif is not None:
        getattr(notif, kind if kind in ("info", "success", "warning", "error") else "info")(msg, duration=4000)


def _df(rows: list[dict[str, Any]]) -> Any:
    import pandas as pd

    return pd.DataFrame(rows)


def _scenario_options(workspace: Path) -> dict[str, str]:
    opts = {}
    for s in be.list_scenarios(workspace):
        label = s["name"] if s["origin"] == "catalog" else f"{s['name']} (workspace)"
        opts[label] = s["ref"]
    return opts


# ============================================================================ app / aplicação
class VektorApp:
    """One GUI session. Attributes ``tabs`` and ``root`` hold the Panel objects.

    PT-BR: Uma sessão da GUI. Os atributos ``tabs`` e ``root`` guardam os objetos Panel.
    """

    def __init__(self, workspace: str | Path | None = None):
        self.ws = be.ensure_workspace(workspace)
        self.job: be.RunJob | None = None
        self.cmp_task: be.Task | None = None
        self.cmp_result: be.CompareResult | None = None
        self.loaded: dict[str, Any] | None = None
        self.created: dict[str, Any] | None = None
        self._run_cb: Any = None
        self._cmp_cb: Any = None
        self.tabs = pn.Tabs(
            ("Catalog", self._catalog_tab()),
            ("Scenario editor", self._editor_tab()),
            ("New component", self._new_tab()),
            ("Run", self._run_tab()),
            ("Compare", self._compare_tab()),
            ("Results", self._results_tab()),
            ("Training monitor", self._training_tab()),
            dynamic=False,
            sizing_mode="stretch_width",
        )
        header = pn.pane.Markdown(
            f"## VektorRAN &nbsp;<small>open 5G/6G system-level simulator</small>\n"
            f"Workspace: `{self.ws}` (scenarios, components, results)",
            sizing_mode="stretch_width",
        )
        self.root = pn.Column(
            pn.pane.HTML(f"<style>{CSS}</style>", height=0), header, self.tabs, sizing_mode="stretch_width"
        )

    def _training_tab(self) -> Any:
        """DRL training monitor (:mod:`vektorran.gui.rl_monitor`).

        PT-BR: Monitor de treino DRL (:mod:`vektorran.gui.rl_monitor`).
        """
        from vektorran.gui.rl_monitor import TrainingMonitor

        self.train_mon = TrainingMonitor()
        return self.train_mon.panel

    def refresh_scenarios(self) -> None:
        opts = _scenario_options(self.ws)
        for w in (self.ed_base, self.run_scn, self.cmp_scn):
            cur = w.value
            w.options = opts
            if cur in opts.values():
                w.value = cur
        self._render_scenarios()

    def refresh_components(self) -> None:
        """Update every component selector (after a new component was registered).

        PT-BR: Atualiza todo seletor de componente (depois que um novo componente foi registrado).
        """
        scheds = be.component_names("scheduler")
        self.cmp_scheds.options = scheds
        self.run_sched.options = ["(scenario)", *scheds]
        for path, e in self._ed_comp.items():
            opts = {n: n for n in be.component_names(e["kind"])}
            if path in be.OPTIONAL_COMPONENTS:
                opts = {"(none)": "", **opts}
            e["select"].options = opts
        self.new_base.options = be.component_names(self.new_kind.value)

    # ------------------------------------------------------------------ catalog / catálogo
    def _catalog_tab(self) -> Any:
        kinds = [k for k in KINDS if be.catalog_counts()[k]]
        self.cat_kind = _w(pn.widgets.Select, "Kind", options=["(all)", *kinds], value="(all)", width=200)
        self.cat_status = _w(
            pn.widgets.CheckButtonGroup,
            "Status",
            options=["validated", "tested", "experimental"],
            value=["validated", "tested", "experimental"],
        )
        self.cat_query = _w(pn.widgets.TextInput, "Search", placeholder="name, summary, reference, parameter ...")
        self.cat_count = pn.pane.Markdown("")
        self.cat_cards = pn.pane.HTML("", sizing_mode="stretch_width")
        self.cat_pick = _w(pn.widgets.Select, "Component", options=[], width=320)
        derive = _w(pn.widgets.Button, "Derive new component from it", button_type="primary")
        derive.on_click(self._catalog_derive)
        for w in (self.cat_kind, self.cat_status):
            w.param.watch(lambda e: self._render_catalog(), "value")
        self.cat_query.param.watch(lambda e: self._render_catalog(), "value_input")
        self._render_catalog()

        self.scn_html = pn.pane.HTML("", sizing_mode="stretch_width")
        self.scn_tree = pn.pane.HTML("", sizing_mode="stretch_width")
        self.scn_pick = _w(pn.widgets.Select, "Scenario", options={}, width=320)
        use = _w(pn.widgets.Button, "Use as base in the editor", button_type="primary")
        use.on_click(self._catalog_use_scenario)
        self._render_scenarios()

        comps = pn.Column(
            pn.Row(self.cat_kind, self.cat_query, self.cat_status, sizing_mode="stretch_width"),
            pn.Row(self.cat_pick, derive),
            self.cat_count,
            self.cat_cards,
            sizing_mode="stretch_width",
        )
        scns = pn.Column(
            pn.Row(self.scn_pick, use),
            pn.pane.Markdown("#### Inheritance (`extends`)"),
            self.scn_tree,
            self.scn_html,
            sizing_mode="stretch_width",
        )
        return pn.Tabs(("Components", comps), ("Scenarios", scns), sizing_mode="stretch_width")

    def _render_catalog(self) -> None:
        kind = None if self.cat_kind.value == "(all)" else self.cat_kind.value
        query = self.cat_query.value_input if self.cat_query.value_input is not None else self.cat_query.value
        cards = be.list_components(kind, query or "", self.cat_status.value or ["__none__"])
        self.cat_count.object = f"**{len(cards)}** component(s)"
        self.cat_cards.object = "".join(card_html(c) for c in cards)
        self.cat_pick.options = {c["ref"]: c["ref"] for c in cards}

    def _render_scenarios(self) -> None:
        scns = be.list_scenarios(self.ws)
        descr = {s["name"]: s["description"] for s in scns}
        self.scn_tree.object = tree_html(be.scenario_tree(scns), descr)
        rows = []
        for s in scns:
            err = f"<div class='vk-err'>{_esc(s['error'])}</div>" if s["error"] else ""
            rows.append(
                f'<div class="vk-card"><h4>{_esc(s["name"])}<span class="vk-kind">{_esc(s["origin"])}</span></h4>'
                f"<div>{_esc(s['description'])}</div>"
                f'<div class="vk-muted">lineage: {" &rarr; ".join(_esc(x) for x in s["lineage"])} &middot; '
                f"deployment {_esc(s['deployment'])} &middot; scheduler {_esc(s['scheduler'])} &middot; "
                f"traffic {_esc(s['traffic'])}</div>{err}</div>"
            )
        self.scn_html.object = "".join(rows)
        self.scn_pick.options = {
            (s["name"] + (" (workspace)" if s["origin"] != "catalog" else "")): s["ref"] for s in scns
        }

    def _catalog_derive(self, _e: Any = None) -> None:
        if not self.cat_pick.value:
            return
        kind, name = self.cat_pick.value.split("/", 1)
        self.new_kind.value = kind
        self.new_base.value = name
        self.tabs.active = 2

    def _catalog_use_scenario(self, _e: Any = None) -> None:
        if self.scn_pick.value:
            self.ed_base.value = self.scn_pick.value
            self.tabs.active = 1

    # ------------------------------------------------------------------ editor
    def _editor_tab(self) -> Any:
        opts = _scenario_options(self.ws)
        self.ed_base = _w(pn.widgets.Select, "Base scenario (extends)", options=opts, value=opts.get("minimal"))
        self.ed_name = _w(pn.widgets.TextInput, "New scenario name", value="my_scenario")
        self.ed_desc = _w(pn.widgets.TextInput, "Description", value="")
        self.ed_sections = pn.Accordion(sizing_mode="stretch_width", toggle=False)
        self.ed_msgs = pn.Column(sizing_mode="stretch_width")
        self.ed_yaml = pn.widgets.CodeEditor(
            value="", language="yaml", readonly=True, height=420, sizing_mode="stretch_width"
        )
        b_prev = _w(pn.widgets.Button, "Validate + preview", button_type="primary")
        b_save = _w(pn.widgets.Button, "Save as new scenario", button_type="success")
        b_run = _w(pn.widgets.Button, "Save and open in Run")
        b_prev.on_click(lambda e: self._editor_preview())
        b_save.on_click(lambda e: self._editor_save())
        b_run.on_click(lambda e: self._editor_save(open_run=True))
        self.ed_base.param.watch(lambda e: self._editor_load(), "value")
        self._ed_comp: dict[str, dict[str, Any]] = {}
        self._ed_scalar: dict[str, ParamsForm] = {}
        self._editor_load()
        left = pn.Column(
            pn.Row(self.ed_base, self.ed_name, self.ed_desc, sizing_mode="stretch_width"),
            pn.pane.Markdown(
                "Pick components per kind and edit parameters; only the values that differ from the base are "
                "written to the new YAML (`extends: <base>`)."
            ),
            self.ed_sections,
            sizing_mode="stretch_width",
        )
        right = pn.Column(pn.Row(b_prev, b_save, b_run), self.ed_msgs, self.ed_yaml, sizing_mode="stretch_width")
        return pn.Row(left, right, sizing_mode="stretch_width")

    def _editor_load(self) -> None:
        try:
            st = be.editor_state(self.ed_base.value)
        except Exception as exc:
            self.ed_msgs.objects = [_alert(f"cannot load base: {exc}", "danger")]
            return
        self._ed_state = st
        self._ed_comp, self._ed_scalar = {}, {}
        panels = []
        groups: dict[str, list[Any]] = {}
        for path, kind in COMPONENT_FIELDS:
            cur = st["components"][path]
            names = be.component_names(kind)
            opts = {n: n for n in names}
            if path in be.OPTIONAL_COMPONENTS:
                opts = {"(none)": "", **opts}
            sel = _w(pn.widgets.Select, f"{path} ({kind})", options=opts, value=cur["name"] or "", width=300)
            holder = pn.Column(sizing_mode="stretch_width")
            entry = {"kind": kind, "select": sel, "holder": holder, "form": None}
            self._ed_comp[path] = entry

            def rebuild(_e: Any = None, path: str = path) -> None:
                self._editor_component_form(path)

            sel.param.watch(rebuild, "value")
            self._editor_component_form(path)
            group = path.split(".")[0]
            groups.setdefault(group, []).append(pn.Column(sel, holder, sizing_mode="stretch_width"))
        for sec, _m in be.SCALAR_SECTIONS:
            specs = be.section_widget_specs(sec)
            vals = {s.name: st["scalars"].get(f"{sec}.{s.name}") for s in specs}
            form = ParamsForm(specs, vals, ncols=3)
            self._ed_scalar[sec] = form
            groups.setdefault(sec.split(".")[0], []).insert(0, pn.Column(pn.pane.Markdown(f"**{sec}**"), form.panel))
        self.ed_metrics = _w(
            pn.widgets.MultiChoice, "metrics", options=be.component_names("metric"), value=st["metrics"]
        )
        groups.setdefault("metrics", []).append(self.ed_metrics)
        order = [
            "simulation",
            "carrier",
            "deployment",
            "mobility",
            "channel",
            "antenna",
            "phy",
            "mac",
            "traffic",
            "rrm",
        ]
        order += [g for g in groups if g not in order]
        for g in order:
            if g in groups:
                panels.append(pn.Column(*groups[g], name=g, sizing_mode="stretch_width"))
        self.ed_sections.objects = panels
        self.ed_name.value = f"{st['name']}_custom" if st["name"] else "my_scenario"
        self.ed_msgs.objects = [pn.pane.Markdown(f"Base lineage: {' → '.join(st['lineage']) or '(defaults)'}")]
        self.ed_yaml.value = ""

    def _editor_component_form(self, path: str) -> None:
        e = self._ed_comp[path]
        name = e["select"].value
        if not name:
            e["form"] = None
            e["holder"].objects = []
            return
        cur = self._ed_state["components"][path]
        vals = cur["params"] if name == cur["name"] else {}
        specs = be.component_widget_specs(e["kind"], name)
        form = ParamsForm(specs, vals)
        e["form"] = form
        card = be.card_dict(be.registry.get_card(e["kind"], name))
        info = pn.pane.HTML(
            f'<span class="vk-muted">{_esc(card["summary"])}</span>{_badge(card["status"])}',
            sizing_mode="stretch_width",
        )
        e["holder"].objects = [info, form.panel] if specs else [info]

    def editor_child(self) -> dict[str, Any]:
        """Child scenario dict from the current editor widgets (raises ValueError on bad input).

        PT-BR: Dict do cenário filho a partir dos widgets atuais do editor (levanta ValueError com entrada inválida).
        """
        comps: dict[str, Any] = {}
        errs = []
        for path, e in self._ed_comp.items():
            if not e["select"].value:
                comps[path] = None
                continue
            try:
                params = e["form"].values() if e["form"] else {}
            except ValueError as exc:
                errs.append(f"{path}: {exc}")
                continue
            perr = be.validate_params(e["kind"], e["select"].value, params)
            errs += [f"{path}.params.{m}" for m in perr]
            comps[path] = {"name": e["select"].value, "params": params}
        scalars = {}
        for sec, form in self._ed_scalar.items():
            try:
                scalars.update({f"{sec}.{k}": v for k, v in form.values().items()})
            except ValueError as exc:
                errs.append(f"{sec}: {exc}")
        if errs:
            raise ValueError("\n".join(errs))
        return be.make_child(
            self.ed_base.value,
            self.ed_name.value.strip() or "my_scenario",
            self.ed_desc.value,
            components=comps,
            scalars=scalars,
            metrics=list(self.ed_metrics.value),
        )

    def _editor_preview(self) -> tuple[dict[str, Any] | None, bool]:
        try:
            child = self.editor_child()
        except ValueError as exc:
            self.ed_msgs.objects = [_alert("**Invalid input**\n\n" + str(exc).replace("\n", "\n\n"), "danger")]
            return None, False
        self.ed_yaml.value = be.child_yaml(child)
        cfg, errors = be.validate_child(child)
        if errors:
            self.ed_msgs.objects = [
                _alert("**Validation errors**\n\n" + "\n\n".join(f"- {e}" for e in errors), "danger")
            ]
            return child, False
        assert cfg is not None, "validate_child returns a config when there are no errors"
        self.ed_msgs.objects = [
            _alert(
                f"Valid: {cfg.name} ({' → '.join(cfg.lineage)}), {cfg.carrier.n_rb} RBs, "
                f"scheduler {cfg.mac.scheduler.name}",
                "success",
            )
        ]
        return child, True

    def _editor_save(self, open_run: bool = False) -> None:
        child, ok = self._editor_preview()
        if not ok or child is None:
            return
        path = be.save_scenario(child, self.ws / "scenarios" / f"{child['name']}.yaml")
        self.ed_msgs.append(_alert(f"Saved `{path}`", "success"))
        self.refresh_scenarios()
        if open_run:
            self.run_scn.value = str(path.resolve())
            self.tabs.active = 3

    # ------------------------------------------------------------------ new component / novo componente
    def _new_tab(self) -> Any:
        kinds = [k for k in KINDS if be.catalog_counts()[k]]
        self.new_kind = _w(
            pn.widgets.Select, "Kind", options=kinds, value="scheduler" if "scheduler" in kinds else kinds[0]
        )
        self.new_base = _w(
            pn.widgets.Select, "Base component (--from)", options=be.component_names(self.new_kind.value)
        )
        self.new_name = _w(pn.widgets.TextInput, "New name (lower_snake_case)", value="my_component")
        self.new_dir = _w(pn.widgets.TextInput, "Folder", value=str(self.ws / "components"))
        self.new_kind.param.watch(lambda e: setattr(self.new_base, "options", be.component_names(e.new)), "value")
        b_create = _w(pn.widgets.Button, "Create (vektor new)", button_type="primary")
        b_save = _w(pn.widgets.Button, "Save edits")
        b_test = _w(pn.widgets.Button, "Run contract tests + smoke run", button_type="success")
        b_pytest = _w(pn.widgets.Button, "Run generated pytest")
        b_create.on_click(lambda e: self._new_create())
        b_save.on_click(lambda e: self._new_save())
        b_test.on_click(lambda e: self._new_test())
        b_pytest.on_click(lambda e: self._new_pytest())
        self.new_msgs = pn.Column(sizing_mode="stretch_width")
        self.new_files = pn.Tabs(sizing_mode="stretch_width")
        self.new_editors: dict[str, Any] = {}
        self.new_results = pn.Column(sizing_mode="stretch_width")
        return pn.Column(
            pn.pane.Markdown(
                "Derive a new component from an existing one: the scaffold of `vektor new` writes the module "
                "(class deriving from the base + card), a contract test and an example scenario. Edit the code here "
                "or in your editor, then run the contract tests."
            ),
            pn.Row(self.new_kind, self.new_base, self.new_name, self.new_dir, sizing_mode="stretch_width"),
            pn.Row(b_create, b_save, b_test, b_pytest),
            self.new_msgs,
            self.new_files,
            self.new_results,
            sizing_mode="stretch_width",
        )

    def _new_create(self) -> None:
        try:
            files = be.create_component(
                self.new_kind.value, self.new_base.value, self.new_name.value.strip(), self.new_dir.value
            )
        except Exception as exc:
            self.new_msgs.objects = [_alert(f"{type(exc).__name__}: {exc}", "danger")]
            return
        self.created = {"kind": self.new_kind.value, "name": self.new_name.value.strip(), "files": files}
        self.new_editors = {}
        tabs = []
        for role, f in files.items():
            lang = "yaml" if f["path"].endswith(".yaml") else "python"
            ed = pn.widgets.CodeEditor(value=f["content"], language=lang, height=420, sizing_mode="stretch_width")
            self.new_editors[role] = ed
            tabs.append(
                (Path(f["path"]).name, pn.Column(pn.pane.Markdown(f"`{f['path']}`"), ed, sizing_mode="stretch_width"))
            )
        self.new_files.objects = []
        for title, obj in tabs:
            self.new_files.append((title, obj))
        self.new_msgs.objects = [_alert(f"Created `{Path(files['module']['path']).parent}`", "success")]
        self.new_results.objects = []

    def _new_save(self) -> None:
        if not self.created:
            return
        for role, ed in self.new_editors.items():
            Path(self.created["files"][role]["path"]).write_text(ed.value, encoding="utf-8")
        self.new_msgs.objects = [_alert("Saved.", "success")]

    def _new_test(self) -> None:
        if not self.created:
            self.new_msgs.objects = [_alert("Create a component first.", "warning")]
            return
        self._new_save()
        c = self.created
        res = be.test_component(c["kind"], c["name"], c["files"]["module"]["path"], c["files"]["example"]["path"])
        objs: list[Any] = []
        if res.get("error"):
            objs.append(_alert(res["error"], "danger"))
            if res.get("traceback"):
                objs.append(pn.pane.Markdown(f"```\n{res['traceback']}\n```"))
        else:
            kind = "success" if res["ok"] else "danger"
            objs.append(_alert(f"{res['passed']} passed, {res['failed']} failed, {res['warnings']} warnings", kind))
            if res["smoke"]:
                objs.append(
                    _alert(f"Smoke run: {res['smoke']['message']}", "success" if res["smoke"]["ok"] else "danger")
                )
            objs.append(
                pn.widgets.Tabulator(_df(res["results"]), disabled=True, sizing_mode="stretch_width", show_index=False)
            )
            if res["ok"]:
                objs.append(
                    pn.pane.Markdown(
                        f"The component is registered in this session: it appears in the catalog and the editor. "
                        f"Compare it with its base in the Compare tab (scenario `{c['files']['example']['path']}`)."
                    )
                )
        self.new_results.objects = objs
        self._render_catalog()
        self.refresh_components()
        self.refresh_scenarios()

    def _new_pytest(self) -> None:
        if not self.created:
            return
        self._new_save()
        res = be.run_pytest(Path(self.created["files"]["module"]["path"]).parent)
        self.new_results.objects = [
            _alert("pytest passed" if res["ok"] else "pytest failed", "success" if res["ok"] else "danger"),
            pn.pane.Markdown(f"```\n{res['output'][-4000:]}\n```", sizing_mode="stretch_width"),
        ]

    # ------------------------------------------------------------------ run / execução
    def _run_tab(self) -> Any:
        opts = _scenario_options(self.ws)
        self.run_scn = _w(pn.widgets.Select, "Scenario", options=opts, value=opts.get("minimal"))
        self.run_slots = _w(pn.widgets.IntInput, "Slots (empty = scenario)", value=200, start=1)
        self.run_seed = _w(pn.widgets.IntInput, "Seed (empty = scenario)", value=None)
        self.run_sched = _w(
            pn.widgets.Select, "Scheduler override", options=["(scenario)", *be.component_names("scheduler")]
        )
        self.run_save = _w(pn.widgets.Checkbox, "Save results to workspace", value=True)
        self.b_run = _w(pn.widgets.Button, "Run", button_type="primary")
        self.b_cancel = _w(pn.widgets.Button, "Cancel", button_type="danger", disabled=True)
        self.b_run.on_click(lambda e: self._run_start())
        self.b_cancel.on_click(lambda e: self._run_cancel())
        self.run_prog = pn.indicators.Progress(value=0, max=100, sizing_mode="stretch_width")
        self.run_status = pn.pane.Markdown("idle")
        self.run_summary = pn.Column(sizing_mode="stretch_width")

        self.f_cell = _line_figure("Mean cell throughput per slot", "slot", "Mb/s")
        self.s_cell = ColumnDataSource({"x": [], "y": [], "ma": []})
        self.f_cell.line("x", "y", source=self.s_cell, color="#8c959f", alpha=0.5, legend_label="per slot")
        self.f_cell.line("x", "ma", source=self.s_cell, color="#0969da", line_width=2, legend_label="moving avg")
        self.f_bler = _line_figure("BLER (NACK ratio of scheduled UEs)", "slot", "BLER")
        self.s_bler = ColumnDataSource({"x": [], "y": [], "ma": []})
        self.f_bler.scatter("x", "y", source=self.s_bler, size=2, color="#8c959f", alpha=0.5)
        self.f_bler.line("x", "ma", source=self.s_bler, color="#cf222e", line_width=2)
        self.f_tput = _cdf_figure("UE throughput CDF", "Mb/s")
        self.s_tput = ColumnDataSource({"x": [], "y": []})
        self.f_tput.step("x", "y", source=self.s_tput, mode="after", line_width=2)
        self.f_sinr = _cdf_figure("SINR CDF", "dB")
        self.s_wb = ColumnDataSource({"x": [], "y": []})
        self.s_eff = ColumnDataSource({"x": [], "y": []})
        self.f_sinr.step("x", "y", source=self.s_wb, mode="after", line_width=2, legend_label="wideband (geometry)")
        self.f_sinr.step(
            "x", "y", source=self.s_eff, mode="after", line_width=2, color="#cf222e", legend_label="effective"
        )
        self.f_sinr.legend.location = "top_left"
        self.f_lay, self.s_lay = _layout_figure()
        plots = pn.GridBox(
            pn.pane.Bokeh(self.f_tput),
            pn.pane.Bokeh(self.f_sinr),
            pn.pane.Bokeh(self.f_cell),
            pn.pane.Bokeh(self.f_bler),
            ncols=2,
            sizing_mode="stretch_width",
        )
        return pn.Column(
            pn.Row(self.run_scn, self.run_slots, self.run_seed, self.run_sched, sizing_mode="stretch_width"),
            pn.Row(self.b_run, self.b_cancel, self.run_save),
            self.run_prog,
            self.run_status,
            plots,
            pn.Row(
                pn.pane.Bokeh(self.f_lay, sizing_mode="stretch_width"), self.run_summary, sizing_mode="stretch_width"
            ),
            sizing_mode="stretch_width",
        )

    def _run_cancel(self) -> None:
        """Cancel the running job, if any. PT-BR: Cancela o job em execução, se houver."""
        if self.job:
            self.job.cancel()

    def _run_start(self) -> None:
        if self.job is not None and not self.job.done:
            return
        ov = {}
        if self.run_sched.value != "(scenario)":
            ov["mac.scheduler"] = self.run_sched.value
        self.job = be.RunJob(
            self.run_scn.value,
            n_slots=self.run_slots.value,
            seed=self.run_seed.value,
            overrides=ov,
            record=self.run_save.value,
        ).start()
        self.b_run.disabled, self.b_cancel.disabled = True, False
        self.run_summary.objects = []
        self._layout_drawn = False
        if self._run_cb is None:
            self._run_cb = pn.state.add_periodic_callback(self._run_poll, period=500)
        else:
            self._run_cb.start()

    def _run_poll(self) -> None:
        job = self.job
        if job is None:
            return
        snap = job.snapshot()
        self.run_prog.value = int(100 * job.fraction)
        self.run_status.object = f"**{job.state}** — slot {snap['slot']}/{snap['n_slots']}"
        x = snap["slots"]
        self.s_cell.data = {"x": x, "y": snap["mean_cell_tput_mbps"], "ma": snap["mean_cell_tput_mbps_ma"]}
        self.s_bler.data = {"x": x, "y": snap["bler"], "ma": snap["bler_ma"]}
        self.s_tput.data = _cdf_data(snap["ue_tput_mbps"])
        self.s_wb.data = _cdf_data(snap["wideband_sinr_db"])
        self.s_eff.data = _cdf_data(snap["eff_sinr_db"])
        lay = job.layout()
        if lay is not None:
            _update_layout(self.s_lay, lay)
        if job.done:
            if self._run_cb is not None:
                self._run_cb.stop()
            self.b_run.disabled, self.b_cancel.disabled = False, True
            self._run_finish()

    def _run_finish(self) -> None:
        job = self.job
        assert job is not None
        if job.state == "error":
            self.run_summary.objects = [_alert(f"```\n{job.error[-3000:]}\n```", "danger")]
            return
        rows = [{"metric": k, "value": v} for k, v in job.summary().items()]
        objs: list[Any] = [
            pn.pane.Markdown(f"**{job.state}** in {job.wall_s:.1f} s"),
            pn.widgets.Tabulator(_df(rows), disabled=True, show_index=False, width=380),
        ]
        if self.run_save.value and job.results is not None and job.results.dataset is not None:
            name = job.sim.config.name if job.sim is not None else "run"
            out = self.ws / "results" / f"{name}_{be.timestamp()}"
            try:
                job.save(out)
                objs.append(_alert(f"Saved to `{out}`", "success"))
                self._results_refresh()
            except Exception as exc:
                objs.append(_alert(f"save failed: {exc}", "warning"))
        self.run_summary.objects = objs

    # ------------------------------------------------------------------ compare / comparação
    def _compare_tab(self) -> Any:
        opts = _scenario_options(self.ws)
        self.cmp_scn = _w(pn.widgets.Select, "Scenario", options=opts, value=opts.get("minimal"))
        self.cmp_scheds = _w(
            pn.widgets.MultiChoice,
            "Schedulers",
            options=be.component_names("scheduler"),
            value=["round_robin", "proportional_fair", "max_ci"],
        )
        self.cmp_slots = _w(pn.widgets.IntInput, "Slots", value=200, start=1)
        self.cmp_seed = _w(pn.widgets.IntInput, "Seed (empty = scenario)", value=None)
        b = _w(pn.widgets.Button, "Compare", button_type="primary")
        bc = _w(pn.widgets.Button, "Cancel", button_type="danger")
        b.on_click(lambda e: self._cmp_start())
        bc.on_click(lambda e: self._cmp_cancel())
        self.cmp_prog = pn.indicators.Progress(value=0, max=100, sizing_mode="stretch_width")
        self.cmp_status = pn.pane.Markdown("")
        self.cmp_table = pn.Column(sizing_mode="stretch_width")
        self.f_cmp_tput = _cdf_figure("UE throughput CDF", "Mb/s", height=340)
        self.f_cmp_sinr = _cdf_figure("Mean effective SINR CDF", "dB", height=340)
        self.cmp_plots = pn.Row(
            pn.pane.Bokeh(self.f_cmp_tput, sizing_mode="stretch_width"),
            pn.pane.Bokeh(self.f_cmp_sinr, sizing_mode="stretch_width"),
            sizing_mode="stretch_width",
        )
        self.cmp_download = _w(
            pn.widgets.FileDownload,
            "Download CSV",
            callback=self._cmp_csv,
            filename="compare.csv",
            button_type="default",
            disabled=True,
        )
        return pn.Column(
            pn.pane.Markdown("Same scenario and seed for every scheduler (common random numbers)."),
            pn.Row(self.cmp_scn, self.cmp_scheds, self.cmp_slots, self.cmp_seed, sizing_mode="stretch_width"),
            pn.Row(b, bc, self.cmp_download),
            self.cmp_prog,
            self.cmp_status,
            self.cmp_table,
            self.cmp_plots,
            sizing_mode="stretch_width",
        )

    def _cmp_cancel(self) -> None:
        """Cancel the running comparison, if any. PT-BR: Cancela a comparação em execução, se houver."""
        if self.cmp_task:
            self.cmp_task.cancel()

    def _cmp_start(self) -> None:
        if self.cmp_task is not None and self.cmp_task.running:
            return
        scn, scheds = self.cmp_scn.value, list(self.cmp_scheds.value)
        n, seed = self.cmp_slots.value, self.cmp_seed.value
        if not scheds:
            self.cmp_status.object = "Pick at least one scheduler."
            return
        self.cmp_task = be.Task(
            lambda prog, canc: be.compare_schedulers(scn, scheds, n, seed, None, prog, canc)
        ).start()
        if self._cmp_cb is None:
            self._cmp_cb = pn.state.add_periodic_callback(self._cmp_poll, period=500)
        else:
            self._cmp_cb.start()

    def _cmp_poll(self) -> None:
        t = self.cmp_task
        if t is None:
            return
        self.cmp_prog.value = int(100 * t.fraction)
        self.cmp_status.object = f"**{t.state}** {t.message}"
        if t.running:
            return
        if self._cmp_cb is not None:
            self._cmp_cb.stop()
        if t.state == "error":
            self.cmp_table.objects = [_alert(f"```\n{t.error[-3000:]}\n```", "danger")]
        elif t.state == "done":
            self.show_compare(t.result)

    def show_compare(self, res: be.CompareResult) -> None:
        self.cmp_result = res
        objs: list[Any] = [
            pn.pane.Markdown(f"Scenario **{res.scenario}**, seed {res.seed}, {res.n_slots} slots"),
            pn.widgets.Tabulator(_df(res.rows), disabled=True, show_index=False, sizing_mode="stretch_width"),
        ]
        for k, v in res.errors.items():
            objs.append(_alert(f"{k}: {v}", "warning"))
        self.cmp_table.objects = objs
        f1 = _cdf_figure("UE throughput CDF", "Mb/s", height=340)
        f2 = _cdf_figure("Mean effective SINR CDF", "dB", height=340)
        for i, name in enumerate(res.ue_tput_mbps):
            c = PALETTE[i % len(PALETTE)]
            f1.step(
                "x",
                "y",
                source=ColumnDataSource(_cdf_data(res.ue_tput_mbps[name])),
                color=c,
                line_width=2,
                legend_label=name,
                mode="after",
            )
            f2.step(
                "x",
                "y",
                source=ColumnDataSource(_cdf_data(res.eff_sinr_db[name])),
                color=c,
                line_width=2,
                legend_label=name,
                mode="after",
            )
        for f in (f1, f2):
            if f.legend:
                f.legend.location = "bottom_right"
                f.legend.click_policy = "hide"
        self.cmp_plots.objects = [
            pn.pane.Bokeh(f1, sizing_mode="stretch_width"),
            pn.pane.Bokeh(f2, sizing_mode="stretch_width"),
        ]
        self.cmp_download.disabled = False
        be.compare_to_csv(res, self.ws / "compare" / f"{res.scenario}_{be.timestamp()}.csv")

    def _cmp_csv(self) -> Any:
        import io

        return io.StringIO(be.compare_to_csv(self.cmp_result) if self.cmp_result else "")

    # ------------------------------------------------------------------ results / resultados
    def _results_tab(self) -> Any:
        self.res_pick = _w(pn.widgets.Select, "Saved results (workspace)", options={}, sizing_mode="stretch_width")
        self.res_path = _w(pn.widgets.TextInput, "... or a folder / results.nc path", sizing_mode="stretch_width")
        b_load = _w(pn.widgets.Button, "Load", button_type="primary")
        b_ref = _w(pn.widgets.Button, "Refresh list")
        b_load.on_click(lambda e: self._results_load())
        b_ref.on_click(lambda e: self._results_refresh())
        self.res_body = pn.Column(sizing_mode="stretch_width")
        self._results_refresh()
        return pn.Column(
            pn.Row(self.res_pick, b_ref, sizing_mode="stretch_width"),
            pn.Row(self.res_path, b_load, sizing_mode="stretch_width"),
            self.res_body,
            sizing_mode="stretch_width",
        )

    def _results_refresh(self) -> None:
        items = be.list_saved_results(self.ws / "results")
        self.res_pick.options = {f"{r['folder']} — {r['scenario']} {r['scheduler']}": r["path"] for r in items}

    def _results_load(self) -> None:
        path = self.res_path.value.strip() or self.res_pick.value
        if not path:
            return
        try:
            self.loaded = be.load_results(path)
        except Exception as exc:
            self.res_body.objects = [_alert(f"{type(exc).__name__}: {exc}", "danger")]
            return
        self.show_results(self.loaded)

    def show_results(self, loaded: dict[str, Any]) -> None:
        cur = be.results_curves(loaded)
        ov = be.provenance_overview(loaded["provenance"])
        objs: list[Any] = [pn.pane.Markdown(f"`{loaded['path']}` — lineage: {' → '.join(ov['lineage'] or [])}")]
        summary = [{"metric": k, "value": v} for k, v in loaded["summary"].items()]
        comps = ov.pop("components")
        objs.append(
            pn.Row(
                pn.widgets.Tabulator(_df(summary), disabled=True, show_index=False, width=380),
                pn.widgets.Tabulator(_df(comps), disabled=True, show_index=False, sizing_mode="stretch_width"),
                sizing_mode="stretch_width",
            )
        )
        figs = []
        if "ue_tput_mbps" in cur:
            f = _cdf_figure("UE throughput CDF", "Mb/s")
            f.step("x", "y", source=ColumnDataSource(_cdf_data(cur["ue_tput_mbps"])), mode="after", line_width=2)
            figs.append(f)
        if "wideband_sinr_db" in cur or "eff_sinr_db" in cur:
            f = _cdf_figure("SINR CDF", "dB")
            if "wideband_sinr_db" in cur:
                f.step(
                    "x",
                    "y",
                    source=ColumnDataSource(_cdf_data(cur["wideband_sinr_db"])),
                    mode="after",
                    line_width=2,
                    legend_label="wideband",
                )
            if "eff_sinr_db" in cur:
                f.step(
                    "x",
                    "y",
                    source=ColumnDataSource(_cdf_data(cur["eff_sinr_db"])),
                    mode="after",
                    line_width=2,
                    color="#cf222e",
                    legend_label="effective",
                )
            f.legend.location = "top_left"
            figs.append(f)
        if "mean_cell_tput_mbps" in cur:
            f = _line_figure("Mean cell throughput per recorded slot", "slot", "Mb/s")
            f.line(cur["slots"], cur["mean_cell_tput_mbps"], line_width=1)
            figs.append(f)
        if "layout" in cur:
            f, src = _layout_figure(height=320)
            _update_layout(src, cur["layout"])
            figs.append(f)
        if figs:
            objs.append(pn.GridBox(*[pn.pane.Bokeh(f) for f in figs], ncols=2, sizing_mode="stretch_width"))
        objs.append(
            pn.Card(
                pn.pane.JSON(ov, depth=2, sizing_mode="stretch_width"), title="Provenance (overview)", collapsed=False
            )
        )
        objs.append(
            pn.Card(
                pn.pane.JSON(
                    json.loads(json.dumps(loaded["provenance"], default=str)), depth=1, sizing_mode="stretch_width"
                ),
                title="Provenance (full)",
                collapsed=True,
            )
        )
        self.res_body.objects = objs


def build_app(workspace: str | Path | None = None) -> Any:
    """Build the GUI for one session and return its root Panel object.

    PT-BR: Monta a GUI para uma sessão e devolve o seu objeto Panel raiz.
    """
    pn.extension("tabulator", "codeeditor", notifications=True, sizing_mode="stretch_width")
    app = VektorApp(workspace)
    root: Any = app.root  # access from tests / notebooks / PT: acesso por testes / notebooks
    root.vektor_app = app  # access from tests / notebooks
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


if __name__ == "__main__":  # pragma: no cover
    serve()
