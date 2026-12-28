"""The "Scenario editor" tab of the Panel app.

PT-BR: Aba "Editor de cenários" (Scenario editor) da aplicação Panel.
"""

from __future__ import annotations

from typing import Any

import panel as pn

from vektorran.core.config import COMPONENT_FIELDS
from vektorran.gui import backend as be
from vektorran.gui.app.common import (
    ParamsForm,
    _alert,
    _badge,
    _esc,
    _html,
    _scenario_options,
    _TabBase,
    _w,
)


class EditorTab(_TabBase):
    """The "Scenario editor" tab of :class:`~vektorran.gui.app.VektorApp` (a mixin).

    PT-BR: A aba "Editor de cenários" (Scenario editor) do :class:`~vektorran.gui.app.VektorApp` (um mixin).
    """

    # ------------------------------------------------------------------ editor
    def _editor_tab(self) -> Any:
        opts = _scenario_options(self.ws, self.lang)
        self.ed_base = _w(pn.widgets.Select, self.tr("ed.base"), options=opts, value=opts.get("minimal"))
        self.ed_name = _w(pn.widgets.TextInput, self.tr("ed.name"), value="my_scenario")
        self.ed_desc = _w(pn.widgets.TextInput, self.tr("ed.description"), value="")
        self.ed_sections = pn.Accordion(sizing_mode="stretch_width", toggle=False)
        self.ed_msgs = pn.Column(sizing_mode="stretch_width")
        self.ed_yaml = pn.widgets.CodeEditor(
            value="", language="yaml", readonly=True, height=420, sizing_mode="stretch_width"
        )
        b_prev = _w(pn.widgets.Button, self.tr("ed.preview"))
        b_save = _w(pn.widgets.Button, self.tr("ed.save"), button_type="primary")
        b_run = _w(pn.widgets.Button, self.tr("ed.save_run"))
        b_prev.on_click(lambda e: self._editor_preview())
        b_save.on_click(lambda e: self._editor_save())
        b_run.on_click(lambda e: self._editor_save(open_run=True))
        self.ed_base.param.watch(lambda e: self._editor_load(), "value")
        self._ed_comp: dict[str, dict[str, Any]] = {}
        self._ed_scalar: dict[str, ParamsForm] = {}
        self._editor_load()
        # inputs and actions on top, then sections (left) and messages + YAML (right)
        # PT: campos e ações no topo; abaixo, as seções (à esquerda) e as mensagens + YAML (à direita)
        left = pn.Column(pn.pane.Markdown(self.tr("ed.help")), self.ed_sections, sizing_mode="stretch_width")
        right = pn.Column(self.ed_msgs, self.ed_yaml, sizing_mode="stretch_width")
        return pn.Column(
            pn.Row(self.ed_base, self.ed_name, self.ed_desc, sizing_mode="stretch_width"),
            pn.FlexBox(b_prev, b_save, b_run, flex_wrap="wrap", sizing_mode="stretch_width"),
            pn.Row(left, right, sizing_mode="stretch_width"),
            sizing_mode="stretch_width",
        )

    def _editor_load(self) -> None:
        try:
            st = be.editor_state(self.ed_base.value)
        except Exception as exc:
            self.ed_msgs.objects = [_alert(self.tr("ed.cannot_load", error=exc), "danger")]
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
                opts = {self.tr("common.none"): "", **opts}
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
            form = ParamsForm(specs, vals, ncols=3, lang=self.lang)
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
        self.ed_msgs.objects = [
            pn.pane.Markdown(self.tr("ed.base_lineage", lineage=" → ".join(st["lineage"]) or self.tr("ed.defaults")))
        ]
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
        form = ParamsForm(specs, vals, lang=self.lang)
        e["form"] = form
        card = be.card_dict(be.registry.get_card(e["kind"], name))
        info = _html(
            f'<span class="vk-muted">{_esc(card["summary"])}</span>{_badge(card["status"], self.lang)}',
            sizing_mode="stretch_width",
        )
        e["holder"].objects = [info, form.panel] if specs else [info]

    def editor_child(self) -> dict[str, Any]:
        """Child scenario dict from the current editor widgets (raises ValueError on bad input).

        PT-BR: Dicionário do cenário filho, montado com os widgets atuais do editor (levanta ValueError se a entrada for
        inválida).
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
            lang=self.lang,
        )

    def _editor_preview(self) -> tuple[dict[str, Any] | None, bool]:
        try:
            child = self.editor_child()
        except ValueError as exc:
            self.ed_msgs.objects = [
                _alert(self.tr("ed.invalid_input") + "\n\n" + str(exc).replace("\n", "\n\n"), "danger")
            ]
            return None, False
        self.ed_yaml.value = be.child_yaml(child)
        cfg, errors = be.validate_child(child)
        if errors:
            self.ed_msgs.objects = [
                _alert(self.tr("ed.validation_errors") + "\n\n" + "\n\n".join(f"- {e}" for e in errors), "danger")
            ]
            return child, False
        assert cfg is not None, "validate_child returns a config when there are no errors"
        self.ed_msgs.objects = [
            _alert(
                self.tr(
                    "ed.valid",
                    name=cfg.name,
                    lineage=" → ".join(cfg.lineage),
                    n_rb=cfg.carrier.n_rb,
                    scheduler=cfg.mac.scheduler.name,
                ),
                "success",
            )
        ]
        return child, True

    def _editor_save(self, open_run: bool = False) -> None:
        child, ok = self._editor_preview()
        if not ok or child is None:
            return
        path = be.save_scenario(child, self.ws / "scenarios" / f"{child['name']}.yaml")
        self.ed_msgs.append(_alert(self.tr("common.saved_path", path=path), "success"))
        self.refresh_scenarios()
        if open_run:
            self.run_scn.value = str(path.resolve())
            self.tabs.active = 3
