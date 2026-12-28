"""The "New component" tab of the Panel app.

PT-BR: Aba "Novo componente" (New component) da aplicação Panel.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import panel as pn

from vektorran.core.interfaces import KINDS
from vektorran.gui import backend as be
from vektorran.gui.app.common import (
    _alert,
    _df,
    _TabBase,
    _w,
)


class NewComponentTab(_TabBase):
    """The "New component" tab of :class:`~vektorran.gui.app.VektorApp` (a mixin).

    PT-BR: A aba "Novo componente" (New component) do :class:`~vektorran.gui.app.VektorApp` (um mixin).
    """

    # ------------------------------------------------------------------ new component / novo componente
    def _new_tab(self) -> Any:
        kinds = [k for k in KINDS if be.catalog_counts()[k]]
        self.new_kind = _w(
            pn.widgets.Select,
            self.tr("cat.kind"),
            options=kinds,
            value="scheduler" if "scheduler" in kinds else kinds[0],
        )
        self.new_base = _w(pn.widgets.Select, self.tr("new.base"), options=be.component_names(self.new_kind.value))
        self.new_name = _w(pn.widgets.TextInput, self.tr("new.name"), value="my_component")
        self.new_dir = _w(pn.widgets.TextInput, self.tr("new.folder"), value=str(self.ws / "components"))
        self.new_kind.param.watch(lambda e: setattr(self.new_base, "options", be.component_names(e.new)), "value")
        b_create = _w(pn.widgets.Button, self.tr("new.create"), button_type="primary")
        b_save = _w(pn.widgets.Button, self.tr("new.save"))
        b_test = _w(pn.widgets.Button, self.tr("new.test"))
        b_pytest = _w(pn.widgets.Button, self.tr("new.pytest"))
        b_create.on_click(lambda e: self._new_create())
        b_save.on_click(lambda e: self._new_save())
        b_test.on_click(lambda e: self._new_test())
        b_pytest.on_click(lambda e: self._new_pytest())
        self.new_msgs = pn.Column(sizing_mode="stretch_width")
        self.new_files = pn.Tabs(sizing_mode="stretch_width")
        self.new_editors: dict[str, Any] = {}
        self.new_results = pn.Column(sizing_mode="stretch_width")
        return pn.Column(
            pn.pane.Markdown(self.tr("new.help")),
            pn.Row(self.new_kind, self.new_base, self.new_name, self.new_dir, sizing_mode="stretch_width"),
            # wraps on narrow windows (the PT labels are long) / PT: quebra em janelas estreitas (rótulos longos)
            pn.FlexBox(b_create, b_save, b_test, b_pytest, flex_wrap="wrap", sizing_mode="stretch_width"),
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
        self.new_msgs.objects = [_alert(self.tr("new.created", path=Path(files["module"]["path"]).parent), "success")]
        self.new_results.objects = []

    def _new_save(self) -> None:
        if not self.created:
            return
        for role, ed in self.new_editors.items():
            Path(self.created["files"][role]["path"]).write_text(ed.value, encoding="utf-8")
        self.new_msgs.objects = [_alert(self.tr("common.saved"), "success")]

    def _new_test(self) -> None:
        if not self.created:
            self.new_msgs.objects = [_alert(self.tr("new.create_first"), "warning")]
            return
        self._new_save()
        c = self.created
        res = be.test_component(
            c["kind"], c["name"], c["files"]["module"]["path"], c["files"]["example"]["path"], lang=self.lang
        )
        objs: list[Any] = []
        if res.get("error"):
            objs.append(_alert(res["error"], "danger"))
            if res.get("traceback"):
                objs.append(pn.pane.Markdown(f"```\n{res['traceback']}\n```"))
        else:
            kind = "success" if res["ok"] else "danger"
            objs.append(
                _alert(
                    self.tr("new.counts", passed=res["passed"], failed=res["failed"], warnings=res["warnings"]), kind
                )
            )
            if res["smoke"]:
                objs.append(
                    _alert(
                        self.tr("new.smoke", message=res["smoke"]["message"]),
                        "success" if res["smoke"]["ok"] else "danger",
                    )
                )
            objs.append(
                pn.widgets.Tabulator(
                    _df(res["results"]),
                    disabled=True,
                    sizing_mode="stretch_width",
                    show_index=False,
                    titles=self.titles("check", "status", "severity", "message", "params"),
                )
            )
            if res["ok"]:
                objs.append(pn.pane.Markdown(self.tr("new.registered", path=c["files"]["example"]["path"])))
        self.new_results.objects = objs
        self._render_catalog()
        self.refresh_components()
        self.refresh_scenarios()

    def _new_pytest(self) -> None:
        if not self.created:
            return
        self._new_save()
        res = be.run_pytest(Path(self.created["files"]["module"]["path"]).parent, lang=self.lang)
        self.new_results.objects = [
            _alert(
                self.tr("new.pytest_passed" if res["ok"] else "new.pytest_failed"), "success" if res["ok"] else "danger"
            ),
            pn.pane.Markdown(f"```\n{res['output'][-4000:]}\n```", sizing_mode="stretch_width"),
        ]
