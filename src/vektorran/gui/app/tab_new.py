"""The "New component" tab of the Panel app.

PT-BR: Aba "New component" (Novo componente) da aplicação Panel.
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

    PT-BR: A aba "New component" (Novo componente) do :class:`~vektorran.gui.app.VektorApp` (um mixin).
    """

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
