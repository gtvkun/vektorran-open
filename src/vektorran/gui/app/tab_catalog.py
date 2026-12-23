"""The "Catalog" tab of the Panel app.

PT-BR: Aba "Catalog" (Catálogo) da aplicação Panel.
"""

from __future__ import annotations

from typing import Any

import panel as pn

from vektorran.core.interfaces import KINDS
from vektorran.gui import backend as be
from vektorran.gui.app.common import (
    _esc,
    _TabBase,
    _w,
    card_html,
    tree_html,
)


class CatalogTab(_TabBase):
    """The "Catalog" tab of :class:`~vektorran.gui.app.VektorApp` (a mixin).

    PT-BR: A aba "Catalog" (Catálogo) do :class:`~vektorran.gui.app.VektorApp` (um mixin).
    """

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
