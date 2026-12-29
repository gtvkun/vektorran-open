"""The "Catalog" tab of the Panel app.

PT-BR: Aba "Catálogo" (Catalog) da aplicação Panel.
"""

from __future__ import annotations

from typing import Any

import panel as pn

from vektorran.core.interfaces import KINDS
from vektorran.gui import backend as be
from vektorran.gui.app.common import (
    _esc,
    _html,
    _TabBase,
    _w,
    card_html,
    tree_html,
)
from vektorran.gui.i18n import localized


class CatalogTab(_TabBase):
    """The "Catalog" tab of :class:`~vektorran.gui.app.VektorApp` (a mixin).

    PT-BR: A aba "Catálogo" (Catalog) do :class:`~vektorran.gui.app.VektorApp` (um mixin).
    """

    # ------------------------------------------------------------------ catalog / catálogo
    def _catalog_tab(self) -> Any:
        kinds = [k for k in KINDS if be.catalog_counts()[k]]
        self.cat_kind = _w(
            pn.widgets.Select,
            self.tr("cat.kind"),
            options={self.tr("cat.all"): "(all)", **{k: k for k in kinds}},
            value="(all)",
            width=200,
        )
        self.cat_status = _w(
            pn.widgets.CheckButtonGroup,
            self.tr("cat.status"),
            options={self.tr(f"status.{s}"): s for s in ("validated", "tested", "experimental")},
            value=["validated", "tested", "experimental"],
            align="end",
            sizing_mode="fixed",
            width=380,
            margin=(5, 10, 8, 10),
        )
        self.cat_query = _w(
            pn.widgets.TextInput, self.tr("cat.search"), placeholder=self.tr("cat.search_ph"), width=340
        )
        self.cat_count = pn.pane.Markdown("")
        self.cat_cards = _html("", sizing_mode="stretch_width")
        self.cat_pick = _w(pn.widgets.Select, self.tr("cat.component"), options=[], width=320)
        derive = _w(pn.widgets.Button, self.tr("cat.derive"), align="end")
        derive.on_click(self._catalog_derive)
        for w in (self.cat_kind, self.cat_status):
            w.param.watch(lambda e: self._render_catalog(), "value")
        self.cat_query.param.watch(lambda e: self._render_catalog(), "value_input")
        self._render_catalog()

        self.scn_html = _html("", sizing_mode="stretch_width")
        self.scn_tree = _html("", sizing_mode="stretch_width")
        self.scn_pick = _w(pn.widgets.Select, self.tr("common.scenario"), options={}, width=320)
        use = _w(pn.widgets.Button, self.tr("cat.use_scenario"), button_type="primary", align="end")
        use.on_click(self._catalog_use_scenario)
        self._render_scenarios()

        comps = pn.Column(
            # wraps on narrow windows / PT: quebra de linha em janelas estreitas
            pn.FlexBox(self.cat_kind, self.cat_query, self.cat_status, flex_wrap="wrap", sizing_mode="stretch_width"),
            pn.Row(self.cat_pick, derive),
            self.cat_count,
            self.cat_cards,
            sizing_mode="stretch_width",
        )
        scns = pn.Column(
            pn.Row(self.scn_pick, use),
            pn.pane.Markdown(self.tr("cat.inheritance")),
            self.scn_tree,
            self.scn_html,
            sizing_mode="stretch_width",
        )
        return pn.Tabs(
            (self.tr("cat.components"), comps), (self.tr("cat.scenarios"), scns), sizing_mode="stretch_width"
        )

    def _render_catalog(self) -> None:
        kind = None if self.cat_kind.value == "(all)" else self.cat_kind.value
        query = self.cat_query.value_input if self.cat_query.value_input is not None else self.cat_query.value
        cards = be.list_components(kind, query or "", self.cat_status.value or ["__none__"])
        self.cat_count.object = self.tr("cat.count", n=len(cards))
        self.cat_cards.object = "".join(card_html(c, self.lang) for c in cards)
        self.cat_pick.options = {c["ref"]: c["ref"] for c in cards}

    def _render_scenarios(self) -> None:
        scns = be.list_scenarios(self.ws)
        descr = {s["name"]: localized(s["description"], s.get("description_pt"), self.lang) for s in scns}
        self.scn_tree.object = tree_html(be.scenario_tree(scns), descr)
        rows = []
        for s in scns:
            err = f"<div class='vk-err'>{_esc(s['error'])}</div>" if s["error"] else ""
            lineage = self.tr("common.lineage", lineage=" &rarr; ".join(_esc(x) for x in s["lineage"]))
            details = self.tr(
                "cat.scn_details",
                deployment=_esc(s["deployment"]),
                scheduler=_esc(s["scheduler"]),
                traffic=_esc(s["traffic"]),
            )
            origin = self.tr(f"origin.{s['origin']}") if s["origin"] in ("catalog", "workspace") else s["origin"]
            rows.append(
                f'<div class="vk-card"><h4>{_esc(s["name"])}<span class="vk-kind">{_esc(origin)}</span></h4>'
                f"<div>{_esc(localized(s['description'], s.get('description_pt'), self.lang))}</div>"
                f'<div class="vk-muted">{lineage} &middot; {details}</div>{err}</div>'
            )
        self.scn_html.object = "".join(rows)
        self.scn_pick.options = {
            (s["name"] + (" " + self.tr("common.workspace_suffix") if s["origin"] != "catalog" else "")): s["ref"]
            for s in scns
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
