""":class:`VektorApp`: one GUI session, assembled from the tab mixins.

PT-BR: :class:`VektorApp`: uma sessão da GUI, montada a partir dos mixins de aba.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import panel as pn

from vektorran.gui import backend as be
from vektorran.gui import i18n
from vektorran.gui.app.common import (
    CSS,
    _scenario_options,
)
from vektorran.gui.app.tab_catalog import CatalogTab
from vektorran.gui.app.tab_compare import CompareTab
from vektorran.gui.app.tab_editor import EditorTab
from vektorran.gui.app.tab_new import NewComponentTab
from vektorran.gui.app.tab_results import ResultsTab
from vektorran.gui.app.tab_run import RunTab


# ============================================================================ app / aplicação
class VektorApp(CatalogTab, EditorTab, NewComponentTab, RunTab, CompareTab, ResultsTab):
    """One GUI session. Attributes ``tabs`` and ``root`` hold the Panel objects; ``lang`` is the session language
    (``"en"`` or ``"pt"``, see :mod:`vektorran.gui.i18n`).

    PT-BR: Uma sessão da GUI. Os atributos ``tabs`` e ``root`` guardam os objetos Panel; ``lang`` é o idioma da
    sessão (``"en"`` ou ``"pt"``; ver :mod:`vektorran.gui.i18n`).
    """

    def __init__(self, workspace: str | Path | None = None, lang: str | None = None):
        self.lang = i18n.resolve_lang(lang)
        self.ws = be.ensure_workspace(workspace)
        self.job: be.RunJob | None = None
        self.cmp_task: be.Task | None = None
        self.cmp_result: be.CompareResult | None = None
        self.loaded: dict[str, Any] | None = None
        self.created: dict[str, Any] | None = None
        self._run_cb: Any = None
        self._cmp_cb: Any = None
        self.tabs = pn.Tabs(
            (self.tr("tab.catalog"), self._catalog_tab()),
            (self.tr("tab.editor"), self._editor_tab()),
            (self.tr("tab.new"), self._new_tab()),
            (self.tr("tab.run"), self._run_tab()),
            (self.tr("tab.compare"), self._compare_tab()),
            (self.tr("tab.results"), self._results_tab()),
            (self.tr("tab.training"), self._training_tab()),
            dynamic=False,
            sizing_mode="stretch_width",
        )
        header = pn.pane.Markdown(
            f"## VektorRAN &nbsp;<small>{self.tr('app.subtitle')}</small>\n" + self.tr("app.workspace", path=self.ws),
            sizing_mode="stretch_width",
        )
        self.lang_selector = pn.pane.HTML(self._lang_selector_html(), width=200, align="end")
        self.root = pn.Column(
            pn.pane.HTML(f"<style>{CSS}</style>", height=0),
            pn.Row(header, self.lang_selector, sizing_mode="stretch_width"),
            self.tabs,
            sizing_mode="stretch_width",
        )

    def _lang_selector_html(self) -> str:
        """``EN | PT-BR`` links that reload the page with ``?lang=``; the current language is in bold.

        PT-BR: Links ``EN | PT-BR`` que recarregam a página com ``?lang=``; o idioma atual aparece em negrito.
        """
        links = []
        for code in i18n.LANGS:
            label = i18n.LANG_LABELS[code]
            if code == self.lang:
                links.append(f"<b>{label}</b>")
            else:
                links.append(f'<a href="?lang={code}" target="_self">{label}</a>')
        return f'<span class="vk-muted">{self.tr("app.language")}</span> ' + " | ".join(links)

    def _training_tab(self) -> Any:
        """DRL training monitor (:mod:`vektorran.gui.rl_monitor`).

        PT-BR: Monitor de treinamento de DRL (:mod:`vektorran.gui.rl_monitor`).
        """
        from vektorran.gui.rl_monitor import TrainingMonitor

        self.train_mon = TrainingMonitor(lang=self.lang)
        return self.train_mon.panel

    def refresh_scenarios(self) -> None:
        opts = _scenario_options(self.ws, self.lang)
        for w in (self.ed_base, self.run_scn, self.cmp_scn):
            cur = w.value
            w.options = opts
            if cur in opts.values():
                w.value = cur
        self._render_scenarios()

    def refresh_components(self) -> None:
        """Update every component selector (after a new component was registered).

        PT-BR: Atualiza todos os seletores de componentes (após o registro de um novo componente).
        """
        scheds = be.component_names("scheduler")
        self.cmp_scheds.options = scheds
        self.run_sched.options = {self.tr("run.scenario_default"): "(scenario)", **{n: n for n in scheds}}
        for path, e in self._ed_comp.items():
            opts = {n: n for n in be.component_names(e["kind"])}
            if path in be.OPTIONAL_COMPONENTS:
                opts = {self.tr("common.none"): "", **opts}
            e["select"].options = opts
        self.new_base.options = be.component_names(self.new_kind.value)
