""":class:`VektorApp`: one GUI session, assembled from the tab mixins.

PT-BR: :class:`VektorApp`: uma sessão da GUI, montada a partir dos mixins de aba.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import panel as pn

from vektorran.gui import backend as be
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
