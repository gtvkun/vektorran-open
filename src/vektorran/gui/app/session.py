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
    _esc,
    _html,
    _scenario_options,
)
from vektorran.gui.app.tab_catalog import CatalogTab
from vektorran.gui.app.tab_compare import CompareTab
from vektorran.gui.app.tab_editor import EditorTab
from vektorran.gui.app.tab_new import NewComponentTab
from vektorran.gui.app.tab_results import ResultsTab
from vektorran.gui.app.tab_run import RunTab
from vektorran.gui.app.theme import apply_design, root_styles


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
        brand = _html(
            f'<div class="vk-head"><span class="vk-brand">VektorRAN</span>'
            f'<span class="vk-sub">{_esc(self.tr("app.subtitle"))}</span></div>',
            sizing_mode="stretch_width",
            align="center",
            margin=0,
        )
        self.ws_chip = _html(self._workspace_chip_html(), align="center", width=300, margin=(0, 12, 0, 0))
        self.lang_selector = _html(self._lang_selector_html(), align="center", width=118, margin=0)
        # header: white bar, 56 px, bottom border; content: centred, at most 1440 px wide
        # PT: cabeçalho: barra branca de 56 px com borda inferior; conteúdo: centralizado, com no máximo 1440 px
        header = pn.Row(
            brand,
            self.ws_chip,
            self.lang_selector,
            height=56,
            sizing_mode="stretch_width",
            margin=0,
            styles={
                "background": "#FFFFFF",
                "border-bottom": "1px solid #E3E8EF",
                "padding": "0 24px",
                "box-sizing": "border-box",
                "align-items": "center",
            },
        )
        body = pn.Column(
            self.tabs,
            sizing_mode="stretch_width",
            margin=0,
            styles={
                "width": "100%",
                "max-width": "1440px",
                "margin": "0 auto",
                "padding": "16px 24px 32px 24px",
                "box-sizing": "border-box",
            },
        )
        # design and tokens scoped to this root (pn.config is left alone) / PT: design e tokens restritos a esta raiz
        self.root = apply_design(pn.Column(header, body, sizing_mode="stretch_width", margin=0, styles=root_styles()))

    def _workspace_chip_html(self) -> str:
        """Chip with the workspace folder name; the full path is the tooltip.

        PT-BR: Chip com o nome da pasta da área de trabalho; o caminho completo aparece na dica de contexto.
        """
        tip = _esc(self.tr("app.workspace_title", path=self.ws))
        name = _esc(self.ws.name or str(self.ws))
        return (
            f'<div class="vk-right"><span class="vk-chip" title="{tip}"><span class="vk-chip-label">'
            f'{_esc(self.tr("app.workspace_chip"))}</span><span class="vk-chip-name">{name}</span></span></div>'
        )

    def _lang_selector_html(self) -> str:
        """Segmented ``EN | PT-BR`` pill whose links reload the page with ``?lang=``; the current language is the
        filled segment (in bold).

        PT-BR: Pílula segmentada ``EN | PT-BR`` cujos links recarregam a página com ``?lang=``; o idioma atual é o
        segmento preenchido (em negrito).
        """
        links = []
        for code in i18n.LANGS:
            label = i18n.LANG_LABELS[code]
            if code == self.lang:
                links.append(f"<b>{label}</b>")
            else:
                links.append(f'<a href="?lang={code}" target="_self">{label}</a>')
        title = _esc(self.tr("app.language").rstrip(":"))
        return f'<span class="vk-seg" role="group" title="{title}" aria-label="{title}">' + "".join(links) + "</span>"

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
