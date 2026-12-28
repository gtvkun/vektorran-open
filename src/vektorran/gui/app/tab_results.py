"""The "Results" tab of the Panel app.

PT-BR: Aba "Resultados" (Results) da aplicação Panel.
"""

from __future__ import annotations

import json
from typing import Any

import panel as pn
from bokeh.models import ColumnDataSource

from vektorran.gui import backend as be
from vektorran.gui.app.common import (
    _alert,
    _cdf_data,
    _cdf_figure,
    _df,
    _empty,
    _layout_figure,
    _line_figure,
    _TabBase,
    _update_layout,
    _w,
)
from vektorran.gui.plotstyle import PALETTE, style_figure


class ResultsTab(_TabBase):
    """The "Results" tab of :class:`~vektorran.gui.app.VektorApp` (a mixin).

    PT-BR: A aba "Resultados" (Results) do :class:`~vektorran.gui.app.VektorApp` (um mixin).
    """

    # ------------------------------------------------------------------ results / resultados
    def _results_tab(self) -> Any:
        self.res_pick = _w(pn.widgets.Select, self.tr("res.saved"), options={}, sizing_mode="stretch_width")
        self.res_path = _w(pn.widgets.TextInput, self.tr("res.path"), sizing_mode="stretch_width")
        b_load = _w(pn.widgets.Button, self.tr("res.load"), button_type="primary", align="end")
        b_ref = _w(pn.widgets.Button, self.tr("res.refresh"), align="end")
        b_load.on_click(lambda e: self._results_load())
        b_ref.on_click(lambda e: self._results_refresh())
        # empty state until a result is loaded / PT: estado vazio até que um resultado seja carregado
        self.res_body = pn.Column(
            _empty(self.tr("empty.results"), self.tr("empty.results_hint")), sizing_mode="stretch_width"
        )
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
            self.loaded = be.load_results(path, lang=self.lang)
        except Exception as exc:
            self.res_body.objects = [_alert(f"{type(exc).__name__}: {exc}", "danger")]
            return
        self.show_results(self.loaded)

    def show_results(self, loaded: dict[str, Any]) -> None:
        cur = be.results_curves(loaded)
        ov = be.provenance_overview(loaded["provenance"])
        objs: list[Any] = [
            pn.pane.Markdown(
                f"`{loaded['path']}` — " + self.tr("common.lineage", lineage=" → ".join(ov["lineage"] or []))
            )
        ]
        summary = [{"metric": k, "value": v} for k, v in loaded["summary"].items()]
        comps = ov.pop("components")
        objs.append(
            pn.Row(
                pn.widgets.Tabulator(
                    _df(summary),
                    disabled=True,
                    show_index=False,
                    width=380,
                    layout="fit_columns",
                    titles=self.titles("metric", "value"),
                ),
                pn.widgets.Tabulator(
                    _df(comps),
                    disabled=True,
                    show_index=False,
                    layout="fit_data_stretch",
                    sizing_mode="stretch_width",
                    titles=self.titles("path", "ref", "version", "status", "parent"),
                ),
                sizing_mode="stretch_width",
            )
        )
        figs = []
        if "ue_tput_mbps" in cur:
            f = _cdf_figure(self.tr("common.ue_tput_cdf"), "Mb/s")
            f.step(
                "x",
                "y",
                source=ColumnDataSource(_cdf_data(cur["ue_tput_mbps"])),
                mode="after",
                line_width=2,
                color=PALETTE[0],
            )
            figs.append(f)
        if "wideband_sinr_db" in cur or "eff_sinr_db" in cur:
            f = _cdf_figure(self.tr("common.sinr_cdf"), "dB")
            if "wideband_sinr_db" in cur:
                f.step(
                    "x",
                    "y",
                    source=ColumnDataSource(_cdf_data(cur["wideband_sinr_db"])),
                    mode="after",
                    line_width=2,
                    color=PALETTE[0],
                    legend_label=self.tr("res.wideband"),
                )
            if "eff_sinr_db" in cur:
                f.step(
                    "x",
                    "y",
                    source=ColumnDataSource(_cdf_data(cur["eff_sinr_db"])),
                    mode="after",
                    line_width=2,
                    color=PALETTE[1],
                    legend_label=self.tr("common.effective"),
                )
            f.legend.location = "top_left"
            figs.append(style_figure(f))
        if "mean_cell_tput_mbps" in cur:
            f = _line_figure(self.tr("res.cell_tput"), self.tr("plot.slot"), "Mb/s")
            f.line(cur["slots"], cur["mean_cell_tput_mbps"], line_width=1, color=PALETTE[0])
            figs.append(f)
        if "layout" in cur:
            f, src = _layout_figure(height=320, lang=self.lang)
            _update_layout(src, cur["layout"])
            figs.append(f)
        if figs:
            objs.append(pn.GridBox(*[pn.pane.Bokeh(f) for f in figs], ncols=2, sizing_mode="stretch_width"))
        objs.append(
            pn.Card(
                pn.pane.JSON(ov, depth=2, sizing_mode="stretch_width"),
                title=self.tr("res.prov_overview"),
                collapsed=False,
            )
        )
        objs.append(
            pn.Card(
                pn.pane.JSON(
                    json.loads(json.dumps(loaded["provenance"], default=str)), depth=1, sizing_mode="stretch_width"
                ),
                title=self.tr("res.prov_full"),
                collapsed=True,
            )
        )
        self.res_body.objects = objs
