"""The "Results" tab of the Panel app.

PT-BR: Aba "Results" (Resultados) da aplicação Panel.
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
    _layout_figure,
    _line_figure,
    _TabBase,
    _update_layout,
    _w,
)


class ResultsTab(_TabBase):
    """The "Results" tab of :class:`~vektorran.gui.app.VektorApp` (a mixin).

    PT-BR: A aba "Results" (Resultados) do :class:`~vektorran.gui.app.VektorApp` (um mixin).
    """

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
