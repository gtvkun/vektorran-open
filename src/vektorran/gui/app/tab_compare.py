"""The "Compare" tab of the Panel app.

PT-BR: Aba "Comparação" (Compare) da aplicação Panel.
"""

from __future__ import annotations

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
    _scenario_options,
    _TabBase,
    _w,
)
from vektorran.gui.plotstyle import series_style, style_figure


class CompareTab(_TabBase):
    """The "Compare" tab of :class:`~vektorran.gui.app.VektorApp` (a mixin).

    PT-BR: A aba "Comparação" (Compare) do :class:`~vektorran.gui.app.VektorApp` (um mixin).
    """

    # ------------------------------------------------------------------ compare / comparação
    def _compare_tab(self) -> Any:
        opts = _scenario_options(self.ws, self.lang)
        self.cmp_scn = _w(pn.widgets.Select, self.tr("common.scenario"), options=opts, value=opts.get("minimal"))
        self.cmp_scheds = _w(
            pn.widgets.MultiChoice,
            self.tr("cmp.schedulers"),
            options=be.component_names("scheduler"),
            value=["round_robin", "proportional_fair", "max_ci"],
        )
        self.cmp_slots = _w(pn.widgets.IntInput, "Slots", value=200, start=1)
        self.cmp_seed = _w(pn.widgets.IntInput, self.tr("common.seed_empty"), value=None)
        b = _w(pn.widgets.Button, self.tr("cmp.compare"), button_type="primary")
        self.b_cmp_cancel = _w(pn.widgets.Button, self.tr("common.cancel"), button_type="danger", disabled=True)
        b.on_click(lambda e: self._cmp_start())
        self.b_cmp_cancel.on_click(lambda e: self._cmp_cancel())
        self.cmp_prog = pn.indicators.Progress(value=0, max=100, sizing_mode="stretch_width", visible=False)
        self.cmp_status = pn.pane.Markdown("")
        self.cmp_table = pn.Column(sizing_mode="stretch_width")
        # empty state until a comparison finishes / PT: estado vazio até o fim de uma comparação
        self.cmp_plots = pn.Row(
            _empty(self.tr("empty.compare"), self.tr("empty.compare_hint")), sizing_mode="stretch_width"
        )
        self.cmp_download = _w(
            pn.widgets.FileDownload,
            self.tr("cmp.download"),
            callback=self._cmp_csv,
            filename="compare.csv",
            button_type="default",
            disabled=True,
        )
        return pn.Column(
            pn.pane.Markdown(self.tr("cmp.help")),
            pn.Row(self.cmp_scn, self.cmp_scheds, self.cmp_slots, self.cmp_seed, sizing_mode="stretch_width"),
            pn.Row(b, self.b_cmp_cancel, self.cmp_download, margin=(4, 0, 8, 0)),
            self.cmp_prog,
            self.cmp_status,
            self.cmp_table,
            self.cmp_plots,
            sizing_mode="stretch_width",
        )

    def _cmp_cancel(self) -> None:
        """Cancel the running comparison, if any. PT-BR: Cancela a comparação em execução, se houver."""
        if self.cmp_task:
            self.cmp_task.cancel()

    def _cmp_start(self) -> None:
        if self.cmp_task is not None and self.cmp_task.running:
            return
        scn, scheds = self.cmp_scn.value, list(self.cmp_scheds.value)
        n, seed = self.cmp_slots.value, self.cmp_seed.value
        lang = self.lang
        if not scheds:
            self.cmp_status.object = self.tr("cmp.pick_one")
            return
        self.cmp_task = be.Task(
            lambda prog, canc: be.compare_schedulers(scn, scheds, n, seed, None, prog, canc, lang=lang)
        ).start()
        self.b_cmp_cancel.disabled = False
        self.cmp_prog.visible = True
        if self._cmp_cb is None:
            self._cmp_cb = pn.state.add_periodic_callback(self._cmp_poll, period=500)
        else:
            self._cmp_cb.start()

    def _cmp_poll(self) -> None:
        t = self.cmp_task
        if t is None:
            return
        self.cmp_prog.value = int(100 * t.fraction)
        self.cmp_status.object = f"**{self.tr('state.' + t.state)}** {t.message}"
        if t.running:
            return
        if self._cmp_cb is not None:
            self._cmp_cb.stop()
        self.b_cmp_cancel.disabled = True
        if t.state == "error":
            self.cmp_table.objects = [_alert(f"```\n{t.error[-3000:]}\n```", "danger")]
        elif t.state == "done":
            self.show_compare(t.result)

    def show_compare(self, res: be.CompareResult) -> None:
        self.cmp_result = res
        objs: list[Any] = [
            pn.pane.Markdown(self.tr("cmp.header", scenario=res.scenario, seed=res.seed, n_slots=res.n_slots)),
            pn.widgets.Tabulator(
                _df(res.rows), disabled=True, show_index=False, layout="fit_data_stretch", sizing_mode="stretch_width"
            ),
        ]
        for k, v in res.errors.items():
            objs.append(_alert(f"{k}: {v}", "warning"))
        self.cmp_table.objects = objs
        f1 = _cdf_figure(self.tr("common.ue_tput_cdf"), "Mb/s", height=340)
        f2 = _cdf_figure(self.tr("cmp.sinr_cdf"), "dB", height=340)
        for i, name in enumerate(res.ue_tput_mbps):
            st = series_style(i)  # palette in order; a new dash once it is exhausted / PT: novo tracejado ao esgotar
            f1.step(
                "x",
                "y",
                source=ColumnDataSource(_cdf_data(res.ue_tput_mbps[name])),
                line_width=2,
                legend_label=name,
                mode="after",
                **st,
            )
            f2.step(
                "x",
                "y",
                source=ColumnDataSource(_cdf_data(res.eff_sinr_db[name])),
                line_width=2,
                legend_label=name,
                mode="after",
                **st,
            )
        for f in (f1, f2):
            if f.legend:
                f.legend.location = "bottom_right"
            style_figure(f)
        self.cmp_plots.objects = [
            pn.pane.Bokeh(f1, sizing_mode="stretch_width"),
            pn.pane.Bokeh(f2, sizing_mode="stretch_width"),
        ]
        self.cmp_download.disabled = False
        be.compare_to_csv(res, self.ws / "compare" / f"{res.scenario}_{be.timestamp()}.csv")

    def _cmp_csv(self) -> Any:
        import io

        return io.StringIO(be.compare_to_csv(self.cmp_result) if self.cmp_result else "")
