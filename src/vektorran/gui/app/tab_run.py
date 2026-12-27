"""The "Run" tab of the Panel app.

PT-BR: Aba "Execução" (Run) da aplicação Panel.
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
    _layout_figure,
    _line_figure,
    _scenario_options,
    _TabBase,
    _update_layout,
    _w,
)


class RunTab(_TabBase):
    """The "Run" tab of :class:`~vektorran.gui.app.VektorApp` (a mixin).

    PT-BR: A aba "Execução" (Run) do :class:`~vektorran.gui.app.VektorApp` (um mixin).
    """

    # ------------------------------------------------------------------ run / execução
    def _run_tab(self) -> Any:
        opts = _scenario_options(self.ws, self.lang)
        self.run_scn = _w(pn.widgets.Select, self.tr("common.scenario"), options=opts, value=opts.get("minimal"))
        self.run_slots = _w(pn.widgets.IntInput, self.tr("run.slots"), value=200, start=1)
        self.run_seed = _w(pn.widgets.IntInput, self.tr("common.seed_empty"), value=None)
        self.run_sched = _w(
            pn.widgets.Select,
            self.tr("run.sched_override"),
            options={self.tr("run.scenario_default"): "(scenario)", **{n: n for n in be.component_names("scheduler")}},
            value="(scenario)",
        )
        self.run_save = _w(pn.widgets.Checkbox, self.tr("run.save"), value=True)
        self.b_run = _w(pn.widgets.Button, self.tr("run.run"), button_type="primary")
        self.b_cancel = _w(pn.widgets.Button, self.tr("common.cancel"), button_type="danger", disabled=True)
        self.b_run.on_click(lambda e: self._run_start())
        self.b_cancel.on_click(lambda e: self._run_cancel())
        self.run_prog = pn.indicators.Progress(value=0, max=100, sizing_mode="stretch_width")
        self.run_status = pn.pane.Markdown(self.tr("state.idle"))
        self.run_summary = pn.Column(sizing_mode="stretch_width")

        self.f_cell = _line_figure(self.tr("run.cell_tput"), self.tr("plot.slot"), "Mb/s")
        self.s_cell = ColumnDataSource({"x": [], "y": [], "ma": []})
        self.f_cell.line("x", "y", source=self.s_cell, color="#8c959f", alpha=0.5, legend_label=self.tr("run.per_slot"))
        self.f_cell.line(
            "x", "ma", source=self.s_cell, color="#0969da", line_width=2, legend_label=self.tr("run.moving_avg")
        )
        self.f_bler = _line_figure(self.tr("run.bler"), self.tr("plot.slot"), "BLER")
        self.s_bler = ColumnDataSource({"x": [], "y": [], "ma": []})
        self.f_bler.scatter("x", "y", source=self.s_bler, size=2, color="#8c959f", alpha=0.5)
        self.f_bler.line("x", "ma", source=self.s_bler, color="#cf222e", line_width=2)
        self.f_tput = _cdf_figure(self.tr("common.ue_tput_cdf"), "Mb/s")
        self.s_tput = ColumnDataSource({"x": [], "y": []})
        self.f_tput.step("x", "y", source=self.s_tput, mode="after", line_width=2)
        self.f_sinr = _cdf_figure(self.tr("common.sinr_cdf"), "dB")
        self.s_wb = ColumnDataSource({"x": [], "y": []})
        self.s_eff = ColumnDataSource({"x": [], "y": []})
        self.f_sinr.step(
            "x", "y", source=self.s_wb, mode="after", line_width=2, legend_label=self.tr("run.wideband_geometry")
        )
        self.f_sinr.step(
            "x",
            "y",
            source=self.s_eff,
            mode="after",
            line_width=2,
            color="#cf222e",
            legend_label=self.tr("common.effective"),
        )
        self.f_sinr.legend.location = "top_left"
        self.f_lay, self.s_lay = _layout_figure(lang=self.lang)
        plots = pn.GridBox(
            pn.pane.Bokeh(self.f_tput),
            pn.pane.Bokeh(self.f_sinr),
            pn.pane.Bokeh(self.f_cell),
            pn.pane.Bokeh(self.f_bler),
            ncols=2,
            sizing_mode="stretch_width",
        )
        return pn.Column(
            pn.Row(self.run_scn, self.run_slots, self.run_seed, self.run_sched, sizing_mode="stretch_width"),
            pn.Row(self.b_run, self.b_cancel, self.run_save),
            self.run_prog,
            self.run_status,
            plots,
            pn.Row(
                pn.pane.Bokeh(self.f_lay, sizing_mode="stretch_width"), self.run_summary, sizing_mode="stretch_width"
            ),
            sizing_mode="stretch_width",
        )

    def _run_cancel(self) -> None:
        """Cancel the running job, if any. PT-BR: Cancela a execução em andamento, se houver."""
        if self.job:
            self.job.cancel()

    def _run_start(self) -> None:
        if self.job is not None and not self.job.done:
            return
        ov = {}
        if self.run_sched.value != "(scenario)":
            ov["mac.scheduler"] = self.run_sched.value
        self.job = be.RunJob(
            self.run_scn.value,
            n_slots=self.run_slots.value,
            seed=self.run_seed.value,
            overrides=ov,
            record=self.run_save.value,
        ).start()
        self.b_run.disabled, self.b_cancel.disabled = True, False
        self.run_summary.objects = []
        self._layout_drawn = False
        if self._run_cb is None:
            self._run_cb = pn.state.add_periodic_callback(self._run_poll, period=500)
        else:
            self._run_cb.start()

    def _run_poll(self) -> None:
        job = self.job
        if job is None:
            return
        snap = job.snapshot()
        self.run_prog.value = int(100 * job.fraction)
        self.run_status.object = self.tr(
            "run.status", state=self.tr(f"state.{job.state}"), slot=snap["slot"], n_slots=snap["n_slots"]
        )
        x = snap["slots"]
        self.s_cell.data = {"x": x, "y": snap["mean_cell_tput_mbps"], "ma": snap["mean_cell_tput_mbps_ma"]}
        self.s_bler.data = {"x": x, "y": snap["bler"], "ma": snap["bler_ma"]}
        self.s_tput.data = _cdf_data(snap["ue_tput_mbps"])
        self.s_wb.data = _cdf_data(snap["wideband_sinr_db"])
        self.s_eff.data = _cdf_data(snap["eff_sinr_db"])
        lay = job.layout()
        if lay is not None:
            _update_layout(self.s_lay, lay)
        if job.done:
            if self._run_cb is not None:
                self._run_cb.stop()
            self.b_run.disabled, self.b_cancel.disabled = False, True
            self._run_finish()

    def _run_finish(self) -> None:
        job = self.job
        assert job is not None
        if job.state == "error":
            self.run_summary.objects = [_alert(f"```\n{job.error[-3000:]}\n```", "danger")]
            return
        rows = [{"metric": k, "value": v} for k, v in job.summary().items()]
        objs: list[Any] = [
            pn.pane.Markdown(self.tr("run.finished", state=self.tr(f"state.{job.state}"), wall=job.wall_s)),
            pn.widgets.Tabulator(
                _df(rows), disabled=True, show_index=False, width=380, titles=self.titles("metric", "value")
            ),
        ]
        if self.run_save.value and job.results is not None and job.results.dataset is not None:
            name = job.sim.config.name if job.sim is not None else "run"
            out = self.ws / "results" / f"{name}_{be.timestamp()}"
            try:
                job.save(out)
                objs.append(_alert(self.tr("run.saved_to", path=out), "success"))
                self._results_refresh()
            except Exception as exc:
                objs.append(_alert(self.tr("run.save_failed", error=exc), "warning"))
        self.run_summary.objects = objs
