"""GUI tab "Training monitor": learning curves of DRL training runs (live), the current policy
vs PF on validation seeds, and per-slot decision inspection of a loaded model.

The logic is in :mod:`vektorran.rl.monitor`; this module only builds widgets and Bokeh plots.
Point the folder field at a project's ``runs/`` folder (``vektor new drl-scheduler``) or at
any folder containing run folders.

PT-BR: Aba "Monitor de treinamento" (Training monitor) da GUI: curvas de aprendizado das execuções de
treinamento de DRL (ao vivo), comparação da política atual com o PF nas sementes de validação e inspeção,
slot a slot, das decisões de um modelo carregado. A lógica fica em :mod:`vektorran.rl.monitor`; este módulo
apenas monta os widgets e os gráficos Bokeh. Aponte o campo de pasta para a pasta ``runs/`` de um projeto (``vektor new
drl-scheduler``) ou para qualquer pasta que contenha pastas de execução.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import panel as pn
from bokeh.models import ColumnDataSource
from bokeh.palettes import Turbo256
from bokeh.plotting import figure

from vektorran.gui import i18n
from vektorran.gui.plotstyle import PALETTE, StyleRegistry, style_figure
from vektorran.gui.sizing import BUTTON_HEIGHT, button_width
from vektorran.rl import monitor as mon

LABEL = "label" if "label" in pn.widgets.Select.param else "name"


def _w(cls: Any, label: str, **kw: Any) -> Any:
    if isinstance(cls, type) and issubclass(cls, pn.widgets.Button) and "width" not in kw:
        # natural size instead of stretched / PT: tamanho natural em vez de esticado
        kw.update(width=button_width(label), height=BUTTON_HEIGHT, sizing_mode="fixed")
    if "button_type" in kw and "color" in cls.param:
        kw["color"] = kw.pop("button_type")
    return cls(**{LABEL: label}, **kw)


def _fig(title: str, x: str, y: str, height: int = 260) -> Any:
    return style_figure(figure(title=title, height=height, sizing_mode="stretch_width", x_axis_label=x, y_axis_label=y))


class TrainingMonitor:
    """The tab; ``panel`` is the Panel object to put in a ``pn.Tabs``. ``lang`` is the language of the labels
    (``"en"`` or ``"pt"``, see :mod:`vektorran.gui.i18n`).

    PT-BR: A aba; ``panel`` é o objeto Panel a ser inserido em um ``pn.Tabs``. ``lang`` define o idioma dos rótulos
    (``"en"`` ou ``"pt"``; ver :mod:`vektorran.gui.i18n`).
    """

    def __init__(self, folder: str | Path | None = None, refresh_s: float = 5.0, lang: str | None = None):
        self.lang = i18n.resolve_lang(lang)
        self._loss_styles = StyleRegistry()  # colours of the progress columns / PT: cores das colunas de progresso
        self.folder = _w(pn.widgets.TextInput, self.tr("rl.folder"), value=str(folder or Path.cwd() / "runs"))
        self.run = _w(pn.widgets.Select, self.tr("rl.run"), options={})
        self.live = _w(pn.widgets.Checkbox, self.tr("rl.live", seconds=refresh_s), value=True)
        self.btn_scan = _w(pn.widgets.Button, self.tr("rl.scan"), button_type="default")
        self.info = pn.pane.Markdown("", sizing_mode="stretch_width")
        # curves / PT-BR: curvas
        self.s_val = ColumnDataSource({"step": [], "ret": [], "pf": [], "diff": []})
        self.s_ep = ColumnDataSource({"step": [], "ret": []})
        self.f_val = _fig(self.tr("rl.val_title"), self.tr("rl.training_step"), self.tr("rl.episode_return"))
        self.f_val.line(
            "step", "ret", source=self.s_val, color=PALETTE[0], legend_label=self.tr("rl.policy"), line_width=2
        )
        self.f_val.scatter("step", "ret", source=self.s_val, color=PALETTE[0], size=5)
        self.f_val.line("step", "pf", source=self.s_val, color=PALETTE[1], legend_label="PF", line_dash="dashed")
        self.f_val.legend.location = "bottom_right"
        self.f_diff = _fig(self.tr("rl.diff_title"), self.tr("rl.training_step"), self.tr("rl.delta_return"))
        self.f_diff.line("step", "diff", source=self.s_val, color=PALETTE[2], line_width=2)
        self.f_diff.scatter("step", "diff", source=self.s_val, color=PALETTE[2], size=5)
        self.f_ep = _fig(self.tr("rl.ep_title"), self.tr("rl.training_step"), self.tr("rl.episode_return"))
        self.f_ep.scatter("step", "ret", source=self.s_ep, color=PALETTE[3], size=3, alpha=0.6)
        self.loss_sel = _w(pn.widgets.MultiChoice, self.tr("rl.progress_cols"), options=[], value=[])
        self.f_loss = _fig(self.tr("rl.stats_title"), self.tr("rl.row"), self.tr("rl.value"))
        self.loss_pane = pn.pane.Bokeh(self.f_loss, sizing_mode="stretch_width")
        # policy vs PF / PT-BR: política vs PF
        self.model = _w(pn.widgets.Select, self.tr("rl.model"), options={})
        self.n_val = _w(pn.widgets.IntInput, self.tr("rl.val_seeds"), value=3, start=1, end=20)
        self.btn_eval = _w(pn.widgets.Button, self.tr("rl.evaluate"), button_type="primary")
        self.eval_out = pn.pane.Markdown("", sizing_mode="stretch_width")
        # decision inspection / PT-BR: inspeção de decisões
        self.seed = _w(pn.widgets.IntInput, self.tr("rl.seed"), value=900)
        self.slots = _w(pn.widgets.IntInput, "Slots", value=40, start=2, end=1000)
        self.btn_insp = _w(pn.widgets.Button, self.tr("rl.inspect"))
        self.slot = _w(pn.widgets.IntSlider, self.tr("rl.slot"), start=0, end=1, value=0)
        self.f_heat = _fig(self.tr("rl.heat_title"), "RB", self.tr("plot.slot"), height=320)
        self.s_heat = ColumnDataSource({"rb": [], "t": [], "ue": [], "color": []})
        self.f_heat.rect("rb", "t", 1, 1, source=self.s_heat, fill_color="color", line_color=None)
        self.f_scores = _fig(self.tr("rl.scores_title"), self.tr("rl.ue_slot"), self.tr("rl.value"), height=260)
        self.s_scores = ColumnDataSource({"u": [], "a": [], "pf_x": [], "pf": [], "rb_x": [], "rbs": []})
        self.f_scores.vbar(
            x="u", top="a", width=0.28, source=self.s_scores, color=PALETTE[0], legend_label=self.tr("rl.action")
        )
        self.f_scores.vbar(
            x="pf_x",
            top="pf",
            width=0.28,
            source=self.s_scores,
            color=PALETTE[1],
            legend_label=self.tr("rl.pf_metric"),
        )
        self.f_scores.vbar(
            x="rb_x",
            top="rbs",
            width=0.28,
            source=self.s_scores,
            color=PALETTE[2],
            legend_label=self.tr("rl.rb_share"),
        )
        for f in (self.f_val, self.f_scores):
            style_figure(f)  # style the legends added above / PT: aplica o estilo às legendas criadas acima
        self.insp_msg = pn.pane.Markdown("", sizing_mode="stretch_width")
        self._decisions: dict[str, Any] | None = None
        self._cb: Any = None
        self._refresh_s = refresh_s

        self.btn_scan.on_click(lambda _e: self.scan())
        self.run.param.watch(lambda _e: self.refresh(), "value")
        self.loss_sel.param.watch(lambda _e: self._draw_progress(), "value")
        self.btn_eval.on_click(lambda _e: self.evaluate())
        self.btn_insp.on_click(lambda _e: self.inspect())
        self.slot.param.watch(lambda _e: self._draw_slot(), "value")
        self.live.param.watch(lambda _e: self._set_live(), "value")
        self._progress: dict[str, np.ndarray] = {}

        self.panel = pn.Column(
            pn.pane.Markdown(self.tr("rl.help"), sizing_mode="stretch_width"),
            pn.Row(self.folder, self.btn_scan, self.run, self.live, sizing_mode="stretch_width"),
            self.info,
            pn.Row(pn.pane.Bokeh(self.f_val), pn.pane.Bokeh(self.f_diff), sizing_mode="stretch_width"),
            pn.Row(pn.pane.Bokeh(self.f_ep), pn.Column(self.loss_sel, self.loss_pane), sizing_mode="stretch_width"),
            pn.layout.Divider(),
            pn.pane.Markdown(self.tr("rl.vs_pf_header")),
            pn.Row(self.model, self.n_val, self.btn_eval),
            self.eval_out,
            pn.layout.Divider(),
            pn.pane.Markdown(self.tr("rl.inspection_header")),
            pn.Row(self.seed, self.slots, self.btn_insp, self.slot),
            self.insp_msg,
            pn.Row(pn.pane.Bokeh(self.f_heat), pn.pane.Bokeh(self.f_scores), sizing_mode="stretch_width"),
            sizing_mode="stretch_width",
        )
        self.scan()

    def tr(self, key: str, **fmt: Any) -> str:
        """Text of ``key`` in the tab language. PT-BR: Texto de ``key`` no idioma da aba."""
        return i18n.t(key, self.lang, **fmt)

    # ------------------------------------------------------------------ runs / execuções
    def scan(self) -> None:
        runs = mon.find_runs(self.folder.value)
        root = Path(self.folder.value)
        opts = {str(r.relative_to(root)) if r != root else r.name: str(r) for r in runs}
        cur = self.run.value
        self.run.options = opts
        if cur in opts.values():
            self.run.value = cur
        elif opts:
            self.run.value = next(iter(opts.values()))
        else:
            self.info.object = self.tr("rl.no_runs", root=root)
        self._set_live()

    def _set_live(self) -> None:
        if self._cb is not None:
            self._cb.stop()
            self._cb = None
        if self.live.value and pn.state.curdoc is not None:
            try:
                self._cb = pn.state.add_periodic_callback(self.refresh, period=int(self._refresh_s * 1000))
            except Exception:  # no server (tests, notebooks) / PT-BR: sem servidor (testes, notebooks)
                self._cb = None

    def refresh(self) -> None:
        """Re-read the selected run's files. PT-BR: Relê os arquivos da execução selecionada."""
        if not self.run.value:
            return
        d = mon.read_run(self.run.value)
        v, meta = d["val"], d["meta"]
        if "step" in v and "return" in v:
            pf = v.get("pf_return", np.full_like(v["return"], np.nan))
            self.s_val.data = {"step": v["step"], "ret": v["return"], "pf": pf, "diff": v["return"] - pf}
        else:
            self.s_val.data = {"step": [], "ret": [], "pf": [], "diff": []}
        ep = d["episodes"]
        self.s_ep.data = {"step": ep.get("step", []), "ret": ep.get("return", [])}
        self._progress = d["progress"]
        cols = [k for k in self._progress if k not in ("time/total_timesteps", "step")]
        self.loss_sel.options = cols
        if not self.loss_sel.value:
            self.loss_sel.value = [c for c in cols if "loss" in c][:3]
        self._draw_progress()
        models = mon.run_models(self.run.value)
        self.model.options = {p.name: str(p) for p in models}
        last = ""
        if "step" in v and len(v["step"]):
            i = int(np.nanargmax(v["return"]))
            last = self.tr(
                "rl.last_val",
                step=int(v["step"][-1]),
                ret=v["return"][-1],
                best=v["return"][i],
                best_step=int(v["step"][i]),
            )
        self.info.object = self.tr(
            "rl.info",
            name=Path(self.run.value).name,
            algo=meta.get("algo", "?"),
            bench=meta.get("bench", "?"),
            last=last,
        )

    def _draw_progress(self) -> None:
        f = _fig(self.tr("rl.stats_title"), self.tr("rl.row"), self.tr("rl.value"))
        x_key = "time/total_timesteps" if "time/total_timesteps" in self._progress else "step"
        # colour by column, kept for the session (sorted option order), not by rank in the selection
        # PT: cor por coluna, mantida na sessão (ordem das opções), não pela posição na seleção
        styles = self._loss_styles.styles(
            [c for c in sorted(self.loss_sel.options) if c in (self.loss_sel.value or [])]
        )
        for c in self.loss_sel.value or []:
            y = self._progress.get(c)
            if y is None:
                continue
            x = self._progress.get(x_key, np.arange(len(y)))
            ok = np.isfinite(y) & np.isfinite(x)
            f.line(x[ok], y[ok], legend_label=c, **styles[c])
        if x_key in self._progress:
            f.xaxis.axis_label = self.tr("rl.training_step")
        self.loss_pane.object = style_figure(f)

    # ------------------------------------------------------------------ policy vs PF / política vs PF
    def evaluate(self) -> None:
        if not self.model.value:
            self.eval_out.object = self.tr("rl.select_model")
            return
        self.eval_out.object = self.tr("rl.evaluating")
        try:
            res = mon.policy_vs_pf(self.model.value, int(self.n_val.value))
            self.eval_out.object = res["markdown"]
        except Exception as exc:  # shown in the tab / PT-BR: mostrado na aba
            self.eval_out.object = self.tr("rl.error", error=exc)

    # ------------------------------------------------------------------ decisions / decisões
    def inspect(self) -> None:
        if not self.model.value:
            self.insp_msg.object = self.tr("rl.select_model")
            return
        self.insp_msg.object = self.tr("rl.running")
        try:
            d = mon.inspect_decisions(self.model.value, int(self.seed.value), int(self.slots.value), self.run.value)
        except Exception as exc:  # shown in the tab / PT-BR: mostrado na aba
            self.insp_msg.object = self.tr("rl.error", error=exc)
            return
        self._decisions = d
        T, B = d["owner"].shape
        pal = [Turbo256[int(i)] for i in np.linspace(20, 235, max(d["u_max"], 2))]
        rb, t = np.meshgrid(np.arange(B), np.arange(T))
        own = d["owner"].reshape(-1)
        self.s_heat.data = {
            "rb": rb.reshape(-1),
            "t": t.reshape(-1),
            "ue": own,
            "color": ["#ffffff" if o < 0 else pal[int(o)] for o in own],
        }
        self.slot.end = max(T - 1, 1)
        self.slot.value = 0
        self.insp_msg.object = self.tr(
            "rl.inspect_msg", n=T, seed=self.seed.value, bench=d["bench"], reward=float(np.nanmean(d["reward"]))
        )
        self._draw_slot()

    def _draw_slot(self) -> None:
        d = self._decisions
        if d is None or not len(d["owner"]):
            return
        t = min(int(self.slot.value), len(d["owner"]) - 1)
        u = np.arange(d["u_max"])
        pf = d["pf"][t]
        pf_n = pf / np.nanmax(pf) if np.isfinite(pf).any() and np.nanmax(pf) > 0 else np.zeros_like(pf)
        rbs = np.array([(d["owner"][t] == i).mean() for i in u])
        self.s_scores.data = {
            "u": u - 0.3,
            "a": np.nan_to_num(d["action"][t]),
            "pf_x": u,
            "pf": np.nan_to_num(pf_n),
            "rb_x": u + 0.3,
            "rbs": rbs,
        }
