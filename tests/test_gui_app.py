"""Smoke tests of the Panel app (skipped without the [gui] extra)."""

import socket
import time
import urllib.request

import pytest

pn = pytest.importorskip("panel")

from vektorran.gui import app as gui_app  # noqa: E402
from vektorran.gui import backend as be  # noqa: E402


@pytest.fixture(scope="module")
def vapp(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.delenv("VEKTOR_LANG", raising=False)  # the default must stay English / PT: o padrão deve continuar inglês
    root = gui_app.build_app(tmp_path_factory.mktemp("ws"))
    mp.undo()
    return root.vektor_app


def test_build_app_tabs(vapp):
    names = list(vapp.tabs._names)
    assert names == ["Catalog", "Scenario editor", "New component", "Run", "Compare", "Results", "Training monitor"]
    assert "proportional_fair" in vapp.cat_cards.object
    vapp.cat_kind.value = "pathloss"
    assert "free_space" in vapp.cat_cards.object and "proportional_fair" not in vapp.cat_cards.object
    vapp.cat_kind.value = "(all)"


def test_default_language_is_english(vapp):
    assert vapp.lang == "en"
    assert "<b>EN</b>" in vapp.lang_selector.object and 'href="?lang=pt"' in vapp.lang_selector.object
    assert "<th>param</th>" in vapp.cat_cards.object


def test_build_app_portuguese(tmp_path, monkeypatch):
    monkeypatch.delenv("VEKTOR_LANG", raising=False)
    app = gui_app.build_app(tmp_path, lang="pt").vektor_app
    assert app.lang == "pt"
    assert list(app.tabs._names) == [
        "Catálogo",
        "Editor de cenários",
        "Novo componente",
        "Execução",
        "Comparação",
        "Resultados",
        "Monitor de treinamento",
    ]
    assert "<b>PT-BR</b>" in app.lang_selector.object and 'href="?lang=en"' in app.lang_selector.object
    assert "<th>parâmetro</th>" in app.cat_cards.object and "componente(s)" in app.cat_count.object
    assert getattr(app.b_run, gui_app.LABEL) == "Executar"
    assert app.run_sched.value == "(scenario)" and "(o do cenário)" in app.run_sched.options
    # sentinel values (identifiers) are not translated / PT: valores-sentinela (identificadores) não são traduzidos
    assert app.cat_kind.value == "(all)" and app.cat_status.value == ["validated", "tested", "experimental"]
    app.job = be.RunJob("minimal", n_slots=5).run_sync()
    app._run_poll()
    assert "concluído" in app.run_status.object
    # the environment variable selects the language when no argument is given
    monkeypatch.setenv("VEKTOR_LANG", "pt_BR")
    assert gui_app.build_app(tmp_path).vektor_app.tabs._names[0] == "Catálogo"
    assert gui_app.build_app(tmp_path, lang="en").vektor_app.tabs._names[0] == "Catalog"


def test_editor_preview_and_save(vapp):
    vapp.ed_base.value = "minimal"
    vapp._ed_comp["mac.scheduler"]["select"].value = "max_ci"
    vapp._ed_scalar["simulation"].widgets["n_slots"].value = 30
    vapp.ed_name.value = "gui_smoke"
    vapp._editor_save()
    assert "scheduler: max_ci" in vapp.ed_yaml.value and "n_slots: 30" in vapp.ed_yaml.value
    saved = vapp.ws / "scenarios" / "gui_smoke.yaml"
    assert saved.is_file()
    assert str(saved.resolve()) in vapp.run_scn.options.values()
    # invalid input is shown inline, not raised
    vapp._ed_comp["deployment"]["form"].widgets["n_rings"].value = 99
    _child, ok = vapp._editor_preview()
    assert not ok and vapp.ed_msgs.objects[0].alert_type == "danger"


def test_run_compare_results_views(vapp):
    vapp.job = be.RunJob("minimal", n_slots=10).run_sync()
    vapp._run_poll()
    assert vapp.run_prog.value == 100 and len(vapp.s_cell.data["x"]) == 10
    assert len(vapp.s_lay["cells"].data["x"]) == vapp.job.sim.info.n_cells
    vapp._results_refresh()
    assert vapp.res_pick.options
    vapp.res_pick.value = next(iter(vapp.res_pick.options.values()))
    vapp._results_load()
    assert len(vapp.res_body.objects) >= 3
    res = be.compare_schedulers("minimal", ["round_robin", "proportional_fair"], n_slots=10)
    vapp.show_compare(res)
    assert not vapp.cmp_download.disabled
    assert "round_robin" in vapp._cmp_csv().getvalue()


def test_run_tab_oran_ric(vapp):
    vapp.run_scn.value = vapp.run_scn.options["oran_slicing"]
    vapp.oran_on.value = True
    vapp._run_start()  # no xApp yet: an inline error, no run / PT: erro na página, sem execução
    assert vapp.run_summary.objects[0].alert_type == "danger" and "xApp" in vapp.run_summary.objects[0].object
    vapp._oran_add("slice_delay_balancer", {"period_ms": 10, "target": 0.3, "nodes": [0, 1]})
    vapp._oran_add("pf_fairness_tuner")
    assert len(vapp.oran_list.objects) == 2
    vapp._oran_remove(vapp._oran_xapps[1])
    assert [x["name"] for x in vapp._oran_xapps] == ["slice_delay_balancer"]
    vapp.oran_scope.value = "per_gnb"
    vapp._oran_show_nodes()
    assert "7 E2 node(s)" in vapp.oran_nodes.object
    ov = vapp._oran_overrides()
    assert ov["oran"]["node_scope"] == "per_gnb" and ov["oran"]["xapps"][0]["params"]["nodes"] == [0, 1]
    vapp.job = be.RunJob(vapp.run_scn.value, n_slots=40, overrides=ov, record=False).run_sync()
    vapp._run_poll()
    head, table = vapp.run_ric.objects[:2]
    assert "RIC log" in head.object and "applied" in head.object and "one node per gNB" in head.object
    assert set(table.value.columns) == set(be.RIC_COLUMNS) and set(table.value["event"]) <= {"applied", "rejected"}
    # a run without RIC clears the log / PT: uma execução sem RIC limpa o log
    vapp.oran_on.value = False
    assert vapp._oran_overrides() == {}
    vapp.job = be.RunJob("minimal", n_slots=3, record=False).run_sync()
    vapp._run_poll()
    assert vapp.run_ric.objects == []


def test_card_styles_reach_the_panes(vapp):
    # every pane that shows vk-* cards carries the stylesheet (Panel's shadow DOM blocks a page-level <style>)
    # PT: todo painel que exibe fichas vk-* leva a folha de estilos (o shadow DOM do Panel bloqueia um <style> global)
    for pane in (vapp.cat_cards, vapp.scn_html, vapp.scn_tree, vapp.lang_selector):
        assert gui_app.CSS in pane.stylesheets
    assert ".vk-card" in gui_app.CSS


class _FakeJob:
    """Stand-in for a background job that never finishes (no thread). PT: substituto de um job que nunca termina."""

    def __init__(self, *args, **kwargs):
        self.done, self.running, self.state, self.fraction, self.message, self.error = False, True, "running", 0, "", ""

    def start(self):
        return self


class _FakeCallback:
    def start(self):
        pass

    def stop(self):
        pass


def test_empty_state_and_cancel_buttons(tmp_path, monkeypatch):
    monkeypatch.delenv("VEKTOR_LANG", raising=False)
    app = gui_app.build_app(tmp_path).vektor_app
    monkeypatch.setattr(be, "RunJob", _FakeJob)
    monkeypatch.setattr(be, "Task", _FakeJob)
    monkeypatch.setattr(pn.state, "add_periodic_callback", lambda *a, **k: _FakeCallback())
    # Run: the empty state is replaced by the plots once a run starts
    # PT: Execução: o estado vazio dá lugar aos gráficos quando a execução começa
    assert app.run_empty.visible and not any(p.visible for p in app.run_plots)
    app._run_start()
    assert not app.run_empty.visible and all(p.visible for p in app.run_plots) and app.run_prog.visible
    assert app.b_run.disabled and not app.b_cancel.disabled
    # Compare: Cancel is enabled only while running; an error drops earlier plots
    # PT: Comparação: o Cancelar só fica ativo durante a execução; um erro descarta os gráficos anteriores
    assert app.b_cmp_cancel.disabled
    app._cmp_start()
    assert not app.b_cmp_cancel.disabled and app.cmp_prog.visible
    app.cmp_task.running, app.cmp_task.state, app.cmp_task.error = False, "error", "boom"
    app._cmp_poll()
    assert app.b_cmp_cancel.disabled and not app.cmp_prog.visible and app.cmp_download.disabled
    assert "vk-empty" in app.cmp_plots.objects[0].object and app.cmp_result is None


def test_theme_is_scoped_to_the_root(vapp):
    # the design and the tokens live on the app root; the global Panel config is untouched
    # PT: o design e os tokens ficam na raiz da aplicação; a configuração global do Panel não é alterada
    assert pn.config.design is None
    assert vapp.root.styles["--vk-primary"] == "#1F5FBF"
    assert any(getattr(h, "__self__", None).__class__ is gui_app.VektorDesign for h in vapp.root._hooks)


def test_plot_and_button_styles():
    from vektorran.gui.plotstyle import PALETTE, StyleRegistry, series_style
    from vektorran.gui.sizing import button_width

    st = [series_style(i) for i in range(9)]
    assert [s["color"] for s in st[:7]] == PALETTE and {s["line_dash"] for s in st[:7]} == {"solid"}
    assert st[7] == {"color": PALETTE[0], "line_dash": "dashed"} and st[8]["color"] == PALETTE[1]
    reg = StyleRegistry()
    first = reg.styles(["a", "b", "c"])
    assert first["c"] == series_style(2) and reg.styles(["c"])["c"] == first["c"]  # kept / PT: mantido
    assert reg.styles(["zz", "a"]) == {"zz": series_style(3), "a": series_style(0)}
    assert button_width("Run") == 140 and button_width("x" * 40) > button_width("x" * 30) > 140


def test_compare_colours_follow_the_scheduler(vapp):
    def colour(name):
        fig = vapp.cmp_plots.objects[0].object
        item = next(i for i in fig.legend[0].items if i.label.value == name)
        return item.renderers[0].glyph.line_color

    vapp.show_compare(be.compare_schedulers("minimal", ["round_robin", "proportional_fair"], n_slots=5))
    pf, rr = colour("proportional_fair"), colour("round_robin")
    assert pf != rr
    vapp.show_compare(be.compare_schedulers("minimal", ["proportional_fair"], n_slots=5))
    assert colour("proportional_fair") == pf  # removing a series does not repaint the others / PT: não repinta
    vapp.show_compare(be.compare_schedulers("minimal", ["max_ci", "round_robin"], n_slots=5))
    assert colour("round_robin") == rr and colour("max_ci") not in (pf, rr)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_serve_http(tmp_path):
    port = _free_port()
    server = gui_app.serve(port=port, show=False, workspace=tmp_path, threaded=True)
    try:
        body = ""
        for _ in range(100):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=60) as r:
                    body = r.read().decode("utf-8", "replace")
                    assert r.status == 200
                    break
            except OSError:
                time.sleep(0.2)
        assert "bokeh" in body.lower()
    finally:
        server.stop()
