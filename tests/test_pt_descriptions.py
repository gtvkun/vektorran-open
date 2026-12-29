"""Every built-in card and scenario carries its Brazilian Portuguese text, and the GUI/docs pick it.

PT-BR: Toda ficha e todo cenário embutidos trazem o texto em português do Brasil, e a GUI e a documentação o usam.
"""

from __future__ import annotations

import html
from pathlib import Path

import pytest
import yaml

from vektorran.core import registry as reg
from vektorran.core.config import catalog_dir
from vektorran.gui.i18n import localized


def _builtin_cards() -> list[reg.ComponentCard]:
    reg.load_plugins()
    return [c for c in reg.catalog() if c.class_path.startswith("vektorran.")]


def test_every_builtin_card_has_summary_pt():
    missing = [c.ref for c in _builtin_cards() if c.summary and not c.summary_pt]
    assert not missing, f"cards without summary_pt: {missing}"


def test_every_builtin_param_description_has_pt():
    missing = [
        f"{c.ref}.{row['name']}"
        for c in _builtin_cards()
        for row in c.params_table()
        if row["description"] and not row["description_pt"]
    ]
    assert not missing, f"parameters without description_pt: {missing}"


def _scenario_files() -> list[Path]:
    return sorted(catalog_dir().rglob("*.yaml"))


@pytest.mark.parametrize("path", _scenario_files(), ids=lambda p: p.name)
def test_every_catalog_scenario_description_has_pt(path: Path):
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if data.get("description"):
        assert data.get("description_pt"), f"{path.name}: description without description_pt"


def test_localized_falls_back_to_english():
    assert localized("cell", "célula", "pt") == "célula"
    assert localized("cell", "célula", "pt-BR") == "célula"
    assert localized("cell", "célula", "en") == "cell"
    assert localized("cell", "", "pt") == "cell"
    assert localized("cell", None, "pt") == "cell"


def test_child_with_new_summary_does_not_inherit_parent_translation():
    from vektorran.core.component import Component
    from vektorran.core.interfaces import required_methods

    r = reg.Registry()
    methods = {m: (lambda self, *a, **k: None) for m in required_methods("deployment")}
    parent = type("Parent", (Component,), methods)
    r.register("deployment", "parent_x", summary="Parent.", summary_pt="Pai.")(parent)
    r.register("deployment", "child_x", summary="Child.")(type("Child", (parent,), {}))
    r.register("deployment", "same_x")(type("Same", (parent,), {}))
    assert r.get_card("deployment", "child_x").summary_pt == ""
    assert r.get_card("deployment", "same_x").summary_pt == "Pai."


def test_card_html_uses_portuguese_texts():
    from vektorran.gui.app.common import card_html
    from vektorran.gui.backend.catalog import card_dict

    card = card_dict(_builtin_cards()[0])
    pt = card_html(card, "pt")
    en = card_html(card, "en")
    assert html.escape(card["summary_pt"], quote=True) in pt
    assert html.escape(card["summary"], quote=True) in en


def _card_with_param_pt() -> reg.ComponentCard:
    for c in _builtin_cards():
        if any(row["description_pt"] for row in c.params_table()):
            return c
    pytest.skip("no built-in parameter with description_pt")


def _param_pt(card: reg.ComponentCard) -> str:
    return next(row["description_pt"] for row in card.params_table() if row["description_pt"])


def test_card_html_shows_parameter_description_pt():
    from vektorran.gui.app.common import card_html
    from vektorran.gui.backend.catalog import card_dict

    card = _card_with_param_pt()
    text = _param_pt(card)
    assert html.escape(text, quote=True) in card_html(card_dict(card), "pt")
    assert html.escape(text, quote=True) not in card_html(card_dict(card), "en")


def test_gen_cards_markdown_in_portuguese():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "gen_cards.py"
    spec = importlib.util.spec_from_file_location("_gen_cards_under_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    card = _card_with_param_pt()
    md = mod.card_markdown(card, "pt")
    assert card.summary_pt in md
    assert _param_pt(card) in md


def test_scenario_child_with_own_description_drops_parent_pt():
    from vektorran.core.config import load_scenario

    parent = load_scenario("3gpp_uma")
    assert parent.description_pt
    own = load_scenario({"extends": "3gpp_uma", "name": "x", "description": "My own scenario."})
    assert own.description == "My own scenario." and own.description_pt == ""
    both = load_scenario({"extends": "3gpp_uma", "name": "x", "description": "Mine.", "description_pt": "Meu."})
    assert both.description_pt == "Meu."
    same = load_scenario({"extends": "3gpp_uma", "name": "x"})
    assert (same.description, same.description_pt) == (parent.description, parent.description_pt)
    over = load_scenario("3gpp_uma", overrides={"description": "Overridden."})
    assert over.description_pt == ""


def test_scenario_pt_follows_the_layer_of_the_english_text(tmp_path: Path):
    from vektorran.core.config import load_scenario

    (tmp_path / "a.yaml").write_text("extends: minimal\nname: a\ndescription: A.\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("extends: a\nname: b\n", encoding="utf-8")
    (tmp_path / "c.yaml").write_text("extends: [b, minimal]\nname: c\n", encoding="utf-8")
    b = load_scenario(tmp_path / "b.yaml")
    assert (b.description, b.description_pt) == ("A.", "")
    c = load_scenario(tmp_path / "c.yaml")  # minimal (EN + PT) is the last ancestor -> both from it
    # PT: minimal (EN + PT) é o último ancestral -> ambos vêm dele
    m = load_scenario("minimal")
    assert (c.description, c.description_pt) == (m.description, m.description_pt)
    (tmp_path / "d.yaml").write_text("extends: [minimal, a]\nname: d\n", encoding="utf-8")
    d = load_scenario(tmp_path / "d.yaml")
    assert (d.description, d.description_pt) == ("A.", "")


def test_gui_child_with_description_drops_parent_pt(tmp_path: Path):
    from vektorran.core.config import load_scenario
    from vektorran.gui import backend as be

    child = be.make_child("3gpp_uma", "mine", description="My variant.")
    assert "description_pt" not in child
    cfg = load_scenario(child)
    assert cfg.description == "My variant." and cfg.description_pt == ""
    ws = tmp_path / "ws"
    be.save_scenario(child, ws / "scenarios" / "mine.yaml")
    entry = next(s for s in be.list_scenarios(ws) if s["name"] == "mine")
    assert entry["description_pt"] == ""
    uma = next(s for s in be.list_scenarios() if s["name"] == "3gpp_uma")
    assert uma["description_pt"]


def test_gui_search_matches_parameter_description_pt():
    from vektorran.gui.backend.catalog import list_components

    card = _card_with_param_pt()
    word = max(_param_pt(card).split(), key=len).strip(".,;:()").lower()
    hits = {(c["kind"], c["name"]) for c in list_components(query=word)}
    assert (card.kind, card.name) in hits


def test_editor_tooltip_uses_description_pt():
    pytest.importorskip("panel")
    from vektorran.gui import backend as be
    from vektorran.gui.app.common import _param_widget

    card = _card_with_param_pt()
    specs = be.component_widget_specs(card.kind, card.name)
    spec = next(s for s in specs if s.description_pt and s.widget != "bool")
    row = next(r for r in card.params_table() if r["name"] == spec.name)
    assert spec.description_pt == row["description_pt"]
    pt = _param_widget(spec, spec.default, "pt").description
    en = _param_widget(spec, spec.default, "en").description
    assert spec.description_pt in pt and spec.description_pt not in en
    assert spec.description in en


def test_params_schema_outputs_do_not_repeat_pt():
    from vektorran.core.config import params_json_schema

    card = _card_with_param_pt()
    schema = params_json_schema(card.params)
    assert all("description_pt" not in p for p in schema["properties"].values())
    assert any("description_pt" in p for p in card.params.model_json_schema()["properties"].values())
