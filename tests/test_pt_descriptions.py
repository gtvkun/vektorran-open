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
