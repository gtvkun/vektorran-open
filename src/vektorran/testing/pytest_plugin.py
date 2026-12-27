"""pytest plugin (auto-loaded through the ``pytest11`` entry point).

Any test that requests the ``vektor_component`` fixture is parametrized over every
registered component (``(kind, name)`` tuples), so a project only needs::

    from vektorran.testing import assert_contracts

    def test_contracts(vektor_component):
        kind, name = vektor_component
        assert_contracts(kind, name)

Components whose card declares ``requires_extra`` (e.g. ``optim``) are skipped when that
extra is not installed. Options: ``--vektor-kind=scheduler`` (repeatable) restricts the kinds;
``--vektor-plugin=path/to/module.py`` (repeatable) imports extra component modules first.

PT-BR: Plugin do pytest (carregado automaticamente pelo entry point ``pytest11``).

Todo teste que pede a fixture ``vektor_component`` é parametrizado sobre todo componente registrado (tuplas
``(kind, name)``), então um projeto precisa apenas do código mostrado acima.

Componentes cuja ficha declara ``requires_extra`` (p.ex. ``optim``) são pulados quando esse extra não está
instalado. Opções: ``--vektor-kind=scheduler`` (repetível) restringe os kinds; ``--vektor-plugin=path/to/module.py``
(repetível) importa módulos de componentes extras primeiro.
"""

from __future__ import annotations

from typing import Any


def pytest_addoption(parser: Any) -> None:
    group = parser.getgroup("vektorran")
    group.addoption("--vektor-kind", action="append", default=[], help="restrict contract tests to kind(s)")
    group.addoption("--vektor-plugin", action="append", default=[], help="import component module/file first")


def pytest_configure(config: Any) -> None:
    config.addinivalue_line("markers", "vektor_contract: VektorRAN component contract test")


def pytest_generate_tests(metafunc: Any) -> None:
    if "vektor_component" not in metafunc.fixturenames:
        return
    from vektorran.core import registry

    for p in metafunc.config.getoption("vektor_plugin") or []:
        registry.import_path(p)
    kinds = metafunc.config.getoption("vektor_kind") or None
    import pytest

    cards = [c for c in registry.catalog() if not kinds or c.kind in kinds]
    params = []
    for c in cards:
        miss = registry.missing_extra(c.requires_extra)
        marks = (
            [pytest.mark.skip(reason=f"extra [{c.requires_extra}] not installed ({', '.join(miss)})")] if miss else []
        )
        params.append(pytest.param((c.kind, c.name), id=c.ref, marks=marks))
    metafunc.parametrize("vektor_component", params)
