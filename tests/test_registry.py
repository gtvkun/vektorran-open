import numpy as np
import pytest
from pydantic import Field, ValidationError

from vektorran.core import registry
from vektorran.core.component import Component, ParamsModel
from vektorran.mac.proportional_fair import ProportionalFair


def test_builtin_catalog_has_every_minimal_component():
    refs = {c.ref for c in registry.catalog()}
    for ref in [
        "deployment/hex_simple",
        "mobility/static",
        "los/always_los",
        "pathloss/free_space",
        "shadowing/none",
        "fading/flat",
        "antenna/omni",
        "csi/ideal",
        "link_abstraction/shannon",
        "link_adaptation/shannon",
        "harq/none",
        "scheduler/round_robin",
        "scheduler/proportional_fair",
        "traffic/full_buffer",
        "association/max_rx_power",
        "metric/throughput",
        "metric/sinr",
        "metric/jain",
    ]:
        assert ref in refs


def test_catalog_filter_and_unknown():
    assert all(c.kind == "scheduler" for c in registry.catalog("scheduler"))
    with pytest.raises(registry.UnknownComponentError):
        registry.get("scheduler", "does_not_exist")
    with pytest.raises(registry.UnknownComponentError):
        registry.catalog("not_a_kind")
    with pytest.raises(ValueError):
        registry.register("not_a_kind", "x")


def test_card_inheritance_and_params():
    @registry.register("scheduler", "test_pf_child", summary="child")
    class Child(ProportionalFair):
        class Params(ProportionalFair.Params):
            extra: float = Field(2.0, ge=0, json_schema_extra={"unit": "dB"})

    try:
        card = registry.get_card("scheduler", "test_pf_child")
        parent = registry.get_card("scheduler", "proportional_fair")
        assert card.parent == "scheduler/proportional_fair"
        assert card.references == parent.references  # inherited
        assert card.summary == "child"  # overridden
        assert card.status == "experimental" and card.version == "0.1.0"  # not inherited
        names = [r["name"] for r in card.params_table()]
        assert "alpha" in names and "extra" in names
        row = next(r for r in card.params_table() if r["name"] == "extra")
        assert row["unit"] == "dB" and row["range"] == ">=0"
        inst = Child({"extra": 3.0}, alpha=0.5)
        assert inst.params.extra == 3.0 and inst.params.alpha == 0.5
        with pytest.raises(ValidationError):
            Child({"unknown": 1})
    finally:
        registry.unregister("scheduler", "test_pf_child")


def test_duplicate_and_missing_methods():
    with pytest.raises(registry.DuplicateComponentError):

        @registry.register("scheduler", "round_robin")
        class Other(ProportionalFair):
            pass

    with pytest.raises(TypeError):

        @registry.register("pathloss", "broken_pl")
        class Broken(Component):
            pass


def test_reregistering_same_class_is_idempotent():
    cls = registry.get("pathloss", "free_space")
    assert registry.register("pathloss", "free_space")(cls) is cls


def test_import_path_registers_file(tmp_path):
    f = tmp_path / "my_pl.py"
    f.write_text(
        "import numpy as np\n"
        "from vektorran.core.component import Component\n"
        "from vektorran.core.registry import register\n"
        "@register('pathloss', 'tmp_const', summary='const')\n"
        "class C(Component):\n"
        "    def compute(self, d2d_m, d3d_m, h_bs_m, h_ut_m, fc_ghz, los):\n"
        "        return np.full(np.shape(d2d_m), 100.0)\n",
        encoding="utf-8",
    )
    try:
        m1 = registry.import_path(f)
        m2 = registry.import_path(f)
        assert m1 is m2
        pl = registry.create("pathloss", "tmp_const")
        assert np.all(pl.compute(np.ones((2, 3)), None, None, None, 3.5, None) == 100.0)
    finally:
        registry.unregister("pathloss", "tmp_const")


def test_entry_points_declared():
    from importlib.metadata import entry_points

    names = {ep.name for ep in entry_points(group="vektorran.scheduler")}
    assert {"round_robin", "proportional_fair"} <= names


def test_params_model_is_strict():
    class P(ParamsModel):
        a: int = 1

    with pytest.raises(ValidationError):
        P(b=2)


def test_every_component_reachable_from_builtins_and_entry_points():
    """Every ``@register`` in the package is imported by ``BUILTIN_MODULES`` and declared (same
    ``module:Class``) in the ``vektorran.<kind>`` entry points of pyproject.toml."""
    import importlib
    import pkgutil
    from pathlib import Path

    tomllib = pytest.importorskip("tomllib")
    import vektorran

    for mod in registry.BUILTIN_MODULES:
        importlib.import_module(mod)
    builtin = {(k, n) for k, d in registry._REGISTRY.items() for n in d}
    for mi in pkgutil.walk_packages(vektorran.__path__, "vektorran."):
        if mi.name.endswith("__main__") or mi.name.startswith(("vektorran.cli", "vektorran.gui", "vektorran.mcp")):
            continue
        try:
            importlib.import_module(mi.name)
        except ImportError:  # optional extras
            continue
    found = {
        (k, n): f"{c.__module__}:{c.__qualname__}"
        for k, d in registry._REGISTRY.items()
        for n, c in d.items()
        if c.__module__.startswith("vektorran.") and not c.__module__.startswith("vektorran.testing")
    }
    assert set(found) - builtin == set(), "components not imported by BUILTIN_MODULES"
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    if not pyproject.exists():
        pytest.skip("source tree only")
    eps = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["entry-points"]
    declared = {
        (grp.split(".", 1)[1], name): val
        for grp, d in eps.items()
        if grp.startswith("vektorran.")
        for name, val in d.items()
    }
    missing = {k: v for k, v in found.items() if declared.get(k) != v}
    assert not missing, f"entry points missing or stale: {missing}"
    assert not set(declared) - set(found), "entry points without a registered component"
