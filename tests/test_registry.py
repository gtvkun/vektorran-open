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


def test_builtin_components_are_not_entry_points():
    """The built-ins have one source of truth (``@register`` + generated index); entry points are
    for external packages only.

    PT-BR: Os embutidos têm uma fonte única de verdade (``@register`` + índice gerado); entry points são apenas para
    pacotes externos.
    """
    from pathlib import Path

    tomllib = pytest.importorskip("tomllib")
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    if not pyproject.exists():
        pytest.skip("source tree only")
    eps = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["entry-points"]
    assert not [g for g in eps if g.startswith("vektorran.")]
    assert "pytest11" in eps


def test_params_model_is_strict():
    class P(ParamsModel):
        a: int = 1

    with pytest.raises(ValidationError):
        P(b=2)


def test_builtin_index_is_current():
    """Every ``@register`` in the package is in the generated index with the same ``module:Class``
    and aliases (regenerate with ``python scripts/gen_cards.py``).

    PT-BR: Todo ``@register`` do pacote está no índice gerado com o mesmo ``module:Class`` e aliases (regenere com
    ``python scripts/gen_cards.py``).
    """
    from vektorran.core import _builtin_index

    components, aliases = registry.build_builtin_index()
    assert components == _builtin_index.COMPONENTS, "stale index: run python scripts/gen_cards.py"
    assert aliases == _builtin_index.ALIASES, "stale index: run python scripts/gen_cards.py"
    assert set(registry.BUILTIN_MODULES) == {p.split(":")[0] for d in components.values() for p in d.values()}
    for kind, names in components.items():
        for name, path in names.items():
            assert registry.get_card(kind, name).class_path == path


def _run(code: str) -> str:
    import subprocess
    import sys

    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120)
    return out.stdout.strip()


def test_import_vektorran_is_lazy():
    """``import vektorran`` loads neither the engine nor SciPy; public names still resolve.

    PT-BR: ``import vektorran`` não carrega nem o motor nem o SciPy; os nomes públicos continuam resolvendo.
    """
    out = _run(
        "import sys, vektorran\n"
        "print(any(m in sys.modules for m in ('vektorran.core.engine', 'scipy', 'vektorran.core.registry')))\n"
        "print(vektorran.Simulator.__module__, vektorran.get.__module__, 'Simulator' in dir(vektorran))\n"
    )
    assert out.splitlines() == ["False", "vektorran.core.engine vektorran.core.registry True"]
    with pytest.raises(AttributeError):
        import vektorran

        vektorran.does_not_exist  # noqa: B018


def test_get_imports_only_the_component_module():
    """``get`` imports the module of the component asked for, not every built-in (no gymnasium).

    PT-BR: ``get`` importa o módulo do componente pedido, não todos os embutidos (sem gymnasium).
    """
    out = _run(
        "import sys\n"
        "from vektorran.core import registry\n"
        "cls = registry.get('scheduler', 'PF')\n"
        "mods = [m for m in registry.BUILTIN_MODULES if m in sys.modules]\n"
        "print(cls.__name__, 'gymnasium' in sys.modules, 'vektorran.rl.observations' in sys.modules, len(mods))\n"
    )
    name, gym, rl, n = out.split()
    assert (name, gym, rl) == ("ProportionalFair", "False", "False")
    assert int(n) < len(registry.BUILTIN_MODULES) // 4


def test_isolated_registry_and_entry_points(tmp_path, monkeypatch):
    """A fresh :class:`Registry` resolves built-ins lazily, loads class and module entry points,
    and leaves the default registry alone.

    PT-BR: Um :class:`Registry` novo resolve embutidos sob demanda, carrega entry points de classe e de módulo e
    não mexe no registry padrão.
    """
    from importlib.metadata import EntryPoint

    (tmp_path / "ep_demo_plugin.py").write_text(
        "import numpy as np\n"
        "from vektorran.core.component import Component\n"
        "from vektorran.core.registry import register\n"
        "from vektorran.mac.round_robin import RoundRobin\n"
        "@register('pathloss', 'ep_const', summary='const')\n"
        "class EpConst(Component):\n"
        "    def compute(self, d2d_m, d3d_m, h_bs_m, h_ut_m, fc_ghz, los):\n"
        "        return np.full(np.shape(d2d_m), 90.0)\n"
        "class Plain(RoundRobin):\n"
        "    pass\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    reg = registry.Registry()
    reg._eps = {k: [] for k in registry.KINDS}
    reg._eps["pathloss"] = [EntryPoint("whatever", "ep_demo_plugin", "vektorran.pathloss")]
    reg._eps["scheduler"] = [
        EntryPoint("ep_plain", "ep_demo_plugin:Plain", "vektorran.scheduler"),
        EntryPoint("ep_broken", "ep_demo_plugin_missing:X", "vektorran.scheduler"),
    ]
    try:
        assert reg.get("scheduler", "rr").__name__ == "RoundRobin"
        assert set(reg._components["scheduler"]) == {"round_robin"}  # only what was asked
        with pytest.warns(UserWarning, match="ep_broken"):
            assert reg.get("scheduler", "ep_plain").card.parent == "scheduler/round_robin"
        assert reg.create("pathloss", "ep_const").compute(np.ones(2), None, None, None, 3.5, None)[0] == 90.0
        assert {"ep_plain", "proportional_fair"} <= set(reg.names("scheduler"))
        with pytest.raises(registry.UnknownComponentError):
            reg.get("scheduler", "nope")
        empty = registry.Registry(builtins={}, builtin_aliases={}, entry_points=False)
        assert empty.catalog() == []
    finally:
        registry.unregister("pathloss", "ep_const")
        registry.unregister("scheduler", "ep_plain")
    assert "ep_plain" not in registry._REGISTRY["scheduler"]


def test_builtin_names_and_aliases_are_reserved():
    """A plugin cannot take a built-in name or alias, even before the built-in is imported.

    PT-BR: Um plugin não pode tomar um nome ou alias embutido, mesmo antes de o embutido ser importado.
    """
    reg = registry.Registry(entry_points=False)
    with pytest.raises(registry.DuplicateComponentError, match="built-in"):

        @reg.register("scheduler", "max_ci")
        class A(ProportionalFair):
            pass

    with pytest.raises(registry.DuplicateComponentError, match="alias"):

        @reg.register("scheduler", "my_pf", aliases=["rr"])
        class B(ProportionalFair):
            pass

    with pytest.raises(registry.DuplicateComponentError, match="alias"):

        @reg.register("scheduler", "maxci")
        class C(ProportionalFair):
            pass

    assert reg._components["scheduler"] == {}


def test_capabilities_drive_optional_keywords():
    """Declared capabilities decide the optional keywords; undeclared ones fall back to the signature.

    PT-BR: As capabilities declaradas decidem as palavras-chave opcionais; sem declaração vale a assinatura.
    """
    from vektorran.core.component import accepts, capabilities_of

    reg = registry.Registry(entry_points=False)

    @reg.register("pathloss", "caps_pl", capabilities=["compute.ue_idx"])
    class Caps(Component):
        def compute(self, d2d_m, d3d_m, h_bs_m, h_ut_m, fc_ghz, los, **kwargs):
            return np.zeros(np.shape(d2d_m))

    @reg.register("pathloss", "legacy_pl")
    class Legacy(Component):
        def compute(self, d2d_m, d3d_m, h_bs_m, h_ut_m, fc_ghz, los, *, cell_site=None):
            return np.zeros(np.shape(d2d_m))

    c, lg = Caps(), Legacy()
    assert accepts(c.compute, "ue_idx") and not accepts(c.compute, "cell_site")  # **kwargs no longer gets all
    assert accepts(lg.compute, "cell_site") and not accepts(lg.compute, "ue_idx")
    assert capabilities_of(Caps) == {"compute.ue_idx"}
    assert capabilities_of(Legacy, "pathloss") == {"compute.cell_site"}
    assert Legacy.card.capabilities is None

    class Child(Caps):  # inherits the class, not the declaration
        pass

    assert accepts(Child().compute, "cell_site")

    with pytest.raises(TypeError, match="does not take"):

        @reg.register("pathloss", "typo_pl", capabilities=["compute.ue_idz"])
        class Typo(Legacy):
            pass

    with pytest.raises(TypeError, match=r"method\.keyword"):

        @reg.register("pathloss", "bad_pl", capabilities=["ue_idx"])
        class Bad(Legacy):
            pass

    with pytest.warns(UserWarning, match="not optional keywords"):

        @reg.register("pathloss", "future_pl", capabilities=["compute.d2d_m"])
        class Future(Legacy):
            pass


def test_interface_version_check():
    """Another major raises; a newer minor warns; an older one is fine.

    PT-BR: Outra major gera erro; uma minor mais nova gera aviso; uma mais antiga está ok.
    """
    from vektorran.core.interfaces import INTERFACE_VERSION

    reg = registry.Registry(entry_points=False)
    major, minor = (int(x) for x in INTERFACE_VERSION.split(".")[:2])
    with pytest.raises(registry.InterfaceVersionError):

        @reg.register("scheduler", "v_major", interface_version=f"{major + 1}.0")
        class A(ProportionalFair):
            pass

    with pytest.warns(UserWarning, match="newer optional features"):

        @reg.register("scheduler", "v_minor", interface_version=f"{major}.{minor + 1}")
        class B(ProportionalFair):
            pass

    @reg.register("scheduler", "v_ok", interface_version="1.0")
    class C(ProportionalFair):
        pass

    assert C.card.interface_version == "1.0"
    with pytest.raises(ValidationError):
        registry.ComponentCard(name="x", kind="scheduler", interface_version="one")
