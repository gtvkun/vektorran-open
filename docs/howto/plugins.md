# How-to: ship components in your own package (entry points)

You can distribute schedulers, channel models or traffic models without touching the
VektorRAN repository. Publish them as a normal Python package that declares
**entry points** in the group `vektorran.<kind>`. When the registry loads, it imports every
entry point. The components then appear in `vektor catalog`, can be used from any scenario,
and are covered by the `vektor test` contract tests.

A complete, installable example is in
[`examples/plugin_package/`](https://github.com/gtvkun/vektorran-open/tree/main/examples/plugin_package):

```text
examples/plugin_package/
  pyproject.toml
  README.md
  src/vektorran_demo_plugin/
    __init__.py
    scheduler.py      # scheduler/pf_min_rate (inherits proportional_fair)
    pathloss.py       # pathloss/close_in   (Component from scratch)
  tests/
    test_demo_plugin.py
```

## 1. Declare the entry points

```toml
[project]
name = "vektorran-demo-plugin"
dependencies = ["vektorran>=0.1.0.dev0"]

[project.entry-points."vektorran.scheduler"]
pf_min_rate = "vektorran_demo_plugin.scheduler:PfMinRate"

[project.entry-points."vektorran.pathloss"]
close_in = "vektorran_demo_plugin.pathloss:CloseIn"
```

The value is `module:Class` or just `module`. Importing the module runs its `@register`
decorators. If a class is not decorated, it is registered under the entry-point name.
VektorRAN's own built-in components are declared the same way in its `pyproject.toml`.

A plugin that fails to import produces a warning and is skipped. It never breaks the
simulator.

## 2. Write the components

They are ordinary components (see [add a component](add-component.md)):

```python
@register("scheduler", "pf_min_rate",
          summary="PF with a boost (up to 1 + k) for UEs whose average rate is below min_rate_bps.",
          references=["A. Jalali, R. Padovani, R. Pankaj, ... IEEE VTC2000-Spring"],
          author="vektorran-demo-plugin", examples=[{}, {"k": 0.0}, {"min_rate_bps": 2e6, "k": 10.0}])
class PfMinRate(ProportionalFair):
    class Params(ProportionalFair.Params):
        min_rate_bps: float = Field(1e6, gt=0, description="Target minimum average rate R_min.",
                                    json_schema_extra={"unit": "bit/s"})
        k: float = Field(4.0, ge=0, description="Maximum extra weight for a UE at zero average rate.")

    def metric(self, ctx):
        p = self.params
        deficit = np.clip((p.min_rate_bps - ctx.avg_tput_bps) / p.min_rate_bps, 0.0, 1.0)
        return super().metric(ctx) * (1.0 + p.k * deficit)[:, None]
```

Choose distinctive names. A plugin cannot reuse the name of an existing component of the
same kind.

## 3. Install, discover, test

```bash
pip install ./examples/plugin_package          # or -e for development
vektor catalog scheduler                       # ... pf_min_rate  experimental ...
vektor show scheduler pf_min_rate
vektor test scheduler pf_min_rate              # 36 passed, 0 failed
vektor test pathloss close_in
pytest examples/plugin_package/tests
vektor compare --scenario minimal_dense --schedulers proportional_fair,pf_min_rate --slots 300
```

The plugin's own tests use the public testing helpers:

```python
from vektorran import catalog
from vektorran.testing import assert_contracts

def test_components_are_discovered_through_entry_points():
    names = {(c.kind, c.name) for c in catalog()}
    assert ("scheduler", "pf_min_rate") in names

def test_contracts():
    assert_contracts("scheduler", "pf_min_rate")
    assert_contracts("pathloss", "close_in")
```

VektorRAN also installs a pytest plugin with a `vektor_component` fixture. It is
parametrized over every registered component, including yours:

```python
def test_all_contracts(vektor_component):
    assert_contracts(*vektor_component)
```

`tests/test_examples.py` builds and installs this example package into a temporary folder
and runs its tests. It is the CI check that the mechanism works.

## Alternatives to a package

| need | use |
|---|---|
| one file next to a scenario | `plugins: [./my_model.py]` in the YAML (path relative to the YAML) |
| a module on `PYTHONPATH` | `plugins: [my_package.my_module]` |
| a file outside the scenario's folder | `plugins: [../shared/model.py]` plus `--allow-plugins` (or `--plugin`) |
| CLI only | `vektor run ... --plugin my_model.py` (repeatable) |
| Python | `vektorran.core.registry.import_path("my_model.py")` |

Results record the class path and version of every component in `provenance.json`, so runs
that use plugins stay traceable.

## Trust model: when plugin code runs

A plugin is Python code, and importing it runs it with your permissions. VektorRAN therefore
never imports plugins as a side effect of *validating* a scenario; it imports them only when a
scenario is *loaded* (`load_scenario`, `vektor run/compare/sweep`, the RL tools, the GUI), under
an explicit policy:

| policy | what is imported | how to choose it |
|---|---|---|
| `"local"` (default) | `plugins:` entries declared by a scenario **file** that are module names, or `.py` files inside that file's folder (subfolders included) | nothing to do — this covers `vektor new`, `vektor new drl-scheduler` and the tutorials |
| `True` | every `plugins:` entry | `load_scenario(..., allow_plugins=True)`, CLI `--allow-plugins`, or `VEKTORRAN_ALLOW_PLUGINS=1` |
| `False` | nothing | `load_scenario(..., allow_plugins=False)`; the MCP server always uses this |

Under the default, a `plugins:` entry that only comes from a dict (for example a config built by
a program or received over the network) and a file outside the scenario's folder (`../x.py`, an
absolute path elsewhere) are **not** imported. If the scenario then fails to validate, the error
(`PluginNotLoadedError`) lists the skipped plugins and how to opt in. Components loaded explicitly
with `--plugin` / `import_path` or installed through entry points are always available.

Treat a scenario folder that contains `.py` files like a script: read it before running it, or
load it with `allow_plugins=False`. Entry-point packages run when the registry loads, like any
installed package. For code written by an LLM, see the sandbox of the
[MCP server](../mcp.md) (*Threat model*).
