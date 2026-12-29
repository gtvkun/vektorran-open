# Extending VektorRAN

## Components, kinds and cards

Every model is a **component**: a class that

1. subclasses `vektorran.core.component.Component`;
2. implements the Protocol of its **kind** (`vektorran.core.interfaces`, see [INTERFACES.md](INTERFACES.md), which fixes the
   array shapes `[C,U,B]` and units);
3. declares its parameters in a nested pydantic model `Params`;
4. is registered with `@register(kind, name, summary=..., references=[...], ...)`, which
   attaches a **card** (`ComponentCard`: name, kind, summary, params, references, status,
   version, author, examples).

```python
import numpy as np
from pydantic import Field
from vektorran.core.component import Component, ParamsModel
from vektorran.core.registry import register

@register("pathloss", "my_log_distance",
          summary="Log-distance pathloss",
          references=["T. S. Rappaport, Wireless Communications, 2nd ed., eq. (4.68)"])
class LogDistance(Component):
    class Params(ParamsModel):
        exponent: float = Field(3.5, gt=0, description="Pathloss exponent")
        pl0_db: float = Field(40.0, description="PL at 1 m", json_schema_extra={"unit": "dB"})

    def compute(self, d2d_m, d3d_m, h_bs_m, h_ut_m, fc_ghz, los, **kwargs):
        return self.params.pl0_db + 10 * self.params.exponent * np.log10(np.maximum(d3d_m, 1.0))
```

Kinds: `deployment, mobility, los, pathloss, shadowing, fading, antenna, precoder, csi,
link_abstraction, link_adaptation, harq, scheduler, traffic, association, handover,
metric` (+ `reward, observation, action` for the RL extra).

## Inheritance

* **Code**: derive from an existing component class and override only what changes
  (`class Params(Base.Params)` adds parameters).
* **Card**: when a registered class inherits from another registered class, fields not
  given are copied from the parent card (`summary`, `references`, `author`,
  `description`); `status` restarts at `experimental`, `version` at `0.1.0`, and the
  card records `parent`. The Portuguese texts (`summary_pt=`, parameter
  `json_schema_extra={"description_pt": ...}`) follow their English text: a child that gives its own
  `summary` does not inherit the parent's `summary_pt`.
* **Scenarios**: `extends: <name or path>` deep-merges the child YAML on top of the base;
  changing a component `name` drops the old parameters; the chain is stored in
  `lineage` and in the results provenance. `description_pt` comes from the same layer as
  `description`: a child that sets its own `description` does not inherit the parent's `description_pt`.

## Schedulers

Most schedulers only need a priority metric:

```python
from vektorran.mac.base import MetricScheduler

@register("scheduler", "max_ci", summary="Max C/I", references=["..."])
class MaxCI(MetricScheduler):
    def metric(self, ctx):                 # -> [U, B], larger wins
        return ctx.rate_rb_bps
```

The base class serves pending HARQ retransmissions first, then runs the vectorized
per-cell/per-RB argmax over eligible UEs (data, free HARQ process, not in handover
interruption), trims RBs beyond each UE's buffer (`buffer_aware`), and fills MCS/TBS
through the configured link adaptation. The averaged throughput `ctx.avg_tput_bps` is
maintained by the framework (`mac.tc_slots`). Use `post_allocate(ctx, alloc)` and
`observe(report)` for extra state. The exact signatures of every kind are in
[INTERFACES.md](INTERFACES.md).

## `vektor new`

```bash
vektor new scheduler --from proportional_fair --name my_sched --dir .
```

creates

```
my_sched/
  my_sched.py        # class MySched(ProportionalFair) + @register(..., card)
  test_my_sched.py   # contract tests + smoke run of the example
  example.yaml       # extends: minimal, plugins: [./my_sched.py], uses my_sched
```

Then `pytest my_sched/`, `vektor run my_sched/example.yaml`,
`vektor compare --scenario my_sched/example.yaml --schedulers proportional_fair,my_sched`.

## Contract tests

`vektorran.testing.contracts` holds invariants per kind (e.g. scheduler: at most one
owner per RB and cell, RBs only to UEs of that cell with data, deterministic for a seed;
pathloss: correct shape, positive, non-decreasing with distance). Run them with
`vektor test <kind> <name>` or in pytest:

```python
from vektorran.testing import assert_contracts

def test_contracts(vektor_component):      # parametrized over all registered components
    assert_contracts(*vektor_component)
```

Passing every *required* contract (plus unit tests) qualifies a component for status
`tested`; `validated` requires documented agreement with reference results.

## Plugins (external packages)

Declare entry points in group `vektorran.<kind>`:

```toml
[project.entry-points."vektorran.scheduler"]
my_sched = "my_package.sched:MySched"
```

or list modules/files in a scenario: `plugins: [my_package.sched, ./local_model.py]`.

## Component catalog pages

`python scripts/gen_cards.py` writes one Markdown page per component under
`docs/catalog/` from the cards, in English (`*.md`) and Portuguese (`*.pt.md`).
