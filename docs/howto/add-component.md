# How-to: add a component of any kind

Every model in VektorRAN is a component of a *kind*. You add one in the same way for every
kind:

1. `vektor new <kind> --from <closest catalog entry> --name <my_name> --dir <folder>`;
2. implement the method(s) of the kind. The generated stubs call `super()`, so the
   component works before you change anything;
3. declare parameters in the nested `Params` model (default, bounds, description, unit);
4. fill the card (`summary`, `references`, `author`, `examples`);
5. `pytest <folder>` and `vektor test <kind> <my_name> --plugin <folder>/<my_name>.py`;
6. select it from a scenario (`plugins: [./my_name.py]` plus the scenario key below), or
   ship it in a package ([plugins](plugins.md)).

The array shapes and units of every method are fixed in [Interfaces](../INTERFACES.md):
`C` cells, `U` UEs, `B` RBs, dB / dBm / bit / s.

## Template table

| kind | methods to implement | good `--from` base | scenario key | contract highlights |
|---|---|---|---|---|
| `deployment` | `place` | `hex_38901`, `ppp`, `explicit` | `deployment` | shapes, positions inside the area, indoor flags |
| `mobility` | `init_velocity`, `update` | `linear`, `random_walk` | `mobility` | positions finite, speed respected, deterministic |
| `los` | `p_los` | `tr38901` | `channel.los` | 0 ≤ p ≤ 1, shape `[C,U]` |
| `pathloss` | `compute` | `tr38901`, `free_space` | `channel.pathloss` | shape, positive, non-decreasing with distance |
| `shadowing` | `sample` | `spatial`, `iid` | `channel.shadowing` | zero mean, σ, spatial correlation |
| `fading` | `channel` | `tdl`, `block`, `flat` | `channel.fading` | unit mean power, shape (dense `[C,U,B]` or sparse) |
| `antenna` | `gain_db` | `tr38901_panel`, `sector_simple` | `antenna` | max gain, symmetry, finite |
| `precoder` | `weights` | `zf`, `rzf`, `type1` | `phy.precoder` (SU), `phy.mimo.mu_precoder` (MU) | power normalization |
| `csi` | `measure`, `available` | `cqi`, `mimo`, `ideal` | `phy.csi` | report delay/period, CQI range |
| `link_abstraction` | `effective_sinr`, `bler`, `decode` | `miesm`, `eesm`, `shannon` | `phy.link_abstraction` | BLER monotone in SINR, in [0, 1] |
| `link_adaptation` | `rb_estimates`, `select`, `sinr_estimate_db`, `tbs`, `modcod`, `update`, `decide` | `olla`, `shannon` | `phy.link_adaptation` | MCS in table range, TBS consistent |
| `harq` | `free_process`, `pending_retx`, `register_tx`, `combine`, `feedback` | `nr`, `none` | `phy.harq` | process accounting, K1 delay, max_tx |
| `scheduler` | `allocate`, or only `metric(ctx) -> [U,B]` on `MetricScheduler` | `proportional_fair`, `mlwdf`, `score` | `mac.scheduler` | ≤ 1 owner per RB, only eligible UEs of the cell, deterministic |
| `traffic` | `arrive`, `buffer_bits`, `hol_delay_s`, `deadline_remaining_s`, `qos`, `pull`, `delivered`, `lost`, `requeue`, `stats` | `ftp3`, `cbr`, `mix` | `traffic` | bit conservation (arrived = delivered + dropped + queued) |
| `association` | `associate` | `max_rsrp`, `max_rx_power` | `rrm.association` | one serving cell per UE |
| `handover` | `start`, `step` | `a3` | `rrm.handover` | event timing, no HO to the serving cell |
| `metric` | `on_slot`, `summary` | `throughput`, `jain` | `metrics: [..., my_metric]` | summary keys are floats |
| `observation`, `action`, `reward` | see `docs/specs/rl.md` | RL extra | RL environment arguments | spaces, masks, finite rewards |

Run `vektor catalog <kind>` to list the existing entries, and `vektor show <kind> <name>`
to see a card.

## Example: a pathloss model from scratch

Not every component needs a parent. A pathloss model is a `Component` with `compute`:

```python
import numpy as np
from pydantic import Field
from vektorran.core.component import Component, ParamsModel
from vektorran.core.registry import register


@register("pathloss", "log_distance",
          summary="Log-distance pathloss PL0 + 10 n log10(d)",
          summary_pt="Perda de percurso log-distância PL0 + 10 n log10(d)",
          references=["T. S. Rappaport, Wireless Communications, 2nd ed., eq. (4.68)"],
          examples=[{}, {"exponent": 2.0}])
class LogDistance(Component):
    class Params(ParamsModel):
        exponent: float = Field(3.5, gt=0, description="Pathloss exponent",
                                json_schema_extra={"description_pt": "Expoente de perda de percurso"})
        pl0_db: float = Field(40.0, description="PL at 1 m", json_schema_extra={"unit": "dB"})

    def compute(self, d2d_m, d3d_m, h_bs_m, h_ut_m, fc_ghz, los, **kwargs):
        return self.params.pl0_db + 10 * self.params.exponent * np.log10(np.maximum(d3d_m, 1.0))
```

```yaml
extends: minimal
plugins: [./log_distance.py]
channel:
  pathloss: {name: log_distance, params: {exponent: 3.0}}
```

Because `compute` takes `**kwargs`, the engine passes it every optional pathloss keyword
(`ue_idx`, `cell_site`). To receive only some of them, or to have a typo caught at
registration, declare them on the card: `capabilities=["compute.ue_idx"]`. Add
`interface_version="1.7"` if the component relies on a feature of that version (see
[plugins](plugins.md#interface-version-and-capabilities)).

## Inheritance rules for cards

When a registered class inherits from another registered class, the card fields you do not
give (`summary`, `references`, `author`, `description`) are copied from the parent. `status`
restarts at `experimental`, `version` restarts at `0.1.0`, and the card records `parent`.
`vektor show` displays the lineage. `aliases` and `capabilities` are not inherited;
`interface_version` is.

Portuguese texts are optional: `summary_pt=` on the card, `json_schema_extra={"description_pt": ...}`
on a parameter and `description_pt:` in a scenario YAML are shown by the GUI (and the generated
catalog pages) when the language is pt-BR; English is the fallback. They follow their English text:
a child card that gives its own `summary` does not inherit the parent's `summary_pt`, and a scenario
that sets its own `description` does not inherit the parent's `description_pt`.

## Status levels

| status | meaning |
|---|---|
| `experimental` | new, or not covered by all required contracts |
| `tested` | passes every *required* contract test plus its own unit tests |
| `validated` | agreement with a published reference is documented (calibration, paper figure) and reviewed by a person |

## Contributing to the core

Move the module into the right subpackage under `src/vektorran/`. The `@register` decorator
is the only declaration you write: run `python scripts/gen_cards.py`, which updates the
built-in index `src/vektorran/core/_builtin_index.py` (used by the lazy registry) and
regenerates the catalog pages (`tests/test_registry.py::test_builtin_index_is_current` fails
until you do). Add unit tests with reference values from the cited source. See `CONTRIBUTING.md` and
its **clean-room rule**.
