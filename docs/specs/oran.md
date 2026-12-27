# Spec: O-RAN-style interface (near-RT RIC and xApps)

> Kind: `xapp` (new). Scenario section: `oran:`. Gymnasium wrapper: `vektorran.oran.env.XAppEnv`.
> Modules: `oran/model.py`, `oran/e2node.py`, `oran/kpm.py`, `oran/xapp.py`, `oran/ric.py`, `oran/xapps.py`,
> `oran/env.py`, `testing/contracts/oran.py`.
> Dependencies: [slicing](slicing.md) (slice quotas and weights), [schedulers](schedulers.md) (scheduler
> parameters, per-UE weights), [rrm](rrm.md) (A3 cell individual offsets), [rl](rl.md) (Gymnasium).
> Clean-room: written from public, general knowledge of the O-RAN architecture. No text, ASN.1 or table of an
> O-RAN specification is used. The interface is **E2-inspired**; it does not implement E2AP or any E2 service
> model and claims no conformance with them.

## 1. Scope

The O-RAN architecture opens the RAN to third-party control applications. A near-real-time RAN intelligent
controller (near-RT RIC) hosts *xApps*. An xApp subscribes to measurements of the RAN nodes, receives periodic
reports, and sends control actions back. The loop runs at 10 ms to 1 s.

This module reproduces that loop inside the simulator, so that a researcher can write an xApp (rule-based or
DRL) and test it against the simulated RAN:

- an E2-node view of the simulated gNBs and cells (§2);
- KPM-style subscriptions and reports per cell, per slice and per UE, with a report period and a granularity
  period in slots (§3);
- an `XApp` base class and the registered kind `xapp` (§4);
- an in-process near-RT RIC with a configurable control delay (§5);
- RC-style controls validated against the configuration: slice PRB quotas and weights, scheduler parameters,
  per-UE weights and handover offsets (§6);
- two rule-based built-in xApps (§7) and a Gymnasium wrapper in which the agent is the xApp (§8).

Not modelled: the E2 transport and encodings (E2AP, ASN.1, SCTP), the A1 and O1 interfaces, the non-RT RIC,
conflict mitigation between xApps, and E2 setup, subscription deletion or failure procedures.

A scenario without an `oran:` section runs exactly as before: `Simulator.ric` is `None`, no module of
`vektorran.oran` is imported, and the golden tests pass unchanged.

## 2. Mapping of O-RAN concepts

| O-RAN concept | VektorRAN object | Notes |
|---|---|---|
| E2 node (gNB) | `E2Node` (live view), `E2NodeInfo` (static description) | One E2 node for the whole simulated RAN; `E2NodeInfo.cell_site` gives the gNB (site) of every cell. |
| NR cell | cell index `0..C-1` | Arrays per cell have shape `[C]`. |
| E2 termination, E2AP messages | Python calls inside the process | No encoding, no transport, no message loss. |
| Near-RT RIC | `NearRtRic` | Built from `oran:` or attached with `NearRtRic.attach(sim, xapps)`. |
| xApp | subclass of `XApp`, kind `xapp` | Registered with `@register("xapp", name)`, listed in `oran.xapps`. |
| Subscription | `KpmSubscription` | Returned by `XApp.start(node)`. |
| KPM report, report period | `KpmReport`, `period_slots` | One report per period, delivered at the end of the period. |
| Granularity period | `granularity_slots` | `G = period / granularity` rows per report. |
| Measurement levels | `report.cell` `[G,C]`, `report.slice` `[G,C,S]`, `report.ue` `[G,U]` | §3.2. |
| Indication | `XApp.on_indication(report)` | The default implementation calls `XApp.on_report`. |
| RC control | `RcControl` subclasses, `XApp.control()`, `NearRtRic.submit` | Validated, then applied after the control delay. |
| Slice resource quota (RRM policy) | `SliceQuotaControl` | `slice_allocator/external.set_shares`. |
| Slice priority | `SliceWeightControl` | Weights of the sharing of the PRBs above the guarantees. |
| Scheduler configuration | `SchedulerParamsControl` | Scalar `params` of the scheduler (e.g. PF `alpha`, `beta`). |
| Per-UE priority | `UeWeightControl` | Multiplies the metric of metric-based schedulers. |
| Mobility control (handover offset) | `HandoverOffsetControl` | `A3Handover.set_cio` (cell individual offsets). |
| Near-RT loop, 10 ms to 1 s | check of `oran.near_rt_bounds` | §5. |
| E2 and processing latency | `oran.control_delay_slots` | §5. |
| Conflict mitigation | not modelled | Controls are applied in order: the last one wins. |

## 3. KPM-style reports

### 3.1 Subscription

```python
KpmSubscription(period_slots=40, granularity_slots=10, levels=("cell", "slice"), metrics=None)
```

- `period_slots ≥ 1`: one report every `period_slots` slots;
- `granularity_slots` (default: the period) must divide the period; the report holds `G = period_slots /
  granularity_slots` rows, the oldest first;
- `levels`: a non-empty subset of `cell`, `slice`, `ue`; levels that no subscription asks for are not computed;
- `metrics`: optional subset, as `"level.name"` or a bare `name` for every level.

`XApp.start` builds one subscription from the parameters `period_ms` (or `period_slots`), `granularity_slots` and
`levels`. An xApp may return several subscriptions; `control()` is called once after the reports of a slot.

### 3.2 Measurements

Every measurement is computed from data the engine already produces: the slot report (`SlotReport`) and the slot
context (`SlotContext`) of each slot. No extra simulation work is done. For a granularity period of `n` slots of
duration `T`:

| measurement | levels | definition | unit |
|---|---|---|---|
| `prb_used` | cell, slice, UE | mean PRBs used per slot (`rb_used`, slice PRBs, UE `n_rb`) | PRB |
| `prb_util` | cell | `prb_used / n_rb` | — |
| `prb_quota` | slice | guaranteed PRBs of the slice at the end of the period | PRB |
| `thp_bps` | cell, slice, UE | acknowledged bits (`served_bits`) over `n·T` | bit/s |
| `active_ues` | cell, slice | mean number of active UEs per slot¹ | UE |
| `buffer_bits` | cell, slice, UE | buffered bits at the end of the period | bit |
| `hol_delay_s` | cell, slice, UE | mean head-of-line delay over the active UE-slots (0 if none) | s |
| `hol_delay_max_s` | cell, slice | maximum head-of-line delay of an active UE | s |
| `cqi` | cell, UE | mean wideband CQI (NaN if the CSI model reports no CQI) | — |
| `sinr_db` | cell, UE | mean wideband SINR | dB |
| `bler` | cell, slice, UE | transport blocks in error / transport blocks sent (NaN if none) | — |
| `serving_cell`, `slice` | UE | at the end of the period | index |

¹ A UE is active in a slot if it has data queued at the end of the slot, was scheduled in it, or had a positive
HOL delay at its start. HOL delay and CQI are the values the scheduler saw at the start of the slot.

Without slicing the slice level has one slice, `"default"`, with all the UEs. `KpmReport.mean(level)` averages
over the granularity periods (maxima stay maxima, buffer and indices are the last value); `KpmReport.latest(level)`
returns the last period.

## 4. xApps (kind `xapp`)

An xApp is a component with the usual lifecycle and three methods (Protocol `XAppProtocol`):

| method | called | returns |
|---|---|---|
| `start(node: E2NodeInfo)` | once per run, after `bind` / `reset` | list of `KpmSubscription` |
| `on_indication(report)` | at the end of every report period | — |
| `control()` | right after the indications of a slot | zero or more `RcControl` |

The base class `XApp` resolves the period, stores the last report in `self.report` and calls `on_report`. Each
xApp gets its own random stream `self.rng` (`sim.rng.get("oran", i)`), so a stochastic xApp is reproducible with
the seed.

Contracts (`testing/contracts/oran.py`), run against a synthetic E2 node (`synthetic_node`, sliced with the
`external` allocator) and synthetic reports (`synthetic_report`): `xapp_controls_valid` (every control passes
`RcControl.check`), `xapp_deterministic`, and the recommended `xapp_period_near_rt`.

## 5. RIC and timing model

The engine calls `NearRtRic.on_slot(report, ctx)` at the end of every slot, after the metrics and the observers,
and `NearRtRic.on_reset(sim)` at every `Simulator.reset`. For a report period of `P` slots and a control delay of
`d` slots:

```
slots kP … (k+1)P−1  ──►  report delivered at the end of slot t = (k+1)P−1
                         xApp.control() runs at once (zero decision time)
                         control scheduled on Simulator.events for slot t+1+d
slot t+1+d           ──►  event applied at the start of the slot, before scheduling
```

- `d = 0` means that the control acts on the next slot. The total loop delay from the last measured slot to the
  first controlled slot is `d + 1` slots.
- Periods are whole numbers of slots: `period_ms` is rounded to `round(period_ms / slot duration)`. With
  `near_rt_bounds: true` (default) a period outside 10 ms to 1 s raises `ValueError` when the RIC starts.
- Controls are validated when they are submitted, against the current `E2NodeInfo`. With `on_invalid: raise`
  (default) an invalid control raises `ControlError`; with `drop` it is logged in `NearRtRic.rejected` and the run
  continues. Applied controls are logged in `NearRtRic.applied` (`ControlRecord`: report slot, apply slot, xApp,
  control).
- The RIC draws no random numbers. Same seed → same reports → same controls.
- `Simulator.reset` clears the event queue and restarts the RIC: new E2 node view, xApps reset and started again,
  empty logs.

## 6. RC-style controls

| control | fields | validation | effect | requires |
|---|---|---|---|---|
| `SliceQuotaControl` | `shares [S]`, `cell` (None = all) | finite, ≥ 0, positive sum, valid cell | `set_shares` of the external allocator: shares projected onto the RRM-policy ratios | `slicing.allocator: external` |
| `SliceWeightControl` | `weights [S]` | finite, > 0 | weights of the slices in the sharing of the PRBs above the guarantees | slicing |
| `SchedulerParamsControl` | `params {name: value}`, `slice` | scalar values, parameter names and ranges checked by the `Params` model of each target scheduler | new `params` of the scheduler (of one slice or all slices) | — |
| `UeWeightControl` | `weights [U]` or `{ue: w}` | finite, > 0, valid UE | metric × weight for metric-based schedulers (weight 1 = unchanged) | metric schedulers |
| `HandoverOffsetControl` | `cio_db [C]` or `{cell: dB}` | finite, within ±24 dB, valid cell | `A3Handover.set_cio` | `rrm.handover: a3` |

`E2NodeInfo.controls` lists the controls the node accepts; a control the node does not support is rejected
(`ControlError`). The controls change only the state they name: a run whose xApps send no control is bit-exact with
a run without RIC.

## 7. Built-in xApps

- `xapp/slice_delay_balancer` — per cell, if the slice with the highest delay pressure (`hol_delay_max_s /
  delay budget`) is above `target`, a share `step` moves to it from the slice with the lowest pressure; if no slice
  is above `target/2`, the shares move back towards their initial values. Needs `slicing.allocator: external`.
- `xapp/pf_fairness_tuner` — computes the Jain index of the mean UE throughputs of each report and moves the PF
  exponent `beta` by `step` to keep the index within `target_jain ± band` (larger `beta` = fairer).

Both are baselines, not optimized controllers. The catalog scenario `oran_slicing` runs `slice_delay_balancer` on
`drl_slicing` with a 20 ms period and a 2-slot control delay.

## 8. Gymnasium wrapper

`XAppEnv(scenario="drl_slicing", cell=0, period_ms=50, control_delay_slots=None, episode_reports=40, ...)` (extra
`[rl]`). One step is one control period:

- action `Box(-1, 1, (S,))`: shares `softmax(kappa·a)` of the slices of `cell`, sent as a `SliceQuotaControl`;
- observation `Box(0, 1, (S·7,))`: per slice of `cell`, PRB share, quota share, throughput share, active UEs per
  UE of the cell, `log(1 + buffer)` normalized at 100 Mbit, maximum HOL delay over twice the budget, BLER;
- reward: fraction of the active slices that met their delay budget plus `thp_weight` × the cell throughput over a
  nominal peak (`n_rb·12·14·6` bit per slot); `reward_fn(report, env)` replaces it;
- the episode is truncated after `episode_reports` steps; episode `k` uses seed `base + k`.

The xApps of an `oran:` section of the scenario are not run by the wrapper; only its `control_delay_slots` is used.

## 9. Configuration

```yaml
oran:
  enabled: true              # default true when the section is present
  control_delay_slots: 2     # control acts on slot t + 1 + 2 after a report ending at slot t
  near_rt_bounds: true       # periods must be within 10 ms .. 1 s
  on_invalid: raise          # or drop (logged in ric.rejected)
  xapps:
    - name: slice_delay_balancer
      params: {period_ms: 20, step: 0.05, target: 0.8}
    - name: pf_fairness_tuner
      params: {period_ms: 100, target_jain: 0.6}
```

The xApp specifications are validated like every component (`ValueError` for an unknown name or invalid
parameters).

## 10. Limitations

- One E2 node for the whole RAN; the per-gNB split is only the `cell_site` index.
- No E2 encoding, transport, loss or jitter: the control delay is a fixed number of slots, and the measurement
  delay is zero (a report is available at the end of its window).
- No conflict mitigation: several xApps may control the same parameter; controls are applied in order.
- Controls act on the primary carrier (downlink, or uplink with `link: ul`); the schedulers of secondary carriers
  (carrier aggregation) are not controlled.
- `UeWeightControl` assumes a non-negative scheduler metric; the default weight of 1 leaves the metric unchanged.
- `SchedulerParamsControl` assumes the scheduler reads its `params` at each allocation (true for the built-in
  metric schedulers); a scheduler that caches its parameters in `reset` needs its own handling.
- Measurement names and definitions are VektorRAN's own; they are not the measurement identifiers of the O-RAN
  or 3GPP specifications.

## 11. Tests

`tests/test_oran.py`: default path untouched (no `oran` key, module not imported, a disabled section and a
passive xApp are bit-exact), reports equal to the engine slot reports (throughput, PRBs, slice PRBs, BLER, HOL
delay), subscription checks, control delay `d ∈ {0, 3}`, near-RT bounds, rejection of invalid controls
(`raise` and `drop`), each control's effect, the YAML section and the built-in xApps, determinism with the seed and
after `reset`, and the Gymnasium wrapper. Contracts of the kind `xapp` run for every registered xApp
(`tests/test_contracts.py`). Examples: `examples/17_oran/rule_xapp.py`, `examples/17_oran/drl_xapp.py`
(`tests/test_examples.py`, `--quick`).
