# Spec: O-RAN-style interface (near-RT RIC and xApps)

> Kind: `xapp` (new). Scenario section: `oran:`. Gymnasium wrapper: `vektorran.oran.env.XAppEnv`.
> Modules: `oran/model.py`, `oran/e2node.py`, `oran/kpm.py`, `oran/xapp.py`, `oran/ric.py`, `oran/xapps.py`,
> `oran/env.py`, `oran/service.py`, `testing/contracts/oran.py`; MCP tools in `mcp/tools.py`, GUI in
> `gui/backend/oran.py` and `gui/app/tab_run.py`.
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

- an E2-node view of the simulated gNBs and cells: one node for the whole RAN, or one node per gNB (§2);
- KPM-style subscriptions and reports per cell, per slice and per UE, with a report period and a granularity
  period in slots (§3);
- an `XApp` base class and the registered kind `xapp` (§4);
- an in-process near-RT RIC with a configurable control delay (§5);
- RC-style controls validated against the configuration: slice PRB quotas and weights, scheduler parameters,
  per-UE weights and handover offsets (§6);
- a configurable policy for xApps that control the same target (§5.2);
- two rule-based built-in xApps (§7) and a Gymnasium wrapper in which the agent is the xApp (§8);
- MCP tools and a GUI panel to run xApps and read the RIC log (§12).

Not modelled: the E2 transport and encodings (E2AP, ASN.1, SCTP), the A1 and O1 interfaces, the non-RT RIC,
E2 setup, subscription deletion or failure procedures, and any conflict-mitigation logic beyond the simple
claim-based policy of §5.2.

A scenario without an `oran:` section runs exactly as before: `Simulator.ric` is `None`, no module of
`vektorran.oran` is imported, and the golden tests pass unchanged.

## 2. Mapping of O-RAN concepts

| O-RAN concept | VektorRAN object | Notes |
|---|---|---|
| E2 node (gNB) | `E2Node` (live view), `E2NodeInfo` (static description) | `oran.node_scope: ran` (default): one E2 node for the whole simulated RAN. `per_gnb`: one E2 node per gNB (site of `E2NodeInfo.cell_site`); §2.1. |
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
| Conflict handling between xApps | `oran.conflict`, `NearRtRic.conflicts` | `last_wins` (default), `reject` or `priority`; every conflict is logged (§5.2). |

### 2.1 Node scope

With `oran.node_scope: per_gnb` every gNB is an E2 node whose id is its site index (`E2NodeInfo.node_ids`,
`E2NodeInfo.node_cells(id)`). An xApp chooses the nodes it subscribes to with the parameter `nodes` (`None` = every
node, an id, or a list of ids) or, in its own `start`, with `KpmSubscription(..., node=...)`. Its *scope* is the
union of the cells of those nodes; `XApp.start` stores the view `E2NodeInfo.select(nodes)` in `self.node`
(`node`, `cells`, `scope_cells`, `full_scope`, `in_scope(cell)`).

- Indices stay global in every view: cells `0..C-1`, UEs `0..U-1`, array shapes `[G,C]`, `[G,C,S]`, `[G,U]`.
- A report of a partial scope (`report.node`, `report.cells`) is masked: the rows of the cells of other nodes are NaN
  (weight 0), and so are the UEs whose serving cell at the end of a granularity period is outside the scope.
  `report.ue_mask [G,U]` marks the UEs in scope. A UE therefore moves to the node of its new serving cell after a
  handover, and the granularity period that contains the handover already belongs to the new node. This biases the
  UE-level additive measurements of those periods (the bits served before the handover count for the new node);
  the cell- and slice-level measurements are exact, since they are indexed by cell. For mobility studies, use a
  small `granularity_slots`.
- Controls are validated against the scope (§5.1).
- With `node_scope: ran` the only node is `0`; `nodes: 0` is the whole RAN. An xApp that subscribes to every node
  behaves exactly as with `ran`.

## 3. KPM-style reports

### 3.1 Subscription

```python
KpmSubscription(period_slots=40, granularity_slots=10, levels=("cell", "slice"), metrics=None)
```

- `period_slots ≥ 1`: one report every `period_slots` slots;
- `granularity_slots` (default: the period) must divide the period; the report holds `G = period_slots /
  granularity_slots` rows, the oldest first;
- `levels`: a non-empty subset of `cell`, `slice`, `ue`; levels that no subscription asks for are not computed;
- `metrics`: optional subset, as `"level.name"` or a bare `name` for every level;
- `node`: the E2 node(s) subscribed to, `None` (default, every node), an id or a sequence of ids (stored as a sorted
  tuple); see §2.1.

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

Without slicing the slice level has one slice, `"default"`, with all the UEs. `KpmReport.mean(level)` gives the
value over the whole report window. Ratio measurements are pooled: `KpmReport.weights` carries their denominators
per granularity period (active UE-slots for `hol_delay_s`, transport blocks sent for `bler`, CQI samples for `cqi`,
UE-slots for the cell `sinr_db`), and `mean` returns the sum of numerators over the sum of denominators. An idle
period therefore does not pull `hol_delay_s` towards 0, and `bler` is the error ratio of the window, not a mean of
ratios. Maxima stay maxima, `buffer_bits`, `prb_quota` and the indices are the last value, and the other
measurements are plain means over the equal-length periods. `KpmReport.latest(level)` returns the last period.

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
slots s0+kP … s0+(k+1)P−1  ──►  report delivered at the end of slot t = s0+(k+1)P−1
                         xApp.control() runs at once (zero decision time)
                         control scheduled on Simulator.events for slot t+1+d
slot t+1+d           ──►  event applied at the start of the slot, before scheduling
```

- `s0` is the slot at which the RIC starts: 0 when it comes from the `oran:` section (it starts at every
  `Simulator.reset`), the current slot when `NearRtRic.attach` is called in the middle of a run. Report windows are
  aligned to `s0`, not to multiples of `P`.
- `d = 0` means that the control acts on the next slot. The total loop delay from the last measured slot to the
  first controlled slot is `d + 1` slots.
- Periods are whole numbers of slots: `period_ms` is rounded to `round(period_ms / slot duration)`. With
  `near_rt_bounds: true` (default) a period outside 10 ms to 1 s raises `ValueError` when the RIC starts.
- Controls are validated when they are submitted, against the current `E2NodeInfo`. With `on_invalid: raise`
  (default) an invalid control raises `ControlError`; with `drop` it is logged in `NearRtRic.rejected` and the run
  continues. A control that passed validation but fails when it is applied (the node changed in between) is always
  dropped, logged in `NearRtRic.rejected` and reported with a `logging` warning, whatever `on_invalid` says:
  raising at that point would abort the slot half-way. Applied controls are logged in `NearRtRic.applied`
  (`ControlRecord`: report slot, apply slot, xApp, control).
- The RIC draws no random numbers. Same seed → same reports → same controls.
- `Simulator.reset` clears the event queue and restarts the RIC: new E2 node view, xApps reset and started again,
  empty logs and conflict claims.

### 5.1 Scope of the controls

A control of an xApp is checked against `E2NodeInfo.select(scope)` of that xApp. With a partial scope (some nodes of
a `per_gnb` RAN) it is invalid, and handled by `on_invalid` like any invalid control, when it

- names a cell outside the scope (`SliceQuotaControl.cell`, the keys of a `HandoverOffsetControl` mapping);
- acts on every cell at once: `SliceQuotaControl(cell=None)`, a full `[C]` vector of `HandoverOffsetControl`, a
  full `[U]` vector of `UeWeightControl`, or the RAN-wide kinds `slice_weight` and `scheduler_params`
  (`RAN_WIDE_CONTROLS`: one scheduler and one weight table serve every cell; they are dropped from the
  `controls` of a partial view);
- names a UE (`UeWeightControl` mapping) that is not served by a cell in scope at submission time.

A per-UE control is checked again when it is applied: if one of its UEs has moved to a cell outside the scope in
between, the control is dropped and logged in `NearRtRic.rejected` (with a `logging` warning). When a UE whose
weight was set by an xApp of partial scope leaves that scope (handover), the RIC releases that xApp's claim on the
UE and resets its weight to 1: the xApp can neither see nor control the UE any more, and the xApp of the new node
can take it over without a conflict. Each release is logged in `NearRtRic.released` (slot, xApp, UE, new cell).

Controls submitted from outside the xApps (`NearRtRic.submit(..., xapp=None)`) are not scoped, and they do not
claim targets either (§5.2).

### 5.2 Conflicts between xApps

Every validated control of an xApp *claims* its targets (`RcControl.claims(node)`): one label per cell for
`slice_quota` and `handover_offset` (`slice_quota/cell3`), per UE for `ue_weight`, per slice scheduler and parameter
for `scheduler_params` (`scheduler_params/embb/beta`), and one label for `slice_weight`. A control whose targets
include some last claimed by another xApp is a conflict. `oran.conflict` decides:

| policy | the later control | the claim |
|---|---|---|
| `last_wins` (default) | applied (the behaviour before this option) | moves to the later xApp |
| `reject` | rejected | stays with the earlier xApp |
| `priority` | applied only if its xApp's `priority` is higher than that of every holder; ties are rejected | moves only when applied |

Since ties are rejected, with every xApp at the default `priority: 0` the policy `priority` behaves like `reject`.

Every conflict is logged in `NearRtRic.conflicts` (`ConflictRecord`: report and apply slots, xApp, holders,
targets, control, resolution, policy) and with a `logging` INFO message. A rejected conflict is also logged in
`NearRtRic.rejected`, with a reason that starts with `conflict with`; it never raises. Claims are checked at
submission, in xApp order within a slot. A claim lapses when its holder has not asserted it again for more than
`oran.claim_ttl_slots` slots (default: the holder's shortest report period), so an xApp that stopped sending a
control does not block the others for the rest of the run; an xApp that sends a control only when its value changes
needs a longer TTL to keep its claim. Claims are cleared by `reset`. With a single xApp there is nothing to check
and no claim is recorded. Controls from outside the xApps neither claim nor conflict.

The log is bounded: a `ConflictRecord` keeps at most 16 target labels (`n_targets` gives the total), at most
`oran.max_log` conflict and release records are kept (default 10 000; `n_conflicts` and `n_released` stay exact),
and the plain-data form of a control (`ControlRecord.to_dict`) summarizes a vector or mapping longer than 16
entries as `{"head": first 16, "len": n}`. `NearRtRic.log(max_rows, tail=False)` returns counts and rows of the
lists as plain data (the first rows, or the first and last halves with `tail=True`); `NearRtRic.nodes()` lists the
E2 nodes and the xApps subscribed to each.

## 6. RC-style controls

| control | fields | validation | effect | requires |
|---|---|---|---|---|
| `SliceQuotaControl` | `shares [S]`, `cell` (None = all) | finite, ≥ 0, positive sum, valid cell | `set_shares` of the external allocator: shares projected onto the RRM-policy ratios | `slicing.allocator: external` |
| `SliceWeightControl` | `weights [S]` | finite, > 0 | weights of the slices in the sharing of the PRBs above the guarantees | slicing |
| `SchedulerParamsControl` | `params {name: value}`, `slice` | scalar values, names in the scheduler's `runtime_params`, ranges checked by the `Params` model of each target scheduler | new `params` of the scheduler (of one slice or all slices) | a scheduler with `runtime_params` |
| `UeWeightControl` | `weights [U]` or `{ue: w}` | finite scalars in `(0, 10⁶]`, valid UE | metric × weight (weight 1 = unchanged) | every target scheduler has `supports_ue_weight` |
| `HandoverOffsetControl` | `cio_db [C]` or `{cell: dB}` | finite scalars within ±24 dB, valid cell | `A3Handover.set_cio` | `rrm.handover: a3` |

`E2NodeInfo.controls` lists the controls the node accepts; a control the node does not support is rejected
(`ControlError`). Two class attributes of `MetricScheduler` say what a scheduler honours, and both are explicit
opt-ins (default: nothing):

- `supports_ue_weight = True` on the schedulers whose metric is a non-negative priority used by the standard
  assignment: `proportional_fair` (and `gpf`), `max_ci`, `alpha_fair`, `bet`, the delay rules (`mlwdf`, `exp_pf`,
  `exp_rule`, `log_rule`) and `fls`. It is off for `round_robin` (its age metric is 0 for a UE just served),
  `score` (raw scores can be negative), `weighted` (log-linear metric), `onnx` (the policy overrides
  `allocate`) and `optim_milp_slot` (its own `assign_new`).
- `runtime_params`: the parameters the scheduler reads at every slot, so that a change between two slots takes
  effect. `SchedulerParamsControl.check` rejects any other parameter (for example `max_frames` of `fls`, which sizes
  state built in `reset`). `SchedulerInfo.runtime_params` exposes the set to the xApps.

`E2NodeInfo.schedulers` and `SchedulerInfo.params` are read-only mappings. The controls change only the state they name: a run whose xApps send no control is bit-exact with
a run without RIC.

## 7. Built-in xApps

- `xapp/slice_delay_balancer` — per cell, if the slice with the highest delay pressure (`hol_delay_max_s /
  delay budget`) is above `target`, a share `step` moves to it from the slice with the lowest pressure; if no slice
  is above `target/2`, the shares move back towards their initial values. Needs `slicing.allocator: external`.
  The xApp keeps its own copy of the shares it commanded and does not read `prb_quota` back (with a control delay
  the report still shows the old quota), so it must be the only controller of the slice shares.
- `xapp/pf_fairness_tuner` — computes the Jain index of the mean throughputs of the UEs active in the window and
  moves the PF exponent `beta` by `step`, within `[beta_min, beta_max]` (`beta_min ≤ beta_max` is checked), to keep
  the index within `target_jain ± band` (larger `beta` = fairer).

Both are baselines, not optimized controllers. The catalog scenario `oran_slicing` runs `slice_delay_balancer` on
`drl_slicing` with a 20 ms period and a 2-slot control delay.

## 8. Gymnasium wrapper

`XAppEnv(scenario="drl_slicing", cell=0, period_ms=50, control_delay_slots=None, episode_reports=40, ...)` (extra
`[rl]`). One step is one control period:

- action `Box(-1, 1, (S,))`: shares `softmax(kappa·a)` of the slices of `cell`, sent as a `SliceQuotaControl`;
- observation `Box(0, 1, (S·7,))`: per slice of `cell`, PRB share, quota share, throughput share, active UEs per
  UE of the cell, `log(1 + buffer)` normalized at 100 Mbit, maximum HOL delay over twice the budget, BLER;
- reward: `sla − delay_weight · excess + thp_weight · served`, where `sla` is the fraction of the active slices
  that met their delay budget, `excess` the mean over the active slices with a budget of
  `min(max(0, hol_delay_max_s / budget − 1), 10)` (a graded delay term: a near miss and a 10× miss differ), and
  `served` the share of the cell's demand served in the window, bits delivered / (bits delivered + bits still
  queued); with infinite full-buffer queues `served` falls back to the throughput over a nominal peak
  (`n_rb·12·14·6` bit per slot). `reward_fn(report, env)` replaces it;
- after `reset` the simulator runs `warmup_reports + 1` report periods with the initial shares; the last one gives
  the first observation;
- the episode is truncated after `episode_reports` steps. Episode `k` after `reset(seed=b)` (or the constructor
  seed) uses the simulator seed `SeedSequence([b, k]).generate_state(1)[0]` (`XAppEnv.episode_seed`). With the
  former `b + k`, episode 1 of base 0 was the same run as episode 0 of base 1; the derived seeds of different
  `(b, k)` pairs do not repeat (tested over 20 bases × 50 episodes).

The xApps of an `oran:` section of the scenario are not run by the wrapper; only its `control_delay_slots` is used.

## 9. Configuration

```yaml
oran:
  enabled: true              # default true when the section is present
  control_delay_slots: 2     # control acts on slot t + 1 + 2 after a report ending at slot t
  near_rt_bounds: true       # periods must be within 10 ms .. 1 s
  on_invalid: raise          # or drop (logged in ric.rejected)
  node_scope: ran            # or per_gnb: one E2 node per gNB (§2.1)
  conflict: last_wins        # or reject | priority (§5.2)
  claim_ttl_slots: null      # claim lifetime in slots (null: each xApp's shortest report period; §5.2)
  max_log: 10000             # conflict and UE-release records kept (the counters stay exact)
  xapps:
    - name: slice_delay_balancer
      params: {period_ms: 20, step: 0.05, target: 0.8}
    - name: pf_fairness_tuner
      params: {period_ms: 100, target_jain: 0.6}
```

Every xApp also takes `nodes` (`None`, an id or a list of ids; §2.1) and `priority` (integer, default 0; §5.2).
Two balancers, each in charge of a group of gNBs:

```yaml
oran:
  node_scope: per_gnb
  conflict: reject
  xapps:
    - name: slice_delay_balancer
      params: {period_ms: 20, nodes: [0, 1, 2]}
    - name: slice_delay_balancer
      params: {period_ms: 20, nodes: [3, 4, 5, 6]}
```

`slice_delay_balancer` controls only the cells of its nodes. `pf_fairness_tuner` changes a RAN-wide parameter, so
it refuses a partial scope.

The xApp specifications are validated like every component (`ValueError` for an unknown name or invalid
parameters).

## 10. Limitations

- A per-gNB E2 node shares the simulator's single scheduler and slice-weight table with the other nodes, so the
  RAN-wide controls need an xApp subscribed to every node. Reports keep the global array shapes (out-of-scope entries
  are NaN), and the UE-to-node assignment uses the serving cell at the end of each granularity period (§2.1: the
  period of a handover counts for the new node).
- No E2 encoding, transport, loss or jitter: the control delay is a fixed number of slots, and the measurement
  delay is zero (a report is available at the end of its window).
- Conflict handling is per target and first-order: claims, not intents or effects. Two xApps that act on
  different targets with opposite effects (e.g. the quota of a cell and the CIO of its neighbour) are not detected.
- Controls act on the primary carrier (downlink, or uplink with `link: ul`); the schedulers of secondary carriers
  (carrier aggregation) are not controlled.
- `UeWeightControl` and `SchedulerParamsControl` work only on the schedulers that declare `supports_ue_weight` and
  `runtime_params` (§6). A new scheduler inherits both from its base class (a subclass of `proportional_fair`
  keeps them, and must turn `supports_ue_weight` off if its metric can be negative); a direct subclass of
  `MetricScheduler` has neither until its author opts in.
- Measurement names and definitions are VektorRAN's own; they are not the measurement identifiers of the O-RAN
  or 3GPP specifications.

## 11. Tests

`tests/test_oran.py`: default path untouched (no `oran` key, module not imported, a disabled section and a
passive xApp are bit-exact in the per-slot served bits, scheduled UEs, serving cells and PRBs, with and without
slicing), pooled means of ratio measurements, the `supports_ue_weight` / `runtime_params` opt-ins, apply-time
failures dropped and logged, non-overlapping episode seeds of the Gymnasium wrapper, reports equal to the engine slot reports (throughput, PRBs, slice PRBs, BLER, HOL
delay), subscription checks, control delay `d ∈ {0, 3}`, near-RT bounds, rejection of invalid controls
(`raise` and `drop`), each control's effect, the YAML section and the built-in xApps, determinism with the seed and
after `reset`, and the Gymnasium wrapper. Node scope and conflicts: explicit `node_scope: ran` / `conflict:
last_wins` and `per_gnb` with xApps subscribed to every node are bit-exact with the default; two balancers on
complementary gNB sets reproduce one balancer on the RAN; per-node reports equal the full report on the cells and
UEs in scope and are NaN elsewhere; UEs move between nodes on handover; out-of-scope and RAN-wide controls are
rejected; per-UE controls are checked again when applied, and the claim and weight of a UE that leaves the scope
are released; each conflict policy (`last_wins`, `reject`, `priority`, ties), the claim TTL, the bounded conflict
log and the YAML priorities; determinism of per-gNB runs with conflicts, also after `reset`. MCP tools: `tests/test_mcp.py`; GUI: `tests/test_gui_backend.py`,
`tests/test_gui_app.py`. Contracts of the kind `xapp` run for every registered xApp
(`tests/test_contracts.py`). Examples: `examples/17_oran/rule_xapp.py`, `examples/17_oran/drl_xapp.py`
(`tests/test_examples.py`, `--quick`).

## 12. MCP tools and GUI

MCP server ([mcp](../mcp.md)), built on the plain-data helpers of `vektorran.oran.service`:

- `list_xapps` — registered xApps with their parameter tables, and the values of `node_scope`, `conflict` and
  `on_invalid`;
- `describe_e2_nodes(scenario | yaml, node_scope)` — the E2 nodes of a scenario: cells and accepted controls of each
  node, and the RAN-wide controls; it builds the simulator but runs no slot;
- `run_oran(scenario | yaml, xapps, node_scope, conflict, control_delay_slots, on_invalid, slots, seed,
  overrides, max_rows)` — one seed: summary metrics, E2 nodes with their xApps and the RIC log (`NearRtRic.log`,
  at most `max_rows ≤ 200` rows per list). Omitted arguments keep the scenario's `oran:` section; `on_invalid`
  defaults to `drop` here so that a rejected control shows up in the log instead of ending the run. With built-in
  components the run is one job of the server's job pool (it counts towards `max_concurrent_jobs`, writes
  `job.json` and `summary.json` in `runs/<run_id>/` and is awaited up to `max_wait_s`; past that the tool returns
  the job status, to poll with `job_status`).

They follow the rules of the other tools: scenario names, never paths; the budget limits; xApps only by registered
name, with parameters validated by their model; a scenario that names workspace plugins runs only in the sandbox
subprocess (sandbox operation `oran`). There the server measures the time of the child itself (it never trusts
a time reported by plugin code), checks the shape and types of the output and marks the result `"untrusted": true`.

GUI (`vektor gui`), Run tab, card "O-RAN near-RT RIC (xApps)": enable the RIC, add xApps and edit their
parameters (including `nodes` and `priority`), choose the node scope, the conflict policy, the control delay and the
policy for invalid controls, and show the E2 nodes of the selected scenario. After the run the tab shows the counts
and a table of the applied, rejected and conflicting controls (the first and the last rows of each list). The logic is in `vektorran.gui.backend.oran`
(`oran_overrides`, `e2_nodes`, `ric_log`, `ric_rows`).
