# Spec: RAN slicing

> Kind: `slice_allocator` (new). Scenario section: `slicing:`. Scheduler: `sliced`. Metric: `slicing`.
> RL: action `slice_shares`, observation `slice_features`, reward `slice_sla`.
> Modules: `slicing/model.py`, `slicing/allocators.py`, `slicing/scheduler.py`, `slicing/hook.py`,
> `slicing/kpi.py`, `slicing/rl.py`, `testing/contracts/slicing.py`.
> Dependencies: [schedulers](schedulers.md) (intra-slice schedulers), [traffic_qos](traffic_qos.md) (traffic
> groups, 5QI), [rl](rl.md) (environment).
> Clean-room: 3GPP TS 23.501, TS 28.541, TS 23.003 and the paper in §9.

## 1. Scope

A network slice is a logical network that serves one kind of service with its own guarantees (TS 23.501 §5.15).
In the RAN, slicing means that the PRBs of a cell are split between slices, and each slice schedules its own UEs.
This module adds RAN slicing to the downlink:

- slices with an S-NSSAI-like identity, a UE mapping and SLA targets (§2);
- a two-level scheduler: an inter-slice allocator decides the PRB budget of each slice per cell, and one
  intra-slice scheduler per slice uses that budget (§3);
- four allocators: fixed shares, the TS 28.541 RRM policy ratios, an SLA-aware heuristic, and an external one
  that an RL agent drives (§4);
- KPIs per slice (§7) and RL building blocks for inter-slice allocation (§6).

Not modelled: the core network part of slicing (NSSF, registration, PDU sessions), slice-aware admission control,
slicing of the uplink, and slicing of MU-MIMO layers (each PRB belongs to one slice). Slices share the cell's
power and interference: there is no per-slice numerology or bandwidth part.

A scenario without a `slicing:` section runs exactly as before. No module of `vektorran.slicing` is imported, and
the golden tests pass unchanged.

## 2. Slices

```yaml
slicing:
  slices:
    - {name: embb, type: eMBB, groups: [video], min_ratio: 0.3, thpt_per_ue_bps: 2.0e6}
    - {name: urllc, type: URLLC, five_qi: [85], scheduler: mlwdf, min_ratio: 0.3,
       dedicated_ratio: 0.1, max_delay_ms: 5, priority: 1, weight: 2}
  allocator: sla_dynamic      # static | rrm_policy | sla_dynamic | external
  period_slots: 1             # slots between two allocator decisions
  default_slice: null         # slice of the unmapped UEs
```

| Key | Meaning | Source |
|---|---|---|
| `name` | unique name made of `[A-Za-z0-9_-]` (it becomes the KPI key `slice_<name>_...`) | |
| `type`, `sst`, `sd` | slice/service type and S-NSSAI. `sst` defaults to the standardized value of `type`: eMBB 1, URLLC 2, MIoT (alias `mMTC`) 3, V2X 4, HMTC 5 (Rel-17, to be confirmed). An explicit `sst` must match a standardized `type`; `type: custom` needs an explicit `sst`. `sd` is the 24-bit slice differentiator in hex | TS 23.501 §5.15.2.1–§5.15.2.2, Table 5.15.2.2-1; S-NSSAI format TS 23.003 §28.4.2 (to be confirmed) |
| `ues`, `groups`, `five_qi` | UE mapping, highest precedence first: global UE indices, traffic groups of a `mix` traffic (by name or index), 5QIs. If two slices match a UE, the one listed first wins. An empty list (`ues: []`) is an explicit mapping that matches no UE: the slice stays empty | |
| `scheduler` | intra-slice scheduler: a metric scheduler that keeps the standard `allocate` pipeline (`mu_sus`, `onnx` and `sliced` are rejected). `None` = `mac.scheduler`, which must then be such a scheduler | [schedulers](schedulers.md) |
| `share` | fixed share for `static` and the initial share of `external` (unset shares split the rest equally); it must lie in `[min_ratio, max_ratio]` | |
| `min_ratio`, `max_ratio`, `dedicated_ratio` | RRM policy ratios as fractions in [0, 1], with `dedicated ≤ min ≤ max`, `Σ min ≤ 1` and `Σ dedicated ≤ 1` | TS 28.541 `RRMPolicyRatio`: `rRMPolicyMinRatio`, `rRMPolicyMaxRatio`, `rRMPolicyDedicatedRatio` (integer percentages there; section number to be confirmed) |
| `priority`, `weight` | order (higher first) and weight (between slices of equal priority) when shared PRBs are given out | |
| `thpt_per_ue_bps`, `thpt_per_slice_bps`, `max_delay_ms` | SLA targets: guaranteed DL throughput per active UE, guaranteed DL throughput of the slice per cell, RAN delay budget (HOL delay) | inspired by the TS 28.541 `SliceProfile` attributes (DL throughput per slice / per UE, latency); attribute names and sections to be confirmed |

Validation, beyond the table:

- at load time: unique names, a known `default_slice`, no UE index in two slices, UE indices ≥ 0, 5QIs in
  0–255, `Σ share ≤ 1`, and one finite share ≥ 0 per slice in the `initial` of `slice_allocator/external`;
- S-NSSAIs are unique. When several slices share an SST without an `sd`, each gets `sd` = its position in hex
  (`000001`, `000002`, ...); two slices with the same explicit `sst` and `sd` are rejected;
- at `Simulator.reset`, when the system is known: UE indices below `n_ues`, traffic group names of the `mix`
  model and group indices in range;
- at the first slot, a warning when a `groups` / `five_qi` mapping matches no UE;
- `link: ul` is rejected; with `link: both` only the downlink is sliced (warning). Slicing together with
  carrier aggregation (`carriers:`) is rejected for now.

A UE that no slice maps goes to `default_slice`. When `default_slice` is not set, it goes to the first slice
without a mapping, or else to the first slice. The mapping is evaluated every slot, so traffic groups that are
assigned at run time are honoured. A slice per cell is *active* when one of its UEs has queued data or a pending
retransmission and is not interrupted by a handover.

TS 28.541 defines three kinds of resources for an RRM policy member (attribute definitions of `RRMPolicyRatio`):

- **dedicated** resources are used only by the member, even when it does not need them;
- **prioritized** resources (`min − dedicated`) are used first by the member, and other members may use them when
  the member does not;
- **shared** resources (up to `max`) are shared with the other members.

## 3. Two-level scheduling (`scheduler/sliced`)

When the scenario has `slicing:`, the engine replaces the DL scheduler with `scheduler/sliced`. This is a small
hook in `Simulator.reset` (`vektorran.slicing.hook.wrap_scheduler`). The allocator is the engine component
`slicing.allocator`, so the engine binds, resets and observes it. The `sliced` scheduler can also be set directly
as `mac.scheduler` with the same keys as parameters; the hook then gives it the traffic group names and the random
stream.

Per slot, with the budget `(quota, cap, dedicated)` of the current decision:

0. **Non-adaptive retransmissions** (`retx_mode: non_adaptive`) are placed first on their original PRBs
   (TS 38.214 §5.1.3.1), wherever these lie; they count towards their slice.
1. **Retransmission room.** Adaptive retransmissions keep their number of PRBs. When the pending retransmissions
   of a slice in a cell need more PRBs than its quota, the slice gets the missing PRBs for this slot: first from
   the PRBs outside every quota, then from the other slices' quota above `max(dedicated, own retransmission
   need)`, then — a transient loan, HARQ processes are bounded — from their dedicated PRBs above their own need.
   The need is capped at `max(floor(max_ratio·n_rb), cap)`; a TB never spans more PRBs, so the oldest
   retransmission always fits and no HARQ process waits forever. The decided budget is not changed; the KPIs
   report the effective one.
2. **Regions.** Slice `s` owns the contiguous PRBs `[Σ_{k<s} quota_k, Σ_{k≤s} quota_k)`, in configuration order.
   The PRBs beyond `Σ quota` belong to no slice.
3. **Guaranteed phase.** Slice by slice, the adaptive retransmissions of the slice's UEs are placed first (oldest
   first, best PRBs of the region). Then the slice's scheduler places new data with its own `assign_new`,
   restricted to the region.
4. **Sharing phase.** The free PRBs form a pool. The unused dedicated PRBs of each slice are removed from it
   (`max(dedicated − used, 0)` PRBs at the top of its region). Slices take PRBs from the pool by decreasing
   `priority`. Slices of equal priority first split the pool of each cell in proportion to `weight` (integer
   water-filling capped by each slice's room `cap − used`); what they leave goes to them again in configuration
   order. Each slice takes up to `cap − used` PRBs, lowest index first: its retransmissions, then new data for
   its UEs whose buffer is not yet covered. Retransmissions still waiting then get free unreserved PRBs within
   their slice's cap.
5. `complete` (link adaptation, TS 38.214 §5.1.3) runs on the final PRB sets. Then every slice scheduler's
   `post_allocate` runs.

The allocation of a slot is computed once, for every cell, and cached. A call with `cells` (the RL core asks for
the non-agent cells, then the action for the agent cells) returns its rows of that allocation, so the budget, the
slice schedulers and their `post_allocate` run once per slot.

**Restriction.** A slice scheduler is restricted to its allowed PRBs through `MetricScheduler.rb_allowed`, a
`[C,B]` mask that `_assign_new` (and the MILP scheduler) apply to the metric (`−∞` elsewhere). The metric passes,
buffer-aware trimming and re-assignment passes therefore work unchanged inside the allowed set, whatever UEs are
eligible. FLS and the MILP scheduler also work. A custom `assign_new` that bypasses `_assign_new` must honour the
mask; as a safety net, PRBs placed outside it are cleared. The resulting `Allocation` goes through the engine's
usual `validate_allocation`.

**Properties** (tested in `tests/test_slicing.py`):

- a slice never holds more than its effective `cap` PRBs, and in the guaranteed phase at most its `quota`;
- with a hard partition (`cap = dedicated = quota`) and backlogged UEs, a slice holds exactly its `quota`;
- the PRBs a slice does not use (except its unused dedicated PRBs) are used by the other slices, up to their cap;
- one slice with every PRB reproduces its scheduler bit for bit (`test_single_slice_is_bit_exact`);
- a slice restricted to its region allocates exactly like its scheduler restricted to those PRBs
  (`test_zero_ue_slice_restriction_is_exact`).

## 4. Inter-slice allocators (kind `slice_allocator`)

```python
class SliceAllocator(Protocol):
    def budgets(self, slot: int, state: SliceState, rng: Generator) -> SliceBudget: ...
```

`SliceState` gives, per cell and slice `[C,S]`: the attached and active UEs, the queued bits (`inf` = full
buffer), the mean LA estimate of bits per PRB of the active UEs, the largest HOL delay, the EWMA of the PRB share
used and the EWMA of the served rate. It also gives the slice table. `SliceBudget` holds integer `quota`, `cap` and
`dedicated` `[C,S]` with `0 ≤ dedicated ≤ quota ≤ cap ≤ n_rb` and `Σ_s quota ≤ n_rb`; the scheduler checks this.
The budget is re-decided every `period_slots` slots. The `external` allocator also re-decides after every new
command. `rng` is the engine's own `"slicing"` stream (independent of the scheduler stream), or a fixed stream
when the scheduler is used without the engine.

Ratios become PRBs with `floor(ratio·n_rb)`, so a guarantee never exceeds its ratio. Shares become quotas with
the largest-remainder (Hamilton) method per cell. Each row then sums to `floor(min(Σ shares, 1)·n_rb)`, and every
quota is within one PRB of `share·n_rb`. Shares must be finite and ≥ 0. Share-based quotas are then projected
onto the RRM-policy bounds (`SliceAllocatorBase.feasible`): at least `floor(min_ratio·n_rb)` for active slices
(`floor(dedicated_ratio·n_rb)` for idle ones), at most `floor(max_ratio·n_rb)`, and `Σ ≤ n_rb` (the excess is
taken from the slices furthest above their lower bound).

| Allocator | quota | cap | dedicated |
|---|---|---|---|
| `static` | `share·n_rb`, projected | `quota` (`share_unused: false`, default) or `max_ratio·n_rb` | `quota` or `dedicated_ratio·n_rb` |
| `rrm_policy` | `min_ratio·n_rb` | `max_ratio·n_rb` | `dedicated_ratio·n_rb` |
| `sla_dynamic` | see below | `max_ratio·n_rb` (`share_unused`, default) or `quota` | `dedicated_ratio·n_rb` |
| `external` | `share·n_rb` from `set_shares(cell, shares)`, projected | `max_ratio·n_rb` (`share_unused`, default) or `quota` | `dedicated_ratio·n_rb` or `quota` |

The contract `slice_budget_valid` checks the invariants and the bounds: `cap ≤ floor(max_ratio·n_rb)`,
`dedicated ≥ floor(dedicated_ratio·n_rb)`, and `quota ≥ min(floor(min_ratio·n_rb), demand in PRBs)` for active
slices. `set_shares` checks the cell index and the shares when it is called.

**`sla_dynamic`** decides per cell from the state:

- `g_s` = PRBs that carry the throughput target at the estimated rate:
  `⌈(thpt_per_ue·n_active + thpt_per_slice)·T_slot / bits_per_PRB⌉`;
- `d_s` = PRBs that empty the queue (`n_rb` for full buffer);
- urgency `u_s = W_s / τ_s` for a slice with delay budget `τ_s` and largest HOL delay `W_s`;
  `boost_s = 1 + urgency_boost·clip((u_s − θ)/(1 − θ), 0, 1)`;
- `want_s = max(dedicated_s, min(max(⌈g_s·boost_s⌉, min_s), d_s, max_s))`.

If `Σ want ≤ n_rb`, each slice gets `want_s`. The rest goes to the slices with unmet demand, capped by
`min(d_s, max_s)`, in proportion to `weight_s / max(EWMA share_s, ε)`. This is integer water-filling. Otherwise
(overload), every slice keeps `min(want_s, min_s)` (at least its dedicated PRBs; `Σ min ≤ n_rb`) and the
remainder goes by decreasing priority, then urgency.

The weight-over-average rule comes from the NVS slice scheduler (Kokku et al., §9). NVS picks per slot the slice
with the largest ratio of reservation to exponentially averaged allocation, and gives that slice the whole slot.
Here the same ratio splits the PRBs left after the SLA-driven quotas. The PRB-level adaptation and the GBR/urgency
quotas are ours.

## 5. Engine integration and cost

- Config: `ScenarioConfig.slicing` (`SlicingConfig`, `SliceConfig` in `core/config.py`). It is validated like
  every component section: the allocator through `COMPONENT_FIELDS` (`slicing.allocator`), and the intra-slice
  schedulers through `_resolve`. `resolved()` omits the key when it is unused, and so do the study jobs
  (`studies.runner.make_jobs`). `mac.scheduler: sliced` together with `slicing:` is rejected.
- Engine: a few lines in `Simulator.reset`, run when `slicing:` is set or `mac.scheduler` is `sliced`. The
  engine wraps `comps["mac.scheduler"]` before `bind`/`reset` and passes the `"slicing"` random stream. No other
  engine path changes. `MetricScheduler` gains the optional `rb_allowed` mask (`None` by default: unchanged).
- Traffic groups are resolved by name from the `mix` traffic model (also inside `rlc_am`).
- KPIs: `scheduler/sliced.observe(report)` writes `report.extra["slicing"]` (`SliceSlotStats`) from the
  allocation that was actually simulated. Components observe before the metrics and the RL rewards, so both read
  it.
- Cost: on `slicing_embb_urllc` (21 cells, 24 PRB, two slices), 400 slots take about 10 % longer than the same
  scenario without slicing. Each slice runs its scheduler's `assign_new` once per phase.

## 6. RL: inter-slice allocation by an agent

| Component | Definition |
|---|---|
| `action/slice_shares` | `Box(−1, 1, (S,))` per agent cell. Shares `π = softmax(κ·a)` (`mapping: softmax`, κ = 2 by default) or `π ∝ a + 1` (`linear`); `a = 0` gives equal shares. With `a ∈ [−1, 1]` a softmax share lies between `1/(1 + (S−1)·e^{2κ})` and `1/(1 + (S−1)·e^{−2κ})` (S = 2, κ = 2: 1.8 % to 98.2 %); the RRM-policy bounds of §4 then apply. The action calls `set_shares` on `slice_allocator/external` and returns a rule decision: the agent cells are allocated by `scheduler/sliced`, so retransmissions, intra-slice scheduling and sharing follow §3. `from_allocation` gives the action whose shares match the PRBs of an allocation (for offline datasets). It needs `slicing.allocator: external` |
| `observation/slice_features` | `Box(0, 1, (S, 8))` per agent cell: active UEs / UEs of the cell, `log1p(queued bits)/log1p(1e8)`, bits per PRB / maximum, HOL / delay budget (100 ms without a budget), PRBs held in the last slot / `n_rb`, current quota / `n_rb`, 1 − SLA violated in the last slot, EWMA served rate / throughput target |
| `reward/slice_sla` | `Σ_s w_s·1[active ∧ ¬violated] / Σ_s w_s·1[active]` per cell and slot, in [0, 1] (weights ≥ 0). `mode: violation` gives the negative violated fraction. Combine it with `throughput` for efficiency |

The catalog scenario `drl_slicing` (from `slicing_embb_urllc`) lets the agent of cell 0 set the shares
(`decision_period: 5`). Its reward is `slice_sla + 0.5·throughput`. The action is continuous with two dimensions,
which suits DDPG/TD3/SAC. The other cells keep the initial shares of the external allocator. Any other action
(e.g. `scores`) on a slicing scenario is rejected by the RL core: it would write PRB owners and bypass the slice
budgets.

## 7. KPIs (`metric/slicing`, `report.extra["slicing"]`)

Per slot (`SliceSlotStats`, arrays `[C,S]`): `quota`, `cap`, `dedicated` (the effective budget of §3),
`prb` (PRBs held), `served_bits` (ACKed payload), `active`, `violated`, `hol_max_s`, and
`guarantee = clip(prb / min(quota, demand_PRB), 0, 1)` (`nan` where the slice asked for nothing). `ue_slice [U]`
gives the slice of every UE.

A (cell, slice) pair is **violated** in a slot when it is active and one of these holds: a UE with a per-UE
target has an EWMA throughput (`avg_tput_bps`) below it; the EWMA of the slice's served rate is below
`thpt_per_slice_bps`; or the largest HOL delay exceeds `max_delay_ms`. The EWMAs start near 0, so use a warm-up
(`rl.warmup_slots` or a longer run) before reading throughput SLAs. The delay check uses the HOL delay seen at
scheduling time, so a late packet counts as a violation in the slot where it waits, before it is served.

Summary per slice `<n>`: `slice_<n>_tput_mbps`, `slice_<n>_prb_util` (share of all PRBs), `slice_<n>_quota_util`,
`slice_<n>_hol_delay_ms`, `slice_<n>_sla_violation_rate` and `slice_<n>_isolation` (mean guarantee). Isolation
means that the guarantee holds whatever the other slices do: an isolation of 1 means that the slice got
`min(quota, demand)` in every active slot.

## 8. Validation

`tests/test_slicing.py`:

| Test | Checks |
|---|---|
| `test_single_slice_is_bit_exact` | one slice with share 1 gives the same allocations and results as PF / RR |
| `test_static_shares_respected_exactly` | hard partition, full buffer: `prb == quota` in every cell with UEs of the slice, every slot |
| `test_unused_prbs_redistributed_and_dedicated_kept` | an empty slice lends its prioritized PRBs; its dedicated PRBs stay idle (`rb_used = n_rb − dedicated`) |
| `test_max_ratio_cap_respected` | a slice alone never exceeds `floor(max_ratio·n_rb)` |
| `test_isolation_against_the_load_of_another_slice` | with `min_ratio = 0.5`, tenant *a* keeps ≥ 50 % of the PRBs of its cells with 2 or 8 competing UEs; without slicing its share falls by more than 25 % |
| `test_retx_larger_than_the_slice_quota_is_served`, `test_retx_never_starve_after_share_change` | a retransmission larger than the slice's new quota is served at once (adaptive: borrowed PRBs; non-adaptive: original PRBs); no retransmission stays pending after share changes |
| `test_zero_ue_slice_restriction_is_exact` | restriction to the region equals the plain scheduler restricted to those PRBs, also when every UE is eligible |
| `test_static_and_external_respect_rrm_bounds`, `test_equal_priority_pool_split_by_weight` | projection onto min/max/dedicated; spare PRBs split 3:1 for weights 3:1 |
| `test_config_rejects_*`, `test_reset_checks_ue_range_and_groups`, `test_explicit_empty_slice_and_unmatched_mapping_warning` | the validation of §2 |
| `test_period_slots_with_handover` | `period_slots: 7` with A3 handovers: decisions only every 7 slots, `prb ≤ cap`, no stale retransmission |
| `test_sla_dynamic_*`, `test_rrm_policy_*` | allocator rules (ratios, minimum ratios kept under overload, priority, GBR, urgency boost, idle slices) |
| `test_rl_*` | the action sets the (projected) quota of the agent cell; the other cells keep their shares; other actions are rejected; the slice schedulers run once per slot with agent and non-agent cells; observation in space; reward in [0, 1] |
| `test_study_jobs_with_and_without_slicing` | study jobs carry `slicing` only when it is set |
| contracts | `slice_budget_valid`, `slice_budget_deterministic` (kind `slice_allocator`), and the scheduler, metric and RL contracts of the new components |

Measured on `minimal` (21 cells, 52 PRB, full buffer, 300 slots, PF in each slice). Tenant *a* has one UE per cell
and tenant *b* the others. The positions of the UEs change with their number:

| UEs of *b* per cell | *a* / *b* without slicing (Mbit/s) | static 50/50 | `rrm_policy` (min 0.5 / 0.3) |
|---|---|---|---|
| 1 | 124.5 / 97.3 | 120.0 / 102.3 | 152.4 / 72.0 |
| 4 | 41.7 / 163.4 | 85.7 / 105.1 | 105.5 / 80.8 |
| 9 | 19.9 / 198.5 | 89.6 / 110.9 | 110.3 / 85.3 |

Without slicing, proportional fair gives tenant *a* about `1/(k+1)` of the PRBs. With slicing its throughput no
longer depends on the load of *b*. With `rrm_policy` the 20 % of PRBs outside both minimums are split between the
two equal-priority tenants by weight (1:1 here).

## 9. Open questions

- Should `report.extra["slicing"]` become a first-class `SlotReport` field (and a field of the results recorder)?
- Should the regions be chosen channel-aware (for example the best sub-bands per slice) as an allocator option?
- S-NSSAI: when several slices share an SST without `sd`, `sd` is assigned from the slice position (`000001`, ...).
  Would a hard error be preferable?

## 10. References

- 3GPP TS 23.501 V17, *System architecture for the 5G System*, §5.15 (network slicing), §5.15.2 (S-NSSAI),
  Table 5.15.2.2-1 (standardized SST values).
- 3GPP TS 23.003 V17, *Numbering, addressing and identification*, §28.4.2 (S-NSSAI format, to be confirmed).
- 3GPP TS 28.541 V17, *5G Network Resource Model (NRM)*: `RRMPolicyRatio` (`rRMPolicyMaxRatio`,
  `rRMPolicyMinRatio`, `rRMPolicyDedicatedRatio`) and the `SliceProfile` attributes (sections to be confirmed).
- R. Kokku, R. Mahindra, H. Zhang, S. Rangarajan, "NVS: A substrate for virtualizing wireless resources in
  cellular networks", *IEEE/ACM Transactions on Networking* 20(5), 2012.
- T. P. Lillicrap et al., "Continuous control with deep reinforcement learning", ICLR 2016 (DDPG).
