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
| `name` | unique name | |
| `type`, `sst`, `sd` | slice/service type and S-NSSAI. `sst` defaults to the standardized value of `type`: eMBB 1, URLLC 2, mMTC (MIoT) 3, V2X 4. `sd` is the 24-bit slice differentiator in hex | TS 23.501 §5.15.2.1–§5.15.2.2, Table 5.15.2.2-1; S-NSSAI format TS 23.003 §28.4.2 (to be confirmed) |
| `ues`, `groups`, `five_qi` | UE mapping, highest precedence first: global UE indices, traffic groups of a `mix` traffic (by name or index), 5QIs. If two slices match a UE, the one listed first wins | |
| `scheduler` | intra-slice scheduler (any metric scheduler). `None` = `mac.scheduler` | [schedulers](schedulers.md) |
| `share` | fixed share for `static` (unset shares split the rest equally) | |
| `min_ratio`, `max_ratio`, `dedicated_ratio` | RRM policy ratios as fractions in [0, 1], with `dedicated ≤ min ≤ max`, `Σ min ≤ 1` and `Σ dedicated ≤ 1` | TS 28.541 `RRMPolicyRatio`: `rRMPolicyMinRatio`, `rRMPolicyMaxRatio`, `rRMPolicyDedicatedRatio` (integer percentages there; section number to be confirmed) |
| `priority`, `weight` | order and weight when shared PRBs are given out | |
| `thpt_per_ue_bps`, `thpt_per_slice_bps`, `max_delay_ms` | SLA targets: guaranteed DL throughput per active UE, guaranteed DL throughput of the slice per cell, RAN delay budget (HOL delay) | inspired by the TS 28.541 `SliceProfile` attributes (DL throughput per slice / per UE, latency); attribute names and sections to be confirmed |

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
as `mac.scheduler` with the same keys as parameters. That form is used in tests and in standalone use.

Per slot and cell, with the budget `(quota, cap, dedicated)` of the current decision:

1. **Regions.** Slice `s` owns the contiguous PRBs `[Σ_{k<s} quota_k, Σ_{k≤s} quota_k)`, in configuration order.
   The PRBs beyond `Σ quota` belong to no slice.
2. **Guaranteed phase.** Slice by slice, the pending HARQ retransmissions of the slice's UEs are placed first,
   inside its region. Adaptive retransmissions take the best free PRBs of the region. A non-adaptive one is placed
   only if its original PRBs lie in the allowed set. Then the slice's scheduler places new data with its own
   `assign_new`, restricted to the region.
3. **Sharing phase.** The free PRBs form a pool. The unused dedicated PRBs of each slice are removed from it
   (`max(dedicated − used, 0)` PRBs at the top of its region). Slices take PRBs from the pool by decreasing
   `priority`, in configuration order on ties. Each slice takes up to `cap − used` PRBs, lowest index first. Its
   retransmissions come first, then new data for the UEs whose buffer is not yet covered.
4. `complete` (link adaptation, TS 38.214 §5.1.3) runs on the final PRB sets. Then every slice scheduler's
   `post_allocate` runs.

The scheduler of a slice sees the PRBs it may not use as owned by a UE that it cannot schedule. Its metric passes,
buffer-aware trimming and re-assignment passes therefore work unchanged inside the allowed set. FLS and the MILP
scheduler also work, because their `assign_new` only fills free entries. Schedulers that override `allocate`
(`mu_sus`, `onnx`) are rejected. The resulting `Allocation` goes through the engine's usual
`validate_allocation`.

**Properties** (tested in `tests/test_slicing.py`):

- a slice never holds more than `cap` PRBs, and in the guaranteed phase at most `quota`;
- with a hard partition (`cap = dedicated = quota`) and backlogged UEs, a slice holds exactly its `quota`;
- the PRBs a slice does not use (except its unused dedicated PRBs) are used by the other slices, up to their cap;
- one slice with every PRB reproduces its scheduler bit for bit (`test_single_slice_is_bit_exact`).

**Retransmissions** count towards the slice budget. A retransmission that does not fit waits for a later slot,
as HARQ allows. This keeps the guarantee of the other slices exact.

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
command.

Ratios become PRBs with `floor(ratio·n_rb)`, so a guarantee never exceeds its ratio. Shares become quotas with
the largest-remainder (Hamilton) method per cell. Each row then sums to `floor(min(Σ shares, 1)·n_rb)`, and every
quota is within one PRB of `share·n_rb`.

| Allocator | quota | cap | dedicated |
|---|---|---|---|
| `static` | `share·n_rb` | `quota` (`share_unused: false`, default) or `max_ratio·n_rb` | `quota` or 0 |
| `rrm_policy` | `min_ratio·n_rb` | `max(max_ratio·n_rb, quota)` | `dedicated_ratio·n_rb` |
| `sla_dynamic` | see below | `max_ratio·n_rb` (`share_unused`, default) or `quota` | `dedicated_ratio·n_rb` |
| `external` | `share·n_rb` from `set_shares(cell, shares)` | `max_ratio·n_rb` (`share_unused`, default) or `quota` | 0 or `quota` |

**`sla_dynamic`** decides per cell from the state:

- `g_s` = PRBs that carry the throughput target at the estimated rate:
  `⌈(thpt_per_ue·n_active + thpt_per_slice)·T_slot / bits_per_PRB⌉`;
- `d_s` = PRBs that empty the queue (`n_rb` for full buffer);
- urgency `u_s = W_s / τ_s` for a slice with delay budget `τ_s` and largest HOL delay `W_s`;
  `boost_s = 1 + urgency_boost·clip((u_s − θ)/(1 − θ), 0, 1)`;
- `want_s = max(dedicated_s, min(max(⌈g_s·boost_s⌉, min_s), d_s, max_s))`.

If `Σ want ≤ n_rb`, each slice gets `want_s`. The rest goes to the slices with unmet demand, capped by
`min(d_s, max_s)`, in proportion to `weight_s / max(EWMA share_s, ε)`. This is integer water-filling. Otherwise
(overload), every slice keeps its dedicated PRBs and the remainder goes by decreasing priority, then urgency.

The weight-over-average rule comes from the NVS slice scheduler (Kokku et al., §9). NVS picks per slot the slice
with the largest ratio of reservation to exponentially averaged allocation, and gives that slice the whole slot.
Here the same ratio splits the PRBs left after the SLA-driven quotas. The PRB-level adaptation and the GBR/urgency
quotas are ours.

## 5. Engine integration and cost

- Config: `ScenarioConfig.slicing` (`SlicingConfig`, `SliceConfig` in `core/config.py`). It is validated like
  every component section: the allocator through `COMPONENT_FIELDS` (`slicing.allocator`), and the intra-slice
  schedulers through `_resolve`. `resolved()` omits the key when it is unused. `link: ul` and
  `mac.scheduler: sliced` together with `slicing:` are rejected.
- Engine: a few lines in `Simulator.reset`. The engine wraps `comps["mac.scheduler"]` before `bind`/`reset`. No
  other engine path changes.
- Traffic groups are resolved by name from the `mix` traffic model (also inside `rlc_am`).
- KPIs: `scheduler/sliced.observe(report)` writes `report.extra["slicing"]` (`SliceSlotStats`) from the
  allocation that was actually simulated. Components observe before the metrics and the RL rewards, so both read
  it.
- Cost: on `slicing_embb_urllc` (21 cells, 24 PRB, two slices), 400 slots take about 9 % longer than the same
  scenario without slicing. Each slice runs its scheduler's `assign_new` once per phase.

## 6. RL: inter-slice allocation by an agent

| Component | Definition |
|---|---|
| `action/slice_shares` | `Box(−1, 1, (S,))` per agent cell. Shares `π = softmax(κ·a)` (`mapping: softmax`, κ = 2 by default) or `π ∝ a + 1` (`linear`); `a = 0` gives equal shares. The action calls `set_shares` on `slice_allocator/external` and returns a rule decision: the agent cells are then allocated by `scheduler/sliced` (`allocate(ctx, cells=agent_cells)`), so retransmissions, intra-slice scheduling and sharing follow §3. `from_allocation` gives the action whose shares match the PRBs of an allocation (for offline datasets). It needs `slicing.allocator: external` |
| `observation/slice_features` | `Box(0, 1, (S, 8))` per agent cell: active UEs / UEs of the cell, `log1p(queued bits)/log1p(1e8)`, bits per PRB / maximum, HOL / delay budget (100 ms without a budget), PRBs held in the last slot / `n_rb`, current quota / `n_rb`, 1 − SLA violated in the last slot, EWMA served rate / throughput target |
| `reward/slice_sla` | `Σ_s w_s·1[active ∧ ¬violated] / Σ_s w_s·1[active]` per cell and slot, in [0, 1]. `mode: violation` gives the negative violated fraction. Combine it with `throughput` for efficiency |

The catalog scenario `drl_slicing` (from `slicing_embb_urllc`) lets the agent of cell 0 set the shares
(`decision_period: 5`). Its reward is `slice_sla + 0.5·throughput`. The action is continuous with two dimensions,
which suits DDPG/TD3/SAC. The other cells keep the initial shares of the external allocator. A scheduling action
such as `scores` on a slicing scenario bypasses the slice budgets on the agent cells (it is materialized by the
metric pipeline); use `slice_shares` for slicing.

## 7. KPIs (`metric/slicing`, `report.extra["slicing"]`)

Per slot (`SliceSlotStats`, arrays `[C,S]`): `quota`, `cap`, `dedicated`, `prb` (PRBs held), `served_bits`
(ACKed payload), `active`, `violated`, `hol_max_s`, and `guarantee = clip(prb / min(quota, demand_PRB), 0, 1)`
(`nan` where the slice asked for nothing). `ue_slice [U]` gives the slice of every UE.

A (cell, slice) pair is **violated** in a slot when it is active and one of these holds: a UE with a per-UE
target has an EWMA throughput (`avg_tput_bps`) below it; the EWMA of the slice's served rate is below
`thpt_per_slice_bps`; or the largest HOL delay exceeds `max_delay_ms`. The EWMAs start near 0, so use a warm-up
(`rl.warmup_slots` or a longer run) before reading throughput SLAs.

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
| `test_sla_dynamic_*`, `test_rrm_policy_*` | allocator rules (ratios, priority under overload, GBR, urgency boost, idle slices) |
| `test_rl_*` | the action sets the quota of the agent cell exactly; the other cells keep their shares; observation in space; reward in [0, 1] |
| contracts | `slice_budget_valid`, `slice_budget_deterministic` (kind `slice_allocator`), and the scheduler, metric and RL contracts of the new components |

Measured on `minimal` (21 cells, 52 PRB, full buffer, 300 slots, PF in each slice). Tenant *a* has one UE per cell
and tenant *b* the others. The positions of the UEs change with their number:

| UEs of *b* per cell | *a* / *b* without slicing (Mbit/s) | static 50/50 | `rrm_policy` (min 0.5 / 0.3) |
|---|---|---|---|
| 1 | 124.5 / 97.3 | 120.0 / 102.3 | 174.3 / 54.0 |
| 4 | 41.7 / 163.4 | 85.7 / 105.1 | 122.0 / 60.6 |
| 9 | 19.9 / 198.5 | 89.6 / 110.9 | 127.5 / 64.0 |

Without slicing, proportional fair gives tenant *a* about `1/(k+1)` of the PRBs. With slicing its throughput no
longer depends on the load of *b*. With `rrm_policy` the 20 % of PRBs outside both minimums are shared: by
priority, and in configuration order on ties, so *a* takes them first.

## 9. References

- 3GPP TS 23.501 V17, *System architecture for the 5G System*, §5.15 (network slicing), §5.15.2 (S-NSSAI),
  Table 5.15.2.2-1 (standardized SST values).
- 3GPP TS 23.003 V17, *Numbering, addressing and identification*, §28.4.2 (S-NSSAI format, to be confirmed).
- 3GPP TS 28.541 V17, *5G Network Resource Model (NRM)*: `RRMPolicyRatio` (`rRMPolicyMaxRatio`,
  `rRMPolicyMinRatio`, `rRMPolicyDedicatedRatio`) and the `SliceProfile` attributes (sections to be confirmed).
- R. Kokku, R. Mahindra, H. Zhang, S. Rangarajan, "NVS: A substrate for virtualizing wireless resources in
  cellular networks", *IEEE/ACM Transactions on Networking* 20(5), 2012.
- T. P. Lillicrap et al., "Continuous control with deep reinforcement learning", ICLR 2016 (DDPG).
