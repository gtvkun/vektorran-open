# Tutorial 16 — RAN slicing

This tutorial splits the PRBs of every cell between network slices. It compares the inter-slice allocators,
measures isolation, and lets an RL agent choose the slice shares. The model is described in the
[slicing spec](../specs/slicing.md).

Time: about 3 min (4 runs of 600 slots + 9 runs of 300 slots).

## 1. A slicing scenario

`slicing_embb_urllc` extends `drl_small` (21 cells, 84 UEs, 24 PRB). Three quarters of the UEs run FTP3 eMBB
traffic that overloads the cells. The other quarter runs a URLLC-like CBR flow: 200 B every 2 ms, 5QI 85, 5 ms
packet delay budget. Each traffic group has its own slice:

```yaml
slicing:
  slices:
    - name: embb
      type: eMBB              # SST 1 (TS 23.501 Table 5.15.2.2-1)
      groups: [embb]          # traffic group of the mix model
      min_ratio: 0.3          # TS 28.541 rRMPolicyMinRatio, as a fraction
      max_ratio: 1.0
      thpt_per_ue_bps: 2.0e6
    - name: urllc
      type: URLLC             # SST 2
      groups: [urllc]
      scheduler: mlwdf        # each slice has its own scheduler
      min_ratio: 0.3
      max_ratio: 0.7
      dedicated_ratio: 0.1    # never lent to eMBB
      max_delay_ms: 5
      priority: 1
      weight: 2
  allocator: sla_dynamic
```

```bash
vektor run slicing_embb_urllc --slots 600
vektor run slicing_embb_urllc --slots 600 --set slicing.allocator=rrm_policy
vektor run slicing_embb_urllc --slots 600 --set slicing=null      # same network, no slicing
```

The summary gets one block of keys per slice: `slice_<name>_tput_mbps`, `_prb_util`, `_quota_util`,
`_hol_delay_ms`, `_sla_violation_rate` and `_isolation`.

## 2. Compare the allocators

```python
from vektorran.core.engine import Simulator

base = Simulator("slicing_embb_urllc", overrides={"simulation.n_slots": 1}).config.slicing
static = [s.model_dump(mode="json", exclude_none=True) for s in base.slices]
static[0]["share"], static[1]["share"] = 0.7, 0.3
cases = {"no slicing": {"slicing": None},
         "static 70/30": {"slicing.allocator": "static", "slicing.slices": static},
         "rrm_policy": {"slicing.allocator": "rrm_policy"},
         "sla_dynamic": {}}
for name, ov in cases.items():
    sim = Simulator("slicing_embb_urllc", seed=1, overrides={**ov, "simulation.n_slots": 600})
    sim.run(600)
    s, g = sim.summary(), sim.traffic.summary_by_group()
    print(name, round(s["sum_tput_mbps"], 1), g["urllc"]["delay_p95_s"], g["urllc"]["pdb_violation_ratio"],
          s.get("slice_urllc_isolation"))
```

| case | sum throughput [Mbit/s] | URLLC delay mean / p95 [ms] | URLLC PDB violations | eMBB / URLLC PRB share | URLLC isolation |
|---|---:|---|---:|---|---:|
| no slicing | 244.2 | 1.55 / 6.00 | 15.1 % | — | — |
| `static` 70/30 | 203.6 | 1.80 / 5.50 | 14.5 % | 0.48 / 0.10 | 0.88 |
| `rrm_policy` | 221.4 | 1.71 / 5.00 | 12.6 % | 0.54 / 0.17 | 0.88 |
| `sla_dynamic` | 224.6 | 1.96 / 5.50 | 14.2 % | 0.55 / 0.16 | 0.89 |

The hard 70/30 split wastes the URLLC PRBs that the URLLC slice does not need: it uses 10 % of the PRBs out of 30 %,
and the sum throughput drops by 17 %. `rrm_policy` and `sla_dynamic` lend those PRBs to eMBB and keep only the
dedicated 10 % idle. In this scenario most URLLC delay violations come from HARQ retransmissions and CSI errors,
not from a lack of PRBs. Slicing therefore changes the PDB violations only a little, while it changes the PRB
split a lot. The isolation below 1 for URLLC comes from retransmissions that wait for the next slot (§3 of the
spec).

## 3. Isolation

Isolation means that a slice keeps its guarantee whatever the other slices do. In `minimal` (21 cells, 52 PRB,
full buffer), tenant *a* has one UE per cell and tenant *b* adds more and more UEs:

```python
import numpy as np
from vektorran.core.engine import Simulator

for k in (1, 4, 9):
    ov = {"simulation.n_slots": 300, "deployment.params.ue_per_cell": k + 1}
    probe = Simulator("minimal", overrides=ov)
    serv = probe.ues.serving_cell
    a = sorted(int(np.flatnonzero(serv == c)[0]) for c in range(probe.info.n_cells) if (serv == c).any())
    for name, extra in {
        "plain": {},
        "static": {"slicing": {"slices": [{"name": "a", "ues": a, "share": 0.5}, {"name": "b", "share": 0.5}]}},
        "rrm": {"slicing": {"slices": [{"name": "a", "ues": a, "min_ratio": 0.5}, {"name": "b", "min_ratio": 0.3}],
                            "allocator": "rrm_policy"}},
    }.items():
        sim = Simulator("minimal", overrides={**ov, **extra})
        bits = np.zeros(sim.info.n_ues)
        sim.add_observer(lambda r: bits.__iadd__(r.ue["served_bits"]))
        sim.run(300)
        is_a = np.isin(np.arange(sim.info.n_ues), a)
        dur = 300 * sim.info.slot_duration_s
        print(k, name, bits[is_a].sum() / dur / 1e6, bits[~is_a].sum() / dur / 1e6)
```

| UEs of *b* per cell | *a* / *b* without slicing [Mbit/s] | static 50/50 | `rrm_policy` (min 0.5 / 0.3) |
|---|---|---|---|
| 1 | 124.5 / 97.3 | 120.0 / 102.3 | 152.4 / 72.0 |
| 4 | 41.7 / 163.4 | 85.7 / 105.1 | 105.5 / 80.8 |
| 9 | 19.9 / 198.5 | 89.6 / 110.9 | 110.3 / 85.3 |

Without slicing, proportional fair gives tenant *a* about `1/(k+1)` of the PRBs, so *a* loses 84 % of its
throughput when *b* grows from 1 to 9 UEs per cell. With slicing, *a* keeps its PRBs. The small changes come from
the UE positions, which differ between the runs. With `rrm_policy`, the 20 % of PRBs outside both minimums are split
between the two tenants by `weight` (1:1 here), because they have the same priority. Set `priority` or `weight` to
change that.

## 4. An agent chooses the shares

`drl_slicing` uses `slicing.allocator: external`. The agent of cell 0 outputs one value per slice in [−1, 1]
(`action/slice_shares`), and the shares are `softmax(2·a)`. It observes an `[S, 8]` matrix per slice
(`observation/slice_features`). Its reward is `slice_sla + 0.5·throughput`: `slice_sla` is the weighted fraction
of active slices that meet their SLA. The action is continuous, which suits DDPG, TD3 or SAC.

```python
import numpy as np
from vektorran.rl.core import SchedulingCore

core = SchedulingCore("drl_slicing", warmup_slots=50, episode_slots=200)
obs, _ = core.reset(seed=0)
for t in range(40):
    a = np.array([0.5, -0.5], dtype=np.float32)             # softmax([1, -1]): 88 % eMBB, 12 % URLLC
    obs, rew, done, info = core.step([a])
print(core.sim.scheduler.budget.quota[0], info["reward_terms"])   # [21 3] of the 24 PRB (URLLC idle: min_ratio applies only to active slices)
```

The reward terms are summed over the `decision_period` of 5 slots, so `slice_sla` lies in [0, 5] here.

With the Gymnasium environment (`pip install -e ".[rl]"`), you can train any agent from
[tutorial 8](08-rl.md) on it:

```bash
vektor rl train --scenario drl_slicing --algo ddpg --steps 5000 --out runs/ddpg-slicing
```

One step is 5 slots of the 21-cell network: about 3 steps/s, so 5000 steps take about 30 min.

`SliceSharesAction.from_allocation` turns the PRBs of an allocation into the matching action. You can use it to
record datasets from a heuristic allocator for offline RL or behaviour cloning ([tutorial 8](08-rl.md)).

## 5. Your own allocator

An allocator is a component of kind `slice_allocator` with one method:

```python
import numpy as np
from vektorran.core.registry import register
from vektorran.slicing.allocators import SliceAllocatorBase
from vektorran.slicing.model import SliceBudget, quota_from_shares


@register("slice_allocator", "queue_share", status="experimental",
          summary="Shares in proportion to the queued bits of each slice.")
class QueueShare(SliceAllocatorBase):
    def budgets(self, slot, state, rng):
        q = np.minimum(state.demand_bits, 1e9) + 1.0
        quota = quota_from_shares(q / q.sum(axis=1, keepdims=True), state.n_rb)
        quota = self.feasible(state, quota)   # min / max / dedicated ratios
        return SliceBudget(quota=quota, cap=self._caps(state, quota), dedicated=self._dedicated(state, quota))
```

Then `vektor test slice_allocator queue_share` runs the contracts `slice_budget_valid` and
`slice_budget_deterministic`, and `--set slicing.allocator=queue_share` uses it in any slicing scenario.
