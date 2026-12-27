# Tutorial 17 — O-RAN-style xApps on a near-RT RIC

This tutorial puts a near-RT RIC on top of the simulator. You will run a built-in xApp from YAML, write your own
xApp in a few lines, check the timing of its controls, and turn a DRL agent into an xApp with a Gymnasium
wrapper. The model is described in the [O-RAN spec](../specs/oran.md). It is **E2-inspired**: it reproduces the
observe–decide–act loop of an xApp, not the O-RAN protocols.

Time: about 1.5 min for `rule_xapp.py` (3 runs of 2000 slots) and 1 min for `drl_xapp.py`.

## 1. The loop

```
 simulator (E2 node)                    near-RT RIC (in-process)
 ───────────────────                    ────────────────────────
 slots kP … (k+1)P−1  ── KPM report ──►  xApp.on_indication(report)
                                         xApp.control() → [RcControl, ...]
 slot (k+1)P + d      ◄── RC control ──  validated, queued d slots
```

Every `P` slots the RIC hands each xApp a report with measurements per cell, per slice and per UE (PRB usage,
throughput, buffer, HOL delay, CQI, SINR, BLER, active UEs). The xApp answers with controls: slice PRB shares,
slice weights, scheduler parameters, per-UE weights or handover offsets. A control acts `d` slots after the slot
that follows the report (`control_delay_slots`).

## 2. A built-in xApp from YAML

The catalog scenario `oran_slicing` extends `drl_slicing`. That scenario has two slices: eMBB (FTP3 overload)
and URLLC (200-byte packets every 2 ms, 5 ms delay budget). Their shares are set by the `external` allocator.
`oran_slicing` adds one section:

```yaml
oran:
  control_delay_slots: 2
  xapps:
    - name: slice_delay_balancer
      params: {period_ms: 20.0, step: 0.05, target: 0.8}
```

Every 20 ms (40 slots at 30 kHz SCS), `slice_delay_balancer` reads the slice report. In each cell it moves 5 % of
the PRB share towards a slice whose maximum HOL delay is above 80 % of its budget. Run it like any scenario:

```bash
vektor run oran_slicing --slots 2000
```

Without an `oran:` section nothing changes. `Simulator.ric` is `None` and `vektorran.oran` is not even imported.

## 3. Your own xApp

An xApp is a subclass of `XApp`. `start` receives the static description of the node (`E2NodeInfo`: cells, slices,
delay budgets, supported controls), `on_report` receives each `KpmReport`, and `control` returns the controls.
This one is in `examples/17_oran/rule_xapp.py`:

```python
from vektorran.oran import NearRtRic, SliceQuotaControl, XApp

class UrllcGuard(XApp):
    def start(self, node):
        subs = super().start(node)                  # one subscription from period_ms / levels
        self.u = node.slice_names.index("urllc")
        self.budget = node.slice_delay_budget_s[self.u]
        self.share = np.full(node.n_cells, 0.5)
        return subs

    def on_report(self, report):
        hol = report.mean("slice")["hol_delay_max_s"][:, self.u]   # [C]
        self.share = np.clip(self.share + np.where(hol > 0.5 * self.budget, 0.1, -0.05), 0.2, 0.7)

    def control(self):
        return [SliceQuotaControl((1.0 - s, s), cell=c) for c, s in enumerate(self.share)]

sim = Simulator("drl_slicing", seed=1)
ric = NearRtRic.attach(sim, [UrllcGuard({"period_ms": 20.0})], control_delay_slots=2)
sim.run(2000)
```

`report.slice["hol_delay_max_s"]` has shape `[G, C, S]`, one row per granularity period. `report.mean("slice")`
averages the rows. The controls are checked against the node before they are queued. A wrong number of shares, a
negative share or an unknown cell raises `ControlError` (or is logged in `ric.rejected` with
`on_invalid="drop"`).

## 4. Results

```bash
python examples/17_oran/rule_xapp.py
```

| run | URLLC SLA violation | URLLC HOL [ms] | eMBB [Mbit/s] | controls applied |
|---|---|---|---|---|
| baseline (equal shares) | 0.184 | 12.15 | 268.0 | 0 |
| custom xApp (UrllcGuard, 20 ms) | 0.212 | 14.07 | 269.1 | 1029 |
| built-in xApp (oran_slicing YAML) | 0.194 | 14.39 | 266.8 | 114 |

(21 cells, 84 UEs, 2000 slots = 1 s, seed 1.)

Neither xApp improves URLLC here, and that is the point of testing an xApp in simulation first. To see where the
delay comes from, the script also attaches a passive xApp, `UeAudit`, that reads the per-UE KPM report every
20 ms and sends no controls (the table above does not change). For the baseline it prints:

```
URLLC UEs: 21, median wideband SINR 2.5 dB; over budget in some window:
| UE | windows over budget | mean HOL [ms] | SINR [dB] | BLER |
|---|---|---|---|---|
| 74 | 0.96 | 77.60 | -9.4 | 0.408 |
| 6 | 0.44 | 23.06 | -9.9 | 0.510 |
| 37 | 0.14 | 2.38 | -2.7 | 0.134 |
| 7 | 0.10 | 1.84 | 0.6 | 0.107 |
| 55 | 0.08 | 1.66 | 0.1 | 0.113 |
```

Two of the 21 URLLC UEs, both near −10 dB wideband SINR and with a BLER of 0.4–0.5, exceed the 5 ms budget in
most windows; the others do so in at most 14 % of them. With `UrllcGuard` the same two UEs stay on top (UE 74:
0.96 of the windows, UE 6: 0.62), so a larger URLLC share does not reach them. Our hypothesis, which these numbers
support but do not prove, is that their link, not the slice share, is the bottleneck: at that BLER most of their
transport blocks need HARQ retransmissions. Why the xApps make the slice slightly worse is not measured here. One
possible reason is that frequent share changes (1029 controls for `UrllcGuard`) change which PRBs each slice gets;
testing it would need a run with the shares fixed at the xApp's mean values. An xApp for this case would rather
act on those two UEs, for example with per-UE weights (`UeWeightControl`) or handover offsets
(`HandoverOffsetControl`). With `--quick` (3 cells, 400 slots) the script runs in about 15 s.

## 5. Timing and logs

Every applied control is logged:

```python
>>> ric.applied[0]
ControlRecord(report_slot=39, apply_slot=42, xapp='0:UrllcGuard', control=SliceQuotaControl(shares=(0.55, 0.45), cell=0), reason='')
```

The report covers slots 0–39. The control is queued on `Simulator.events` and applied at the start of slot
`39 + 1 + 2 = 42`, before that slot's scheduling decision. Periods must lie within 10 ms to 1 s
(`near_rt_bounds`); `period_slots` sets the period in slots directly. The RIC draws no random numbers, and each
xApp gets its own stream `self.rng`, so a run is reproducible with the seed.

To use your xApp from YAML, register it:

```python
from vektorran.core.registry import register

@register("xapp", "urllc_guard", summary="Raise the URLLC share where its HOL delay is high.")
class UrllcGuard(XApp): ...
```

Then list it under `oran.xapps` (and in `plugins:` if it lives in your own module). Registered xApps are checked by
the `xapp` contracts (`vektor test xapp urllc_guard --plugin my_xapps.py`).

## 6. A DRL agent as an xApp

`vektorran.oran.env.XAppEnv` is a Gymnasium environment in which one step is one control period:

```python
from vektorran.oran.env import XAppEnv

env = XAppEnv("drl_slicing", cell=0, period_ms=20, control_delay_slots=2, episode_reports=20)
obs, _ = env.reset(seed=1)              # obs: Box(0, 1, (S·7,)) from the KPM report of cell 0
obs, r, term, trunc, info = env.step(env.action_space.sample())   # action: slice shares softmax(2a)
```

The default reward has three terms: the fraction of active slices that met their delay budget, minus how far the
budgets were overshot (`max(0, hol_max / budget − 1)`, averaged over the slices with a budget, so that a near miss
and a 10× miss differ), plus 0.5 × the share of the cell's demand that was served (bits delivered over bits
delivered plus bits still queued). Pass `reward_fn=` to use your own. `examples/17_oran/drl_xapp.py` is a skeleton: it compares fixed policies
and, with `--train`, trains a Stable-Baselines3 DDPG agent:

```bash
python examples/17_oran/drl_xapp.py                    # 3 cells, 3 episodes of 20 periods per policy
python examples/17_oran/drl_xapp.py --train --train-steps 2000
```

| policy | mean episode return | periods |
|---|---|---|
| random | 19.633 | 20 |
| equal shares | 20.953 | 20 |
| URLLC first | 18.584 | 20 |

Fixed URLLC-first shares score below equal shares on these seeds: their URLLC delay budget is overshot more often
(the delay term), as with `UrllcGuard` in section 4. Episode `k` after `reset(seed=b)` uses the simulator
seed `SeedSequence([b, k])`, so the episodes of different base seeds never repeat each other.

Replace `policy` with your agent. Keep in mind that one step costs `P` simulated slots: with `P = 40`, a training
of 10⁴ steps simulates 4·10⁵ slots.

## 7. Several xApps: one E2 node per gNB, and conflicts

By default the RAN is one E2 node. With `node_scope: per_gnb` each gNB (site) is a node, and the parameter `nodes`
of an xApp picks the gNBs it watches and controls. Here two balancers share gNB 2 (cells 6–8):

```yaml
extends: oran_slicing
oran:
  node_scope: per_gnb
  conflict: reject           # last_wins (default) | reject | priority
  xapps:
    - name: slice_delay_balancer
      params: {period_ms: 20, nodes: [0, 1, 2]}
    - name: slice_delay_balancer
      params: {period_ms: 20, nodes: [2, 3, 4, 5, 6]}
```

Each balancer only sees its own cells: the other rows of its reports are NaN, and a UE counts for the node of its
serving cell, so it moves to another node after a handover. A control aimed at a cell of another node is rejected.
On gNB 2 both balancers set the same quota. Over 2000 slots, the second one runs into the first one's claim 32
times, and with `reject` those 32 controls are dropped:

```python
>>> sim.ric.conflicts[0]
ConflictRecord(report_slot=39, apply_slot=42, xapp='1:slice_delay_balancer', holders=('0:slice_delay_balancer',),
               targets=('slice_quota/cell7',), control=SliceQuotaControl(shares=(0.45, 0.55), cell=7),
               resolution='rejected', policy='reject', n_targets=1)
```

With `last_wins` the same overlap gives 51 conflicts, all applied (the second balancer always overrides the first
one). With `priority`, the xApp with the higher `priority` parameter wins (with the default `priority: 0`
everywhere it acts like `reject`). A claim lapses when its xApp has not sent that control again within its report
period (`oran.claim_ttl_slots` changes this). `sim.ric.log()` returns the counts and
the rows as plain data. The MCP tools `list_xapps`, `describe_e2_nodes` and `run_oran` do the same from an LLM
client. In the GUI, the Run tab has a card "O-RAN near-RT RIC (xApps)" that runs xApps and shows the RIC log after
the run ([spec §12](../specs/oran.md#12-mcp-tools-and-gui)).

## 8. Where to go next

- The [O-RAN spec](../specs/oran.md) lists every measurement, every control and its validation, and the
  limitations: no E2 transport or jitter, a single scheduler shared by the per-gNB nodes, and conflict handling by
  target only.
- [Tutorial 16](16-slicing.md) explains the slices, the allocators and the RRM-policy ratios that
  `SliceQuotaControl` acts on.
- [Tutorial 10](10-drl-from-scratch.md) shows how to build a per-slot DRL scheduler. An xApp works on a slower
  time scale and can sit on top of it.
