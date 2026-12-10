# Tutorial 6 — Mobility and handover

**Goal:** run connected-mode mobility with event-A3 handover and sweep the time-to-trigger
(TTT). The study shows the classic trade-off between ping-pong handovers and radio link
failures.

**Script:** `examples/06_mobility_handover.py`

## 1. The scenario

[`3gpp_uma_mobility`](../catalog/scenario__3gpp_uma_mobility.md) extends `3gpp_uma` with:

* **mobility/linear**: straight lines with wrap-around at the cluster edge, in three equal
  speed groups of 30 / 60 / 120 km/h (UE *u* is in group *u* mod 3);
* **spatially consistent LOS** (TR 38.901 §7.6.3.3), so that the LOS state does not flip at
  every large-scale update while UEs move. Large-scale parameters are refreshed when a UE
  has moved `simulation.ls_update_distance_m`;
* **association/max_rsrp** and **handover/a3** (TS 38.331): L3 filter (`filter_k` = 4),
  a3-Offset 3 dB, hysteresis 1 dB, TTT 160 ms, 10 ms report and 30 ms preparation delay,
  30 ms interruption, and radio link monitoring with RLF (Qout −8 dB, Qin −6 dB, T310 1 s);
* **metric/handover** with HO rate, ping-pong ratio, RLF rate, too-late / too-early /
  wrong-cell counts (MRO), time interrupted and time of stay, per speed group.

## 2. Sweep the TTT

```python
for ttt in [40, 160, 640]:
    sim = Simulator("3gpp_uma_mobility", seed=1, overrides={
        "deployment.params.n_rings": 1, "deployment.params.ue_per_cell": 5,
        "rrm.handover.params.ttt_ms": ttt})
    s = sim.run(4000).summary
    print(ttt, s["ho_rate_per_ue_per_s"], s["pingpong_ratio"], s["rlf_rate_per_ue_per_s"])
```

```bash
python examples/06_mobility_handover.py                         # TTT 40/160/640 ms, 4000 slots (2 s)
python examples/06_mobility_handover.py --ttt 0,80,320,1280 --a3-offset 2 --slots 10000
vektor sweep --scenario 3gpp_uma_mobility --grid rrm.handover.params.ttt_ms=40,160,640 \
    --set deployment.params.n_rings=1 --slots 4000 --seeds 3
```

Output (7 sites, 105 UEs, 2 s of simulated time, seed 1):

| TTT [ms] | HO /UE/s | ping-pong ratio | RLF /UE/s | interrupted fraction | HO /UE/s at 30 km/h | HO /UE/s at 120 km/h | mean UE tput [Mbit/s] |
|---|---|---|---|---|---|---|---|
| 40 | 0.167 | 0.114 | 0.000 | 0.009 | 0.071 | 0.214 | 5.287 |
| 160 | 0.133 | 0.071 | 0.000 | 0.008 | 0.071 | 0.171 | 5.251 |
| 640 | 0.090 | 0.000 | 0.005 | 0.004 | 0.057 | 0.157 | 5.229 |

As expected, a longer TTT gives fewer handovers and removes the ping-pongs. At 640 ms the
first radio link failures appear, because fast UEs hand over too late. Handover rates grow
with speed.

!!! warning "Statistics"
    2 s with 105 UEs is only about 30 handovers in total. That is enough for a tutorial, but
    not for a paper. For MRO studies use `--slots 20000` or more, several seeds
    (`vektor sweep --seeds`), and the full 19-site layout. Mobility runs at about 16
    slots/s on the 57-cell layout ([benchmarks](../benchmarks.md)).

## 3. Your own trajectories

Replace `linear` with any mobility component (`random_walk`, `random_direction`,
`gauss_markov`), or replay a trace:

```yaml
mobility:
  name: trajectory
  params: {path: my_trace.csv}     # columns t_s, ue, x_m, y_m[, z_m]; linear interpolation
```
