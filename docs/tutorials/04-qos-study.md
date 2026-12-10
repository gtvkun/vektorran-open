# Tutorial 4 — QoS study: traffic mix and delay CDF

**Goal:** simulate a mix of VoIP, video and FTP traffic with 5QI-based QoS. Compare
delay-aware and channel-aware schedulers per traffic group (goodput, delay percentiles,
PDB violations, loss), and plot the packet-delay CDF.

**Files:** `examples/04_qos/qos_loaded.yaml`, `examples/04_qos/qos_study.py`

## 1. The traffic model

The catalog scenario [`qos_mix`](../catalog/scenario__qos_mix.md) extends `3gpp_uma` with a
`mix` traffic model. UEs are split into groups, and each group has its own model and 5QI
(TS 23.501 Table 5.7.4-1):

| group | model | 5QI | PDB | notes |
|---|---|---|---|---|
| voip (40 %) | `voip`: 40 B every 20 ms in talk, SID in silence | 1 | 100 ms | GBR, RLC UM |
| video (30 %) | `video_ngmn`: 8 Pareto slices per 100 ms frame | 2 | 150 ms | GBR 1 Mbit/s, RLC UM |
| ftp (30 %) | `ftp3`: 0.5 MB files, Poisson arrivals | 9 | 300 ms | non-GBR, **RLC AM** (ARQ) |

The `rlc_am` wrapper retransmits HARQ-failed FTP data (TS 38.322). VoIP and video run over
UM, so a HARQ failure is a lost packet. Every packet is tracked from arrival to delivery,
which gives exact delay statistics.

`qos_mix` is lightly loaded, so every scheduler meets the budgets. `qos_loaded.yaml` makes
the network work harder:

```yaml
extends: qos_mix
name: qos_loaded
carrier: {bandwidth_mhz: 10}
deployment:
  params: {n_rings: 1, ue_per_cell: 20}
traffic:
  params:
    inner:
      params:
        # lists are replaced, not merged: repeat all groups
        groups:
          - {name: voip, model: voip, fraction: 0.4, five_qi: 1}
          - {name: video, model: video_ngmn, fraction: 0.3, five_qi: 2, gbr_bps: 1000000}
          - {name: ftp, model: ftp3, fraction: 0.3, five_qi: 9, params: {file_size_bytes: 500000, lambda_per_s: 1.0}}
```

## 2. Per-group QoS from Python

The traffic component keeps per-UE and per-packet statistics. After a run:

```python
sim = Simulator("examples/04_qos/qos_loaded.yaml", seed=1, overrides={"mac.scheduler": "mlwdf"})
sim.run(1000)
groups = sim.traffic.summary_by_group(duration_s=1000 * sim.info.slot_duration_s)
# {"voip": {"five_qi": 1, "goodput_bps": ..., "delay_mean_s": ..., "delay_p95_s": ...,
#           "pdb_violation_ratio": ..., "packet_loss_ratio": ...}, "video": {...}, "ftp": {...}}

rec = sim.traffic.queue.rec               # one record per delivered packet
delay_s, ue = rec["delay_s"], rec["ue"]   # + bits, arrival time, tag
group_of_ue = sim.traffic.group           # [U] group index
per_ue = sim.traffic.stats()              # [U] arrays: delay_p95_s, packet_loss_ratio, ...
```

## 3. Run the study

```bash
python examples/04_qos/qos_study.py --plot delay_cdf.png
python examples/04_qos/qos_study.py --schedulers proportional_fair,mlwdf,exp_pf,log_rule,fls
```

Output (21 cells, 420 UEs, 10 MHz, 1000 slots, seed 1):

| scheduler | group | 5QI | goodput Mbit/s | mean delay ms | p95 delay ms | PDB violation | PLR |
|---|---|---|---|---|---|---|---|
| proportional_fair | voip | 1 | 1.62 | 0.9 | 2.0 | 0.023 | 0.027 |
| proportional_fair | video | 2 | 7.61 | 1.2 | 2.5 | 0.011 | 0.014 |
| proportional_fair | ftp | 9 | 200.90 | 231.5 | 416.4 | 0.051 | 0.000 |
| mlwdf | voip | 1 | 1.62 | 1.2 | 2.5 | 0.023 | 0.027 |
| mlwdf | video | 2 | 7.60 | 1.6 | 3.5 | 0.012 | 0.014 |
| mlwdf | ftp | 9 | 202.15 | 230.8 | 414.9 | 0.051 | 0.000 |
| exp_rule | voip | 1 | 1.52 | 12.8 | 58.2 | 0.030 | 0.032 |
| exp_rule | video | 2 | 6.82 | 17.7 | 81.0 | 0.018 | 0.018 |
| exp_rule | ftp | 9 | 199.68 | 231.8 | 448.1 | 0.068 | 0.000 |
| max_ci | voip | 1 | 1.45 | 6.8 | 48.5 | 0.091 | 0.094 |
| max_ci | video | 2 | 6.74 | 10.8 | 72.0 | 0.057 | 0.057 |
| max_ci | ftp | 9 | 228.05 | 181.1 | 267.6 | 0.017 | 0.000 |

What the table shows:

* **max_ci** serves the FTP UEs with good channels best. It has the highest FTP goodput and
  the lowest FTP delay, but it starves cell-edge VoIP/video UEs (PDB violations 9 % / 6 %).
* **proportional_fair** and **mlwdf** meet the real-time budgets easily here. The RT load
  is small, and M-LWDF's delay weighting only reorders packets that are already on time
  (1–2 ms). Their VoIP/video violations (≈ 2 % / 1 %) are almost all HARQ failures over RLC
  UM (PLR ≈ violations), not scheduling delays.
* **exp_rule** with the default constants weights the RT UEs so strongly against each other
  that their tails grow (p95 58–81 ms). This shows that the rule's constants matter
  (`schedulers.md`).

Other knobs are `traffic.params.inner.params.groups[*].params` (file size, rates),
`mac.tc_slots` (the PF time constant), and the 5QI of each group (PDB and priority come
from TS 23.501).

## 4. The delay CDF

With `--plot`, the script draws one panel per group. The x axis is the packet delay on a
log scale, and there is one curve per scheduler. A CDF shows what the means hide: how much
of each scheduler's delay distribution is near the PDB. That tail is what matters for
VoIP/video. Mean throughput does not show it.

```python
x = np.sort(1e3 * delay_s[group_of_ue[ue] == 0])          # VoIP delays in ms
plt.plot(x, np.arange(1, x.size + 1) / x.size)
```

!!! tip "A QoS reward for DRL"
    The same per-group quantities (`pdb_violation_ratio`, `delay_p95_s`, GBR satisfaction)
    are natural cost terms for a constrained-RL scheduler. See [Tutorial 8](08-rl.md).
