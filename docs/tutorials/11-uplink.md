# Tutorial 11 — Uplink (PUSCH): power control and TDD

**Goal:** run the uplink, tune the fractional power control (P0, α) of TS 38.213 §7.1.1 and
see the trade-off between cell-edge and average spectral efficiency; then run downlink and
uplink together on a TDD `DDDSU` frame. Finally, put a DRL agent on the UL scheduler.

**Script:** `examples/11_uplink.py` · **Spec:** [uplink](../specs/uplink.md)

## 1. Switching a scenario to the uplink

Every scenario runs the downlink unless it sets `link`. The catalog scenario
[`3gpp_uma_ul`](../catalog/scenario__3gpp_uma_ul.md) extends `3gpp_uma` with:

```yaml
link: ul
uplink:
  duplex: fdd
  power_control: {name: fractional, params: {p0_dbm: -87, alpha: 0.8, p_cmax_dbm: 23}}
  bsr: ideal                                       # full buffer: the gNB knows the buffers
  csi: {name: ideal, params: {delay_slots: 2, period_slots: 1}}   # SRS-like UL CSI
  gnb_noise_figure_db: 5.0
```

With `link: ul` the usual sections (`mac.scheduler`, `traffic`, `phy.harq`,
`phy.link_adaptation`, `phy.link_abstraction`) configure the UL, and the generic metrics
(`throughput`, `sinr`, `bler`) measure it. The `uplink` metric adds the UL-specific numbers:
transmit power, power headroom (PHR), the fraction of power-limited transmissions and the
interference over thermal (IoT).

```python
from vektorran import Simulator

sim = Simulator("3gpp_uma_ul", seed=1, overrides={"deployment.params.n_rings": 1})
s = sim.run(200).summary
print(s["ul_avg_se_bps_hz"], s["ul_p5_user_se_bps_hz"], s["ul_tx_power_p50_dbm"], s["ul_phr_p50_db"])
```

Any scenario works the same way, for example `Simulator("minimal", overrides={"link": "ul"})`.

## 2. What the engine does on the UL

For every UE the gNB knows the pathloss, so the UE's requested power per PRB is
`P0 + 10·log10(2^μ) + α·PL`. A UE that receives M PRBs transmits
`min(23 dBm, PSD + 10·log10 M)`. The scheduler sees three UL-specific fields in the slot
context:

- `ctx.phr_db`, the reported headroom of a 1-PRB PUSCH. A UE with headroom PH can fill at most
  `10^(PH/10)` PRBs at its full PSD. With `uplink.phr_aware: true` (default) the buffer the
  scheduler sees is capped to what those PRBs can carry, so the other PRBs go to other UEs.
- `ctx.bsr_bits`, the buffer the gNB knows from the buffer status reports.
- `ctx.sinr_est_db` / `bits_per_rb`, estimated from the SRS with the interference measured in
  the previous UL slot.

The SINR of each PUSCH PRB uses the interference of the UEs that the **other cells scheduled
on that PRB in the same slot**. A scheduler that changes its own allocation therefore changes
the interference seen by its neighbours.

## 3. Power-control sweep

```
python examples/11_uplink.py --workers 2        # 13 (α, P0) points, 57 cells, 400 slots, 2 seeds
python examples/11_uplink.py --quick            # 3 points, 21 cells, 40 slots
```

The grid covers full compensation (α = 1) and two fractional settings (α = 0.8, 0.6). For each
point the script prints the average SE per cell, the 5th-percentile user SE, the mean PUSCH
SINR, the IoT, the fraction of transmissions at P_CMAX and the initial BLER. The results of the
full sweep are in [uplink](../specs/uplink.md) §11.
What to look for:

- **α = 1:** raising P0 raises every UE's received PSD and the interference together. The SINR
  saturates, and more UEs reach P_CMAX, so the cell-edge SE falls past an optimum.
- **α < 1:** UEs close to their gNB transmit at a higher received PSD, which raises the average
  SE. Cell-edge UEs get less, and their interference to neighbours is lower. The best P0 grows
  as α falls (roughly −106, −87 and −68 dBm for α = 1, 0.8, 0.6).
- The absolute values are low because the gNB has a single receive antenna in this model (no
  receive combining). Compare trends across settings, not with the IMT-2020 requirements.

## 4. TDD: downlink and uplink in the same run

[`3gpp_uma_tdd`](../catalog/scenario__3gpp_uma_tdd.md) uses `link: both` with a `DDDSU`
pattern. The special slot counts as DL. Each link uses only its own slots. Throughputs are
averaged over all slots, so they include the 4/5 and 1/5 duplexing factors.

```python
sim = Simulator("3gpp_uma_tdd", seed=1, overrides={"deployment.params.n_rings": 1})
for _ in range(10):
    rep = sim.step()
    ul = rep.extra["ul_report"]
    print(rep.slot, sim.duplex.slot_type(rep.slot), rep.cell["rb_used"].sum(), ul.cell["rb_used"].sum())
```

When you drive the engine yourself, `begin_slot()` returns the DL context and `sim.ul_ctx` holds
the UL one. Call `end_slot(dl_allocation, ul_allocation)`, or
`step(action=..., ul_action=...)` for the score/RL hooks.

## 5. A DRL agent on the uplink

The gymnasium environment works on the UL without code changes. Pass the scenario override
`link: ul`. The observation `ul_ue_features` adds the normalized PHR and BSR to the usual
per-UE features:

```python
from vektorran.rl.env import VektorRanEnv

env = VektorRanEnv("drl_small", overrides={"link": "ul"}, observation="ul_ue_features")
obs, _ = env.reset(seed=0)
print(env.core.observation.features)    # (..., 'phr', 'bsr')
```

The neutral action (all scores 0) reproduces proportional fair on the UL slot by slot
(`tests/test_rl_uplink.py`), so an agent starts from PF exactly as on the DL. A power-limited UE
(PHR column near 0) gains nothing from extra PRBs. An agent that learns this frees PRBs for the
other UEs.

## Next steps

- Turn on the closed loop: `uplink.power_control.params.closed_loop: accumulated` with a
  `sinr_target_db`.
- Replace `bsr: ideal` by `bsr: periodic` with bursty traffic (`traffic: ftp3`) to see the
  BSR/SR delay in the UL latency.
- Write your own `ul_power_control` component: it needs `psd_dbm`, `tx_power_dbm`,
  `headroom_db` and `tpc`. The contracts run with `vektor test ul_power_control <name>`.
