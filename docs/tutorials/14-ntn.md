# 14. Non-terrestrial networks: a LEO satellite with K_offset

A LEO satellite at 600 km serves 19 beams of 50 km. Each beam is a cell. Compared with a terrestrial cell, three
things change. The path loss is about 125 dB at the beam centre and the beam edge is only 3 dB worse. The intercell
interference of reuse 1 is strong: the median geometry SINR is about −1 dB. And the round trip of about 17 ms delays
every HARQ-ACK and CSI report. This tutorial runs the catalog scenario, checks the geometry and the calibration, and
measures the throughput cost of the delay and the use of HARQ feedback disabling. Background and equations are in the
[spec](../specs/ntn.md).

## 1. Run the scenario

```bash
vektor run ntn_leo600 --slots 1000
vektor run ntn_geo --slots 1000          # GEO: K_offset = 523 slots, HARQ feedback disabled
```

`ntn_leo600` is built from plugin components only:

```yaml
deployment: {name: ntn_beams, params: {orbit: leo600, param_set: set1, elevation_deg: 90, n_tiers: 2, ue_per_beam: 5}}
channel:
  los:       {name: ntn_38811, params: {scenario: suburban_rural}}
  pathloss:  {name: ntn_38811, params: {scenario: suburban_rural}}
  shadowing: {name: ntn_38811, params: {scenario: suburban_rural}}
  fading:    {name: ntn_tdl,   params: {profile_los: C, profile_nlos: A}}
  antenna:   {name: ntn_satellite, params: {orbit: leo600, ue_antenna: handheld}}
phy:
  csi:  {name: ntn_delayed, params: {base: {name: cqi, params: {period_slots: 10}}}}   # age += K_offset
  harq: {name: nr_ntn, params: {n_processes: 32}}                                       # K_offset from the RTT
```

Change the elevation (`--set deployment.params.elevation_deg=30`), the orbit (`leo1200`, `geo`) or the parameter set
(`set2`) with `--set`. A carrier above 6 GHz selects the Ka-band tables and presets. Every terrestrial scenario is
untouched.

## 2. Geometry, delay and Doppler

The plane is an azimuthal equidistant projection centred on the nadir, so the components recover the exact slant
range and elevation of every link:

```python
from vektorran.core.engine import Simulator
from vektorran.ntn import geometry as geo

sim = Simulator("ntn_leo600")
slant, elev, nadir = geo.layout_geometry(sim.layout.cell_pos_m[:1], sim.ues.pos_m)   # [1, U]: one satellite
print(elev.min(), elev.max())                          # 79.7 .. 89.5 deg
print(1e3 * slant.min() / geo.SPEED_OF_LIGHT)          # 2.00 ms one way
print(geo.doppler_hz(sim.ues.pos_m, 600e3, sim.info.fc_hz).max())   # 8.2 kHz before pre-compensation
print(sim.harq.k_offset)                               # 17 slots: service 600 km + feeder 1932 km, round trip
```

`geo.rtt_s` reproduces the worst-case RTTs of TR 38.821 §5.3.2: 25.77 ms (LEO-600 transparent), 41.77 ms (LEO-1200)
and 541.46 ms (GEO).

## 3. Reduced calibration

```python
from vektorran.ntn import calibration
r = calibration.run("leo600", "set1", reuse=1, n_drops=5)    # ~2 s, no slot simulated
print(r["percentiles"])
```

| case | coupling loss 5 / 50 / 95 % [dB] | geometry SINR 5 / 50 / 95 % [dB] |
|---|---|---|
| LEO-600 set-1, reuse 1 | 124.3 / 125.3 / 126.5 | −3.1 / −1.2 / 0.9 |
| LEO-600 set-1, reuse 3 | 124.3 / 125.3 / 126.5 | 7.4 / 8.2 / 8.4 |
| LEO-1200 set-1, reuse 1 | 130.3 / 131.4 / 132.6 | −3.1 / −1.2 / 0.9 |

The coupling loss at the beam centre is the closed form 154.0 dB FSPL + gas − 30 dBi. LEO-1200 adds 6 dB of
distance, which its higher EIRP density offsets, so the SINR is the same. With reuse 3 the SINR gains about 9 dB, but
each beam gets only a third of the band. The spec (§7) compares these values with the published references.

## 4. Cost of the round trip

Study: 19 beams with 1 UE per beam (full buffer, PF), 1000 slots (1 s), μ = 0. With one UE per beam
the HARQ processes of the UE limit its rate:

| configuration | mean UE throughput [Mbps] | 5 % UE [Mbps] | BLER | retx share |
|---|---:|---:|---:|---:|
| K_offset = 0 (as if the RTT were zero), 16 processes | 17.4 | 7.9 | 0.10 | 0.10 |
| K_offset = 17, 32 processes (Rel-17) | 11.5 | 5.7 | 0.11 | 0.11 |
| K_offset = 17, 16 processes | 9.6 | 4.7 | 0.17 | 0.16 |
| K_offset = 17, 8 processes | 5.4 | 2.4 | 0.43 | 0.39 |
| K_offset = 17, 16 processes, HARQ feedback disabled | 13.4 | 5.3 | 0.24 | 0 |

```bash
vektor run ntn_leo600 --slots 1000 --set deployment.params.ue_per_beam=1 --set phy.harq.params.n_processes=16
vektor run ntn_leo600 --slots 1000 --set deployment.params.ue_per_beam=1 --set phy.harq.params.n_processes=16 \
    --set phy.harq.params.feedback_disabled=all --set phy.harq.params.max_tx=1
```

* A process is busy for about K1 + K_offset + 1 ≈ 22 slots. With 16 processes the UE cannot be scheduled in every slot
  ("HARQ stalling"), which is why Rel-17 raised the limit to 32.
* The CSI is K_offset slots older and OLLA reacts K_offset slots later. The BLER rises when the processes run out,
  because the link adaptation then works with even older feedback.
* With feedback disabled the process is free in the next slot, so the peak rate comes back. The price is a residual
  BLER of about 24 % that RLC (or `on_max_tx_failure: requeue`) must recover, and OLLA gets no feedback. A real
  deployment would use a more conservative MCS table or BLER target for these processes.

With 5 UEs per beam (the catalog scenario) the scheduler interleaves UEs, so the stall matters less (2.6 Mbps per UE
with 32 or 16 processes, 3.5 Mbps at K_offset = 0).

## 5. Earth-moving beams, Doppler residual, GEO

```bash
# beams moving with the satellite (ground drift of 6.9 km/s in the satellite frame)
vektor run ntn_leo600 --set mobility.name=ntn_earth_moving --set simulation.ls_update_distance_m=50
# 2 % of the satellite Doppler left after UE pre-compensation: faster CSI aging
vektor run ntn_leo600 --set channel.fading.params.sat_doppler_residual=0.02
```

`ntn_geo` sets K_offset ≈ 523 slots for GEO, and every process runs with feedback disabled. Waiting half a second per
ACK would leave the processes idle almost all the time.

## 6. For DRL schedulers

The NTN components emit the same reports as the terrestrial ones, so the RL environments work unchanged. Useful
observations: `sim.harq.k_offset`, `sim.csi.delay_slots`, the free processes (`sim.harq.free_process(slot)`), and
`ue["wideband_sinr_db"]`. The long delay between action and reward (K_offset) is a natural test of credit assignment.
Per-process feedback disabling (`feedback_disabled: [0, 1, 2, 3]`) gives an action space that mixes fast and reliable
processes.
