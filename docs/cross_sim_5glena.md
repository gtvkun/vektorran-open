# Cross-simulator comparison with 5G-LENA (DenseA)

This page compares VektorRAN with an independent open-source system-level simulator, 5G-LENA (the `nr` module of
ns-3), on one fully specified scenario: the predefined calibration case `DenseA` of the 5G-LENA example
`cttc-nr-3gpp-calibration-user` (TR 38.901 UMa at 4 GHz, ITU-R M.2412 Dense Urban configuration A style). The
compared metric is the CDF over all UEs of all drops of the **per-UE mean downlink SINR**: for every received
downlink transport block (TB) the linear SINR averaged over its data RBs (5G-LENA trace `DlDataSinr`), averaged
linearly over the TBs of the UE and expressed in dB.

**Short answer.** After three local changes to the 5G-LENA example (one configuration choice and two issues in
our reading of its code, §4), the two simulators agree within 1.4–1.9 dB at the median of the per-UE SINR CDF
(5G-LENA 19.29 dB, VektorRAN 21.21 dB with the `cellscan` beam model, 20.74 dB with `mimo_dft`) and within 0.5 dB
in the mean of the per-UE dB values (20.59 vs 21.00 / 20.15 dB), with a two-sample KS statistic of 0.09–0.11. The
VektorRAN CDF is narrower: its upper tail is 7.5–7.6 dB lower (p95 38.4 / 38.3 vs 45.9 dB) and its p5 is 1–4 dB
higher. The cause of the upper-tail gap is not resolved (§6), but it is not the traffic: a diagnostic 5G-LENA
campaign with saturated traffic moves the median by less than 0.2 dB and leaves the upper tail where it is (p95
46.1 dB), while its lower tail gets worse. Part of the lower-tail gap comes from the UEs VektorRAN
never schedules. Taken unchanged, the example gives a median 24 dB below VektorRAN, which comes from the three
items of §4. VektorRAN's LOS-direction analog-beam abstraction (`analog_grid`) overestimates the median by 10 dB
in this FR1 multipath scenario and should not be used there (§5.3).

![CDF of the per-UE mean DL SINR](assets/cross_sim_5glena_densea.png)

## 1. Purpose

The black-box comparison of [Validation](validation.md) §1 uses a reference simulator whose data cannot be
redistributed. This page adds a comparison that anyone can repeat with public tools: 5G-LENA is open source, the
scenario is a predefined case of one of its examples, and every script used here (VektorRAN side and 5G-LENA
runner / exporter) is in this repository. The per-UE data of both simulators are in
`validation/results/cross_sim_5glena/` (see its README for the provenance of each file).

## 2. Configuration mapping

The VektorRAN side is `scripts/cross_sim_5glena.py`, which builds the scenario from the catalog scenario
`3gpp_uma` with overrides. Status: **match** = same model and values; **partial** = same intent, different
implementation detail; **mismatch** = different model.

| 5G-LENA DenseA | VektorRAN setting | status |
|---|---|---|
| hexagonal layout, 1 ring = 7 sites x 3 sectors (21 cells), no wrap-around, ISD 200 m, BS height 25 m | `deployment: hex_38901`, `n_rings: 1`, `wrap_around: false`, `isd_m: 200`, `h_bs_m: 25`, boresights 30/150/270° | match |
| ring-1 sites at bearings 30/90/…/330° ("cloverleaf" lattice: the sector hexagons of all sites tile the plane) | `site_rotation_deg: 30` (the default `hex_38901` lattice has its ring-1 sites at 0/60/…/300°, where the sector hexagons of neighbouring sites overlap and leave gaps) | match |
| 10 UEs per sector, uniform in the sector hexagon, min. 2D distance 10 m | `ue_drop: sector_hexagon` (hexagon of radius ISD/3 centred ISD/3 along the boresight), `min_d2d_m: 10` | match |
| UE attached to the sector it was dropped in | `rrm.association: dropped_cell` | match |
| 80 % indoor, height 3(n_fl−1)+1.5 m, N_fl ~ U{4..8}; 20 % outdoor at 1.5 m | `indoor_ratio: 0.8`, `ue_height_model: tr36873_floors`, `in_car_ratio: 0` | match |
| O2I condition from the UE height (O2I only above 1.5 m) | `ground_floor_outdoor: true` (effective O2I fraction 0.66) | match |
| O2I 80 % low loss / 20 % high loss | `o2i_high_loss_ratio: 0.2` (TR 38.901 §7.4.3) | match |
| TR 38.901 UMa pathloss and LOS probability, 4 GHz | `channel.scenario: uma`, `pathloss/los: tr38901` | match |
| LOS / O2I state drawn per gNB sector node | LOS drawn per link, O2I per UE | partial |
| shadowing on | `cellscan` / `mimo_dft`: `lsp_coupled` (correlated large-scale parameters); `analog_grid`: `spatial` | partial |
| fast fading: TR 38.901 §7.5 cluster channel with the array response on every ray | `cellscan` / `mimo_dft`: `stochastic_38901` (same model) through the MIMO path, channel re-evaluated every 5 slots; `analog_grid`: TDL fading with beam gains from the LOS direction | match (`cellscan`, `mimo_dft`) / mismatch (`analog_grid`) |
| UE speed 3 km/h indoor, 30 km/h outdoor | `mobility: linear`, `speed_dist: per_class` | match |
| FDD downlink, 10 MHz, numerology 0 (52 PRB), gNB 41 dBm, UE noise figure 7 dB | `numerology: 0`, `bandwidth_mhz: 10`, `bs_tx_power_dbm: 41`, `ue_noise_figure_db: 7` | match |
| gNB noise figure 5 dB | not used (downlink only) | n/a |
| gNB: 4 x 8 single-polarized UPA, 3GPP element (8 dBi), spacing 0.5 λ / 0.8 λ, downtilt 0° | 32 single-polarized ports (`phy.mimo.n_pol: 1`, `n1: 8`, `n2: 4`), fading `bs_spacing_h: 0.5`, `bs_spacing_v: 0.8`, `bs_g_max_dbi: 8` | match |
| gNB ports: 2 x 2 (example default, SISO) | 1 x 1 in the like-for-like 5G-LENA runs (change (b), §4) | see §4 |
| CellScan ideal beam search: 32 directional beams (4 zenith x 8 azimuth), best wideband power on the actual channel, update every 10 ms | `phy.precoder: cellscan_grid` (same 32 beams, best wideband power on the actual channel, held for 10 slots; recomputed at the UE's first scheduling in each period) | partial |
| UE: single isotropic antenna | `carrier.n_rx: 1`, isotropic | match |
| round robin, symbol-level TDMA/OFDMA scheduling | `mac.scheduler: round_robin`, one beam per cell per slot | partial |
| traffic: `trafficScenario=0` preset, a 20 ms application burst per UE (like-for-like runs) that drains afterwards; or saturated traffic (§4) | `traffic: full_buffer` for the whole run | mismatch (preset burst) / partial (saturated), §6 |
| link adaptation and error model `NrEesmIrT1` | CQI (`beam_cqi`) + OLLA, MIESM, NR HARQ | mismatch (throughput not compared) |
| metric: per TB linear mean SINR over its data RBs, per UE linear mean over TBs | same definition (`scripts/cross_sim_5glena.py`, `scripts/5glena/export_sinr.py`) | match |

VektorRAN options added for this comparison (all opt-in, defaults unchanged): `ue_drop: sector_hexagon`,
`site_rotation_deg` and `ground_floor_outdoor` (deployment), `rrm.association: dropped_cell`, `phy.mimo.n_pol: 1` (single-polarized port
layout), `phy.precoder: dft_grid` and `cellscan_grid`, `phy.csi: beam_cqi`, and
`beam_management.enforce_ssb_l_max` (allows more than the FR1 SSB count for the `analog_grid` variant).

### VektorRAN beam models

- `cellscan`: the 32 directional beams of the 5G-LENA CellScan search. Elements are on the y–z plane of the panel
  (boresight +x), element t (t = 0..31, vertical index fastest) at y = 0.5·⌊t/4⌋, z = 0.8·(t mod 4) wavelengths; zenith θ_k = 45·k + 22.5° (k = 0..3),
  azimuth φ_s = 22.5·s − 90° (s = 0..7), weights exp(−j2π r̂(θ_k, φ_s)·d_n), normalized to unit norm (5G-LENA
  normalizes by the elements of one port; the scaling is common to signal and interference and does not change
  the SINR). Per UE, the beam with the largest Σ_b ‖H_b w‖² over all RBs of the actual multipath channel is
  chosen and held for 10 ms. Interfering cells transmit the beam of the UE they schedule. The CQI (`beam_cqi`) is
  computed on the best beam of the same grid, searched again at every report on the noise-plus-interference
  whitened channel, so it can refer to a different beam than the one held by the precoder; this only affects the
  MCS (link adaptation absorbs the bias), not the SINR compared here.
- `mimo_dft`: the same, with the best of 128 oversampled 2D DFT beams (O1 = O2 = 2) chosen in every slot.
- `analog_grid`: beam management with 54 fixed beams whose gains are computed from the geometric LOS direction of
  each link on top of SISO TDL fading (no angular spread in the beam gain).

## 3. VektorRAN: how to run

```bash
python scripts/cross_sim_5glena.py run --beamforming cellscan --drops 8 --slots 1050 --warmup 50 \
    --out validation/results/cross_sim_5glena/vektorran_densea_cellscan.csv
python scripts/cross_sim_5glena.py run --beamforming mimo_dft ...      # or analog_grid (default)
python scripts/cross_sim_5glena.py compare --lena validation/results/cross_sim_5glena/lena_densea_like4like.csv \
    --vr validation/results/cross_sim_5glena/vektorran_densea_cellscan.csv --plot cdf.png
```

Each drop simulates 1050 slots (1 ms) and discards the first 50. The CSV also holds `mean_dl_sinr_20ms_db`, the
mean over the first 20 measured slots, for comparison with short 5G-LENA windows. Runtime per drop measured in an
earlier campaign (one process per drop, 4 in parallel on an 8-core laptop, otherwise idle): `cellscan` about
635 s, `mimo_dft` about 670 s, `analog_grid` about 28 s. The runs published here shared the machine with other
jobs, so the times in their logs are longer.

## 4. 5G-LENA: versions, build, local changes and runs

Versions: ns-3.49 with the `nr` module at tag `v5.4` (commit d69b728d), Release build, on Ubuntu 26.04 under WSL2.
The `./ns3` wrapper refuses to run as root, so the build used CMake and Ninja directly:

```bash
git clone https://gitlab.com/nsnam/ns-3-dev.git ns-3 && cd ns-3 && git checkout ns-3.49
git clone https://gitlab.com/cttc-lena/nr.git contrib/nr && git -C contrib/nr checkout v5.4
cmake -S . -B cmake-cache -G Ninja -DCMAKE_BUILD_TYPE=Release -DNS3_EXAMPLES=ON -DNS3_TESTS=OFF \
      -DNS3_SQLITE=ON -DNS3_EIGEN=ON -DNS3_ENABLED_MODULES="nr;flow-monitor;stats;lte"
ninja -C cmake-cache
```

Runs (one SQLite output per `RngRun`) and export to the CSV format used by `compare`:

```bash
NS3_DIR=$PWD scripts/5glena/run_densea.sh out/densea 1 8 20     # RngRun 1..8, 20 ms of traffic
# = cttc-nr-3gpp-calibration-user --configurationType=calibrationConf --technology=NR --simulator=5GLENA
#   --operationMode=FDD --nrConfigurationScenario=DenseA --numRings=1 --ueNumPergNb=10
#   --appGenerationTime=+20ms --trafficScenario=0 --RngRun=<r>
python3 scripts/5glena/export_sinr.py out/densea/r*/s.db -o lena.csv
```

`export_sinr.py` takes, for every (run, cell, RNTI) of BWP 0, the linear mean of `AvgSinr` of the `sinr` table
(one row per received TB) and writes `run, cell, rnti, n_tb, mean_dl_sinr_db`. A like-for-like run of 20 ms of
traffic took roughly 1500–2000 s per drop (observed wall-clock time; no timing log is committed).

**Traffic variants.** The preset `trafficScenario=0` makes every UE generate traffic for `appGenerationTime`
(here 20 ms, from 400–450 ms into the run); the cells then drain their buffers, so the load falls over time. A
saturated variant, run as a diagnostic campaign, keeps the like-for-like tree and changes the traffic settings of
the example locally: during the same 20 ms window every UE gets a 5000-byte packet every 1 ms, more than a cell
can serve, so the buffers stay loaded for the whole measured run and every cell transmits in nearly every slot
(every UE received at least 219 TBs; file `lena_densea_like4like_saturated.csv`).

**Local changes.** No ns-3 or 5G-LENA source or patch is distributed with VektorRAN (they are GPL-licensed); the
changes below were made in a local tree and are described here so that they can be reproduced:

- **(a) sector orientation** (bug in our reading): in `examples/3gpp-outdoor-calibration/cttc-nr-3gpp-calibration-utils-v2.cc`
  the antenna bearing of each cell is chosen from `cellId % 3`, but the gNB devices are concatenated by sector
  blocks (7 cells of sector 1, then 7 of sector 2, then 7 of sector 3). 12 of the 21 cells point their antenna in
  the wrong direction. Fix: sector = `cellId / cellsPerSector` (the number of cells of one sector block). On the
  unmodified drop, correctly oriented cells had a median per-UE SINR of 8.1 dB, mis-oriented ones −12.3 dB
  (computed from `lena_densea_asshipped.csv`).
- **(b) gNB antenna ports** (configuration / modelling choice): DenseA's default gNB ports are 2 x 2 in SISO. The
  analog beam then steers only a 2 x 4 sub-array and the ports are combined with a fixed vector with no
  inter-port phase, which costs about 7 dB of array gain against steering the full 4 x 8 panel. The like-for-like
  runs set 1 x 1 port (`numVPortsGnb = numHPortsGnb = 1`), so the beam steers all 32 elements as in VektorRAN. The
  same default is also behind a SIGFPE of the RuralA scenario (one antenna column).
- **(c) CellScan azimuth grid** (bug in our reading): the CellScan beam set uses the azimuth grid −90..67.5° as if
  it were relative to the panel boresight, but the element locations are already rotated by the panel bearing,
  so the grid ends up in the global coordinate system. For two of the three sectors part of the grid points away
  from the sector. The like-for-like runs apply the grid relative to the panel bearing (≈ 2 dB at the median, from
  an unpublished diagnostic run with this change alone).

Changes (a) and (c) look like bugs and should be reported upstream to the 5G-LENA maintainers; (b) is a choice
of the example's defaults.

## 5. Results

Per-UE mean DL SINR in dB, CDF over all UEs of all drops. 5G-LENA: 8 runs x 210 UEs (as shipped: 1 run).
VektorRAN: 8 drops x 210 UEs, 1000 measured slots per drop, on the cloverleaf lattice (`site_rotation_deg: 30`);
UEs that are never scheduled have no SINR and are excluded (VektorRAN `cellscan`: 99 of 1680, `mimo_dft`: 42,
`analog_grid`: 0). The "mean" column is the mean of the per-UE values in dB.

### 5.1 5G-LENA with and without the local changes, against VektorRAN `cellscan`

| 5G-LENA tree | n | p5 | p10 | p50 | p90 | p95 | mean | KS D vs VR |
|---|---|---|---|---|---|---|---|---|
| as shipped (1 run, 200 ms) | 210 | −32.68 | −27.47 | −2.83 | 19.29 | 26.87 | −3.37 | 0.643 |
| (a) sector fix only (stock 2x2 ports, global-frame grid) | 1680 | −7.58 | −3.38 | 10.12 | 27.97 | 33.53 | 11.25 | 0.353 |
| (a)+(b)+(c) like-for-like | 1680 | −0.27 | 3.78 | 19.29 | 40.84 | 45.86 | 20.59 | 0.106 |
| VektorRAN `cellscan` | 1581 | 3.66 | 6.80 | 21.21 | 34.41 | 38.38 | 21.00 | — |

### 5.2 Like-for-like 5G-LENA against the VektorRAN beam models

| VektorRAN model | n | p5 | p10 | p50 | p90 | p95 | mean | KS D |
|---|---|---|---|---|---|---|---|---|
| 5G-LENA like-for-like, preset burst (reference) | 1680 | −0.27 | 3.78 | 19.29 | 40.84 | 45.86 | 20.59 | — |
| `cellscan` | 1581 | 3.66 (+3.93) | 6.80 (+3.01) | 21.21 (+1.91) | 34.41 (−6.44) | 38.38 (−7.47) | 21.00 (+0.41) | 0.106 |
| `mimo_dft` | 1638 | 0.74 (+1.01) | 5.13 (+1.35) | 20.74 (+1.44) | 34.15 (−6.69) | 38.27 (−7.59) | 20.15 (−0.44) | 0.086 |
| `analog_grid` | 1680 | 6.67 (+6.94) | 12.05 (+8.27) | 29.18 (+9.89) | 42.53 (+1.68) | 44.94 (−0.92) | 27.87 (+7.28) | 0.276 |
| 5G-LENA like-for-like, saturated traffic (diagnostic) | 1680 | −7.56 (−7.29) | −2.08 (−5.86) | 19.11 (−0.18) | 40.93 (+0.09) | 46.14 (+0.28) | 19.18 (−1.41) | 0.078 |

Differences against the preset-burst reference in parentheses. With 1581–1680 samples per side, the KS test rejects identical
distributions (p < 1e-5) even at D = 0.09: the agreement is quantitative at the median and the mean, not in the
whole distribution. Against the saturated 5G-LENA campaign the KS statistic is 0.130 for `cellscan` and 0.099
for `mimo_dft` (median differences +2.10 / +1.63 dB, p95 −7.76 / −7.87 dB).

Sensitivity checks on `cellscan` (2 drops, seeds 1–2; reference p5/p50/p95 = 4.45 / 21.27 / 38.03 dB):
modelling all 21 cells through the cluster channel instead of the 8 strongest gives 4.12 / 21.02 / 37.65 dB, and
`antenna_normalization: mean` instead of `los` gives 3.81 / 23.99 / 40.30 dB (a shift of the centre and the upper
tail, not a wider spread). The mean over the first 20 measured slots (8 drops) gives
p5/p50/p95 = 2.99 / 20.32 / 38.09 dB for `cellscan` and −0.50 / 18.78 / 37.84 dB for `mimo_dft`, close to the
1000-slot means, so the short 5G-LENA window does not explain the spread by itself.

### 5.3 The LOS-direction beam abstraction (`analog_grid`)

`analog_grid` computes the beam gain of every link (serving and interfering) from the geometric LOS direction,
on top of SISO fading. In this FR1 urban scenario (NLOS and O2I links with azimuth spreads of tens of degrees)
it overestimates the median per-UE SINR by 9.9 dB and the mean by 7.3 dB against 5G-LENA, and the median by
8.0 dB / 8.4 dB against VektorRAN's own `cellscan` / `mimo_dft` models. The reason is the interference: without angular spread,
the side lobes of the interfering beams towards a UE are far deeper than through a multipath channel. Use the
beam-management model (`beam_management:` section) for FR2-style studies of beam procedures (sweeping, reporting,
failure and recovery, blockage), where the relative behaviour matters. For FR1 SINR, throughput or capacity
numbers with analog or hybrid beams, use the MIMO path with `stochastic_38901` fading and a beam precoder
(`cellscan_grid` or `dft_grid`).

## 6. Residual differences

- **Upper tail (not resolved).** The 5G-LENA p95 is 7.5–7.6 dB above VektorRAN's. The traffic load of the example is
  ruled out as its cause: in the preset runs the 20 ms burst drains with fewer and fewer active cells, but the
  diagnostic campaign with saturated traffic (§4, 8 runs) moves the median by −0.18 dB and the p95 by +0.28 dB
  (19.11 / 46.14 dB against 19.29 / 45.86 dB), so the ~7.5 dB gap stays. Saturating the load makes the 5G-LENA
  lower tail worse instead (p5 −7.56 against −0.27 dB): with every cell transmitting, the weak UEs see more
  interference, and they receive many more TBs, which weighs their low-SINR TBs more. The gap is also present with one site only (unpublished short diagnostic run: 5G-LENA
  p50 34.9 / p95 62 dB against VektorRAN 29.9 / 45.9 dB), which points at the co-site isolation (3GPP element
  back lobe, array side lobes towards the other sectors) or at the per-node channel state below.
- **Never-scheduled UEs.** With `cellscan`, VektorRAN never schedules 99 of the 1680 UEs (5.9 %; CQI 0 on every
  report) and leaves them out of the CDF, while every 5G-LENA UE received at least 28 TBs. These UEs have a low
  element-only geometry SINR (median −21.3 dB, maximum −9.0 dB, 61 % below −20 dB), but geometry alone does not
  decide it: scheduled UEs go down to −28.8 dB. The VektorRAN lower tail is therefore optimistic. Removing the
  99 lowest 5G-LENA UEs gives p5 4.07 dB and p50 20.42 dB, against 3.66 / 21.21 dB for VektorRAN.
- **Channel state per node.** 5G-LENA draws the LOS and O2I state per gNB sector node, VektorRAN per link (LOS) and
  per UE (O2I).
- **Short window.** The preset-burst 5G-LENA per-UE means come from 20 ms of traffic (28 to several hundred TBs
  per UE), the VektorRAN ones from 1000 slots.

## 7. Limitations

- One scenario (DenseA), one metric (downlink SINR). Throughput is written to the CSV files but not compared,
  because the link adaptation and error models differ (5G-LENA AMC with `NrEesmIrT1`, VektorRAN CQI + OLLA with
  MIESM) and the preset 5G-LENA traffic is not full buffer.
- RuralA (and the other predefined scenarios) were not run.
- The VektorRAN `cellscan` beam is recomputed at the first scheduling of a UE in each 10 ms period, not at the
  period boundary for all UEs; the hold is per UE and is not reset by a serving-cell change (irrelevant here: the
  association is static). The fast-fading channel is re-evaluated every 5 slots to keep the runtime reasonable.
- An earlier version of this comparison placed the VektorRAN sites on the default lattice (ring-1 sites at
  0/60/…/300°), on which the sector hexagons do not tile (in that earlier,
  replaced campaign about 13 % of the UEs were nearer another sector's centre). All VektorRAN numbers above come from the corrected lattice.
- The 5G-LENA side depends on three local changes (§4); with the unmodified example the median differs by 24 dB.
