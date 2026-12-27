# Cross-simulator comparison with 5G-LENA (DenseA)

This page compares VektorRAN with an independent open-source system-level simulator, 5G-LENA (the `nr` module of
ns-3), on one fully specified scenario: the predefined calibration case `DenseA` of the 5G-LENA example
`cttc-nr-3gpp-calibration-user` (TR 38.901 UMa at 4 GHz, ITU-R M.2412 Dense Urban configuration A style). The
compared metric is the CDF over all UEs of all drops of the **per-UE mean downlink SINR**: for every received
downlink transport block (TB) the linear SINR averaged over its data RBs (5G-LENA trace `DlDataSinr`), averaged
linearly over the TBs of the UE and expressed in dB.

**Short answer.** After four local changes to the 5G-LENA example (one configuration choice and three issues in
our reading of its code, §4), and with the VektorRAN large-scale, LOS and CQI-0 options set to the choices of ns-3 /
5G-LENA (§2), the two simulators agree within 0.3–0.4 dB at the median of the per-UE SINR CDF (5G-LENA 17.84 dB,
VektorRAN 17.59 dB with the `cellscan` beam model, 17.46 dB with `mimo_dft`), with a two-sample KS statistic of
0.05; the mean of the per-UE dB values is 1.6 dB lower in VektorRAN (17.6 vs 19.2 dB). Two tails still differ. The
VektorRAN upper tail is 3.6–4.7 dB lower (p95 40.7 / 39.7 vs 44.3 dB). Of the 7.5 dB upper-tail gap of the earlier
versions of this page, 1.5 dB came from a 5G-LENA error (the pathloss model of the example runs at 0.5 GHz, 18 dB
too little loss on every link, change (d)) and 2.9 dB from three ns-3 modelling choices that VektorRAN now
reproduces (channel state drawn per sector, σ_SF = 7 dB on every link, the TR 38.901 Tab. 7.4.3-3 O2I loss); the
two further ns-3 choices emulated here (LOS probability of indoor UEs from the full 2D distance, O2I depth drawn
per link) do not close the rest (−0.45 and +0.56 dB at the p95, §5.4). It was not the traffic, the noise, the power
per RB, the antenna gains or a SINR cap; the remaining 3.6–4.7 dB are not explained. The VektorRAN lower tail is now
3–5 dB lower (p5 −7.0 / −5.1 vs −2.1 dB): VektorRAN used to leave out the UEs whose CQI is always 0 (never
scheduled; 6.7–8.2 % with `cellscan`, 2.7 % with `mimo_dft`), which made its lower tail optimistic; scheduled at
MCS 0, as 5G-LENA does, they fill the lower tail to about the level of the saturated-traffic 5G-LENA campaign
(p5 −7.6 dB, run on the (a)–(c) tree, i.e. with the pathloss at 0.5 GHz). That the remaining lower-tail difference
comes from the draining preset traffic of 5G-LENA is an untested hypothesis (§5.2, §6). Taken unchanged, the example gives a median 20 dB
below VektorRAN, which comes from the items of §4. VektorRAN's LOS-direction analog-beam abstraction
(`analog_grid`) overestimates the median by 11 dB in this FR1 multipath scenario and should not be used there
(§5.3).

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
| O2I loss: the configuration asks for 80 % low loss / 20 % high loss, but below 6 GHz ns-3 always applies the TR 38.901 Tab. 7.4.3-3 model (20 dB + 0.5·d2D-in, d2D-in ~ U(0, 25 m) per link, no extra spread) and ignores the split | `o2i_model: tr36873` in the deployment and the pathloss (`--o2i-loss tr36873`, default of the script) | match |
| TR 38.901 UMa pathloss, 4 GHz (with local change (d), §4: as shipped, the pathloss model runs at 0.5 GHz) | `channel.scenario: uma`, `pathloss: tr38901` | match |
| TR 38.901 UMa LOS probability, evaluated with the full 2D distance also for indoor UEs (`ThreeGppUmaChannelConditionModel::ComputePlos`) | `los: tr38901` with `indoor_plos_distance: d2d` (`--plos-distance d2d`, default of the script); the VektorRAN default (`d2d_out`) uses d2D-out = d2D − d2D-in for indoor UEs as TR 38.901 §7.4.2 asks | match |
| LOS state, shadowing, O2I depth and small-scale channel drawn per gNB node, i.e. independently for the three sectors of a site | `channel_site: sector` (`--channel-site sector`, default of the script): every sector draws its LOS state, shadowing / large-scale parameters, pathloss h_E, clusters and TDL delay spread independently (`Layout.cell_site` stays the physical gNB); `o2i_draw: link` (`--o2i-draw link`, default of the script): the O2I depth d2D-in is drawn per channel-draw key and UE, i.e. per sector. The VektorRAN defaults (`channel_site: site`, `o2i_draw: ue`) share them between co-sited sectors and draw d2D-in once per UE | match |
| shadowing σ_SF = 7 dB on every UMa link below 6 GHz (`ThreeGppUmaPropagationLossModel::GetShadowingStd`) | `cellscan` / `mimo_dft`: `lsp_coupled` (correlated large-scale parameters), `analog_grid`: `spatial`, both with `sigma_los_db = sigma_nlos_db = 7` (`--sf-sigma ns3`, default of the script; TR 38.901 Tab. 7.4.1-1: 4 / 6 dB; O2I: 7 dB in both) | match |
| fast fading: TR 38.901 §7.5 cluster channel with the array response on every ray | `cellscan` / `mimo_dft`: `stochastic_38901` (same model) through the MIMO path, channel re-evaluated every 5 slots; `analog_grid`: TDL fading with beam gains from the LOS direction | match (`cellscan`, `mimo_dft`) / mismatch (`analog_grid`) |
| UE speed 3 km/h indoor, 30 km/h outdoor | `mobility: linear`, `speed_dist: per_class` | match |
| FDD downlink, 10 MHz, numerology 0 (52 PRB), gNB 41 dBm, UE noise figure 7 dB | `numerology: 0`, `bandwidth_mhz: 10`, `bs_tx_power_dbm: 41`, `ue_noise_figure_db: 7` | match |
| gNB noise figure 5 dB | not used (downlink only) | n/a |
| gNB: 4 x 8 single-polarized UPA, 3GPP element (8 dBi), spacing 0.5 λ / 0.8 λ, downtilt 0° | 32 single-polarized ports (`phy.mimo.n_pol: 1`, `n1: 8`, `n2: 4`), fading `bs_spacing_h: 0.5`, `bs_spacing_v: 0.8`, `bs_g_max_dbi: 8` | match |
| gNB ports: 2 x 2 (example default, SISO) | 1 x 1 in the like-for-like 5G-LENA runs (change (b), §4) | see §4 |
| CellScan ideal beam search: 32 directional beams (4 zenith x 8 azimuth), best wideband power on the actual channel, update every 10 ms | `phy.precoder: cellscan_grid` (same 32 beams, best wideband power on the actual channel, held for 10 slots; recomputed at the UE's first scheduling in each period) | partial |
| UE: single isotropic antenna | `carrier.n_rx: 1`, isotropic | match |
| round robin, symbol-level TDMA/OFDMA scheduling | `mac.scheduler: round_robin`, one beam per cell per slot | partial |
| CQI 0 (out of range) mapped to MCS 0: such a UE is still scheduled and its TBs enter the SINR trace | `phy.link_adaptation` OLLA with `cqi0_policy: lowest_mcs` (`--cqi0 lowest_mcs`, default of the script); the VektorRAN default (`ineligible`) gives a CQI-0 UE no new data, so it may never be scheduled and has no SINR sample (§6) | match |
| traffic: `trafficScenario=0` preset, a 20 ms application burst per UE (like-for-like runs) that drains afterwards; or saturated traffic (§4) | `traffic: full_buffer` for the whole run | mismatch (preset burst) / partial (saturated), §5.2 |
| link adaptation and error model `NrEesmIrT1` | CQI (`beam_cqi`) + OLLA, MIESM, NR HARQ | mismatch (throughput not compared) |
| metric: per TB linear mean SINR over its data RBs, per UE linear mean over TBs | same definition (`scripts/cross_sim_5glena.py`, `scripts/5glena/export_sinr.py`) | match |

VektorRAN options added for this comparison (all opt-in, defaults unchanged): `ue_drop: sector_hexagon`,
`site_rotation_deg`, `ground_floor_outdoor`, `channel_site` and `o2i_draw` (deployment), `indoor_plos_distance` (LOS), `rrm.association: dropped_cell`, `phy.mimo.n_pol: 1` (single-polarized port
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
python scripts/cross_sim_5glena.py compare --lena validation/results/cross_sim_5glena/lena_densea_like4like_plfreq.csv \
    --vr validation/results/cross_sim_5glena/vektorran_densea_cellscan.csv --plot cdf.png
```

The large-scale options default to the choices of the ns-3 propagation models (§2): `--o2i-loss tr36873`,
`--channel-site sector`, `--sf-sigma ns3`, `--plos-distance d2d`, `--o2i-draw link`; `--cqi0 lowest_mcs` (default)
schedules CQI-0 UEs at MCS 0 as 5G-LENA does. `--o2i-loss 38901 --channel-site site --sf-sigma 38901
--plos-distance d2d_out --o2i-draw ue --cqi0 ineligible` gives the TR 38.901 / VektorRAN settings used by the
earlier VektorRAN campaigns, and `--plos-distance d2d_out --o2i-draw ue --cqi0 ineligible` alone the settings of
the files made before these three options existed (the results README lists the flags of every file).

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
traffic took between about 320 s (WSL instance otherwise idle) and 4900 s (host short of memory) per drop
(observed wall-clock time; no timing log is committed).

**Traffic variants.** The preset `trafficScenario=0` makes every UE generate traffic for `appGenerationTime`
(here 20 ms, from 400–450 ms into the run); the cells then drain their buffers, so the load falls over time. A
saturated variant, run as a diagnostic campaign before change (d), keeps the (a)–(c) tree and changes the traffic settings of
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
- **(d) pathloss frequency** (bug in our reading): `LenaV2Utils::SetLenaV2SimulatorParameters` in
  `cttc-nr-3gpp-calibration-utils-v2.cc` creates the channel of each band with
  `NrChannelHelper::CreateChannel` and sets the centre frequency only on the channel model of the distance-based
  3GPP spectrum model (the fast fading). The `ThreeGppPropagationLossModel` of the channel keeps the default of
  its `Frequency` attribute, 500 MHz (the helper path that would set it, `NrChannelHelper::AssignChannelsToBands`,
  is not used). At run time `GetFrequency()` of that model returns 5·10⁸ Hz. Every pathloss is therefore
  computed at 0.5 GHz instead of 4.005 GHz: 20·log10(4.005/0.5) = 18.07 dB less loss on every link (the
  breakpoint distance d'BP is also 8 times shorter, which matters only for far LOS links). In an unpublished
  single-site diagnostic run that printed the propagation loss of every link, the outdoor links had on average
  18.0 dB less loss than the TR 38.901 formula at 4 GHz (shadowing averages out). Since the error is common to
  the signal and to the interference, it changes only the SINR of the links that are not interference-limited:
  in the single-site runs (3 sectors) it raised the per-UE SNR by ~18 dB (median 59.7 vs 41.7 dB with the fix),
  in the 21-cell DenseA it moves the per-UE SINR CDF down by 1.1–1.8 dB (§5.4). The like-for-like runs set the
  `Frequency` of the propagation loss model to the BWP centre frequency.

Changes (a), (c) and (d) look like bugs and should be reported upstream to the 5G-LENA maintainers; (b) is a
choice of the example's defaults. The ns-3 propagation-model choices listed in §2 (O2I loss and σ_SF below
6 GHz, LOS probability from the full 2D distance, channel state per gNB node) are not changed in the 5G-LENA
runs: the VektorRAN side reproduces them with opt-in options instead.

## 5. Results

Per-UE mean DL SINR in dB, CDF over all UEs of all drops. 5G-LENA: 8 runs x 210 UEs (as shipped: 1 run).
VektorRAN: 8 drops x 210 UEs, 1000 measured slots per drop, on the cloverleaf lattice (`site_rotation_deg: 30`),
with the default options of the script (`--o2i-loss tr36873 --channel-site sector --sf-sigma ns3 --plos-distance d2d
--o2i-draw link --cqi0 lowest_mcs`) unless marked otherwise. "Before the P_LOS, d2D-in and CQI-0 options" means
`--plos-distance d2d_out --o2i-draw ue --cqi0 ineligible` (the defaults of the previous version of this page), "TR
38.901 large scale" means in addition `--o2i-loss 38901 --channel-site site --sf-sigma 38901`. With
`--cqi0 ineligible` the UEs that are never scheduled have no SINR and are excluded (`cellscan` before the three options: 112 of
1680, `mimo_dft`: 46; with the TR 38.901 large scale 99 and 42, `analog_grid` 0); with the default `lowest_mcs` every UE
is scheduled. The "mean" column is the mean of the per-UE values in dB.

### 5.1 5G-LENA with and without the local changes, against VektorRAN `cellscan`

| 5G-LENA tree | n | p5 | p10 | p50 | p90 | p95 | mean | KS D vs VR |
|---|---|---|---|---|---|---|---|---|
| as shipped (1 run, 200 ms) | 210 | −32.68 | −27.47 | −2.83 | 19.29 | 26.87 | −3.37 | 0.504 |
| (a) sector fix only (stock 2x2 ports, global-frame grid) | 1680 | −7.58 | −3.38 | 10.12 | 27.97 | 33.53 | 11.25 | 0.211 |
| (a)+(b)+(c) (pathloss at 0.5 GHz) | 1680 | −0.27 | 3.78 | 19.29 | 40.84 | 45.86 | 20.59 | 0.080 |
| (a)+(b)+(c)+(d) like-for-like | 1680 | −2.09 | 2.09 | 17.84 | 39.70 | 44.34 | 19.18 | 0.054 |
| VektorRAN `cellscan` | 1680 | −6.99 | −1.98 | 17.59 | 36.56 | 40.74 | 17.62 | — |

The trees without change (d) are the files produced before it was found; they are kept because the earlier
versions of this page used them.

### 5.2 Like-for-like 5G-LENA against the VektorRAN beam models

| VektorRAN model | n | p5 | p10 | p50 | p90 | p95 | mean | KS D |
|---|---|---|---|---|---|---|---|---|
| 5G-LENA like-for-like (a)–(d), preset burst (reference) | 1680 | −2.09 | 2.09 | 17.84 | 39.70 | 44.34 | 19.18 | — |
| `cellscan` | 1680 | −6.99 (−4.90) | −1.98 (−4.07) | 17.59 (−0.26) | 36.56 (−3.15) | 40.74 (−3.60) | 17.62 (−1.56) | 0.054 |
| `mimo_dft` | 1680 | −5.11 (−3.02) | −0.49 (−2.57) | 17.46 (−0.38) | 35.35 (−4.35) | 39.68 (−4.66) | 17.63 (−1.55) | 0.053 |
| `cellscan`, before the P_LOS, d2D-in and CQI-0 options | 1568 | 1.60 (+3.69) | 4.39 (+2.31) | 19.74 (+1.89) | 36.59 (−3.12) | 41.27 (−3.07) | 20.28 (+1.10) | 0.076 |
| `mimo_dft`, before the P_LOS, d2D-in and CQI-0 options | 1634 | −0.15 (+1.94) | 3.37 (+1.28) | 19.15 (+1.30) | 35.54 (−4.16) | 39.79 (−4.55) | 19.46 (+0.28) | 0.069 |
| `cellscan`, TR 38.901 large scale | 1581 | 3.66 (+5.75) | 6.80 (+4.71) | 21.21 (+3.36) | 34.41 (−5.30) | 38.38 (−5.95) | 21.00 (+1.82) | 0.145 |
| `mimo_dft`, TR 38.901 large scale | 1638 | 0.74 (+2.83) | 5.13 (+3.05) | 20.74 (+2.89) | 34.15 (−5.55) | 38.27 (−6.07) | 20.15 (+0.97) | 0.116 |
| `analog_grid`, TR 38.901 large scale | 1680 | 6.67 (+8.76) | 12.05 (+9.97) | 29.18 (+11.34) | 42.53 (+2.82) | 44.94 (+0.60) | 27.87 (+8.69) | 0.308 |
| 5G-LENA (a)–(c), saturated traffic (diagnostic)¹ | 1680 | −7.56 (−7.29) | −2.08 (−5.86) | 19.11 (−0.18) | 40.93 (+0.09) | 46.14 (+0.28) | 19.18 (−1.41) | 0.058 |

Differences against the like-for-like reference in parentheses. ¹ Saturated row: differences against the (a)–(c)
preset-burst runs (same tree, §5.1), KS against VektorRAN `cellscan`. With 1680 samples per side, the KS test
still rejects identical distributions at D = 0.05 (asymptotic p = 0.014 for `cellscan`, 0.017 for `mimo_dft`): the
agreement is quantitative at the median, not in the tails.

The saturated campaign was run on the (a)–(c) tree: against the (a)–(c) preset-burst runs it moves the median by
−0.18 dB and the p95 by +0.28 dB (19.11 / 46.14 against 19.29 / 45.86 dB), so the traffic model does not explain
the upper tail; saturating the load makes the 5G-LENA lower tail worse instead (p5 −7.56 against −0.27 dB): with
every cell transmitting, the weak UEs see more interference and receive many more TBs, which weighs their
low-SINR TBs more. The VektorRAN runs are full buffer, i.e. saturated: once its CQI-0 UEs are scheduled
(`--cqi0 lowest_mcs`), the VektorRAN lower tail (p5 −6.99 / −5.11 dB) is close to the saturated 5G-LENA one
(−7.56 dB), and both are far below the preset-burst 5G-LENA runs (−2.09 dB). This suggests that the lower-tail
difference against the reference comes from the draining preset traffic of 5G-LENA rather than from the channel,
but it is an untested hypothesis: the saturated 5G-LENA campaign was run on the (a)–(c) tree (pathloss at 0.5 GHz),
not on the (a)–(d) reference tree. A saturated 5G-LENA campaign on (a)–(d), or a VektorRAN run with the same
20 ms burst traffic, would settle it.

Sensitivity checks on `cellscan` with the TR 38.901 large scale (2 drops, seeds 1–2; reference p5/p50/p95 =
4.45 / 21.27 / 38.03 dB): modelling all 21 cells through the cluster channel instead of the 8 strongest gives
4.12 / 21.02 / 37.65 dB, and `antenna_normalization: mean` instead of `los` gives 3.81 / 23.99 / 40.30 dB (a
shift of the centre and the upper tail, not a wider spread). The mean over the first 20 measured slots (8 drops,
TR 38.901 large scale) gives p5/p50/p95 = 2.99 / 20.32 / 38.09 dB for `cellscan` and −0.50 / 18.78 / 37.84 dB
for `mimo_dft`, close to the 1000-slot means, so the short 5G-LENA window does not explain the spread by itself.

### 5.3 The LOS-direction beam abstraction (`analog_grid`)

`analog_grid` computes the beam gain of every link (serving and interfering) from the geometric LOS direction,
on top of SISO fading. In this FR1 urban scenario (NLOS and O2I links with azimuth spreads of tens of degrees)
it overestimates the median per-UE SINR by 11.3 dB and the mean by 8.7 dB against the like-for-like 5G-LENA, and
the median by 8.0 dB / 8.4 dB against VektorRAN's own `cellscan` / `mimo_dft` models with the same (TR 38.901)
large-scale settings. The reason is the interference: without angular spread,
the side lobes of the interfering beams towards a UE are far deeper than through a multipath channel. Use the
beam-management model (`beam_management:` section) for FR2-style studies of beam procedures (sweeping, reporting,
failure and recovery, blockage), where the relative behaviour matters. For FR1 SINR, throughput or capacity
numbers with analog or hybrid beams, use the MIMO path with `stochastic_38901` fading and a beam precoder
(`cellscan_grid` or `dft_grid`).

### 5.4 The upper tail: what the gap was made of

Earlier versions of this page left a 7.5 dB gap at the p95 unresolved (5G-LENA (a)–(c) 45.86 dB against
VektorRAN `cellscan` with the TR 38.901 large scale 38.38 dB), also present with a single site. It came from four
large-scale terms, identified with single-site diagnostic runs (a link-budget print of every 5G-LENA link and the
noise-only SNR of every VektorRAN UE, then each candidate term switched on its own) and measured on the full
8-drop campaigns:

| step (8 runs / drops each) | side | p5 | p50 | p95 | Δp95 | gap at p95 |
|---|---|---|---|---|---|---|
| starting point: 5G-LENA (a)–(c) / VektorRAN TR 38.901 large scale | — | −0.27 / 3.66 | 19.29 / 21.21 | 45.86 / 38.38 | — | 7.48 |
| (d) pathloss at 4 GHz instead of 0.5 GHz (§4) | 5G-LENA | −2.09 | 17.84 | 44.34 | −1.52 | 5.96 |
| O2I loss of Tab. 7.4.3-3 (`--o2i-loss tr36873`) | VektorRAN | 3.32 | 20.80 | 37.82 | −0.56 | 6.52 |
| channel state per sector (`--channel-site sector`) | VektorRAN | 1.21 | 20.02 | 40.00 | +2.18 | 4.34 |
| σ_SF = 7 dB on every link (`--sf-sigma ns3`) | VektorRAN | 1.60 | 19.74 | 41.27 | +1.27 | 3.07 |
| LOS probability of indoor UEs from the full d2D (`--plos-distance d2d`) | VektorRAN | 1.39 | 19.37 | 40.82 | −0.45 | 3.52 |
| O2I depth d2D-in per sector (`--o2i-draw link`) | VektorRAN | 1.40 | 19.16 | 41.38 | +0.56 | 2.96 |
| CQI-0 UEs scheduled at MCS 0 (`--cqi0 lowest_mcs`) | VektorRAN | −6.99 | 17.59 | 40.74 | −0.64 | 3.60 |

The VektorRAN rows before the CQI-0 step exclude the never-scheduled UEs (σ_SF, P_LOS and d2D-in rows: 112, 114
and 137 of 1680; CQI-0 row: none). The first term is an error of the 5G-LENA example (§4 (d)); the next five are
choices of ns-3 / 5G-LENA that VektorRAN now reproduces with opt-in options. The last three steps do not close the
gap: computing the LOS probability of indoor UEs from the full d2D lowers their LOS share (O2I serving links: 54 %
against 62 % over the 8 drops, from the initial large-scale state; unpublished diagnostic) and the upper tail with it; drawing d2D-in per
sector decorrelates the O2I loss of the co-sited sectors, which, like the channel state per sector, removes part of
the co-site interference of the best indoor UEs and raises the upper tail by about as much; scheduling the CQI-0
UEs adds 137 low values to the sample, which moves every percentile down (p95 −0.64 dB, of which ≈ −0.15 dB comes
from the changed interference seen by the other UEs: the 1543 UEs scheduled in both runs shift by −0.26 dB on
average, and their own p95 goes from 41.38 to 41.23 dB). Net, these three steps change the p95 gap by +0.5 dB for `cellscan` (3.07 → 3.60 dB) and by +0.1 dB
for `mimo_dft` (4.55 → 4.66 dB); about 3.6–4.7 dB of the upper-tail gap remain unexplained. Nothing in the VektorRAN link budget was wrong: the thermal
noise (−174 dBm/Hz + 7 dB over 180 kHz), the power per RB (41 dBm over 52 PRB; 5G-LENA spreads it over 53),
the 3GPP element and the beam gain agree, and the VektorRAN SINR has no upper clamp. The channel state per sector
is the largest term: when the three sectors of a site draw their LOS state, shadowing and clusters
independently, a UE can see a co-sited sector far weaker than its own, which removes the main interferer of the
best UEs; with shared draws the co-sited sectors fade together.

The single-site diagnostic runs (unpublished; 8 runs / drops x 30 UEs, `cellscan` in VektorRAN) show the
mechanism. Per-UE SINR p5 / p50 / p95 in dB, and the noise-only SNR of the same UEs:

| single site | SINR | SNR |
|---|---|---|
| 5G-LENA (a)–(c), pathloss at 0.5 GHz | 14.23 / 31.44 / 56.32 | 33.63 / 59.73 / 97.31 |
| 5G-LENA (a)–(d) | 6.77 / 26.48 / 52.12 | 15.62 / 41.66 / 79.36 |
| VektorRAN, TR 38.901 large scale | 10.43 / 29.13 / 45.87 | 22.41 / 50.06 / 77.63 |
| VektorRAN, `--o2i-loss tr36873` | 9.86 / 28.54 / 45.88 | 17.62 / 44.30 / 77.63 |
| VektorRAN, `--o2i-loss tr36873 --channel-site sector` | 8.04 / 28.89 / 53.56 | 20.40 / 45.73 / 78.51 |

(5G-LENA SNR: the UEs of one sector, 80 values, with the other two sectors' power set to −100 dBm.) With the
pathloss at 0.5 GHz the 5G-LENA SNR is ~18 dB too high; once it is fixed the SNR of the two simulators agrees in
the upper tail (p95 79.4 against 77.6 dB) and the remaining single-site SINR gap is the co-site isolation, which
the per-sector channel state reproduces (p95 53.6 against 52.1 dB).

## 6. Residual differences

- **Upper tail (partly explained, §5.4).** After change (d) on the 5G-LENA side and the five ns-3 / 5G-LENA
  propagation choices on the VektorRAN side, the 5G-LENA p95 is 3.6 dB above `cellscan` (4.7 dB above `mimo_dft`),
  down from 7.5 dB. The two choices emulated last (LOS probability of indoor UEs from the full 2D distance,
  `ThreeGppUmaChannelConditionModel::ComputePlos`; O2I depth drawn per link) were the candidates left by the
  previous version of this page; together they change the p95 by +0.1 dB, so they do not explain the rest. No
  further difference in the large-scale model has been identified; candidates not checked are the fast-fading
  details (5G-LENA cluster channel, its update and the beam search of the CellScan on it) and the per-TB SINR of
  the 5G-LENA error-model chain.
- **Median and mean.** VektorRAN is 0.3–0.4 dB below 5G-LENA at the median and 1.6 dB below in the mean. Change (d)
  moved the 5G-LENA CDF down by 1.1–1.8 dB over its whole range (1.45 dB at the median), so the agreement at the
  median quoted by the earlier versions of this page (1.4–1.9 dB) was partly a compensation of that error. The
  mean is lower because the VektorRAN lower tail is lower (next item).
- **CQI-0 UEs and lower tail.** With `--cqi0 ineligible` (the VektorRAN default policy), 112 of the 1680 UEs with
  `cellscan` (6.7 %; 137 with the per-link O2I depth, 99 with the TR 38.901 large scale) report CQI 0 at every
  report and are never scheduled, so they had no SINR and were left out of the CDF, while every 5G-LENA UE
  received at least 28 TBs. This was not an error of the CQI table: their SINR, once scheduled, is below the CQI-1
  threshold for most of them (137 UEs over the 8 drops: median −7.56 dB, 95th percentile 3.21 dB, maximum 6.49 dB;
  derived from the published files, the empty rows of `vektorran_densea_cellscan_o2ilink.csv` joined with
  `vektorran_densea_cellscan.csv`), but the comparison left them out, which made the VektorRAN lower tail optimistic
  (the scheduled UEs started at about −8 dB). 5G-LENA maps CQI 0 to MCS 0 (`NrAmc::GetMcsFromCqi`) and its round robin
  still serves such UEs, so their TBs enter its SINR trace. The cross-simulator script now does the same by
  default (`--cqi0 lowest_mcs`, OLLA `cqi0_policy: lowest_mcs`); `compare` also reports how many rows of each file
  have no value. With every UE in the sample, the VektorRAN p5 is 3–5 dB below the preset-burst 5G-LENA runs, at
  about the level of the saturated-traffic 5G-LENA campaign (§5.2). An untested hypothesis is that the residual
  lower-tail difference comes from the traffic model (5G-LENA cells drain their 20 ms burst, so weak UEs see less
  interference later in the run); the saturated campaign is on the (a)–(c) tree (pathloss at 0.5 GHz), and a
  saturated 5G-LENA campaign on (a)–(d) or a VektorRAN burst-traffic run would test it.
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
- The default VektorRAN side of this comparison reproduces five ns-3 / 5G-LENA propagation choices that differ
  from TR 38.901 and the 5G-LENA CQI-0 policy (§2); VektorRAN's own defaults are unchanged (`channel_site: site`,
  `o2i_draw: ue`, `indoor_plos_distance: d2d_out`, Tab. 7.4.3-2 O2I loss, Tab. 7.4.1-1 σ_SF,
  `cqi0_policy: ineligible`). The saturated-traffic 5G-LENA campaign and the `analog_grid`, `max_rsrp`,
  `indoor_flag`, `topk_all` and `antnorm_mean` VektorRAN files were not re-run after these changes; `mimo_dft` was
  re-run only with all options (no step-by-step breakdown).
- An earlier version of this comparison placed the VektorRAN sites on the default lattice (ring-1 sites at
  0/60/…/300°), on which the sector hexagons do not tile (in that earlier,
  replaced campaign about 13 % of the UEs were nearer another sector's centre). All VektorRAN numbers above come from the corrected lattice.
- The 5G-LENA side depends on four local changes (§4); with the unmodified example the median differs by 20 dB
  (−2.83 against 17.59 dB).
