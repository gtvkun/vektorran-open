# Cross-simulator comparison with Simu5G (TR 38.901 UMa, 21 cells)

This page compares VektorRAN with a second independent open-source system-level simulator, Simu5G 1.9.0 (an
OMNeT++ / INET model of 5G NR, LGPL), on one scenario that both can express: a 21-cell TR 38.901 Urban Macro
deployment at 2 GHz with 10 MHz (52 RBs) per cell, five static UEs per sector at the **same positions in both
simulators**, the same antenna pattern and the same link budget. Three per-UE quantities are compared over 6 drops
(630 UEs): the wideband downlink SINR, the SINR of the received transport blocks and the MAC throughput, for
proportional fair, max-C/I and round robin scheduling.

**Short answer.** With the same positions and a deterministic channel (every link LOS, no shadowing, no fading)
the two simulators give the same per-UE SINR to 0.0004 dB for all 630 UEs, and the same serving cells: the TR 38.901
UMa pathloss, the antenna pattern, the noise and the interference sum agree exactly. With random LOS states and
shadowing (drawn independently by each simulator) the SINR CDFs agree within 0.1–1.1 dB (KS D = 0.079), about the
spread between sets of 6 drops of one simulator; with per-RB Jakes fading within 0.3–0.7 dB (KS D = 0.051,
p = 0.38). Throughput differs by the link abstraction: without fading VektorRAN delivers 18 % more with
proportional fair (KS D = 0.22) and 11 % more with max-C/I; with fading and one CQI for the band the Simu5G error
model (product of per-RB BLERs) makes almost every first transmission fail, and its throughput drops to a quarter
of VektorRAN's. Simu5G's deficit round robin serves only a few hundred bytes per UE and TTI with these settings and
is not comparable. No VektorRAN engine change was needed.

## 1. Purpose and scope

The 5G-LENA comparison ([Cross-simulator (5G-LENA)](cross_sim_5glena.md)) checks the SINR on a dense 4 GHz scenario
with a 3D stochastic channel. Simu5G models the radio channel at a different level of detail (pathloss, LOS
state, log-normal shadowing and a Jakes fast-fading gain per RB, no spatial channel) and has its own link
abstraction, AMC and schedulers, so it tests other parts of VektorRAN: the large-scale model, the SINR bookkeeping
with full-load interference, and how link adaptation and scheduling turn SINR into throughput. All scripts and
templates are in this repository; nothing of Simu5G is redistributed.

## 2. Setup

| item | value |
|---|---|
| simulators | VektorRAN (this repository); Simu5G 1.9.0 on OMNeT++ 6.5.0 and INET 4.7.0, Cmdenv, WSL 2 (Ubuntu) |
| VektorRAN side | `scripts/cross_sim_simu5g.py run` (catalog scenario `3gpp_uma` with overrides) |
| Simu5G side | `scripts/cross_sim_simu5g.py gen` writes the case (network `VrHexNetwork.ned`, one ini per drop from `validation/reference/simu5g/base.ini`), `run_cases.sh` runs it, `parse` reads the exported scalars |
| comparison | `scripts/cross_sim_simu5g.py compare`: percentiles 5/10/50/90/95, mean and the two-sample Kolmogorov-Smirnov statistic of the per-UE values of all drops |
| drops | 6 (VektorRAN seeds 1–6, Simu5G `seed-set` 0–5), 105 UEs each |
| duration | 2 s per drop, the first 0.2 s are warm-up (VektorRAN: 2000 slots, 200 warm-up slots) |
| data | `validation/results/cross_sim_simu5g/` (per-UE CSVs of both simulators, comparison JSONs, CDF plots) |

Reproduction commands and versions: `validation/reference/simu5g/README.md`.

### Quantities

* **Wideband SINR** (`wb_sinr_db`): the mean in dB over the 52 RBs of the per-RB SINR with every cell
  transmitting, averaged over the CQI reports of the UE. Simu5G: `measuredSinrDl:mean` of the UE receiver (it is
  computed when the CQI is computed, every 6 ms, against the interference of every other gNB). VektorRAN: the same
  dB mean of the per-RB SINR with all cells active, sampled every 6 slots.
* **Received SINR** (`rx_sinr_db`): the dB mean over the allocated RBs of a received transport block, averaged
  over the TBs. Simu5G: `rcvdSinrDl:mean`. VektorRAN: the same over the RBs of each scheduled TB.
* **Throughput** (`throughput_mbps`): MAC bytes delivered to the upper layer after the warm-up, divided by the
  measured time. Simu5G: `sentPacketToUpperLayer:sum(packetBytes)` of the UE MAC; VektorRAN: the served bits of
  the slot report. The per-cell sum (`cell_throughput_mbps`) is compared too.
* **First-transmission BLER** (`bler_1st`): Simu5G `harqErrorRate_1st_Dl:mean`; VektorRAN NACKs over first
  transmissions.

The mean of dB values is used on both sides because it is what Simu5G records; it is lower than the dB value of
the linear mean.

## 3. Parameter mapping

Status: **match** = same model and values; **partial** = same intent, different implementation detail;
**mismatch** = different model.

| quantity | Simu5G setting | VektorRAN setting | status |
|---|---|---|---|
| layout | 21 `gNodeB` placed at the positions written by `gen` (7 sites x 3 sectors, ISD 500 m, height 25 m), cells of a site share `site`, `txAngle` = boresight 30/150/270° | `deployment: hex_38901`, `n_rings: 1`, `isd_m: 500`, `h_bs_m: 25`, no wrap-around | match |
| UEs | 105 `NrUe` at the VektorRAN positions of the drop, 1.5 m, outdoor; `LinearMobility` at 1 mm/s (the `distance` statistic is only recorded on a mobility update), i.e. at most 2 mm of drift | 5 UEs per sector, `ue_drop: per_cell`, min. 2D distance 35 m, `h_ut_m: 1.5`, `indoor_ratio: 0`, static | match |
| carrier | numerology 0, 2 GHz, 52 RBs | `numerology: 0`, `fc_ghz: 2`, `bandwidth_mhz: 10` (52 RBs) | match |
| pathloss / LOS | `Tr38901` channel model, `URBAN_MACROCELL`, `dynamicLos = true` (the default is every link NLOS) | `pathloss: tr38901`, `los: tr38901` (UMa) | match |
| LOS state and shadowing | drawn per site and UE (shared by the sectors of a site), i.i.d. between links, σ 4 / 6 dB | `shadowing: iid` (per site and UE), σ 4 / 6 dB | match, different realizations |
| BS antenna | `ANISOTROPIC`: horizontal 12(φ/65°)² and vertical 12((θ−90°)/65°)² dB, each capped at 30 dB, sum capped at 30 dB, no tilt, gain 8 dBi (the default is 18 dBi) | `antenna: tr38901_element`, 65° / 65°, SLA 30 dB, A_max 30 dB, 8 dBi, `mech_downtilt_deg: 0` | match |
| UE antenna / losses | 0 dBi, `cableLoss = 0` (the default is 2 dB), noise figure 7 dB | isotropic, no losses, `ue_noise_figure_db: 7` | match |
| transmit power | `eNodeBTxPower = 46dBm`, spread evenly over the RBs | `bs_tx_power_dbm: 46` / 52 RBs | match |
| noise | `thermalNoise` fixed to −174 dBm/Hz over 52 x 180 kHz = −104.29 dBm (the default is −104.5 dBm) plus the noise figure | −174 dBm/Hz + 10 log10(180 kHz) + NF per RB | match |
| interference | `downlinkInterference = true`: every other gNB that transmits on the RB (all of them when every cell is backlogged and uses the whole band), pathloss + shadowing only | every cell on every RB | match for `PF*` / `MAXCI*` with `AVG_CQI`; partial otherwise (§5.3, §5.5) |
| fast fading | Jakes, 6 paths, one gain per RB and link, frozen at zero speed; the interferers are not faded | script-local component `cross_sim_serving_rb_iid`: the same 6-phasor gain per RB, drawn once, on the serving link only; the interferers unfaded | match (`*` runs); `_FLAT` / `--fading none`: no fading on either side |
| association | strongest received power at start (`dynamicCellAssociation`), no handover | `rrm.association: max_rx_power` | match, but the shadowing realizations differ, so 35–37 % of the UEs are served by another cell |
| CQI feedback | every 6 ms, 1 ms delay, all bands; `pilotMode = AVG_CQI` (one CQI for the whole band) or `ROBUST_CQI` (the default: the integer mean of the band CQIs, only the bands at or above it are usable) | `phy.csi: cqi`, period 6, delay 1, `report_subband: false` (wideband), or `true` for the `ROBUST` comparison | partial |
| MCS / CQI tables | NR AMC, 256QAM tables | `cqi_table: 2`, `mcs_table: 2` | match |
| link abstraction | LTE BLER curves per CQI, the per-RB BLERs multiplied over the allocated RBs, CQI chosen for BLER 0.01 | MIESM effective SINR over the TB, NR tables, OLLA towards first-transmission BLER 0.1 | **mismatch** |
| HARQ | 5 processes, up to 3 retransmissions; the BLER of a retransmission is the first-transmission BLER x 0.2 per retransmission | NR HARQ with incremental redundancy, up to 4 transmissions | mismatch |
| PF | `LtePf`: score = bytes per block / past rate, the best UE gets all its usable blocks; `pfAlpha = 0.01` (average over ~100 TTIs; the default 0.95 is close to max-C/I) | `proportional_fair`, `tc_slots: 100` | partial |
| max-C/I, RR | `MAXCI`, `DRR` (deficit round robin) | `max_ci`, `round_robin` | partial |
| traffic | CBR, 4000 B every 1.07 ms (30 Mbit/s per UE; 60 Mbit/s for `MAXCI*`), never reached: every UE stays backlogged | `traffic: full_buffer` | partial |

VektorRAN changes for this comparison: **none** in the engine. The serving-link fading is a component registered
by the script itself; all other settings are existing options.

## 4. Configurations

| Simu5G config | VektorRAN run | what it tests |
|---|---|---|
| `PF_DET` | `--deterministic` (`los: always_los`, `shadowing: none`, no fading) | the link budget alone: same channel on both sides, compared UE by UE |
| `PF_FLAT`, `MAXCI_FLAT`, `DRR_FLAT` | `--fading none` | large-scale model and SINR with random LOS / shadowing; one CQI for the band |
| `PF` | `--fading jakes6` | the same plus per-RB fast fading; one CQI for the band |
| `PF_ROBUST`, `MAXCI_ROBUST`, `DRR_ROBUST` | `--fading jakes6 --subband` | the Simu5G default band selection against VektorRAN sub-band CQI |

## 5. Results

All numbers: 6 drops x 105 UEs (630 UEs, 126 cell samples), per-UE values after the warm-up. "S5G / VR" =
Simu5G / VektorRAN; KS D is the two-sample Kolmogorov-Smirnov statistic with its asymptotic p-value. The per-UE
CSVs, the comparison JSONs (`compare_<config>.json`, with the paired differences) and the CDF plots are in
`validation/results/cross_sim_simu5g/`.

### 5.1 Deterministic link budget (`PF_DET`)

Every link LOS, no shadowing, no fast fading: both simulators see the same channel, so the UEs can be compared one
by one. All 630 UEs are served by the same cell in both simulators, and the per-UE wideband SINR agrees to
**0.0004 dB** (the rounding of the CSV files) for every UE: the TR 38.901 UMa LOS pathloss, the antenna pattern,
the 3D geometry, the noise and the full-load interference sum are the same. The throughput of the same UEs differs
by the link abstraction alone: VektorRAN is 0.38 Mbit/s higher on average (median per-UE ratio 1.29), with a
mean first-transmission BLER of 0.092 in Simu5G and 0.086 in VektorRAN, reached differently (Simu5G: 0 for most UEs and up to 0.76 at the cell
edge; VektorRAN: 0.03–0.12 for every UE through OLLA).

### 5.2 Random LOS and shadowing, no fast fading (`PF_FLAT`)

![CDF of the per-UE wideband SINR, received SINR, UE and cell throughput (PF_FLAT)](assets/cross_sim_simu5g_pf_flat.png)

The LOS states and shadowing are drawn independently by each simulator, so the comparison is distributional; 37 %
of the UEs end up on another cell. The SINR CDFs agree within 0.1–0.2 dB at p90 / p95 and within 0.7–1.1 dB at
p5–p50 (KS D = 0.079, p = 0.036). The 6-drop sample itself spreads that much: four other sets of 6 VektorRAN drops
(seeds 101, 201, 301, 401) give medians of 7.1–7.7 dB and means of 8.7–9.1 dB, against 7.95 / 9.41 dB for the
seeds 1–6 used here and 6.87 / 8.61 dB for Simu5G. The remaining offset is therefore about 0.3–0.6 dB, at the edge
of the sampling spread. VektorRAN delivers 18 % more throughput (mean 3.75 vs 3.17 Mbit/s per UE, 394 vs 333 Mbit/s
per drop), mostly in the lower half of the cells (cell p5 9.1 vs 5.2 Mbit/s, equal p95): Simu5G picks the CQI for
BLER 0.01 and reaches a mean first-transmission BLER of 0.049, VektorRAN's OLLA targets 0.1 (0.093 reached).

### 5.3 With fast fading (`PF`, `PF_ROBUST`)

**SINR.** With one Jakes gain per RB on the serving link, the wideband SINR (dB mean over the RBs) agrees to
0.3–0.7 dB at every percentile (KS D = 0.051, p = 0.38): the dB mean of a 6-phasor Jakes gain is the same in both.

**Throughput with one CQI for the band (`PF`).** Simu5G collapses: first-transmission BLER 0.996, 85 Mbit/s per
drop against 322 Mbit/s in VektorRAN. Simu5G gives a TB the product of the per-RB success probabilities of the LTE
curves at the CQI of the whole band; with 52 independently faded RBs some RB is always deep in a fade, so the first
transmission almost always fails and the data gets through only on retransmissions (whose BLER is reduced by 0.2
per retransmission). VektorRAN maps the per-RB SINRs to one effective SINR (MIESM), which is the usual system-level
abstraction for a TB spread over a frequency-selective channel. This is a property of the Simu5G error model in
this configuration, not a channel difference.

**Simu5G default band selection (`PF_ROBUST` against VektorRAN sub-band CQI).** Simu5G restricts a UE to the
bands at or above its mean CQI and leaves blocks unused, so its cells are not fully loaded. Simu5G counts as
interferers on an RB only the cells that transmitted on it (its wideband SINR in `DRR_FLAT`, §5.5, reaches 54 dB),
so its wideband SINR median is 1.9 dB above the `PF` value, while the VektorRAN wideband SINR is by definition the
full-load value. The received SINR agrees to −1.6…+1.7 dB (KS D = 0.076, p = 0.05); 23 Simu5G UEs never received a
TB. Throughput: 223 vs 380 Mbit/s per drop, Simu5G BLER 0.23 (from 0 to 0.99 between UEs) against 0.10.

### 5.4 Max-C/I (`MAXCI_FLAT`)

Same SINR sample as `PF_FLAT` (the Simu5G draws depend only on the drop seed). Cell throughput is close at the
median (36.2 vs 37.9 Mbit/s) and VektorRAN is 11 % higher in total (751 vs 676 Mbit/s per drop). In both most UEs
get nothing (p50 = 0), but VektorRAN serves exactly one UE per cell (126 of 630), Simu5G about two (282 of 630),
so the received SINR is 6 dB lower at the median in Simu5G (14.6 vs 20.9 dB). Why Simu5G gives blocks to a second
UE while the best one is backlogged was not investigated (candidates: the HARQ process limit, segmentation of the
4000-byte SDUs).

### 5.5 Round robin (`DRR_FLAT`, `DRR_ROBUST`)

Not comparable. Simu5G's DRR scheduler serves only a few hundred bytes per UE and TTI with these settings (its
quantum is derived from fixed internal values, not from an ini parameter): 0.67 Mbit/s per UE and 70 Mbit/s per
drop against 394 Mbit/s in VektorRAN. Most RBs stay empty, so the measured wideband SINR is close to the
interference-free value (median 26.8 dB, up to 54 dB), the CQI is optimistic for the TTIs in which the neighbours
do transmit, and the BLER reaches 0.47. VektorRAN's `round_robin` gives the whole band to one UE per slot in turn.
`DRR_ROBUST` behaves the same way (61 vs 322 Mbit/s per drop, Simu5G BLER 0.73).

### 5.6 All configurations

Percentiles and mean of the per-UE (per-cell for `cell_throughput_mbps`) values, units dB or Mbit/s.

| Simu5G config | VektorRAN run | metric | p5 S5G / VR | p50 S5G / VR | p95 S5G / VR | mean S5G / VR | KS D (p) |
|---|---|---|---|---|---|---|---|
| `PF_FLAT` | `vr_pf_flat` | wb_sinr_db | -1.82 / -1.13 | 6.87 / 7.95 | 24.96 / 25.16 | 8.61 / 9.41 | 0.079 (0.036) |
| `PF_FLAT` | `vr_pf_flat` | rx_sinr_db | -1.82 / -1.13 | 6.87 / 7.95 | 24.96 / 25.16 | 8.61 / 9.41 | 0.079 (0.036) |
| `PF_FLAT` | `vr_pf_flat` | throughput_mbps | 0.23 / 0.55 | 1.93 / 2.64 | 9.23 / 10.34 | 3.17 / 3.75 | 0.219 (9.7e-14) |
| `PF_FLAT` | `vr_pf_flat` | cell_throughput_mbps | 5.16 / 9.08 | 14.87 / 18.33 | 31.26 / 31.05 | 15.86 / 18.77 | 0.222 (0.0032) |
| `PF` | `vr_pf` | wb_sinr_db | -3.87 / -3.38 | 5.24 / 5.53 | 22.17 / 22.75 | 6.50 / 7.07 | 0.051 (0.38) |
| `PF` | `vr_pf` | rx_sinr_db | -3.87 / -3.38 | 5.24 / 5.53 | 22.17 / 22.75 | 6.50 / 7.07 | 0.051 (0.38) |
| `PF` | `vr_pf` | throughput_mbps | 0.00 / 0.43 | 0.28 / 2.15 | 3.29 / 8.72 | 0.81 / 3.06 | 0.495 (1.7e-68) |
| `PF` | `vr_pf` | cell_throughput_mbps | 0.51 / 7.16 | 3.39 / 14.75 | 9.07 / 25.41 | 4.04 / 15.31 | 0.833 (1e-39) |
| `PF_ROBUST` | `vr_pf_subband` | wb_sinr_db | -2.95 / -3.38 | 7.15 / 5.53 | 23.84 / 22.75 | 8.31 / 7.07 | 0.067 (0.12) |
| `PF_ROBUST` | `vr_pf_subband` | rx_sinr_db | -2.15 / -1.20 | 9.72 / 8.12 | 25.56 / 24.36 | 10.44 / 9.46 | 0.076 (0.051) |
| `PF_ROBUST` | `vr_pf_subband` | throughput_mbps | 0.04 / 0.56 | 1.16 / 2.64 | 6.91 / 10.04 | 2.12 / 3.62 | 0.337 (7.5e-32) |
| `PF_ROBUST` | `vr_pf_subband` | cell_throughput_mbps | 3.67 / 8.99 | 10.08 / 17.43 | 20.10 / 28.92 | 10.62 / 18.11 | 0.516 (1.8e-15) |
| `MAXCI_FLAT` | `vr_maxci_flat` | wb_sinr_db | -1.82 / -1.13 | 6.87 / 7.95 | 24.96 / 25.16 | 8.61 / 9.41 | 0.079 (0.036) |
| `MAXCI_FLAT` | `vr_maxci_flat` | rx_sinr_db | 2.56 / 9.39 | 14.65 / 20.94 | 25.73 / 26.23 | 14.61 / 19.53 | 0.299 (2.2e-07) |
| `MAXCI_FLAT` | `vr_maxci_flat` | throughput_mbps | 0.00 / 0.00 | 0.00 / 0.00 | 38.49 / 44.51 | 6.44 / 7.16 | 0.248 (1.9e-17) |
| `MAXCI_FLAT` | `vr_maxci_flat` | cell_throughput_mbps | 10.88 / 16.07 | 36.20 / 37.89 | 46.19 / 51.22 | 32.19 / 35.78 | 0.230 (0.002) |
| `DRR_FLAT` | `vr_rr_flat` | wb_sinr_db | 1.04 / -1.13 | 26.75 / 7.95 | 54.20 / 25.16 | 26.45 / 9.41 | 0.516 (2.8e-74) |
| `DRR_FLAT` | `vr_rr_flat` | rx_sinr_db | 0.23 / -1.13 | 10.32 / 7.95 | 27.10 / 25.16 | 11.84 / 9.41 | 0.111 (0.00075) |
| `DRR_FLAT` | `vr_rr_flat` | throughput_mbps | 0.47 / 0.56 | 0.61 / 2.67 | 1.05 / 10.29 | 0.67 / 3.75 | 0.811 (5.3e-183) |
| `DRR_FLAT` | `vr_rr_flat` | cell_throughput_mbps | 1.64 / 9.08 | 3.16 / 18.15 | 5.29 / 30.99 | 3.34 / 18.76 | 0.984 (3.2e-55) |
| `DRR_ROBUST` | `vr_rr_subband` | wb_sinr_db | 15.64 / -3.38 | 28.09 / 5.53 | 50.02 / 22.75 | 29.97 / 7.07 | 0.781 (1.1e-169) |
| `DRR_ROBUST` | `vr_rr_subband` | rx_sinr_db | -0.13 / -3.38 | 11.05 / 5.53 | 36.32 / 22.75 | 13.36 / 7.07 | 0.246 (3.2e-17) |
| `DRR_ROBUST` | `vr_rr_subband` | throughput_mbps | 0.47 / 0.44 | 0.53 / 2.16 | 0.84 / 8.68 | 0.58 / 3.06 | 0.741 (6.5e-153) |
| `DRR_ROBUST` | `vr_rr_subband` | cell_throughput_mbps | 1.46 / 7.20 | 2.68 / 14.73 | 5.16 / 25.37 | 2.90 / 15.32 | 0.952 (9.5e-52) |
| `PF_DET` | `vr_pf_det` | wb_sinr_db | -3.05 / -3.05 | 3.72 / 3.72 | 15.61 / 15.61 | 5.08 / 5.08 | 0.002 (1) |
| `PF_DET` | `vr_pf_det` | rx_sinr_db | -3.05 / -3.05 | 3.72 / 3.72 | 15.61 / 15.61 | 5.08 / 5.08 | 0.002 (1) |
| `PF_DET` | `vr_pf_det` | throughput_mbps | 0.25 / 0.47 | 1.36 / 1.56 | 5.35 / 5.58 | 1.87 / 2.25 | 0.306 (1.8e-26) |
| `PF_DET` | `vr_pf_det` | cell_throughput_mbps | 2.36 / 4.60 | 8.32 / 10.15 | 20.40 / 21.28 | 9.35 / 11.23 | 0.198 (0.012) |

| Simu5G config | VektorRAN run | sum throughput per drop S5G / VR [Mbit/s] | mean 1st-tx BLER S5G / VR |
|---|---|---|---|
| `PF_FLAT` | `vr_pf_flat` | 333.1 / 394.1 | 0.049 / 0.093 |
| `PF` | `vr_pf` | 84.8 / 321.5 | 0.996 / 0.099 |
| `PF_ROBUST` | `vr_pf_subband` | 223.0 / 380.2 | 0.234 / 0.100 |
| `MAXCI_FLAT` | `vr_maxci_flat` | 675.9 / 751.4 | 0.011 / 0.076 |
| `DRR_FLAT` | `vr_rr_flat` | 70.1 / 393.9 | 0.472 / 0.092 |
| `DRR_ROBUST` | `vr_rr_subband` | 61.0 / 321.7 | 0.729 / 0.098 |
| `PF_DET` | `vr_pf_det` | 196.3 / 235.7 | 0.092 / 0.086 |

### 5.7 Runtime

Simu5G (Cmdenv, express mode, 3 runs in parallel in a 3.7 GB WSL 2 VM on a host under memory pressure, so these are
upper bounds): 180–300 s per 2-s drop for `PF*` / `DRR*` (90–150 s per simulated second), 960 s for `MAXCI_FLAT`
(the queues of the 60 Mbit/s CBR flows grow without limit; 1.2 GB per run), 39 s for the 0.5-s `PF_DET` drop;
350–1190 MB per run. VektorRAN (one process on the Windows host, NumPy backend): 8.6–11.5 s per simulated second
(17–23 s per drop) plus a 4 s build. Per-run times are in `simu5g_runtime.csv` and `vr_<run>.json`.

## 6. Differences that remain

| difference | effect here |
|---|---|
| link abstraction (LTE BLER curves, per-RB BLER product, CQI for BLER 0.01; MIESM + OLLA 0.1) | +18 % VektorRAN throughput without fading; Simu5G collapses with fading and a wideband CQI (§5.3) |
| HARQ (5 processes, BLER x 0.2 per retransmission; NR IR, 4 transmissions) | part of the throughput gap; not separated |
| interference from the cells that transmit on the RB (Simu5G) vs every cell on every RB (VektorRAN wideband SINR) | identical when all cells are backlogged and use the whole band (`PF*`, `MAXCI*` with `AVG_CQI`); differs for `ROBUST` and `DRR` |
| independent LOS / shadowing realizations | distributional comparison only; 35–37 % of the UEs on another cell |
| max-C/I serves ~2 UEs per cell in Simu5G, 1 in VektorRAN | received SINR 6 dB lower in Simu5G |
| DRR quantum (Simu5G) | round robin not comparable |
| CBR 30 / 60 Mbit/s (Simu5G) vs full buffer | none on the rates (no UE reaches 90 % of the offered rate); memory and runtime of Simu5G grow with the queues |
| UE drift of 1 mm/s (Simu5G) | none (≤ 2 mm) |

## 7. Limitations

* 6 drops; the 6-drop sampling spread of the SINR median is about 0.8 dB (§5.2).
* `MAXCI_ROBUST` was not run: three 1.2 GB Simu5G runs did not fit in the memory of the test machine.
* Downlink only, one carrier, no MIMO, no mobility; only Simu5G's pathloss / shadowing / Jakes channel.
* The serving cell of a Simu5G UE is inferred from its recorded distance (site) and the boresight closest to the
  UE azimuth (sector); no inference was ambiguous.
* Uplink, handover, QoS and the Simu5G multi-band schedulers were not compared.
