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
shadowing (drawn independently by each simulator) the SINR CDFs agree within 0.1–1.1 dB, about the spread between
sets of 6 drops of one simulator, although the KS test still rejects equality at 5 % (D = 0.079, p = 0.036); with
per-RB Jakes fading within 0.3–0.7 dB (KS D = 0.051). Throughput differs by the link abstraction: VektorRAN delivers
18–20 % more with proportional fair without fading (Simu5G uses 18 % more resource elements per RB but a much more
conservative CQI) and 4 % more with max-C/I (UE throughput KS D = 0.046); with fading, Simu5G's default band
selection against VektorRAN's sub-band CQI gives 219 vs 380 Mbit/s per drop. Two Simu5G cases are documented but
not used as evidence: a full-band allocation on a static faded channel, where the Simu5G error model loses most TBs
at every attempt, and its deficit round robin, whose fixed 160-byte quantum leaves most RBs empty. No VektorRAN
engine change was needed.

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
| interference | `downlinkInterference = true`: every other gNB that transmits on the RB (all of them when every cell is backlogged and uses the whole band), pathloss + shadowing only | every cell on every RB | match when every cell fills the band (all configs here except `DRR*`); partial otherwise (§5.5) |
| fast fading | Jakes, 6 paths, one gain per RB and link, frozen at zero speed; the interferers are not faded | script-local component `cross_sim_serving_rb_iid`: the same 6-phasor gain per RB, drawn once, on the serving link only; the interferers unfaded | match (`*` runs); `_FLAT` / `--fading none`: no fading on either side |
| association | strongest received power at start (`dynamicCellAssociation`), no handover | `rrm.association: max_rx_power` | match, but the shadowing realizations differ, so 35–37 % of the UEs are served by another cell |
| CQI feedback | every 6 ms, 1 ms delay, all bands; `pilotMode = AVG_CQI` (one CQI for the whole band) or `ROBUST_CQI` (the default: the integer mean of the band CQIs, only the bands at or above it are usable) | `phy.csi: cqi`, period 6, delay 1, `report_subband: false` (wideband), or `true` for the `ROBUST` comparison | partial |
| MCS / CQI tables | NR AMC, 256QAM tables | `cqi_table: 2`, `mcs_table: 2` | match |
| link abstraction | LTE BLER curves indexed by CQI; the per-RB BLERs are multiplied over the allocated RBs; the CQI is the highest with per-RB BLER ≤ 0.001 (`targetBler` of the gNB PHY, default; the `targetBler` of the channel model is not used), i.e. about 5 % for a 52-RB TB; the CQI index is then used on the NR 256QAM tables; if any allocated RB is below the curves the TB is lost at every attempt | MIESM effective SINR over the TB, NR tables, OLLA towards first-transmission BLER 0.1 | **mismatch** |
| resource elements per RB | 156 (`NrAmc`: 12 x 14 − 1 = 167, capped at 156) | 132 (`n_re_per_rb`: 12 x 12 minus 12 DMRS, TS 38.214 §5.1.3.2) | mismatch (favours Simu5G by 18 %) |
| HARQ | `harqProcesses = 16` (the Simu5G NR default is 5), up to 3 retransmissions; the BLER of a retransmission is the first-transmission BLER x 0.2 per retransmission (not for a TB lost by the rule above) | 16 processes, NR HARQ with incremental redundancy, up to 4 transmissions | processes match; combining mismatch |
| PF | `LtePf`: score = bytes per block / past rate, the best UE gets all its usable blocks; `pfAlpha = 0.01` (average over ~100 TTIs; the default 0.95 is close to max-C/I) | `proportional_fair`, `tc_slots: 100` | partial |
| max-C/I, RR | `MAXCI` (rate from the integer CQI); `DRR` (deficit round robin with a fixed 160-byte quantum) | `max_ci`, `round_robin` | partial (max-C/I); mismatch (RR) |
| traffic | CBR, 4000 B every 1.07 ms (30 Mbit/s per UE; 60 Mbit/s for `MAXCI*`), never reached: every UE stays backlogged | `traffic: full_buffer` | partial |

VektorRAN changes for this comparison: **none** in the engine. The serving-link fading is a component registered
by the script itself; all other settings are existing options.

## 4. Configurations

| Simu5G config | VektorRAN run | what it tests |
|---|---|---|
| `PF_DET` | `--deterministic` (`los: always_los`, `shadowing: none`, no fading) | the link budget alone: same channel on both sides, compared UE by UE |
| `PF_FLAT`, `MAXCI_FLAT`, `DRR_FLAT` | `--fading none` | large-scale model and SINR with random LOS / shadowing; one CQI for the band |
| `PF` | `--fading jakes6` | the same plus per-RB fast fading, one CQI for the band: SINR only (the Simu5G throughput is pathological, §5.3) |
| `PF_ROBUST`, `MAXCI_ROBUST`, `DRR_ROBUST` | `--fading jakes6 --subband` | the Simu5G default band selection against VektorRAN sub-band CQI (the main fading pair) |

## 5. Results

All numbers: 6 drops x 105 UEs (630 UEs, 126 cell samples), per-UE values after the warm-up. "S5G / VR" =
Simu5G / VektorRAN; KS D is the two-sample Kolmogorov-Smirnov statistic with its asymptotic p-value. The per-UE
CSVs, the comparison JSONs (`compare_<config>.json`, with the paired differences) and the CDF plots are in
`validation/results/cross_sim_simu5g/`.

### 5.1 Deterministic link budget (`PF_DET`)

Every link LOS, no shadowing, no fast fading: both simulators see the same channel, so the UEs can be compared one
by one. All 630 UEs are served by the same cell in both simulators, and the per-UE wideband SINR agrees to
**0.0004 dB** (the rounding of the CSV files) for every UE: the TR 38.901 UMa LOS pathloss, the antenna pattern,
the 3D geometry, the noise and the full-load interference sum are the same.

The throughput of the same UEs differs by the link abstraction alone: VektorRAN delivers 236 against 196 Mbit/s per
drop (median per-UE ratio 1.28, p5–p95 0.97–2.82). The first-transmission BLER is 0.091 (Simu5G) and 0.086
(VektorRAN) on average, reached differently: in Simu5G it is 0 for most UEs (median 0), 0.77 at the p95 and up to
1.0 (43 UEs above 0.5, all at low SINR); in VektorRAN it is 0.033–0.118 between p5 and p95 (OLLA), with one UE at 1.0
(at −7 dB) and one at 0.41. The gap decomposes into two opposite effects:

* **Resource elements**: Simu5G computes the transport block on 156 RE per RB, VektorRAN on 132 (12 DMRS RE per RB
  removed), which favours Simu5G by 18 % at the same MCS.
* **CQI selection**: Simu5G picks the highest CQI whose LTE BLER curve gives a per-RB BLER ≤ 0.001 (≈ 5 % for 52 RBs)
  and uses that index on the NR 256QAM tables, while VektorRAN's OLLA aims at a TB BLER of 0.1 on the NR MCS table.
  The table shows the result by SINR bin: at the same SINR, Simu5G uses a spectral efficiency 20–60 % lower
  (more at low SINR), which outweighs the RE advantage; the HARQ combining hardly matters here (first-transmission
  BLER ≈ 0 for most Simu5G UEs).

| SINR bin [dB] | UEs | Simu5G mean CQI (eff.) | VR mean MCS (eff.) | tput S5G / VR [Mbit/s] | BLER S5G / VR |
|---|---|---|---|---|---|
| -10 to 0 | 148 | 1.0 (0.15) | 1.3 (0.38) | 0.28 / 0.59 | 0.356 / 0.065 |
| 0 to 3 | 138 | 1.9 (0.38) | 3.0 (0.88) | 0.59 / 1.11 | 0.015 / 0.084 |
| 3 to 6 | 97 | 3.0 (0.88) | 4.8 (1.48) | 1.37 / 1.75 | 0.001 / 0.087 |
| 6 to 10 | 91 | 4.5 (1.91) | 8.7 (2.41) | 2.63 / 2.83 | 0.003 / 0.101 |
| 10 to 14 | 93 | 6.1 (2.41) | 13.2 (3.32) | 3.70 / 4.19 | 0.018 / 0.100 |
| 14 to 30 | 63 | 8.2 (3.32) | 17.2 (4.52) | 5.38 / 5.68 | 0.008 / 0.100 |

(Mean CQI / MCS index of the UEs of the bin; in brackets the spectral efficiency Qm·R [bit/RE] of the rounded mean
index in the 38.214 CQI table 2 / MCS table 2, from `vektorran.phy.tables`. Simu5G: `averageCqiDl`; VektorRAN: the
mean MCS of the first transmissions, column `mcs_mean` of `vr_pf_det.csv`.)

### 5.2 Random LOS and shadowing, no fast fading (`PF_FLAT`)

![CDF of the per-UE wideband SINR, received SINR, UE and cell throughput (PF_FLAT)](assets/cross_sim_simu5g_pf_flat.png)

Each simulator draws the LOS states and the shadowing itself; Simu5G draws them per link on demand and offers no
way to impose given values (`fixedLos` only makes every link LOS or every link NLOS), so the comparison is
distributional, and 37 % of the UEs end up on another cell. The SINR CDFs agree within 0.1–0.2 dB at p90 / p95 and
within 0.7–1.1 dB at p5–p50; the KS test rejects equality at the 5 % level (D = 0.079, p = 0.036). The 6-drop
sample itself spreads that much: four other sets of 6 VektorRAN drops (seeds 101, 201, 301, 401) give medians of
7.1–7.7 dB and means of 8.7–9.1 dB, against 7.95 / 9.41 dB for the seeds 1–6 used here and 6.87 / 8.61 dB for
Simu5G. The remaining offset is therefore about 0.3–0.6 dB, at the edge of the sampling spread. The Simu5G draws
depend only on the drop seed, so all Simu5G configs of a drop (`PF_FLAT`, `PF`, `MAXCI_FLAT`, ...) share the same
LOS states and shadowing: their SINR samples are not independent evidence.

VektorRAN delivers 18 % more throughput (mean 3.75 vs 3.17 Mbit/s per UE, 394 vs 333 Mbit/s per drop), mostly in
the lower half of the cells (cell p5 9.1 vs 5.2 Mbit/s, equal p95), for the reasons of §5.1; the Simu5G mean
first-transmission BLER is 0.049, close to the 1 − 0.999^52 ≈ 0.05 of its per-RB target, VektorRAN's 0.093.

### 5.3 With fast fading (`PF_ROBUST`, and the pathological `PF`)

With one Jakes gain per RB on the serving link, the full-load wideband SINR (dB mean over the RBs) agrees to
0.3–0.7 dB at every percentile in `PF` (KS D = 0.051, p = 0.38): the dB mean of a 6-phasor Jakes gain is the same in
both simulators.

**Main fading pair: `PF_ROBUST` against VektorRAN with sub-band CQI.** Simu5G's default band selection restricts a
UE to the bands at or above its mean CQI; with 16 HARQ processes the cells still fill the band, so its wideband SINR
is the full-load value (median 5.26 dB, against 5.24 dB in `PF`) and agrees with VektorRAN within 0.3–0.7 dB
(KS D = 0.051, p = 0.38). The received SINR agrees within −0.6…+2.5 dB (KS D = 0.148), VektorRAN being higher in the
lower tail (p10 +2.5 dB); 6 Simu5G UEs never received a TB. Throughput: 219 vs 380 Mbit/s per drop (VektorRAN
+73 %, UE throughput KS D = 0.36); the Simu5G first-transmission BLER is 0.19 on average (from 0 to 1.0 between
UEs) against 0.10. The gap is larger than without fading (+18 %): on top of the CQI selection of §5.1, a Simu5G TB
is lost at every attempt as soon as one of its RBs is below the curves, which a faded RB is more often (consistent
with the higher BLER, not separated here).

**`PF` (one CQI for the whole band, Jakes fading): a pathological case of the Simu5G error model.** The channel is
static (the UEs drift by 1 mm/s) and the fading is drawn independently per RB, and Simu5G uses the same fading map
for the CQI and the data. With a full-band allocation some of the 52 RBs is always in a deep fade; when any
allocated RB is below the BLER curves, Simu5G declares the TB lost at every attempt (the 0.2 reduction per
retransmission does not apply), and on a static channel the retransmissions see the same fades. The result is a
first-transmission BLER of 0.996, 211 of 630 UEs with zero throughput and 85 Mbit/s per drop, against 322 Mbit/s in
VektorRAN, which maps the per-RB SINRs of a TB to one effective SINR (MIESM). This is a property of the Simu5G error
model with a static frequency-selective channel and a full-band allocation, not a channel difference; the `PF`
throughput is not used as evidence.

### 5.4 Max-C/I (`MAXCI_FLAT`, `MAXCI_ROBUST`)

`MAXCI_FLAT` has the same SINR sample as `PF_FLAT`. In both simulators most UEs get nothing (p50 = 0) and the best
UE of each cell takes the band: VektorRAN serves exactly one UE per cell (126 of 630), Simu5G 154 (in 24 of the 126
cell-drops two or three UEs share the cell with almost equal rates, probably equal integer CQIs). The UE throughput
CDFs agree (KS D = 0.046, p = 0.51), the cell throughput agrees at the median (36.6 vs 37.9 Mbit/s; KS D = 0.23,
p = 0.002, with VektorRAN higher in the tails: p95 51.2 vs 46.2 Mbit/s) and VektorRAN is 4 % higher in total (751
vs 723 Mbit/s per drop). The received SINR of the served UEs agrees within 0–1.4 dB from the median up (KS D = 0.12,
p = 0.22).

`MAXCI_ROBUST` (against VektorRAN max-C/I with sub-band CQI) pairs two different band policies rather than the same
scheduler. Simu5G restricts each UE to the bands at or above its mean CQI, so the band of a cell is split among many
UEs (481 of 630 get data), while VektorRAN gives every sub-band to its best UE (197 served). The full-load wideband
SINR agrees (KS D = 0.048, p = 0.46); the received SINR of the served UEs is lower in Simu5G (median 10.2 vs
16.9 dB), because it also serves weaker UEs on their better bands, and VektorRAN delivers 25 % more (625 vs
501 Mbit/s per drop; cell throughput KS D = 0.35).

With the Simu5G NR default of 5 HARQ processes the best UE runs out of processes after 5 consecutive slots and the
scheduler passes to the next UE (about two served UEs per cell, 676 Mbit/s per drop in an earlier run); with 16
processes, as in VektorRAN, this disappears.

### 5.5 Round robin (`DRR_FLAT`, `DRR_ROBUST`)

Not comparable, for a structural reason. Simu5G's DRR scheduler gives each connection a quantum of 160 bytes, a
value fixed in its code (it is not an ini parameter), and serves one TB per UE and slot, so a UE gets at most about
160 bytes per TTI (1.28 Mbit/s). Observed: 0.67 Mbit/s per UE and 70 Mbit/s per drop against 394 Mbit/s in
VektorRAN, with a first-transmission BLER of 0.47. Most RBs stay empty, so the measured wideband SINR is close to the
interference-free value (median 26.8 dB, p95 54 dB, up to 67 dB) and the CQI is optimistic for the TTIs in which the
neighbours do transmit. VektorRAN's `round_robin` gives the whole band to one UE per slot in turn. `DRR_ROBUST`
behaves the same way (61 vs 322 Mbit/s per drop, Simu5G BLER 0.73).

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
| `PF_ROBUST` | `vr_pf_subband` | wb_sinr_db | -3.84 / -3.38 | 5.26 / 5.53 | 22.26 / 22.75 | 6.57 / 7.07 | 0.051 (0.38) |
| `PF_ROBUST` | `vr_pf_subband` | rx_sinr_db | -2.80 / -1.20 | 7.82 / 8.12 | 24.36 / 24.36 | 8.93 / 9.46 | 0.148 (1.7e-06) |
| `PF_ROBUST` | `vr_pf_subband` | throughput_mbps | 0.15 / 0.56 | 1.12 / 2.64 | 7.08 / 10.04 | 2.09 / 3.62 | 0.359 (3.9e-36) |
| `PF_ROBUST` | `vr_pf_subband` | cell_throughput_mbps | 3.23 / 8.99 | 9.43 / 17.43 | 21.06 / 28.92 | 10.44 / 18.11 | 0.532 (2e-16) |
| `MAXCI_FLAT` | `vr_maxci_flat` | wb_sinr_db | -1.82 / -1.13 | 6.87 / 7.95 | 24.96 / 25.16 | 8.61 / 9.41 | 0.079 (0.036) |
| `MAXCI_FLAT` | `vr_maxci_flat` | rx_sinr_db | 6.51 / 9.39 | 19.58 / 20.94 | 26.22 / 26.23 | 18.40 / 19.53 | 0.124 (0.22) |
| `MAXCI_FLAT` | `vr_maxci_flat` | throughput_mbps | 0.00 / 0.00 | 0.00 / 0.00 | 46.19 / 44.51 | 6.88 / 7.16 | 0.046 (0.51) |
| `MAXCI_FLAT` | `vr_maxci_flat` | cell_throughput_mbps | 11.64 / 16.07 | 36.61 / 37.89 | 46.19 / 51.22 | 34.41 / 35.78 | 0.230 (0.002) |
| `DRR_FLAT` | `vr_rr_flat` | wb_sinr_db | 1.04 / -1.13 | 26.75 / 7.95 | 54.20 / 25.16 | 26.45 / 9.41 | 0.516 (2.8e-74) |
| `DRR_FLAT` | `vr_rr_flat` | rx_sinr_db | 0.23 / -1.13 | 10.32 / 7.95 | 27.10 / 25.16 | 11.84 / 9.41 | 0.111 (0.00075) |
| `DRR_FLAT` | `vr_rr_flat` | throughput_mbps | 0.47 / 0.56 | 0.61 / 2.67 | 1.05 / 10.29 | 0.67 / 3.75 | 0.811 (5.3e-183) |
| `DRR_FLAT` | `vr_rr_flat` | cell_throughput_mbps | 1.64 / 9.08 | 3.16 / 18.15 | 5.29 / 30.99 | 3.34 / 18.76 | 0.984 (3.2e-55) |
| `MAXCI_ROBUST` | `vr_maxci_subband` | wb_sinr_db | -3.83 / -3.38 | 5.29 / 5.53 | 22.28 / 22.75 | 6.59 / 7.07 | 0.048 (0.46) |
| `MAXCI_ROBUST` | `vr_maxci_subband` | rx_sinr_db | -2.25 / 7.16 | 10.17 / 16.87 | 24.75 / 24.87 | 10.59 / 16.19 | 0.329 (2.3e-14) |
| `MAXCI_ROBUST` | `vr_maxci_subband` | throughput_mbps | 0.00 / 0.00 | 0.36 / 0.00 | 27.58 / 36.59 | 4.77 / 5.96 | 0.502 (3e-70) |
| `MAXCI_ROBUST` | `vr_maxci_subband` | cell_throughput_mbps | 8.65 / 13.54 | 25.10 / 29.64 | 35.98 / 42.26 | 23.84 / 29.78 | 0.349 (2.5e-07) |
| `DRR_ROBUST` | `vr_rr_subband` | wb_sinr_db | 15.64 / -3.38 | 28.09 / 5.53 | 50.02 / 22.75 | 29.97 / 7.07 | 0.781 (1.1e-169) |
| `DRR_ROBUST` | `vr_rr_subband` | rx_sinr_db | -0.13 / -3.38 | 11.05 / 5.53 | 36.32 / 22.75 | 13.36 / 7.07 | 0.246 (3.2e-17) |
| `DRR_ROBUST` | `vr_rr_subband` | throughput_mbps | 0.47 / 0.44 | 0.53 / 2.16 | 0.84 / 8.68 | 0.58 / 3.06 | 0.741 (6.5e-153) |
| `DRR_ROBUST` | `vr_rr_subband` | cell_throughput_mbps | 1.46 / 7.20 | 2.68 / 14.73 | 5.16 / 25.37 | 2.90 / 15.32 | 0.952 (9.5e-52) |
| `PF_DET` | `vr_pf_det` | wb_sinr_db | -3.05 / -3.05 | 3.72 / 3.72 | 15.61 / 15.61 | 5.08 / 5.08 | 0.002 (1) |
| `PF_DET` | `vr_pf_det` | rx_sinr_db | -3.05 / -3.05 | 3.72 / 3.72 | 15.61 / 15.61 | 5.08 / 5.08 | 0.002 (1) |
| `PF_DET` | `vr_pf_det` | throughput_mbps | 0.25 / 0.47 | 1.36 / 1.56 | 5.35 / 5.58 | 1.87 / 2.25 | 0.306 (1.8e-26) |
| `PF_DET` | `vr_pf_det` | cell_throughput_mbps | 2.33 / 4.60 | 8.26 / 10.15 | 20.45 / 21.28 | 9.35 / 11.23 | 0.198 (0.012) |

| Simu5G config | VektorRAN run | sum throughput per drop S5G / VR [Mbit/s] | mean 1st-tx BLER S5G / VR |
|---|---|---|---|
| `PF_FLAT` | `vr_pf_flat` | 333.1 / 394.1 | 0.049 / 0.093 |
| `PF` | `vr_pf` | 84.8 / 321.5 | 0.996 / 0.099 |
| `PF_ROBUST` | `vr_pf_subband` | 219.2 / 380.2 | 0.187 / 0.100 |
| `MAXCI_FLAT` | `vr_maxci_flat` | 722.7 / 751.4 | 0.004 / 0.076 |
| `DRR_FLAT` | `vr_rr_flat` | 70.1 / 393.9 | 0.472 / 0.092 |
| `MAXCI_ROBUST` | `vr_maxci_subband` | 500.7 / 625.3 | 0.062 / 0.097 |
| `DRR_ROBUST` | `vr_rr_subband` | 61.0 / 321.7 | 0.729 / 0.098 |
| `PF_DET` | `vr_pf_det` | 196.4 / 235.7 | 0.091 / 0.086 |

The Simu5G runs of `PF_DET`, `PF_ROBUST`, `MAXCI_FLAT` and `MAXCI_ROBUST` use 16 HARQ processes. `PF_FLAT`, `PF`,
`DRR_FLAT` and `DRR_ROBUST` were run with the Simu5G default of 5: rerun with 16 for drop 0, the `PF_FLAT` throughput
changes by 0.06 % (345.7 vs 345.9 Mbit/s) and the SINR not at all; `PF` and `DRR*` are not used as throughput
evidence. `PF_ROBUST` does depend on it (drop 0: 254.6 → 273.5 Mbit/s, +7 %), so it was rerun.

### 5.7 Runtime

Simu5G (Cmdenv, express mode, in a 3.7 GB WSL 2 VM on a host under memory pressure; upper bounds): one run at a
time, 27–31 s for a 0.5-s `PF_DET` drop and, per 2-s drop, 136–150 s for `MAXCI_FLAT`, 204–220 s for `PF_ROBUST`
and 246–266 s for `MAXCI_ROBUST` (68–133 s per simulated second); with 2–3 runs in parallel 170–280 s per 2-s drop for
`PF_FLAT`, `PF` and `DRR*`. Memory: 350 MB (`PF_DET`) to 850 MB (`PF*`, `DRR*`) and 1.3–1.4 GB (`MAXCI*`, whose
60 Mbit/s CBR queues grow without limit) per run. VektorRAN (one process on the
Windows host, NumPy backend): 8.6–11.5 s per simulated second (17–23 s per drop) plus a 4 s build. Per-run times are
in `simu5g_runtime.csv` and `vr_<run>.json`.

## 6. Differences that remain

| difference | effect here |
|---|---|
| link abstraction (LTE BLER curves indexed by CQI, per-RB target 0.001, product of per-RB BLERs, certain loss below the curves; MIESM + OLLA 0.1) | +18 % VektorRAN throughput with PF without fading (§5.1, §5.2); Simu5G collapses with a full-band allocation on a static faded channel (`PF`, §5.3) |
| HARQ combining (BLER x 0.2 per retransmission; NR IR, 4 transmissions) | small: the first-transmission BLER is 0.05–0.10 in the `FLAT` cases |
| resource elements per RB (156 vs 132) | +18 % for Simu5G at equal MCS; outweighed by its more conservative CQI (§5.1) |
| interference from the cells that transmit on the RB (Simu5G) vs every cell on every RB (VektorRAN wideband SINR) | identical when all cells are backlogged and use the whole band (`PF*`, `MAXCI*` with `AVG_CQI`); differs when cells leave RBs empty (`DRR*`) |
| independent LOS / shadowing realizations (cannot be imposed in Simu5G) | distributional comparison only; 35–37 % of the UEs on another cell |
| ties of the integer CQI in Simu5G max-C/I | 2–3 UEs share 24 of 126 cells |
| DRR quantum of 160 B (Simu5G) | round robin not comparable |
| CBR 30 / 60 Mbit/s (Simu5G) vs full buffer | none on the rates (no UE reaches 90 % of the offered rate); memory and runtime of Simu5G grow with the queues |
| UE drift of 1 mm/s (Simu5G) | none (≤ 2 mm) |

## 7. Limitations

* 6 drops; the 6-drop sampling spread of the SINR median is about 0.8 dB (§5.2). The Simu5G configs of a drop share
  the same LOS / shadowing draws.
* Downlink only, one carrier, no MIMO, no mobility; only Simu5G's pathloss / shadowing / Jakes channel.
* The serving cell of a Simu5G UE is inferred from its recorded distance (site) and the boresight closest to the
  UE azimuth (sector); no inference was ambiguous.
* Uplink, handover, QoS and the Simu5G multi-band schedulers were not compared.
* Future work (not verified): the reception trace of the Simu5G radio medium (`recordReceptionTrace`) may give the
  received power per gNB-UE pair, which could be fed to VektorRAN as the large-scale coupling to compare the same
  random LOS / shadowing realization UE by UE.
