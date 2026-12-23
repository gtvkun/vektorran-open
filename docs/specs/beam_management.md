# Spec: Beam management (FR2 analog beamforming)

> Kind: `beam_scheduler` (new). Scenario section: `beam_management:`. RL action: `beam_select`, observation: `beam_features`.
> Modules: `beam/codebook.py`, `beam/scheduler.py`, `beam/path.py`, `beam/rl_action.py`, `beam/rl_observation.py`,
> `testing/contracts/beam.py`. Catalog scenario: `3gpp_umi_fr2`.
> Dependencies: [antenna](antenna.md) (TR 38.901 panel, LCS/GCS), [pathloss_los](pathloss_los.md),
> [fading](fading.md), [schedulers](schedulers.md), [csi_harq_la](csi_harq_la.md), [rrm](rrm.md), [rl](rl.md).
> Clean-room: 3GPP TS 38.213, TS 38.214, TS 38.215, TS 38.321, TS 38.331, TS 38.133, TR 38.901 and the papers
> in §12.

## 1. Scope

In FR2 (mmWave) the base station forms narrow beams with analog (or hybrid) beamforming. An analog beam is formed
by phase shifters after the RF chain, so one RF chain can point **one beam per time instant**, for the whole band.
NR handles this with beam management: the gNB sweeps SS/PBCH blocks (SSBs) in different beams, the UE measures
them and reports the best ones, and both sides track the beam pair while the UE moves or the link is blocked.
Giordani et al. (2019) describe the procedures P1 (initial beam pair), P2 (gNB beam refinement) and P3 (UE beam
refinement).

What is modelled:

- a grid of fixed analog beams per cell on the scenario's TR 38.901 panel, and optional UE beams (§2);
- P1 SSB sweeping with its periodicity, optional P2/P3 refinement, L1-RSRP measurement and periodic reporting
  of the best beams with quantization and delay (§3);
- the analog constraint: each cell points at most `n_rf_chains` beams per slot, and only the UEs of the pointed
  beams can be scheduled (§6);
- received power, SINR and CSI computed with the actual beam gains of the serving and the interfering cells in
  every slot (§7);
- a simplified dynamic blockage (§4) and beam failure detection and recovery (§5);
- KPIs: beam switch rate, beam failure rate, recoveries, outage, misalignment loss, throughput (§7.2);
- an RL action that chooses the beams of a cell and an observation of the beam state (§8).

What is **not** modelled (§11): angular spread of the channel (beam gains use the geometric direction of each
link), beam squint over the band, hybrid digital precoding on top of the analog beams (the MIMO path is not
combined with beam management), the uplink, PDCCH/PUCCH overhead of the beam procedures, and the RRC
re-establishment delay after a radio link failure.

## 2. Beams

### 2.1 BS codebook

`beam_management.codebook` defines a grid of `n_az × n_zen` beam directions `(θ_b, φ_b)` in the panel's local
coordinate system (LCS, TR 38.901 §7.1.3), uniform in angle between `az_min_deg … az_max_deg` and
`zen_min_deg … zen_max_deg` (a single beam on an axis points at the middle of its range). Beam index:
`b = i_zen · n_az + i_az`. Every beam is swept as one SSB, so the number of beams is limited to the `L_max` SSB
candidates of a half frame of the carrier (TS 38.213 V17 §4.1): 4 up to 3 GHz, 8 in the rest of FR1 (≤ 7.125 GHz)
and 64 in FR2 (≥ 24.25 GHz). The SSB subcarrier spacing `ssb_scs_khz` must be 15/30 kHz in FR1 and 120/240 kHz in
FR2 (`None` = 30 / 120 kHz); it is only checked, since the SSB burst is instantaneous (§3.1). Both checks raise an
error when the simulator is built. Between FR1 and FR2 (no NR band) the FR2 limits are assumed with a warning
(**to be confirmed**). The 1.88 GHz threshold that TS 38.213 §4.1 uses for case C in unpaired spectrum is not
applied (the 3 GHz threshold is used for every duplex mode).

The beams are formed on the scenario antenna, which must be `tr38901_panel`. The weights of beam `b` are the
matched weights on the `E'` elements of the first polarization (the `fixed_beam` weighting of the panel):

    w_b = a*(θ_b, φ_b) / √E',        a_e(θ', φ') = exp(j 2π r̂(θ', φ')·d'_e)        (TR 38.901 §7.3, eq. 7.3-1/A-11)

and the gain of beam `b` towards a link with LCS direction `(θ', φ')` is

    G_bs(b) = A'_dB(θ', φ') + 10 log10 |Σ_e w_{b,e} a_e(θ', φ')|²       (dBi)

with `A'_dB` the element pattern of Table 7.3-1. At its own direction a beam has the closed-form gain
`A'_dB(θ_b, φ_b) + 10 log10 E'`, e.g. 8 dBi + 15.05 dB for the 4×8 co-polarized elements of a 4×8×2 panel. The
direction of a link is the geometric (LOS) direction from the BS to the UE, the same as the large-scale antenna
gain of the engine (see [antenna](antenna.md)); orientation, mechanical downtilt and `extra_downtilt_deg` are
applied through the LCS rotation.

### 2.2 UE beams (optional)

`beam_management.ue_beams` adds a UE panel of `m × n` elements (spacing `d_h`, `d_v`) with its own beam grid. The
element is isotropic by default (`element: isotropic`); a planar array of isotropic elements has a **mirror back
lobe** (the same gain towards `φ` and `180° − φ`), i.e. it behaves as an ideal front/back pair of panels. With
`element: tr38901` the element pattern of TR 38.901 Tab. 7.3-1 (30 dB front-to-back ratio) suppresses it; a real
UE with several panels lies between the two. The UE bearing is uniform in [0°, 360°) (`orientation: random`,
TR 38.901 Tab. 7.8-1), 0° (`fixed`) or the direction of motion (`motion`, updated at every large-scale refresh of
the UE; the random bearing is kept while the UE is static). With `random`/`fixed` the bearing does not change
while the UE moves. The arrival direction of link (c, u) is the reverse of the departure direction,
`(180° − θ, φ + 180°)`. Without `ue_beams` the UE antenna is isotropic (0 dBi).

### 2.3 Large scale: best beam pair

At every large-scale refresh the engine computes the gain of every BS beam (and UE beam) towards every refreshed
link. The antenna gain stored in `links.antenna_gain_db` is the gain of the **best** beam pair,
`G*(c,u) = max_b G_bs(c,u,b) + max_w G_ue(c,u,w)`. The coupling, the RSRP and the handover measurements therefore
see the best beam, which matches a cell quality derived from the best SSB (TS 38.215 §5.1.1 SS-RSRP per SSB; cell
quality from the best beam).

The wideband (geometry) SINR (`Simulator.wideband_sinr_db`, used by the radio link monitoring of the handover
model) and the full-load SINR matrix of the association use the serving link on its best beam but every
interferer on its **expected** beam: the power of interferer `c` is `rx[c,u] · mean_b G_bs(c,u,b)/G*_bs(c,u)` (every
codebook beam used equally often), times, with UE beams, the gain of the UE beam pointed at the serving cell. The
per-slot SINR (§7.1) uses the beams actually pointed. The handover-failure check at the end of a handover
(`rrm/handover.py`) still computes its full-load SINR from the best-beam RSRP of every cell (pessimistic, §11).

## 3. Beam measurement and reporting

### 3.1 P1, P2 and P3

- **P1 (SSB sweep)**: every `ssb_period_ms` (TS 38.331 `ssb-periodicityServingCell` ∈ {5, 10, 20, 40, 80, 160} ms)
  the UE measures the L1-RSRP of every SSB beam of its serving cell. The burst is treated as instantaneous (the
  real burst lasts up to 5 ms, TS 38.213 §4.1). With UE beams, the UE measures every SSB with its best receive
  beam (ideal joint sweep) and points that beam.
- **P2 (CSI-RS refinement)**, optional, every `p2_period_slots`: the UE measures the 3 × 3 neighbourhood (±1
  azimuth, ±1 zenith) of the serving beam and reports the best one at once. The CSI-RS measurement is kept apart
  from the SSB measurement table: periodic reports and the candidate search of §5 use the last SSB sweep only,
  so fresh and stale values are never compared. When a periodic report and a P2 report fall in the same slot, the
  P2 report (fresher) is applied last.
- **P3 (UE refinement)**, at the same occasions when `p3: true` (default) and UE beams are configured: the UE
  re-points its best receive beam. With `p3: false` the P2 measurement uses the current UE beam and the UE beam
  only changes at P1 bursts (and at an access to a new cell).

The L1-RSRP of beam `b` is

    RSRP(u, b) = RSRP*(c,u) + G_bs(c,u,b) − G*_bs(c,u) + G_ue(c,u,w) − G*_ue(c,u) − B(c,u) + N(0, σ²)       (dBm)

with `RSRP*` the SS-RSRP per resource element of the best beam pair (TS 38.215 §5.1.1, from the large-scale
coupling), `w` the measuring UE beam (the best one for P1 and P3), `B` the blockage loss and
`σ = report.meas_error_db` (0 = ideal). Small-scale fading is averaged out.

### 3.2 L1-RSRP report

Every `report.period_slots` slots the UE reports the `n_reported` ∈ {1, …, 4} strongest measured beams
(`nrofReportedRS`, TS 38.214 §5.2.1.4, group-based reporting disabled). The allowed periodicities of a periodic
CSI report (TS 38.331 `CSI-ReportPeriodicityAndOffset`, 4 … 320 slots) are not enforced: any period in slots is
accepted. With `quantize: true` the values follow TS 38.214 §5.2.1.4.3 with the mapping of TS 38.133 §10.1.6.1:

- the strongest L1-RSRP is reported with 7 bits and a 1 dB step: the reported value is the lower edge `k` of its
  interval `[k, k+1)` dBm, saturated to −140 dBm (`< −140`) and −44 dBm (`≥ −44`);
- the others are a 4-bit differential with a 2 dB step relative to the **largest measured** L1-RSRP `r_max` (not
  to its quantized value): `Δ = r_max − r ∈ [2d, 2d + 2)` → level `d` ∈ {0, …, 15}, level 15 for `Δ ≥ 30 dB`,
  reported as `top − 2d`.

The interval edges (closed lower edge, open upper edge) are **to be confirmed** against the tables of
TS 38.133 §10.1.6.1, which were not checked.

The gNB switches the UE to the strongest reported beam `report.delay_slots` slots after the report (CSI processing
and PUCCH delay): the reports of slot `t` are made before the reports due at `t` are applied, so a report with
`delay_slots = 0` is used in the same slot and one with delay `d` from slot `t + d`. The CSI and the SINR of a
slot always use the same serving beam (§7.1).

A beam switch is counted when the gNB changes the serving beam of a UE inside the same cell. A new serving cell
(association, handover, re-establishment, §5) is an access: the UE measures every SSB of the target, the gNB serves
it on the best measured one (the beam of the random access), the BFD/BFR state is reset and the pending reports,
which describe the beams of the old cell, are dropped. It is not counted as a switch.

## 4. Blockage (simplified)

TR 38.901 §7.6.4.1 defines blockage model A (a self-blocking region of the user and K non-self blockers, each
attenuating the clusters inside its angular region, 30 dB for self-blocking). That model acts on the clusters of
the stochastic channel; the large-scale path of this simulator has no clusters, so a simplified model is used:
every BS–UE link (all links, or only the LOS links with `links: los`) follows a two-state continuous-time Markov
chain, blocked with rate `1/mean_unblocked_ms` and unblocked with rate `1/mean_blocked_ms`, started in its
stationary distribution `P(blocked) = T_b/(T_b + T_u)`. A blocked link loses `loss_db` on every beam (signal,
interference and L1-RSRP). The defaults (200 ms / 2 s / 20 dB) are **assumptions**: blockage durations of a few
hundred milliseconds and attenuations of 15–30 dB are the order of magnitude reported by MacCartney et al. (2017)
and used by Raghavan et al. (2019); they are not normative values. The chain is stepped with the exact transition
probabilities `1 − exp(−Δt/T)` of the slot duration, so its statistics do not depend on the numerology (§10).

The blockage is **beam-agnostic**: a blocked link loses `loss_db` on every beam, so no other beam of the same cell
can escape it. In reality a blocker covers an angular region and another beam (a reflection) may survive; here a
blocked UE can only wait, re-establish (§5) or hand over. Beam failures and outage caused by blockage are therefore
overestimated (and the gain of beam recovery under blockage underestimated). Blockage does not change the
association; the re-establishment after a radio link failure takes it into account (§5).

## 5. Beam failure detection and recovery

The model follows TS 38.213 V17 §6 and TS 38.321 V17 §5.17:

1. **Indications.** Every BFD period, the maximum of the period of the BFD reference signal (`rs_period_ms`,
   default the SSB periodicity) and 2 ms (TS 38.213 §6), the physical layer checks the radio link quality of the
   serving beam pair. The quality is the wideband SINR of the serving beam pair, with the interference of the beams
   the other cells pointed in the previous slot (the check runs before the beam scheduling of the slot). A quality
   below `q_out_db` is a beam failure instance. `Q_out,LR` is defined as a 10 % block error rate of a hypothetical
   PDCCH (TS 38.133 §8.5). The SINR at which this happens depends on the receiver: the default −8 dB is an
   **assumption to be confirmed**. It is the same value as the radio-link-monitoring `Q_out` of the handover model
   ([rrm](rrm.md)).
2. **Counter and timer.** Each indication increments `BFI_COUNTER` and (re)starts `beamFailureDetectionTimer`
   (`detection_timer` BFD periods, RRC `pbfd1 … pbfd10`). When the timer expires without a new indication the
   counter returns to 0. The timer is checked only at the indication occasions; when it expires at an occasion
   that also brings an indication, the indication wins (the counter is incremented, not reset). When
   `BFI_COUNTER ≥ max_count` (`beamFailureInstanceMaxCount`, RRC `n1 … n10`) a beam failure is declared.
3. **Beam failure or coverage problem.** If the best beam of the last L1-RSRP measurement is the serving beam, no
   other beam of the cell can improve the link: the event is counted as a *coverage failure*
   (`beam_coverage_failure_rate_hz`), the counter is reset and no recovery starts; the link is left to radio link
   monitoring and handover ([rrm](rrm.md)). This is a modelling choice: in TS 38.321 the random access would
   still be started, on the same SSB.
4. **Recovery.** Otherwise the UE selects a candidate beam: the best beam of its last measurement whose RSRP is at
   least `candidate_rsrp_dbm` (`rsrp-ThresholdSSB`). The link is recovered `recovery_delay_ms` later
   (contention-free random access and the gNB response); the default 10 ms is an **assumption to be confirmed**
   against the link recovery delay requirements of TS 38.133. Without a candidate the UE searches again at every
   SSB burst.
5. **Radio link failure.** When `recovery_timer_ms` (`beamFailureRecoveryTimer`, TS 38.331 values 10, 20, 40, 60,
   80, 100, 150, 200 ms; started at the failure) expires without a candidate, the UE declares radio link failure
   (`beam_recovery_failures`) and re-establishes at the end of the slot: on the strongest cell (best-beam RSRP minus
   the blockage loss) when no handover component is configured, on its serving cell otherwise (the handover model
   owns the cell choice and its own RLF). The re-establishment is an access to that cell (§3.2) in the next slot;
   its RRC delay is not modelled. No UE therefore stays in recovery for more than the timer plus one slot.
6. While recovering, the UE cannot be scheduled and its demand is not seen by the beam scheduler.

## 6. Analog constraint and beam scheduling (kind `beam_scheduler`)

A cell with `n_rf_chains = K` RF chains points at most `K` distinct beams per slot. At the start of every slot the
`beam_scheduler` component returns `select(slot, view, rng) -> [C, K]` beam indices (`-1` = unused chain). Only
the UEs whose serving beam is pointed are eligible for the slot (`SlotContext.eligible_base`), and the configured
`mac.scheduler` allocates the RBs among them, so every existing scheduler works per beam unchanged.

`BeamView` gives `slot`, `n_cells`, `n_beams`, `n_rf`, `serving_cell` [U], `serving_beam` [U] (`-1` during
recovery), `demand` [U] (data or a pending retransmission, only for the UEs of `eligible_base`, i.e. not
interrupted by a handover, and not recovering), `retx` [U], `buffer_bits` [U], `avg_tput_bps` [U] and
`beam_weight(per_ue)` → [C, NB].

| name | rule |
|---|---|
| `round_robin` (default) | per cell, cycle over the beams that have UEs with demand; `retx_first` points beams with a pending retransmission first |
| `max_weight` | the `K` beams with the largest aggregate weight: UE count, PF `Σ 1/R̄` (default) or queue; greedy, can starve beams |
| `external` | beams commanded with `set_beams(cell, beams)` (RL action `beam_select`); chains left at `-1` and cells without a command use `round_robin`; a cell outside `[0, C)`, non-integer values, values below `-1` or a repeated beam raise `ValueError` in `set_beams`, a beam `≥ NB` at the next slot |

With `K > 1` the RBs of a cell are radiated by different beams (frequency multiplexing of the RF chains): each RB
goes through the beam of its owner. Before the allocation (CSI measurement) the RBs are split into `K` contiguous
blocks between the active beams.

## 7. Engine integration and KPIs

### 7.1 Hooks and SINR

`Simulator.bm` is a `BeamPath` when the scenario has a `beam_management:` section, otherwise `None`. With `None`
the engine only runs `if self.bm is not None` tests, so every existing scenario is **bit-exact** (§10). The hooks:

1. `update_large_scale`: the antenna gain is the best beam-pair gain (§2.3);
2. `begin_slot`, after the traffic arrivals and before the CSI: serving-cell changes (accesses), blockage,
   recovery, P1/P2/P3, reports, report delivery, beam failure detection, beam scheduling; it returns a
   `BeamRxPower`;
3. the eligibility of the `SlotContext` (and of its retransmission list);
4. `end_slot`, before the SINR: `on_allocation` maps every RB to the beam of its owner;
5. `end_slot`, before the observers: the beam fields of the report and the re-establishments (§5);
6. `_update_geometry_sinr` / `sinr_wb_matrix_db`: the expected interferer beams (§2.3).

The received power of link (c, u) on RB b is the beam-less power times the gain ratios of the actual beams:

    P_cu,b · F_c,k(b)(u),     F_c,k(u) = G_bs(c,u,b_{c,k})/G*_bs(c,u) · G_ue(c,u,w_u)/G*_ue(c,u) · 10^(−B_cu/10)

with `b_{c,k}` the beam of chain `k` of cell `c` and `w_u` the UE receive beam. `BeamRxPower` splits the
transmissions into `K` beam slots, each a copy of the beam-less `RxPower` of the slot with the large-scale power
`rx · F_k` (flat, dense or sparse fading output are all supported). The copies share the link selection and the
fading gains of the slot; only the per-link powers (and, for the sparse form, the per-link deltas) are scaled by
`F_k`, so no cache is rebuilt when the beams change. The interference is the sum over the beam slots (the serving cell is
excluded). Before the allocation (CSI), the signal is that of the UE's serving beam. After it, the signal of RB
`b` is that of the beam that radiates `b`. A UE scheduled outside the active beams (only possible with an explicit
`step(allocation=...)`) is served through the first active beam of its cell (misaligned), and a transmitting cell
without an active beam gets its owner's beam. Both cases are counted in `report.extra["beam"]["violations"]`.

### 7.2 Outputs and KPIs

Per slot: `report.ue["serving_beam"]` (−1 during recovery), `report.ue["beam_misalignment_db"]`,
`report.ue["beam_recovery"]`, and `report.extra["beam"]` (`active` [C,K], `report_beams` / `report_rsrp_dbm`
[U,N], `best_beam` [U], `link_quality_db` [U], `violations`). They can be recorded with `results.ue_fields`. `Simulator.summary()` adds:

| key | definition |
|---|---|
| `beam_switch_rate_hz` | serving-beam changes inside a cell per UE per second |
| `beam_failure_rate_hz` | declared beam failures per UE per second |
| `beam_coverage_failure_rate_hz` | BFD threshold crossings on the best beam (no recovery, §5) per UE per second |
| `beam_recoveries`, `beam_recovery_failures` | completed recoveries; radio link failures at `beamFailureRecoveryTimer` expiry |
| `beam_outage_frac` | fraction of UE-slots in recovery |
| `beam_blocked_frac` | fraction of UE-slots whose serving link is blocked |
| `beam_misalignment_db` | mean `G*_bs + G*_ue − G_bs(serving beam) − G_ue(receive beam)` over the UE-slots not in recovery |
| `beam_misalignment_sched_db` | the same over the scheduled UE-slots |

Throughput, SINR and BLER come from the usual metrics.

Cost: the beam gains take `O(C·U·NB·E')` operations at a large-scale refresh and `O(C·U·NB)` memory. A slot costs
`K` extra interference evaluations of the beam-less `RxPower`; the beam scheduling is vectorized over the cells.
On `3gpp_umi_fr2` (21 cells, 210 UEs, 66 RBs, 32 beams, sparse fading output) a slot costs about 20–25 % more than
without beam management (measured 25.2 vs 20.6 ms and 27.7 vs 23.0 ms per slot on one CPU; the first version cost
+59 %, 28.3 vs 17.8 ms); with 2 RF chains about 1.5 times.

## 8. RL: action `beam_select` and observation `beam_features`

**Action** `beam_select`: `Dict({"sched": <inner action>, "beam": MultiDiscrete([NB + 1]·K)})`. The `sched` part
goes unchanged to the inner action (default `scores`). The `beam` part gives a codebook beam per RF chain of the
agent cell; the value `NB` leaves the chain to the fallback (round robin), and all chains at `NB` clear the
command. Float values are rounded to the nearest integer; values outside `[0, NB]` raise `ValueError`; a chain
that repeats the beam of an earlier chain is left to the fallback. With `beam_space: box` the beam part is a
continuous `Box(−1, 1, (K, NB + 1))` of per-beam scores for DDPG/TD3/SAC: chain `k` takes the best-scored beam not
taken by an earlier chain (column `NB` = fallback). It needs `beam_management.scheduler: external`. The beams of a
slot are chosen before its scheduling, so the command takes effect at the **next slot**. The neutral action is the
inner neutral action with every chain at the fallback. `from_allocation` (imitation of a reference scheduler)
fills the beam part with the beams the cell actually pointed in the slot (one-hot scores for the Box variant).

**Observation** `beam_features`: `Dict({"ue": [U_max, 5 + 2N], "beam": [NB, 3]})` in [0, 1] (`flatten: true` = one
vector). Per UE of the agent cell: `valid`, `in_recovery`, serving beam `(b + 1)/NB` (0 = none), `serving_pointed`
(its beam was pointed in the last slot), BFD link quality `clip((q + 10)/40)`, and for each of the `N` reported
beams `(b + 1)/NB` and `(RSRP + 140)/96`. Per codebook beam: pointed by the cell, UEs served by the beam / U_max,
UEs with data / U_max. It can be combined with any other observation through the observation spec of the
environment. Existing environments and actions are unchanged.

## 9. Catalog scenario `3gpp_umi_fr2`

TR 38.901 UMi-Street Canyon, 7 sites × 3 sectors with wrap-around (ISD 200 m), 10 UEs per sector, 20 % indoor,
UEs moving in straight lines at 30 km/h, spatially consistent LOS. Carrier: 28 GHz, 100 MHz, μ = 3 (120 kHz SCS,
66 PRB, TS 38.101-2 Table 5.3.2-1; μ = 3 is the FR2 data numerology supported by the engine). BS: 4×8×2 panel,
35 dBm; UE noise figure 13 dB; UE: 1×4 panel with 4 beams. These three values follow the 30 GHz column of
TR 38.901 Tables 7.8-1/7.8-2 and are **to be confirmed** against the table. Beam management: 8 × 4 SSB beams
(azimuth −52.5° … 52.5°, LCS zenith 95° … 125°), one RF chain, round-robin beam scheduling, then PF inside the
beam; SSB every 20 ms, P2/P3 every 5 ms, reports of the 2 best beams every 5 ms with 1 ms delay; BFD with
`Q_out` −8 dB, 3 instances, timer 4 periods; recovery 10 ms, radio link failure after 100 ms without a candidate;
Markov blockage of the LOS links (20 dB, 200 ms every 2 s on average).

## 10. Validation

| check | where | result |
|---|---|---|
| peak gain of every beam = element gain + 10 log10 E' (closed form), each beam is the best at its direction, same gain as the `fixed_beam` panel | `tests/test_beam_management.py::test_peak_gain_closed_form` | 1e-9 dB |
| beam selection = argmax of an exhaustive search over the codebook (panel API), large-scale gain = best beam | `test_selected_beam_is_the_exhaustive_optimum` | exact |
| one-beam codebook = `fixed_beam` panel without beam management | `test_one_beam_codebook_matches_a_fixed_beam_antenna` | rel. 1e-9 |
| signal through the serving beam, interference through the beam each other cell points | `test_sinr_uses_the_actual_beams` | rel. 1e-9 |
| analog constraint with 1 and 2 RF chains; RB split | `test_analog_constraint_*`, `test_two_rf_chains_*` | pass |
| BFD/BFR timing: failure at the `max_count`-th indication, recovery after `recovery_delay`, not schedulable meanwhile; timer reset; coverage failure on the best beam | `test_bfd_*`, `test_aligned_link_below_qout_*` | exact slots |
| no candidate → radio link failure at `beamFailureRecoveryTimer`, re-establishment (strongest cell), no UE stuck in recovery | `test_no_candidate_*`, `test_reestablishment_*` | exact slots |
| serving-cell change: re-measurement on the target, old reports dropped; A3 handover + RLF; expected-beam geometry SINR | `test_serving_cell_change_*`, `test_beams_with_handover_and_rlf` | rel. 1e-9 |
| SSB `L_max` and SCS per carrier (4 / 8 / 64; 15–30 / 120–240 kHz); invalid timer; BM + CA rejected | `test_ssb_lmax_*`, `test_config_rejects_*` | pass |
| report delay: delay 0 used in the same slot, delay `d` after `d` slots; CSI and SINR on the same beam | `test_report_delay_*`, `test_csi_and_sinr_*` | exact |
| L1-RSRP quantization (7 + 4 bits), saturation −140/−44 dBm, differential from the measured maximum, level 15 | `test_l1_rsrp_quantization*` | exact |
| K = 2: per-RB signal and interference = power of the beam radiating each RB | `test_two_rf_chains_conserve_power_per_rb` | rel. 1e-9 |
| Markov blockage stationary fraction; fraction and event rate at μ = 2 and μ = 3 | `test_markov_blockage_*` | 0.02 / 10 % |
| invalid external commands and RL actions; Box variant; `from_allocation`; `beam_features` | `test_invalid_external_*`, `test_beam_select_*`, `test_beam_features_observation` | pass |
| optional P3; UE bearing following the motion; TDD + TDL fading with 2 RF chains | `test_p3_optional_*`, `test_beams_with_tdd_*` | pass |
| mobility → beam switches and misalignment; static → none | `test_mobility_causes_*` | pass |
| contracts of every `beam_scheduler`, of `beam_select` and of `beam_features` | `test_beam_scheduler_contracts`, `test_beam_select_contracts`, `test_beam_features_observation` | pass |
| scenarios without `beam_management:` | golden KPI tests (`tests/golden`), unchanged goldens | bit-exact |

System-level study on `3gpp_umi_fr2` (seed 1, 2000 slots = 250 ms):

| case | mean tput (Mbit/s) | p5 tput | mean effective SINR (dB) | switches (Hz) | beam failures (Hz) | coverage failures (Hz) | outage | blocked | misalignment (dB) |
|---|---|---|---|---|---|---|---|---|---|
| round_robin (catalog) | 24.10 | 1.51 | 19.11 | 1.22 | 0 | 0.63 | 0 | 0.056 | 0.001 |
| max_weight (pf) | 17.37 | 0.15 | 14.90 | 1.22 | 0 | 0.65 | 0 | 0.056 | 0.001 |
| no blockage | 24.98 | 1.46 | 19.72 | 1.22 | 0 | 0.59 | 0 | 0 | 0.001 |
| no P2/P3 | 24.12 | 1.62 | 19.12 | 0.32 | 0 | 0.63 | 0 | 0.056 | 0.003 |
| 2 RF chains | 25.26 | 1.60 | 18.59 | 1.22 | 0 | 0.63 | 0 | 0.056 | 0.001 |

Every BFD threshold crossing of this scenario happens on the best beam of the cell (indoor and cell-edge UEs, and
blocked links, since the blockage is beam-agnostic, §4): they are coverage failures, no beam failure recovery
starts and no UE-slot is lost to recovery (the first version of the model counted them as beam failures and left
about 3.4 % of the UE-slots in recovery). Blockage costs ~4 % of the mean throughput; without P2/P3 the
misalignment triples (0.001 → 0.003 dB) but the throughput hardly changes, because the 8 × 4 codebook is wide;
`max_weight` (PF) loses mean and tail throughput against round robin here; 2 RF chains gain ~5 % mean and ~16 %
median throughput. These numbers are a plausibility and sensitivity check, not a calibration.

## 11. Limitations

- Beam gains use the geometric direction of each link: in NLOS the real channel arrives from several clusters,
  so the array gain and the misalignment loss are overestimated. A cluster-level model (TR 38.901 §7.5 with the
  beam weights applied to every cluster) is future work.
- Association and the handover measurements use the best-beam RSRP; the geometry SINR uses the expected
  interferer beams (§2.3), but the handover-failure check of `rrm/handover.py` assumes every interferer on its best
  beam (pessimistic). Blockage does not trigger a handover by itself.
- The blockage is beam-agnostic (§4).
- Analog beams are combined with the SISO path only (no MIMO, no RIS, no carrier aggregation, no RAN slicing: each
  combination raises an error); hybrid digital precoding is not modelled.
- Downlink only; the SSB burst is instantaneous; beam procedures have no control overhead; the RRC
  re-establishment after a radio link failure has no delay; a failure on the best beam is a coverage failure
  without random access (§5).
- With isotropic UE elements the UE panel has a mirror back lobe (§2.2).
- Values marked "to be confirmed": `Q_out` SINR (−8 dB), recovery delay (10 ms), candidate threshold (−110 dBm),
  the L1-RSRP interval edges, the SSB limits between FR1 and FR2, the TR 38.901 30 GHz calibration values of the
  catalog scenario, blockage parameters.

## 12. References

- 3GPP TS 38.213 V17, *NR; Physical layer procedures for control*: §4.1 (cell search, SS/PBCH block candidates,
  `L_max`), §6 (link recovery procedures).
- 3GPP TS 38.214 V17, *NR; Physical layer procedures for data*: §5.2.1.4 (reporting configurations,
  `nrofReportedRS`), §5.2.1.4.3 (L1-RSRP reporting).
- 3GPP TS 38.215 V17, *NR; Physical layer measurements*: §5.1.1 (SS-RSRP).
- 3GPP TS 38.321 V17, *NR; MAC protocol specification*: §5.17 (beam failure detection and recovery procedure).
- 3GPP TS 38.331 V17, *NR; RRC*: `RadioLinkMonitoringConfig` (`beamFailureInstanceMaxCount`,
  `beamFailureDetectionTimer`), `BeamFailureRecoveryConfig` (`rsrp-ThresholdSSB`, `beamFailureRecoveryTimer`),
  `ssb-periodicityServingCell`, `CSI-ReportConfig`.
- 3GPP TS 38.133 V17, *NR; Requirements for support of radio resource management*: §8.5 (link recovery),
  §10.1.6.1 (L1-RSRP and differential L1-RSRP reporting mapping).
- 3GPP TS 38.101-2 V17, Table 5.3.2-1 (FR2 transmission bandwidth configuration).
- 3GPP TS 38.104 V17, §5.1 (FR1 and FR2 frequency ranges).
- 3GPP TR 38.901 V17.0.0, §7.1.3 (LCS/GCS), §7.3 (antenna model), §7.6.4.1 (blockage model A), Tables
  7.8-1/7.8-2 (calibration).
- M. Giordani, M. Polese, A. Roy, D. Castor, M. Zorzi, "A tutorial on beam management for 3GPP NR at mmWave
  frequencies", *IEEE Commun. Surveys Tuts.*, 21(1), 2019.
- G. R. MacCartney, T. S. Rappaport, S. Rangan, "Rapid fading due to human blockage in pedestrian crowds at 5G
  millimeter-wave frequencies", *IEEE GLOBECOM*, 2017.
- V. Raghavan et al., "Statistical blockage modeling and robustness of beamforming in millimeter-wave systems",
  *IEEE Trans. Microw. Theory Techn.*, 67(7), 2019.
