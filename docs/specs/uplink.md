# Spec: Uplink (PUSCH) — power control, UL SINR, SRS CSI, BSR, HARQ and duplexing

> Kinds: `ul_power_control`, `duplex`, `bsr` (new in interfaces v1.4); the UL reuses the kinds
> `csi`, `link_adaptation`, `link_abstraction`, `harq`, `scheduler`, `traffic`, `metric` and
> `observation`. Modules: `uplink/path.py` (engine path; the TB part is the shared
> `core/tb_pipeline.py`), `uplink/power_control.py`, `uplink/duplex.py`, `uplink/bsr.py`, `uplink/metrics.py`, `rl/ul_observations.py`.
> Scenario keys: `link: dl | ul | both` and the `uplink:` section.

## 1. Purpose and scope

The engine simulates the downlink (PDSCH) by default. This spec adds the uplink (PUSCH) as
additive components, so that a scheduler (classic or DRL) can be studied on the UL with the
same channel, link-to-system and MAC machinery:

- UE transmit power from open-loop fractional pathloss compensation, optional closed-loop
  TPC accumulation and the P_CMAX cap, with the power headroom (TS 38.213 §7.1.1, §7.7);
- per-PRB UL SINR at every gNB with the inter-cell interference of the UEs **actually
  scheduled** on that PRB in the other cells;
- a simplified SRS-based UL CSI (period and delay) or an ideal mode;
- UL MCS tables (TS 38.214 §6.1.4.1), UL HARQ, buffer status reports (BSR) and scheduling
  requests (SR) for the gNB's knowledge of the buffers, and UL grants;
- FDD (separate UL carrier) and TDD (slot pattern such as `DDDSU`).

Out of scope (see §13): UL MIMO and MU-MIMO, gNB receive combining over several antennas,
PUCCH/SRS/PRACH overhead and power, the transform-precoding waveform penalty (PAPR/MPR),
symbol-level special slots.

## 2. Configuration and slot order

```yaml
link: ul            # dl (default) | ul | both
uplink:
  duplex: fdd                                   # or {name: tdd, params: {pattern: DDDSU, special: dl}}
  power_control: {name: fractional, params: {p0_dbm: -87, alpha: 0.8, p_cmax_dbm: 23}}
  bsr: periodic                                 # or ideal
  csi: {name: ideal, params: {delay_slots: 2, period_slots: 1}}   # SRS-like UL CSI
  # optional, default = the DL choice (same instance with link: ul, a copy with link: both):
  # link_adaptation, link_abstraction, harq, scheduler, traffic
  gnb_noise_figure_db: 5.0
  ue_antenna_gain_db: 0.0
  bandwidth_mhz: null        # FDD UL carrier with link: both (null = DL bandwidth)
  phr_aware: true            # §7.3
  mcs_backoff: true          # §7.4
```

- `link: ul` — the simulated link is the UL. `begin_slot()` returns the UL `SlotContext`
  (`ctx.link == "ul"`), `end_slot(alloc)` processes a UL allocation, and `Simulator.scheduler`,
  `traffic`, `harq`, `la`, `link`, `csi` are the UL instances. The sections `mac.scheduler`,
  `traffic`, `phy.harq`, `phy.link_adaptation` and `phy.link_abstraction` configure the UL
  unless `uplink.*` overrides them. Every existing metric then measures the UL.
- `link: both` — DL and UL in the same run. `begin_slot()` returns the DL context and
  `Simulator.ul_ctx` the UL one; `step(action=..., ul_action=...)` and
  `end_slot(alloc, ul_allocation=None)` drive both. The UL report is
  `report.extra["ul_report"]`. The UL uses separate instances of the DL components (same spec
  unless `uplink.*` says otherwise).
- `link: dl` — unchanged and bit-exact with interfaces v1.3. An `uplink:` section with a TDD
  `duplex` blanks the DL in the UL slots.

UL part of a slot (after mobility, large scale, handover and fading, which are shared with the
DL — steps 1–3 of `ARCHITECTURE.md`):

1. UE traffic arrivals (stream `ul_traffic`) → `bsr.update(slot, ue_buffers)`;
2. DL pathloss estimate, open-loop PSD and per-PRB headroom (§3);
3. in UL slots: SRS measurement with the interference each gNB measured in the previous UL
   slot (§6) → `csi.measure`; then `csi.available` → `la.rb_estimates`;
4. PHR-aware buffer cap (§7.3) → UL `SlotContext` → UL scheduler (or an RL agent);
5. P_CMAX cap per allocation and MCS back-off (§7.4) → per-PRB SINR with the actual UL
   interference (§5) → effective SINR → TPC (§3.3) → HARQ combining → BLER → decode (stream
   `ul_link`) → HARQ feedback → UE buffer delivered/lost/requeued, OLLA, EWMA → UL report.

## 3. Power control (TS 38.213 §7.1.1)

### 3.1 PUSCH transmit power

For one carrier, one BWP and closed-loop index l = 0, TS 38.213 §7.1.1 gives the PUSCH power in
transmission occasion i:

    P_PUSCH(i) = min{ P_CMAX,  P_O_PUSCH + 10·log10(2^μ · M_RB(i)) + α·PL + Δ_TF(i) + f(i) }   [dBm]

with P_O_PUSCH = P_O_NOMINAL_PUSCH + P_O_UE_PUSCH (here one parameter `p0_dbm`), α ∈ {0, 0.4,
0.5, …, 1} (`alpha`), M_RB the number of allocated PRBs, μ the numerology, PL the DL pathloss
estimate, Δ_TF = 0 (K_S = 0, TS 38.213 §7.1.1) and f the closed-loop state. The requested power
spectral density per PRB is

    PSD = P_O + 10·log10(2^μ) + α·PL + f      [dBm / PRB]

and the UE is **power limited** when PSD + 10·log10(M_RB) > P_CMAX; then each PRB carries
P_CMAX − 10·log10(M_RB). The power is floored at `p_min_dbm` (−40 dBm). α = 1 equalizes the
received PSD of the UEs that are not power limited (full compensation); α < 1 lets UEs close to
their cell transmit a higher received PSD (higher SINR) and cell-edge UEs a lower one (less
interference to the neighbours).

**Pathloss estimate.** PL = referenceSignalPower − higher-layer-filtered RSRP (TS 38.213
§7.1.1). At system level this is `PL = −(coupling_db[serving, u] + G_UE)` where `coupling_db`
already holds the gNB antenna gain, the pathloss and the shadowing (positive SF = gain) of the
serving link; the measurement is ideal (no L3 filter error).

### 3.2 UE transmitter

- P_CMAX = 23 dBm (power class 3, TS 38.101-1 §6.2.1; ITU-R M.2412 UE max power 23 dBm);
  no MPR/A-MPR back-off.
- One transmit antenna, gain `ue_antenna_gain_db` = 0 dBi (ITU-R M.2412 UE antenna gain). The
  same gain enters the PL estimate (RSRP is measured with the same antenna) and the UL link
  budget.
- gNB receiver noise figure `gnb_noise_figure_db` = 5 dB (ITU-R M.2412 BS noise figure):
  N_PRB = −174 dBm/Hz + 10·log10(12·SCS) + NF_gNB.

### 3.3 Closed loop (accumulation)

`closed_loop: accumulated` enables TS 38.213 §7.1.1 accumulation `f(i) = f(i−1) + δ`, with δ from
Table 7.1.1-1 (accumulated column: −1, 0, +1, +3 dB). The standard does not define how the gNB
picks the TPC command; the component uses a SINR-target rule on the effective SINR of each PUSCH
(before HARQ combining):

    e = sinr_target_db − SINR_eff;  δ = +3 if e > big_step_db, +1 if e > hysteresis_db,
                                     −1 if e < −hysteresis_db, else 0

Per TS 38.213 §7.1.1 positive commands are not accumulated while the UE transmits at P_CMAX and
negative ones while it is at its minimum power. The command takes effect from the next UL
transmission (the DCI-to-PUSCH delay is not modelled). The accumulation restarts at 0 on a
serving-cell change.

### 3.4 Power headroom (TS 38.213 §7.7.1)

Type-1 PH for an actual PUSCH: `PH = P_CMAX − {P_O + 10·log10(2^μ·M_RB) + α·PL + f}`; without a
PUSCH, the reference-format (virtual) PH `P_CMAX − {P_O + α·PL + f}`. The UL report carries the
true PH (`ue["phr_db"]`). The gNB sees the headroom of a 1-PRB PUSCH (`ctx.phr_db`), quantized
to 1 dB and clipped to the reporting range [−32, 38] dB (TS 38.133 §10.1.17; the 1 dB uniform
step is a simplification of the report mapping). From it the scheduler knows the largest number
of PRBs a UE can fill at its full PSD: `m_max = floor(10^(PH_1PRB/10))`.

## 4. Channel reuse, reciprocity and FDD/TDD carriers

The UL gain of the link (gNB c, UE u, UL PRB b) is

    G[c,u,b] = 10^((coupling_db[c,u] + G_UE)/10) · g[c,u,b']

with the large scale of the engine (`LinkState.coupling_db`: pathloss, shadowing, gNB antenna
pattern, O2I) and a small-scale fading realization `g` of the slot produced by the `fading`
component (dense, flat or sparse `FadingOutput`):

- **TDD** — `g` is the DL realization of the slot: channel **reciprocity** (same carrier and the
  same propagation paths in both directions, TR 38.901 §7.6). UL PRB b reads the DL fading column
  `b' = floor(b·B_DL/B_UL)` (identity here: one carrier).
- **FDD, `link: both`** — the paired carriers are tens of MHz apart, far beyond the coherence
  bandwidth, so the small scale is **not** reciprocal: the UL path owns a second instance of the
  fading component (same spec, its own state) driven by the RNG stream `ul_fading`, on the UL PRB
  grid (`uplink.bandwidth_mhz`, TS 38.101-1 Table 5.3.2-1). Only the large scale (pathloss,
  shadowing, LOS, antenna pattern) is common to both links. The DL stays bit-exact (separate
  instance and stream).
- **FDD, `link: ul`** — no DL is simulated, so the engine's own fading instance (stream
  `fading`) is the UL channel; no second draw is needed.

The large scale is computed at `carrier.fc_ghz` for both links (a separate UL carrier frequency
for the pathloss and the Doppler is not modelled yet). Interfering links that the fading component does not detail
(sparse output) use the mean gain `background`, as in the DL.

## 5. UL SINR with inter-cell interference

Let `o[c,b]` be the UE scheduled by cell c on PRB b (−1 if none) and `p_u` the PSD of UE u in
the slot [mW per PRB] after the P_CMAX cap (§3.1). The SINR of the PUSCH of u = o[c,b] at its
serving gNB c is

    SINR[u,b] = p_u · G[c,u,b] / ( Σ_{c' ≠ c, o[c',b] ≥ 0} p_{o[c',b]} · G[c, o[c',b], b]  +  N_PRB )

The interference is therefore **per PRB and depends on the UL schedules of the other cells in
the same slot**. Within a cell the UL is orthogonal (one UE per PRB, OFDMA/SC-FDMA). The engine
builds the [C, K] matrix of received powers of the K scheduled (cell, PRB) transmissions at
every gNB in one vectorized step (`K ≤ C·B`) and accumulates it per (cell, PRB) with
`bincount`. The interference measured by each gNB on each PRB, `I[c,b]` (own transmission
excluded), is kept for the next SRS estimate (§6) and its mean gives the interference over
thermal `IoT_c = 10·log10((mean_b I[c,b] + N_PRB)/N_PRB)` (`report.cell["iot_db"]`).

The per-PRB SINR goes through the configured `link_abstraction` (MIESM/EESM/Shannon), HARQ
combining, BLER and decode exactly like the DL ([link_abstraction](link_abstraction.md),
[csi_harq_la](csi_harq_la.md)).

## 6. UL CSI: SRS-based (simplified) or ideal

The gNB estimates the UL channel from the sounding reference signal (TS 38.211 §6.4.1.4, TS
38.214 §6.2.1). The model measures, in every UL slot, the per-PRB SINR the UE would have with
its open-loop PSD capped at P_CMAX for one PRB (`PSD_ref = min(PSD, P_CMAX)`) and the
interference the serving gNB measured in the **previous UL slot**:

    γ_SRS[u,b] = PSD_ref,u · G[c_u,u,b] / ( I_prev[c_u,b] + N_PRB )

(noise only before the first UL slot). The measurement feeds the `uplink.csi` component, by
default `csi/ideal` with `delay_slots: 2` (SRS-to-scheduling delay) and `period_slots: 1`
(SRS periodicity; in TDD a measurement exists only in UL slots, so choose a period that hits
them). `delay_slots: 0` gives the ideal mode (still with previous-slot interference, the only
causal choice). Any `csi` component that reads `SinrMeasurement.sinr_rb_lin` works; the
SRS power, comb and hopping are not modelled.

## 7. Buffer knowledge, grants and MCS

### 7.1 Buffer status reports and scheduling requests (TS 38.321 §5.4.4, §5.4.5)

The UL scheduler sees the buffer the gNB believes each UE has (`ctx.bsr_bits`):

- `bsr/ideal`: the exact UE buffer, without delay (upper bound).
- `bsr/periodic`: a periodic BSR every `period_slots` (periodicBSR-Timer; UE u reports when
  (slot − u) mod period = 0) and a **regular** BSR when data arrives at a UE whose known buffer is
  0: the UE waits for its next SR opportunity (`sr_period_slots`, offset u), the gNB answers with
  a grant after `sr_grant_delay_slots`, and the BSR becomes usable `delay_slots` later. The value
  is the buffer at the trigger quantized with the 5-bit **Short BSR** table (TS 38.321 Table
  6.1.3.1-1; the gNB takes the upper bound of the reported interval; index 31, "> 150 000
  bytes", is treated as unbounded) or exact (`quantization: none`). Every new-data grant
  decrements the known buffer immediately; a delivered report subtracts what was granted since
  its trigger. The Long BSR format (Table 6.1.3.1-2) and logical-channel groups are not modelled.

### 7.2 UL grants and HARQ

The UL `SlotContext` has the same first-class fields as the DL one, so every `MetricScheduler`
rule (RR, PF, M-LWDF, …) and the RL action materializer work unchanged; the allocation is the
UL grant of the slot (DCI 0_x with K2 = 0 for new TBs: the grant and the PUSCH are in the same
slot). UL HARQ reuses the `harq` kind: NR UL HARQ is asynchronous and adaptive (TS 38.321 §5.4.2;
no PHICH). The UL instance of `harq/nr` runs with the PUSCH semantics (`set_duplex(..., link="ul")`,
§8.1): there is no K1, the gNB decodes the PUSCH in its own slot (delivery and OLLA in that slot),
and a retransmission needs a new grant, sent `gnb_proc_slots` later and applied K2 slots after the
DCI (`k2_slots`, default j(μ) of TS 38.214 Table 6.1.2.1.1-4). In FDD the UL HARQ RTT is then
`gnb_proc_slots + K2` (2 slots at μ ≤ 1). Retransmissions are placed first by the scheduler
(adaptive RB choice).

### 7.3 PHR-aware buffer cap (`phr_aware`)

A power-limited UE gains nothing from more PRBs than it can fill at its full PSD, and the extra
PRBs would lower its PSD and its MCS. With `phr_aware: true` the buffer handed to the scheduler
is `min(BSR, Σ of the m_max best per-PRB bit estimates)` for the UEs with `m_max < B` (§3.4),
so the base scheduler's buffer trimming gives the remaining PRBs to other UEs (a soft cap: the
trim works on whole PRBs and on the PRBs the UE actually won, so a UE can end with a few PRBs more
than `m_max`). `ctx.bsr_bits`
keeps the uncapped report.

### 7.4 MCS back-off (`mcs_backoff`)

The CSI estimate assumes `PSD_ref`. If an allocation of M PRBs makes the UE power limited, its
actual PSD is lower by `Δ = PSD_ref − (P_CMAX − 10·log10 M)` dB. With `mcs_backoff: true` the
engine re-runs `link_adaptation.decide` for those new TBs with the CSI SINR scaled by −Δ (a TB
whose TBS becomes 0 releases its PRBs). Retransmissions keep their MCS.

### 7.5 MCS tables (TS 38.214 §6.1.4.1)

CP-OFDM PUSCH uses the PDSCH tables 5.1.3.1-1/-2/-3 (`mcs_table: 1..3`). With transform
precoding (DFT-s-OFDM) TS 38.214 §6.1.4.1 uses Table 6.1.4.1-1 (64QAM) — `mcs_table: 4` in
`vektorran.phy.tables`, with q = 2 (π/2-BPSK, `tp-pi2BPSK`, not configured): rows 0–27 valid,
28–31 reserved. All its (Qm, R) pairs are PDSCH table 1 pairs (without 64QAM R = 438/1024), so
the BLER curves of the link abstraction apply unchanged. The waveform's PAPR advantage (lower
MPR) and its receiver are not modelled: the table only changes the MCS set.

## 8. Duplexing

- `duplex/fdd`: both links in every slot (paired spectrum, TS 38.104 §5.4).
- `duplex/tdd`: a periodic pattern of `D`, `U` and `S` slots aligned at slot 0 (TS 38.213 §11.1,
  `tdd-UL-DL-ConfigurationCommon`). The engine has slot granularity: a special slot (e.g.
  10 DL : 2 GP : 2 UL symbols at μ = 1) belongs entirely to the link `special` (`dl` default,
  `ul`, or `guard` = no transmission). With `DDDSU` and `special: dl`, 4/5 of the slots are DL
  and 1/5 UL (the real 10:2:2 split gives (3 + 10/14)/5 = 74 % DL and (1 + 2/14)/5 = 23 % UL
  symbols; the approximation overstates the DL by ~6 % and understates the UL by ~13 %).

In a slot not owned by a link the engine forces an empty allocation for that link (the
scheduler is not called by `step`), does not update its EWMA throughput, and keeps the previous
interference state; UL slots in TDD are the only ones with SRS measurements. Throughputs are
averaged over **all** slots, so they include the duplexing factor (as the IMT-2020 spectral
efficiencies of ITU-R M.2412 do).

### 8.1 TDD-aware HARQ and CSI timing

The duplex is handed to the HARQ and CSI components through the optional hook
`set_duplex(duplex, link)` (`vektorran.uplink.duplex.attach_duplex`, called by the UL path
after `reset`). Every slot offset then points to the **nearest valid slot** of the pattern — a
simplified but standard-consistent choice of the signalled K1/K2 (the gNB may signal larger
values; the model always takes the smallest feasible one). With FDD (or no duplex) nothing
changes.

| What | Rule | Reference |
|---|---|---|
| PDSCH HARQ-ACK (`link = "dl"`) | PUCCH in the first UL slot ≥ t + `k1_slots`; retx eligible `gnb_proc_slots` later (the DL scheduler only runs in DL slots) | TS 38.213 §9.2.3 |
| PUSCH decoding (`link = "ul"`) | HARQ events (delivery, OLLA) in the PUSCH slot t (the gNB decodes it); no K1 | TS 38.321 §5.4.2 |
| PUSCH retransmission grant | DCI 0_x in the first DL slot d ≥ t + `gnb_proc_slots`, PUSCH in the first UL slot ≥ d + K2; K2 = `k2_slots` or j(μ) = 1, 1, 2, 3 for μ = 0..3 | TS 38.214 §6.1.2.1, Table 6.1.2.1.1-4 |
| DL CSI-RS measurement | only in DL slots; an occasion `(t − offset) mod period = 0` that falls in a non-DL slot is measured in the next DL slot | TS 38.214 §5.2.2.5 (CSI reference resource in a DL slot) |
| DL CSI report | usable from the first UL slot (PUCCH) ≥ t_meas + delay | TS 38.214 §5.2.1.4 |
| UL CSI (SRS) | measured by the gNB in UL slots, delay unchanged | §6 |

Worked timing for `DDDSU` (`special: dl`, D = slots 0–3, U = slot 4), `k1_slots = 2`,
`gnb_proc_slots = 1` (tested in `tests/test_harq_nr.py`):

| PDSCH slot | 0 | 1 | 2 | 3 (S) |
|---|---|---|---|---|
| HARQ-ACK (PUCCH) slot | 4 | 4 | 4 | 9 |
| retransmission eligible from | 5 | 5 | 5 | 10 |

| PUSCH in slot 4, K2 = | 1 | 2 | 4 | 5 |
|---|---|---|---|---|
| retransmission PUSCH slot | 9 | 9 | 9 | 14 |

In `DDDSU` the HARQ RTT is therefore 5 to 10 slots instead of the FDD value of 3: this is why
TDD needs more HARQ processes (default 16). The new-transmission grant is not delayed (K2 = 0
for new TBs, §7.2).

**`link: dl` with a TDD duplex.** The DL HARQ/CSI hook is attached by the UL path, i.e. for
`link: ul | both`. With `link: dl` the engine has to call
`attach_duplex((harq, csi), duplex, "dl")` after `reset` (pending engine hook); until then the
DL HARQ/CSI timing of a `link: dl` TDD run stays the FDD one (the DL is still blanked in the U
slots).

## 9. Scheduling, RL and `SlotContext`

The UL context has `link = "ul"`, `phr_db` [U] (quantized 1-PRB headroom, §3.4) and `bsr_bits`
[U] (§7.1), plus the usual fields computed on the UL: `sinr_est_db`/`bits_per_rb` from the SRS
CSI and the UL link adaptation (OLLA keeps a separate offset per UE), `buffer_bits` = BSR with
the PHR cap, `harq_free`/`retx` from the UL HARQ, `avg_tput_bps` = UL EWMA. `ctx.action` works
as in the DL: with `link: ul`, `Simulator.step(action=...)`; with `link: both`,
`step(ul_action=...)` targets `Simulator.ul_ctx`.

The gymnasium environment `VektorRAN/Scheduling-v0` runs on the UL with the scenario override
`link: ul` (e.g. `VektorRanEnv("drl_small", overrides={"link": "ul"})`); the observation
`ul_ue_features` appends `phr = (PH + 32)/70` and `bsr = log1p(bytes)/log1p(1e8)` (unbounded
report = 1) to the `ue_features` columns. The neutral action of `scores` is proportional fair
on the UL too (`tests/test_rl_uplink.py`).

## 10. Metrics

Metric `uplink` (reads the UL report, works with `link: ul` and `link: both`):

| key | definition |
|---|---|
| `ul_mean/p5/p50/p95_ue_tput_mbps` | delivered UL bits / simulated time, per UE |
| `ul_mean_cell_tput_mbps` | mean over cells |
| `ul_avg_se_bps_hz` | cell throughput / UL bandwidth (ITU-R M.2412 §7.1.2 average SE per TRxP) |
| `ul_p5_user_se_bps_hz` | 5 % UE throughput / UL bandwidth (ITU-R M.2412 §7.1.1) |
| `ul_mean/p5/p50_sinr_eff_db` | per-UE mean effective PUSCH SINR over its transmissions |
| `ul_tx_power_p5/p50/p95_dbm` | UE transmit power of the PUSCH transmissions (0.25 dB bins) |
| `ul_power_limited_frac` | fraction of transmissions with type-1 PH ≤ 0 (at P_CMAX) |
| `ul_phr_p5/p50/p95_db` | true PH over all UE-slots of UL slots (type-1, virtual without PUSCH) |
| `ul_initial_bler`, `ul_bler` | NACK fraction of first transmissions / of all transmissions |
| `ul_mean_iot_db` | mean interference over thermal at the gNBs |
| `ul_slot_fraction` | fraction of slots that are UL slots |

With `link: ul` the generic metrics (`throughput`, `sinr`, `bler`, `jain`) also measure the UL.

## 11. Validation (sanity check against ITU-R M.2412 / TR 38.913)

Setup: catalog `3gpp_uma_ul` (TR 38.901 UMa, 19 sites × 3 sectors, 10 UEs per cell, 80 %
indoor, 3.5 GHz, 20 MHz, μ = 1, full buffer, PF, ideal BSR, SRS CSI with 2-slot delay,
OLLA on MCS table 1), 400 slots × 2 seeds per point (`python examples/11_uplink.py --workers 2`).
SE values per ITU-R M.2412 §7.1 (UL bandwidth, all slots).

| α | P0 [dBm] | avg SE [b/s/Hz/cell] | 5 % user SE [b/s/Hz] | mean SINR_eff [dB] | IoT [dB] | at P_CMAX | initial BLER |
|---|---|---|---|---|---|---|---|
| 1.0 | −110 | 1.003 | **0.0029** | 6.3 | 3.2 | 0.28 | 0.12 |
| 1.0 | −106 | 1.211 | 0.0021 | 8.1 | 5.3 | 0.37 | 0.13 |
| 1.0 | −102 | 1.344 | 0.0016 | 9.1 | 7.7 | 0.45 | 0.15 |
| 1.0 | −98 | 1.434 | 0.0012 | 9.7 | 10.2 | 0.55 | 0.17 |
| 0.8 | −95 | 0.575 | 0.0035 | 1.6 | 1.0 | 0.08 | 0.15 |
| 0.8 | −91 | 0.895 | **0.0040** | 4.7 | 2.1 | 0.13 | 0.12 |
| 0.8 | −87 | 1.190 | 0.0028 | 7.1 | 4.0 | 0.22 | 0.13 |
| 0.8 | −83 | 1.405 | 0.0019 | 8.6 | 6.6 | 0.33 | 0.14 |
| 0.8 | −79 | **1.502** | 0.0014 | 9.3 | 9.6 | 0.44 | 0.16 |
| 0.6 | −80 | 0.229 | 0.0000 | −5.6 | 0.3 | 0.00 | 0.30 |
| 0.6 | −74 | 0.549 | 0.0005 | −0.1 | 1.0 | 0.00 | 0.22 |
| 0.6 | −68 | 1.016 | **0.0027** | 4.8 | 3.1 | 0.08 | 0.17 |
| 0.6 | −62 | 1.398 | 0.0020 | 7.8 | 7.2 | 0.21 | 0.15 |

Checks:

1. **Open-loop behaviour (TS 38.213 §7.1.1).** For every α, each +4 dB of P0 adds 2–3 dB of IoT
   (α = 1: +2.1, +2.4, +2.5 dB) and pushes
   more UEs to P_CMAX. The average SE grows with P0 and saturates (+0.07 b/s/Hz/cell for the last
   4 dB step at α = 0.8), while the 5 % user SE has an interior optimum. This is the expected
   fractional power-control trade-off (Simonsson & Furuskär 2008; Castellanos et al. 2008).
2. **Fractional vs. full compensation.** α = 0.8 reaches the best 5 % user SE of the grid
   (0.0040 at P0 = −91 dBm, +38 % over the best α = 1 point) and also the best average SE (1.50
   at P0 = −79 dBm). α = 0.6 needs a much higher P0 (optimum near −68 dBm) and never reaches the
   α = 0.8 edge performance. The best P0 rises by about 20 dB per 0.2 of α decrease, as expected
   from α·PL with median pathlosses near 100–120 dB. The ITU-R M.2412 evaluation configurations
   use α = 0.8 with P0 around −86 dBm for macro eMBB. Our optimum for the cell edge (−91 dBm) is
   within 5 dB of that setting, and −87 dBm (the catalog default) is within 1 dB.
3. **Power headroom.** With the catalog default (α = 0.8, P0 = −87 dBm) 22 % of the PUSCH
   transmissions are at P_CMAX, the median UE power is ≈ 13–14 dBm and the median PH ≈ 11 dB
   (TDD run below). Only the deep-indoor cell-edge UEs are power limited, which is the regime
   the TR 38.802 / TR 38.913 UL evaluations target.
4. **TDD (`3gpp_uma_tdd`, DDDSU, 800 slots):** 80 % DL and 20 % UL slots exactly. DL mean UE
   throughput 2.92 Mbit/s (p5 0.39), UL 0.49 Mbit/s (p5 0.011). UL p50 power 13.75 dBm, p50 PH 11
   dB.
5. **Absolute level.** The ITU-R M.2410 UL requirements (Dense Urban eMBB: 5 % user SE 0.15,
   average 5.4 b/s/Hz/TRxP) assume massive-MIMO receivers (e.g. 32+ Rx antennas). Here the gNB
   has **one receive antenna** (§13), 80 % of the UEs are indoors (O2I loss up to ~20–30 dB at
   3.5 GHz) and 10 UEs share each cell's PRBs under PF. The 5 % user SE is therefore two orders of
   magnitude lower, and the average SE about 3–4× lower. The validation is about trends and
   orders of magnitude of power, PH and IoT, not about the IMT-2020 figures. Adding gNB receive
   combining is the main open item for an absolute comparison.

## 12. Tests

`tests/test_uplink.py`: power-control hand checks (open loop, P_CMAX cap, PH, virtual PH, full
compensation, TPC accumulation and the P_CMAX freeze), TDD slot accounting (component and
engine), Short BSR table and BSR timing, MCS table 4, contracts of the new kinds, per-PRB UL
SINR against a brute-force interference sum, PHR-aware cap and MCS back-off, `link: both` UL
equal to `link: ul` (common random numbers), config round trip, and the DL regression (DL runs
bit-exact with and without an `uplink:` section and with `link: both`; the DL digests of
`minimal`, `drl_small` and `3gpp_uma` were also checked equal to the pre-uplink engine, and again
after the FDD fading / TDD timing change, with and without `link: both`), DDDSU DL CSI timing
(no measurement in U slots, occasion moved to the next DL slot, report on the next U slot), FDD
UL fading independent of the DL (correlation < 0.1, same mean) and TDD UL fading equal to the DL
realization, the dense sparse-gain map against a direct search, and the MCS back-off leaving the
caller's allocation untouched. `tests/test_harq_nr.py`: the DDDSU K1/K2 tables of §8.1, default
K2 = j(μ) and the FDD timings. Slow: short runs of `3gpp_uma_ul` and `3gpp_uma_tdd`. `tests/test_rl_uplink.py`:
neutral action = PF on the UL, PHR/BSR observation columns.

## 13. Deviations and limitations

- SISO only (`phy.mimo` must be off): no UL MIMO/MU-MIMO and no gNB receive combining over
  several antennas — the gNB array gain enters only through the antenna pattern of `coupling_db`.
  This is the main reason why absolute SE values are far below the IMT-2020 requirements
  (which assume massive-MIMO receivers).
- New-TB grant and PUSCH in the same slot (K2 = 0; retransmissions use K2, §8.1). The TPC
  command is computed from the PUSCH of slot t (effective SINR before HARQ combining) and applied
  from the next UL transmission: the DCI-to-PUSCH delay K_PUSCH of TS 38.213 §7.1.1 is not
  modelled (documented simplification).
- K1/K2 always take the nearest valid slot of the TDD pattern (§8.1).
- No PUCCH/SRS/PRACH resources or power; all PRBs are available to the PUSCH; Δ_TF = 0; no MPR.
- Ideal DL pathloss estimate; FDD has an independent UL fading realization but the large scale
  at the DL carrier frequency (§4).
- Slot-level TDD (§8); SRS measures all PRBs at once.
- Short BSR only, one logical-channel group; PHR known at the gNB with no delay.

## References

- 3GPP TS 38.213 V17, §7.1.1 (PUSCH power control, Table 7.1.1-1), §7.7.1 (power headroom),
  §11.1 (slot configuration).
- 3GPP TS 38.214 V17, §6.1.4.1 (PUSCH MCS, Table 6.1.4.1-1), §6.1.4.2 (TBS), §6.2.1 (SRS).
- 3GPP TS 38.321 V17, §5.4.2 (UL HARQ), §5.4.4 (SR), §5.4.5 (BSR), §6.1.3.1 (BSR MAC CE,
  Table 6.1.3.1-1), §6.1.3.8 (PHR MAC CE).
- 3GPP TS 38.133 §10.1.17 (power headroom report mapping).
- 3GPP TS 38.101-1 §6.2.1 (UE power class), Table 5.3.2-1 (N_RB).
- 3GPP TS 38.211 §6.4.1.4 (SRS).
- 3GPP TR 38.901 V17 §7 (channel model used by both links).
- 3GPP TR 38.913 V17 §7 (key performance indicators and evaluation), TR 38.802 V14 Annex A
  (NR system-level evaluation assumptions, including UL power control).
- ITU-R M.2410-0 (minimum requirements: 5th-percentile user and average spectral efficiency).
- ITU-R M.2412-0 §7.1 (SE definitions), §8.4 (evaluation configurations: UE power 23 dBm, UE
  antenna gain 0 dBi, BS noise figure 5 dB, UL power-control parameters).
- A. Simonsson, A. Furuskär, "Uplink power control in LTE — overview and performance",
  IEEE VTC 2008-Fall.
- C. U. Castellanos et al., "Performance of uplink fractional power control in UTRAN LTE",
  IEEE VTC 2008-Spring.
