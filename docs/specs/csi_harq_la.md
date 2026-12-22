# Spec: CSI (CQI/PMI/RI), HARQ and Link Adaptation with OLLA

> Kinds: `csi`, `harq`, `link_adaptation`. Modules: `phy/csi/`, `phy/harq/`, `phy/la/`.
> Dependencies: `phy_tables.md` (tables, TBS), `link_abstraction.md` (ESM, BLER, CQI from the BLER target).
> Clean-room: TS 38.214, TS 38.331, TS 38.321 and the cited literature.
> v1 scope: **downlink (PDSCH)**, 1 TB per UE, ν ≤ 4. Uplink: same structure, future spec.

## 1. Purpose
- `csi`: produce, per UE, CQI reports (wideband and per subband), PMI and RI, with periodicity, offset and delivery
  delay; keep the "last CSI available at the gNB".
- `harq`: manage the HARQ processes per UE (new TB / retransmission), RV, combining (Chase or IR), ACK/NACK delay,
  maximum number of transmissions, discard.
- `link_adaptation`: choose the MCS (and confirm ν) from the available CSI + OLLA correction.

## 2. Order in the slot (from ARCHITECTURE.md)
Step 5 (available CSI) → 6 (the scheduler uses `ctx.csi` and `ctx.harq`; the LA chooses the MCS) →
7–8 (SINR, BLER, ACK/NACK draw) → 9 (`harq.feedback`, `la.update` OLLA) →
the CSI measurement of the slot is made in step 7 (with the actual interference of the slot) and queued for future
delivery.

## 3. CSI

### 3.1 Interface
```python
class CsiModel(Protocol):                      # kind "csi"
    def measure(self, t: int, sinr_meas: SinrMeasurement) -> None      # step 7, if t is a measurement instant of the UE
    def available(self, t: int) -> CsiReport                          # step 5
@dataclass
class CsiReport:              # all [U] or [U, S] (S subbands), state at the gNB
    cqi_wb: Int[U]            # 0..15
    cqi_sb: Int[U, S]         # 0..15 (already rebuilt from the differential)
    ri: Int[U]                # 1..4
    pmi: Int[U] | Int[U,S]    # codebook index (of the precoder kind), −1 if no PMI
    sinr_eff_db: Float[U]     # optional, only in "ideal_sinr" mode (non-3GPP, for research)
    age_slots: Int[U]         # t − t_measurement
    valid: Bool[U]            # False until the 1st report arrives
```
`SinrMeasurement` contains, per UE and per RB, the hypothetical post-receiver SINR for each rank ν ∈ {1..RI_max} and
candidate PMI (computed by the `sinr` module with the interference of the slot).

### 3.2 Parameters

| Parameter | Default | Range | Unit | Source |
|---|---|---|---|---|
| `period_slots` | 10 | {4,5,8,10,16,20,40,80,160,320} | slots | TS 38.331 `CSI-ReportPeriodicityAndOffset` |
| `offset_mode` | `"random"` | `random`, `zero` | – | offset per UE ∈ [0, period) drawn at reset (stream `csi/offset`) |
| `delay_slots` | 4·2^μ (= 4 ms) | 0..256 | slots | measurement→use delay at the gNB. **Corrected** (was 4 slots): for periodic/semi-persistent CSI the reference resource is at least n_CSI_ref = 4·2^μ_DL slots before the report slot (5·2^μ_DL with several resources), TS 38.214 V17.5.0 §5.2.2.5. The minimum computation times Z/Z′ (§5.4, Tab. 5.4-1/-2; μ = 1: Z′ = 11 to 69 symbols, up to 5 slots) fit in that interval |
| `mode` | `"3gpp"` | `3gpp`, `ideal_sinr`, `perfect` | – | `perfect` = no delay, measured in the same slot (upper bound) |
| `subband_size_prb` | per Tab. §3.4 | 4, 8, 16, 32 | PRB | TS 38.214 Tab. 5.2.1.4-2 |
| `report_subband` | true | bool | – | |
| `subband_differential` | true | bool | – | TS 38.214 Tab. 5.2.2.1-1 |
| `interference` | `"measured"` | `measured`, `full_load` | – | see §3.5 |
| `ri_max` | min(R, T, `phy.max_layers`, 4) | 1..4 | – | |
| `pmi_enabled` | T > 1 | bool | – | |
| `bler_target` | 0.1 (tab. 1/2), 1e−5 (tab. 3) | (0, 0.5] | – | TS 38.214 §5.2.2.1 |
| `cqi_error_std_db` | 0 | 0..3 | dB | optional Gaussian noise on γ_eff before quantization (robustness studies) |

### 3.3 Measurement and delivery instants
UE u measures in slot t if `(t − offset_u) mod period == 0`. The report measured at t is available at the gNB from
`t + delay_slots` (inclusive). If several reports arrive, the most recent one wins. Before the first one:
`valid=False`, and the scheduler treats the UE with CQI_wb = 1 (configurable `cqi_before_first_report`, default 1) —
this avoids an "invisible" UE.

**TDD** (hook `set_duplex(duplex, link="dl")` of `csi/cqi`, `csi/mimo` (inherited), `csi/ideal` and
`csi/predictive` (forwarded to its base), see [uplink](uplink.md) §8.1): a CSI-RS needs DL symbols, so no UE measures
in a non-DL slot; an occasion that falls in one is measured in the next DL slot. The report travels on the PUCCH, so it
is usable from the first UL slot ≥ `t + delay_slots`. With `link="ul"` (SRS, measured by the gNB) or FDD the timing
above is unchanged.

### 3.4 Subbands (TS 38.214 §5.2.1.4, Tab. 5.2.1.4-2)

| PRBs in the BWP | Possible subband sizes (PRB) | Simulator default |
|---|---|---|
| < 24 | N/A (wideband only) | – |
| 24 – 72 | 4, 8 | 4 |
| 73 – 144 | 8, 16 | 8 |
| 145 – 275 | 16, 32 | 16 |

S = ⌈N_RB / subband_size⌉ (the last one may be smaller). Table checked against TS 38.214 V17.5.0 Tab. 5.2.1.4-2.

### 3.5 CQI computation
1. SINR per RB/layer for the candidate rank ν and PMI: γ_{u,b,l}(ν, pmi) — receiver of the scenario,
   W = codebook precoder with index pmi, interference:
   - `measured`: from the actual allocations of the measurement slot ("flashlight" effect: the interference in the
     slot of use may differ — a realistic phenomenon);
   - `full_load`: all interfering cells active on all RBs (conservative).
2. **Wideband CQI**: ESM over all RBs × ν layers and the algorithm of `link_abstraction.md` §7 (highest CQI with
   BLER ≤ target), reference N_RE = N'_RE·N_RB.
3. **Subband CQI s**: same, restricted to the RBs of s, reference N_RE = N'_RE·|s|.
4. Differential (TS 38.214 Tab. 5.2.2.1-1, 2 bits): offset_s = CQI_s − CQI_wb quantized:

   | reported value | offset |
   |---|---|
   | 0 | 0 |
   | 1 | 1 |
   | 2 | ≥ 2 |
   | 3 | ≤ −1 |

   Reconstruction at the gNB (modelling decision; the standard only defines the report): ≥2 → +2; ≤−1 → −1;
   result clipped to [0, 15]. Table checked against TS 38.214 V17.5.0 Tab. 5.2.2.1-1.
5. `ideal_sinr` mode: also reports `sinr_eff_db` (not quantized) — useful for DRL and to isolate the effect of
   quantization.

### 3.6 RI and PMI
- The codebook and PMI indices come from the `precoder` kind (Type I single-panel, TS 38.214 §5.2.2.2.1; specified in
  the antenna spec). Only the selection rule is here.
- For each ν ≤ `ri_max`: PMI*(ν) = argmax_pmi Σ_{b,l} log2(1 + γ_{b,l}(ν, pmi)) (wideband, Shannon capacity; ties
  broken by the lowest index).
- RI = argmax_ν [ ν · eff(CQI_wb(ν, PMI*(ν))) ] where eff = efficiency of the CQI table and CQI_wb(ν) is computed with
  all ν layers in the same TB (1 codeword). Tie → lowest ν.
- PMI per subband (optional `pmi_subband=true`): argmax per subband with fixed ν = RI.
- Complexity: limit the candidates with `pmi_candidates_max` (default: the whole codebook).

### 3.7 Tests (CSI)
- C1: period=5, delay=2, offset=0: measurements at t=0,5,10; `available(1).valid=False`;
  `available(2)` reflects t=0; `available(6)` still t=0; `available(7)` reflects t=5.
- C2: `perfect`: `available(t)` = measurement in slot t with the channel of t.
- C3: equal flat SINR on all RBs → all `cqi_sb == cqi_wb`, differential 0.
- C4: differential: CQI_wb=8, true CQI_sb [8, 9, 12, 5] → reported [0,1,2,3] → rebuilt [8, 9, 10, 7].
- C5: RI: channel H = diag(10, 0.01) (high SNR on only one layer) → RI = 1; H = I with 25 dB SNR → RI = 2.
- C6: the delay increases the CQI error with mobility: with TDL at 60 km/h, the correlation between the reported CQI
  and the ideal CQI decreases with `delay_slots` (statistical test, fixed seed).

## 4. HARQ

### 4.1 Interface
```python
class Harq(Protocol):                                # kind "harq"
    def pending_retx(self, t: int) -> RetxList        # step 6: TBs waiting for retransmission (ready at t)
    def free_process(self, t: int) -> Bool[U]        # can the UE receive a new TB?
    def register_tx(self, t, ue, proc, tbs, mcs, rbs, layers, is_new) -> None
    def combine(self, ue, proc, sinr_layer_rb) -> EffectiveState   # used by step 8
    def feedback(self, t: int, ack: Bool[U_tx]) -> HarqEvents      # step 9
```
State per UE and process (arrays `[U, P]`): `active`, `tbs_bits`, `mcs`, `qm`, `n_tx`, `rv_idx`, `t_last_tx`,
`ack_due_slot`, `combine_state` (Chase: `sinr_acc[U,P,B,L]` or `sinr_eff_acc[U,P]`; IR: `mi_bits_acc[U,P]`,
`coded_bits_acc[U,P]`), `bytes_payload` (link to the queue packets — see `traffic_qos.md`).

### 4.2 Parameters

| Parameter | Default | Range | Unit | Source |
|---|---|---|---|---|
| `n_processes` | 16 | {2,4,6,8,10,12,16} (32 Rel-17) | – | TS 38.331 `nrofHARQ-ProcessesForPDSCH` (8 if absent) |
| `k1_slots` | 2 | 0..15 | slots | PDSCH→HARQ-ACK, TS 38.213 §9.2.3 `dl-DataToUL-ACK`. Engineering value, checked: N1 of capability 1 (TS 38.214 V17.5.0 Tab. 5.3-1) is 8/10/17/20 symbols (μ = 0..3, `pos0`) or up to 13/13/20/24, always < 2 slots, so K1 = 2 is feasible |
| `gnb_proc_slots` | 1 | 0..8 | slots | ACK received → retransmission possible (UL: PUSCH decoded → re-grant DCI) |
| `k2_slots` | None | 0..32 | slots | UL only: re-grant DCI → PUSCH retransmission; None = j(μ) = 1, 1, 2, 3 for μ = 0..3 (TS 38.214 §6.1.2.1, Tab. 6.1.2.1.1-4) |
| `max_tx` | 4 | 1..8 | transmissions | not normative (network configuration); common practice = 4 |
| `rv_sequence` | [0, 2, 3, 1] | permutation of {0..3} | – | usual sequence (TS 38.214 Tab. 5.1.2.1-2) |
| `combining` | `"ir"` | `ir`, `chase`, `none` | – | |
| `retx_mode` | `"adaptive"` | `adaptive`, `non_adaptive` | – | |
| `retx_priority` | true | bool | – | retx before new data |
| `on_max_tx_failure` | `"drop"` | `drop`, `requeue` | – | `requeue` emulates RLC AM (packets go back to the head of the queue) |
| `feedback_error_prob` | 0 | [0, 0.01] | – | ACK→NACK / NACK→ACK (optional) |

Minimum HARQ RTT = `k1_slots + gnb_proc_slots` (default 3 slots) + 1 (the tx slot itself).

### 4.3 Behaviour
1. **New TB**: needs a free process; `n_tx=1`, `rv=rv_sequence[0]`; records `tbs`, `mcs`, RBs, ν and the
   bytes/packets taken from the queue.
2. **ACK/NACK**: drawn in step 8 (`decode`), delivered to the gNB at `t + k1_slots` (the process stays busy until
   then). At `t + k1 + gnb_proc` the NACKed TB enters `pending_retx`.
3. **ACK**: process released; the bytes count as delivered at `t_ack` (for the delay: the packet was delivered in the
   slot of the successful transmission `t_tx`; the delay metric uses `t_tx + 1` — end of the slot — and also records
   `t_ack` separately).
4. **NACK** with `n_tx < max_tx`: retransmission with `rv = rv_sequence[n_tx mod 4]`.
5. **NACK** with `n_tx == max_tx`: residual failure. `drop` → packets counted as lost (`loss_reason="harq"`);
   `requeue` → the bytes go back to the head of the queue with the original arrival time.
6. Retransmissions:
   - `non_adaptive`: same RBs, MCS and ν as the 1st transmission (LTE-UL-like). If any RB is already occupied in this
     slot (by a scheduler decision), the retx is postponed to the next slot.
   - `adaptive` (NR default): the scheduler chooses the RBs; the TBS is **kept**; the modulation may change (reserved
     MCS indices 29–31/28–31 only indicate Qm, TS 38.214 §5.1.3.1). Rule: the number of RBs n' must satisfy
     `TBS + CRC ≤ 0.95·N'_RE·n'·Qm'·ν'` (effective rate ≤ 0.95; the 0.95 limit of TS 38.214 §5.1.3.1 applies to the
     1st transmission — used here as an eligibility rule). Checked: TS 38.214 V17.5.0 §5.1.3.1 only allows the UE to
     skip decoding an **initial** transmission with effective rate > 0.95; for retransmissions there is no normative
     limit and the rule is a modelling one. Default: same Qm, n' = n_orig.
   - Retransmissions are "mandatory": the `MetricScheduler` reserves RBs for them before the metrics (see
     `schedulers.md` §2).
7. **TDD-aware timing** (`set_duplex(duplex, link)`, attached by the uplink path; tables in [uplink](uplink.md)
   §8.1). `link="dl"` (PDSCH): the ACK/NACK reaches the gNB on the PUCCH of the first UL slot ≥ `t + k1_slots`
   (TS 38.213 §9.2.3), the process is free `gnb_proc_slots` later. `link="ul"` (PUSCH, no K1): HARQ events in the
   PUSCH slot t; retransmission in the first UL slot ≥ d + K2 with d the first DL slot ≥ `t + gnb_proc_slots`
   (TS 38.214 §6.1.2.1). Each offset takes the nearest valid slot (simplified choice of the signalled K1/K2). FDD or
   no duplex: items 2–3 unchanged. `HarqEvents.acked_tx_slot` is the stored slot of the successful transmission.

### 4.4 Soft-bit combining

**Chase combining** (Chase 1985): all transmissions are the same set of coded bits; with MRC of the LLRs, the SINR per
resource adds up:
- If the RBs and ν are identical (non-adaptive): γ_acc,i = Σ_k γ_i^{(k)} per RE i, and the ESM/BLER is applied to γ_acc.
- If they changed (adaptive): γ_eff,acc = Σ_k γ_eff^{(k)} (linear) — documented approximation.

**Incremental Redundancy** through accumulation of mutual information (Frenger et al. 2001; the usual abstraction in
evaluations; also Sayana et al. 802.16m EMD §HARQ abstraction):
- Per transmission k: G_k = N_RE^{(k)}·Qm^{(k)}·ν^{(k)} coded bits and Ī_k = mean MI per bit (MIESM: mean of
  I_{Qm}(γ_i) over the REs).
- Distinct RVs transmit distinct parts of the circular buffer (simplification: no overlap until N_cb is covered; bits
  repeated beyond N_cb are Chase-combined — ignored in v1).
- Accumulated MI: M_acc = Σ_k G_k·Ī_k [bits].
- Mapping to BLER (table-compatible): equivalent SINR of the 1st transmission
  `γ_eq = I_{Qm1}^{-1}( min(M_acc / G_1, 1 − 1e−9) )` and BLER = BLER_AWGN(γ_eq; modcod of the 1st tx, N_RE of the
  1st tx). (Equivalent to "the first transmission with all the accumulated information".)
- With `bler_mode="analytic"`: BLER = Q((M_acc − k + ½log2 N_tot)/sqrt(Σ_k N_k V_k)) directly.
- For EESM (no MI): IR falls back to Chase with a warning.

`none`: each transmission is decoded on its own.

### 4.5 Tests (HARQ)
- H1: k1=2, gnb_proc=1, TB at t=0 with NACK: process busy at t=0..2; retx eligible at t=3; RV of the retx = 2; third
  tx RV=3; fourth RV=1.
- H2: max_tx=4, always NACK: after 4 tx the TB is discarded, `loss_reason="harq"`, process free.
- H3: n_processes=2, always busy (ACK pending) → `free_process` False → UE ineligible for new data in that slot.
- H4 (Chase): γ = 1 (0 dB) in both transmissions, same RBs → γ_acc = 2 (3.01 dB).
- H5 (IR): QPSK, same G, γ = 0 dB in both tx → Ī = 0.4859 each; M_acc/G_1 = 0.9718 → γ_eq = 7.79 dB (±0.05 dB).
  (IR > Chase: 7.79 dB vs 3.01 dB.)
- H6: `requeue`: the bytes of a failed TB go back to the front of the queue with the original `arrival_slot`.
- H7: residual delivery rate ≈ BLER1·BLER2·BLER3·BLER4 with fixed synthetic BLERs (Monte Carlo 10⁵, statistical
  tolerance).
- H8 (TDD): DDDSU, K1 = 2, gnb_proc = 1: PDSCH in slots 0/1/2/3 → ACK in slot 4/4/4/9, retx from 5/5/5/10; PUSCH
  in slot 4 with K2 = 1/2/4/5 → retx PUSCH in slot 9/9/9/14; FDD PUSCH: retx at t + 1 + j(μ); `acked_tx_slot` = tx
  slot; `reset` restores the FDD timing.

## 5. Link adaptation (MCS) and OLLA

### 5.1 Interface
```python
class LinkAdaptation(Protocol):                     # kind "link_adaptation"
    def select(self, csi: CsiReport, rbs: Bool[U,B], layers: Int[U]) -> Int[U]   # MCS per UE
    def sinr_estimate_db(self, csi: CsiReport, rbs) -> Float[U]                  # γ_est + Δ_OLLA
    def update(self, ue: Int[K], ack: Bool[K], first_tx: Bool[K]) -> None         # OLLA
    offset_db: Float[U]                                                          # state
```

### 5.2 SINR estimate from the CSI
- `3gpp` mode: γ_est(u) = γ_th(CQI) — the BLER-target SNR of the reported CQI (γ_th table of the curveset,
  `link_abstraction.md` §7). With per-subband CQI: γ_est per subband and, for the actual allocation, ESM of the
  allocated subbands (weighted by the number of RBs).
- `ideal_sinr` mode: γ_est = the reported `sinr_eff_db`.
- CQI = 0 → UE ineligible for new data (unless `cqi0_policy="lowest_mcs"`).

### 5.3 OLLA (Outer Loop Link Adaptation)
References: Nakamura, Awad & Vadgama (WPMC 2002); Pedersen et al. (VTC 2007-Fall).

    γ_adj(u) = γ_est(u) + Δ_u
    ACK (1st transmission):  Δ_u ← min(Δ_u + s_up,   Δ_max)
    NACK (1st transmission): Δ_u ← max(Δ_u − s_down, −Δ_max)
    s_up = s_down · BLER_T / (1 − BLER_T)

Rationale: at equilibrium E[ΔΔ] = 0 ⇒ (1−p)·s_up = p·s_down ⇒ p = BLER_T.
Only the feedback of 1st transmissions updates (Pedersen 2007; avoids a bias from retransmissions).

**Anti-windup** (`anti_windup`, default true): the LA stores the last MCS chosen by `decide` for each UE (`last_mcs`).
If it is the maximum MCS of the table, an ACK does **not** increase Δ (a larger Δ does not buy a higher MCS and only
delays the reaction to the next fade); if it is MCS 0, a NACK does **not** decrease Δ. Without this, high-SINR UEs
(e.g. `3gpp_rma`) drive Δ up to +Δ_max (measured drift of the mean Δ: ≈ +0.28 dB between slots 150 and 300 in
`3gpp_rma` with 1 ring; with anti-windup < 0.1 dB).

| Parameter | Default | Range | Unit |
|---|---|---|---|
| `olla_enabled` | true | bool | – |
| `bler_target` | 0.1 | (0, 0.5) | – |
| `s_down_db` | 0.5 | 0.01..2 | dB |
| `s_up_db` | derived | – | dB |
| `offset_max_db` | 10 | 0..20 | dB |
| `offset_init_db` | 0 | ±Δ_max | dB |
| `anti_windup` | true | bool | – |
| `reset_on_handover` | true | bool | – |

### 5.4 MCS choice
MCS(u) = max{ valid m : BLER(γ_adj(u), modcod(m), n_re(u)) ≤ BLER_T } (or, fast: γ_adj ≥ γ_th(m)), where
n_re(u) = N'_RE·|allocated RBs|; if none → MCS 0. Constraint of TS 38.214 §5.1.3.1: if the effective rate of the 1st
transmission is > 0.95 the UE may not decode → refuse an MCS with `(TBS + CRC)/(N_RE·Qm·ν) > 0.95` (go down one MCS).
Called after the scheduler has chosen the RBs (the `MetricScheduler` uses a **provisional** MCS per RB = MCS over the
γ_adj of the subband for the metric, and the final MCS per UE after the allocation).

### 5.5 Tests (LA/OLLA)
- L1: s_down=0.5, BLER_T=0.1 → s_up = 0.055556 dB.
- L2: Δ=0, sequence [NACK, ACK] → −0.5, −0.444444.
- L3: 9 ACK + 1 NACK starting at 0 → Δ = 0.0 (±1e−9).
- L4: clamp: 200 ACKs in a row → Δ = 10 (Δ_max) (with no recorded MCS, or below the maximum).
- L4b (anti-windup): at the maximum MCS, 50 ACKs → Δ unchanged; at MCS 0, 50 NACKs → Δ unchanged.
- L5 (convergence): AWGN channel, γ_est with a +3 dB (optimistic) bias, BLER from a smoothed `threshold` curve; after
  5000 slots the mean 1st-tx BLER over the last 2000 ∈ [0.08, 0.12] and Δ ≈ −3 dB (±0.5).
- L6: retransmissions do not change Δ.
- L7: γ_adj between γ_th(MCS 10) and γ_th(MCS 11) → MCS 10.

## 6. References
- 3GPP TS 38.214, §5.1.2.1 (Tab. 5.1.2.1-2), §5.1.3.1, §5.2.1.4 (Tab. 5.2.1.4-2), §5.2.2.1 (Tab. 5.2.2.1-1),
  §5.2.2.2.1, §5.2.2.5, §5.3, §5.4.
- 3GPP TS 38.213, §9.2.3 (HARQ-ACK timing, K1).
- 3GPP TS 38.321, §5.3.2 (DL HARQ entity).
- 3GPP TS 38.331, IEs `CSI-ReportConfig`, `CSI-ReportPeriodicityAndOffset`, `PDSCH-ServingCellConfig`
  (`nrofHARQ-ProcessesForPDSCH`), `PUCCH-Config` (`dl-DataToUL-ACK`).
- D. Chase, "Code combining — a maximum-likelihood decoding approach for combining an arbitrary number of noisy
  packets", IEEE Trans. Commun. 33(5), 1985.
- P. Frenger, S. Parkvall, E. Dahlman, "Performance comparison of HARQ with Chase combining and incremental
  redundancy for HSDPA", IEEE VTC 2001-Fall.
- M. Nakamura, Y. Awad, S. Vadgama, "Adaptive control of link adaptation for high speed downlink packet access
  (HSDPA) in W-CDMA", Proc. WPMC 2002.
- K. I. Pedersen, G. Monghal, I. Z. Kovács, T. E. Kolding, A. Pokhariyal, F. Frederiksen, P. Mogensen,
  "Frequency domain scheduling for OFDMA with limited and noisy channel feedback", IEEE VTC 2007-Fall.
- IEEE 802.16m-08/004r5 EMD (MI-based HARQ abstraction).
