# Spec: RRM — cell association, A3 handover (TS 38.331) and interruption

> Kinds: `association`, `handover`. Modules: `rrm/association.py`, `rrm/handover.py`, `rrm/rlf.py`.
> Executed in step 2 of the slot (after the large-scale update) — initial association at `reset`,
> handover evaluated at every measurement sample.

## 1. Purpose
- Define the initial serving cell of each UE (highest RSRP with optional bias, and alternatives).
- Model connected-mode mobility: L1 measurements → L3 filter → A3 event with offset,
  hysteresis and time-to-trigger → handover execution with delay and **interruption** (UE not
  schedulable) → statistics (HO, ping-pong, RLF).

## 2. Interface

```python
class Association(Protocol):          # kind "association"
    def associate(self, rsrp_dbm: Float[C,U], sinr_wb_db: Float[C,U] | None,
                  cell_bias_db: Float[C], rng) -> Int[U]          # serving cell

class Handover(Protocol):             # kind "handover"
    def reset(self, serving: Int[U], rsrp_dbm: Float[C,U]) -> None
    def step(self, t: int, rsrp_dbm: Float[C,U], sinr_serv_db: Float[U]) -> HoEvents
    serving: Int[U]                   # current state
    interrupted: Bool[U]              # True ⇒ eligible_base=False in the SlotContext
@dataclass
class HoEvents:
    ue: Int[K]; source: Int[K]; target: Int[K]; t_trigger: Int[K]; t_exec: Int[K]
    kind: list[str]                   # "ho", "pingpong", "rlf", "reestablish"
```

## 3. RSRP (measurement used by association and handover)

Per TS 38.215 §5.1.1, RSRP is the mean power per RE of the reference signals (SSB/CSI-RS). At
system level:

    RSRP_{c,u} [dBm] = P_RE,c + G_tx,c(u) + G_rx,u − PL_{c,u} − SF_{c,u} (+ optional F_{c,u})
    P_RE,c [dBm]     = P_tx,c [dBm] − 10·log10(12·N_RB)

- `G_tx` from the `antenna` kind (sector pattern; for SSB with beam sweeping, use the best SSB
  beam — `rsrp_beam="best"`).
- `F_{c,u}`: small-scale fading averaged over the band (optional `rsrp_include_fading=false`;
  default false — the L1 averaging over ~40 ms removes most of the fast fading).
- Optional measurement error: `meas_error_std_db` (default 0), Gaussian i.i.d. per L1 sample
  (stream `rrm/meas`).

## 4. Initial association

| `rule` | Serving cell | Reference |
|---|---|---|
| `max_rsrp` (default) | argmax_c (RSRP_{c,u} + bias_c) | TS 38.304 §5.2.4 (selection by quality — approximation) |
| `max_sinr` | argmax_c wideband SINR (full load) | – |
| `min_pathloss` | argmin_c (PL + SF − G_tx) | – |
| `nearest` | argmin_c d_3D | – |

- `bias_c` [dB]: Cell Range Expansion (CRE) for small cells in a HetNet (3GPP TR 36.839/36.932;
  studied values 0–12 dB; default 0). Parameter per layer/cell type.
- Exact tie-break: rng (`rrm/assoc`).
- Optional constraint `max_ues_per_cell` (admission): the excess UEs go to the 2nd best cell,
  processed in random order.

Tests: A1 RSRP = [[−80],[−82]] (2 cells, 1 UE), bias = [0, 3] → cell 1; without bias → cell 0.
A2 `nearest` coincides with `max_rsrp` without shadowing, omni antennas, same P_tx and monotonic PL.

## 5. L3 filtering (TS 38.331 §5.5.3.2)

    F_n = (1 − a)·F_{n−1} + a·M_n,      a = 1 / 2^(k/4)

- M_n: L1 sample (dBm — the standard filters in the logarithmic domain for RSRP), F_0 = M_1 at the first
  sample.
- k = `filterCoefficient` ∈ {0,1,2,3,4,5,6,7,8,9,11,13,15,17,19}, default fc4 (TS 38.331 IE
  `FilterCoefficient`, default fc4). k = 0 ⇒ no filtering.
- The standard assumes a reference sampling period (the UE adapts the filter to preserve the
  time characteristic). Implementation: L1 sample period `l1_period_ms` (default 40 ms,
  engineering: with a 40 ms SMTC these are the 5 samples of the TS 38.133 measurement period), reference period
  `l3_ref_period_ms` = 200 ms (checked: TS 38.331 V17.3.0 §5.5.3.2 says that k assumes a sampling rate equal to
  one TS 38.133 intra-frequency L1 measurement period without DRX; TS 38.133 V17.7.0 Tab. 9.2.5.2-1 (FR1) gives
  max(200 ms, ⌈5·K_p⌉·SMTC)·CSSF = 200 ms for SMTC ≤ 40 ms; in FR2, Tab. 9.2.5.2-2, it is ≥ 400 ms), and
  `a_eff = 1 − (1 − a)^{l1_period_ms / l3_ref_period_ms}`.
- L1 samples occur at the slots `t` with `t mod l1_period_slots == offset_u` (random offset per UE).

Tests: R1 k=4 → a = 0.5; F: M=[−90, −80] → F=[−90, −85]. R2 k=0 → F = M. R3 with sampling
period = reference period, `a_eff = a`.

## 6. A3 event (TS 38.331 §5.5.4.4)

Entering condition (A3-1) and leaving condition (A3-2):

    Entering:  Mn + Ofn + Ocn − Hys > Mp + Ofp + Ocp + Off
    Leaving:   Mn + Ofn + Ocn + Hys < Mp + Ofp + Ocp + Off

- Mn, Mp: L3-filtered measurements (dBm) of the neighbour and of the serving cell (SpCell).
- Ofn, Ofp: frequency-specific offsets (default 0, intra-frequency).
- Ocn, Ocp: Cell Individual Offset (CIO) of the neighbour/serving cell (default 0; per-cell parameter
  `cio_db[C]` — also used as a lever for **mobility load balancing**/RL).
- Hys: `hysteresis` [dB] — IE in 0.5 dB steps, 0..30 dB (IE value 0..30 × 0.5).
- Off: `a3-Offset` [dB] — IE in 0.5 dB steps, −15..15 dB (IE value −30..30 × 0.5).
- **Time-to-trigger** (TTT): the entering condition must hold continuously for TTT;
  allowed values (TS 38.331 IE `TimeToTrigger`): {0, 40, 64, 80, 100, 128, 160, 256, 320,
  480, 512, 640, 1024, 1280, 2560, 5120} ms. Evaluated at the L1 samples (the TTT is rounded up
  to multiples of the evaluation period).
- If the leaving condition is satisfied (or the entering one fails, with `ttt_reset="entry_fail"`
  default) before the TTT, the timer restarts.
- Several neighbours satisfying it: target = the one with the highest (Mn + Ofn + Ocn) at the end of the TTT
  (`target_rule="best"`), rng tie-break.
- `reportOnLeave`, `reportAmount`, `reportInterval` not modelled (a single report when triggered).

| Parameter | Default | Range | Unit | Source |
|---|---|---|---|---|
| `a3_offset_db` | 3.0 | −15..15 (0.5) | dB | TS 38.331 `a3-Offset` |
| `hysteresis_db` | 1.0 | 0..15 (0.5) | dB | `hysteresis` |
| `ttt_ms` | 160 | set above | ms | `timeToTrigger` |
| `filter_k` | 4 | set above | – | `filterCoefficient` |
| `cio_db[C]` | 0 | −24..24 | dB | `cellIndividualOffset` (`Q-OffsetRange`, TS 38.331 V17.3.0 — checked): discrete values {−24, −22, …, −8, −6, −5, …, 5, 6, 8, …, 24} dB |
| `l1_period_ms` | 40 | 1..200 | ms | engineering |
| `report_delay_ms` | 10 | 0..50 | ms | UE→gNB (MeasurementReport) — engineering. TR 36.839 V11.1.0 Tab. 5.2.4.1 uses 50 ms of "handover preparation (decision) delay", from trigger to command: `report_delay_ms + prep_delay_ms` = 50 |
| `prep_delay_ms` | 40 | 0..200 | ms | Xn preparation (source→target→source). **Corrected** from 30 to 40, so that report + prep = 50 ms (TR 36.839 V11.1.0 Tab. 5.2.4.1) |
| `interruption_ms` | 40 | 0..200 | ms | see §7. **Corrected** from 30 to 40 (HO execution, TR 36.839 Tab. 5.2.4.1) |

(The offset/hys/TTT defaults are engineering choices common in the HO literature; they are not
"default" values of the standard — see TR 36.839 for the evaluated parameter sets.)

## 7. Handover execution and interruption

Timeline for UE u (slots through `ms_to_slots(ceil)`):
1. `t_trig`: TTT expired → MeasurementReport.
2. `t_dec = t_trig + report_delay`: the gNB decides (always accepts in v1; optional `admission`).
3. `t_cmd = t_dec + prep_delay`: RRCReconfiguration (HO command) sent by the source. Between t_trig and
   t_cmd the UE is still served by the source (it may suffer RLF — §8 ⇒ HO failure).
4. `t_cmd ... t_cmd + interruption − 1`: **interruption** — UE disconnected: `interrupted[u]=True`,
   not eligible in the scheduler, no valid CSI; source HARQ: processes discarded
   (`harq_on_ho="drop"` → bytes in flight returned to the queue, as in a PDCP retransmission; or `"lose"`).
5. `t_cmd + interruption`: serving[u] = target; CSI `valid=False` until a new report; OLLA reset
   (if configured); the scheduler's R̄ is kept (configurable).
- The UE traffic queue is transferred (Xn data forwarding, lossless) — default.
- Interruption time: TS 38.133 §6.1.1 defines the HO interruption requirements
  (T_interrupt = T_search + T_IU + T_processing + T_Δ + T_margin, checked in TS 38.133 V17.7.0 §6.1.1.2.2:
  T_search = 0 with a known target, T_Δ = T_rs (SMTC periodicity), T_processing ≤ 20 ms, T_margin ≤ 2 ms, T_IU ≤ SSB→PRACH
  association period + 10 ms; e.g.: known target, SMTC 20 ms, association 10 ms → ≤ 62 ms); default 40 ms
  (HO execution in TR 36.839 V11.1.0 Tab. 5.2.4.1). `interruption_ms=0` emulates DAPS/make-before-break
  (Rel-16) — documented as an idealization.

## 8. Radio Link Failure (optional, `rlf_enabled=true`)
Based on TS 38.331 §5.3.10 and TS 38.133 §8.1 (RLM):
- Qout: wideband SINR of the serving cell (averaged over `rlm_out_window_ms`=200) below `q_out_db` (default
  −8 dB) ⇒ out-of-sync indication; Qin: above `q_in_db` (default −6 dB, 100 ms window) ⇒ in-sync.
  (The thresholds map a hypothetical PDCCH BLER of 10% and 2%; the dB values are a literature convention — checked:
  BLER_out = 10 % and BLER_in = 2 % in TS 38.133 V17.7.0 Tab. 8.1.1-1; windows 200/100 ms = T_Evaluate_out/in without DRX
  (Tab. 8.1.2.2-1, FR1); −8/−6 dB, N310 = N311 = 1 and T310 = 1 s are the values of TR 36.839 V11.1.0 Tab. 5.2.1.3.1.)
- N310 consecutive out-of-sync ⇒ starts T310; N311 in-sync ⇒ stops T310. T310 expires ⇒ RLF.
  Defaults: N310 = 1, N311 = 1, T310 = 1000 ms (checked: default values of TS 38.331 V17.3.0 §9.2.3; T311 = 30 000 ms).
- RLF ⇒ UE interrupted for `reestablish_ms` (default 100) and reassociated by `max_rsrp`.
- HO failure: RLF at the source between t_trig and t_cmd, or target SINR < q_out at t_cmd + interruption.

## 9. Metrics
`ho_count`, `ho_rate_per_ue_per_s`, `pingpong_count` (HO back to the previous cell within
`< t_pp` = 1 s; checked: TR 36.839 V11.1.0 §5.2.2, Definition 5, recommended MTS = 1 s), `rlf_count`,
`ho_failure_count`, `time_interrupted_s` per UE, `time_of_stay` between HOs.

## 10. Tests
- H1 (A3 entering): Mp = −90, Mn = −88, Off = 3, Hys = 1 → −89 > −87? No. Mn = −85 → −86 > −87 → enters.
- H2 (TTT): l1_period 40 ms, TTT 160 ms: condition true at the samples t = 0, 40, 80, 120, 160 ms
  → triggers at 160 ms; if false at 120 ms and true from 160 ms on → restarts and triggers at 320 ms.
- H3 (leaving): with the timer running, Mn + Hys < Mp + Off → restarts.
- H4 (timeline): μ=1, trigger at slot 100, report 10 ms, prep 30 ms, interruption 30 ms →
  t_cmd = 100 + 20 + 60 = 180; interrupted in slots 180..239; served by the target from 240 on.
- H5 (ping-pong): HO A→B at t=1 s and B→A at t=1.5 s → 1 ping-pong.
- H6 (determinism): same seed → same events.
- H7 (trajectory scenario): linear UE between 2 sites at 30 m/s, no shadowing → exactly 1 HO, near
  the point where RSRP_B − RSRP_A = Off + Hys, delayed by ~TTT·v.

## 11. References
- 3GPP TS 38.331, "NR; RRC protocol specification", §5.3.10 (RLF), §5.5.3.2 (L3 filtering),
  §5.5.4.4 (Event A3), IEs `ReportConfigNR`, `TimeToTrigger`, `Hysteresis`, `FilterCoefficient`,
  `RLF-TimersAndConstants`.
- 3GPP TS 38.215, §5.1.1 (SS-RSRP).
- 3GPP TS 38.133, §6.1.1 (HO interruption), §8.1 (RLM).
- 3GPP TS 38.304, §5.2.4 (selection/reselection).
- 3GPP TR 36.839 V11.1.0, "Mobility enhancements in heterogeneous networks" (HO parameters, ping-pong).
- 3GPP TR 36.932 (small cells, CRE).
