# Spec: Schedulers (`mac/`) — `MetricScheduler` framework, classic rules, MU-MIMO, NOMA and optimization

> Kind: `scheduler`. Modules: `mac/base.py` (`MetricScheduler`, `SlotContext`, `Allocation`),
> `mac/rules/*.py`, `mac/mumimo.py`, `mac/noma.py`, `mac/optim/` (extra `[optim]`).
> Dependencies: `phy_tables.md` (bits/RB, TBS), `csi_harq_la.md` (CSI, HARQ, LA),
> `traffic_qos.md` (queues, HOL, 5QI), `rl.md` (actions that reuse this framework).
> v1 scope: downlink, independent scheduling per cell (no coordination), logical RB
> granularity (`rbg_size`).

## 1. Interface

```python
class Scheduler(Protocol):                                # kind "scheduler"
    def reset(self, n_cells: int, n_ues: int, n_rb: int, rng: Generator) -> None
    def allocate(self, ctx: SlotContext) -> Allocation
    def on_slot_end(self, report: SlotReport) -> None    # updates averages (R̄), counters

@dataclass(frozen=True)
class SlotContext:                       # read only; NumPy arrays
    t: int; slot_s: float
    serving: Int[U]                      # serving cell
    cell_ues: list[Int[...]]             # UEs per cell (indices)
    eligible_base: Bool[U]               # attached, not in HO interruption
    csi: CsiReport                       # from step 5 (cqi_wb[U], cqi_sb[U,S], ri[U], pmi, age)
    sinr_est_db: Float[U,B]              # γ_adj per RB (expanded subband + OLLA), from LA
    mcs_rb: Int[U,B]                     # provisional MCS per RB (max MCS with γ_th ≤ γ_adj)
    rate_rb: Float[U,B]                  # bits/RB/slot = bits_per_rb_table[mcs_rb, ri−1]
    avg_tput: Float[U]                   # R̄_u [bit/slot] (kept by the framework, §2.6)
    buffer_bytes: Int[U]                 # bytes in the queue (inf for full buffer)
    hol_delay_s: Float[U]                # delay of the head-of-line packet (0 if empty)
    qos: QosArrays                       # 5qi[U], priority[U], pdb_s[U], per[U], gbr_bps[U], is_gbr[U], is_rt[U]
    harq_free: Bool[U]; retx: RetxList   # from the harq kind
    la: LinkAdaptation                   # for the final MCS
    rng: Generator                       # stream "sched/<cell>" (tie-break)
    extra: dict                          # e.g.: RL actions (scores [U,B])

@dataclass
class Allocation:
    rb_owner: Int[C,B]          # owner UE (−1 = free); with MU-MIMO: rb_users[C,B,K] and rb_owner = 1st
    rb_users: Int[C,B,K] | None
    mcs: Int[U]                 # −1 = not scheduled
    layers: Int[U]
    tbs_bits: Int[U]
    harq_proc: Int[U]; is_retx: Bool[U]
    power_frac: Float[C,B,K] | None    # NOMA/MU (default None = equal)
    precoder: Complex[...] | None      # MU-MIMO ZF (optional)
    debug: dict                        # metric used etc. (optional, for the GUI)
```

Units: `rate_rb`, `avg_tput` in **bits per slot** (convert to bit/s by dividing by `slot_s`);
delays in **seconds** inside the scheduler (converted from slots through the numerology).

## 2. `MetricScheduler` — framework

The subclass implements only:

```python
def metric(self, ctx: SlotContext) -> Float[U, B]      # higher = better; −inf = forbidden
```
and optionally `on_slot_end`, `params` (pydantic). The base does the rest, per cell c:

### 2.1 Eligibility (`eligible[U]`)
UE u is eligible for **new data** in c if:
1. `serving[u] == c` and `eligible_base[u]` (not in handover interruption);
2. `buffer_bytes[u] > 0` (or full-buffer traffic);
3. `harq_free[u]` (there is a free HARQ process);
4. `csi.cqi_wb[u] > 0` or `cqi0_policy == "lowest_mcs"`;
5. limit `max_ues_per_slot` (default None; emulates a PDCCH limit): if exceeded, keep
   the K UEs with the largest `max_b metric[u,b]`.

### 2.2 HARQ retransmissions (before the metrics, if `retx_priority`)
Order: oldest first (`t_first_tx`), rng tie-break. For each retx of UE u:
- `non_adaptive`: reserves exactly the original RBs; if any of them is taken, it is postponed.
- `adaptive`: reserves the n_orig free RBs with the highest `rate_rb[u,b]` (keeps TBS and Qm).
If there are not enough free RBs, the retx waits (no preemption). Reserved RBs leave the free set.
A UE with a retx in this slot gets no new data in the same slot (1 TB per UE per slot, v1).

### 2.3 Metric and allocation per RB
`M = metric(ctx)`; `M[~eligible, :] = −inf`; `M[:, b_taken] = −inf`; NaN is a contract error.

Mode `rb_order` (parameter):
- `"greedy_global"` (default): repeat — choose (u*, b*) = argmax M over free pairs; assign;
  apply the buffer rule (§2.4) and the quota rule; until there is no pair with M > −inf.
- `"per_rb"`: for b = 0..B−1 (increasing order, or a random permutation if `rb_shuffle=true`):
  owner = argmax_u M[u,b].
- `metric_update`: `"per_slot"` (default; M computed once) or `"per_assignment"`
  (recomputes M after each assignment — allows an "intra-slot" PF that updates a virtual R̄).

**Tie-break**: among exact ties (|M_i − M_max| ≤ 1e−12·|M_max|), choose uniformly
with `ctx.rng` (`rng.integers`). Never use the index order as an implicit tie-break (it creates bias).
The number of rng calls depends on the decisions — that is why the scheduler stream is
**separate** from the channel/traffic streams (common random numbers, ARCHITECTURE §5).

### 2.4 Buffer awareness (`buffer_aware=true`, default)
After each assignment to UE u: `est_bits_u = Σ_{b∈S_u} rate_rb[u,b]`. If
`est_bits_u ≥ 8·buffer_bytes[u]·(1 + overhead_frac)` (default `overhead_frac=0`), u is removed
(M[u,:] = −inf). In the final assembly (§2.5), if the real TBS exceeds the need, the surplus RBs
with the lowest `rate_rb` are released while TBS(S_u \ {b}) ≥ 8·buffer ("trim" step, optional
`trim=true`); released RBs go back to the loop for other UEs (one extra pass).

### 2.5 MCS, layers and assembly
- `layers[u] = min(csi.ri[u], max_layers)`.
- `mcs[u] = la.select(csi, S_u, layers)` over the final set S_u (ESM of the subbands).
- `tbs_bits[u] = tbs(|S_u|·rbg_width, mcs, layers)` (for RBGs of variable width, sum n_PRB).
- If `tbs_bits[u] == 0` → undo the allocation of u.
- `Allocation` filled in; `debug["metric"] = M` if `debug=true`.

### 2.6 Common state kept by the base
- EWMA mean throughput (Jalali, Padovani & Pankaj 2000):
  `R̄_u(t+1) = (1 − 1/t_c)·R̄_u(t) + (1/t_c)·r_u(t)`, r_u(t) = bits served in the slot
  (`average_on="scheduled"`: transmitted TBS, default; `"delivered"`: ACKed TBS, counted at the ACK slot).
  Updated for **all** the UEs of the cell, including those not served (r=0).
  `t_c` in slots: `tc_slots` (default 100) or `tc_ms` converted through the numerology.
  `R̄_u(0) = avg_init` (default 1.0 bit/slot; equal for all — does not change the initial relative order
  beyond the first r).
- Alternative rectangular window (`average="window"`, length `tc_slots`).
- `t_last_served[U]`, `served_bits_total[U]`, `gbr_credit[U]` (for GBR rules).
- At handover: the UE's R̄ is kept (default) or reset (`reset_avg_on_ho`).

### 2.7 Common parameters

| Parameter | Default | Range | Unit |
|---|---|---|---|
| `rb_order` | greedy_global | greedy_global, per_rb | – |
| `metric_update` | per_slot | per_slot, per_assignment | – |
| `buffer_aware` | true | bool | – |
| `trim` | true | bool | – |
| `max_ues_per_slot` | None | 1..U | UEs |
| `tc_slots` | 100 | 1..10⁵ | slots |
| `average_on` | scheduled | scheduled, delivered | – |
| `avg_init` | 1.0 | >0 | bit/slot |
| `retx_priority` | true | bool | – |
| `eps` | 1e−9 | – | avoids division by zero in R̄ |

## 3. Rules (metrics `M[u,b]`)

Notation: r_{u,b} = `rate_rb[u,b]`, R̄_u = `avg_tput[u]`, W_u = `hol_delay_s[u]`,
Q_u = `buffer_bytes[u]`, τ_u = PDB of the 5QI [s], δ_u = PER of the 5QI, d̄_u = expected mean r̄
(EWMA mean of `mean_b r_{u,b}`, kept by the base as `avg_rate_rb[U]`).

| Rule (`name`) | Metric M[u,b] | Parameters (default) | Reference |
|---|---|---|---|
| `rr` Round Robin | t − t_last_served(u) (independent of b) + quota of ⌈B/K⌉ RBs per UE (K = no. eligible, ≤ max_ues) | `quota="equal"` | Classic (e.g. Capozzi et al. 2013 §IV) |
| `max_ci` Max C/I (Max rate) | r_{u,b} | – | Knopp & Humblet 1995 |
| `pf` Proportional Fair | r_{u,b} / R̄_u | `tc_slots`=100 | Jalali et al. 2000; Kelly 1997 |
| `gpf` Generalized PF | r_{u,b}^α / R̄_u^β | α=1, β=1 | Wengerter, Ohlhorst, von Elbwart 2005 |
| `alpha_fair` | r_{u,b} · R̄_u^{−α} (gradient of the α-fair utility) | α=1 (α=0 Max rate; 1 PF; →∞ max-min) | Mo & Walrand 2000; Stolyar 2005 |
| `bet` Blind Equal Throughput | 1 / R̄_u | – | Capozzi et al. 2013 §IV-B |
| `mlwdf` M-LWDF | a_u · W_u · r_{u,b} / R̄_u, a_u = −ln(δ_u)/τ_u (RT); NRT: r/R̄ | δ, τ from the 5QI | Andrews et al. 2001 |
| `exp_pf` EXP/PF | RT: exp((a_u W_u − χ)/(1 + √χ)) · r_{u,b}/R̄_u, χ = (1/N_rt)Σ_{j∈RT} a_j W_j; NRT: (w(t)/M(t))·r/R̄ (see note) | a_u as in M-LWDF | Rhee, Holtzman & Kim, IEEE VTC 2003-Spring (authorship checked) |
| `exp_rule` EXP rule | b_u · exp( a_u W_u / (c + ((1/N)Σ_j a_j W_j)^η) ) · r_{u,b} | b_u=1/d̄_u (d̄_u = mean supported rate), a_u ∈ [5/τ_u, 10/τ_u] (default 6/τ_u), c=1, η=½; τ_u = 99th-percentile delay target | Shakkottai & Stolyar 2002; constants **corrected** (no 0.99 factor): Sadiq, Madan & Sampath 2009 §4.2.2; Piro et al. 2011 Tab. III |
| `log_rule` LOG rule | b_u · ln(c + a_u W_u) · r_{u,b} | b_u=1/d̄_u, c=1.1, a_u=5/τ_u | Sadiq, Baek & de Veciana 2011 (rule); constants **corrected** (no 0.99 factor): Sadiq, Madan & Sampath 2009 eq. (14); Piro et al. 2011 Tab. III. The original paper (ToN 2011, Tab. II) uses the queue in packets: a_n = 10, c = 10 (LOG); a_n = 0.05, c = 1, η = ½ (EXP) |
| `fls` FLS (2 levels) | see §4 | T_frame=10 ms | Piro et al. 2011 |
| `score` (external) | `ctx.extra["scores"][u,b]` | – | RL interface (`rl.md`) |
| `weighted` | Σ_k w_k·f_k(u,b) of normalized features | w (vector) | RL/LLM interface |

Notes:
- In the rules with Q/W, the originals by Sadiq et al. use the **queue length**; the default variant
  here uses the **HOL delay** (a common form in LTE, Capozzi et al. 2013). Parameter
  `delay_signal ∈ {"hol", "queue"}`; with "queue" replace W_u by Q_u and a_u by a_u/d̄_u.
- EXP/PF NRT: in the original form the weight of the NRT flows is `w(t)/M(t)` with w(t) controlled by a
  delay threshold; v1 simply uses r/R̄ for NRT and documents it (intentional deviation, kept).
- Rules that depend on RT/NRT use `qos.is_rt[u]` (GBR or delay-critical GBR → RT).
- PF with t_c → ∞ and a common R̄ degenerates into Max C/I; BET = PF with constant r.
- Priority by 5QI (optional, all rules): `M ← M · priority_weight(5QI)` where
  `priority_weight = (100 − priority_level)/100` (a modelling decision, not normative) — default off.

### 3.1 Common hand-worked case (1 cell, 2 UEs, 2 RBs, infinite buffer, `rb_order="per_rb"`, no retx)

r = [[100, 50], [80, 80]] (UE0, UE1 × RB0, RB1) bits/slot; R̄ = [100, 20].

| Rule | M | Owner RB0, RB1 |
|---|---|---|
| max_ci | [[100,50],[80,80]] | UE0, UE1 |
| pf | [[1,0.5],[4,4]] | UE1, UE1 |
| gpf α=1, β=0 | = max_ci | UE0, UE1 |
| alpha_fair α=2 | [[0.01,0.005],[0.2,0.2]] | UE1, UE1 |
| bet | [[0.01,0.01],[0.05,0.05]] | UE1, UE1 |
| rr (t_last = [5, 3], t=10) | [[5,5],[7,7]], quota 1 RB | UE1 (RB0), UE0 (RB1)¹ |

¹ with `greedy_global`: UE1 has the higher priority and takes RB0 (tie between RB0/RB1 → rng; with
`rb_order="per_rb"` RB0); quota exhausted → UE0 gets RB1.

EWMA after the slot with PF (UE1 got 160 bits, UE0 0), t_c=100:
R̄ = [0.99·100, 0.99·20 + 1.6] = [99.0, 21.4].

### 3.2 Hand-worked case M-LWDF / EXP / LOG
UE0: RT, τ=0.1 s, δ=0.01, W=0.05 s; UE1: RT, τ=0.3 s, δ=10⁻⁶, W=0.01 s. Equal r = 100, equal R̄ = 100.
- a0 = −ln(0.01)/0.1 = 46.0517; a1 = −ln(1e−6)/0.3 = 46.0517 (deliberate coincidence).
- M-LWDF: M0 = 46.05·0.05·1 = 2.3026; M1 = 0.4605 → UE0.
- LOG rule (b=1/100, c=1.1, a0=5/0.1=50, a1=5/0.3=16.667):
  M0 = 0.01·ln(1.1+2.5)·100 = 1.2809; M1 = 0.01·ln(1.1+0.16667)·100 = 0.2364 → UE0.
- EXP rule (η=½, c=1, N=2, a = 6/τ: a0=60, a1=20): χ̄ = (3.0+0.2)/2 = 1.6, den = 1 + √1.6 = 2.2649;
  M0 = 0.01·exp(3.0/2.2649)·100 = 3.7605; M1 = exp(0.08830) = 1.0923 → UE0.

### 3.3 Contract tests (all rules, `testing/scheduler_contract.py`)
1. **Uniqueness**: each (c,b) has ≤ 1 owner (≤ K with MU-MIMO/NOMA).
2. **Eligibility**: owner ∈ `cell_ues[c]`, eligible or with a retx.
3. **Buffer**: a UE with `buffer_bytes=0` and no retx gets no RB (non-full-buffer mode).
4. **HARQ**: non-adaptive retx RBs honoured; a UE without a free process gets no new data.
5. **Determinism**: same seed ⇒ same `Allocation` (bit for bit).
6. **Equivariance**: permuting UE indices (without ties) permutes the allocation.
7. **Work-conserving**: if there is an eligible UE with data and `buffer_aware` did not exclude it, no RB stays free.
8. **Shape/types**: `metric` returns `float64[U,B]` without NaN; `mcs ∈ [−1, 31]`, reserved ones never in a new TB.
9. **Time**: `allocate` with U=100, B=273, C=21 in < `budget_ms` (default 20 ms on the reference CPU; recorded, does not fail CI).
10. **Fair tie-break**: constant M ⇒ win frequency per UE ≈ uniform (chi-squared, p > 0.01, 10⁴ slots).

## 4. FLS — Frame Level Scheduler (two levels)

Reference: G. Piro, L. A. Grieco, G. Boggia, R. Fortuna, P. Camarda, "Two-level downlink scheduling
for real-time multimedia services in LTE networks", IEEE Trans. Multimedia 13(5), 2011.

- **Upper level** (every frame of `T_f` = 10 ms = 10·2^μ slots): for each RT flow i,
  computes the data quota of the frame u_i(k) [bytes] through a discrete linear filter over the
  queue occupancy/arrivals: `u_i(k) = Σ_{n=0}^{N_i} h_i(n) · q_i(k − n)`, N_i = ⌊τ_i/T_f⌋.
  Checked in the paper (eqs. (4)–(8) and (11)): queue impulse response h_s(k) = Σ_{n=0}^{M_i} c_i(n)δ(k−n), with
  c_i(0) = 0 and c_i(n) = 1 − (n−1)/M_i (n = 1..M_i); delay ≤ (M_i+1)·T_f, hence M_i = τ_i/T_f − 1; control law
  u_i(k) = q_i(k) + Σ_{n=2}^{M_i}[q_i(k−n+1) − q_i(k−n+2) − u_i(k−n+1)]·c_i(n). Each arrival is drained in equal
  shares of 1/M_i over the next M_i frames (equivalent to `fls_coeffs` = [0, 1/M_i, …, 1/M_i] over the arrivals).
  Simulator default (documented variant **"fls-deadline"**, our own decision):
  each byte that arrived in frame k−j (j = 0..N_i−1) and is still in the queue is spread
  uniformly over the remaining frames until the deadline:
  `u_i(k) = Σ_{j=0}^{N_i−1} B_i(k−j) / (N_i − j)` (B_i(k−j) = remaining bytes that arrived in frame k−j);
  bytes with j ≥ N_i enter in full. The parameter `fls_coeffs` allows providing h_i(n).
- **Lower level** (every slot): RBs are allocated first to the RT flows with a remaining quota > 0,
  by the PF metric r/R̄ (greedy_global), consuming the quota with `rate_rb`; the quota is decremented by the
  bits actually allocated. Remaining RBs → all UEs (RT with zeroed quota and NRT) by PF.
- Test F1: RT with τ=40 ms (N=4), arrival of 4000 bytes in frame 0 and nothing afterwards →
  quotas 1000, 1000, 1000, 1000 in frames 0..3 (if served in full at each frame).
- Test F2: without RT ⇒ FLS ≡ PF.

## 5. MU-MIMO — SUS + ZF (`mumimo_sus`)

Reference: T. Yoo, A. Goldsmith, "On the optimality of multiantenna broadcast scheduling using
zero-forcing beamforming", IEEE JSAC 24(3), 2006.

Per RB (or RBG) and cell, with T tx antennas, UEs with R=1 (or effective channel h_u = u_rx^H H_u,
1 layer/UE) — **estimated** channel `h_u` (from CSI: PMI-based or delayed channel, `csi_source`):
```
T_1 = eligible; S = ∅; i = 1
while |S| < min(T, K_max) and T_i ≠ ∅:
    for k ∈ T_i:  g_k = h_k − Σ_{j∈S} (h_k g_j^H / ‖g_j‖²) g_j        # orthogonal projection (Gram–Schmidt)
    π = argmax_{k∈T_i} w_k ‖g_k‖²            # w_k = 1/R̄_k (PF) or 1 (sum rate); rng tie-break
    S ← S ∪ {π}
    T_{i+1} = {k ∈ T_i \ {π} : |h_k g_π^H| / (‖h_k‖‖g_π‖) < ε}
    i ← i+1
W = H_S^H (H_S H_S^H)^{-1}; normalized columns; power P_b/|S| per UE
```
- Accept the group S only if Σ_{k∈S} w_k r_k(S) > max_k w_k r_k(single) (comparison with SU; r_k(S) with the
  estimated ZF SINR `p/|S| · 1/[(H_S H_S^H)^{-1}]_{kk} / N`) — `compare_su=true`.
- Parameters: `epsilon` = 0.4 (range 0–1), `K_max` = T, `csi_source="pmi"|"delayed_channel"|"perfect"`.
  ε has no standardized value: Yoo & Goldsmith (2006) introduce it as a free design parameter (their α), and the best
  value depends on the number of antennas, users and the SNR (e.g. M. Wang, T. Samarasinghe, J. S. Evans,
  "Optimizing user selection schemes in vector broadcast channels", arXiv:1412.0883: flat sum rate for α ≈ 0.6–0.8
  with ZF, 2 antennas, 10 users). The default stays the code value 0.4 (this spec said 0.3; aligned) and is a tunable
  parameter. Sensitivity study (`python validation/sus_epsilon_study.py`; `3gpp_uma_mimo`, 4T2R Type I PMI beams,
  one ring of sites, 10 UEs/cell, PF base, 3 seeds × 200 slots; `validation/results/sus_epsilon/sus_epsilon.csv`):

  | ε | SU | 0.1 | 0.2 | 0.3 | **0.4** | 0.5 | 0.6 | 0.8 |
  |---|---|---|---|---|---|---|---|---|
  | RBs with ≥ 2 UEs | 0 % | 6.8 % | 6.8 % | 7.9 % | 8.7 % | 9.8 % | 10.0 % | 11.6 % |
  | cell throughput vs SU | — | −1.9 % | −1.9 % | −2.3 % | −2.35 % | −2.6 % | −2.8 % | −3.8 % |
  | 5th-pct UE throughput vs SU | — | −3.2 % | −3.2 % | −0.7 % | −0.3 % | −3.5 % | −7.3 % | −8.6 % |

  Seed spread (std over the 3 seeds, same seeds in every column): cell throughput ≈ 1.5–1.7 Mbit/s (≈ 2.6 % of
  ≈ 61 Mbit/s), 5th percentile 0.11–0.24 Mbit/s (≈ 10–20 %); so the cell-throughput trend is consistent across seeds
  but the 5th-percentile differences are within the seed noise. With the 4-port Type I codebook the PMI beams are
  quantized (0.1 and 0.2 give identical results) and no ε beats SU-MIMO in this full-buffer setup; 0.4 keeps the
  5th percentile within 1 % of SU at −2.35 % cell throughput, larger ε pairs more and loses more. With more ports or
  MU-specific CSI the optimum moves: re-run the script for the configuration at hand.
- Output: `rb_users[C,B,K]`, `precoder` per RB; the real SINR is computed in step 7 with the **current** channel
  (residual interference from imperfect CSI appears naturally).
- Tests: M1 orthogonal channels h1=[1,0], h2=[0,1], ε=0.3 → S={1,2}; M2 h2 = h1 (parallel) → |S|=1;
  M3 ZF with perfect CSI ⇒ intra-cell interference ≈ 0 (< 1e−10 relative).

## 6. PF-NOMA (`pf_noma`, pairs per RB)

References: Y. Saito, Y. Kishiyama, A. Benjebbour, T. Nakamura, A. Li, K. Higuchi, "Non-orthogonal
multiple access (NOMA) for cellular future radio access", IEEE VTC 2013-Spring; A. Benjebbour,
Y. Saito, Y. Kishiyama, A. Li, A. Harada, T. Nakamura, "Concept and practical considerations of NOMA",
ISPACS 2013.

Per RB b, candidates = single UEs and pairs {i, j} (limit `max_pair_candidates`: top-N by single PF).
SIC ordering by normalized gain ĝ_k = γ̂_k (estimated SINR without NOMA): ĝ_i ≥ ĝ_j (i strong).
Power (fraction of the RB): FTPA `P_k = P·ĝ_k^{−α_F} / Σ_{l∈S} ĝ_l^{−α_F}` (α_F default 0.4, tunable) or a
fixed set `power_split ∈ {(0.2,0.8), (0.3,0.7)}` (exhaustive search).

α_F has no standardized value: no 3GPP specification defines FTPA, and the FTPA papers cited above present α_F as an
efficiency × fairness parameter (α_F = 0: equal power; larger α_F: more power to the weak UE). We could not verify in
an open source which value those papers used, so the default rests on this sensitivity study
(`python validation/noma_ftpa_study.py`; `validation/results/noma_ftpa/noma_ftpa.csv`): wideband SINR geometry of
5 `3gpp_uma` drops, strongest-with-weakest pairing per cell (1349 pairs), perfect SIC, Shannon rate capped at
7.41 b/s/Hz, against OMA with half of the resource per UE:

| α_F | 0 | 0.2 | 0.3 | **0.4** | 0.5 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|---|---|
| pair sum rate vs OMA | +49 % | +37 % | +28 % | +18 % | +8 % | −2 % | −20 % | −33 % |
| weak-UE rate vs OMA | −29 % | −7 % | +3 % | +12 % | +20 % | +27 % | +37 % | +46 % |
| weak UEs below their OMA rate | 100 % | 39 % | 30 % | 25 % | 21 % | 18 % | 14 % | 11 % |

The OMA baseline keeps the full-band SINR (interference-limited view); for noise-limited UEs, which would gain 3 dB of
SNR on half the band, the NOMA gains are upper estimates. Only 0.3 ≤ α_F ≤ 0.5 gives a gain over OMA to both the pair sum rate and the weak UE; 0.4 is the middle of that
range (+18 % sum rate, +12 % weak-UE rate). PF-NOMA itself is not implemented yet: this is a link-budget study, to be
redone with the scheduler when it lands.
Estimated post-SIC SINRs:

    γ_i = P_i·ĝ_i                              (strong, after cancelling j; perfect SIC)
    γ_j = P_j·ĝ_j / (P_i·ĝ_j + 1)              (weak, treats i as noise)

(ĝ normalized by noise+interference; P summing to 1.) Imperfect SIC: `sic_residual` = ξ ∈ [0, 0.1]:
γ_i = P_i ĝ_i / (ξ P_j ĝ_i + 1).
Set metric: Q(S) = Σ_{k∈S} r_k(γ_k)/R̄_k; choose S* = argmax Q (single or pair).
r_k(γ) = bits/RB of the highest MCS supported by γ.
The `sinr` module (step 7) receives `power_frac` and the SIC order and computes the real SINR (with
cancellation only if the strong UE decodes the weak one: condition γ_{i→j} ≥ γ_th(mcs_j), otherwise
full interference).
Tests: N1 ĝ_i = 100 (20 dB), ĝ_j = 1 (0 dB), split (0.2, 0.8): γ_i = 20, γ_j = 0.8/(0.2+1) = 0.6667.
N2 with equal ĝ, PF chooses single (Q of the pair is lower) — check with Shannon r.

## 7. Optimization schedulers (extra `[optim]`, upper-bound benchmark)

Goal: provide **upper bounds / optimal references** for heuristic and DRL schedulers,
not for real-time use. Implemented with CVXPY (Diamond & Boyd 2016) and open solvers:
HiGHS (MILP/LP, MIT), SCIP (MILP/MINLP, Apache-2.0 since v8.0.3, 2022-11-04 — checked at scipopt.org), Clarabel
(conic, Apache-2.0).
(Checked in the CVXPY release notes: CLARABEL since 1.3 (default since 1.5), native HIGHS interface since
1.6, SCIP through PySCIPOpt. **Corrected**: the `[optim]` extra must require `cvxpy>=1.6`.)

### 7.1 OPT-1: per-slot MILP with a single MCS per UE (`optim_milp_slot`)
Sets: U_c (eligible UEs), B_c (free RBs after retx), M (valid MCS).
Data: β_m = bits/RB of MCS m (`bits_per_rb_table`); feasible f_{u,b,m} = 1[γ_adj,u,b ≥ γ_th(m)]
(conservative rule: the UE's MCS must be supported on **all** its RBs — "min-ESM" approximation);
weight w_u (PF: 1/R̄_u; sum rate: 1); buffer D_u = 8·Q_u bits.
Variables: x_{u,b}, y_{u,m}, z_{u,b,m} ∈ {0,1}.

    max   Σ_u w_u Σ_b Σ_m β_m · z_{u,b,m}
    s.t.  Σ_u x_{u,b} ≤ 1                         ∀b           (orthogonality)
          Σ_m y_{u,m} ≤ 1                          ∀u           (one MCS per UE)
          z_{u,b,m} ≤ x_{u,b},  z_{u,b,m} ≤ y_{u,m}, z_{u,b,m} ≥ x_{u,b} + y_{u,m} − 1
          z_{u,b,m} ≤ f_{u,b,m}
          x_{u,b} ≤ Σ_m z_{u,b,m}                 (an assigned RB needs a feasible MCS)
          Σ_{b,m} β_m z_{u,b,m} ≤ D_u + β_max     ∀u           (buffer; slack of 1 RB)
          Σ_b x_{u,b} ≥ n_min,u (optional GBR)     
Size: |U|·|B|·|M| binaries (10·52·29 ≈ 15 k) — feasible with HiGHS in seconds; for 273 RBs use RBGs.
Upper bound: the LP relaxation (x,y,z ∈ [0,1]) gives an upper bound of the MILP; the optimal MILP is an upper
bound of any heuristic **with the same per-slot objective and the same information**.
Parameters: `time_limit_s`=10, `mip_gap`=1e−4, `solver`="HIGHS", `weights`="pf".

### 7.2 OPT-2: long-term utility with an oracle (`optim_oracle_horizon`)
With the channel of H future slots known (oracle — only for an upper bound), maximize the
α-fair utility of the mean throughput:

    max  Σ_u U_α( (1/H) Σ_{t,b} r_{u,b,t} x_{u,b,t} ),     U_1 = log, U_α = x^{1−α}/(1−α)
    s.t. Σ_u x_{u,b,t} ≤ 1,   0 ≤ x ≤ 1   (continuous relaxation = time sharing)

Concave ⇒ exponential cone (α=1) or power cone (α≠1); solver Clarabel/SCS. The relaxation gives an
**upper bound** of the utility achievable with those channels (r with MCS per RB, ignoring the
single-MCS constraint and HARQ). H default 200 slots; |U|·|B|·H variables (mind the memory).
Test O1: 2 UEs, 1 RB, constant r [2,1], H=1, α=1 → x* = [0.5, 0.5] (log(r_1x)+log(r_2(1−x))
max at x=½); utility = ln 1 + ln 0.5.

### 7.3 OPT-3: QoS (`optim_qos_slot`)
OPT-1 with delay constraints: for RT UEs with W_u ≥ θ·τ_u (θ=0.5) require
Σ β z ≥ min(D_u, bits of the HOL packet). Infeasible → relax through a penalized slack variable.

Optimization tests:
- O2: OPT-1 with |M|=1, w=1, no buffer ⇒ equal to Max C/I.
- O3: optimal MILP value ≥ value (same objective) of PF/Max C/I on the same inputs (100 instances).
- O4: LP ≥ MILP.
- O5: without `[optim]` installed → the import raises `MissingExtraError("optim")` with a clear message.

## 8. References
- R. Jalali, R. Padovani, R. Pankaj, "Data throughput of CDMA-HDR a high efficiency-high data rate
  personal communication wireless system", IEEE VTC 2000-Spring.
- F. Kelly, "Charging and rate control for elastic traffic", Eur. Trans. Telecommun. 8(1), 1997.
- R. Knopp, P. Humblet, "Information capacity and power control in single-cell multiuser
  communications", IEEE ICC 1995.
- J. Mo, J. Walrand, "Fair end-to-end window-based congestion control", IEEE/ACM ToN 8(5), 2000.
- A. L. Stolyar, "On the asymptotic optimality of the gradient scheduling algorithm for multiuser
  throughput allocation", Operations Research 53(1), 2005.
- C. Wengerter, J. Ohlhorst, A. G. E. von Elbwart, "Fairness and throughput analysis for generalized
  proportional fair frequency scheduling in OFDMA", IEEE VTC 2005-Spring.
- M. Andrews, K. Kumaran, K. Ramanan, A. Stolyar, P. Whiting, R. Vijayakumar, "Providing quality of
  service over a shared wireless link", IEEE Commun. Mag. 39(2), 2001.
- J.-H. Rhee, J. M. Holtzman, D. K. Kim, "Scheduling of real/non-real time services: adaptive EXP/PF
  algorithm", IEEE VTC 2003-Spring, doi:10.1109/VETECS.2003.1207583 (checked).
- B. Sadiq, R. Madan, A. Sampath, "Downlink scheduling for multiclass traffic in LTE", EURASIP J. Wireless Commun.
  Netw., 2009, art. 510617, doi:10.1155/2009/510617 (EXP/LOG constants per delay target).
- S. Shakkottai, A. L. Stolyar, "Scheduling for multiple flows sharing a time-varying channel: the
  exponential rule", AMS Translations Series 2, vol. 207, 2002.
- B. Sadiq, S. J. Baek, G. de Veciana, "Delay-optimal opportunistic scheduling and approximations: the
  Log rule", IEEE/ACM ToN 19(2), 2011 (INFOCOM 2009 version).
- F. Capozzi, G. Piro, L. A. Grieco, G. Boggia, P. Camarda, "Downlink packet scheduling in LTE cellular
  networks: key design issues and a survey", IEEE Commun. Surveys & Tutorials 15(2), 2013.
- G. Piro et al., IEEE Trans. Multimedia 13(5), 2011 (FLS).
- T. Yoo, A. Goldsmith, IEEE JSAC 24(3), 2006 (SUS/ZFBF).
- Y. Saito et al., IEEE VTC 2013-Spring; A. Benjebbour et al., ISPACS 2013 (NOMA).
- S. Diamond, S. Boyd, "CVXPY: A Python-embedded modeling language for convex optimization", JMLR 17, 2016.
- Q. Huangfu, J. A. J. Hall, "Parallelizing the dual revised simplex method", Math. Prog. Comp. 10, 2018 (HiGHS).
- P. J. Goulart, Y. Chen, "Clarabel: an interior-point solver for conic programs with quadratic
  objectives", arXiv:2405.12762, 2024.
