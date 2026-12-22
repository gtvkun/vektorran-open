# Spec: Traffic, per-packet queue and QoS (5QI)

> Kind: `traffic`. Modules: `traffic/queue.py` (SoA queue), `traffic/qos.py` (5QI table),
> `traffic/models/*.py` (generators), `traffic/mix.py` (mix per group).
> Step 4 of the slot: arrivals + deadline discard. The scheduler reads `buffer_bytes`, `hol_delay_s`,
> QoS; HARQ takes/returns bytes; metrics read the statistics.

## 1. Purpose
Generate packet arrivals per UE with standardized models, keep a **per-packet** FIFO queue
(with segmentation), compute the HOL delay, apply deadline/overflow discard and produce
QoS statistics per UE and per 5QI, reproducibly and independently of the scheduler
decisions.

## 2. Interface

```python
class TrafficModel(Protocol):                 # kind "traffic" (generator)
    def reset(self, ue_ids: Int[K], numerology: Numerology, rng_factory) -> None
    def arrivals(self, t: int) -> PacketBatch   # packets arriving at slot t (for its UEs)

@dataclass
class PacketBatch:   # SoA
    ue: Int[N]; size_bytes: Int[N]; arrival_slot: Int[N]; arrival_time_s: Float[N]
    flow_tag: Int[N]  # optional (e.g. id of the FTP file / video frame)

class PacketQueue:                            # traffic/queue.py (not a kind; 1 global instance)
    def push(self, batch: PacketBatch) -> None
    def drop_expired(self, t: int) -> DropReport
    def buffer_bytes(self) -> Int[U]
    def hol_delay_s(self, t: int) -> Float[U]
    def pull(self, ue: int, n_bytes: int, t: int) -> list[Segment]   # takes for a TB (HARQ keeps it)
    def requeue_front(self, ue: int, segments: list[Segment]) -> None
    def delivered(self, ue: int, segments: list[Segment], t: int) -> None  # ACK: closes complete packets
    def lost(self, ue: int, segments, t, reason) -> None
    stats: QueueStats
```

### 2.1 Structure (struct-of-arrays, no per-packet objects)
Preallocated circular buffers `[U, Q_max]` (Q_max default 4096 per UE, grows ×2 if needed):
`size`, `remaining`, `arrival_slot`, `arrival_time_s`, `deadline_slot`, `flow_tag`,
plus `head[U]`, `tail[U]`, `count[U]`, `bytes[U]`. Bytes in flight (HARQ) are **not** in
`bytes[U]` but in `in_flight[U]`; each `Segment = (ue, packet_slot_idx, offset, n_bytes, arrival_slot)`.

Full buffer: flag `full_buffer[U]`; `buffer_bytes = INT64_MAX//2`; `pull` synthesizes segments;
no delay/discard.

### 2.2 Queue rules
- FIFO per UE (one flow per UE in v1; several flows/UE is an extension: `flow` as a 2nd dimension).
- `pull(n_bytes)`: takes from the head, segmenting the last packet (RLC segmentation; TS 38.322).
  `n_bytes = floor(TBS/8) − header_bytes·(no. of SDUs/segments)`; `header_bytes` default 0
  (MAC/RLC/PDCP overhead ignored; a parameter for studies — checked values:
  PDCP 2 B (12-bit SN) or 3 B (18-bit SN), TS 38.323 V17.5.0 §6.2.2; RLC UMD 1 B (whole SDU) or 1–2 B + 2 B
  of SO (segment), AMD 2–3 B (12/18-bit SN) + 2 B of SO per segment, TS 38.322 V17.3.0 §6.2.2; MAC
  subheader 2–3 B (8/16-bit L field), TS 38.321 §6.1.2).
- A packet is **delivered** when all its bytes have been ACKed; packet delay =
  `(t_ack_tx − arrival_slot + 1)·slot_s`, where t_ack_tx = slot of the (successful) transmission of the
  last segment (the "+1" counts the end of the slot). The HARQ feedback delay does not enter (option
  `delay_includes_harq_feedback=false`).
- HOL delay: `(t − arrival_slot[head] )·slot_s` of the packet at the head with unsent bytes;
  0 if empty. (Bytes in flight do not count — the scheduler sees the next data to send.)
- **Deadline discard** (step 4; equivalent to the PDCP `discardTimer`, TS 38.323 §5.2.2.2 —
  modelled at the gNB): packets entirely in the queue with `t > deadline_slot` are removed,
  `reason="deadline"`. Partially transmitted packets are not discarded (simplification).
  `deadline_slot = arrival_slot + ceil(discard_ms·2^μ)`. Default: `discard_ms = PDB of the 5QI`
  for GBR/delay-critical GBR; `None` (no discard) for non-GBR. The parameter `discard_factor`
  (default 1.0) multiplies the PDB.
- **Overflow**: `max_queue_bytes[U]` (default None); a packet that does not fit is discarded on arrival
  (`reason="overflow"`, tail drop).
- HARQ losses: `reason="harq"` (from the `harq` kind with `on_max_tx_failure="drop"`).

### 2.3 Statistics (`QueueStats`, accumulated; windows through observers)
Per UE: `arrived_pkts/bytes`, `delivered_pkts/bytes`, `dropped_pkts/bytes[reason]`,
`delay_sum_s`, `delay_sumsq_s`, `delay_count`, `delay_hist[U, n_bins]` (log-spaced bins
0.1 ms … 10 s, 64 bins — allows approximate percentiles), `pdb_violations` (delivered with
delay > PDB + discarded by deadline), `bytes_within_pdb`.
Derived: goodput = delivered_bytes·8/T; PLR = (dropped)/(arrived); PDB violation rate;
p50/p95/p99 of delay; for FTP: user perceived throughput per file (§4.3).
Per 5QI: aggregation of the same quantities.

## 3. QoS: 5QI table (TS 23.501 Tab. 5.7.4-1)

Checked against TS 23.501 V19.5.0 (ETSI TS 123 501 V19.5.0, 2026-01) and V17.7.0, Tab. 5.7.4-1 (and a public
reproduction of V20.2.0). Note: in Rel-17 (V17.7.0) 5QI 75 was reserved (NOTE 14); in V19.5.0 it returned for V2X/A2X
with the values below. Columns: resource type, default priority
level, PDB (Packet Delay Budget, CN+AN), PER (Packet Error Rate), MDBV (Maximum Data Burst
Volume), averaging window, examples. The NOTES of the standard (PDB adjustments, e.g. subtracting the CN
delay) are not reproduced — see §3.1.

| 5QI | Type | Prior. | PDB | PER | MDBV | Window | Examples |
|---|---|---|---|---|---|---|---|
| 1 | GBR | 20 | 100 ms | 1e−2 | – | 2000 ms | Conversational voice |
| 2 | GBR | 40 | 150 ms | 1e−3 | – | 2000 ms | Conversational video (live) |
| 3 | GBR | 30 | 50 ms | 1e−3 | – | 2000 ms | Real-time gaming, V2X, process automation (monitoring) |
| 4 | GBR | 50 | 300 ms | 1e−6 | – | 2000 ms | Non-conversational video (buffered streaming) |
| 65 | GBR | 7 | 75 ms | 1e−2 | – | 2000 ms | MC-PTT voice (mission critical) |
| 66 | GBR | 20 | 100 ms | 1e−2 | – | 2000 ms | Non-MC PTT voice |
| 67 | GBR | 15 | 100 ms | 1e−3 | – | 2000 ms | Mission-critical video |
| 75 | GBR | 25 | 50 ms | 1e−2 | – | 2000 ms | V2X/A2X messages |
| 71 | GBR | 56 | 150 ms | 1e−6 | – | 2000 ms | Live uplink streaming |
| 72 | GBR | 56 | 300 ms | 1e−4 | – | 2000 ms | Live uplink streaming |
| 73 | GBR | 56 | 300 ms | 1e−8 | – | 2000 ms | Live uplink streaming |
| 74 | GBR | 56 | 500 ms | 1e−8 | – | 2000 ms | Live uplink streaming |
| 76 | GBR | 56 | 500 ms | 1e−4 | – | 2000 ms | Live uplink streaming |
| 5 | Non-GBR | 10 | 100 ms | 1e−6 | – | – | IMS signalling |
| 6 | Non-GBR | 60 | 300 ms | 1e−6 | – | – | Buffered video, TCP (web, e-mail, FTP) |
| 7 | Non-GBR | 70 | 100 ms | 1e−3 | – | – | Voice, live video, interactive gaming |
| 8 | Non-GBR | 80 | 300 ms | 1e−6 | – | – | Buffered video, TCP |
| 9 | Non-GBR | 90 | 300 ms | 1e−6 | – | – | Buffered video, TCP (default) |
| 10 | Non-GBR | 90 | 1100 ms | 1e−6 | – | – | Same, including satellite access |
| 69 | Non-GBR | 5 | 60 ms | 1e−6 | – | – | Delay-sensitive MC signalling |
| 70 | Non-GBR | 55 | 200 ms | 1e−6 | – | – | MC data |
| 79 | Non-GBR | 65 | 50 ms | 1e−2 | – | – | V2X messages |
| 80 | Non-GBR | 68 | 10 ms | 1e−6 | – | – | Low-latency eMBB, AR |
| 82 | Delay-critical GBR | 19 | 10 ms | 1e−4 | 255 B | 2000 ms | Discrete automation |
| 83 | Delay-critical GBR | 22 | 10 ms | 1e−4 | 1354 B | 2000 ms | Discrete automation; V2X platooning |
| 84 | Delay-critical GBR | 24 | 30 ms | 1e−5 | 1354 B | 2000 ms | Intelligent transport systems |
| 85 | Delay-critical GBR | 21 | 5 ms | 1e−5 | 255 B | 2000 ms | High-voltage electricity distribution; V2X remote driving |
| 86 | Delay-critical GBR | 18 | 5 ms | 1e−4 | 1354 B | 2000 ms | V2X collision avoidance, platooning |
| 87 | Delay-critical GBR | 25 | 5 ms | 1e−3 | 500 B | 2000 ms | Interactive — motion tracking data |
| 88 | Delay-critical GBR | 25 | 10 ms | 1e−3 | 1125 B | 2000 ms | Interactive — motion tracking |
| 89 | Delay-critical GBR | 25 | 15 ms | 1e−4 | 17000 B | 2000 ms | Visual content for cloud/edge/split rendering |
| 90 | Delay-critical GBR | 25 | 20 ms | 1e−4 | 63000 B | 2000 ms | Visual content for cloud/edge/split rendering |

Implementation: `QOS_TABLE: dict[int, Qos5qi]` (dataclass: `resource_type`, `priority`, `pdb_ms`,
`per`, `mdbv_bytes|None`, `avg_window_ms|None`, `examples`), data file
`traffic/data/5qi.yaml` with the field `source: "TS 23.501 V20.2.0 Tab. 5.7.4-1"`. Non-standardized 5QIs
(128–254) can be defined in the scenario.

### 3.1 PDB in the RAN
The standard defines the end-to-end PDB between the UE and the UPF; part of it belongs to the CN (TS 23.501 quotes values of
1–20 ms per NOTE; checked in NOTEs 4–7 and 13 of Tab. 5.7.4-1: static CN PDB of 1 ms for 5QIs
82, 83, 87–90; 2 ms for 80, 85, 86; 5 ms for 84; 10 ms for 65, 69, 70; 20 ms for 1–10, 66, 67, 71–73, 75, 76, 79;
none for 74). Global parameter `cn_delay_ms` (default 0, e.g. 20 for
"classic" GBR 5QIs): `pdb_ran = PDB − cn_delay_ms` used for discard, metrics and schedulers.

### 3.2 Arrays exposed to the scheduler (`QosArrays`)
`five_qi[U]`, `priority[U]`, `pdb_s[U]` (RAN), `per[U]`, `is_gbr[U]` (GBR or DC-GBR),
`is_rt[U]` (= is_gbr or pdb ≤ `rt_pdb_threshold_ms`=100), `gbr_bps[U]` (from the traffic group,
default = mean rate of the source model for GBR), `mdbv_bytes[U]`.

## 4. Traffic models

All of them generate arrival times in **continuous time** [s] and map them to a slot
`arrival_slot = floor(t_arr / slot_s + 1e−9)` (several packets in the same slot allowed).
Each UE has its own stream `rng = factory("traffic", ue_id)` (SeedSequence with spawn key
(ID_TRAFFIC, ue)), generated **ahead of time and lazily**: the arrival sequence of a
UE depends on nothing but the seed → identical across schedulers (common random numbers).
Initial offset: uniform phase in [0, period) per UE (the UE's stream) for periodic sources.

### 4.1 Full buffer (`full_buffer`)
Queue always with data. Parameters: none. Delay metrics undefined (NaN).

### 4.2 CBR (`cbr`)
A packet of `size_bytes` every `period_ms` (+ optional jitter ~ U[−j, j]).

| Parameter | Default | Range | Unit |
|---|---|---|---|
| `size_bytes` | 1500 | 1..10⁶ | B |
| `period_ms` | 10 | >0 | ms |
| `jitter_ms` | 0 | ≥0 | ms |
| `phase` | `random` | random, zero | – |

Test T1: μ=1, 100 B every 20 ms, zero phase → arrivals at slots 0, 40, 80, …; in 1 s: 50 packets, 5000 B.

### 4.3 FTP Model 3 (`ftp3`)
Reference: 3GPP TR 36.872 V12.1.0 Annex A.1 and TR 36.889 V13.0.0 Annex A.1 (definition of "FTP
traffic model 3") — sections checked: "Traffic model" row of the assumption tables (e.g. TR 36.872 Tab. A.1.1-1;
TR 36.889 A.1.1/A.1.2), 0.5 Mbyte file; FTP 1/2 in TR 36.814 V9.0.0 §A.2.1.3.1. Model: fixed-size files arrive at each
UE following a Poisson process; each file becomes one large "packet" (segmented by the queue).

| Parameter | Default | Range | Unit | Source |
|---|---|---|---|---|
| `file_size_bytes` | 500 000 (0.5 MB) | 0.1 MB / 0.5 MB / 2 MB usual | B | TR 36.872/36.889 (checked: MB = 10⁶ B; TR 36.814 V9.0.0 §A.2.1.3.4 uses "500kbyte = 4 Mbit") |
| `lambda_per_s` | 1.0 | >0 | files/s per UE | chosen for the offered load |
| `offered_load_bps` | – | – | bit/s | alternative: λ = load/(8·size) |

Decision: the default value is `file_size_bytes = 500_000` (0.5·10⁶) — explicit in the YAML to avoid
ambiguity (convention checked: 10⁶ B).
Specific metric: **user perceived throughput** (UPT) per file = `8·file_size / (t_last_byte_ack − t_arrival)`;
report the mean, p5, p50, p95 of UPT (usual 3GPP metric for FTP 3).
Test T2: λ = 2/s, 2000 s → no. of files ≈ 4000 ± 3·√4000 (≈190); inter-arrivals with mean 0.5 s
(KS test against the exponential, p > 0.01).

### 4.4 VoIP (`voip`) — 2-state on–off model
References: ITU-R M.2135-1 (2009), Annex 2 §2 ("VoIP traffic model", Tab. A2-1) and 3GPP TR 36.814 V9.0.0
§A.2.1.3.2 (VoIP metrics) — sections checked; the model is also in the IEEE 802.16m EMD.

- Markov chain with ON (talk spurt) and OFF (silence) states, evaluated at every 20 ms voice
  frame; state switching probability per frame `c = 0.01` in both → mean duration of
  each state 2 s, activity factor 50%.
- ON: one packet every 20 ms with `payload_on_bytes` = 40 B (AMR 12.2 kbit/s: 244 bits ≈ 31 B
  + overhead, checked in M.2135-1 Tab. A2-1: 10-bit RTP pre-header (244 + 10 = 254 bits → 32 B), compressed RTP/UDP/IP
  4 B, RLC/security 2 B, CRC 2 B → 40 B).
- OFF: SID every 160 ms with `payload_sid_bytes` = 15 B (checked: M.2135-1 Tab. A2-1, "5 bytes + header").
- Initial state: stationary (ON with prob. 0.5). Default 5QI 1.
- Usual VoIP capacity criterion: a UE is satisfied if ≥ 98% of its packets are delivered within ≤ 50 ms of
  RAN delay; capacity = no. of UEs/cell with ≥ 95% satisfied (checked: TR 36.814 V9.0.0
  §A.2.1.3.2, bracketed values [95 %], [98 %], [50 ms]; ITU-R M.2135-1 §7.1.3 requires < 2 % of users in
  outage, i.e. ≥ 98 % satisfied). Implement as the metric `voip_satisfaction(threshold_ms=50, ratio=0.98)`.

| Parameter | Default | Unit |
|---|---|---|
| `frame_ms` | 20 | ms |
| `p_switch` | 0.01 | per frame |
| `payload_on_bytes` | 40 | B |
| `sid_period_ms` | 160 | ms |
| `payload_sid_bytes` | 15 | B |

Test T3: 10⁴ s simulated → fraction of time ON ∈ [0.48, 0.52]; mean rate ≈ 0.5·40·8/0.02 +
0.5·15·8/0.16 = 8000 + 375 = 8375 bit/s (±3%).

### 4.5 Video — NGMN streaming (`video_ngmn`)
Reference: NGMN Alliance, "NGMN Radio Access Performance Evaluation Methodology", v1.0, Jan. 2008,
Annex A, Tab. 8 "Video Streaming Traffic Parameters" — checked. The Pareto k (40 B / 2.5 ms) was confirmed in
Tab. 40 of IEEE 802.16m-08/004r5 (EMD), which has the same parameters. Note: the EMD discards and redraws x > max;
NGMN (and this spec) saturates at max.

- Frames every 100 ms (10 fps); 8 packets (slices) per frame.
- Packet size: truncated Pareto, K = 40 B, α = 1.2, max 250 B (mean ≈ 100 B).
- Interval between packets within the frame: truncated Pareto, K = 2.5 ms, α = 1.2, max 12.5 ms (mean ≈ 6 ms).
- Nominal mean rate 64 kbit/s (8·100 B·8 bit / 0.1 s).
- Truncated Pareto: `x = K / U^{1/α}`, U ~ U(0,1]; if x > max → x = max (truncation by
  saturation, as in NGMN). Mean: `E = αK/(α−1) − K^α·max^{1−α}/(α−1)`
  → size: 240 − 138.6 = 101.4 B; interval: 15 − 9.06 = 5.94 ms.

Test T4: 10⁵ samples → means 101.4 B ± 1% and 5.94 ms ± 1%.

### 4.6 XR / cloud gaming (`xr`) — 3GPP TR 38.838
Reference: 3GPP TR 38.838 V17.0.0, "Study on XR (Extended Reality) evaluations for NR", §5.1
(DL traffic models) — checked: §5.1.1 Tab. 5.1.1.1-1 (size), 5.1.1.2-1 (jitter), 5.1.1.4-1 (X = 99 %);
§5.3.1 Tab. 5.3.1-1 (VR: R = 30/45 Mb/s, optional 60; F = 60 fps; PDB 10 ms, optional 5/20); §5.4.1 Tab. 5.4.1-1
(CG: R = 30/8 Mb/s, optional 45; PDB 15 ms, optional 10/30); §7.2.2 (capacity with Y = 90 %, optional 95 %).
F = 30/90 fps are our extensions (the TR uses 60 fps and mentions 120).

- One packet (frame/"PDU set") per video frame at `fps` (default 60; options 30, 90, 120).
- Size: truncated Gaussian with mean `S̄ = R/(8·fps)` bytes, standard deviation 10.5% of S̄, range
  [50%, 150%]·S̄ (resample outside the range).
- Arrival jitter: truncated Gaussian with mean 0, standard deviation 2 ms, range [−4, 4] ms, added to the nominal
  instant k/fps.
- `rate_mbps` default 30 (VR/AR; 45 alternative; CG 8 or 30).
- Default PDB 10 ms (VR/AR), 15 ms (CG); reliability: a UE is satisfied if ≥ 99% of its packets are
  delivered within the PDB; capacity = no. of UEs/cell with ≥ 90% satisfied.
- A packet > MTU is one logical "packet" in the queue (segmented by the MAC). Test T5: R=30 Mb/s, 60 fps
  → S̄ = 62 500 B; samples ∈ [31 250, 93 750]; mean rate 30 Mb/s ± 1%.

### 4.7 Mix per group (`mix`)
```yaml
traffic:
  assignment: fraction        # fraction | count | by_ue_index
  groups:
    - {name: embb, fraction: 0.6, model: ftp3, params: {lambda_per_s: 1.5}, five_qi: 9}
    - {name: voice, fraction: 0.3, model: voip, five_qi: 1}
    - {name: xr, fraction: 0.1, model: xr, params: {rate_mbps: 30, fps: 60}, five_qi: 89, gbr_bps: 3.0e7}
```
Assignment: `fraction` → counts = largest remainder of fraction·U, then a random permutation of the
UEs with the stream `traffic/assign` (independent of the others). `group[U]` is exposed in `SlotReport` for
per-group metrics. The fractions must sum to 1 (±1e−9) — pydantic validation.
Test T6: U=10, fractions (0.6, 0.3, 0.1) → counts (6, 3, 1); same seed → same assignment.

## 5. Time conversion (ms → slots)
Through `Numerology.ms_to_slots` (`phy_tables.md` §3.1): deadlines and discard with `ceil`; averaging windows
with `floor`; minimum 1 slot. Every QoS quantity is stored in seconds **and** in slots
(`pdb_slots[U]`) at `reset()`. Test: PDB 5 ms at μ=3 → 40 slots; at μ=0 → 5 slots.

## 6. Contract tests (kind `traffic`)
1. Determinism: same seed → same arrivals (bytes and slots) per UE.
2. Independence: arrivals do not change if the scheduler changes (run with RR and PF, compare `arrived`).
3. Conservation: `arrived = delivered + dropped + in_queue + in_flight` (bytes) at every slot.
4. FIFO: the delay of the delivered packets of a UE is consistent with the arrival order (packets delivered
   in `arrival_slot` order).
5. Discard: no packet delivered with `t_tx > deadline_slot` if discard is active and the packet
   was whole in the queue at the deadline.
6. HOL: `hol_delay_s(t)` = 0 for an empty queue; grows 1 slot per slot without service.

## 7. References
- 3GPP TS 23.501, "System architecture for the 5G System", §5.7.3–5.7.4, Tab. 5.7.4-1.
- 3GPP TS 38.322 (RLC), TS 38.323 (PDCP, §5.2.2.2 discardTimer), TS 38.321 (MAC).
- 3GPP TR 36.814 V9.2.0, Annex A (traffic models); 3GPP TR 36.872 V12.1.0, Annex A; 3GPP TR 36.889 V13.0.0, Annex A (FTP model 3).
- 3GPP TR 25.814 V7.1.0 (VoIP capacity criterion).
- ITU-R M.2135-1, "Guidelines for evaluation of radio interface technologies for IMT-Advanced", 2009.
- NGMN Alliance, "NGMN Radio Access Performance Evaluation Methodology", v1.0, 2008.
- 3GPP TR 38.838 V17.0.0, "Study on XR (Extended Reality) evaluations for NR", 2021.
