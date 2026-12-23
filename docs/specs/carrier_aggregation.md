# Spec: Carrier aggregation (CA) and dual connectivity (DC)

> Scenario section: `carriers:` (new). Context field: `SlotContext.ca` (`CaInfo`, new). Metric: `carrier_aggregation`
> (alias `ca`). Catalog scenario: `3gpp_uma_ca`.
> Modules: `ca/path.py` (engine helper), `ca/metrics.py`, `core/config.py` (`CarrierAggregationConfig`,
> `ComponentCarrierConfig`), `core/results.py` (`cc` dimension).
> Dependencies: [pathloss_los](pathloss_los.md), [fading](fading.md), [csi_harq_la](csi_harq_la.md),
> [schedulers](schedulers.md), [traffic_qos](traffic_qos.md), [rrm](rrm.md), [uplink](uplink.md) (TDD pattern).
> Clean-room: 3GPP TS 38.300, TS 38.321, TS 38.214, TS 38.306, TS 38.101-1, TS 36.300, TR 38.901, TS 37.340 and
> the paper in §12. Dual connectivity (§9) is a **design only**: it is not implemented.

## 1. Scope

With carrier aggregation a UE is served on several component carriers (CCs) at the same time. One CC is the
primary cell (PCell), the others are secondary cells (SCells). This module adds CA to the downlink engine as an
optional feature. A scenario without a `carriers:` section runs exactly as before (bit-exact; no module of
`vektorran.ca` is imported).

What is modelled:

- up to 16 serving cells (PCell + 15 SCells) with their own carrier frequency, bandwidth / `n_rb`, BS power and
  UE noise figure;
- per CC: pathloss at the CC frequency, small-scale fading, CSI, link adaptation (OLLA), link abstraction, one
  HARQ entity and one scheduler instance;
- one shared traffic buffer per UE: data scheduled on any CC drains the same queue and is counted once;
- UE capability: number of serving cells per CA-capable UE and the fraction of CA-capable UEs; static SCell
  activation;
- two cross-CC policies: independent per-CC scheduling, and cross-CC proportional fair (aggregated average
  throughput, §5);
- KPIs per CC and aggregated; a `cc` dimension in the results dataset.

What is **not** modelled (see §10): CCs with different numerologies, the uplink and MIMO paths with CA, SCell
activation/deactivation over time, cross-carrier scheduling signalling (PDCCH on another CC), correlated
fading between contiguous CCs, and dual connectivity.

## 2. Standards basis

| Topic | Rule used here | Reference |
|---|---|---|
| CA concept | Two or more CCs are aggregated; the UE has one RRC connection, with one PCell and SCells added by RRC. Up to 16 serving cells (to be confirmed: exact clause and release). | TS 38.300 §5.4.1 (clause number to be confirmed) |
| MAC | One MAC entity per UE (per cell group). The multi-carrier nature of the PHY is visible only to the MAC, which has **one HARQ entity per serving cell**. | TS 38.300 §6 (Layer 2; CA subclause to be confirmed), TS 38.321 §5.3.2.1 |
| HARQ | A retransmission stays on the serving cell of its HARQ entity. | TS 38.321 §5.3.2.1 |
| SCell activation | SCells are activated/deactivated by MAC CE or timers. Here every configured SCell is active from the start (static). | TS 38.321 §5.9 |
| TBS | The TBS is computed per PDSCH, i.e. per CC, from the CC's MCS, PRBs and layers. | TS 38.214 §5.1.3.2 |
| UE capability | CA support is signalled per band combination (number of CCs, bandwidths). Here it is reduced to "serving cells per UE". | TS 38.306 §4.2.7 (band-combination parameters; clause to be confirmed) |
| Deployment | Co-located, overlaid CCs on the same sites and sectors; the coverage of each CC follows from its pathloss (CA deployment scenarios 1 and 2). | TS 36.300 Annex J |
| Bands / N_RB | n78 (3300–3800 MHz) and n41 (2496–2690 MHz), both TDD; 20 MHz at 30 kHz = 51 PRB. | TS 38.101-1 Table 5.2-1, Table 5.3.2-1 |
| Channel | The pathloss depends on the frequency; the LOS state is a property of the geometry; the same large-scale random variables are used for all frequencies of a multi-frequency simulation (to be confirmed: exact wording of the clause). | TR 38.901 §7.4.1, §7.4.2, §7.6.5 |

## 3. Configuration

The base `carrier:`, `channel.fading`, `phy:` and `mac:` sections describe the PCell (CC 0). The section
`carriers:` lists the SCells:

```yaml
carriers:
  secondary:                 # CC 1..K-1 (1 to 15 entries)
    - name: n41              # label (default scell<k>)
      fc_ghz: 2.6            # required
      bandwidth_mhz: 20      # default 20
      n_rb: null             # null = TS 38.101-1/-2 table for (bandwidth, SCS)
      numerology: null       # must equal simulation.numerology (null = the same)
      bs_tx_power_dbm: null  # [-30, 80] dBm, power_split: per_cc only; null = the cell power (see below)
      ue_noise_figure_db: null
      fading: null           # null = the PCell's spec (a new instance); same for the keys below
      csi: null
      link_abstraction: null
      link_adaptation: null
      harq: null
      scheduler: null
  policy: independent        # independent | cross_cc_pf
  max_ccs_per_ue: null       # serving cells per CA-capable UE (null = every CC)
  capable_fraction: 1.0      # fraction of CA-capable UEs; the others use the PCell only
  power_split: per_cc        # per_cc | shared (BS power over the CCs, see below)
```

Validation:

- a CC with another numerology is rejected (one slot grid, §10);
- CC names (given or the default `scell<k>`) must be unique;
- the channels `[f_c − BW/2, f_c + BW/2]` of any two CCs, PCell included, must not overlap (adjacent channels
  are allowed);
- `n_rb` is derived when omitted and may not exceed the N_RB of TS 38.101-1/-2 Table 5.3.2-1 for (bandwidth, SCS,
  FR). A bandwidth/SCS pair outside that table gives a warning; `n_rb` is then estimated (90 % occupancy) and
  bounded by `⌊BW/(12·SCS)⌋`;
- `bs_tx_power_dbm` must lie in [−30, 80] dBm and is rejected with `power_split: shared`;
- `max_ccs_per_ue < K` gives a warning: the SCells with index `≥ max_ccs_per_ue` serve no UE but are still
  simulated (channel, CSI, empty allocations), which costs run time;
- component specs are validated against their kinds like every other section.

`resolved()` omits `carriers` when unused.

BS power (`power_split`). This is a modelling assumption, not a 3GPP rule:

- `per_cc` (default): each CC has its own power amplifier and the full cell power (the deployment's per-cell
  powers, or `carrier.bs_tx_power_dbm`), unless the CC sets `bs_tx_power_dbm`. Adding an SCell adds power;
- `shared`: one power budget per cell, split in proportion to the bandwidth, `P_k = P_cell·BW_k/ΣBW` (PCell
  included, so the PCell power drops too). The engine applies this offset to the PCell cell powers before the
  first large-scale update. `SystemInfo.bs_tx_power_dbm` of the PCell keeps the configured value.

UE capability. `⌊capable_fraction·U + 0.5⌋` UEs (round half up) are CA-capable, chosen by a random permutation
(stream `ca`; no draw when all or none are capable). A capable UE is configured with `min(max_ccs_per_ue, K)`
serving cells: the PCell and the first SCells of the list. The others have the PCell only.

## 4. Engine integration

The PCell is the engine's own single-carrier path. `vektorran.ca.path.CarrierAggregationPath` runs the SCells
next to it. Each SCell is a `ComponentCarrier` with its own `SystemInfo` (`n_rb`, `fc_hz`, `bandwidth_hz`,
`bs_tx_power_dbm`, `noise_figure_db`), its own component instances and its own `TbPipeline`. The path hooks into
the engine at five points (all guarded by `if self.ca is not None`):

1. **Large scale** (`update_large_scale`). For the refreshed UE columns, the SCell pathloss is recomputed at
   `fc_ghz` with the PCell's geometry, LOS state and per-(site, UE) hash keys (h_E, O2I). The engine's pathloss
   instance is reused, and the TR 38.901 models draw their hash seed once, on the PCell's first call, so the
   random parts (UMa h_E, O2I N(0, σ_P²)) are the same on every CC and only the frequency-dependent means change
   (tested). A pathloss model that draws from its `rng` on every call would draw per CC (stream
   `ca_channel[k]`). The shadowing and the
   antenna gain are the PCell's (the shadowing σ of TR 38.901 Table 7.4.1-1 does not depend on the frequency, and
   the antenna model has no frequency term). Per-CC received power per RB:
   `rx_k = P_k − 10·log10(N_RB,k) + G − PL(f_k) + SF`, with `P_k` set by `power_split` (§3).
2. **Serving-cell change** (`_on_serving_change`). The SCells are co-located with the PCell, so they follow it:
   on every serving-cell change (association or handover) the SCell HARQ entities are flushed per
   `rrm.harq_on_ho`, their CSI is invalidated and their OLLA offsets are reset.
3. **Begin of the slot** (`begin_slot`, after the PCell context is built). For each SCell: fading
   (`fading.channel` of the SCell instance, stream `ca_fading[k]`), CSI measurement with the previous slot's
   interference **on that CC**, `csi.available`, LA estimates and one `SlotContext` (`info` = the CC's,
   `eligible_base` = PCell eligibility AND configured, `harq_free`/`retx` from the CC's HARQ entity).
4. **End of the slot** (`end_slot`). Before any TB of the slot is simulated, the SCells are scheduled in index
   order (`schedule`). The scheduler of CC k sees `buffer_bits = max(B − G_k, 0)`, where `B` is the start-of-slot buffer and `G_k` the
   new-data TBS already granted on the CCs `< k` in this slot (`ctx.ca.granted_bits`). The allocation is
   checked (an RB given to a UE without that serving cell raises `AllocationError`) and validated with the v1.5
   contract on the CC's LA (a wrong `rb_owner` shape raises too). A rejected allocation leaves the slot open, as
   for the PCell. The allocations set with `sim.ca.set_allocation` are consumed by this call even when it raises,
   so re-set them before retrying; `sim.ca.clear_allocation(k)` drops a pending one. After the PCell TB
   pipeline (`end`), the per-RB SINR (interference of the **same CC** only) and the TB pipeline of each SCell
   run. All CCs draw TB ids from one counter, because the shared traffic keys its segments by TB id.
5. **Observers** (`_finish`). The PCell components (`phy.*`, `mac.*`, `channel.fading`) observe the PCell report;
   each SCell component observes the report of its own CC; metrics, recorder and observers get the aggregated
   report (§6).

Shared buffer and no double counting. The traffic component is one instance. `traffic.pull` is called once per
CC, and each pull takes what is left. A granted TBS larger than the remaining data is padding: the payload is
what `pull` returns. Delivered, lost and requeued bits are reported by the HARQ entity that carried them. The
bits are conserved (`arrived = delivered + dropped + queued + in flight`, tested with FTP3 over RLC AM).

TDD. The SCells use the duplex pattern of the PCell (`uplink.duplex`): no SCell transmission in UL slots, and
TDD-aware HARQ/CSI timing (`attach_duplex`).

RNG streams (only with CA): `ca` (capability), `ca_channel[k]`, `ca_fading[k]`, `ca_csi[k]`, `ca_scheduler[k]`,
`ca_link[k]`. The PCell streams are unchanged. So a CA run with `capable_fraction: 0` gives exactly the
single-carrier KPIs (tested).

## 5. Cross-CC scheduling policies and `ctx.ca`

Every context of a CA run has `ctx.ca` (`vektorran.core.interfaces.CaInfo`, frozen):

| Field | Meaning |
|---|---|
| `cc`, `n_cc` | index of this CC (0 = PCell), number of CCs |
| `configured` [U] | the UE has this CC as an activated serving cell |
| `policy` | `independent` or `cross_cc_pf` |
| `avg_tput_cc_bps` [U] | EWMA throughput on this CC (`mac.tc_slots`, `mac.average_on`) |
| `avg_tput_agg_bps` [U] | EWMA of the throughput aggregated over all CCs |
| `granted_bits` [U] | new-data bits already granted on the lower-index CCs in this slot (zeros on the PCell) |
| `fc_hz` | carrier frequency of the CC |

`ctx.avg_tput_bps`, read by PF-type schedulers, depends on the policy:

- `independent`: the EWMA on that CC. Each CC runs its own scheduler as if it were alone, over the shared buffer.
- `cross_cc_pf`: the aggregated EWMA on every CC. A PF metric then becomes `r_{u,k}(t) / R_u(t)` with `R_u` the
  average throughput of UE `u` over all its CCs. This is the cross-CC PF scheduler of Wang et al. (2010). It
  gives a CA user lower priority on each CC than a single-carrier user with the same per-CC rate, which restores
  fairness towards single-carrier users. In `tests/test_carrier_aggregation.py` (minimal scenario, half of the
  UEs CA-capable) it raises the throughput of the single-carrier UEs by more than 20 % over `independent`.

Any scheduler can be used on any CC (`carriers.secondary[i].scheduler`). A custom joint scheduler can read
`ctx.ca` (for example `granted_bits`) to coordinate the CCs.

## 6. KPIs and results

The `SlotReport` of a CA slot is the **UE-level (MAC entity)** report:

- summed over the CCs: `ue.served_bits`, `ue.n_rb`, `ue.tbs_bits`, `cell.rb_used`, `cell.served_bits`;
- `ue.scheduled` = scheduled on any CC; `ue.avg_tput_bps` = aggregated EWMA; `ue.buffer_bits` = shared buffer at
  the end of the slot;
- transport-block fields (`mcs`, `layers`, `is_retx`, `ack`, `bler`, `sinr_eff_db`): those of the lowest-index CC
  where the UE is scheduled (the PCell's when it is not scheduled). Per-TB statistics must therefore read the
  per-CC reports: the `bler` metric, the `bler` reward and the RL episode statistics (`tx`, `nack`) count the TBs
  of every CC in `extra["cc_reports"]`; the `carrier_aggregation` metric gives the per-CC BLER;
- per CC: `ue.cc_served_bits`, `ue.cc_n_rb`, `ue.cc_tbs_bits`, `ue.cc_sinr_eff_db` [U,K]; `cell.cc_rb_used`,
  `cell.cc_served_bits` [C,K];
- `extra["cc_reports"]`: the per-CC reports (index 0 = PCell; each has `extra["cc"]` and its own
  `harq_events`); `extra["harq_events"]` concatenates the HARQ events of all CCs (so the `drops` reward sees the
  SCell losses); `allocation` and `extra["ho_events"]` are the PCell's.

So `throughput`, `jain` and the RL rewards see the aggregated throughput without any change.

Metric `carrier_aggregation` (alias `ca`): per CC `cc<k>_mean_ue_tput_mbps`, `cc<k>_sum_tput_mbps`,
`cc<k>_rb_utilization`, `cc<k>_initial_bler`; aggregated `ca_mean_ue_tput_mbps`, `ca_p<q>_ue_tput_mbps`,
`ca_sum_tput_mbps`, `n_cc`, `multi_cc_fraction` (fraction of the scheduled UE-slots served on two or more CCs).

Results dataset: the per-CC fields above are recorded automatically as `ue_cc_*` (slot, ue, cc) and `cell_cc_*`
(slot, cell, cc), with coordinates `cc`, `cc_fc_ghz`, `cc_bandwidth_mhz`, `cc_n_rb` (cc) and `ue_n_cc` (ue).
`Results.save(formats=("parquet",))` writes the 2-D variables to `ue.parquet`/`cell.parquet` (unchanged) and the
`cc` variables to `ue_cc.parquet`/`cell_cc.parquet` (long format: one row per slot, ue/cell and cc). The NetCDF
file keeps the 3-D variables as they are. The provenance lists the SCell
components as `carriers.secondary[i].<kind>`.

## 7. Catalog scenario `3gpp_uma_ca`

`3gpp_uma` (TR 38.901 UMa, 57 sectors, 570 UEs, μ = 1) plus one SCell:

| CC | Band | f_c | Bandwidth | N_RB | Role |
|---|---|---|---|---|---|
| 0 | n78 (TDD) | 3.5 GHz | 20 MHz | 51 | PCell (the `3gpp_uma` carrier) |
| 1 | n41 (TDD) | 2.6 GHz | 20 MHz | 51 | SCell, co-located |

Bands and N_RB: TS 38.101-1 Tables 5.2-1 and 5.3.2-1. Whether the inter-band combination CA_n41-n78 is listed in
TS 38.101-3 is **to be confirmed**; it does not change the physics of this model. The lower frequency gives the
SCell a lower pathloss, so it has the better coverage (CA deployment scenario 2 of TS 36.300 Annex J). Policy
`independent`; set `carriers.policy: cross_cc_pf` to compare.

## 8. Reinforcement learning

The RL environments keep working unchanged: the agent acts on the PCell context (`begin_slot`/`end_slot`), the
SCells are scheduled by their configured schedulers inside `end_slot`, and the observations/rewards read the
aggregated report. **Limitation:** there are no per-CC RL actions yet. Custom code can drive an SCell directly:
`sim.ca.contexts()` gives the SCell contexts of the current slot (their `buffer_bits` is the start-of-slot buffer
until the CC is scheduled) and `sim.ca.set_allocation(k, alloc)` replaces the scheduler of SCell `k` for the next
`end_slot` (one shot).

## 9. Dual connectivity (design only, not implemented)

Multi-radio dual connectivity (TS 37.340) serves a UE from two cell groups: a master cell group (MCG) on the
master node and a secondary cell group (SCG) on a secondary node, usually on different sites (for example an FR1
macro layer plus small cells). Unlike CA, each cell group has its **own MAC entity** and its own scheduler; the
two nodes are linked by a non-ideal backhaul. A split bearer is split at PDCP (TS 37.340 §4.2.2; TS 38.323
§5.2.1 for the PDCP transmit operation).

Proposed design (reusing this module):

1. **Deployment**: a second deployment for the SCG (`dc.secondary_deployment`), with its own cells and
   association. The SCG would be a `ComponentCarrier` whose `LinkState` has its **own** geometry, LOS state and
   shadowing (other sites), and its own serving cell per UE.
2. **Traffic**: one PDCP-level buffer per UE feeding two RLC/MAC buffers (one per cell group). Split policies:
   `static` (fixed ratio) and `buffer`/`throughput`-based (share proportional to the recent throughput or to the
   queue-drain time of each leg), with a configurable backhaul delay before data reaches the SCG buffer.
3. **Scheduling**: independent per cell group (each node schedules alone, no `granted_bits` coordination), per
   cell-group KPIs and a `cg` dimension in the results.
4. **Mobility**: SCG addition/release/change triggered by SCG RSRP events, independent of the MCG handover.

Why it is not implemented here: a second deployment with its own association and handover, a split PDCP/RLC
traffic model and the backhaul delay are each larger than the CA path. A half-working DC would bias results, so
it is left as future work. The catalog scenario `hetnet_dc` is therefore not provided.

## 10. Limitations

- **Numerology**: all CCs use `simulation.numerology` (one slot grid). Mixed numerologies (e.g. a 15 kHz SCell
  with a 30 kHz PCell) need a multi-rate slot loop and are rejected at validation.
- **Downlink, SISO only**: `link: ul | both`, the MIMO path and `ris:` are rejected with CA.
- **Static SCell activation**: no activation/deactivation MAC CE, no `sCellDeactivationTimer`, no activation delay.
- **Co-located CCs**: same sites, sectors, antenna pattern and serving cell as the PCell; the SCells follow the
  PCell's handover. Inter-site CA is not modelled.
- **Fading**: independent realization per CC (a second instance with its own stream). This fits inter-band CA;
  for contiguous intra-band CCs the true fading is correlated across the CC boundary (same delay profile).
- **Shadowing / LOS**: the PCell's realization is reused on every CC (fully correlated across frequencies).
- **Scheduling order**: CC 0 first, then the SCells in list order; no joint optimization over CCs beyond
  `cross_cc_pf` and `granted_bits`.
- **Control channel**: no PDCCH capacity limit per CC and no cross-carrier scheduling.
- **Report**: the transport-block fields of the aggregated report are those of one CC (§6).
- **BS power**: `per_cc` (default) gives every CC the full cell power; `shared` splits one budget by bandwidth
  (§3). Neither models PA back-off or per-band power limits.
- **Pathloss draws**: the random parts of the pathloss are shared across CCs only for models that key them by a
  seed drawn once (the TR 38.901 models, §4).
- **RL**: no per-CC actions (§8). **DC**: design only (§9).

## 11. Validation

`tests/test_carrier_aggregation.py`:

- config: default absent, YAML round trip, numerology mismatch, invalid specs, derived `n_rb`, overlapping
  channels, duplicate names, `n_rb` above the table, power bounds, warnings for non-tabulated bandwidths and unused
  SCells;
- an adjacent SCell with the PCell's SINRs (same bandwidth, flat channel, noise figure compensating the
  pathloss difference) doubles the throughput;
- `power_split: shared` (per-CC and total power), shared pathloss draws, round-half-up capability count;
- `bler` metric/reward and aggregated HARQ events over all CCs; SCell HARQ requeue on handover with bit
  conservation; `clear_allocation` and a wrong-shape SCell allocation;
- `carriers: null` gives the same dataset and provenance as no section; NetCDF and Parquet export of the `cc`
  variables;
- `capable_fraction: 0` gives exactly the single-carrier KPIs;
- pathloss of the SCell = PCell pathloss + `20·log10(f_k/f_0)` with free space (also after mobility refreshes);
- UE capability (`max_ccs_per_ue`, `capable_fraction`): an unconfigured CC is never used; an allocation to an
  unconfigured UE raises `AllocationError`;
- shared buffer (FTP3 over RLC AM, NR HARQ on both CCs): bit conservation, unique TB ids across CCs, the SCell
  sees the start-of-slot buffer minus the PCell grant;
- `cross_cc_pf` favours the single-carrier UEs over `independent` (Wang et al. 2010);
- handover side effects on the SCells, TDD blanking, results dimensions, provenance, the RL environment on a CA
  scenario, and a short run of `3gpp_uma_ca`;
- a randomized test of the report aggregation (`aggregate_reports`).

The single-carrier golden KPIs (`tests/test_golden_kpis.py`) are unchanged.

## 12. References

- 3GPP TS 38.300, NR and NG-RAN overall description, Stage 2 (Release 17; version to be confirmed): §5.4.1
  carrier aggregation, §6 Layer 2 (clause numbers to be confirmed).
- 3GPP TS 38.321, NR MAC protocol specification: §5.3.2.1 HARQ entity (one per serving cell), §5.9
  activation/deactivation of SCells.
- 3GPP TS 38.214, NR physical layer procedures for data: §5.1.3.2 transport block size determination.
- 3GPP TS 38.306, NR UE radio access capabilities: §4.2.7 band-combination parameters (clause to be confirmed).
- 3GPP TS 38.101-1, NR UE radio transmission and reception, Part 1 (FR1): Table 5.2-1 (operating bands), Table
  5.3.2-1 (maximum transmission bandwidth configuration N_RB); TS 38.101-3 (CA band combinations).
- 3GPP TS 36.300, E-UTRA and E-UTRAN overall description: Annex J (carrier aggregation deployment scenarios).
- 3GPP TR 38.901, Study on channel model for frequencies from 0.5 to 100 GHz: §7.4.1 (pathloss), §7.4.2 (LOS
  probability), §7.6.5 (multi-frequency simulations; clause to be confirmed).
- 3GPP TS 37.340, Multi-connectivity, overall description, Stage 2: §4 (MR-DC), §4.2.2 (bearer types, split
  bearer); TS 38.323, NR PDCP: §5.2.1 (transmit operation).
- Y. Wang, K. I. Pedersen, T. B. Sørensen, P. E. Mogensen, "Carrier load balancing and packet scheduling for
  multi-carrier systems," IEEE Trans. Wireless Commun., vol. 9, no. 5, pp. 1780–1789, May 2010 (cross-CC PF with
  the aggregated average throughput; equation number to be confirmed).
