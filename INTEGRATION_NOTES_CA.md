# Integration notes — WP-CA (carrier aggregation)

Notes for the maintainer who merges this branch. `CHANGELOG.md`, `mkdocs.yml` and `INTERFACE_VERSION` were
**not** edited; the lines to add are below.

## CHANGELOG (Keep a Changelog, section `[Unreleased]`)

```markdown
### Added
- Carrier aggregation (downlink): optional scenario section `carriers:` with up to 15 secondary component
  carriers (frequency, bandwidth / `n_rb`, BS power, UE noise figure and per-CC fading, CSI, link adaptation,
  link abstraction, HARQ and scheduler), UE capability (`max_ccs_per_ue`, `capable_fraction`), static SCell
  activation and the BS power assumption `carriers.power_split: per_cc | shared`. Validation rejects overlapping
  channels, duplicate CC names, `n_rb` above TS 38.101-1/-2 Table 5.3.2-1 and out-of-range powers. Each SCell has its own pathloss at the CC frequency, fading, CSI, OLLA, HARQ entity, scheduler and
  TB pipeline; all CCs share one traffic buffer per UE (`docs/specs/carrier_aggregation.md`).
- Cross-CC scheduling policies `carriers.policy: independent | cross_cc_pf` (PF on the throughput aggregated over
  all CCs, Wang et al., IEEE TWC 2010) and the context field `SlotContext.ca` (`CaInfo`).
- Aggregated slot report with per-CC fields (`ue.cc_served_bits`, `ue.cc_n_rb`, `ue.cc_tbs_bits`,
  `ue.cc_sinr_eff_db`, `cell.cc_rb_used`, `cell.cc_served_bits`, `extra["cc_reports"]`) and a `cc` dimension in
  the results dataset (coordinates `cc_fc_ghz`, `cc_bandwidth_mhz`, `cc_n_rb`, `ue_n_cc`).
- Metric `carrier_aggregation` (alias `ca`): per-CC and aggregated throughput, RB utilization and
  first-transmission BLER.
- Parquet export of the per-CC variables (`ue_cc.parquet`, `cell_cc.parquet`).

### Changed
- The `bler` metric, the `bler` reward and the RL episode statistics count the transport blocks of every
  component carrier (`report.extra["cc_reports"]`); single-carrier results are unchanged.
- Catalog scenario `3gpp_uma_ca` (UMa, PCell n78 3.5 GHz + SCell n41 2.6 GHz, 20 MHz each).
- `Simulator.ca` (`vektorran.ca.path.CarrierAggregationPath`): `contexts()`, `set_allocation(k, alloc)`,
  `clear_allocation(k)`, `configured`, `infos()`.
```

## mkdocs navigation

Spec page (section `Specs`, alphabetical, after `calibration`):

```yaml
      - carrier_aggregation: specs/carrier_aggregation.md
```

`nav_translations` (PT): none needed for the spec entry (the other spec entries keep their file names). If a
title is preferred: `carrier_aggregation: agregação de portadoras`.

Catalog section: `python scripts/gen_cards.py` regenerates the block between `# BEGIN catalog` / `# END catalog`
and adds, under `Components > metric` (after `bler`):

```yaml
              - carrier_aggregation: catalog/metric__carrier_aggregation.md
```

and under `Scenarios` (after `3gpp_uma`):

```yaml
          - 3gpp_uma_ca: catalog/scenario__3gpp_uma_ca.md
```

(In this branch the script was run with `--mkdocs <copy>` so that `mkdocs.yml` stays untouched; run it once on
the real file after the merge. `_builtin_index.py` is regenerated and committed.)

## Interface version

A bump to **v1.9 (additive)** is recommended:

- `SlotContext` gains the optional field `ca: CaInfo | None = None` and `vektorran.core.interfaces` exports the new
  frozen dataclass `CaInfo` (`cc, n_cc, configured, policy, avg_tput_cc_bps, avg_tput_agg_bps, granted_bits,
  fc_hz`);
- `ScenarioConfig.carriers` (`CarrierAggregationConfig`) is a new optional section;
- `CarrierAggregationConfig.power_split`; `vektorran.core.config.tabulated_n_rb`;
- with CA, `SlotReport` carries new per-CC keys and its additive fields are aggregated over the CCs
  (`docs/specs/carrier_aggregation.md` §6); the results dataset can have a third dimension `cc`.

Nothing changes for components or scenarios without `carriers:` (bit-exact; golden KPIs pass without update), so
no component needs to change. Suggested `docs/INTERFACES.md` entry "Changes in v1.9": the bullets above plus a
`SlotContext` row for `ca`. Tests that pin the version (`tests/test_interfaces_v1.py`,
`tests/test_allocation_contract.py`, `assert INTERFACE_VERSION == "1.8"`) must be updated together with the bump.

## New scenarios

- `3gpp_uma_ca` (catalog). A short run is in `tests/test_carrier_aggregation.py`.
- Not provided: `hetnet_dc` (dual connectivity is design only, spec §9).

## Known limitations

- Downlink and SISO only (`link: ul | both`, the MIMO path and `ris:` are rejected with CA).
- One numerology for all CCs (mixed μ needs a multi-rate slot loop; rejected at validation).
- Static SCell activation; no activation/deactivation MAC CE or timers.
- Co-located CCs only (same sites, sectors, antenna pattern, serving cell); SCells follow the PCell handover.
- Independent fading per CC (good for inter-band CA; contiguous intra-band CCs would be correlated). LOS state
  and shadowing are reused from the PCell (fully correlated across frequencies).
- SCells are scheduled after the PCell, in list order; no PDCCH capacity model, no cross-carrier scheduling.
- The transport-block fields of the aggregated report are those of the lowest-index scheduled CC; per-CC BLER is
  in the `carrier_aggregation` metric; per-TB statistics (`bler` metric/reward, RL stats) read the per-CC reports
  and `extra["harq_events"]` concatenates all CCs.
- `power_split: per_cc` (default) gives every CC the full cell power; `shared` splits one budget by bandwidth.
- `max_ccs_per_ue < K` warns: the unused SCells are still simulated.
- The random pathloss parts (UMa h_E, O2I) are shared across CCs for the TR 38.901 models (seed drawn once);
  models that draw per call would draw per CC.
- RL: the agent acts on the PCell; no per-CC actions yet (SCells use their configured schedulers;
  `sim.ca.set_allocation` is the hook for custom code).
- Dual connectivity (TS 37.340): documented design only, not implemented.
- To be confirmed in the spec: exact clause numbers of TS 38.300 (CA, Layer 2), TS 38.306 §4.2.7, TR 38.901 §7.6.5,
  the 16-serving-cell limit, whether CA_n41-n78 is listed in TS 38.101-3, and the equation number in Wang et al.

---

PT-BR (resumo): notas de integração do WP-CA. Adicionar as linhas de CHANGELOG e de navegação acima; recomenda-se
subir as interfaces para v1.9 (aditiva: `SlotContext.ca`/`CaInfo`, seção `carriers:`, campos por CC do report);
cenários sem `carriers:` são idênticos bit a bit. Novo cenário `3gpp_uma_ca`; DC só como projeto (spec §9).
Limitações listadas acima.
