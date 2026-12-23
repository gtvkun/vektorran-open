# Release notes

This page summarizes each release. The complete list of changes is in the
[CHANGELOG](https://github.com/gtvkun/vektorran-open/blob/main/CHANGELOG.md), and the packages
are on the [GitHub releases](https://github.com/gtvkun/vektorran-open/releases) page.

!!! warning "Work in progress"
    VektorRAN is pre-alpha. Until 1.0, APIs, defaults and results can change between minor
    versions. Check the [FAQ](faq.md) (items still to be confirmed against the standards) and
    the [validation report](validation.md) before you rely on a number.

## 0.1.0 — 2026-12-23

First public release.

### What is in it

| area | highlights | read more |
|---|---|---|
| Channel | TR 38.901 UMa / UMi / RMa / InH deployments and ITU-R M.2412 presets, LOS, pathloss, O2I, correlated shadowing and coupled LSPs, TDL / CDL-A..E and the full §7.5 cluster channel | [Specs](specs/pathloss_los.md), [Fading](specs/fading.md) |
| PHY | TS 38.214 CQI / MCS / TBS, MIESM / EESM link abstraction, delayed CSI, OLLA, NR HARQ | [Link abstraction](specs/link_abstraction.md), [CSI, HARQ, LA](specs/csi_harq_la.md) |
| MAC | 15 schedulers, from RR and PF to QoS rules, MU-MIMO SUS, per-slot MILP and the DRL-facing `score` / `weighted` | [Schedulers](specs/schedulers.md), [Tutorial 1](tutorials/01-compare-schedulers.md) |
| MIMO | SU-MIMO with the Type I codebook (RI / PMI / CQI), MU-MIMO, linear receivers and precoders | [Tutorial 5](tutorials/05-mimo.md) |
| Uplink and TDD | PUSCH power control, UL SINR, SRS CSI, BSR / SR, UL HARQ, FDD and TDD patterns | [Uplink](specs/uplink.md), [Tutorial 11](tutorials/11-uplink.md) |
| CSI prediction | `csi_predictor` kind (last value, linear, AR, Wiener, Kalman, GRU) and `csi/predictive` | [CSI prediction](specs/csi_prediction.md), [Tutorial 12](tutorials/12-csi-prediction.md) |
| DRL toolkit | Gymnasium / PettingZoo environments, observations / actions / rewards, `vektor new drl-scheduler`, benchmark v2 with baselines and paired CIs, ONNX export | [Tutorial 8](tutorials/08-rl.md), [Tutorial 10](tutorials/10-drl-from-scratch.md), [DRL benchmark](benchmark_drl.md) |
| LLM clients | MCP server with workspace, budgets and subprocess sandbox | [MCP server](mcp.md), [Tutorial 9](tutorials/09-llm-mcp.md) |
| 6G: RIS | reconfigurable intelligent surfaces: far-field cascaded path, phase control (random, aligned, codebook, agent-controlled), RL action | [RIS](specs/ris.md), [Tutorial 13](tutorials/13-ris.md) |
| 6G: NTN | LEO / GEO satellite beams, TR 38.811 channel, K_offset HARQ, calibrated against TR 38.821 Table 6.1.1.2-1 | [NTN](specs/ntn.md), [Tutorial 14](tutorials/14-ntn.md) |
| LLM design loops | `vektor llm evolve-scheduler` (FunSearch-style) and `design-reward` (Eureka-style), sandboxed | [LLM design](specs/llm_design.md), [Tutorial 15](tutorials/15-llm-design.md) |
| GUI | Panel interface: scenario editor, live run, comparisons | [Getting started](getting-started.md) |
| Calibration and validation | TR 38.901 §7.8.1 (9 of 9 campaigns pass) and §7.8.2 against 3GPP R1-165975 | [Calibration reference](calibration_reference.md), [Validation](validation.md) |

### Fixed before the release

A pre-release review fixed the allocation contract (`modcod` and TBS checks for external and
DRL allocations), the uplink FDD fading and the TDD timing of HARQ and CSI, the handling of held
RL actions, the MCP sandbox, and the packaging (the default GRU model now ships in the wheel).
The details are in the CHANGELOG.

### Known issues

* TR 38.901 §7.8.2: DS / ASA / ZSA do not pass with the default parameters (explained in
  [Validation §2.1](validation.md#21-investigation-of-the-dsasazsa-failures)); system-level
  the optional 2016 tables with independent shadow fading pass every metric except UMi ZSA (marginal).
* The sandboxed evaluation of the LLM design loops is not yet working on macOS.
* Several values are still marked *to be confirmed* against the standards ([FAQ](faq.md)).

### Install

```bash
pip install "vektorran @ git+https://github.com/gtvkun/vektorran-open@v0.1.0"
```

After the package is on PyPI: `pip install vektorran` (extras: `pip install "vektorran[rl,gui]"`).

### Cite

Use the metadata of
[CITATION.cff](https://github.com/gtvkun/vektorran-open/blob/main/CITATION.cff); the Zenodo DOI
of this release will be added here when it exists.
