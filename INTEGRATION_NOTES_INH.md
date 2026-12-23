# Integration notes — InH full calibration with the TR 38.900 V14.0.0 InH-Office column

## CHANGELOG lines (EN)

- Calibration: `table_version: "2016"` of `shadowing/lsp_coupled` and `fading/stochastic_38901`
  now also carries the InH-Office column of 3GPP TR 38.900 V14.0.0 (2016-06) (LSP statistics,
  frequency-dependent K-factor, ZSD, cross-correlations, cluster count/r_τ/XPR/cluster ASD/ASA/ZSA,
  ZSA/ZSD correlation distance 3 m). All shipped cross-correlation matrices are positive definite
  (tested). The default `"v17"` is unchanged (goldens unchanged).
- `lsp_tables`: `lognormal_params` and `zsd_params` take an optional `version`; new
  `k_factor_db(scenario, fc_ghz, version)`; `lsp.lsp_dcor_m` takes an optional `version`.
- Validation: the InH §7.8.2 DS/ASD/ASA/ZSD misses are explained by the 2016 parameter set. With
  `--variant 2016_sf_indep` InH coupling gain, SIR, DS, ASD and ASA pass C-3 at 6/30/70 GHz and
  ZSD at 6/30 GHz (KS-only misses: DS 60 GHz, ZSD 60/70 GHz); ZSA stays 0.04–0.07 dex low
  (percentiles within tolerance, KS 0.14–0.25); σ2 and σ1/σ2 of config 2 miss KS.
  `docs/validation.md` §2.1 item 7.
- Tests: InH 2016 table values and signs, PD + DS–SF sign for every shipped matrix, unknown
  versions rejected, `stochastic_38901` InH 2016 plumbing (N = 8/10 in C_φ/C_θ, 3 m ZSA/ZSD
  correlation distance), v17 InH unchanged (fast); slow
  `test_full_calibration_inh_2016_variant_spreads`.

## CHANGELOG (PT)

- Calibração: `table_version: "2016"` de `shadowing/lsp_coupled` e `fading/stochastic_38901` agora
  também traz a coluna InH-Office da 3GPP TR 38.900 V14.0.0 (2016-06); todas as matrizes de
  correlação fornecidas são positivas definidas (testado). O padrão `"v17"` não muda (goldens
  inalterados).
- Validação: com `--variant 2016_sf_indep` passam ganho de acoplamento, SIR, DS, ASD e ASA de InH
  a 6/30/70 GHz e ZSD a 6/30 GHz; o ZSA fica 0,04–0,07 dex abaixo (KS 0,14–0,25).

## Results (C-3; config 1 20 drops, config 2 10 drops, seed 1, fresh cache)

| campaign | V17 (before) | `2016_sf_indep` | `2016` (coupled SF) |
|---|---|---|---|
| inh:6:1 | SIR, DS, ASD, ASA, ZSD, ZSA ✗ | ZSA KS 0.139 ✗, rest ✓ | SIR 1.13, DS/ASD/ASA KS, ZSA 1.08 ✗ |
| inh:30:1 | CG, SIR, ASD, ASA, ZSD, ZSA ✗ | ZSA KS 0.166 ✗, rest ✓ | SIR 1.11, DS/ASD/ASA KS, ZSA KS ✗ |
| inh:60:1 | SIR, DS, ASD, ASA, ZSD, ZSA ✗ | DS KS 0.056, ZSD KS 0.081, ZSA KS 0.252 ✗ | DS 2.08, ASD/ASA/ZSD KS, ZSA 1.07 ✗ |
| inh:70:1 | SIR, ASD, ASA, ZSD, ZSA ✗ | ZSD KS 0.059, ZSA KS 0.171 ✗ | DS/ASD/ASA KS, ZSA KS ✗ |
| inh:*:2 | SIR, σ1 ✗; σ2, σ1/σ2 KS ✗ | CG, SIR ✓; σ1 ✓ 30–70 GHz; σ2, σ1/σ2 KS ✗ (60 GHz 1.02/1.01) | CG ✓; SIR ✗ 6/30 (70 KS); σ1, σ2, σ1/σ2 ✗ |

Hypothesis (2016 reference used the TR 38.900 V14.0.0 InH parameter set): confirmed for
DS/ASD/ASA/ZSD with an independent coupling-gain SF; ZSA offset (0.04–0.07 dex low), ZSD KS at
60/70 GHz and config-2 σ2/σ1σ2 KS remain open.

Correction history: a first version of this work had lost five en-dash minus signs of the
InH SF cross-correlations (positive ASA/ASD/DS–SF), which made the LOS matrix non-PD and needed a
regularization; signs restored from the document's piece table, regularization removed, all 16
InH campaigns re-run with a fresh cache.

## Not done here

- CHANGELOG.md, mkdocs.yml, INTERFACE_VERSION untouched (as instructed).
- The private extraction (CSV) lives outside the repository.
