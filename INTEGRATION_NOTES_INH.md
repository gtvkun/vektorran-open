# Integration notes — InH full calibration with the TR 38.900 V14.0.0 InH-Office column

## CHANGELOG lines (EN)

- Calibration: `table_version: "2016"` of `shadowing/lsp_coupled` and `fading/stochastic_38901`
  now also carries the InH-Office column of 3GPP TR 38.900 V14.0.0 (2016-06) (LSP statistics,
  frequency-dependent K-factor, ZSD, cross-correlations, cluster count/r_τ/XPR/cluster ASD/ASA/ZSA,
  ZSA/ZSD correlation distance 3 m). The printed V14.0.0 InH LOS cross-correlation matrix is not
  positive definite; the Cholesky factor uses the nearest positive-definite correlation matrix.
  The default `"v17"` is unchanged (goldens unchanged).
- `lsp_tables`: `lognormal_params` and `zsd_params` take an optional `version`; new
  `k_factor_db(scenario, fc_ghz, version)` and `nearest_correlation`; `lsp.lsp_dcor_m` takes an
  optional `version`.
- Validation: the InH §7.8.2 angle-spread misses are explained by the 2016 parameter set. With
  `--variant 2016_sf_indep` InH coupling gain, SIR, DS, ASD, ASA and ZSD pass C-3 at
  6/30/70 GHz (60 GHz: DS/ZSD miss KS only); ZSA stays ≈ 0.05 dex low (percentiles within
  tolerance, KS 0.13–0.26); σ2 and σ1/σ2 of config 2 miss KS. `docs/validation.md` §2.1 item 7.
- Tests: InH 2016 table values, LOS-matrix regularization, v17 InH unchanged (fast); slow
  `test_full_calibration_inh_2016_variant_spreads`.

## CHANGELOG (PT)

- Calibração: `table_version: "2016"` de `shadowing/lsp_coupled` e `fading/stochastic_38901` agora
  também traz a coluna InH-Office da 3GPP TR 38.900 V14.0.0 (2016-06). A matriz LOS impressa não é
  positiva definida; usa-se a matriz de correlação positiva definida mais próxima. O padrão
  `"v17"` não muda (goldens inalterados).
- Validação: com `--variant 2016_sf_indep` passam ganho de acoplamento, SIR, DS, ASD, ASA e ZSD de
  InH a 6/30/70 GHz; o ZSA fica ≈ 0,05 dex abaixo (KS 0,13–0,26).

## Results (C-3; config 1 20 drops, config 2 10 drops, seed 1)

| campaign | V17 (before) | `2016_sf_indep` | `2016` |
|---|---|---|---|
| inh:6:1 | SIR, DS, ASD, ASA, ZSD, ZSA ✗ | ZSA KS 0.135 ✗, rest ✓ | DS KS, ZSA 1.02 ✗ |
| inh:30:1 | CG, SIR, ASD, ASA, ZSD, ZSA ✗ | ZSA KS 0.171 ✗, rest ✓ | DS KS, ZSA KS ✗ |
| inh:60:1 | SIR, DS, ASD, ASA, ZSD, ZSA ✗ | DS/ZSD KS 0.067/0.074, ZSA KS 0.256 ✗ | ASD/ASA/ZSD KS, ZSA 1.06 ✗ |
| inh:70:1 | SIR, ASD, ASA, ZSD, ZSA ✗ | ZSA KS 0.180 ✗, rest ✓ | DS KS, ZSA KS ✗ |
| inh:*:2 | SIR, σ1 ✗; σ2, σ1/σ2 KS ✗ | CG, SIR ✓; σ1 ✓ 30–70 GHz; σ2, σ1/σ2 KS ✗ | CG, SIR ✓; σ1 ✓ 60/70; σ2, σ1/σ2 KS ✗ |

Hypothesis (2016 reference used the TR 38.900 V14.0.0 InH parameter set): **confirmed** for
DS/ASD/ASA/ZSD; ZSA offset (≈ −0.05 dex) and config-2 σ2 KS remain open.

## Not done here

- CHANGELOG.md, mkdocs.yml, INTERFACE_VERSION untouched (as instructed).
- The private extraction (CSV) lives outside the repository.
