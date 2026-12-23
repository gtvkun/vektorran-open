# Integration notes — WP-STD (open standards items)

## CHANGELOG lines (EN, for the maintainer to paste)

- Link abstraction: the analytic implementation gap Δ = 1 dB is validated against NR LDPC reference
  points simulated with Sionna 2.2.1 (28 cases, 12 modcods of MCS tables 1–3, 1/4/16 PRB): fitted
  Δ 0.72–1.22 dB (mean 0.96), SNR error at BLER 10 % within ±0.28 dB. New
  `scripts/gen_reference_bler_sionna.py`, `validation/link_abstraction_check.py`, reference data in
  `validation/results/link_abstraction_sionna/`, spec §6.5. No default change.
- New helper `vektorran.phy.abstraction.analytic.snr_at_bler`.
- `pathloss` (TR 38.901 kinds): `o2i_sigma_from_lsp` now defaults to `true`, so `sigma_sf_db` reports
  the Tab. 7.5-6 O2I σ_SF (7 dB UMa/UMi, 8 dB RMa; InH excluded) like the shadowing kinds already
  draw it. The engine does not call this helper: simulation results are unchanged.
- Schedulers: sensitivity studies for the SUS ε (`validation/sus_epsilon_study.py`) and the NOMA FTPA
  α_F (`validation/noma_ftpa_study.py`); defaults 0.4 / 0.4 kept and documented as tunable; the
  schedulers spec now says ε = 0.4 like the code (it said 0.3).
- Standards check: 83 items, 58 confirmed, 23 corrected, 2 open (O-RAN loop timing document).

## Item-by-item outcome

| # (standards_check) | item | outcome |
|---|---|---|
| 31 | analytic gap 1 dB | **confirmed**: fitted Δ mean 0.96 dB, ±0.28 dB error at BLER 10 %, ±0.30 dB at 1 % |
| 33 | BLER-table cost | **confirmed (measured)**: 8.2–11.3 µs per coded bit on CPU (median 8.9, 4 threads, idle machine, `timing.csv`); full §6.1 curveset ≈ 6.7·10⁴ CPU-h (1.4·10⁴ with `cb_approx`), reduced grid ≈ 520 CPU-h (110) → needs GPU. Figures printed by `validation/link_abstraction_check.py` (`--cost-preset`) and tested |
| 34 | Δ(modcod) offsets | **confirmed (not needed)**: per-Qm Δ 0.98/0.94/0.92/0.98 dB; a Δ(Qm) table improves the max error only 0.26 → 0.23 dB |
| 35 | short-block slope | **corrected**: the analytic curve is steeper (not shallower) than real LDPC, width ratio 1.03–1.70 (mean 1.20); ≤ 0.3 dB at BLER 1 % (probit extrapolation in 18/28 cases; bootstrap CIs in the fit CSV) |
| 44 | O2I σ_SF in large-scale mode | **corrected (decision)**: Tab. 7.5-6 O2I value in every mode (TR 38.901 V17.0.0 §7.4.3.1, Tab. 7.4.1-1, 7.4.3-3, 7.5-6); helper default changed |
| 67 | SUS ε | **corrected (tunable)**: 0.4 kept (spec aligned from 0.3); on 4T2R Type I PMI no ε beats SU, 0.4 keeps the 5th percentile within 1 % of SU (−2.35 % cell); seed spread reported |
| 68 | NOMA FTPA α_F | **confirmed (tunable)**: 0.4 = middle of 0.3–0.5, the only range where both pair sum rate (+18 %) and weak UE (+12 %) gain over OMA. PF-NOMA is not implemented, so it is a link-budget study |
| 39, 51 | O-RAN loop timing | **open**: the O-RAN WG1 documents need a licence acceptance; not downloaded |

Limits of the reference: code rates < 1/5 (MCS table 3 QPSK 30…193/1024 and MCS table 1
indices 0–2, R = 120/157/193) are not covered — the Sionna 2.2.1 LDPC encoder rejects them; the
lowest validated rate is 251/1024. The analytic k ignores the CB CRCs of the two multi-CB cases
(≈ 0.02 dB). Sizes ≥ 32 PRB are not simulated (cost).
The literature value of α_F used by the original FTPA papers could not be verified from an
open source; the docs say so.

## Review fixes (critic round 1)

- M1: `timing.csv` re-measured on the idle machine; cost figures now come from
  `link_abstraction_check.py --cost-preset spec reduced` and are tested.
- m1: BLER-1 % figures labelled as probit extrapolation; bootstrap 95 % CIs of Δ and SNR@1 % in
  `link_abstraction_fit.csv`; Wilson CIs per point in `bler_points_ci.csv`.
- m2/m4/m6/NITs: width range, lowest validated rate, SUS seed spread, wording, CB CRC note, bilingual
  docstrings, `lineterminator`, NOMA OMA-baseline caveat, `meta.json` shard layout + `case_structure`
  (base graph, number/size of CBs read from the Sionna encoder; BLER points not re-simulated).
- m3: `_Link` asserts k = TBS and n = N_RE·Qm (all 28 cases pass).
- m5: `snr_at_bler` raises if the interval does not bracket the target.
- m8: σ_P note in the `sigma_sf_db` docstring and pathloss spec; the `tr36873` σ_SF branch of the
  helper now applies to UMa/UMi only (previously InH/RMa too) — helper only, no golden impact.

## Default changes and golden impact

- Only `o2i_sigma_from_lsp` (pathloss kinds, helper `sigma_sf_db`). The engine and the shadowing
  kinds do not use it → **no golden changes expected**; `scripts/update_golden.py` was not run.
- No change to `implementation_gap_db`, the `analytic-v1` curveset, `mu_sus.epsilon`.

## Dependencies

- None added to the package. Sionna is only an optional tool for the reference script:
  `pip install "sionna-no-rt==2.2.1"` (PyTorch backend, CPU is enough). The existing `[bler]` extra
  (`sionna>=0.18`) is unchanged; note that `scripts/gen_curves_sionna.py` would hit the same
  R < 1/5 limit with Sionna 2.x.

## Files

New: `scripts/gen_reference_bler_sionna.py`, `validation/link_abstraction_check.py`,
`validation/sus_epsilon_study.py`, `validation/noma_ftpa_study.py`,
`validation/results/{link_abstraction_sionna,sus_epsilon,noma_ftpa}/`, `tests/test_standards_studies.py`.
Changed: `src/vektorran/phy/abstraction/analytic.py`, `src/vektorran/channel/pathloss/tr38901.py`,
`scripts/gen_curves_analytic.py`, `tests/test_pathloss_los_38901.py`, `docs/standards_check(.pt).md`,
`docs/faq(.pt).md`, `docs/specs/{link_abstraction,pathloss_los,schedulers}(.pt).md`.

Note for gates: the installed `vektorran` points to the main checkout; run tests from this worktree
with `PYTHONPATH=src`.
