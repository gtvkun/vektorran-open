# Standards check (CONFERIR items)

The specs in `docs/specs/` marked with **CONFERIR** every value that was written without the
exact standard at hand, or that was an engineering choice. This page lists every such item,
the result of checking it against public primary sources, and whether code must change.

Status: **confirmed** (value correct), **corrected** (value or reference changed in the spec),
**open** (no public primary source settles it; the value stays a documented parameter).

Summary: 83 items: 58 confirmed, 23 corrected, 2 open (the O-RAN loop timing document, items 39 and 51). The code changes marked **yes** are applied
(see the code change list below).

Sources used (all public): 3GPP TS 38.211 V17.4.0, TS 38.214 V17.5.0, TS 38.101-1/-2 V17.7.0,
TS 38.331 V17.3.0, TS 38.133 V17.7.0, TS 38.321/38.322/38.323 (Rel-17), TS 36.101 V17.8.0,
TS 23.501 V17.7.0 and V19.5.0, TR 38.901 V17.0.0, TR 36.873 V12.7.0, TR 36.814 V9.0.0,
TR 36.839 V11.1.0, TR 36.872 V12.1.0, TR 36.889 V13.0.0, TR 38.838 V17.0.0, TR 37.910 V16.1.0,
TS 28.312 V18.6.0; 3GPP TDocs R1-165974, R1-165975 (RAN1#85) and R1-1700990 (NR AH#1);
ITU-R M.2412-0, M.2410-0, M.2135-1; IEEE 802.16m-08/004r5 (EMD); NGMN Radio Access
Performance Evaluation Methodology v1.0 (2008); the cited journal papers. Items 31, 33–35 also use reference
points simulated by the project with the open-source Sionna 2.2.1 library (Hoydis et al., arXiv:2203.11854,
Apache-2.0) as an external tool; items 67–68 use the project's own sensitivity studies in `validation/`.

| # | Spec | Item | Status | Value | Source | Code change |
|---|---|---|---|---|---|---|
| 1 | antenna | Type I codebook Tab. 5.2.2.2.1-1/-2/-3 (i13 → k1, k2) | confirmed | as in spec | TS 38.214 V17.5.0 §5.2.2.2.1 | no |
| 2 | antenna | modulo N1O1 on l′ | corrected (rationale) | the TS does not limit i11; the modulo is exact because v_{l,m} has period N1O1 | TS 38.214 V17.5.0 §5.2.2.2.1, eq. for v_{l,m} | no |
| 3 | calibration | R1-165974/-165975/-1700990 titles and meeting | corrected | RAN1#85 (not #86); R1-1700990 at NR AH#1 (Jan 2017) | the TDocs; TR 38.901 §7.8 | no |
| 4 | calibration | reference curves must be digitized | corrected | CDFs come as attached `.xlsx` | same TDocs | no |
| 5 | calibration | number of drops | confirmed (not specified) | each company chose its own; project decision | R1-165974/-165975, TR 38.901 §7.8 | no |
| 6 | calibration | acceptance criterion | confirmed (not specified) | 3GPP has no numeric criterion; project decision | R1-165974/-165975 | no |
| 7 | calibration | UT orientation Ω_α ~ U[0, 360°], β = 90°, γ = 0 | confirmed | apply literally with §7.1.3 rotation | TR 38.901 V17.0.0 Tab. 7.8-2 | no |
| 8 | calibration | IMT-2020 spectral efficiency minima | confirmed | peak/avg/5th pct as in spec | ITU-R M.2410-0 Tab. 1, 2 | no |
| 9 | calibration | M.2412-0 / M.2410-0 references | confirmed | 10/2017 and 11/2017 | ITU-R | no |
| 10 | calibration | TR 37.910 version | confirmed | V16.1.0 (2020-11) | 3GPP | no |
| 11 | csi_harq_la | CSI measurement-to-use delay | corrected | 4·2^μ slots (4 ms), not 4 slots | TS 38.214 V17.5.0 §5.2.2.5 (n_CSI_ref), §5.4 Tab. 5.4-1/-2 | **yes** |
| 12 | csi_harq_la | subband size table | confirmed | 24–72: 4/8; 73–144: 8/16; 145–275: 16/32 | TS 38.214 V17.5.0 Tab. 5.2.1.4-2 | no |
| 13 | csi_harq_la | differential CQI offset table | confirmed | 0→0, 1→1, 2→≥2, 3→≤−1 | TS 38.214 V17.5.0 Tab. 5.2.2.1-1 | no |
| 14 | csi_harq_la | K1 = 2 slots vs N1 | confirmed | N1 (cap. 1) < 2 slots for μ = 0..3 | TS 38.214 V17.5.0 Tab. 5.3-1 | no |
| 15 | csi_harq_la | MCS rules for retransmission | confirmed | 0.95 skip rule is for initial transmissions only; retx rule is modelling | TS 38.214 V17.5.0 §5.1.3.1 | no |
| 16 | deployment | 10 UEs per TRxP | confirmed | all test environments (mMTC/URLLC: SINR CDF only) | ITU-R M.2412-0 Tab. 5a–5e | no |
| 17 | deployment | UE height h = 3(n_fl − 1) + 1.5 | confirmed | as in spec | TR 36.873 V12.7.0 Tab. 6-1 | no |
| 18 | deployment | N_fl ~ U{4..8} | confirmed | as in spec | TR 36.873 V12.7.0 Tab. 6-1 | no |
| 19 | deployment | RMa UE speed | confirmed | TR 38.901 silent; M.2412: 3 km/h indoor, 120 km/h in car | M.2412-0 Tab. 5c | no |
| 20 | deployment | InH UE height 1.5 m in M.2412 | confirmed | 1.5 m (TR 38.901: 1 m) | M.2412-0 Tab. 5a | no |
| 21 | deployment | M.2412 table numbering | corrected | Tab. 5a–5e (text says 8-2..8-4) | M.2412-0 §8.4 | **yes** (references) |
| 22 | deployment | Dense Urban high-loss O2I share | corrected | 20 % high loss, 80 % low loss | M.2412-0 Tab. 5b | **yes** |
| 23 | deployment | UMa-URLLC indoor share and speeds | corrected | 80 % outdoor / 20 % indoor; 30 km/h outdoor, 3 km/h indoor | M.2412-0 Tab. 5e | no preset in code |
| 24 | deployment | UMa-mMTC UEs per TRxP | corrected | 10 (for SINR CDF) | M.2412-0 Tab. 5d | no preset in code |
| 25 | fading | RMa ZOD offset units | confirmed | arctan in rad converted to degrees | TR 38.901 V17.0.0 Tab. 7.5-9, eq. 7.5-19 | no |
| 26 | fading | N used in C_φ | confirmed | N from the parameter table (before pruning) | TR 38.901 V17.0.0 §7.5 step 6 | no |
| 27 | fading | dual-polarized correlation matrices | corrected | co-pol α^{((i−j)/(N−1))²}; R = P(R_BS ⊗ Γ ⊗ R_UE)Pᵀ with γ | TS 36.101 V17.8.0 Annex B.2.3, B.2.3A | docstring only |
| 28 | link_abstraction | UE noise figure per scenario | corrected | 9 dB (38.901 calibration); IMT-2020: 7 dB (≤ 6 GHz), 10 dB (30/70 GHz) | TR 38.901 Tab. 7.8-1; M.2412-0 Tab. 5 | presets only |
| 29 | link_abstraction | Gray labelling of NR QAM | confirmed | Gray per axis | TS 38.211 V17.4.0 §5.1.3–5.1.5 | no |
| 30 | link_abstraction | J(·) and 16/64QAM MI coefficients | corrected | EMD eq. (52) and Tab. 29 values | IEEE 802.16m-08/004r5 §4.3.2 | no (not in code) |
| 31 | link_abstraction | analytic implementation gap 1 dB | confirmed | fitted Δ 0.72–1.22 dB (mean 0.96) over 28 NR LDPC cases, R ≥ 251/1024 (lower rates not validated); SNR@BLER 10 % error with 1 dB within ±0.28 dB | Sionna 2.2.1 reference points, `validation/link_abstraction_check.py`; [link_abstraction §6.5](specs/link_abstraction.md) | no (marker removed) |
| 32 | link_abstraction | Sionna TBEncoder API | confirmed | `sionna.phy.nr.TBEncoder` (1.x), `sionna.nr` (0.x) | Sionna docs | no (the script supports both; remove its CONFERIR line) |
| 33 | link_abstraction | BLER table generation cost | confirmed (measured) | 8.2–11.3 µs per coded bit on CPU (median 8.9, 4 threads, idle); full §6.1 curveset ≈ 6.7·10⁴ CPU-h (≈ 1.4·10⁴ with `cb_approx`), reduced grid ≈ 520 CPU-h: needs a GPU | Sionna 2.2.1 reference points, `validation/link_abstraction_check.py`; [link_abstraction §6.5](specs/link_abstraction.md), `timing.csv` | no |
| 34 | link_abstraction | Δ(modcod) offsets | confirmed (not needed) | per-Qm Δ 0.98/0.94/0.92/0.98 dB; a Δ(Qm) table only moves the max error from 0.26 to 0.23 dB (scatter, not a trend) | Sionna 2.2.1 reference points, `validation/link_abstraction_check.py`; [link_abstraction §6.5](specs/link_abstraction.md) | no |
| 35 | link_abstraction | short-block slope | corrected | the analytic curve is *steeper*, not shallower: reference width SNR(10 %)−SNR(50 %) 1.03–1.70× the analytic one (mean 1.20) at 1, 4 and 16 PRB; ≤ 0.3 dB at BLER 1 % with Δ = 1 dB (probit extrapolation in 18 of 28 cases); no correction | Sionna 2.2.1 reference points, `validation/link_abstraction_check.py`; [link_abstraction §6.5](specs/link_abstraction.md) | spec only |
| 36 | link_abstraction | CSI reference resource details | confirmed | as in spec | TS 38.214 V17.5.0 §5.2.2.5 | no |
| 37 | llm_mcp | `FastMCP` API | confirmed | `mcp.server.fastmcp.FastMCP` | MCP Python SDK | no |
| 38 | llm_mcp | MCP protocol version | confirmed | 2025-06-18 or later (current 2026-07-28) | MCP specification | no |
| 39 | llm_mcp | O-RAN loop timing document | open | RT < 10 ms, near-RT 10 ms–1 s, non-RT > 1 s (secondary sources) | O-RAN.WG1 docs need licence acceptance; deliberately not downloaded (the project does not accept that licence on behalf of contributors) | — |
| 40 | llm_mcp | TS 28.312 title | confirmed | "Intent driven management services for mobile networks" | TS 28.312 V18.6.0 | no |
| 41 | mobility | Dense Urban speeds | confirmed | 3 km/h indoor, 30 km/h in car | M.2412-0 Tab. 5b | descriptions only |
| 42 | pathloss_los | PL1(d_BP) in P-15 | confirmed | as in spec | TR 38.901 V17.0.0 Tab. 7.4.1-1 | no |
| 43 | pathloss_los | soft LOS constants | confirmed | 1/2 + (1/π)·arctan(20·(G + F(d))/λ) | TR 38.901 V17.0.0 eq. 7.6-18 | no (remove marker) |
| 44 | pathloss_los | σ_SF of O2I in large-scale mode | corrected (decision) | Tab. 7.5-6 O2I value (UMa/UMi 7 dB, RMa 8 dB; not InH) in every mode: the only O2I σ_SF of the TR; §7.4.3.1 adds the O2I loss to one SF realization per link; Tab. 7.4.3-3 also replaces the outdoor σ for O2I. The shadowing kinds already drew this | TR 38.901 V17.0.0 §7.4.3.1, Tab. 7.4.1-1, 7.4.3-3, 7.5-6 | **yes** (`pathloss` helper default only; engine results unchanged) |
| 45 | phy_tables | μ = 5, 6 | confirmed | present | TS 38.211 V17.4.0 Tab. 4.2-1 | no |
| 46 | phy_tables | 35/45 MHz N_RB | confirmed | whole table matches | TS 38.101-1 V17.7.0 Tab. 5.3.2-1 | no |
| 47 | phy_tables | FR2 N_RB | confirmed | 60 kHz: 66/132/264; 120 kHz: 32/66/132/264 | TS 38.101-2 V17.7.0 Tab. 5.3.2-1 | no |
| 48 | phy_tables | RBG sizes | confirmed | as in spec | TS 38.214 V17.5.0 Tab. 5.1.2.2.1-1 | no |
| 49 | phy_tables | CQI/MCS table 4 (1024QAM) | confirmed (scope) | exists (Tab. 5.2.2.1-5, 5.1.3.1-4); excluded by scope | TS 38.214 V17.5.0 | no |
| 50 | rl | real-time inference budget | confirmed (design) | engineering choice, no normative value | — | no |
| 51 | rl | O-RAN WG documents | open | as item 39 | — | — |
| 52 | rl | library minimum versions | corrected | spec aligned to `pyproject.toml` (gymnasium ≥ 0.29, SB3 ≥ 2.2) | `pyproject.toml` | no |
| 53 | rl | Comşa et al. year | confirmed | IEEE TNSM 15(4):1661–1675, 2018 | doi:10.1109/TNSM.2018.2863563 | no |
| 54 | rrm | L1 sampling 40 ms | confirmed (engineering) | 5 samples per 200 ms period with SMTC 40 ms | TS 38.133 V17.7.0 §9.2.5 | no |
| 55 | rrm | L3 reference period 200 ms | confirmed | one L1 intra-frequency period (FR1, no DRX) | TS 38.331 V17.3.0 §5.5.3.2; TS 38.133 Tab. 9.2.5.2-1 | no |
| 56 | rrm | CIO range | confirmed | Q-OffsetRange, discrete −24..24 dB | TS 38.331 V17.3.0 | description only |
| 57 | rrm | report / preparation delays | corrected | report + prep = 50 ms (prep 30 → 40) | TR 36.839 V11.1.0 Tab. 5.2.4.1 | **yes** |
| 58 | rrm | HO interruption | corrected | formula confirmed; default 30 → 40 ms | TS 38.133 V17.7.0 §6.1.1.2.2; TR 36.839 Tab. 5.2.4.1 | **yes** |
| 59 | rrm | RLM Qout/Qin and windows | confirmed | BLER 10 %/2 %; −8/−6 dB; 200/100 ms | TS 38.133 Tab. 8.1.1-1, 8.1.2.2-1; TR 36.839 Tab. 5.2.1.3.1 | no |
| 60 | rrm | RLF timer defaults | confirmed | T310 1000 ms, N310 1, N311 1, T311 30 s | TS 38.331 V17.3.0 §9.2.3 | no |
| 61 | rrm | ping-pong window | confirmed | 1 s | TR 36.839 V11.1.0 §5.2.2 | no |
| 62 | schedulers | EXP/PF authorship and form | confirmed | Rhee, Holtzman, Kim, VTC 2003-Spring | doi:10.1109/VETECS.2003.1207583 | no |
| 63 | schedulers | EXP-rule constants | corrected | a_u = 6/τ_u (range 5/τ..10/τ), no 0.99 factor | Sadiq, Madan, Sampath 2009 §4.2.2; Piro et al. 2011 Tab. III | **yes** |
| 64 | schedulers | LOG-rule constants | corrected | a_u = 5/τ_u, c = 1.1, no 0.99 factor | same | **yes** |
| 65 | schedulers | NRT handling in EXP/PF | confirmed (deviation) | documented simplification | Rhee et al. 2003 | no |
| 66 | schedulers | FLS coefficients | corrected | c(0) = 0, c(n) = 1 − (n−1)/M, M = τ/T_f − 1 | Piro et al., IEEE TMM 13(5), 2011, eqs. (4)–(11) | optional |
| 67 | schedulers | SUS ε default | corrected (tunable) | no standardized value; 0.4 kept (spec said 0.3, aligned to the code); sensitivity study on 4T2R Type I: no ε beats SU, 0.4 keeps the 5th percentile within 1 % of SU (−2.35 % cell throughput) | Yoo & Goldsmith, JSAC 24(3), 2006; Wang, Samarasinghe, Evans, arXiv:1412.0883; `validation/sus_epsilon_study.py` | spec only |
| 68 | schedulers | NOMA FTPA α_F = 0.4 | confirmed (tunable) | no 3GPP value; 0.4 is the middle of the range 0.3–0.5 where both the pair sum rate (+18 %) and the weak UE (+12 %) gain over OMA | Saito et al. 2013; Benjebbour et al. 2013; `validation/noma_ftpa_study.py` | no (PF-NOMA not implemented) |
| 69 | schedulers | SCIP licence | confirmed | Apache-2.0 since 8.0.3 (2022-11-04) | scipopt.org | no |
| 70 | schedulers | cvxpy minimum version | corrected | ≥ 1.6 (native HiGHS) | CVXPY release notes | **yes** (pyproject) |
| 71 | shadowing | source of inter-site 0.5 | corrected | TR 36.814 (not M.2135-1); default 0 confirmed | TR 36.814 V9.0.0 Tab. A.2.1.1.2-3; TR 38.901 §7.5 step 4 | no |
| 72 | shadowing | spectral derivation | confirmed | analytic check | — | no |
| 73 | traffic_qos | PDCP/RLC/MAC header sizes | confirmed | as in spec | TS 38.323 §6.2.2, TS 38.322 §6.2.2, TS 38.321 §6.1.2 | no |
| 74 | traffic_qos | 5QI table | confirmed | matches; 5QI 75 reserved in Rel-17, restored (V2X/A2X) in V19.5.0 | TS 23.501 V19.5.0 Tab. 5.7.4-1 | no |
| 75 | traffic_qos | CN PDB | corrected | per 5QI: 1/2/5/10/20 ms (NOTEs 4–7, 13) | TS 23.501 Tab. 5.7.4-1 | optional |
| 76 | traffic_qos | FTP model 3 sections | confirmed | Annex A.1 | TR 36.872 V12.1.0; TR 36.889 V13.0.0 | no |
| 77 | traffic_qos | MB convention | confirmed | 10⁶ bytes | TR 36.814 V9.0.0 §A.2.1.3.4 | no |
| 78 | traffic_qos | VoIP model sections | confirmed | Annex 2 Tab. A2-1; §A.2.1.3.2 | M.2135-1; TR 36.814 | no |
| 79 | traffic_qos | VoIP 40 B packet | confirmed | 32 + 4 + 2 + 2 B | M.2135-1 Tab. A2-1 | no |
| 80 | traffic_qos | SID 15 B | confirmed | 5 B + header | M.2135-1 Tab. A2-1 | no |
| 81 | traffic_qos | VoIP capacity criterion | confirmed | ≥ 95 % users with 98th pct < 50 ms | TR 36.814 §A.2.1.3.2 | no |
| 82 | traffic_qos | NGMN video model | confirmed | NGMN Tab. 8; EMD Tab. 40 | NGMN v1.0; IEEE 802.16m EMD | no |
| 83 | traffic_qos | XR model values | confirmed | as in spec | TR 38.838 V17.0.0 §5.1, 5.3, 5.4, 7.2.2 | no |

## Code change list

All the changes below are **applied** in the code.

| File | Before | Now | Source |
|---|---|---|---|
| `src/vektorran/phy/csi_3gpp.py` (`delay_slots`) | default 4 slots ("CONFERIR") | default `None` → 4·2^μ slots (4 ms) from the numerology; an explicit `delay_slots` still wins | TS 38.214 V17.5.0 §5.2.2.5 |
| `catalog/3gpp_uma.yaml`, `catalog/3gpp_uma_mimo.yaml` | `delay_slots: 4` (2 ms at μ = 1) | removed: the 4 ms default applies (8 slots at μ = 1) | same |
| `catalog/bench/bench_fullbuffer_7.yaml` | inherited `delay_slots: 4` | pinned to `delay_slots: 4` so that DRL benchmark v1 (and its published results) stays unchanged | — |
| `src/vektorran/mac/rules/qos.py` (EXP rule) | `a = a_coeff / (0.99 τ)`, `a_coeff = 5.0` | `a = a_coeff / τ`, default 6.0 | Sadiq, Madan, Sampath 2009; Piro et al. 2011 |
| `src/vektorran/mac/rules/qos.py` (LOG rule) | `a = a_coeff / (0.99 τ)` | `a = a_coeff / τ` (default 5.0, c = 1.1 kept) | same |
| `src/vektorran/mac/rules/qos.py` docstrings, `docs/specs/schedulers.md` §3.2 hand case | 0.99 factor | removed; hand-case values recomputed | same |
| `src/vektorran/rrm/handover.py` | `prep_delay_ms = 30`, `interruption_ms = 30` | 40, 40 | TR 36.839 V11.1.0 Tab. 5.2.4.1 |
| `catalog/3gpp_uma_mobility.yaml` | 10/30/30 ms | 10/40/40 ms | same |
| `catalog/bench/bench_mobility.yaml` | inherited defaults | pinned to 30/30 ms (benchmark v1 unchanged) | — |
| `src/vektorran/deployment/tr38901.py` (`Imt2020DenseUrban`) | inherited `o2i_high_loss_ratio = 0.5` | 0.2 | M.2412-0 Tab. 5b |
| `src/vektorran/deployment/tr38901.py` references | "Table 8-2/8-4 (CONFERIR)" | "Table 5b" / "Table 5c" | M.2412-0 §8.4 |
| `src/vektorran/phy/mimo_path.py` | exponential correlation, no source | described as the exponential (Loyka) model, not TS 36.101 Annex B | item 27 |
| `pyproject.toml` (`optim`) | `cvxpy>=1.4` | `cvxpy>=1.6` | CVXPY release notes |
| `scripts/gen_curves_sionna.py` | "CONFERIR: the API names…" | marker removed | Sionna docs |
| `src/vektorran/channel/pathloss/tr38901.py` (`o2i_sigma_from_lsp`, helper `sigma_sf_db`) | default `false` (Tab. 7.4.1-1 for O2I UEs) | default `true` (Tab. 7.5-6 O2I σ, as the shadowing kinds draw it; InH excluded); the engine does not call the helper, results unchanged | item 44 |
| `src/vektorran/phy/abstraction/analytic.py`, `scripts/gen_curves_analytic.py` | "CONFERIR" on the 1 dB gap | validation reference; new helper `snr_at_bler` | items 31, 33–35 |
| CONFERIR markers of confirmed items (items 2, 11, 25, 29, 41, 43, 46–48, 50, 53–62) in `channel/los/consistent.py`, `channel/shadowing/lsp_tables.py`, `antenna/codebook.py`, `mobility/models.py`, `rrm/handover.py`, `rrm/l3.py`, `mac/rules/qos.py`, `mac/rules/external.py`, `rl/actions.py`, `rl/onnx_scheduler.py`, `phy/mi.py`, `phy/numerology.py` | CONFERIR | replaced by the source citation | this page |

Not applied (optional): the per-5QI CN PDB (item 75) needs the NOTE-to-5QI mapping of
TS 23.501 Tab. 5.7.4-1 as data and a new mode of `cn_delay_ms`; the scalar `cn_delay_ms`
(default 0) stays. The FLS coefficients (item 66) are unchanged.

Not affected by the EXP/LOG change: the full-buffer rows of `docs/benchmark_drl.md` (W = 0, so
a_u does not matter). The `bench_qos_mixed` EXP rule / LOG rule rows were measured with the old
constants and should be regenerated.

## CONFERIR markers still in the code

These are not settled by a public primary source (or are not covered by the table above); the
marker stays and points to this page.

| Location | Item |
|---|---|
| `src/vektorran/antenna/codebook.py` (ranks 3/4, P ≥ 16 block structure) | TS 38.214 §5.2.2.2.1 ṽ_{l,m} / θ_p structure not re-derived here |
| `src/vektorran/antenna/tr38901.py` (electrical-tilt weights without conjugation) | not covered |
| `src/vektorran/channel/fading/stochastic.py` (ray variables per link under spatial consistency) | not covered |
| `src/vektorran/rrm/handover.py` (`rlm_period_ms`, `mro_window_ms`) | not covered (engineering values) |
