# Spec: CSI / channel prediction at the time of use

> Kinds: `csi_predictor` (new), `csi` (`csi/predictive`). Modules: `phy/prediction/`, `phy/csi_predict.py`,
> `cli/csi_tools.py`, `rl/csi_pred_obs.py`.
> Dependencies: `csi_harq_la.md` (CSI reports, OLLA), `link_abstraction.md` (CQI from the BLER target), `fading.md`
> (Doppler), `rl.md` (observations).
> Clean-room: TS 38.214, TR 38.843 and the cited literature.

## 1. Problem: CSI aging

The gNB adapts the MCS to a CSI report measured *earlier*. With periodic CSI the report of a UE is measured every
`P` slots and is usable `d` slots later (n_CSI_ref = 4·2^μ slots = 4 ms for periodic / semi-persistent reports with
one resource, TS 38.214 §5.2.2.5), so when the gNB uses it in slot `t` its age is

    age(t) = t − t_meas ∈ [d, d + P − 1]   (slots)

For the `3gpp_uma` scenario (μ = 1, `P` = 10 slots, `d` = 8 slots) the reports are 4.0–8.5 ms old. The fast fading
decorrelates over the coherence time T_c ≈ 0.423 / f_D (Clarke model, f_D = v·f_c / c):

| v [km/h] | f_D at 3.5 GHz [Hz] | T_c [ms] | age / T_c (4–8.5 ms) |
|---:|---:|---:|---:|
| 3 | 9.7 | 43.5 | 0.09–0.20 |
| 30 | 97 | 4.35 | 0.9–2.0 |
| 60 | 195 | 2.17 | 1.8–3.9 |
| 120 | 389 | 1.09 | 3.7–7.8 |

From ~30 km/h on, the report says little about the fading at the time of use. A report taken at a fade peak leads to
an MCS too high for the actual channel, so the first-transmission BLER rises well above the target. OLLA (Nakamura
et al. 2002) partly fixes this by adding a negative offset. The offset is a single per-UE bias, so it lowers the
throughput of every transmission and does not follow the fading. *CSI prediction* estimates the CSI at the time of
use from the history of reports. It adds a new pluggable block between the report and its use.

## 2. Scope

- Downlink CSI reports of any `csi` model (`ideal`, `cqi`, `mimo`): wideband effective SINR (`sinr_eff_db`), wideband
  and sub-band CQI, per-RB SINR. RI and PMI are passed through unchanged.
- Online predictors (they learn from the reports delivered so far, no oracle) and offline-trained predictors (neural
  networks trained on simulator datasets).
- Channel-coefficient prediction is supported by the predictors (complex features). The SISO path of the engine only
  exposes power gains. Coefficient-domain prediction is therefore evaluated offline on Clarke/Jakes processes (§7.2)
  and is not wired into the MIMO path yet (§10).

## 3. Where it plugs: `csi/predictive`

```
csi.measure(t)  →  base CSI model (queue, delay)  →  report (aged)  ─┐
                                                                    ├→ csi_predictor.update(new reports)
                                                                    └→ csi_predictor.predict(ue, t + k)  →  LA / scheduler
```

`csi/predictive` is a `csi` component that wraps a base CSI model (`base: {name, params}`, default `cqi`) and a
predictor (`predictor: {name, params}`, default `none`). Each slot it:

1. calls `base.available(t)`; reports whose measurement slot `t − age` is new are passed to `predictor.update` as one
   feature row per UE (fields present in the report, in the order `sinr_eff_db`, `cqi_wb`, `cqi_sb[S]`,
   `sinr_rb_db[B]`; parameter `fields` selects a subset);
2. predicts for every valid UE at `t + extra_horizon_slots` (default 0: the PDSCH is sent in the slot of the
   decision);
3. writes the forecast back into the same fields. CQIs are rounded and clipped to 0..15 and per-RB SINRs go back to
   linear. The link adaptation and the scheduler see an ordinary `CsiReport`.

The returned `PredictedCsiReport` also carries the original `reported` report and `horizon_slots` [U].

**Default.** `predictor: none` returns the base report object untouched. A scenario that does not use
`csi/predictive`, or uses it with `none`, is **bit-exact** with the base model (regression test). Handover:
`invalidate(ue)` is forwarded to the base model and calls `predictor.forget(ue)`.

**Diagnostics.** With `track_truth: true` the component computes every slot the *fresh* report that the UE would
send if it measured now. It uses the base model's own mapping (`CqiCsi.report_values`: CQI by BLER target, sub-band
differential coding). It then accumulates the error statistics of §7.1 for the aged report and for the forecast
(`stats()`). `record: true` stores the delivered reports and the per-slot truth (datasets, §6). Both need the SISO
measurement path (per-RB SINR of every UE every slot).

## 4. Kind `csi_predictor`

```python
class CsiPredictor(Protocol):                 # core/interfaces/protocols.py
    def update(self, ue: Int[K], t_meas: Int[K], x: Float|Complex[K, F]) -> None
    def predict(self, ue: Int[K], t_target: Int[K] | int) -> Float|Complex[K, F]
    def forget(self, ue: Int[K]) -> None
```

- `update` is called in delivery order, possibly for a subset of the UEs. `x` is real (dB, CQI) or complex (channel
  coefficients).
- `predict` must be causal: it uses only what was passed to `update`. UEs without history return 0. The caller only
  asks for UEs with a valid report.
- `forget` drops the history (handover, reset of the report chain).

`CsiPredictorBase` (`vektorran.phy.prediction`) implements the interface with a per-UE ring buffer of the last
`history` reports and helpers: `window`, `last`, `horizon_steps` (horizon in report periods, fractional), `autocov`
(biased autocovariances, per UE or pooled) and `lagged_normal_eq` (least-squares normal equations). A user predictor
only overrides `_forecast(ue, t_target)`. See tutorial 12 and `vektor new csi_predictor --from ar`.

**Contracts** (`vektorran.testing`, `assert_contracts("csi_predictor", cls)`): output shapes, finiteness and
determinism with partial deliveries (required); `forget` and scalar targets (required); a constant sequence is
predicted as the constant and the horizon-0 forecast stays close to the last report (recommended).

## 5. Methods

Notation: x(n) is the n-th report of a UE (feature column f omitted). Reports are spaced Δ slots (period P). h is the
horizon from the last report in slots, η = h / Δ in report steps. z = x − x̄, where x̄ is the mean of the history
window (real features). Complex coefficients are not de-meaned (`demean: auto`).

### 5.1 Classical baselines (`phy/prediction/classical.py`)

| name | forecast | notes |
|---|---|---|
| `none` | x̂ = x(n) | zero-order hold, *no prediction*; bypassed (bit-exact) |
| `last_value` | x̂ = x(n) | same, through the pipeline (TR 38.843 "sample-and-hold" baseline) |
| `linear` | x(n) + d·η·(x(n) − x(n−1)) | first-order extrapolation, η clamped at `max_steps` |
| `ar` | iterated AR(p): ẑ(n+1) = Σ_k a_k z(n+1−k) | `method: ls` (covariance method, default) or `yw` (Yule–Walker) |
| `wiener` | direct h-step LMMSE: a_h = R⁻¹ [r(h) … r(h+p−1)]ᵀ | Wiener (1949); Kay (1993) §12 |
| `kalman` | m̂ + ρ^h ẑ | local level + AR(1), time step = 1 slot |

- **AR(p), least squares** (Brockwell & Davis 1991 §8.7; Duel-Hallen 2007): a = (Σ φᴴφ + λI)⁻¹ Σ φᴴ z(n+1) with
  φ = [z(n), …, z(n−p+1)] over the history window (pooled over the feature columns of the UE). λ is a diagonal
  loading (`ridge` · trace / p). Fractional horizons interpolate linearly between integer steps. Yule–Walker
  (`method: yw`) uses the biased autocovariances. It is stable by construction but biased towards zero on short
  windows of slowly varying data, so LS is the default.
- **Wiener**: the same autocovariances, solved directly for each horizon (no error propagation through the
  recursion).
- **Pooling**: `pooling: ue` (default) fits per UE once `min_fit` (2p+4) reports exist and uses the pooled fit of the
  other UEs before that. `pooling: all` uses one fit for all UEs. This suits stationary statistics, for example the
  same speed for all UEs.
- **Kalman** (Kalman 1960; Harvey 1989): state [m, z], m(t+τ) = m(t) + w_m (var q·τ), z(t+τ) = ρ^τ z(t) + w_z (var
  σ_z²(1−ρ^{2τ})), report x = m + z + v (var r). The step τ is the actual spacing in slots, so the filter handles any
  period, staggered offsets and missing reports. When not given, ρ and σ_z² are estimated online from the lag-1
  autocovariance of the reports (ρ_slot = ρ_report^{1/Δ}). An AR(1) cannot represent the oscillating Clarke
  autocorrelation J₀(2πf_D τ). Kalman predictors of coefficients use higher-order AR state models (Baddour & Beaulieu
  2005; Kim et al. 2021); this one targets the dB / CQI domain.

### 5.2 Learned predictors (`phy/prediction/learned.py`, `training.py`)

Univariate sequence models applied to every (UE, feature column). The input is the last `window` (L = 8) reports as
L tokens of 4 values: [(x_k − x_n)/s, (t_k − t_n)/T, h/T, (x̄ − x_n)/s]. Here s is the standard deviation of the
training targets (x_true − x_n), T = P, and x̄ is the mean of the `history` (32) reports. The output is
(x̂ − x_n)/s, a correction to the last report. The network therefore needs no knowledge of the absolute SINR level
and sees the same long-window mean as the AR/Wiener predictors.

| arch | layers | export |
|---|---|---|
| `gru` | GRU(4→H) + linear head on the last state (Cho et al. 2014) | ONNX + NumPy `.npz` |
| `lstm` | LSTM(4→H) + linear head | ONNX |
| `transformer` | linear embedding + learned positions + encoder (2 heads, `layers` layers) + head on the last token (Vaswani et al. 2017; Jiang et al. 2022) | ONNX |

`csi_predictor/nn` runs a `.npz` GRU in pure NumPy (no PyTorch, no ONNX Runtime) or any `.onnx` model with ONNX
Runtime (extra `onnx`). With `model: null` it uses the GRU shipped in the package (`gru_cqi_uma.npz`, trained on the
CQI dataset of tutorial 12, 3–120 km/h). Training needs PyTorch (extra `ml`, `pip install 'vektorran[ml]'`). Without
it, `vektor csi train` fails with a clear message and `--model ar` still works.

### 5.3 Domain of the prediction

| domain | features | used by | note |
|---|---|---|---|
| CQI (default `cqi` base) | `cqi_wb`, `cqi_sb[S]` | LA (CQI → SINR) | quantized; what a gNB really has |
| wideband effective SINR | `sinr_eff_db` (`mode: ideal_sinr`) | LA | unquantized research mode |
| per-RB SINR [dB] | `sinr_rb_db[B]` (`ideal`, `perfect`) | LA, frequency-selective schedulers | |
| channel coefficients | complex [K,F] | offline (§7.2) | MIMO path: future work |

Predicting the *power* (dB) is easier than predicting the *coefficients*. Beyond about one coherence time the best
linear dB-domain predictor tends to the per-UE mean (shrinkage), which already removes the optimistic bias of a
report taken at a fade peak. Coefficient prediction can follow the fading phase (prediction gains at a fraction of
the wavelength, Duel-Hallen 2007), but it needs dense pilots (SRS / CSI-RS every few slots).

## 6. Datasets and training

`vektor csi dataset --scenario X --speeds 3,30,60,120 --seeds 1,2 --slots 2000 --out DIR [--set k=v] [--workers N]`
runs one simulation per (speed, seed). The base CSI model of the scenario is wrapped in `csi/predictive` with
`record: true`. The speed sets the Doppler of the fading model (`channel.fading.params.speed_kmh`).
`--speed-mode mobility` makes the UEs move instead, which adds large-scale changes. Each run writes one
`vektorran-csi-v1` `.npz` (written atomically; existing files are skipped, so the command is resumable). It contains
the delivered reports (`ev_slot`, `ev_ue`, `ev_t_meas`, `ev_x[E,F]`), the fresh report of every UE every slot
(`truth[T,U,F]`, `truth_valid`, `truth_slot`) and JSON metadata (features, delay, period, μ, f_c, speed, seed).

`vektor csi train DIR --model gru|lstm|transformer|ar [--window 8] [--epochs 30] [--threads 2] --out PATH` builds the
(aged history → fresh report) pairs. The reports are replayed in delivery order. After each delivery the window of
the delivering UEs is paired with the truth h slots after the measurement, with h ~ U{0..d+2P}. The pairs are cached
in `PATH.pairs.npz`. The validation split is the runs of the largest seed (unseen fading realizations). Training uses
Adam, MSE on the normalized correction and the best validation epoch. A checkpoint is written every epoch in
`PATH.ckpt.pt` and resumed. The command writes `PATH.onnx` + `PATH.json` (+ `PATH.npz` for GRU). `--model ar` fits
pooled AR coefficients and writes `{"name": "ar", "params": {"coeffs": [...]}}`.

## 7. Metrics and evaluation

### 7.1 Prediction accuracy

- **NMSE (dB / CQI domain)**: NMSE = Σ(x̂ − x)² / Σ(x − x̄_u)², where x is the fresh report at the time of use and
  x̄_u the per-UE mean of x. NMSE = 1 means "as good as knowing the UE's mean"; an uncorrelated old sample gives
  NMSE ≈ 2. This normalization is used because Σx² depends on the arbitrary offset of a dB or CQI scale.
- **NMSE (coefficients)**: NMSE = Σ|ĥ − h|² / Σ|h|² (TR 38.843 intermediate KPI for CSI prediction; Jiang & Schotten
  2020; Kim et al. 2021). SGCS (squared generalized cosine similarity of eigenvectors), the other TR 38.843 KPI, needs
  the MIMO path (§10).
- **RMSE** (dB or CQI units) and **bias** (mean x̂ − x: positive = optimistic).
- **CQI accuracy**: P(round(x̂_wb) = CQI_wb) and the over-estimation rate P(round(x̂_wb) > CQI_wb). Over-estimation
  is what drives the BLER above the target.

`vektor csi evaluate --dataset DIR -p label=name ... --horizons 0:24` reports these against the horizon h (slots after
the measurement) for each speed. The predictors are replayed through the same API as in the simulator, so user
predictors are evaluated the same way. `--jakes` gives the coefficient-domain NMSE vs horizon. The input is a
Clarke/Jakes process (sum of sinusoids, Zheng & Xiao 2002) observed every 5 slots at 20 dB SNR.

### 7.2 System-level effect

`vektor csi evaluate --system --scenario X --speeds 3,30,60,120 -p none=none -p ar=ar -p gru=nn --olla on,off`
runs the grid (speed × predictor × OLLA on/off × seed) with `track_truth` and reports the first-transmission BLER
(`initial_bler`), mean / 5th-percentile UE throughput and the online accuracy statistics. One JSON line is written
per finished run (`system.jsonl`), so an interrupted grid resumes. At most `--workers` processes are used.

TR 38.843 uses the same structure: intermediate KPIs (NMSE/SGCS) against a sample-and-hold baseline and non-AI/ML
predictors, followed by system-level throughput.

## 8. RL hook

`observation/ue_features_csi` (in `rl/csi_pred_obs.py`) = `ue_features` + `cqi_reported` (aged wideband CQI / 15),
`cqi_pred_delta` (clip((predicted − reported)/8 + 0.5, 0, 1)) and `pred_horizon` (clip(h/ref, 0, 2)/2). Without
`csi/predictive` the extra columns are neutral (Δ = 0.5, horizon = report age), so the same policy runs with any CSI
model. A DRL scheduler can thus learn how much to trust the report and the forecast, for example to prefer UEs whose
predicted CQI is rising.

## 9. Tests (`tests/test_csi_prediction.py`)

- Contracts of every `csi_predictor` and of `csi/predictive`. They also run through the generic `vektor_component`
  fixture.
- AR(2) with known coefficients: LS and Yule–Walker recover them (pooled ±0.04, mean of per-UE fits ±0.05). The
  one-step AR forecast equals the conditional mean a·x(n) and fractional horizons interpolate.
- Kalman on its own state model: the one-step prediction-error variance equals the filter's innovation variance
  (±6 %) with zero bias, and it beats last value.
- LS-AR beats last value by ≥ 3 dB on Jakes coefficients at 30 km/h.
- Default bit-exact: `csi/predictive` + `none` gives the same summary and state as the base model. `last_value`
  through the pipeline also gives the same summary. The engine default CSI is unchanged.
- At 120 km/h the aged report has NMSE > 1.5 and AR lowers it by ≥ 0.3 (`track_truth`).
- Slow (`-m slow`): dataset (2 speeds × 2 seeds) → resumable generation → GRU training (2 epochs; NumPy vs ONNX
  outputs agree to 1e-4; training resume) → offline NMSE → system-level grid (resumable).

## 10. Limitations / future work

- Channel-coefficient prediction is not wired into the MIMO path. It would need the whitened channel `h_white` of
  every UE every slot, the precoder / PMI recomputed from the predicted channel, and SGCS.
- The predictors are causal but are not told about the scheduling-to-PDSCH delay unless `extra_horizon_slots` is set.
- The learned predictor is univariate: no cross-subband or cross-UE structure, and no speed input. Multivariate and
  graph models are natural extensions.
- `track_truth` uses the CSI measurement of the slot (interference of the previous slot), not the SINR of the actual
  transmission.

## 11. References

- 3GPP TS 38.214 V17, §5.2.1.4, §5.2.2.1, §5.2.2.5 (CSI reporting, CSI reference resource).
- 3GPP TR 38.843 V18.0.0, "Study on Artificial Intelligence (AI)/Machine Learning (ML) for NR air interface",
  §5.1 (use cases), §6.2 (CSI feedback enhancement: CSI prediction sub-use case, evaluation methodology and KPIs).
- R. H. Clarke, "A statistical theory of mobile-radio reception", Bell Syst. Tech. J. 47(6), 1968.
- Y. R. Zheng, C. Xiao, "Simulation models with correct statistical properties for Rayleigh fading channels", IEEE
  Commun. Lett. 6(6), 2002.
- N. Wiener, *Extrapolation, Interpolation, and Smoothing of Stationary Time Series*, MIT Press, 1949.
- R. E. Kalman, "A new approach to linear filtering and prediction problems", J. Basic Eng. 82, 1960.
- P. J. Brockwell, R. A. Davis, *Time Series: Theory and Methods*, 2nd ed., Springer, 1991.
- A. C. Harvey, *Forecasting, Structural Time Series Models and the Kalman Filter*, Cambridge Univ. Press, 1989.
- S. M. Kay, *Fundamentals of Statistical Signal Processing: Estimation Theory*, Prentice Hall, 1993.
- A. Duel-Hallen, S. Hu, H. Hallen, "Long-range prediction of fading signals", IEEE Signal Process. Mag. 17(3), 2000.
- A. Duel-Hallen, "Fading channel prediction for mobile radio adaptive transmission systems", Proc. IEEE 95(12), 2007.
- K. E. Baddour, N. C. Beaulieu, "Autoregressive modeling for fading channel simulation", IEEE Trans. Wireless
  Commun. 4(4), 2005.
- W. Jiang, H. D. Schotten, "Deep learning for fading channel prediction", IEEE Open J. Commun. Soc. 1, 2020.
- H. Kim, S. Kim, H. Lee, C. Jang, Y. Choi, J. Choi, "Massive MIMO channel prediction: Kalman filtering vs. machine
  learning", IEEE Trans. Commun. 69(1), 2021.
- H. Jiang, M. Cui, D. W. K. Ng, L. Dai, "Accurate channel prediction based on Transformer: making mobility
  negligible", IEEE J. Sel. Areas Commun. 40(9), 2022.
- K. Cho et al., "Learning phrase representations using RNN encoder–decoder for statistical machine translation",
  EMNLP 2014.
- A. Vaswani et al., "Attention is all you need", NeurIPS 2017.
- M. Nakamura, Y. Awad, S. Vadgama, "Adaptive control of link adaptation for high speed downlink packet access
  (HSDPA) in W-CDMA", Proc. WPMC 2002.
