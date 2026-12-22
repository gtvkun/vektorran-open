# 12. CSI prediction: AR, Kalman and learned predictors

The gNB uses CSI reports that are 4–8.5 ms old in `3gpp_uma` (period 10 slots, delay n_CSI_ref = 4 ms). From
about 30 km/h on, the report no longer describes the fading at the time of use, and without OLLA the
first-transmission BLER rises far above the 10 % target. This tutorial plugs a **CSI predictor** between the report
and its use. It covers four steps: generating a dataset, training a GRU / Transformer, measuring the prediction
error against the horizon, and measuring the system-level effect on BLER and throughput with OLLA on and off.
Background and equations are in the [spec](../specs/csi_prediction.md).

Script: `examples/12_csi_prediction.py` (`--quick` runs in ~2 min). The numbers below come from the full study
(21 sectors, 84 UEs, 2000 slots, 2 processes, about 40 min in total).

## 1. Turn prediction on in a scenario

The predictor is a component of the new kind `csi_predictor`. It is used through the CSI model `csi/predictive`,
which wraps the scenario's CSI model:

```yaml
phy:
  csi:
    name: predictive
    params:
      base: {name: cqi, params: {period_slots: 10}}   # the original CSI model
      predictor: {name: ar, params: {order: 4}}        # none | last_value | linear | ar | wiener | kalman | nn
      track_truth: true                                # online NMSE / CQI accuracy (sim.csi.stats())
```

The catalog scenario `3gpp_uma_mobility_pred` does exactly this on top of `3gpp_uma_mobility`. With
`predictor: none` (the default) the run is bit-exact with the plain CSI model.

```bash
vektor run 3gpp_uma_mobility_pred --slots 2000
vektor run 3gpp_uma_mobility_pred --set phy.csi.params.predictor.name=kalman
```

## 2. Dataset of aged / fresh CSI

```bash
vektor csi dataset --scenario 3gpp_uma --speeds 3,30,60,120 --seeds 1,2 --slots 2000 --workers 2 \
    --set deployment.params.n_rings=1 --set deployment.params.ue_per_cell=4 --out csi_dataset
```

Each (speed, seed) run writes one `.npz` file with the reports as delivered to the gNB and, for every slot, the
*fresh* report that the UE would send if it measured at that slot. The speed sets the Doppler of the TDL fading
(fast-fading aging only). Existing files are skipped, so an interrupted command can simply be run again.

## 3. Train a learned predictor (optional, needs `pip install 'vektorran[ml]'`)

```bash
vektor csi train csi_dataset --model gru --epochs 30 --threads 2 --out models/gru          # ~4 min on 2 threads
vektor csi train csi_dataset --model transformer --epochs 30 --threads 2 --out models/tfm  # ~10 min
vektor csi train csi_dataset --model ar --column cqi_wb --out models/ar                   # pooled AR fit
```

Seed 1 is used for training and seed 2 for validation. The GRU reached a validation MSE 2.5 dB below last value
(Transformer: 2.4 dB), averaged over all horizons 0–28 slots and speeds. Outputs: `.onnx` (ONNX Runtime), `.json`
metadata and, for GRU, a `.npz` that runs in pure NumPy. The GRU trained here ships with the package, so
`predictor: {name: nn}` works without PyTorch.

## 4. Prediction error against horizon and speed

```bash
vektor csi dataset --scenario 3gpp_uma --speeds 3,30,60,120 --seeds 3 --slots 2000 --workers 2 \
    --set deployment.params.n_rings=1 --set deployment.params.ue_per_cell=4 --out csi_test
vektor csi evaluate --dataset csi_test -p none -p linear -p ar -p wiener -p kalman \
    -p gru=models/gru.npz -p transformer=models/tfm.onnx --horizons 0:24
```

The test set is a separate dataset with seed 3 (fading realizations not seen in training). The table shows the
wideband CQI: NMSE = Σ(x̂−x)²/Σ(x−x̄_u)², where 1 = as good as the UE's mean CQI and ≈ 2 = an uncorrelated old
sample. "acc" is P(predicted CQI = fresh CQI) and "over" is P(predicted CQI > fresh CQI). The horizon is 12 slots
(6 ms), a typical age at use.

| v [km/h] | none NMSE / acc / over | linear | AR(4) LS | Wiener | Kalman | GRU | Transformer |
|---:|---|---:|---:|---:|---:|---:|---:|
| 3 | 0.27 / 63 % / 18 % | 0.44 | **0.23** / 61 % / 19 % | 0.26 | 0.30 | 0.24 | 0.30 |
| 30 | 1.74 / 28 % / 36 % | 6.5 | 1.07 / 30 % / 36 % | 1.05 | **1.01** | 1.03 | 1.03 |
| 60 | 1.88 / 27 % / 37 % | 7.0 | 1.10 | 1.08 | **1.04** | 1.05 | 1.05 |
| 120 | 2.02 / 26 % / 38 % | 7.3 | 1.11 | 1.09 | **1.06** | 1.08 | 1.08 |

How to read it:

- At **3 km/h** the report is still informative (NMSE 0.27). AR gains a little (0.23), and the Kalman filter
  (AR(1)) and the Transformer lose a little.
- From **30 km/h** on, the CQI measured 4–8.5 ms earlier is uncorrelated with the fading at the time of use
  (NMSE ≈ 2). Every sensible predictor lands at NMSE ≈ 1.0–1.1. This is **shrinkage to the UE's mean**: no predictor
  can track a fading that has decorrelated, and the GRU and the Transformer learn the same thing as Wiener / Kalman.
  The RMSE drops from 1.9 to 1.4 CQI steps and the exact-CQI rate rises from 27 % to 30 %. The over-estimation rate
  hardly changes (36–38 %), because the forecast is rounded back to an integer CQI.
- **Linear extrapolation** amplifies the noise and should not be used.

For channel coefficients (`vektor csi evaluate --jakes`: Clarke/Jakes Rayleigh process, reports every 5 slots,
20 dB SNR) prediction can follow the fading phase while the horizon stays short compared with the coherence time:

| v [km/h] | horizon | none | AR(4) LS | Wiener | Kalman |
|---:|---:|---:|---:|---:|---:|
| 3 | 10 slots | −12.5 dB | **−14.8 dB** | −12.8 dB | −10.3 dB |
| 30 | 5 slots | +0.1 dB | **−6.8 dB** | −5.7 dB | −1.1 dB |
| 30 | 10 slots | +4.1 dB | **−1.1 dB** | −1.0 dB | +0.7 dB |
| 60 | 5 slots | +4.1 dB | +0.2 dB | 0.0 dB | 0.0 dB |
| 120 | 5 slots | +2.2 dB | +0.4 dB | +0.2 dB | 0.0 dB |

At 60–120 km/h one report every 2.5 ms samples the fading below its Nyquist rate (2·f_D = 390–780 Hz), and nothing
beats 0 dB (predicting zero). Denser pilots are needed there, not a better predictor.

## 5. System-level effect: BLER and throughput

```bash
vektor csi evaluate --system --scenario 3gpp_uma --speeds 3,30,60,120 --seeds 3 --slots 2000 --workers 2 \
    -p none -p ar -p kalman -p gru=nn --olla on,off \
    --set deployment.params.n_rings=1 --set deployment.params.ue_per_cell=4 --out csi_eval
```

The grid covers 84 UEs, full buffer, PF, CQI reports, MIESM, NR HARQ (IR) and a BLER target of 10 %, with seed 3
and one run per cell. The table gives the first-transmission BLER and the mean UE throughput [Mbit/s]:

| v [km/h] | OLLA | none | AR(4) | Kalman | GRU |
|---:|:---:|---|---|---|---|
| 3 | on | 0.100 / 8.22 | 0.101 / 8.18 | 0.101 / 8.01 | 0.101 / 8.19 |
| 3 | off | 0.102 / 8.34 | 0.093 / 8.22 | 0.105 / 8.06 | 0.096 / 8.25 |
| 30 | on | 0.127 / 4.93 | 0.119 / 4.78 | 0.117 / 4.84 | 0.118 / 4.76 |
| 30 | off | **0.522** / 5.82 | 0.400 / 5.52 | 0.378 / 5.50 | 0.378 / 5.47 |
| 60 | on | 0.131 / 4.68 | 0.121 / 4.61 | 0.120 / 4.61 | 0.120 / 4.57 |
| 60 | off | **0.583** / 5.62 | 0.463 / 5.28 | 0.444 / 5.25 | 0.442 / 5.27 |
| 120 | on | 0.130 / 4.67 | 0.122 / 4.61 | 0.120 / 4.60 | 0.121 / 4.54 |
| 120 | off | **0.578** / 5.62 | 0.454 / 5.30 | 0.438 / 5.26 | 0.436 / 5.25 |

The honest result:

- Prediction **does lower the BLER**. Without OLLA the BLER at 30–120 km/h drops from 0.52–0.58 to 0.38–0.46. With
  OLLA it drops from 0.13 to 0.12, close to the target.
- It **does not raise the throughput** in this setting. The mean UE throughput is 0.5–6 % lower with prediction, and
  the 5th percentile is lower too. Shrinking every CQI towards the UE's mean removes the stale "peaks" that PF uses
  to pick UEs. Full buffer with incremental-redundancy HARQ recovers most failed first transmissions, so an
  optimistic MCS is not punished much. Note also that, without prediction, OLLA off gives more throughput than OLLA
  on (5.8 vs 4.9 Mbit/s) at a BLER of 52 %. The 10 % target is itself not throughput-optimal with aged CSI.
- Kalman and the GRU are the best at 30–120 km/h. At 3 km/h nothing helps much.

In short, with 4–8.5 ms old CQI at ≥ 30 km/h the forecast in the CQI domain can only shrink towards the mean. That
fixes the BLER but not the throughput. Real gains need fresher or denser CSI (shorter `period_slots`, SRS-based
channel prediction, §4 coefficient table), a BLER target tuned to the aged CSI, or a scheduler that uses both the
report and the forecast. The last option is a good task for a DRL scheduler (next section).

## 6. Use it in a DRL scheduler

The observation `ue_features_csi` adds three columns to `ue_features`: the aged CQI, the predicted − reported Δ
and the prediction horizon. With any other CSI model they stay neutral.

```yaml
rl:
  observation: {name: ue_features_csi, params: {relative: true}}
```

## 7. Write your own predictor

```bash
vektor new csi_predictor --from ar --name my_pred
pytest my_pred          # contract tests (vektorran.testing)
```

Subclass `CsiPredictorBase` and override `_forecast(ue, t_target)`. The base class keeps the per-UE history and
offers `window()`, `last()`, `horizon_steps()`, `autocov()` and `lagged_normal_eq()`. Check the class with
`assert_contracts("csi_predictor", MyPredictor)` and compare it with the built-in predictors on the same test set:

```python
from vektorran.phy.prediction.dataset import load_csi_dataset
from vektorran.phy.prediction.evaluation import offline_nmse

rows = offline_nmse(load_csi_dataset("csi_test"), {"ar": "ar", "mine": MyPredictor}, horizons=[8, 12, 16])
```

In a scenario, load it with `plugins: [./my_pred.py]` and select `predictor: {name: my_pred}`.
