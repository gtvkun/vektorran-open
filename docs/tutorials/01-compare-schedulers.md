# Tutorial 1 — Run and compare schedulers on 3GPP UMa

**Goal:** run the built-in TR 38.901 Urban Macro scenario and compare four schedulers on the
same channel and traffic. Then read the results correctly: single seed against several
seeds, and summary metrics against per-UE distributions.

**Script:** `examples/01_compare_schedulers.py`

## 1. Look at the scenario

```bash
vektor scenarios
vektor run 3gpp_uma --show-config      # fully resolved configuration
```

`3gpp_uma` has 19 sites × 3 sectors with wrap-around, ISD 500 m, 3.5 GHz and 20 MHz at
30 kHz (51 PRB). It has 10 UEs per sector (80 % indoor), TDL fading, the 38.901 antenna
panel, CQI reports with delay, MIESM, OLLA, NR HARQ, full-buffer traffic and proportional
fair. Its [catalog page](../catalog/scenario__3gpp_uma.md) lists every component and
parameter.

## 2. One run

```bash
vektor run 3gpp_uma --slots 300
vektor run 3gpp_uma --slots 300 --set mac.scheduler=round_robin --out results/rr
```

`--set` overrides any field with dotted paths. `--out` writes `summary.json`,
`provenance.json` and `results.nc` (see [analysing results](../howto/analyze-results.md)).

## 3. Compare schedulers from Python

The core of the script:

```python
from vektorran import Simulator, load_scenario

base = load_scenario("3gpp_uma")
for name in ["round_robin", "proportional_fair", "max_ci", "bet"]:
    sim = Simulator(base.with_overrides({"mac.scheduler": name}), seed=1)
    res = sim.run(300)
    print(name, res.summary["mean_ue_tput_mbps"], res.summary["p5_ue_tput_mbps"], res.summary["jain_index"])
```

```bash
python examples/01_compare_schedulers.py                     # 300 slots, ~2 min
python examples/01_compare_schedulers.py --plot ue_cdf.png   # + CDF of per-UE throughput
python examples/01_compare_schedulers.py --quick             # 7 sites, 30 slots
```

Output (57 cells, 570 UEs, 300 slots, seed 1):

| scheduler | mean UE tput [Mbit/s] | 5 % UE tput | median UE tput | cell tput [Mbit/s] | Jain | BLER |
|---|---|---|---|---|---|---|
| round_robin | 2.647 | 0.281 | 1.890 | 26.47 | 0.597 | 0.101 |
| proportional_fair | 3.606 | 0.421 | 2.887 | 36.06 | 0.662 | 0.081 |
| max_ci | 6.471 | 0.000 | 0.000 | 64.71 | 0.156 | 0.052 |
| bet | 1.412 | 0.626 | 1.308 | 14.12 | 0.806 | 0.114 |

The four schedulers behave as theory predicts:

* **max_ci** maximizes cell throughput but starves more than half of the UEs (median 0).
* **bet** equalizes throughput. It has the best 5-percentile and Jain index, and the lowest
  cell throughput.
* **proportional_fair** beats round robin on both the mean and the cell edge. This is the
  multi-user diversity gain over a time-domain RR.

## 4. Why the comparison is fair: common random numbers

Every simulator built with `seed=1` draws the deployment, shadowing, fading, traffic and
HARQ decoding from **separate random streams, one per purpose**. A change of scheduler
therefore does not change the channel the UEs see. So the difference between two rows is
the scheduler's effect, not noise from a different drop. See
[reproducibility](../howto/reproducibility.md).

## 5. Several seeds and confidence intervals

One seed is one drop of UEs. For conclusions, use several seeds. The CLI does it for you
and reports a 95 % confidence interval, paired against the first variant:

```bash
vektor compare --scenario 3gpp_uma --schedulers round_robin,proportional_fair,max_ci,bet \
    --slots 300 --seeds 5 --workers 4 --markdown \
    --metrics mean_ue_tput_mbps,p5_ue_tput_mbps,jain_index
```

!!! tip "How many slots?"
    `avg_tput_bps` (the R̄ of PF) is an EWMA with `mac.tc_slots` = 100 in `3gpp_uma`.
    Run at least a few × `tc_slots` and, for the 5-percentile, enough drops (seeds) to have
    a few hundred UEs. Short runs (like `--quick`) only check that the code works.

## Next

* [Tutorial 2](02-extend-scenario.md): make your own variant of `3gpp_uma`.
* [Tutorial 3](03-new-scheduler.md): add your own scheduler to this comparison.
