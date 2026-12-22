# Tutorial 3 — Write a new scheduler from proportional fair

**Goal:** create a scheduler by *inheriting* from `proportional_fair`, give it parameters
and a card, keep its contract tests green, and compare it with its parent.

**Files:** `examples/03_new_scheduler/pf_delay/` (generated, then edited) and `compare.py`

The example is a *delay-boosted PF*. Real-time UEs get their PF metric multiplied by a
factor that grows with the head-of-line (HOL) delay relative to their packet delay budget
(PDB):

$$
m_{u,b} = \frac{r_{u,b}}{\bar R_u}\,\Big(1 + w\,\frac{\mathrm{HOL}_u}{\mathrm{PDB}_u}\Big)^{\gamma}
\quad\text{(real-time UEs)},\qquad m_{u,b} = \frac{r_{u,b}}{\bar R_u}\quad\text{(others)}.
$$

With $w = 0$ it is exactly PF. This is a tutorial heuristic, not a published rule.

## 1. Generate the folder

```bash
vektor new scheduler --from proportional_fair --name pf_delay --dir examples/03_new_scheduler
```

```text
pf_delay/
  pf_delay.py        # class PfDelay(ProportionalFair) + @register("scheduler", "pf_delay", ...)
  test_pf_delay.py   # contract tests + smoke run of example.yaml
  example.yaml       # extends: minimal, plugins: [./pf_delay.py], mac.scheduler: pf_delay
```

## 2. Edit the module

Most schedulers derive from `MetricScheduler`. You implement only
`metric(ctx) -> [U, B]` (larger wins). The base class does the rest: HARQ retransmissions
first, eligibility (data, free HARQ process, not in handover), the per-cell, per-RB argmax,
buffer trimming, and MCS/TBS through the configured link adaptation. The edited
`pf_delay.py`:

```python
@register(
    "scheduler",
    "pf_delay",
    summary="Delay-boosted PF: r/R̄ · (1 + w·HOL/PDB)^γ for real-time UEs (tutorial example).",
    references=[
        "A. Jalali, R. Padovani, R. Pankaj, 'Data throughput of CDMA-HDR ...', IEEE VTC2000-Spring",
        "M. Andrews et al., 'Providing quality of service over a shared wireless link', IEEE Commun. Mag. 39(2), 2001",
        "3GPP TS 23.501 Table 5.7.4-1 (packet delay budget per 5QI)",
    ],
    author="VektorRAN tutorial",
    status="experimental",
)
class PfDelay(ProportionalFair):
    class Params(ProportionalFair.Params):          # inherits alpha, beta, buffer_aware, ...
        weight: float = Field(4.0, ge=0, description="Weight w of the normalized HOL delay.")
        gamma: float = Field(1.0, ge=0, description="Exponent γ of the delay boost.")

    def metric(self, ctx: SlotContext) -> np.ndarray:
        m = super().metric(ctx)  # PF: r / R̄, shape [U, B]
        p = self.params
        rt = np.asarray(ctx.qos.is_rt, dtype=bool)
        hol_norm = np.asarray(ctx.hol_delay_s) / np.maximum(np.asarray(ctx.qos.pdb_s), 1e-6)
        boost = np.where(rt, (1.0 + p.weight * hol_norm) ** p.gamma, 1.0)  # [U]
        return m * boost[:, None]
```

The rules that matter:

* **Vectorized.** Work on whole `[U]` / `[U, B]` arrays. Never loop over UEs.
* **Random numbers** come only from `ctx.rng` (the scheduler stream). Then common random
  numbers keep working.
* **Every parameter** has a default, bounds, a description and a unit
  (`json_schema_extra={"unit": ...}`). The card, the GUI and the docs read them from there.
* **Cite the source** in `references` (clean-room rule, see `CONTRIBUTING.md`).

The fields available in `ctx` (`SlotContext`) are listed in
[Interfaces](../INTERFACES.md): `rate_rb_bps`, `avg_tput_bps`, `buffer_bits`, `hol_delay_s`,
`deadline_remaining_s`, `qos` (5QI, PDB, GBR, ...), `csi`, `harq_free`, `retx`, and more.

## 3. Test

```bash
pytest examples/03_new_scheduler/pf_delay
vektor test scheduler pf_delay --plugin examples/03_new_scheduler/pf_delay/pf_delay.py
```

The contract tests check scheduler invariants: at most one owner per RB and cell, RBs only
to UEs of that cell that have data, MCS/TBS consistent, and determinism for a seed. They
also run every parameter set in the card's `examples`. When all required contracts pass,
`vektor test` suggests promoting the card to `status="tested"`.

We also added a unit test of our own: with `weight = 0` the run must equal
`proportional_fair` bit for bit, thanks to common random numbers.

```python
def test_zero_weight_is_proportional_fair():
    base = {"mac.scheduler": {"name": "pf_delay", "params": {"weight": 0.0}}}
    a = Simulator("qos_mix", seed=3, overrides={**base, "deployment.params.n_rings": 1}).run(20).summary
    b = Simulator("qos_mix", seed=3, overrides={"mac.scheduler": "proportional_fair",
                                                "deployment.params.n_rings": 1}).run(20).summary
    assert a["sum_tput_mbps"] == b["sum_tput_mbps"]
```

## 4. Compare with the parent

From the CLI (any scenario, plugin loaded with `--plugin`):

```bash
vektor compare --scenario examples/04_qos/qos_loaded.yaml \
    --schedulers proportional_fair,mlwdf,pf_delay --slots 600 --seeds 3 \
    --plugin examples/03_new_scheduler/pf_delay/pf_delay.py
```

You can also do it from Python with a parameter sweep. This is `compare.py`:

```python
import_path("examples/03_new_scheduler/pf_delay/pf_delay.py")   # registers scheduler/pf_delay
cfg = load_scenario("examples/04_qos/qos_loaded.yaml")
for spec in [{"name": "proportional_fair"},
             {"name": "pf_delay", "params": {"weight": 4.0}},
             {"name": "pf_delay", "params": {"weight": 20.0, "gamma": 2.0}}]:
    sim = Simulator(cfg.with_overrides({"mac.scheduler": spec}), seed=1)
    res = sim.run(600)
    print(spec, sim.traffic.summary_by_group(duration_s=600 * sim.info.slot_duration_s)["voip"])
```

```bash
python examples/03_new_scheduler/compare.py
```

Output (qos_loaded scenario, 21 cells, 420 UEs, 600 slots, seed 1). The `w=0` row equals
PF exactly, as the unit test requires:

| scheduler | VoIP p95 delay ms | video p95 delay ms | FTP goodput Mbit/s | mean UE tput Mbit/s | Jain |
|---|---|---|---|---|---|
| proportional_fair | 2.0 | 2.5 | 163.68 | 0.411 | 0.053 |
| mlwdf | 2.5 | 3.5 | 164.32 | 0.413 | 0.053 |
| pf_delay w=0 (= PF) | 2.0 | 2.5 | 163.68 | 0.411 | 0.053 |
| pf_delay w=4 | 2.0 | 2.5 | 163.63 | 0.411 | 0.053 |
| pf_delay w=20, gamma=2 | 2.0 | 2.5 | 163.46 | 0.411 | 0.053 |

Read the result honestly. In this scenario the real-time load is small compared with the
cell capacity. VoIP and video packets are already served within 2–3 ms by plain PF. So the
delay boost has almost nothing to act on, and all PF variants give nearly the same results.
To see a difference, raise the real-time load (more VoIP/video UEs, less bandwidth). The
[QoS tutorial](04-qos-study.md) shows how. Use `--seeds` to check that a difference is
significant.

## 5. Use it from a scenario

`example.yaml` shows how a scenario loads the module:

```yaml
extends: minimal
plugins: [./pf_delay.py]     # path relative to this YAML file
mac:
  scheduler: pf_delay
```

To share the scheduler as an installable package, see [How-to: plugins](../howto/plugins.md).
To contribute it to the core catalog, follow `CONTRIBUTING.md` §3.
