# How-to: reproducibility, common random numbers and provenance

**Script:** `examples/reproducibility.py` checks every claim on this page.

## Seeds

A run is fully determined by **(resolved configuration, master seed, VektorRAN version,
platform numerics)**. The master seed is `simulation.seed` in the YAML. You can override it
with `Simulator(cfg, seed=...)`, `vektor run --seed`, or `sim.reset(seed)`.

```python
r1 = Simulator("minimal_dense", seed=7).run(100)
r2 = Simulator("minimal_dense", seed=7).run(100)
# r1.dataset and r2.dataset are bit-identical
```

## One random stream per purpose (common random numbers)

The engine never shares a single generator. Every *purpose* (`deployment`, `mobility`,
`channel`, `shadowing`, `fading`, `traffic`, `csi`, `link` for ACK/NACK draws, `harq`,
`scheduler`, `association`, `rl`, ...) gets its own `numpy.random.Generator` (PCG64):

```text
SeedSequence(master_seed, spawn_key=(first 4 bytes of sha256(purpose), [index]))
```

The consequences:

* The streams are independent of each other. The mapping is stable across sessions and
  platforms, because it does not use Python's `hash()`.
* **Drawing more numbers in one stream never changes another stream.** If a scheduler draws
  random tie-breakers or serves different UEs, the deployment, shadowing, fading and
  traffic arrivals stay exactly the same.
* So, two runs that differ only in the scheduler (or in any component that does not change
  the realizations) see the **same drop, channel and traffic**. Their difference is a
  *paired* comparison. Its variance is much smaller than the difference of two independent
  runs. `vektor compare` and `vektor sweep` use the same seeds for every variant and report
  paired confidence intervals.

```python
rr = Simulator("minimal_dense", seed=7, overrides={"mac.scheduler": "round_robin"})
pf = Simulator("minimal_dense", seed=7, overrides={"mac.scheduler": "proportional_fair"})
assert (rr.ues.pos_m == pf.ues.pos_m).all()            # same deployment
# same wideband SINR in slot 0, same fading and arrivals in every slot
```

!!! note "What does change"
    Anything that depends on *decisions* changes with the scheduler: which UEs are served,
    HARQ retransmissions, queue lengths, and the interference pattern (an idle RB does not
    interfere). That is the effect you want to measure. ACK/NACK draws come from the `link`
    stream, so the same decoding outcome is drawn for the same transmission opportunity.

For your own components: draw only from the `rng` argument you receive (or `ctx.rng` in
schedulers). Never use `np.random.*` global functions.

## Seeds for statistics

One seed is one drop. For results, use several seeds. The same seeds are used for every
variant:

```bash
vektor run 3gpp_uma --seeds 5 --workers 5 --slots 500
vektor compare --scenario 3gpp_uma --schedulers pf,rr --seeds 10 --workers 4
```

## Provenance

`Results.provenance` is a dict, saved as `provenance.json` and also inside the NetCDF
attributes. It contains:

| key | content |
|---|---|
| `scenario`, `lineage` | name and `extends` chain (catalog names and file paths) |
| `config` | the **fully resolved** configuration: every parameter, including defaults |
| `components` | per component: registry name, class path, card version and status, parent, params |
| `rng` | master seed, bit generator, derivation rule, purposes used |
| `vektorran_version`, `interface_version`, `python`, `numpy`, `platform` | software versions |
| `git` | commit hash and dirty flag of the working tree (when run from a clone) |
| `system`, `created_utc` | system size (cells, UEs, RBs, slot duration) and timestamp |

Re-running from a saved provenance:

```python
prov = json.load(open("results/run1/provenance.json"))
cfg_dict = prov["config"]          # derived values (slot_duration_s) are accepted back
res = Simulator(load_scenario(cfg_dict), seed=prov["rng"]["master_seed"]).run(...)
```

A `dirty: true` git flag means that the code differed from the commit. For publishable
results, commit first, or archive the diff next to the results.

## Checklist for a paper

* Fix and report the seeds. Use ≥ 5 drops for CDFs at the 5th percentile.
* Report the VektorRAN version and commit (`provenance.json`).
* Publish the scenario YAML files. Thanks to `extends`, they are short.
* Report warm-up: the PF average needs a few × `mac.tc_slots` slots.
* Compare variants on the same seeds and report paired confidence intervals.
