# Tutorial 2 — Create a scenario by extending one

**Goal:** build your own scenario without copying a whole configuration. You inherit from a
catalog scenario with `extends:` and write only what changes. Then you chain a second level
of inheritance.

**Files:** `examples/02_extend_scenario/uma_small_ftp.yaml`, `uma_small_ftp_40mhz.yaml`, `run.py`

## 1. Generate the skeleton (optional)

```bash
vektor new scenario --from 3gpp_uma --name uma_small_ftp --dir my_scenarios \
    --set deployment.params.n_rings=1 --set mac.scheduler=alpha_fair \
    --description "3gpp_uma reduced to 7 sites"
```

This writes a YAML file with `extends: 3gpp_uma` and only the overridden keys.

## 2. The child scenario

```yaml
# examples/02_extend_scenario/uma_small_ftp.yaml
extends: 3gpp_uma
name: uma_small_ftp
description: 3gpp_uma reduced to 7 sites, FTP model 3 traffic and an alpha-fair scheduler.
simulation:
  n_slots: 1000
deployment:
  params:
    n_rings: 1          # 7 sites x 3 sectors instead of 19 x 3
    ue_per_cell: 10
traffic:
  name: ftp3            # new component name: the parameters of full_buffer are dropped
  params:
    file_size_bytes: 500000
    lambda_per_s: 2.0
mac:
  scheduler:
    name: alpha_fair
    params: {alpha: 2.0}
```

The merge rules (see `vektorran.core.config`) are:

* Mappings are merged key by key. Scalars and **lists are replaced** as a whole.
* When a component section changes its `name`, the section is replaced *entirely*, so
  `full_buffer` parameters do not leak into `ftp3`. When it keeps its name, only the given
  parameters change.
* `extends:` takes a catalog name, a path relative to the current file, or a list (merged
  left to right). `plugins:` paths are resolved relative to the file that declares them.
* Every parameter is validated against the component card. A typo like `lamda_per_s`
  fails immediately and lists the valid names.

## 3. A second level

```yaml
# examples/02_extend_scenario/uma_small_ftp_40mhz.yaml
extends: ./uma_small_ftp.yaml
name: uma_small_ftp_40mhz
carrier:
  bandwidth_mhz: 40     # n_rb derived from TS 38.101-1 Table 5.3.2-1 (106 PRB at 30 kHz)
mac:
  scheduler:
    params: {alpha: 1.0}  # same component name: only this parameter changes
```

## 4. Inspect and run

```bash
vektor run examples/02_extend_scenario/uma_small_ftp_40mhz.yaml --show-config   # resolved YAML + lineage
vektor run examples/02_extend_scenario/uma_small_ftp_40mhz.yaml --slots 400
python examples/02_extend_scenario/run.py
```

`run.py` loads both files, prints what each one inherited, runs them, and checks that the
lineage is stored in the results:

```text
== uma_small_ftp_40mhz
   lineage:  catalog:3gpp_uma -> uma_small_ftp.yaml -> uma_small_ftp_40mhz.yaml
   carrier:  40.0 MHz -> 106 PRB
   traffic:  ftp3 {... 'file_size_bytes': 500000.0, 'lambda_per_s': 2.0, ...}
   scheduler: alpha_fair {... 'alpha': 1.0, ...}
   fading (inherited): tdl
```

The `lineage` list is also written to `provenance.json` with every result. So a number in a
paper can always be traced back to the exact chain of files.

!!! note "Catalog scenarios are themselves built this way"
    `qos_mix`, `3gpp_uma_mimo`, `3gpp_uma_mobility`, `3gpp_umi`, ... all `extends: 3gpp_uma`.
    Run `vektor scenarios` to see the tree, and read their YAML in `src/vektorran/catalog/`
    as further examples.

## Next

[Tutorial 3](03-new-scheduler.md) adds a component of your own and uses it from a scenario
through `plugins:`.
