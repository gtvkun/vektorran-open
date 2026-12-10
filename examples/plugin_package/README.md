# vektorran-demo-plugin

Minimal external plugin package for [VektorRAN](https://github.com/gtvkun/vektorran-open).
It ships two components through the `vektorran.<kind>` entry points:

| kind | name | what |
|---|---|---|
| scheduler | `pf_min_rate` | proportional fair with a boost for UEs below a minimum average rate |
| pathloss | `close_in` | close-in free-space reference distance (CI) model, PL = FSPL(1 m) + 10·n·log10(d) |

```bash
pip install ./examples/plugin_package
vektor catalog scheduler
vektor test scheduler pf_min_rate
vektor compare --scenario minimal_dense --schedulers proportional_fair,pf_min_rate --slots 300
pytest examples/plugin_package/tests
```

See `docs/howto/plugins.md` in the VektorRAN repository.
