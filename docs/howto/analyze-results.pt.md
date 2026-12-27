# Guia: analisar resultados com xarray

**Script:** `examples/analyze_results.py`

## O que uma execução produz

`Simulator.run(n)` devolve um objeto `Results`:

| atributo | tipo | conteúdo |
|---|---|---|
| `summary` | `dict[str, float]` | métricas dos observadores configurados em `metrics:` (`mean_ue_tput_mbps`, `p5_ue_tput_mbps`, `jain_index`, `bler`, estatísticas de HO, ...) |
| `dataset` | `xarray.Dataset` ou `None` | arrays por slot, quando `results.record: true` |
| `provenance` | `dict` | configuração, linhagem, componentes, sementes, versões, git (veja [reprodutibilidade](reproducibility.pt.md)) |

`results.save(dir, formats=("netcdf", "parquet"))` grava `summary.json`, `provenance.json`,
`results.nc` e, com `parquet`, `ue.parquet` / `cell.parquet` (requer o extra `io`). A CLI faz o
mesmo com `vektor run ... --out dir --format netcdf,parquet`.

## O conjunto de dados (conjunto de dados)

```text
Dimensions:  (slot: 500, ue: 210, cell: 21)
Coordinates:
  * slot     (slot) int64      0 1 2 ...
    t_s      (slot) float64    0.0 0.001 ...
  * ue       (ue) int64        0 1 2 ...
    ue_x_m, ue_y_m   (ue)      posições iniciais dos UEs
  * cell     (cell) int64      0 1 2 ...
    cell_x_m, cell_y_m (cell)  posições das células
Data variables:
    ue_served_bits       (slot, ue)    bits de carga útil com ACK no slot
    ue_n_rb              (slot, ue)    RBs alocados
    ue_sinr_eff_db       (slot, ue)    SINR efetiva da transmissão (nan se não escalonado)
    ue_wideband_sinr_db  (slot, ue)
    ue_serving_cell      (slot, ue)
    cell_rb_used         (slot, cell)
    cell_served_bits     (slot, cell)
Attributes:  provenance, summary   (strings JSON)
```

Você escolhe quais campos são gravados, e com que frequência:

```yaml
results:
  record: true
  every: 10                      # um slot a cada 10 (execuções longas)
  ue_fields: [served_bits, n_rb, sinr_eff_db, wideband_sinr_db, serving_cell, buffer_bits, mcs]
  cell_fields: [rb_used, served_bits]
```

Qualquer array `[U]` / `[C]` do `SlotReport` (`report.ue[...]`, `report.cell[...]`) pode ser
gravado. Veja [Interfaces](../INTERFACES.pt.md).

## Análises típicas

```python
import xarray as xr

ds = xr.load_dataset("results/run1/results.nc")
slot_s = float(ds.t_s[1] - ds.t_s[0])
duration_s = ds.sizes["slot"] * slot_s

# vazão por UE [Mbit/s] e seus percentis
ue_tput = ds.ue_served_bits.sum("slot") / duration_s / 1e6
ue_tput.quantile([0.05, 0.5, 0.95])

# descartar um período de aquecimento (por exemplo, os primeiros 200 slots)
steady = ds.isel(slot=slice(200, None))

# utilização de RBs por célula
util = (ds.cell_rb_used / ds.cell_rb_used.max()).mean("slot")

# série temporal da vazão do sistema em janelas de 10 slots
ts = ds.cell_served_bits.sum("cell").coarsen(slot=10, boundary="trim").sum() / (10 * slot_s) / 1e6

# agrupar pela célula servidora
serving = ds.ue_serving_cell.isel(slot=-1).rename("serving")
ds.ue_wideband_sinr_db.mean("slot").groupby(serving).mean()

# eficiência espectral por célula [bit/s/Hz] (largura de banda tirada da proveniência)
import json
prov = json.loads(ds.attrs["provenance"])
bw_hz = prov["config"]["carrier"]["bandwidth_mhz"] * 1e6
se = ds.cell_served_bits.sum("slot") / duration_s / bw_hz

# pandas
df = ds[["ue_served_bits", "ue_n_rb"]].to_dataframe()
```

## Várias execuções juntas

Dê a cada execução sua própria coordenada e concatene-as. É o que se faz ao comparar
escalonadores à mão:

```python
runs = {}
for s in ["round_robin", "proportional_fair"]:
    res = Simulator("minimal_dense", seed=1, overrides={"mac.scheduler": s, "results.record": True}).run(500)
    runs[s] = res.dataset
all_ds = xr.concat(list(runs.values()), dim="scheduler").assign_coords(scheduler=list(runs))
(all_ds.ue_served_bits.sum("slot") / 0.5 / 1e6).quantile(0.05, dim="ue")   # vazão 5 % por escalonador
```

`vektor compare --out table.nc` e `vektor sweep --out table.nc` gravam as tabelas-resumo de
estudos com várias sementes em NetCDF (ou `.csv`, `.md`, `.json`), com uma entrada por variante
e semente.

## Análise ao vivo durante uma execução

Para grandezas que o conjunto de dados não guarda (atrasos por pacote, eventos de HARQ, eventos de
handover), use um **observador**: um chamável `f(report)` ou um objeto com `on_slot(report)` e,
opcionalmente, `on_reset(sim)`. Leia os componentes depois da execução, por exemplo
`sim.traffic.stats()` ou `sim.traffic.summary_by_group()`. Veja o
[Tutorial 4](../tutorials/04-qos-study.pt.md) e o [Tutorial 5](../tutorials/05-mimo.pt.md).

```python
served_per_slot = []
sim.add_observer(lambda rep: served_per_slot.append(rep.cell["served_bits"].sum()))
```
