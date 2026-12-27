"""How-to — analyse results with xarray (docs/howto/analyze-results.md).

Runs a scenario with per-slot recording, saves it (NetCDF + JSON), reopens the file and computes
typical quantities: per-UE throughput and its CDF percentiles, per-cell RB utilisation, a time
series, a group-by over the serving cell, and a pandas table.

    python examples/analyze_results.py                       # minimal_dense, 500 slots
    python examples/analyze_results.py --scenario 3gpp_uma --slots 200 --out results/uma

PT-BR: How-to — analisar resultados com xarray (docs/howto/analyze-results.md).

Executa um cenário com gravação por slot, salva-o (NetCDF + JSON), reabre o arquivo e calcula grandezas
típicas: vazão por UE e percentis da sua CDF, utilização de RBs por célula, uma série temporal, um group-by sobre
a célula servidora e uma tabela pandas. Comandos de exemplo acima.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import xarray as xr

from vektorran import Simulator


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="minimal_dense")
    ap.add_argument("--slots", type=int, default=500)
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: a temporary folder)")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    n = min(a.slots, 50) if a.quick else a.slots

    # 1. Run with per-slot recording (results.record) and save.
    # PT: 1. Executa com gravação por slot (results.record) e salva.
    sim = Simulator(a.scenario, seed=1, overrides={"results.record": True})
    res = sim.run(n)
    out = a.out or Path(tempfile.mkdtemp(prefix="vektorran_"))
    written = res.save(out)  # summary.json, provenance.json, results.nc
    print("wrote", {k: str(v) for k, v in written.items()})

    # 2. Reopen the NetCDF file (any later session can do this).
    # PT: 2. Reabre o arquivo NetCDF (qualquer sessão posterior pode fazer isto).
    ds = xr.load_dataset(written["netcdf"])
    print(ds)
    slot_s = float(ds["t_s"][1] - ds["t_s"][0])
    duration_s = ds.sizes["slot"] * slot_s

    # 3. Per-UE throughput [Mbit/s] and its percentiles.
    # PT: 3. Vazão por UE [Mbit/s] e os seus percentis.
    ue_tput = ds["ue_served_bits"].sum("slot") / duration_s / 1e6
    q = ue_tput.quantile([0.05, 0.5, 0.95]).values
    print(f"\nUE throughput p5/p50/p95 = {q[0]:.3f} / {q[1]:.3f} / {q[2]:.3f} Mbit/s")

    # 4. Per-cell RB utilisation and cell throughput.
    # PT: 4. Utilização de RBs e vazão por célula.
    n_rb = sim.info.n_rb
    util = (ds["cell_rb_used"] / n_rb).mean("slot")
    cell_tput = ds["cell_served_bits"].sum("slot") / duration_s / 1e6
    print(f"RB utilisation: mean {float(util.mean()):.2f}, min {float(util.min()):.2f}")
    print(f"cell throughput: mean {float(cell_tput.mean()):.2f} Mbit/s")

    # 5. Time series: system throughput in windows of 10 slots.
    # PT: 5. Série temporal: vazão do sistema em janelas de 10 slots.
    ts = ds["cell_served_bits"].sum("cell").coarsen(slot=10, boundary="trim").sum() / (10 * slot_s) / 1e6
    print("system throughput per 10-slot window [Mbit/s]:", np.round(ts.values[:5], 1), "...")

    # 6. Group-by: mean wideband SINR of the UEs of each serving cell (last slot's association).
    # PT: 6. Group-by: SINR de banda larga média dos UEs de cada célula servidora (associação do último slot).
    serving = ds["ue_serving_cell"].isel(slot=-1)
    sinr_by_cell = ds["ue_wideband_sinr_db"].mean("slot").groupby(serving.rename("serving")).mean()
    print("mean wideband SINR by serving cell [dB]:", np.round(sinr_by_cell.values[:6], 1), "...")

    # 7. Metadata travels with the file.
    # PT: 7. Os metadados viajam com o arquivo.
    prov = json.loads(ds.attrs["provenance"])
    print(f"\nscenario {prov['scenario']} lineage {prov['lineage']}, seed {prov['rng']['master_seed']}")

    # 8. pandas (optional): long table of the per-UE variables.
    # PT: 8. pandas (opcional): tabela longa das variáveis por UE.
    try:
        df = ds[["ue_served_bits", "ue_n_rb", "ue_wideband_sinr_db"]].to_dataframe()
        print(df.groupby("ue").mean().describe().loc[["mean", "50%"]])
    except ImportError:
        print("(install pandas for DataFrame export)")


if __name__ == "__main__":
    main()
