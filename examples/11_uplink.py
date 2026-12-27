"""Tutorial 11 — Uplink: fractional power control sweep (P0, α) and a TDD DL+UL run.

Part 1 runs the catalog scenario ``3gpp_uma_ul`` (FDD UL, full buffer, PF) for a grid of
open-loop power-control parameters of TS 38.213 §7.1.1 and prints, per (α, P0), the UL average
spectral efficiency per cell and the 5th-percentile user spectral efficiency (ITU-R M.2412
§7.1), the mean PUSCH SINR, the interference over thermal and the fraction of transmissions at
P_CMAX. Part 2 runs ``3gpp_uma_tdd`` (DDDSU, both links) and prints the DL and UL results.

    python examples/11_uplink.py                 # 57 cells, 400 slots, 2 seeds per point
    python examples/11_uplink.py --quick         # 21 cells, 40 slots, 1 seed, 3 points
    python examples/11_uplink.py --workers 2     # parallel points (processes)

PT-BR: Tutorial 11 — Enlace de subida (UL): varredura do controle de potência fracionário (P0, α) e uma execução TDD
DL+UL.

A parte 1 executa o cenário do catálogo ``3gpp_uma_ul`` (UL FDD, buffer cheio, PF) para uma grade de parâmetros do
controle de potência em malha aberta da TS 38.213 §7.1.1 e imprime, por (α, P0), a eficiência espectral média de
UL por célula e a eficiência espectral do usuário no 5º percentil (ITU-R M.2412 §7.1), a SINR média do PUSCH, a
interferência sobre o térmico e a fração de transmissões em P_CMAX. A parte 2 executa ``3gpp_uma_tdd`` (DDDSU, os
dois enlaces) e imprime os resultados de DL e de UL. Comandos de exemplo acima.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from vektorran import Simulator

#: (alpha, P0 [dBm]) grid: full compensation and two fractional settings.
# PT: grade (alfa, P0 [dBm]): compensação total e dois ajustes fracionários.
GRID: list[tuple[float, float]] = [
    (1.0, -110.0), (1.0, -106.0), (1.0, -102.0), (1.0, -98.0),
    (0.8, -95.0), (0.8, -91.0), (0.8, -87.0), (0.8, -83.0), (0.8, -79.0),
    (0.6, -80.0), (0.6, -74.0), (0.6, -68.0), (0.6, -62.0),
]  # fmt: skip
QUICK_GRID: list[tuple[float, float]] = [(1.0, -106.0), (0.8, -87.0), (0.6, -68.0)]
KEYS = ["ul_avg_se_bps_hz", "ul_p5_user_se_bps_hz", "ul_mean_sinr_eff_db", "ul_mean_iot_db", "ul_power_limited_frac",
        "ul_initial_bler"]  # fmt: skip


def run_point(args: tuple[float, float, int, int, dict]) -> dict[str, float]:
    """One (α, P0, seed) run of ``3gpp_uma_ul``.

    PT-BR: Uma execução (α, P0, semente) de ``3gpp_uma_ul``.
    """
    alpha, p0, seed, n_slots, common = args
    ov = {
        "results.record": False,
        "uplink.power_control.params.alpha": alpha,
        "uplink.power_control.params.p0_dbm": p0,
        **common,
    }
    sim = Simulator("3gpp_uma_ul", seed=seed, overrides=ov)
    return sim.run(n_slots).summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slots", type=int, default=400)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--workers", type=int, default=1, help="processes for part 1 (points in parallel)")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    grid = QUICK_GRID if a.quick else GRID
    n = min(a.slots, 40) if a.quick else a.slots
    seeds = 1 if a.quick else a.seeds
    common = {"deployment.params.n_rings": 1} if a.quick else {}

    # part 1: power-control sweep / PT: parte 1: varredura do controle de potência
    t0 = time.time()
    jobs = [(al, p0, s, n, common) for al, p0 in grid for s in range(1, seeds + 1)]
    if a.workers > 1:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            res = list(ex.map(run_point, jobs))
    else:
        res = [run_point(j) for j in jobs]
    print(f"Part 1: 3gpp_uma_ul, {n} slots x {seeds} seed(s) per point ({time.time() - t0:.0f} s)")
    print("alpha  P0_dBm  " + "  ".join(f"{k:>22s}" for k in KEYS))
    for i, (al, p0) in enumerate(grid):
        rows = res[i * seeds : (i + 1) * seeds]
        vals = [float(np.nanmean([r[k] for r in rows])) for k in KEYS]
        print(f"{al:5.1f}  {p0:6.0f}  " + "  ".join(f"{v:22.4f}" for v in vals))

    # part 2: TDD DDDSU with both links / PT: parte 2: TDD DDDSU com os dois enlaces
    t0 = time.time()
    ov = {"results.record": False, **common}
    s = Simulator("3gpp_uma_tdd", seed=1, overrides=ov).run(n * 2).summary
    print(f"\nPart 2: 3gpp_uma_tdd (DDDSU), {n * 2} slots ({time.time() - t0:.0f} s)")
    print(f"DL slots used: {1 - s['ul_slot_fraction']:.2f}   UL slot fraction: {s['ul_slot_fraction']:.2f}")
    print(f"DL mean UE tput {s['mean_ue_tput_mbps']:.3f} Mbit/s   p5 {s['p5_ue_tput_mbps']:.3f} Mbit/s")
    print(f"UL mean UE tput {s['ul_mean_ue_tput_mbps']:.3f} Mbit/s   p5 {s['ul_p5_ue_tput_mbps']:.3f} Mbit/s")
    print(f"UL tx power p50 {s['ul_tx_power_p50_dbm']:.2f} dBm   PHR p50 {s['ul_phr_p50_db']:.2f} dB")


if __name__ == "__main__":
    main()
