"""Tutorial 6 — mobility and handover study: sweep the A3 time-to-trigger (TTT).

Starts from the catalog scenario 3gpp_uma_mobility (30/60/120 km/h straight-line mobility,
event-A3 handover with L3 filtering, RLF and handover statistics per speed group) on a smaller
layout (7 sites, 5 UEs per sector) and sweeps ``rrm.handover.params.ttt_ms``. Short TTTs cause
more handovers and ping-pongs; long TTTs cause late handovers and radio link failures.

    python examples/06_mobility_handover.py                # 4000 slots (2 s) per TTT value
    python examples/06_mobility_handover.py --quick        # 100 slots (smoke test)
    python examples/06_mobility_handover.py --ttt 0,80,320,1280 --slots 10000

PT-BR: Tutorial 6 — estudo de mobilidade e handover: varredura do time-to-trigger (TTT) do A3.

Parte do cenário 3gpp_uma_mobility do catálogo (mobilidade retilínea a 30/60/120 km/h, handover por evento A3
com filtragem L3, RLF e estatísticas de handover por grupo de velocidade) num layout menor (7 sítios, 5 UEs por
setor) e varre ``rrm.handover.params.ttt_ms``. TTTs curtos causam mais handovers e ping-pongs; TTTs longos causam
handovers tardios e falhas de enlace de rádio. Comandos de exemplo acima.
"""

from __future__ import annotations

import argparse

from vektorran import Simulator

METRICS = [
    "ho_rate_per_ue_per_s",
    "pingpong_ratio",
    "rlf_rate_per_ue_per_s",
    "interrupted_fraction",
    "ho_rate_per_ue_per_s_g0",
    "ho_rate_per_ue_per_s_g2",
    "mean_ue_tput_mbps",
]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ttt", default="40,160,640", help="comma list of TTT values [ms] (TS 38.331 values)")
    ap.add_argument("--a3-offset", type=float, default=3.0, help="a3-Offset [dB]")
    ap.add_argument("--slots", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    n = min(a.slots, 100) if a.quick else a.slots
    base = {
        "deployment.params.n_rings": 1,
        "deployment.params.ue_per_cell": 5,
        "rrm.handover.params.a3_offset_db": a.a3_offset,
    }

    print(f"3gpp_uma_mobility (7 sites), {n} slots, a3-Offset {a.a3_offset} dB, seed {a.seed}")
    print("groups: g0 = 30 km/h, g1 = 60 km/h, g2 = 120 km/h\n")
    cols = ["ttt_ms", *METRICS]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for ttt in [int(x) for x in a.ttt.split(",") if x.strip()]:
        sim = Simulator("3gpp_uma_mobility", seed=a.seed, overrides={**base, "rrm.handover.params.ttt_ms": ttt})
        s = sim.run(n).summary
        print(f"| {ttt} | " + " | ".join(f"{s.get(m, float('nan')):.3f}" for m in METRICS) + " |")


if __name__ == "__main__":
    main()
