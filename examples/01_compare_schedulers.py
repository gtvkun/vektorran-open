"""Tutorial 1 — run and compare schedulers on the 3GPP UMa scenario.

Every scheduler sees the *same* deployment, channel and traffic realisations (common random
numbers: one random stream per purpose, see docs/howto/reproducibility.md), so differences in
the table come from the scheduler only.

    python examples/01_compare_schedulers.py                    # 3gpp_uma, 300 slots
    python examples/01_compare_schedulers.py --quick            # 7 sites, 30 slots (smoke test)
    python examples/01_compare_schedulers.py --plot cdf.png     # + CDF of the UE throughput

PT-BR: Tutorial 1 — executar e comparar escalonadores no cenário 3GPP UMa.

Todo escalonador vê as *mesmas* realizações de implantação, canal e tráfego (números aleatórios comuns: um stream
aleatório por finalidade, ver docs/howto/reproducibility.md), então as diferenças na tabela vêm apenas do
escalonador. Comandos de exemplo acima (``--quick``: 7 sítios, 30 slots; ``--plot``: + CDF da vazão por UE).
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from vektorran import Simulator, load_scenario

SCHEDULERS = ["round_robin", "proportional_fair", "max_ci", "bet"]
METRICS = ["mean_ue_tput_mbps", "p5_ue_tput_mbps", "p50_ue_tput_mbps", "mean_cell_tput_mbps", "jain_index", "bler"]


def main(argv: list[str] | None = None) -> list[dict]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="3gpp_uma")
    ap.add_argument("--schedulers", default=",".join(SCHEDULERS))
    ap.add_argument("--slots", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--quick", action="store_true", help="1 ring (7 sites) and 30 slots")
    ap.add_argument("--csv", type=Path, default=None, help="write the table as CSV")
    ap.add_argument("--plot", type=Path, default=None, help="save a CDF of the per-UE throughput (matplotlib)")
    a = ap.parse_args(argv)

    overrides = {"results.record": a.plot is not None}
    n_slots = a.slots
    if a.quick:
        overrides["deployment.params.n_rings"] = 1
        n_slots = min(n_slots, 30)
    base = load_scenario(a.scenario, overrides)

    rows, tput = [], {}
    for name in [s.strip() for s in a.schedulers.split(",") if s.strip()]:
        sim = Simulator(base.with_overrides({"mac.scheduler": name}), seed=a.seed)
        t0 = time.perf_counter()
        res = sim.run(n_slots)
        rows.append(
            {
                "scheduler": name,
                **{m: res.summary.get(m, float("nan")) for m in METRICS},
                "wall_s": time.perf_counter() - t0,
            }
        )
        if res.dataset is not None:
            duration_s = float(res.dataset.sizes["slot"]) * sim.info.slot_duration_s
            tput[name] = res.dataset["ue_served_bits"].sum("slot").values / duration_s / 1e6

    print(f"scenario {base.name}: {sim.info.n_cells} cells, {sim.info.n_ues} UEs, {n_slots} slots, seed {a.seed}\n")
    cols = ["scheduler", *METRICS, "wall_s"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(r[c] if isinstance(r[c], str) else f"{r[c]:.3f}" for c in cols) + " |")

    if a.csv:
        a.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(a.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {a.csv}")
    if a.plot and tput:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        for name, x in tput.items():
            xs = np.sort(x)
            ax.plot(xs, np.arange(1, xs.size + 1) / xs.size, label=name)
        ax.set_xlabel("UE throughput [Mbit/s]")
        ax.set_ylabel("CDF")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(a.plot, dpi=120)
        print(f"wrote {a.plot}")
    return rows


if __name__ == "__main__":
    main()
