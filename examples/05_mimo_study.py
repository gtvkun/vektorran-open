"""Tutorial 5 — MIMO study: SISO vs 4T2R SU-MIMO vs MU-MIMO on the 3GPP UMa layout.

Variants (same seed, so the same deployment and large-scale channel):

* ``siso``   — catalog 3gpp_uma (1 port);
* ``su_mimo`` — catalog 3gpp_uma_mimo (4T2R, Type I codebook, rank <= 2, RI/PMI/CQI CSI, LMMSE);
* ``mu_mimo`` — 3gpp_uma_mimo with the ``mu_sus`` scheduler (semi-orthogonal user selection);
* ``su_mimo_rank1`` — 3gpp_uma_mimo limited to one layer (beamforming gain only).

The mean number of layers per scheduled UE and the number of co-scheduled UEs per RB are
collected with an observer (a callable that receives every SlotReport).

    python examples/05_mimo_study.py            # 200 slots per variant
    python examples/05_mimo_study.py --quick    # 7 sites, 20 slots

PT-BR: Tutorial 5 — estudo MIMO: SISO vs SU-MIMO 4T2R vs MU-MIMO no layout 3GPP UMa.

Variantes (mesma semente, portanto mesma implantação e mesmo canal de grande escala):

* ``siso`` — 3gpp_uma do catálogo (1 porta);
* ``su_mimo`` — 3gpp_uma_mimo do catálogo (4T2R, codebook Type I, rank <= 2, CSI RI/PMI/CQI, LMMSE);
* ``mu_mimo`` — 3gpp_uma_mimo com o escalonador ``mu_sus`` (seleção de usuários semi-ortogonais);
* ``su_mimo_rank1`` — 3gpp_uma_mimo limitado a uma camada (apenas ganho de conformação de feixe).

O número médio de camadas por UE escalonado e o número de UEs co-escalonados por RB são coletados com um
observador (um callable que recebe todo SlotReport). Comandos de exemplo acima.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from vektorran import Simulator

VARIANTS: dict[str, tuple[str, dict]] = {
    "siso": ("3gpp_uma", {}),
    "su_mimo_rank1": ("3gpp_uma_mimo", {"phy.max_layers": 1}),
    "su_mimo": ("3gpp_uma_mimo", {}),
    "mu_mimo": ("3gpp_uma_mimo", {"mac.scheduler": "mu_sus"}),
}
METRICS = ["mean_ue_tput_mbps", "p5_ue_tput_mbps", "mean_cell_tput_mbps", "mean_effective_sinr_db", "bler"]


class LayerStats:
    """Observer: mean layers per scheduled UE and scheduled UEs per used RB.

    PT-BR: Observador: média de camadas por UE escalonado e de UEs escalonados por RB usado.
    """

    def __init__(self) -> None:
        self.layers, self.n_sched, self.rb_used, self.ue_rb = 0.0, 0.0, 0.0, 0.0

    def __call__(self, report) -> None:
        sched = np.asarray(report.ue["scheduled"], dtype=bool)
        self.layers += float(np.asarray(report.ue["layers"])[sched].sum())
        self.n_sched += float(sched.sum())
        self.rb_used += float(np.asarray(report.cell["rb_used"]).sum())
        self.ue_rb += float(np.asarray(report.ue["n_rb"]).sum())

    def summary(self) -> dict[str, float]:
        return {
            "layers_per_sched_ue": self.layers / max(self.n_sched, 1.0),
            "ues_per_used_rb": self.ue_rb / max(self.rb_used, 1.0),
        }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slots", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    n = min(a.slots, 20) if a.quick else a.slots
    common = {"deployment.params.n_rings": 1} if a.quick else {}

    cols = ["variant", *METRICS, "layers_per_sched_ue", "ues_per_used_rb", "slots_per_s"]
    print(f"{n} slots, seed {a.seed}\n")
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for v in [x.strip() for x in a.variants.split(",") if x.strip()]:
        scenario, ov = VARIANTS[v]
        sim = Simulator(scenario, seed=a.seed, overrides={**common, **ov})
        stats = LayerStats()
        sim.add_observer(stats)
        t0 = time.perf_counter()
        res = sim.run(n)
        row = {"variant": v, **res.summary, **stats.summary(), "slots_per_s": n / (time.perf_counter() - t0)}
        print("| " + " | ".join(row[c] if isinstance(row[c], str) else f"{row[c]:.3f}" for c in cols) + " |")


if __name__ == "__main__":
    main()
