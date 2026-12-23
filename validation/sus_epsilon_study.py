"""Sensitivity of the MU-MIMO ``mu_sus`` scheduler to the semi-orthogonality threshold ε
(docs/specs/schedulers.md §5, docs/standards_check.md item 67).

ε has no standardized value: Yoo & Goldsmith (IEEE JSAC 24(3), 2006) introduce it as a free
design parameter (their α) and later work (e.g. Wang, Samarasinghe, Evans, arXiv:1412.0883)
shows that the best value depends on the number of antennas, users and the SNR. This script
sweeps ε on ``3gpp_uma_mimo`` (4T2R, Type I PMI beams, PF base scheduler, one ring of sites)
and reports cell throughput, 5th-percentile UE throughput, Jain index and the share of
allocated RBs that carry two or more co-scheduled UEs, against the SU-MIMO baseline.

    python validation/sus_epsilon_study.py                       # 3 seeds x 200 slots
    python validation/sus_epsilon_study.py --seeds 1 --slots 60  # quick look

PT-BR: Sensibilidade do escalonador MU-MIMO ``mu_sus`` ao limiar de semi-ortogonalidade ε
(docs/specs/schedulers.md §5, docs/standards_check.md item 67).

ε não tem valor padronizado: Yoo & Goldsmith (IEEE JSAC 24(3), 2006) o introduzem como parâmetro livre de
projeto (o α deles) e trabalhos posteriores (p.ex. Wang, Samarasinghe, Evans, arXiv:1412.0883) mostram que o
melhor valor depende do número de antenas, de usuários e da SNR. Este script varre ε no ``3gpp_uma_mimo``
(4T2R, feixes PMI Type I, escalonador base PF, um anel de sites) e reporta a vazão de célula, a vazão do UE no
percentil 5, o índice de Jain e a fração de RBs alocados com dois ou mais UEs coescalonados, contra a linha de
base SU-MIMO (comandos acima).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results" / "sus_epsilon"
EPSILONS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8)
BASE = {"deployment.params.n_rings": 1, "deployment.params.ue_per_cell": 10, "results.record": False}


def run(epsilon: float | None, seed: int, slots: int) -> dict[str, float]:
    """One run: ``epsilon=None`` is the SU-MIMO PF baseline.

    PT-BR: Uma execução: ``epsilon=None`` é a linha de base SU-MIMO PF.
    """
    from vektorran import Simulator

    ov = dict(BASE)
    if epsilon is not None:
        ov["mac.scheduler"] = {"name": "mu_sus", "params": {"epsilon": float(epsilon)}}
    sim = Simulator("3gpp_uma_mimo", seed=seed, overrides=ov)
    rb_alloc = rb_mu = 0
    for _ in range(slots):
        ctx = sim.begin_slot()
        alloc = sim.scheduler.allocate(ctx)
        rb_alloc += int((np.asarray(alloc.rb_owner) >= 0).sum())
        if alloc.rb_users is not None:
            rb_mu += int(((np.asarray(alloc.rb_users) >= 0).sum(axis=2) >= 2).sum())
        sim.end_slot(alloc)
    s = sim.summary()
    return {
        "cell_tput_mbps": float(s["mean_cell_tput_mbps"]),
        "p5_ue_tput_mbps": float(s["p5_ue_tput_mbps"]),
        "jain": float(s["jain_index"]),
        "bler": float(s["bler"]),
        "mu_rb_share": rb_mu / max(rb_alloc, 1),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--slots", type=int, default=200)
    ap.add_argument("--out", type=Path, default=OUT / "sus_epsilon.csv")
    a = ap.parse_args(argv)
    rows = []
    for eps in (None, *EPSILONS):
        runs = [run(eps, 1 + s, a.slots) for s in range(a.seeds)]
        row: dict[str, object] = {"epsilon": "SU" if eps is None else eps}
        for k in runs[0]:
            row[k] = round(float(np.mean([r[k] for r in runs])), 4)
        for k in runs[0]:
            # spread over the seeds (sample std) / PT: dispersão entre as sementes (desvio-padrão amostral)
            row[f"{k}_std"] = round(float(np.std([r[k] for r in runs], ddof=1)) if len(runs) > 1 else 0.0, 4)
        rows.append(row)
        print(", ".join(f"{k}={v}" for k, v in row.items()), flush=True)
    base = rows[0]
    for row in rows:
        # relative gain over SU-MIMO / PT: ganho relativo sobre o SU-MIMO
        row["cell_gain_pct"] = round(100.0 * (float(row["cell_tput_mbps"]) / float(base["cell_tput_mbps"]) - 1.0), 2)
        row["p5_gain_pct"] = round(100.0 * (float(row["p5_ue_tput_mbps"]) / float(base["p5_ue_tput_mbps"]) - 1.0), 2)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out} (seeds={a.seeds}, slots={a.slots})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
