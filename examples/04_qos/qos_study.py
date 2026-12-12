"""Tutorial 4 — QoS study: per-traffic-group delay, loss and goodput, and the delay CDF.

Runs the loaded VoIP / video / FTP mix (qos_loaded.yaml, which extends the catalog scenario
qos_mix) with several schedulers and the same seed (common random numbers), then prints the
per-group QoS table of the traffic model and plots the CDF of the packet delay.

    python examples/04_qos/qos_study.py                       # 1000 slots per scheduler
    python examples/04_qos/qos_study.py --quick               # 60 slots
    python examples/04_qos/qos_study.py --plot delay_cdf.png  # + delay CDF per group
    python examples/04_qos/qos_study.py --schedulers proportional_fair,mlwdf,pf_delay \
        --plugin examples/03_new_scheduler/pf_delay/pf_delay.py

PT-BR: Tutorial 4 — estudo de QoS: atraso, perda e goodput por grupo de tráfego, e a CDF do atraso.

Executa a mistura carregada de VoIP / vídeo / FTP (qos_loaded.yaml, que estende o cenário qos_mix do catálogo)
com vários escalonadores e a mesma semente (números aleatórios comuns), depois imprime a tabela de QoS por grupo
do modelo de tráfego e plota a CDF do atraso de pacote. Comandos de exemplo acima.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from vektorran import Simulator, load_scenario
from vektorran.core.registry import import_path

HERE = Path(__file__).resolve().parent
SCHEDULERS = "proportional_fair,mlwdf,exp_rule,max_ci"


def run_one(cfg, scheduler: str, n_slots: int, seed: int):
    sim = Simulator(cfg.with_overrides({"mac.scheduler": scheduler}), seed=seed)
    res = sim.run(n_slots)
    traffic = sim.traffic  # rlc_am wrapper; exposes the API of the wrapped mix model
    # PT: wrapper rlc_am; expõe a API do modelo mix envolvido
    groups = traffic.summary_by_group(duration_s=n_slots * sim.info.slot_duration_s)
    rec = traffic.queue.rec  # one record per delivered packet: ue, delay_s, bits, arr_t, tag
    # PT: um registro por pacote entregue: ue, delay_s, bits, arr_t, tag
    group_of_ue = np.asarray(traffic.group)
    names = [s.name for s in traffic.specs]
    delays = {g: np.asarray(rec["delay_s"])[group_of_ue[np.asarray(rec["ue"])] == i] for i, g in enumerate(names)}
    return res, groups, delays


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default=str(HERE / "qos_loaded.yaml"))
    ap.add_argument("--schedulers", default=SCHEDULERS)
    ap.add_argument("--slots", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--plugin", action="append", default=[], help="extra component module/file to import")
    ap.add_argument("--plot", type=Path, default=None)
    a = ap.parse_args(argv)
    for p in a.plugin:
        import_path(p)
    n = min(a.slots, 60) if a.quick else a.slots
    cfg = load_scenario(a.scenario)

    all_delays: dict[str, dict[str, np.ndarray]] = {}
    print(f"scenario {cfg.name}, {n} slots, seed {a.seed}\n")
    print("| scheduler | group | 5QI | goodput Mbit/s | mean delay ms | p95 delay ms | PDB violation | PLR |")
    print("|---|---|---|---|---|---|---|---|")
    for s in [x.strip() for x in a.schedulers.split(",") if x.strip()]:
        _, groups, delays = run_one(cfg, s, n, a.seed)
        all_delays[s] = delays
        for g, r in groups.items():
            print(
                f"| {s} | {g} | {r['five_qi']:.0f} | {r.get('goodput_bps', 0) / 1e6:.2f} | "
                f"{1e3 * r['delay_mean_s']:.1f} | {1e3 * r['delay_p95_s']:.1f} | "
                f"{r['pdb_violation_ratio']:.3f} | {r['packet_loss_ratio']:.3f} |"
            )

    if a.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        group_names = list(next(iter(all_delays.values())))
        fig, axes = plt.subplots(1, len(group_names), figsize=(4 * len(group_names), 3.5))
        for ax, g in zip(np.atleast_1d(axes), group_names, strict=True):
            for s, d in all_delays.items():
                x = np.sort(1e3 * d[g])
                if x.size:
                    ax.plot(x, np.arange(1, x.size + 1) / x.size, label=s)
            ax.set_title(g)
            ax.set_xscale("log")
            ax.set_xlabel("packet delay [ms]")
            ax.grid(alpha=0.3)
        np.atleast_1d(axes)[0].set_ylabel("CDF")
        np.atleast_1d(axes)[-1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(a.plot, dpi=120)
        print(f"\nwrote {a.plot}")


if __name__ == "__main__":
    main()
