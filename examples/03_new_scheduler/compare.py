"""Tutorial 3 — compare the new ``pf_delay`` scheduler with its parent and with M-LWDF.

``pf_delay/`` was generated with

    vektor new scheduler --from proportional_fair --name pf_delay --dir examples/03_new_scheduler

and then edited (metric + two parameters + one extra unit test). This script imports the plugin
file, sweeps its ``weight`` parameter and compares it on the loaded QoS scenario of tutorial 4.

    python examples/03_new_scheduler/compare.py            # 600 slots per run
    python examples/03_new_scheduler/compare.py --quick    # 40 slots

PT-BR: Tutorial 3 — comparar o novo escalonador ``pf_delay`` com o seu pai e com o M-LWDF.

``pf_delay/`` foi gerado com o comando ``vektor new`` mostrado acima e depois editado (métrica + dois
parâmetros + um teste unitário extra). Este script importa o arquivo do plugin, varre o seu parâmetro ``weight``
e o compara no cenário de QoS carregado do tutorial 4 (600 slots por execução; ``--quick``: 40 slots).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from vektorran import Simulator, load_scenario
from vektorran.core.registry import import_path

HERE = Path(__file__).resolve().parent
import_path(HERE / "pf_delay" / "pf_delay.py")  # registers scheduler/pf_delay / PT: registra scheduler/pf_delay

VARIANTS = {
    "proportional_fair": {"name": "proportional_fair"},
    "mlwdf": {"name": "mlwdf"},
    "pf_delay w=0 (= PF)": {"name": "pf_delay", "params": {"weight": 0.0}},
    "pf_delay w=4": {"name": "pf_delay", "params": {"weight": 4.0}},
    "pf_delay w=20, gamma=2": {"name": "pf_delay", "params": {"weight": 20.0, "gamma": 2.0}},
}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default=str(HERE.parent / "04_qos" / "qos_loaded.yaml"))
    ap.add_argument("--slots", type=int, default=600)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    n = min(a.slots, 40) if a.quick else a.slots
    cfg = load_scenario(a.scenario)

    print(f"scenario {cfg.name}, {n} slots, seed {a.seed}\n")
    print("| scheduler | VoIP p95 delay ms | video p95 delay ms | FTP goodput Mbit/s | mean UE tput Mbit/s | Jain |")
    print("|---|---|---|---|---|---|")
    for label, spec in VARIANTS.items():
        sim = Simulator(cfg.with_overrides({"mac.scheduler": spec}), seed=a.seed)
        res = sim.run(n)
        g = sim.traffic.summary_by_group(duration_s=n * sim.info.slot_duration_s)
        print(
            f"| {label} | {1e3 * g['voip']['delay_p95_s']:.1f} | {1e3 * g['video']['delay_p95_s']:.1f} | "
            f"{g['ftp'].get('goodput_bps', 0.0) / 1e6:.2f} | {res.summary['mean_ue_tput_mbps']:.3f} | "
            f"{res.summary['jain_index']:.3f} |"
        )


if __name__ == "__main__":
    main()
