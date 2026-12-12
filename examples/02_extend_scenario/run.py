"""Tutorial 2 — create scenarios by extending a catalog scenario (YAML ``extends``).

    python examples/02_extend_scenario/run.py            # 400 slots per scenario
    python examples/02_extend_scenario/run.py --quick    # 30 slots

Equivalent CLI:
    vektor run examples/02_extend_scenario/uma_small_ftp.yaml --show-config
    vektor run examples/02_extend_scenario/uma_small_ftp_40mhz.yaml --slots 400

PT-BR: Tutorial 2 — criar cenários estendendo um cenário do catálogo (``extends`` no YAML).

Comandos de exemplo e a CLI equivalente acima (400 slots por cenário; ``--quick``: 30 slots).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from vektorran import Simulator, load_scenario

HERE = Path(__file__).resolve().parent
FILES = ["uma_small_ftp.yaml", "uma_small_ftp_40mhz.yaml"]
METRICS = ["mean_ue_tput_mbps", "p5_ue_tput_mbps", "mean_cell_tput_mbps", "jain_index"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=400)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    n = min(a.slots, 30) if a.quick else a.slots

    for f in FILES:
        cfg = load_scenario(HERE / f)
        print(f"== {cfg.name}")
        print("   lineage:  " + " -> ".join(x if x.startswith("catalog:") else Path(x).name for x in cfg.lineage))
        print(f"   carrier:  {cfg.carrier.bandwidth_mhz} MHz -> {cfg.carrier.n_rb} PRB")
        print(f"   traffic:  {cfg.traffic.name} {cfg.traffic.params}")
        print(f"   scheduler: {cfg.mac.scheduler.name} {cfg.mac.scheduler.params}")
        print(f"   fading (inherited): {cfg.channel.fading.name}")
        res = Simulator(cfg).run(n)
        print("   " + ", ".join(f"{m}={res.summary[m]:.3f}" for m in METRICS))
        # The inheritance chain is stored with every result:
        # PT: A cadeia de herança é guardada com todo resultado:
        assert res.provenance["lineage"] == cfg.lineage


if __name__ == "__main__":
    main()
