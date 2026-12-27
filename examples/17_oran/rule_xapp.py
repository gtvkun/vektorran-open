"""Tutorial 17 — a rule-based xApp on the O-RAN-style near-RT RIC (docs/specs/oran.md).

Runs ``drl_slicing`` (eMBB FTP3 overload + URLLC with a 5 ms delay budget, slice shares set by the
``external`` allocator) three times:

1. baseline — no RIC, the slices keep equal shares;
2. custom xApp — ``UrllcGuard`` below, written in a few lines and attached with ``NearRtRic.attach``: every
   period it reads the KPM slice report and gives URLLC a larger PRB share in the cells where its maximum HOL
   delay exceeds half of the budget;
3. built-in xApp from YAML — the catalog scenario ``oran_slicing`` (``oran:`` section, xApp
   ``slice_delay_balancer``, 20 ms period, 2-slot control delay).

    python examples/17_oran/rule_xapp.py            # 21 cells, 2000 slots (1 s) per run
    python examples/17_oran/rule_xapp.py --quick    # 3 cells, 400 slots (smoke test)

PT-BR: Tutorial 17 — um xApp baseado em regras no RIC near-RT no estilo O-RAN (docs/specs/oran.md).

Executa ``drl_slicing`` (sobrecarga eMBB FTP3 + URLLC com orçamento de atraso de 5 ms, frações das fatias
definidas pelo alocador ``external``) três vezes:

1. referência — sem RIC, as fatias mantêm frações iguais;
2. xApp próprio — ``UrllcGuard`` abaixo, escrito em poucas linhas e anexado com ``NearRtRic.attach``: a cada
   período ele lê o relatório KPM das fatias e aumenta a fração de PRBs do URLLC nas células em que o seu atraso
   HOL máximo passa da metade do orçamento;
3. xApp embutido a partir do YAML — o cenário de catálogo ``oran_slicing`` (seção ``oran:``, xApp
   ``slice_delay_balancer``, período de 20 ms, atraso de controle de 2 slots).

Comandos de exemplo acima.
"""

from __future__ import annotations

import argparse

import numpy as np

from vektorran import Simulator
from vektorran.oran import NearRtRic, SliceQuotaControl, XApp


class UrllcGuard(XApp):
    """Raise the URLLC share of a cell while its HOL delay is above half of the budget, else lower it.

    PT-BR: Aumenta a fração do URLLC numa célula enquanto o seu atraso HOL passa da metade do orçamento; senão a
    reduz.
    """

    def start(self, node):
        subs = super().start(node)
        self.u = node.slice_names.index("urllc")
        self.budget = node.slice_delay_budget_s[self.u]
        self.share = np.full(node.n_cells, 0.5)  # URLLC share per cell / PT: fração do URLLC por célula
        return subs

    def on_report(self, report):
        hol = report.mean("slice")["hol_delay_max_s"][:, self.u]  # [C]
        up = hol > 0.5 * self.budget
        self.share = np.clip(self.share + np.where(up, 0.1, -0.05), 0.2, 0.7)

    def control(self):
        return [SliceQuotaControl((1.0 - s, s), cell=c) for c, s in enumerate(self.share)]


def run(scenario: str, n: int, seed: int, overrides: dict, xapp: XApp | None = None) -> dict:
    sim = Simulator(scenario, seed=seed, overrides=overrides)
    if xapp is not None:
        NearRtRic.attach(sim, [xapp], control_delay_slots=2)
    s = sim.run(n).summary
    return {
        "urllc_viol": s["slice_urllc_sla_violation_rate"],
        "urllc_hol_ms": s["slice_urllc_hol_delay_ms"],
        "embb_mbps": s["slice_embb_tput_mbps"],
        "controls": len(sim.ric.applied) if sim.ric is not None else 0,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slots", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    n = min(a.slots, 400) if a.quick else a.slots
    ov = {"deployment": {"params": {"n_rings": 0}}} if a.quick else {}
    print(f"drl_slicing, {n} slots, seed {a.seed}{' (3 cells)' if a.quick else ''}\n")
    rows = {
        "baseline (equal shares)": run("drl_slicing", n, a.seed, ov),
        "custom xApp (UrllcGuard, 20 ms)": run("drl_slicing", n, a.seed, ov, UrllcGuard({"period_ms": 20.0})),
        "built-in xApp (oran_slicing YAML)": run("oran_slicing", n, a.seed, ov),
    }
    print("| run | URLLC SLA violation | URLLC HOL [ms] | eMBB [Mbit/s] | controls applied |")
    print("|---|---|---|---|---|")
    for name, r in rows.items():
        print(f"| {name} | {r['urllc_viol']:.3f} | {r['urllc_hol_ms']:.2f} | {r['embb_mbps']:.1f} | {r['controls']} |")


if __name__ == "__main__":
    main()
