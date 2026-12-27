"""Tutorial 17 — a rule-based xApp on the O-RAN-style near-RT RIC (docs/specs/oran.md).

Runs ``drl_slicing`` (eMBB FTP3 overload + URLLC with a 5 ms delay budget, slice shares set by the
``external`` allocator) three times:

1. baseline — no RIC, the slices keep equal shares;
2. custom xApp — ``UrllcGuard`` below, written in a few lines and attached with ``NearRtRic.attach``: every
   period it reads the KPM slice report and gives URLLC a larger PRB share in the cells where its maximum HOL
   delay exceeds half of the budget;
3. built-in xApp from YAML — the catalog scenario ``oran_slicing`` (``oran:`` section, xApp
   ``slice_delay_balancer``, 20 ms period, 2-slot control delay).

A passive ``UeAudit`` xApp (it sends no controls, so the results are unchanged) then lists, for runs 1 and 2,
the URLLC UEs whose mean HOL delay exceeded the budget in some 20 ms window, with their wideband SINR and BLER
from the per-UE KPM report.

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

Em seguida, um xApp passivo ``UeAudit`` (não envia controles, portanto os resultados não mudam) lista, para as
execuções 1 e 2, os UEs URLLC cujo atraso HOL médio passou do orçamento em alguma janela de 20 ms, com a SINR de
banda larga (wideband) e a BLER do relatório KPM por UE.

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


class UeAudit(XApp):
    """Passive xApp: per-UE statistics of the URLLC slice from the KPM ``ue`` level (no controls).

    PT-BR: xApp passivo: estatísticas por UE da fatia URLLC a partir do nível ``ue`` do KPM (sem controles).
    """

    def start(self, node):
        subs = super().start(node)
        self.u = node.slice_names.index("urllc")
        self.budget = node.slice_delay_budget_s[self.u]
        n = node.n_ues
        self.over, self.win, self.hol, self.sinr = np.zeros(n), 0, np.zeros(n), np.zeros(n)
        self.err, self.tx, self.slice = np.zeros(n), np.zeros(n), np.zeros(n, dtype=int)
        return subs

    def on_report(self, report):
        m = report.mean("ue")
        tx = report.weights["ue"]["bler"].sum(axis=0)  # TBs sent per UE / PT: TBs enviados por UE
        self.slice = m["slice"].astype(int)
        self.win += 1
        self.over += m["hol_delay_s"] > self.budget
        self.hol += m["hol_delay_s"]
        self.sinr += m["sinr_db"]
        self.err += np.nan_to_num(m["bler"]) * tx
        self.tx += tx

    def table(self, top: int = 5) -> list[str]:
        ues = np.flatnonzero(self.slice == self.u)
        frac = self.over[ues] / max(self.win, 1)
        sinr = self.sinr[ues] / max(self.win, 1)
        lines = [f"URLLC UEs: {ues.size}, median wideband SINR {np.median(sinr):.1f} dB; over budget in some window:"]
        lines += ["| UE | windows over budget | mean HOL [ms] | SINR [dB] | BLER |", "|---|---|---|---|---|"]
        for i in np.argsort(-frac, kind="stable")[:top]:
            if frac[i] == 0:
                break
            u = ues[i]
            bler = self.err[u] / self.tx[u] if self.tx[u] > 0 else float("nan")
            lines.append(f"| {u} | {frac[i]:.2f} | {1e3 * self.hol[u] / self.win:.2f} | {sinr[i]:.1f} | {bler:.3f} |")
        return lines


def run(scenario: str, n: int, seed: int, overrides: dict, xapp: XApp | None = None, audit: bool = True) -> dict:
    sim = Simulator(scenario, seed=seed, overrides=overrides)
    aud = UeAudit({"period_ms": 20.0, "levels": ["ue"]}) if audit else None
    xs = [x for x in (xapp, aud) if x is not None]
    if xs:
        NearRtRic.attach(sim, xs, control_delay_slots=2)
    s = sim.run(n).summary
    return {
        "urllc_viol": s["slice_urllc_sla_violation_rate"],
        "urllc_hol_ms": s["slice_urllc_hol_delay_ms"],
        "embb_mbps": s["slice_embb_tput_mbps"],
        "controls": len(sim.ric.applied) if sim.ric is not None else 0,
        "audit": aud,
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
        # attach() would replace the RIC of the YAML section: no audit here / PT: attach() substituiria o RIC do YAML
        "built-in xApp (oran_slicing YAML)": run("oran_slicing", n, a.seed, ov, audit=False),
    }
    print("| run | URLLC SLA violation | URLLC HOL [ms] | eMBB [Mbit/s] | controls applied |")
    print("|---|---|---|---|---|")
    for name, r in rows.items():
        print(f"| {name} | {r['urllc_viol']:.3f} | {r['urllc_hol_ms']:.2f} | {r['embb_mbps']:.1f} | {r['controls']} |")
    for name, r in rows.items():
        if r["audit"] is not None:
            print(f"\n{name}:")
            print("\n".join(r["audit"].table()))


if __name__ == "__main__":
    main()
