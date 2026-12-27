"""Tutorial 7 — reproduce the TR 38.901 §7.8.1 large-scale calibration (3GPP R1-165974).

Uses the functions of ``scripts/calibrate.py`` (the reference tool) to run one campaign, prints
the pass/fail table of the acceptance rule (eq. C-3 of docs/specs/calibration.md) and, with
``--plot``, draws our CDFs on top of the across-company reference band (mean ± std, min..max).

    python examples/07_calibration_plot.py                       # UMa 6 GHz, 20 drops
    python examples/07_calibration_plot.py --campaign inh:30 --drops 5 --plot inh30.png
    python examples/07_calibration_plot.py --quick               # 2 drops

PT-BR: Tutorial 7 — reproduzir a calibração de grande escala da TR 38.901 §7.8.1 (3GPP R1-165974).

Usa as funções de ``scripts/calibrate.py`` (a ferramenta de referência) para executar uma campanha, imprime a tabela
de aprovação/reprovação da regra de aceitação (eq. C-3 de docs/specs/calibration.md) e, com ``--plot``, desenha
as nossas CDFs sobre a faixa de referência entre empresas (média ± desvio, mín..máx). Comandos de exemplo acima.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_calibrate():
    """Import scripts/calibrate.py as a module (it is a script, not part of the package).

    PT-BR: Importa scripts/calibrate.py como módulo (é um script, não faz parte do pacote).
    """
    spec = importlib.util.spec_from_file_location("vektorran_calibrate", ROOT / "scripts" / "calibrate.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod  # needed by @dataclass / PT: necessário para @dataclass
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", default="uma:6", help="scenario:fc_ghz with scenario in uma/umi/inh, fc 6/30/70")
    ap.add_argument("--drops", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--quick", action="store_true", help="2 drops")
    ap.add_argument("--plot", type=Path, default=None)
    a = ap.parse_args(argv)
    cal = load_calibrate()
    scen, fc = a.campaign.split(":")
    camp = cal.Campaign(scen, float(fc))
    drops = 2 if a.quick else a.drops

    samples = cal.run_campaign(camp, drops=drops, seed=a.seed)
    ref = cal.load_reference()
    ok = True
    print(f"{scen} {fc} GHz, {drops} drops ({samples[cal.METRICS[0]].size} UEs), seed {a.seed}\n")
    print("| metric | percentile | VektorRAN dB | reference mean dB | delta | tolerance | pass |")
    print("|---|---|---|---|---|---|---|")
    for m in cal.METRICS:
        c = cal.compare(samples[m], ref[(camp.scenario, camp.fc_ghz, m)])
        ok &= bool(c["pass"].all())
        for i, p in enumerate(c["p"]):
            print(
                f"| {m} | {p:.0f} % | {c['ours'][i]:.1f} | {c['ref'][i]:.1f} | {c['delta'][i]:+.2f} | "
                f"{c['tol'][i]:.2f} | {'yes' if c['pass'][i] else 'NO'} |"
            )
        print(f"| {m} | KS distance | {c['ks']:.3f} | | | 0.05 | {'yes' if c['ks'] <= 0.05 else 'NO'} |")

    if a.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, len(cal.METRICS), figsize=(13, 3.8))
        for ax, m in zip(axes, cal.METRICS, strict=True):
            r = ref[(camp.scenario, camp.fc_ghz, m)]
            p = r["p"] / 100.0
            ax.fill_betweenx(p, r["min"], r["max"], color="0.85", label="reference min..max")
            ax.fill_betweenx(p, r["mean"] - r["std"], r["mean"] + r["std"], color="0.6", label="reference mean ± std")
            x = np.sort(samples[m])
            ax.plot(x, np.arange(1, x.size + 1) / x.size, "C0", label="VektorRAN")
            ax.set_xlabel(f"{m} [dB]")
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("CDF")
        axes[-1].legend(fontsize=8)
        fig.suptitle(f"TR 38.901 large-scale calibration, {scen} {fc} GHz")
        fig.tight_layout()
        fig.savefig(a.plot, dpi=120)
        print(f"\nwrote {a.plot}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
