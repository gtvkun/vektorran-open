"""Sensitivity of two-user downlink NOMA with fractional transmit power allocation (FTPA) to the
decay factor α_F (docs/specs/schedulers.md §6, docs/standards_check.md item 68).

FTPA (Saito et al., VTC 2013-Spring; Benjebbour et al., ISPACS 2013) gives user k of a NOMA
group S the power share P_k = ĝ_k^(−α_F) / Σ_{l∈S} ĝ_l^(−α_F); α_F = 0 is equal power, larger
α_F moves power to the weak user. No 3GPP specification defines FTPA or a value of α_F; it is an
efficiency × fairness knob. PF-NOMA is not implemented in
the scheduler set yet, so this study is a link-budget Monte Carlo on the wideband SINR geometry
ĝ of ``3gpp_uma`` drops: in each cell the UEs are sorted by ĝ and the i-th strongest is paired
with the i-th weakest; post-SIC rates follow the spec formulas (perfect SIC):

    r_strong = log2(1 + P_s ĝ_s),   r_weak = log2(1 + P_w ĝ_w / (P_s ĝ_w + 1))

capped at the highest NR spectral efficiency (256QAM, R = 948/1024: 7.4063 b/s/Hz), against
OMA with half of the resource per user, r = ½·log2(1 + ĝ) (same cap). That OMA baseline keeps the SINR of the
full band (interference-limited view); a noise-limited user that puts the whole power on half the band would get
½·log2(1 + 2ĝ), so the NOMA gains below are upper estimates for noise-limited UEs.

    python validation/noma_ftpa_study.py              # 5 drops
    python validation/noma_ftpa_study.py --drops 1    # quick look

PT-BR: Sensibilidade do NOMA de downlink com dois usuários e alocação fracionária de potência (FTPA) ao fator
de decaimento α_F (docs/specs/schedulers.md §6, docs/standards_check.md item 68).

O FTPA (Saito et al., VTC 2013-Spring; Benjebbour et al., ISPACS 2013) dá ao usuário k de um grupo NOMA S a
fração de potência P_k = ĝ_k^(−α_F) / Σ_{l∈S} ĝ_l^(−α_F); α_F = 0 é potência igual, α_F maior desloca
potência para o usuário fraco. Nenhuma especificação do 3GPP define o FTPA ou um valor de α_F; é um botão
de eficiência × justiça. O PF-NOMA ainda não está implementado no conjunto de escalonadores, então este
estudo é um Monte Carlo de orçamento de enlace sobre a geometria de SINR de banda
larga ĝ de drops do ``3gpp_uma``: em cada célula os UEs são ordenados por ĝ e o i-ésimo mais forte é pareado
com o i-ésimo mais fraco; as taxas pós-SIC seguem as fórmulas da spec (SIC perfeito, ver acima), limitadas
à maior eficiência espectral do NR (256QAM, R = 948/1024: 7,4063 b/s/Hz), contra o OMA com metade do recurso
por usuário, r = ½·log2(1 + ĝ) (mesmo limite). Essa base OMA mantém a SINR da banda toda (visão limitada por
interferência); um usuário limitado por ruído que põe toda a potência em metade da banda teria ½·log2(1 + 2ĝ), então
os ganhos NOMA abaixo são estimativas superiores para UEs limitados por ruído.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results" / "noma_ftpa"
ALPHAS = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
SE_MAX = 8 * 948 / 1024


def pairs_from_drops(drops: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(ĝ_strong [P], ĝ_weak [P]) linear, strongest-with-weakest pairing per cell.

    PT-BR: (ĝ_forte [P], ĝ_fraco [P]) lineares, pareamento do mais forte com o mais fraco por célula.
    """
    from vektorran import Simulator

    gs: list[float] = []
    gw: list[float] = []
    for d in range(drops):
        sim = Simulator("3gpp_uma", seed=seed + d, overrides={"results.record": False})
        rep = sim.step()
        g = 10.0 ** (np.asarray(rep.ue["wideband_sinr_db"], dtype=float) / 10.0)
        cell = np.asarray(rep.ue["serving_cell"])
        for c in np.unique(cell):
            v = np.sort(g[cell == c])[::-1]
            n = v.size // 2
            gs.extend(v[:n])
            gw.extend(v[::-1][:n])
    return np.asarray(gs), np.asarray(gw)


def rates(gs: np.ndarray, gw: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """FTPA post-SIC rates [b/s/Hz] of the strong and weak users.

    PT-BR: Taxas pós-SIC do FTPA [b/s/Hz] dos usuários forte e fraco.
    """
    ws, ww = gs ** (-alpha), gw ** (-alpha)
    ps, pw = ws / (ws + ww), ww / (ws + ww)
    rs = np.minimum(np.log2(1.0 + ps * gs), SE_MAX)
    rw = np.minimum(np.log2(1.0 + pw * gw / (ps * gw + 1.0)), SE_MAX)
    return rs, rw


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--drops", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=OUT / "noma_ftpa.csv")
    a = ap.parse_args(argv)
    gs, gw = pairs_from_drops(a.drops, a.seed)
    oma_s = 0.5 * np.minimum(np.log2(1.0 + gs), SE_MAX)
    oma_w = 0.5 * np.minimum(np.log2(1.0 + gw), SE_MAX)
    rows = []
    for alpha in ALPHAS:
        rs, rw = rates(gs, gw, alpha)
        tot = rs + rw
        pair_jain = tot**2 / (2.0 * (rs**2 + rw**2))
        rows.append(
            {
                "alpha_f": alpha,
                "n_pairs": int(gs.size),
                "sum_rate_gain_pct": round(100.0 * (tot.mean() / (oma_s + oma_w).mean() - 1.0), 2),
                "weak_rate_gain_pct": round(100.0 * (rw.mean() / oma_w.mean() - 1.0), 2),
                "strong_rate_gain_pct": round(100.0 * (rs.mean() / oma_s.mean() - 1.0), 2),
                "weak_below_oma_share": round(float(np.mean(rw < oma_w)), 4),
                "mean_pair_jain": round(float(pair_jain.mean()), 4),
            }
        )
        print(", ".join(f"{k}={v}" for k, v in rows[-1].items()), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out} (drops={a.drops})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
