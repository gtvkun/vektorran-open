"""Validate the analytic BLER model (finite-blocklength normal approximation + implementation gap Δ)
against the Sionna NR LDPC reference points of ``scripts/gen_reference_bler_sionna.py``
(``docs/specs/link_abstraction.md`` §6.4, ``docs/standards_check.md`` items 31, 33–35).

Per reference case (modcod, n_PRB) a probit curve BLER(s) = Q((s − μ)/σ) is fitted to the
simulated points by binomial maximum likelihood. From it:

* ``snr10_ref_db`` = μ + Q⁻¹(0.1)·σ, the SNR of BLER = 10 %;
* ``delta_db`` = snr10_ref − SNR10 of the analytic model with Δ = 0: the implementation gap that
  this case needs (item 31 / 34);
* ``err_gap1_db`` = snr10_ref − SNR10 of the analytic model with the default Δ = 1 dB
  (``err_gap1_p01_db``: the same at BLER = 1 %, from the fitted curve);
* ``w_ref_db`` / ``w_analytic_db`` = SNR(10 %) − SNR(50 %) of the reference fit and of the
  analytic model: the waterfall width, i.e. the inverse slope (item 35);
* ``sec_per_block`` = wall-clock seconds per simulated block (item 33).

    python validation/link_abstraction_check.py      # writes link_abstraction_fit.csv, prints the summary

PT-BR: Valida o modelo analítico de BLER (aproximação normal de blocklength finito + gap de implementação Δ)
contra os pontos de referência LDPC do NR simulados com o Sionna por ``scripts/gen_reference_bler_sionna.py``
(``docs/specs/link_abstraction.md`` §6.4, ``docs/standards_check.md`` itens 31, 33–35).

Por caso de referência (modcod, n_PRB) uma curva probit BLER(s) = Q((s − μ)/σ) é ajustada aos pontos simulados
por máxima verossimilhança binomial. Dela saem: ``snr10_ref_db`` = μ + Q⁻¹(0,1)·σ, a SNR de BLER = 10 %;
``delta_db`` = snr10_ref − SNR10 do modelo analítico com Δ = 0, o gap de implementação de que o caso precisa
(item 31 / 34); ``err_gap1_db`` = snr10_ref − SNR10 do modelo analítico com o Δ = 1 dB padrão
(``err_gap1_p01_db``: o mesmo em BLER = 1 %, pela curva ajustada);
``w_ref_db`` / ``w_analytic_db`` = SNR(10 %) − SNR(50 %) do ajuste de referência e do modelo analítico, a
largura da cascata, isto é, o inverso da inclinação (item 35); ``sec_per_block`` = segundos de relógio por
bloco simulado (item 33) (comando acima).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import erfc

from vektorran.phy.abstraction.analytic import snr_at_bler
from vektorran.phy.tables import MODCODS, crc_length

REF = Path(__file__).resolve().parent / "results" / "link_abstraction_sionna"
Q_INV_01 = 1.2815515655446004  # Q⁻¹(0.1) / PT: Q⁻¹(0,1)
Q_INV_001 = 2.3263478740408408  # Q⁻¹(0.01) / PT: Q⁻¹(0,01)
FIT_FIELDS = (
    "modcod", "qm", "r1024", "n_prb", "n_re", "tbs", "k_bits", "points", "blocks",
    "snr10_ref_db", "snr10_analytic0_db", "delta_db", "err_gap1_db", "err_gap1_p01_db", "w_ref_db", "w_analytic_db",
    "sec_per_block",
)  # fmt: skip


def load_points(path: Path = REF / "bler_points.csv") -> dict[tuple[int, int], dict[str, np.ndarray]]:
    """Reference points grouped by (modcod, n_PRB).

    PT-BR: Pontos de referência agrupados por (modcod, n_PRB).
    """
    groups: dict[tuple[int, int], dict[str, list[float]]] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            g = groups.setdefault((int(r["modcod"]), int(r["n_prb"])), {k: [] for k in r})
            for k, v in r.items():
                g[k].append(float(v))
    return {key: {k: np.asarray(v) for k, v in g.items()} for key, g in groups.items()}


def fit_probit(snr: np.ndarray, blocks: np.ndarray, errors: np.ndarray) -> tuple[float, float]:
    """(μ, σ) [dB] of BLER = Q((s − μ)/σ) by binomial maximum likelihood.

    PT-BR: (μ, σ) [dB] de BLER = Q((s − μ)/σ) por máxima verossimilhança binomial.
    """
    p_emp = (errors + 0.5) / (blocks + 1.0)
    mu0 = float(np.interp(0.5, p_emp[::-1], snr[::-1]))

    def nll(x: np.ndarray) -> float:
        p = np.clip(0.5 * erfc((snr - x[0]) / (np.sqrt(2.0) * np.exp(x[1]))), 1e-12, 1 - 1e-12)
        return float(-np.sum(errors * np.log(p) + (blocks - errors) * np.log1p(-p)))

    res = minimize(nll, np.array([mu0, np.log(0.3)]), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9})
    return float(res.x[0]), float(np.exp(res.x[1]))


def fit_rows(points: dict[tuple[int, int], dict[str, np.ndarray]]) -> list[dict[str, float]]:
    """One row of :data:`FIT_FIELDS` per reference case.

    PT-BR: Uma linha de :data:`FIT_FIELDS` por caso de referência.
    """
    rows = []
    for (m, nprb), g in sorted(points.items()):
        qm, n_re, tbs = int(g["qm"][0]), int(g["n_re"][0]), int(g["tbs"][0])
        k = tbs + int(crc_length(tbs))
        mu, sig = fit_probit(g["snr_db"], g["blocks"], g["errors"])
        s10 = mu + Q_INV_01 * sig
        a10 = snr_at_bler(0.1, qm, n_re, k, 0.0)
        a50 = snr_at_bler(0.5, qm, n_re, k, 0.0)
        rows.append(
            {
                "modcod": m, "qm": qm, "r1024": float(g["r1024"][0]), "n_prb": nprb, "n_re": n_re, "tbs": tbs,
                "k_bits": k, "points": int(g["snr_db"].size), "blocks": int(g["blocks"].sum()),
                "snr10_ref_db": round(s10, 3), "snr10_analytic0_db": round(a10, 3),
                "delta_db": round(s10 - a10, 3),
                "err_gap1_db": round(s10 - snr_at_bler(0.1, qm, n_re, k, 1.0), 3),
                "err_gap1_p01_db": round(mu + Q_INV_001 * sig - snr_at_bler(0.01, qm, n_re, k, 1.0), 3),
                "w_ref_db": round(Q_INV_01 * sig, 3), "w_analytic_db": round(a10 - a50, 3),
                "sec_per_block": round(float(g["seconds"].sum() / g["blocks"].sum()), 5),
            }
        )  # fmt: skip
    return rows


def summary(rows: list[dict[str, float]]) -> dict[str, float]:
    """Aggregate figures quoted in the docs (Δ statistics, error with Δ = 1 dB and with Δ(Qm)).

    PT-BR: Números agregados citados na documentação (estatística de Δ, erro com Δ = 1 dB e com Δ(Qm)).
    """
    d = np.array([r["delta_db"] for r in rows])
    e1 = np.array([r["err_gap1_db"] for r in rows])
    qm = np.array([r["qm"] for r in rows])
    by_qm = {int(q): float(np.mean(d[qm == q])) for q in np.unique(qm)}
    res_qm = d - np.array([by_qm[int(q)] for q in qm])
    out: dict[str, float] = {
        "n_cases": float(d.size),
        "delta_mean_db": float(d.mean()),
        "delta_min_db": float(d.min()),
        "delta_max_db": float(d.max()),
        "err_gap1_mean_db": float(e1.mean()),
        "err_gap1_max_abs_db": float(np.abs(e1).max()),
        "err_gap1_p01_mean_db": float(np.mean([r["err_gap1_p01_db"] for r in rows])),
        "err_gap1_p01_max_abs_db": float(np.max(np.abs([r["err_gap1_p01_db"] for r in rows]))),
        "err_best_global_max_abs_db": float(np.abs(d - d.mean()).max()),
        "err_delta_qm_max_abs_db": float(np.abs(res_qm).max()),
    }
    for q, v in by_qm.items():
        out[f"delta_qm{q}_db"] = v
    w_r = np.array([r["w_ref_db"] for r in rows])
    w_a = np.array([r["w_analytic_db"] for r in rows])
    out["width_ratio_mean"] = float(np.mean(w_r / w_a))
    for nprb in sorted({int(r["n_prb"]) for r in rows}):
        sel = np.array([r["n_prb"] == nprb for r in rows])
        out[f"width_ratio_nprb{nprb}"] = float(np.mean(w_r[sel] / w_a[sel]))
    return out


def full_curveset_cost_h(us_per_coded_bit: float, points: int = 30, min_errors: int = 200,
                         max_blocks: int = 200_000) -> dict[str, float]:  # fmt: skip
    """Order-of-magnitude cost [hours, one machine] of the full spec curveset (§6.1) with Sionna.

    Every modcod that the Sionna LDPC encoder accepts (R ≥ 1/5) × the 9 reference sizes; each curve
    visits ``points`` SNR points with BLER log-spaced from 0.99 down to 1e-4, and a point at BLER p costs
    min(min_errors/p, max_blocks) blocks; a block costs ``us_per_coded_bit`` × N_RE·Qm (measured by
    ``gen_reference_bler_sionna.py --bench``). ``cb_approx`` (one code block per size) bounds the large sizes.

    PT-BR: Custo em ordem de grandeza [horas, uma máquina] do curveset completo da spec (§6.1) com o Sionna. Todo
    modcod que o codificador LDPC do Sionna aceita (R ≥ 1/5) × os 9 tamanhos de referência; cada curva visita
    ``points`` pontos de SNR com BLER log-espaçada de 0,99 a 1e-4, e um ponto com BLER p custa
    min(min_errors/p, max_blocks) blocos; um bloco custa ``us_per_coded_bit`` × N_RE·Qm (medido por
    ``gen_reference_bler_sionna.py --bench``). ``cb_approx`` (um code block por tamanho) limita os tamanhos grandes.
    """
    from vektorran.phy.abstraction.analytic import DEFAULT_REF_N_PRB

    p = np.logspace(np.log10(0.99), -4, points)
    blocks = float(np.minimum(min_errors / p, max_blocks).sum())
    ok = MODCODS[:, 1] / 1024.0 >= 0.2
    bits_full = sum(132 * n * float(q) for q in MODCODS[ok, 0] for n in DEFAULT_REF_N_PRB)
    # one code block of at most 8448 info bits / PT: um code block de no máximo 8448 bits de informação
    bits_cb = sum(min(132 * n * float(q), 8448.0 / (r / 1024.0)) for q, r in MODCODS[ok, :2] for n in DEFAULT_REF_N_PRB)
    return {
        "modcods": float(ok.sum()),
        "blocks_per_curve": blocks,
        "hours_full": blocks * bits_full * us_per_coded_bit * 1e-6 / 3600.0,
        "hours_cb_approx": blocks * bits_cb * us_per_coded_bit * 1e-6 / 3600.0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref", type=Path, default=REF)
    a = ap.parse_args(argv)
    rows = fit_rows(load_points(a.ref / "bler_points.csv"))
    with open(a.ref / "link_abstraction_fit.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIT_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(
            f"modcod {r['modcod']:>2} Qm={r['qm']} R={r['r1024']:>6}/1024 n_prb={r['n_prb']:>3}: "
            f"SNR10 ref {r['snr10_ref_db']:+7.2f} dB, delta = {r['delta_db']:+.2f} dB, "
            f"err(gap 1 dB) = {r['err_gap1_db']:+.2f} dB, "
            f"width ref/analytic = {r['w_ref_db']:.2f}/{r['w_analytic_db']:.2f} dB"
        )
    for k, v in summary(rows).items():
        print(f"{k} = {v:.3f}")
    timing = a.ref / "timing.csv"
    if timing.exists():
        with open(timing, newline="", encoding="utf-8") as fh:
            us = float(np.median([float(r["us_per_coded_bit"]) for r in csv.DictReader(fh)]))
        for k, v in full_curveset_cost_h(us).items():
            print(f"full curveset ({us:.2f} us/coded bit): {k} = {v:.1f}")
    print(f"wrote {a.ref / 'link_abstraction_fit.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
