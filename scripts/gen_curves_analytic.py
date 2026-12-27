"""Generate the embedded analytic BLER curveset (``analytic-v1``) and the BICM MI table.

    python scripts/gen_curves_analytic.py [--out DIR] [--gap-db 1.0] [--seed 20260101]

Method (``docs/specs/link_abstraction.md`` §6.4): finite-blocklength normal approximation of
the BICM information density (Polyanskiy–Poor–Verdú 2010; Martinez et al. 2009) with an
implementation gap Δ, for every unified modcod (TS 38.214 CQI/MCS tables 1–3) and reference
allocation n_PRB ∈ {1,2,4,8,16,32,64,128,273} with N'_RE = 132, ν = 1. EESM β per modcod is
calibrated against MIESM on a frequency-selective Rayleigh channel (spec §4.4 option (b)).
No third-party BLER data is used; no dependency beyond NumPy/SciPy.

PT-BR: Gera o curveset de BLER analítico embutido (``analytic-v1``) e a tabela de MI BICM (comando acima).

Método (``docs/specs/link_abstraction.md`` §6.4): aproximação normal de blocklength finito da densidade de
informação BICM (Polyanskiy–Poor–Verdú 2010; Martinez et al. 2009) com um gap de implementação Δ, para todo
modcod unificado (tabelas CQI/MCS 1–3 da TS 38.214) e alocação de referência
n_PRB ∈ {1,2,4,8,16,32,64,128,273} com N'_RE = 132, ν = 1. O β do EESM por modcod é calibrado contra o MIESM num
canal Rayleigh seletivo em frequência (especificação §4.4 opção (b)). Nenhum dado de BLER de terceiros é usado; nenhuma
dependência além de NumPy/SciPy.
"""

from __future__ import annotations

import argparse
import datetime as dt
import platform
import sys
from pathlib import Path

import numpy as np
import scipy

from vektorran.phy import mi
from vektorran.phy.abstraction.analytic import DEFAULT_REF_N_PRB, build_analytic_curves, calibrate_eesm_beta
from vektorran.phy.abstraction.curveset import DATA_DIR, _load, write_curveset
from vektorran.phy.tables import MODCODS

NAME = "analytic-v1"


def write_bicm_table(path: Path) -> None:
    data: dict[str, np.ndarray] = {"snr_db": np.asarray(mi.MI_SNR_DB), "n_gh": np.asarray(mi.N_GH)}
    for qm in mi.QM_SUPPORTED:
        i, c, v = mi.compute_raw(qm)
        data[f"mi_{qm}"], data[f"cap_{qm}"], data[f"var_{qm}"] = i, c, v
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    print(f"wrote {path}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DATA_DIR / NAME)
    ap.add_argument(
        "--gap-db",
        type=float,
        default=1.0,
        help="implementation gap Δ [dB] (1 dB validated against Sionna, docs/standards_check.md item 31)",
    )
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--no-beta", action="store_true", help="skip EESM β calibration")
    ap.add_argument("--no-bicm", action="store_true", help="do not (re)write bicm_mi.npz")
    a = ap.parse_args(argv)

    if not a.no_bicm:
        write_bicm_table(mi.BICM_FILE)
        mi.bicm_table.cache_clear()

    snr = np.round(np.arange(-20.0, 40.0 + 1e-9, 0.2), 10)
    cur = build_analytic_curves(snr, DEFAULT_REF_N_PRB, nre_prb=132, gap_db=a.gap_db)
    m, k, _ = cur.bler.shape
    meta = {
        "name": NAME,
        "license": "CC-BY-4.0",
        "generator": "scripts/gen_curves_analytic.py",
        "generator_git_hash": "unknown",
        "method": "normal-approx-bicm",
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "seed": a.seed,
        "params": {
            "n_symb_sh": 12,
            "n_dmrs_prb": 12,
            "x_overhead": 0,
            "nre_prb": 132,
            "implementation_gap_db": a.gap_db,
            "gh_nodes": mi.N_GH,
            "eesm_calibration": "MIESM reference, exponential-PDP Rayleigh, 300 ns rms, 16 RB, 200 realizations",
        },
        "modcods": [
            {"id": i, "qm": int(q), "r1024": float(r), "efficiency": round(float(e), 4)}
            for i, (q, r, e) in enumerate(MODCODS)
        ],
        "ref_n_prb": [int(x) for x in DEFAULT_REF_N_PRB],
        "created_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
    }
    arrays = {
        "snr_db": cur.snr_db,
        "bler": cur.bler,
        "errors": np.zeros((m, k, snr.size), dtype=np.int64),
        "trials": np.zeros((m, k, snr.size), dtype=np.int64),
        "n_re": cur.n_re,
        "tbs": cur.tbs,
        "fit_mu_db": np.zeros((m, k)),
        "fit_sigma_db": np.zeros((m, k)),
    }
    # first pass (to get a loaded CurveSet for fits and β calibration)
    # PT: primeira passada (para obter um CurveSet carregado para os ajustes e a calibração do β)
    write_curveset(a.out, meta, arrays)
    cs = _load(str(a.out.resolve()), False)
    mu = cs.threshold_table(0.5)
    arrays["fit_mu_db"] = mu
    arrays["fit_sigma_db"] = cs.threshold_table(0.15866) - mu
    if not a.no_beta:
        rng = np.random.default_rng(np.random.SeedSequence(a.seed))
        beta, rmse = calibrate_eesm_beta(lambda s, mc, n: cs.bler_db(s, np.full(np.shape(s), mc), n), rng)
        meta["eesm_beta"] = [None if not np.isfinite(b) else round(float(b), 5) for b in beta]
        meta["eesm_beta_rmse_db"] = [None if not np.isfinite(r) else round(float(r), 4) for r in rmse]
    write_curveset(a.out, meta, arrays)
    _load.cache_clear()
    print(f"wrote {a.out} ({m} modcods × {k} sizes × {snr.size} SNR points)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
