"""Generate a link-level BLER curveset with Sionna (5G LDPC, AWGN) — extra ``[bler]``.

    pip install "vektorran[bler]"
    python scripts/gen_curves_sionna.py --out curves/vektor-awgn-ldpc-v1 [--max-blocks 200000]

Chain per (modcod, reference size) — ``docs/specs/link_abstraction.md`` §6.1: TBEncoder
(TB CRC, segmentation, CB CRC, LDPC base graph per TS 38.212 §7.2.2, rate matching RV0,
scrambling) → Gray QAM mapper → AWGN (no = 1/γ) → exact APP demapper → TBDecoder (BP, 20
iterations). Block error = decoded bits ≠ transmitted bits. Monte Carlo per SNR point until
``min_errors`` block errors or ``max_blocks`` blocks; adaptive SNR grid snapped to the common
grid (−20..40 dB, 0.2 dB): down until BLER > 0.99, up until BLER < 1e−4 or zero errors.
Post-processing (isotonic/monotone, fits, EESM β) and the file format are the same as the
analytic curveset (:mod:`vektorran.phy.abstraction.curveset`).

Sionna (Hoydis et al., arXiv:2203.11854, Apache-2.0) is used as a dependency only.
The API names below cover Sionna 0.18+ (``sionna.nr``/``sionna.mapping``) and 1.x
(``sionna.phy.*``, e.g. ``sionna.phy.nr.TBEncoder``), as in the Sionna docs; this script has not
been run in CI (no GPU/TensorFlow there).

PT-BR: Gera um curveset de BLER em nível de enlace com o Sionna (LDPC 5G, AWGN) — extra ``[bler]`` (comandos acima).

Cadeia por (modcod, tamanho de referência) — ``docs/specs/link_abstraction.md`` §6.1: TBEncoder (CRC do TB,
segmentação, CRC do CB, base graph LDPC conforme a TS 38.212 §7.2.2, rate matching RV0, scrambling) → mapeador
QAM Gray → AWGN (no = 1/γ) → demapeador APP exato → TBDecoder (BP, 20 iterações). Erro de bloco = bits
decodificados ≠ bits transmitidos. Monte Carlo por ponto de SNR até ``min_errors`` erros de bloco ou
``max_blocks`` blocos; grade de SNR adaptativa ajustada à grade comum (−20..40 dB, 0.2 dB): para baixo até
BLER > 0.99, para cima até BLER < 1e−4 ou zero erros. O pós-processamento (isotônico/monótono, ajustes, β do
EESM) e o formato de arquivo são os mesmos do curveset analítico (:mod:`vektorran.phy.abstraction.curveset`).

O Sionna (Hoydis et al., arXiv:2203.11854, Apache-2.0) é usado apenas como dependência. Os nomes de API abaixo
cobrem o Sionna 0.18+ (``sionna.nr``/``sionna.mapping``) e 1.x (``sionna.phy.*``, p.ex.
``sionna.phy.nr.TBEncoder``), como na documentação do Sionna; este script não é executado na CI (sem GPU/TensorFlow
lá).
"""

from __future__ import annotations

import argparse
import datetime as dt
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np

from vektorran.phy.abstraction.analytic import DEFAULT_REF_N_PRB, bler_normal_approx, calibrate_eesm_beta
from vektorran.phy.abstraction.curveset import _load, write_curveset
from vektorran.phy.tables import MODCODS, crc_length, tbs_from_rate


def _import_sionna() -> dict[str, Any]:
    try:  # Sionna 1.x
        import sionna
        from sionna.phy.channel import AWGN
        from sionna.phy.mapping import BinarySource, Demapper, Mapper
        from sionna.phy.nr import TBDecoder, TBEncoder
    except ImportError:
        try:  # Sionna 0.x
            import sionna
            from sionna.channel import AWGN
            from sionna.mapping import Demapper, Mapper
            from sionna.nr import TBDecoder, TBEncoder
            from sionna.utils import BinarySource
        except ImportError as exc:  # pragma: no cover
            raise SystemExit('Sionna not installed: pip install "vektorran[bler]"') from exc
    return {
        "sionna": sionna, "AWGN": AWGN, "BinarySource": BinarySource, "Demapper": Demapper,
        "Mapper": Mapper, "TBDecoder": TBDecoder, "TBEncoder": TBEncoder,
    }  # fmt: skip


def _call(layer: Any, *args: Any) -> Any:
    """Sionna 1.x layers take positional args; 0.x take one list.

    PT-BR: As camadas do Sionna 1.x recebem argumentos posicionais; as do 0.x recebem uma lista.
    """
    try:
        return layer(*args)
    except TypeError:
        return layer(list(args))


class _Link:
    def __init__(self, sn: dict[str, Any], qm: int, rate: float, tbs: int, n_re: int, bp_iter: int, demapper: str):
        self.enc = sn["TBEncoder"](
            target_tb_size=int(tbs), num_coded_bits=int(n_re * qm), target_coderate=float(rate),
            num_bits_per_symbol=int(qm), num_layers=1, n_rnti=1, n_id=1, channel_type="PDSCH",
            codeword_index=0, use_scrambler=True,
        )  # fmt: skip
        self.dec = sn["TBDecoder"](self.enc, num_bp_iter=bp_iter)
        self.mapper = sn["Mapper"]("qam", int(qm))
        self.demapper = sn["Demapper"](demapper, "qam", int(qm))
        self.awgn = sn["AWGN"]()
        self.source = sn["BinarySource"]()
        self.k = int(self.enc.k)

    def errors(self, snr_db: float, batch: int) -> int:
        no = 10.0 ** (-snr_db / 10.0)
        u = self.source([batch, self.k])
        x = self.mapper(self.enc(u))
        y = _call(self.awgn, x, no)
        llr = _call(self.demapper, y, no)
        u_hat, _crc = self.dec(llr)
        err = np.any(np.asarray(u) != np.asarray(u_hat), axis=-1)
        return int(err.sum())


def simulate_curve(
    link: _Link, grid: np.ndarray, start_db: float, a: argparse.Namespace
) -> tuple[np.ndarray, np.ndarray]:
    errors = np.zeros(grid.size, dtype=np.int64)
    trials = np.zeros(grid.size, dtype=np.int64)

    def run(i: int) -> float:
        while errors[i] < a.min_errors and trials[i] < a.max_blocks:
            errors[i] += link.errors(float(grid[i]), a.batch)
            trials[i] += a.batch
        return errors[i] / trials[i]

    i0 = int(np.clip(np.searchsorted(grid, start_db), 0, grid.size - 1))
    i = i0
    while i >= 0 and run(i) <= 0.99:  # downwards / PT: para baixo
        i -= 1
    i = i0 + 1
    while i < grid.size:  # upwards / PT: para cima
        b = run(i)
        if b < 1e-4 or errors[i] == 0:
            break
        i += 1
    bler = np.where(trials > 0, errors / np.maximum(trials, 1), np.nan)
    return bler, np.stack([errors, trials])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default="vektor-awgn-ldpc-v1")
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--min-errors", type=int, default=200)
    ap.add_argument("--max-blocks", type=int, default=200_000)
    ap.add_argument("--batch", type=int, default=1000)
    ap.add_argument("--bp-iter", type=int, default=20)
    ap.add_argument("--demapper", default="app", choices=["app", "maxlog"])
    ap.add_argument("--max-prb", type=int, default=273, help="skip reference sizes above this (cost)")
    a = ap.parse_args(argv)

    sn = _import_sionna()
    try:
        sn["sionna"].phy.config.seed = a.seed  # 1.x
    except AttributeError:  # pragma: no cover
        sn["sionna"].config.seed = a.seed
    grid = np.round(np.arange(-20.0, 40.0 + 1e-9, 0.2), 10)
    sizes = [n for n in DEFAULT_REF_N_PRB if n <= a.max_prb]
    m, k = MODCODS.shape[0], len(sizes)
    bler = np.full((m, k, grid.size), np.nan)
    errors = np.zeros((m, k, grid.size), dtype=np.int64)
    trials = np.zeros((m, k, grid.size), dtype=np.int64)
    n_re = np.zeros((m, k), dtype=np.int64)
    tbs_arr = np.zeros((m, k), dtype=np.int64)
    for i, (qm, r1024, _) in enumerate(MODCODS):
        for j, nprb in enumerate(sizes):
            nre = 132 * nprb
            tb = int(tbs_from_rate(nre, r1024 / 1024.0, qm, 1))
            n_re[i, j], tbs_arr[i, j] = nre, tb
            link = _Link(sn, int(qm), r1024 / 1024.0, tb, nre, a.bp_iter, a.demapper)
            # start near the finite-blocklength BICM limit (Δ = 0) minus 1 dB
            # PT: começa perto do limite BICM de blocklength finito (Δ = 0) menos 1 dB
            g = grid[np.argmax(bler_normal_approx(grid, int(qm), nre, tb + int(crc_length(tb))) <= 0.5)]
            bler[i, j], (errors[i, j], trials[i, j]) = simulate_curve(link, grid, float(g) - 1.0, a)
            print(f"modcod {i} (Qm={int(qm)}, R={r1024}/1024) n_prb={nprb}: done", flush=True)
    meta: dict[str, Any] = {
        "name": a.name,
        "license": "CC-BY-4.0",
        "generator": "scripts/gen_curves_sionna.py",
        "generator_git_hash": "unknown",
        "method": "sionna-ldpc5g-awgn",
        "versions": {"python": platform.python_version(), "sionna": getattr(sn["sionna"], "__version__", "?")},
        "seed": a.seed,
        "params": {
            "n_symb_sh": 12,
            "n_dmrs_prb": 12,
            "x_overhead": 0,
            "demapper": a.demapper,
            "bp_iterations": a.bp_iter,
            "min_errors": a.min_errors,
            "max_blocks": a.max_blocks,
            "cb_approx": False,
        },
        "modcods": [
            {"id": i, "qm": int(q), "r1024": float(r), "efficiency": round(float(e), 4)}
            for i, (q, r, e) in enumerate(MODCODS)
        ],
        "ref_n_prb": sizes,
        "created_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
    }
    arrays = {"snr_db": grid, "bler": bler, "errors": errors, "trials": trials, "n_re": n_re, "tbs": tbs_arr,
              "fit_mu_db": np.zeros((m, k)), "fit_sigma_db": np.zeros((m, k))}  # fmt: skip
    write_curveset(a.out, meta, arrays)
    cs = _load(str(a.out.resolve()), False)
    arrays["fit_mu_db"] = cs.threshold_table(0.5)
    arrays["fit_sigma_db"] = cs.threshold_table(0.15866) - arrays["fit_mu_db"]
    beta, rmse = calibrate_eesm_beta(lambda s, mc, n: cs.bler_db(s, np.full(np.shape(s), mc), n),
                                     np.random.default_rng(np.random.SeedSequence(a.seed)))  # fmt: skip
    meta["eesm_beta"] = [None if not np.isfinite(b) else round(float(b), 5) for b in beta]
    meta["eesm_beta_rmse_db"] = [None if not np.isfinite(r) else round(float(r), 4) for r in rmse]
    write_curveset(a.out, meta, arrays)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
