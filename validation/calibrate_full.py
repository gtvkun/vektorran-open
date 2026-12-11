"""TR 38.901 §7.8.2 full calibration (Tab. 7.8-2) of the stochastic cluster channel
(``fading/stochastic_38901`` + ``shadowing/lsp_coupled``); spec: docs/specs/calibration.md §4.

Per drop the large scale comes from the engine; the small scale is evaluated *offline* from the
rays of the fading component at t = 0 (the same RaySet the engine uses), with the antenna
configurations of Tab. 7.8-2 built explicitly:

* config 1: BS M=4, N=4, P=2, M_g=1, N_g=2, d=0.5λ, d_g=2.5λ, ±45° X-pol; port 0 = the 16
  +45° elements of panel 0 with the column-tilt weights of eq. 7.3-1 (downtilt of Tab. 7.8-1)
  and no horizontal panning. UE: 1 element pair, X-pol 0°/90°, isotropic, Ω_UT,α ~ U[0,360).
* config 2: BS M=N=2, P=1 (vertical), every element one port; same UE.

Metrics (calibration.md §4.2): (1) coupling gain of the serving cell, from the RSRP of port 0
(|H|² averaged over the RBs and the two UE antennas, eq. C-1 with fading); serving cell =
max RSRP; (2) wideband SIR (all cells at full power; the ``top_k`` strongest links per UE are
evaluated with fading, the rest with their large-scale gain); (3) DS and circular ASD/ASA/ZSD/
ZSA of the serving link (eq. C-4, ray powers incl. the LOS ray, no antenna weighting); (4)
config 2: largest/smallest eigenvalue of H^H H per PRB (= squared singular values, dB, small
scale + antenna only, no pathloss) and their ratio.

Outputs ``validation/results/full_calibration/<campaign>.csv`` (percentiles 0..100 of every
metric). Reference curves (3GPP R1-165975) are compared with the C-3 rule when
``tests/calibration/r1_165975_full.csv`` exists (not shipped yet, see docs/validation.md).

    python validation/calibrate_full.py                       # uma/umi 6 & 30 GHz, both configs
    python validation/calibrate_full.py uma:6:1 --drops 3
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results" / "full_calibration"
REF_FULL = ROOT / "tests" / "calibration" / "r1_165975_full.csv"
_spec = importlib.util.spec_from_file_location("vektorran_calibrate", ROOT / "scripts" / "calibrate.py")
assert _spec is not None and _spec.loader is not None
cal = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cal
_spec.loader.exec_module(cal)

METRICS_1 = ("coupling_gain_db", "sir_db", "ds_log10_s", "asd_log10_deg", "asa_log10_deg", "zsd_log10_deg",
             "zsa_log10_deg")  # fmt: skip
METRICS_2 = ("coupling_gain_db", "sir_db", "eig_max_db", "eig_min_db", "eig_ratio_db")
CAMPAIGNS = tuple(f"{s}:{f}:{c}" for s in ("uma", "umi") for f in (6, 30) for c in (1, 2))


# ============================================================================ antennas
class PortArray:
    """Array model (``channel.fading.rays.ArrayModel``) whose 'elements' are ports: the
    element fields of ``panel`` combined with the weight matrix ``w`` [E, P] (steering included)."""

    def __init__(self, panel, w: np.ndarray):  # type: ignore[no-untyped-def]
        self.panel = panel
        self.w = np.asarray(w, dtype=complex)
        self.n_elements = self.w.shape[1]

    def field(self, theta, phi, orient):  # type: ignore[no-untyped-def]
        ft, fp = self.panel.field_gcs(theta, phi, orient)  # [...,E]
        a = self.panel.steering(theta, phi, orient)  # [...,E]
        return (ft * a) @ self.w, (fp * a) @ self.w

    def phase(self, theta, phi, orient):  # type: ignore[no-untyped-def]
        return None

    def ref_gain_lin(self, theta, phi, orient):  # type: ignore[no-untyped-def]  # pragma: no cover
        return np.ones(np.shape(theta))


def bs_array(config: int, tilt_deg: float) -> PortArray:
    from vektorran.antenna.tr38901 import Tr38901Panel, column_tilt_weights

    if config == 1:
        panel = Tr38901Panel(m=4, n=4, p=2, m_g=1, n_g=2, d_h=0.5, d_v=0.5, d_gh=2.5, d_gv=2.5, weighting="element")
        e = panel.n_elements
        # element index = ((((p*M_g + m_g)*N_g + n_g)*N + n)*M + m) (panel_element_positions)
        w = np.zeros((e, 1), dtype=complex)
        wv = column_tilt_weights(4, 0.5, tilt_deg)
        for n in range(4):
            for m in range(4):
                w[n * 4 + m, 0] = wv[m] / 2.0  # pol 0, panel (0,0); ||w|| = 1
        return PortArray(panel, w)
    panel = Tr38901Panel(m=2, n=2, p=1, d_h=0.5, d_v=0.5, pol_slants_deg=[0.0], weighting="element")
    return PortArray(panel, np.eye(panel.n_elements))


def ue_array() -> PortArray:
    from vektorran.antenna.tr38901 import Tr38901Panel

    panel = Tr38901Panel(element="isotropic", m=1, n=1, p=2, pol_slants_deg=[0.0, 90.0], weighting="element")
    return PortArray(panel, np.eye(2))


# ============================================================================ metrics
def circular_as_deg(power: np.ndarray, ang_deg: np.ndarray) -> np.ndarray:
    """Eq. C-4 (TR 38.901 Annex A.1 / TR 25.996): sqrt(-2 ln|Σ P e^{jφ}/Σ P|), degrees; rows."""
    z = np.sum(power * np.exp(1j * np.radians(ang_deg)), axis=1) / np.sum(power, axis=1)
    return np.degrees(np.sqrt(-2.0 * np.log(np.clip(np.abs(z), 1e-12, 1.0))))


def rms_ds_s(power: np.ndarray, tau: np.ndarray) -> np.ndarray:
    p = power / power.sum(axis=1, keepdims=True)
    m = (p * tau).sum(axis=1)
    return np.sqrt(np.maximum((p * tau**2).sum(axis=1) - m**2, 0.0))


def prb_eigs(H: np.ndarray) -> np.ndarray:
    """H [K,F,R,T] -> eigenvalues of H^H H per (link, PRB) [K,F,min(R,T)] (descending)."""
    g = (
        np.einsum("kfrt,kfrs->kfts", H.conj(), H)
        if H.shape[3] <= H.shape[2]
        else np.einsum("kfrt,kfst->kfrs", H, H.conj())
    )
    ev = np.linalg.eigvalsh(g)[..., ::-1]
    return np.maximum(ev.real, 1e-30)


def _campaign_overrides(scen: str, fc: float, top_k: int) -> dict:
    camp = cal.Campaign(scen, fc)
    ov = camp.overrides()
    ov["channel.shadowing"] = {"name": "lsp_coupled", "params": {}}
    ov["channel.fading"] = {
        "name": "stochastic_38901",
        "params": {"top_k_cells": top_k, "antenna_normalization": "none"},
    }
    return ov


def run_drop(sim, config: int, tilt: float, max_chunk: int = 256) -> dict[str, np.ndarray]:  # type: ignore[no-untyped-def]
    from vektorran.channel.fading.rays import freq_kernel, ray_coefficients, rb_frequencies

    fad = sim.fading
    fad.channel(sim.links, 0.0, sim.rng["fading"])  # builds the per-link cluster parameters
    geo = fad._geo
    rs_all = fad._rays(geo, 0.0)
    info = sim.info
    n_c, n_u = info.n_cells, info.n_ues
    tx, rx = bs_array(config, tilt), ue_array()
    f = rb_frequencies(info.n_rb, info.scs_hz, 1)
    k_all = geo.cells.size
    starts = rs_all.path_starts
    rsrp = np.empty(k_all)
    H_keep: dict[int, np.ndarray] = {}
    links = sim.links
    cg_ls = np.asarray(links.coupling_db, dtype=float)
    g_ant = np.asarray(links.antenna_gain_db, dtype=float)
    base = cg_ls - g_ant  # -PL - O2I + SF [C,U]
    for lo in range(0, k_all, max_chunk):
        sl = slice(lo, min(lo + max_chunk, k_all))
        rs = type(rs_all)(*(getattr(rs_all, fld)[sl] if fld not in ("los", "path_starts") else getattr(rs_all, fld)
                            for fld in rs_all.__dataclass_fields__))  # fmt: skip
        c = ray_coefficients(rs, tx, rx, geo.bs_orient[sl], geo.ue_orient[sl])  # [k,Rr,R,T]
        cp = np.add.reduceat(c, starts, axis=1)  # [k,P,R,T]
        E = freq_kernel(rs.tau_s, f)  # [k,P,F]
        H = np.einsum("kprt,kpf->kfrt", cp, E)  # [k,F,R,T]
        rsrp[sl] = np.mean(np.abs(H[..., 0]) ** 2, axis=(1, 2))
        if config == 2:
            for j, kk in enumerate(range(sl.start, sl.stop)):
                H_keep[kk] = H[j]
    cg = base.copy()
    det = np.zeros((n_c, n_u), dtype=bool)
    cg[geo.cells, geo.ues] = base[geo.cells, geo.ues] + 10.0 * np.log10(np.maximum(rsrp, 1e-30))
    det[geo.cells, geo.ues] = True
    # non-detailed links keep their large-scale gain (antenna gain in the LOS direction)
    cg = np.where(det, cg, cg_ls)
    u = np.arange(n_u)
    serv = np.argmax(np.where(det, cg, -np.inf), axis=0)
    p = 10.0 ** (cg / 10.0)
    s = p[serv, u]
    out = {"coupling_gain_db": cg[serv, u], "sir_db": 10.0 * np.log10(s / (p.sum(axis=0) - s))}
    row = np.full((n_c, n_u), -1, dtype=np.int64)
    row[geo.cells, geo.ues] = np.arange(k_all)
    ks = row[serv, u]
    pw = rs_all.power[ks]
    path_p = np.add.reduceat(pw, starts, axis=1)
    out["ds_log10_s"] = np.log10(np.maximum(rms_ds_s(path_p, rs_all.tau_s[ks]), 1e-12))
    for name, ang in (("asd", rs_all.aod), ("asa", rs_all.aoa), ("zsd", rs_all.zod), ("zsa", rs_all.zoa)):
        out[f"{name}_log10_deg"] = np.log10(np.maximum(circular_as_deg(pw, ang[ks]), 1e-6))
    if config == 2:
        H = np.stack([H_keep[int(k)] for k in ks])  # [U,F,2,4]
        ev = prb_eigs(H)  # [U,F,2]
        out["eig_max_db"] = 10.0 * np.log10(ev[..., 0]).ravel()
        out["eig_min_db"] = 10.0 * np.log10(ev[..., -1]).ravel()
        out["eig_ratio_db"] = (10.0 * np.log10(ev[..., 0] / ev[..., -1])).ravel()
    return out


def run_campaign(scen: str, fc: float, config: int, drops: int = 10, seed: int = 1, top_k: int = 20) -> dict:
    from vektorran.core.engine import Simulator

    tilt = 110.0 if scen == "inh" else 102.0
    sim = Simulator("3gpp_uma", seed=seed, overrides=_campaign_overrides(scen, fc, top_k))
    acc: dict[str, list[np.ndarray]] = {}
    for d in range(drops):
        if d:
            sim.reset(seed + d)
        for k, v in run_drop(sim, config, tilt).items():
            acc.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in acc.items()}


def load_full_reference(path: Path = REF_FULL) -> dict | None:
    """{(scenario, fc_ghz, config, metric): {"p","mean","std"}} or None (same CSV layout as R1-165974)."""
    if not path.exists():
        return None
    rows: dict[tuple, list[dict[str, str]]] = {}
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(line for line in fh if not line.startswith("#")):
            rows.setdefault((r["scenario"], float(r["fc_ghz"]), int(r["config"]), r["metric"]), []).append(r)
    return {
        k: {c: np.array([float(r[c if c != "p" else "percentile"]) for r in v]) for c in ("p", "mean", "std")}
        for k, v in rows.items()
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("campaigns", nargs="*", default=list(CAMPAIGNS), help="scenario:fc_ghz:config")
    ap.add_argument("--drops", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--top-k", type=int, default=20)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    ref = load_full_reference()
    pct = np.arange(101)
    summary = []
    for c in a.campaigns:
        s, f, cfg = c.split(":")
        res = run_campaign(s, float(f), int(cfg), a.drops, a.seed, a.top_k)
        with open(OUT / f"{s}_{f}ghz_cfg{cfg}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["percentile", *res])
            q = {k: np.percentile(v, pct) for k, v in res.items()}
            for i, p in enumerate(pct):
                w.writerow([int(p)] + [f"{q[k][i]:.4f}" for k in res])
        for k, v in res.items():
            p5, p50, p95 = np.percentile(v, (5, 50, 95))
            line = {"campaign": c, "metric": k, "p5": p5, "p50": p50, "p95": p95, "n": v.size}
            if ref is not None and (s, float(f), int(cfg), k) in ref:
                cmp_ = cal.compare(v, {**ref[(s, float(f), int(cfg), k)], "min": None, "max": None})
                line["max_abs_delta"] = float(np.max(np.abs(cmp_["delta"])))
                line["ks"] = cmp_["ks"]
            summary.append(line)
            print(f"{c:<10} {k:<18} p5={p5:9.3f} p50={p50:9.3f} p95={p95:9.3f}", flush=True)
    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        keys = sorted(
            {k for r in summary for k in r}, key=lambda x: list(summary[0]).index(x) if x in summary[0] else 99
        )
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in summary:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) and not math.isnan(v) else v) for k, v in r.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
