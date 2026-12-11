"""Sensitivity study of the ~0.6 dB SIR offset of the UMa/UMi large-scale calibration
(docs/calibration_reference.md §1.1, docs/validation.md §3).

Each variant changes one modelling choice on top of the Tab. 7.8-1 campaign of
``scripts/calibrate.py`` and reports the shift of the geometry-SIR and coupling-gain
percentiles relative to the R1-165974 across-company mean. Variants that are *not* compliant
with Tab. 7.8-1 are sensitivity probes only (they show which model part can move the SIR by
~0.6 dB), not candidate fixes.

    python validation/sir_offset_study.py                 # UMa 6 GHz + UMi 6 GHz, 20 drops
    python validation/sir_offset_study.py --drops 5 --campaigns uma:6
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results" / "sir_offset"
_spec = importlib.util.spec_from_file_location("vektorran_calibrate", ROOT / "scripts" / "calibrate.py")
assert _spec is not None and _spec.loader is not None
cal = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cal
_spec.loader.exec_module(cal)

# name -> (overrides on top of the campaign, compliant with Tab. 7.8-1?)
VARIANTS: dict[str, tuple[dict, bool]] = {
    "baseline": ({}, True),
    "drop_uniform_area": ({"deployment.params.ue_drop": "uniform_area"}, True),
    "los_draw_per_link_rng": ({"channel.los": {"name": "tr38901", "params": {"draw": "rng"}}}, False),
    "sf_off": ({"channel.shadowing": {"name": "none", "params": {}}}, False),
    "sf_iid_links": ({"channel.shadowing": {"name": "iid", "params": {}}}, True),
    "sf_inter_site_corr_0.5": ({"channel.shadowing": {"name": "spatial", "params": {"inter_site_corr": 0.5}}}, False),
    "h_ut_fixed_1.5m": ({"deployment.params.ue_height_model": "fixed"}, False),
    "element_amax_sla_20db": ({"antenna.params.a_max_db": 20.0, "antenna.params.sla_v_db": 20.0}, False),
    "single_element_12deg_tilt": (
        {"antenna.params.m": 1, "antenna.params.weighting": "element", "antenna.params.extra_downtilt_deg": 12.0},
        False,
    ),
    "no_wrap_around": ({"deployment.params.wrap_around": False}, False),
}


def run_variant(camp, overrides: dict, drops: int, seed: int) -> dict[str, np.ndarray]:
    from vektorran.core.engine import Simulator

    ov = {**camp.overrides(), **overrides}
    sim = Simulator("3gpp_uma", seed=seed, overrides=ov)
    out: dict[str, list[np.ndarray]] = {m: [] for m in cal.METRICS}
    extra: dict[str, list[np.ndarray]] = {"n_strong_interf": [], "i_top1_share": []}
    for d in range(drops):
        if d:
            sim.reset(seed + d)
        for k, v in cal.drop_metrics(sim, camp).items():
            out[k].append(v)
        cg = np.asarray(sim.links.coupling_db, dtype=float)
        p = 10.0 ** (cg / 10.0)
        u = np.arange(cg.shape[1])
        serv = np.argmax(cg, axis=0)
        pi = p.copy()
        pi[serv, u] = 0.0
        srt = np.sort(pi, axis=0)[::-1]
        extra["i_top1_share"].append(srt[0] / pi.sum(axis=0))
    res = {k: np.concatenate(v) for k, v in out.items()}
    res["i_top1_share"] = np.concatenate(extra["i_top1_share"])
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--campaigns", nargs="*", default=["uma:6", "umi:6"])
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--drops", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    ref = cal.load_reference()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in a.campaigns:
        s, f = c.split(":")
        camp = cal.Campaign(s, float(f))
        for name in a.variants:
            ov, compliant = VARIANTS[name]
            smp = run_variant(camp, ov, a.drops, a.seed)
            row = {"campaign": c, "variant": name, "compliant": compliant}
            for m in ("coupling_gain_db", "geometry_sir_db"):
                cmp_ = cal.compare(smp[m], ref[(s, float(f), m)])
                for p, d in zip(cmp_["p"], cmp_["delta"], strict=True):
                    row[f"{m}_d{int(p)}"] = round(float(d), 3)
                row[f"{m}_ks"] = round(cmp_["ks"], 4)
            row["i_top1_share_median"] = round(float(np.median(smp["i_top1_share"])), 3)
            rows.append(row)
            print(
                f"{c:<6} {name:<28} SIR d5/d50/d95 = "
                + "/".join(f"{row[f'geometry_sir_db_d{q}']:+.2f}" for q in (5, 50, 95))
                + "  "
                + f"CG d50 = {row['coupling_gain_db_d50']:+.2f}  KS_SIR = {row['geometry_sir_db_ks']:.3f}",
                flush=True,
            )
    with open(OUT / "sir_offset_variants.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT / 'sir_offset_variants.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
