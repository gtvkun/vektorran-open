"""Black-box comparison of VektorRAN with an external reference simulator (docs/validation.md §1).

The reference is never imported and this script knows nothing about it: it only reads generic
CSV files that any external simulator can produce for the setups defined below (export them
with ``--export-setups``). For each setup ``<name>`` the reference directory holds
``<reference>/<name>/``:

* ``bs.csv``  -- ``x_m, y_m, z_m, azimuth_deg`` (one row per cell/sector, in cell index order);
* ``ue.csv``  -- ``x_m, y_m, z_m`` (one row per UE);
* ``links.csv`` -- ``bs, ue, coupling_gain_db`` and optionally ``los`` (0/1), one row per link;
  coupling gain = antenna gain - pathloss - other losses + shadowing (dB);
* ``ue_results_<scheduler>.csv`` (``<scheduler>`` = VektorRAN registry name) -- ``ue, serving,
  wideband_sinr_db, tput_mbps, bler`` and optionally ``frac_slots_scheduled`` and ``se_bps_hz``
  (spectral efficiency on the resources the UE actually used).

VektorRAN then rebuilds the *same geometry* (``deployment: explicit`` with the reference BS/UE
positions and wrap-around images), runs the same schedulers and writes the comparison tables
(CSV) and plots (PNG) to ``validation/results/<setup>/``::

    python validation/compare_reference.py --export-setups cfg/       # setup configs (JSON)
    python validation/compare_reference.py --reference /path/to/ref   # all setups
    python validation/compare_reference.py --reference /path/to/ref s1_awgn_single_cell

``--reference`` defaults to the environment variable ``VEKTORRAN_REFERENCE_DATA``. Reference
data is not distributed with VektorRAN; only the aggregate comparison results are.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
PCTS = (5, 50, 95)

_COMMON = {"seed": 1, "fc_ghz": 2.0, "bandwidth_mhz": 5.0, "h_bs_m": 25.0, "feedback_delay": 1, "warmup_slots": 5}
_HEX = {
    **_COMMON,
    "layout": "hex",
    "isd_m": 500.0,
    "roi_m": 1000.0,
    "wrap": True,
    "antenna": "sector",
    "tx_power_dbm": 43.0,
    "n_ues": 210,
}
SETUPS: dict[str, dict] = {
    # (1) isolated cell, AWGN, deterministic SNR ladder: link abstraction + CQI/MCS + TBS chain
    "s1_awgn_single_cell": {
        **_COMMON,
        "layout": "explicit",
        "bs_xy": [[0.0, 0.0]],
        "ue_pos": [[float(x), 0.0, 1.5] for x in np.geomspace(40.0, 6000.0, 24)],
        "roi_m": 14000.0,
        "wrap": False,
        "antenna": "omni",
        "tx_power_dbm": 0.0,
        "pathloss": "free",
        "channel_model": "AWGN",
        "n_slots": 485,  # 5 warm-up + 20 RR turns per UE (RR here is TDMA: one UE per slot)
        "schedulers": ["round_robin"],
        # extra VektorRAN run with the RE overhead matched to the reference peak rate (155 RE/PRB)
        "matched_n_re_per_rb": 155,
    },
    # (2) 7 sites x 3 sectors, torus wrap-around, free space, AWGN: geometry/antenna/association/SINR
    "s2_hex21_geometry": {
        **_HEX,
        "pathloss": "free",
        "channel_model": "AWGN",
        "n_slots": 3,
        "schedulers": ["round_robin"],
    },
    # (3) same layout, UMa LOS/pathloss (no shadowing, all outdoor), frequency-selective fading, full buffer
    "s3_hex21_uma_fullbuffer": {
        **_HEX,
        "pathloss": "uma",
        "channel_model": "PedA",
        "speed_kmh": 30.0,
        "n_slots": 300,
        "schedulers": ["round_robin", "proportional_fair", "max_ci"],
    },
    # (4) as (3) with HARQ (4 transmissions) and OLLA (10 % BLER target), PF
    "s4_hex21_uma_harq_olla": {
        **_HEX,
        "pathloss": "uma",
        "channel_model": "PedA",
        "speed_kmh": 30.0,
        "n_slots": 300,
        "harq": True,
        "olla": True,
        "bler_target": 0.1,
        "schedulers": ["proportional_fair"],
    },
}


# ============================================================================ reference side
def reference_root(arg: str | None) -> Path:
    root = arg or os.environ.get("VEKTORRAN_REFERENCE_DATA")
    if not root:
        raise SystemExit("give --reference DIR (or set VEKTORRAN_REFERENCE_DATA); reference data is not distributed")
    return Path(root)


def export_setups(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, cfg in SETUPS.items():
        (out / f"{name}.json").write_text(json.dumps({"setup": name, **cfg}, indent=1), encoding="utf-8")
    print(f"wrote {len(SETUPS)} setup configs to {out}")


def read_csv(path: Path) -> dict[str, np.ndarray]:
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


# ============================================================================ VektorRAN side
def torus_offsets(span: float) -> list[list[float]]:
    return [[0.0, 0.0]] + [[i * span, j * span] for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)]


def ours_overrides(cfg: dict, bs: dict, ue: dict, scheduler: str) -> dict:
    sector = cfg["antenna"] == "sector"
    dep = {
        "cell_pos_m": np.c_[bs["x_m"], bs["y_m"], bs["z_m"]].tolist(),
        "cell_azimuth_deg": (bs["azimuth_deg"] % 360.0).tolist(),
        "ue_pos_m": np.c_[ue["x_m"], ue["y_m"], ue["z_m"]].tolist(),
    }
    if cfg["wrap"]:
        dep["wrap_offsets_m"] = torus_offsets(cfg["roi_m"])
    uma = cfg["pathloss"] == "uma"
    if cfg["channel_model"] == "AWGN":
        fading: dict = {"name": "flat", "params": {}}
    else:  # PedA (rms DS ~ 45 ns) -> TDL-A scaled to the same DS
        fading = {
            "name": "tdl",
            "params": {
                "tdl_profile": "A",
                "ds_source": "fixed",
                "ds_desired_ns": 45.0,
                "speed_kmh": cfg.get("speed_kmh", 0.0),
                "top_k_cells": None,
            },
        }
    harq = (
        {"name": "nr", "params": {"n_processes": 8, "k1_slots": 4, "gnb_proc_slots": 3, "max_tx": 4, "combining": "ir"}}
        if cfg.get("harq")
        else {"name": "none", "params": {}}
    )
    return {
        "results.record": False,
        "simulation.numerology": 0,
        "simulation.seed": cfg["seed"],
        "carrier.fc_ghz": cfg["fc_ghz"],
        "carrier.bandwidth_mhz": cfg["bandwidth_mhz"],
        "carrier.bs_tx_power_dbm": cfg["tx_power_dbm"],
        "carrier.ue_noise_figure_db": 9.0,
        "deployment": {"name": "explicit", "params": dep},
        "mobility": {"name": "static", "params": {}},
        "channel.scenario": "uma",
        "channel.los": {"name": "uma" if uma else "always_los", "params": {}},
        "channel.pathloss": {"name": "uma" if uma else "free_space", "params": {}},
        "channel.shadowing": {"name": "none", "params": {}},
        "channel.fading": fading,
        "antenna": (
            {"name": "sector_simple", "params": {"hpbw_deg": 65.0, "max_attenuation_db": 20.0, "max_gain_dbi": 15.0}}
            if sector
            else {"name": "omni", "params": {}}
        ),
        "phy.csi": {"name": "cqi", "params": {"period_slots": 1, "delay_slots": cfg["feedback_delay"], "cqi_table": 1}},
        "phy.link_abstraction": {"name": "miesm", "params": {}},
        "phy.link_adaptation": {
            "name": "olla",
            "params": {
                "mcs_table": 1,
                "olla_enabled": bool(cfg.get("olla")),
                "bler_target": cfg.get("bler_target", 0.1),
            },
        },
        "phy.harq": harq,
        "mac.scheduler": scheduler,
        "mac.tc_slots": 100,
        "traffic": {"name": "full_buffer", "params": {}},
        "rrm.association": {"name": "max_rx_power", "params": {}},
    }


class _Collector:
    def __init__(self, n_ues: int, warmup: int) -> None:
        self.warm = warmup
        self.bits = np.zeros(n_ues)
        self.bler_sum = np.zeros(n_ues)
        self.n_sched = np.zeros(n_ues)
        self.n_slots = 0

    def on_slot(self, rep) -> None:
        if rep.slot < self.warm:
            return
        self.n_slots += 1
        s = np.asarray(rep.ue["scheduled"], dtype=bool)
        self.bits += np.asarray(rep.ue["served_bits"], dtype=float)
        self.bler_sum[s] += np.asarray(rep.ue["bler"], dtype=float)[s]
        self.n_sched += s


def run_ours(cfg: dict, bs: dict, ue: dict, scheduler: str, extra: dict | None = None) -> dict[str, np.ndarray]:
    from vektorran.core.engine import Simulator

    ov = {**ours_overrides(cfg, bs, ue, scheduler), **(extra or {})}
    sim = Simulator("minimal", seed=cfg["seed"], overrides=ov)
    col = _Collector(sim.info.n_ues, cfg["warmup_slots"])
    sim.add_observer(col)
    u = np.arange(sim.info.n_ues)
    serv0 = sim.ues.serving_cell.copy()
    cg = np.asarray(sim.links.coupling_db, dtype=float)
    geo = sim.wideband_sinr_db.copy()
    for _ in range(cfg["n_slots"]):
        sim.step()
    with np.errstate(invalid="ignore", divide="ignore"):
        bler = np.where(col.n_sched > 0, col.bler_sum / col.n_sched, np.nan)
    return {
        "serving": serv0.astype(float),
        "coupling_gain_db": cg[serv0, u],
        "wideband_sinr_db": geo,
        "tput_mbps": col.bits / (max(col.n_slots, 1) * sim.info.slot_duration_s) / 1e6,
        "bler": bler,
        "frac_slots_scheduled": col.n_sched / max(col.n_slots, 1),
        # spectral efficiency on the resources the UE actually got (RR here gives the whole band to one UE)
        "se_bps_hz": np.where(col.n_sched > 0, col.bits, np.nan)
        / np.maximum(col.n_sched * sim.info.slot_duration_s, 1e-12)
        / (cfg["bandwidth_mhz"] * 1e6),
        "_coupling_all": cg,
        "_los_all": np.asarray(sim.links.los, dtype=bool).copy(),
    }


# ============================================================================ comparison
def stats(x: np.ndarray) -> dict[str, float]:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"mean": np.nan, **{f"p{p}": np.nan for p in PCTS}}
    return {"mean": float(np.mean(x)), **{f"p{p}": float(np.percentile(x, p)) for p in PCTS}}


def ks(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.sort(a[np.isfinite(a)]), np.sort(b[np.isfinite(b)])
    if not a.size or not b.size:
        return float("nan")
    x = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, x, "right") / a.size - np.searchsorted(b, x, "right") / b.size)))


def reference_coupling(links: dict[str, np.ndarray], n_bs: int, n_ue: int) -> np.ndarray:
    """(n_bs, n_ue) coupling-gain matrix from a generic ``links.csv`` (NaN where no row)."""
    out = np.full((n_bs, n_ue), np.nan)
    out[links["bs"].astype(int), links["ue"].astype(int)] = links["coupling_gain_db"]
    return out


def compare_setup(name: str, cfg: dict, ref_dir: Path) -> list[dict]:
    if not (ref_dir / "bs.csv").exists():
        raise SystemExit(f"no reference data for {name} in {ref_dir}")
    bs, ue = read_csv(ref_dir / "bs.csv"), read_csv(ref_dir / "ue.csv")
    links = read_csv(ref_dir / "links.csv")
    n_bs, n_ue = bs["x_m"].size, ue["x_m"].size
    cg_ref_all = reference_coupling(links, n_bs, n_ue)
    rows: list[dict] = []
    curves: dict[str, dict[str, np.ndarray]] = {}
    for sched in cfg["schedulers"]:
        t0 = time.perf_counter()
        ref = read_csv(ref_dir / f"ue_results_{sched}.csv")
        for opt in ("se_bps_hz", "frac_slots_scheduled"):
            ref.setdefault(opt, np.full(n_ue, np.nan))
        ours = run_ours(cfg, bs, ue, sched)
        print(f"[{name}] VektorRAN {sched}: {time.perf_counter() - t0:.1f} s", flush=True)
        ref["coupling_gain_db"] = cg_ref_all[ref["serving"].astype(int), np.arange(n_ue)]
        # serving cell "equivalent": the reference's choice has (within 0.01 dB) the same coupling in VektorRAN
        # as VektorRAN's own choice (counts exact ties between equally strong cells as agreement)
        cg_o = ours["_coupling_all"]
        same = np.abs(
            cg_o[ref["serving"].astype(int), np.arange(n_ue)] - cg_o[ours["serving"].astype(int), np.arange(n_ue)]
        )
        same = float(np.mean(same < 0.01))
        if sched == cfg["schedulers"][0]:
            d = ours["_coupling_all"] - cg_ref_all
            rows.append(
                {
                    "setup": name,
                    "scheduler": "-",
                    "metric": "per_link_coupling_delta_db",
                    "ours_mean": float(np.nanmean(d)),
                    "ref_mean": 0.0,
                    "ours_p5": float(np.nanpercentile(d, 5)),
                    "ref_p5": 0.0,
                    "ours_p50": float(np.nanpercentile(d, 50)),
                    "ref_p50": 0.0,
                    "ours_p95": float(np.nanpercentile(d, 95)),
                    "ref_p95": 0.0,
                    "ks": float("nan"),
                    "same_serving_frac": same,
                }
            )
            if cfg["pathloss"] == "uma" and "los" in links:
                # LOS states are drawn independently: compare the pathloss formula on the links where both
                # simulators drew the same state ("same_serving_frac" column = fraction of such links),
                # and the LOS probability law through the LOS fraction per 2D-distance bin.
                b, u = links["bs"].astype(int), links["ue"].astype(int)
                los_r, los_o = links["los"].astype(bool), ours["_los_all"][b, u]
                for state, m in (("both_los", los_r & los_o), ("both_nlos", ~los_r & ~los_o)):
                    rows.append(
                        {
                            "setup": name,
                            "scheduler": "-",
                            "metric": f"per_link_coupling_delta_db_{state}",
                            **{f"ours_{k}": v for k, v in stats(d[b[m], u[m]]).items()},
                            **{f"ref_{k}": 0.0 for k in ("mean", *[f"p{p}" for p in PCTS])},
                            "ks": float("nan"),
                            "same_serving_frac": float(np.mean(m)),
                        }
                    )
                write_los_table(RESULTS / name / "los_probability.csv", bs, ue, b, u, los_r, los_o, cfg["wrap"], cfg)
        dyn = ("tput_mbps", "bler") if cfg["n_slots"] > cfg["warmup_slots"] else ()
        for metric in ("coupling_gain_db", "wideband_sinr_db", *dyn):
            so, sr = stats(ours[metric]), stats(ref[metric])
            rows.append(
                {
                    "setup": name,
                    "scheduler": sched,
                    "metric": metric,
                    **{f"ours_{k}": v for k, v in so.items()},
                    **{f"ref_{k}": v for k, v in sr.items()},
                    "ks": ks(ours[metric], ref[metric]),
                    "same_serving_frac": same,
                }
            )
        curves[sched] = {"ours": ours, "ref": ref}
        if cfg.get("matched_n_re_per_rb"):
            curves[sched]["ours_matched"] = run_ours(
                cfg, bs, ue, sched, {"phy.n_re_per_rb": cfg["matched_n_re_per_rb"]}
            )
            write_se_table(RESULTS / name / "se_vs_snr.csv", curves[sched])
        write_per_ue(RESULTS / name / f"per_ue_{sched}.csv", ours, ref)
    plot_setup(name, cfg, curves)
    return rows


def write_per_ue(path: Path, ours: dict, ref: dict) -> None:
    keys = ("serving", "coupling_gain_db", "wideband_sinr_db", "tput_mbps", "bler", "frac_slots_scheduled")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ue"] + [f"{s}_{k}" for k in keys for s in ("ours", "ref")])
        for u in range(ours["tput_mbps"].size):
            w.writerow([u] + [f"{d[k][u]:.6g}" for k in keys for d in (ours, ref)])


def write_los_table(path: Path, bs, ue, b, u, los_r, los_o, wrap: bool, cfg: dict) -> None:  # type: ignore[no-untyped-def]
    """LOS fraction per 2D-distance bin (nearest wrap image), reference vs VektorRAN vs TR 38.901 UMa."""
    off = np.asarray(torus_offsets(cfg["roi_m"]) if wrap else [[0.0, 0.0]])
    dx = ue["x_m"][u][:, None] - (bs["x_m"][b][:, None] + off[None, :, 0])
    dy = ue["y_m"][u][:, None] - (bs["y_m"][b][:, None] + off[None, :, 1])
    d2d = np.min(np.hypot(dx, dy), axis=1)
    edges = np.array([0, 18, 50, 100, 150, 200, 300, 400, 600, 1000.0])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["d2d_lo_m", "d2d_hi_m", "n_links", "p_los_ref", "p_los_ours", "p_los_38901_mid"])
        for lo, hi in itertools.pairwise(edges):
            m = (d2d >= lo) & (d2d < hi)
            if not m.any():
                continue
            mid = 0.5 * (lo + hi)
            p = 1.0 if mid <= 18 else (18 / mid + np.exp(-mid / 63) * (1 - 18 / mid))  # h_UT = 1.5 m (C' = 0)
            w.writerow([lo, hi, int(m.sum()), f"{los_r[m].mean():.4f}", f"{los_o[m].mean():.4f}", f"{p:.4f}"])


def write_se_table(path: Path, c: dict) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["snr_db", "se_ref", "se_ours", "se_ours_matched_overhead", "bler_ref", "bler_ours"])
        for u in range(c["ours"]["se_bps_hz"].size):
            w.writerow(
                [
                    f"{c['ours']['wideband_sinr_db'][u]:.3f}",
                    f"{c['ref']['se_bps_hz'][u]:.4f}",
                    f"{c['ours']['se_bps_hz'][u]:.4f}",
                    f"{c['ours_matched']['se_bps_hz'][u]:.4f}",
                    f"{c['ref']['bler'][u]:.4g}",
                    f"{c['ours']['bler'][u]:.4g}",
                ]
            )


def plot_setup(name: str, cfg: dict, curves: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = RESULTS / name
    if name.startswith("s1"):
        c = curves["round_robin"]
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        snr = c["ref"]["wideband_sinr_db"]
        ax.plot(snr, c["ref"]["se_bps_hz"], "o-", label="reference")
        ax.plot(
            c["ours"]["wideband_sinr_db"], c["ours"]["se_bps_hz"], "s-", label="VektorRAN (NR MCS table 1, 132 RE/PRB)"
        )
        if "ours_matched" in c:
            ax.plot(
                c["ours"]["wideband_sinr_db"],
                c["ours_matched"]["se_bps_hz"],
                "^--",
                label=f"VektorRAN, {cfg['matched_n_re_per_rb']} RE/PRB (overhead matched)",
            )
        g = np.linspace(snr.min(), snr.max(), 100)
        ax.plot(g, np.log2(1 + 10 ** (g / 10)), "k:", lw=1, label="Shannon")
        ax.set_xlabel("SNR [dB]")
        ax.set_ylabel("cell spectral efficiency [bit/s/Hz]")
        ax.set_ylim(0, 6)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "se_vs_snr.png", dpi=120)
        plt.close(fig)
        return
    metrics = ["coupling_gain_db", "wideband_sinr_db"] + (
        [] if cfg["n_slots"] <= cfg["warmup_slots"] else ["tput_mbps"]
    )
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4), squeeze=False)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for ax, m in zip(axes[0], metrics, strict=True):
        scheds = list(curves) if m == "tput_mbps" else list(curves)[:1]
        for i, s in enumerate(scheds):
            for who, ls in (("ours", "-"), ("ref", "--")):
                x = np.sort(curves[s][who][m][np.isfinite(curves[s][who][m])])
                lab = f"{'VektorRAN' if who == 'ours' else 'reference'}" + (f" {s}" if m == "tput_mbps" else "")
                ax.step(x, np.arange(1, x.size + 1) / x.size, ls, where="post", color=colors[i], label=lab)
        ax.set_xlabel(m)
        ax.set_ylabel("CDF")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(out / "cdf.png", dpi=120)
    plt.close(fig)


COLS = ["setup", "scheduler", "metric"] + [f"{s}_{k}" for k in ("mean", "p5", "p50", "p95") for s in ("ours", "ref")]
COLS += ["ks", "same_serving_frac"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("setups", nargs="*", default=list(SETUPS))
    ap.add_argument("--reference", help="directory with <setup>/ generic reference CSVs (env VEKTORRAN_REFERENCE_DATA)")
    ap.add_argument("--export-setups", metavar="DIR", help="write the setup configs (JSON) and exit")
    a = ap.parse_args(argv)
    if a.export_setups:
        export_setups(Path(a.export_setups))
        return 0
    root = reference_root(a.reference)
    rows: list[dict] = []
    for name in a.setups:
        rows += compare_setup(name, SETUPS[name], root / name)
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / ("comparison.csv" if set(a.setups) == set(SETUPS) else f"comparison_{'_'.join(a.setups)}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    for r in rows:
        print(
            f"{r['setup']:<24} {r['scheduler']:<12} {r['metric']:<36} "
            + " ".join(
                f"{k}={r.get(f'ours_{k}', np.nan):8.3f}/{r.get(f'ref_{k}', np.nan):8.3f}"
                for k in ("mean", "p5", "p50", "p95")
            )
            + f" ks={r['ks']:.3f} same={r['same_serving_frac']:.2f}"
        )
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
