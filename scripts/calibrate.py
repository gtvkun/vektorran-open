"""TR 38.901 §7.8.1 large-scale calibration (``docs/specs/calibration.md`` §3).

Runs the large-scale-only campaigns of Table 7.8-1 (no fast fading) through the engine's own
large-scale pipeline (``Simulator.reset`` → deployment, LOS, pathloss incl. O2I, shadowing,
antenna gains with the 10x1 column tilt) and compares the CDF percentiles of

* coupling gain of the serving cell, CG = G_BS − PL + SF  (= −coupling loss, eq. C-1),
* geometry SINR with white noise and SIR without noise (eq. C-2, all cells at full power),

with the across-company reference of 3GPP R1-165974 (``tests/calibration/r1_165974_large_scale.csv``,
see ``docs/calibration_reference.md``). Acceptance (eq. C-3): |Δ(p)| ≤ max(1 dB, 2·s(p)) for
p ∈ {5, 10, 50, 90, 95} %, plus the KS distance to the mean reference CDF.

Usage::

    python scripts/calibrate.py                       # all 9 campaigns, 20 drops
    python scripts/calibrate.py uma:6 umi:30 --drops 5 --seed 1

PT-BR: Calibração de grande escala da TR 38.901 §7.8.1 (``docs/specs/calibration.md`` §3).

Executa as campanhas apenas de grande escala da Tabela 7.8-1 (sem desvanecimento rápido) pelo próprio pipeline de grande
escala do motor (``Simulator.reset`` → implantação, LOS, perda de percurso incl. O2I, sombreamento, ganhos de
antena com o tilt da coluna 10x1) e compara os percentis da CDF de

* ganho de acoplamento da célula servidora, CG = G_BS − PL + SF (= −perda de acoplamento, eq. C-1),
* SINR de geometria com ruído branco e SIR sem ruído (eq. C-2, todas as células em potência plena),

com a referência entre empresas da 3GPP R1-165974 (``tests/calibration/r1_165974_large_scale.csv``, ver
``docs/calibration_reference.md``). Aceitação (eq. C-3): |Δ(p)| ≤ max(1 dB, 2·s(p)) para p ∈ {5, 10, 50, 90, 95}
%, mais a distância KS até a CDF de referência média. Uso: ver os comandos acima.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REF_CSV = Path(__file__).resolve().parents[1] / "tests" / "calibration" / "r1_165974_large_scale.csv"
METRICS = ("coupling_gain_db", "geometry_sinr_db", "geometry_sir_db")
PERCENTILES = (5, 10, 50, 90, 95)
CAMPAIGNS = tuple((s, f) for s in ("uma", "umi", "inh") for f in (6.0, 30.0, 70.0))
UE_NOISE_FIGURE_DB = 9.0  # Tab. 7.8-1


@dataclass(frozen=True)
class Campaign:
    """Table 7.8-1 settings of one (scenario, carrier frequency).

    PT-BR: Configuração da Tabela 7.8-1 de um (cenário, frequência da portadora).
    """

    scenario: str
    fc_ghz: float

    @property
    def bandwidth_mhz(self) -> float:
        return 20.0 if self.fc_ghz < 10 else 100.0

    @property
    def tx_power_dbm(self) -> float:
        if self.scenario == "inh":
            return 24.0
        if self.fc_ghz < 10:
            return 49.0 if self.scenario == "uma" else 44.0
        return 35.0

    @property
    def noise_dbm(self) -> float:
        return -174.0 + 10.0 * math.log10(self.bandwidth_mhz * 1e6) + UE_NOISE_FIGURE_DB

    def overrides(self) -> dict:
        tilt = 110.0 if self.scenario == "inh" else 102.0
        if self.scenario == "inh":
            dep = {"name": "inh_office", "params": {"n_sectors": 3, "ue_per_cell": 10}}
            scen = "inh_office"
        else:
            dep = {"name": self.scenario, "params": {"n_rings": 2, "ue_per_cell": 10, "indoor_ratio": 0.8}}
            scen = self.scenario
        out = {
            "results.record": False,
            "simulation.numerology": 1 if self.fc_ghz < 10 else 3,
            "carrier.fc_ghz": self.fc_ghz,
            "carrier.bandwidth_mhz": self.bandwidth_mhz,
            "carrier.bs_tx_power_dbm": self.tx_power_dbm,
            "carrier.ue_noise_figure_db": UE_NOISE_FIGURE_DB,
            "deployment": dep,
            "channel.scenario": scen,
            "channel.fading": {"name": "flat", "params": {}},  # no fast fading (Tab. 7.8-1)
            # PT: sem desvanecimento rápido (Tab. 7.8-1)
            "antenna": {"name": "tr38901_panel", "params": {"m": 10, "n": 1, "p": 1, "elec_tilt_deg": tilt}},
            "phy.csi": {"name": "ideal", "params": {}},
            "phy.link_abstraction": {"name": "shannon", "params": {}},
            "phy.link_adaptation": {"name": "shannon", "params": {}},
            "phy.harq": {"name": "none", "params": {}},
            "traffic": {"name": "full_buffer", "params": {}},
        }
        if self.scenario == "inh":  # Tab. 7.8-1: Indoor-office = open office (LOS prob. eq. P-25)
            # PT: Tab. 7.8-1: Indoor-office = escritório aberto (prob. de LOS eq. P-25)
            out["channel.los"] = {"name": "tr38901", "params": {"variant": "open"}}
        return out


def drop_metrics(sim, camp: Campaign) -> dict[str, np.ndarray]:
    """Per-UE metrics of the current drop (eqs. C-1, C-2) from ``sim.links``.

    PT-BR: Métricas por UE da realização atual (eqs. C-1, C-2) a partir de ``sim.links``.
    """
    cg = np.asarray(sim.links.coupling_db, dtype=float)  # [C,U] G − PL + SF (gain, dB)
    # PT: [C,U] G − PL + SF (ganho, dB)
    serv = np.argmax(cg, axis=0)  # min coupling loss, 0 dB handover margin
    # PT: perda de acoplamento mínima, margem de handover de 0 dB
    u = np.arange(cg.shape[1])
    p_mw = 10.0 ** ((camp.tx_power_dbm + cg) / 10.0)  # total power of every cell / PT: potência total de toda célula
    s = p_mw[serv, u]
    i = p_mw.sum(axis=0) - s
    n = 10.0 ** (camp.noise_dbm / 10.0)
    return {
        "coupling_gain_db": cg[serv, u],
        "geometry_sinr_db": 10.0 * np.log10(s / (i + n)),
        "geometry_sir_db": 10.0 * np.log10(s / i),
    }


def run_campaign(camp: Campaign, drops: int = 20, seed: int = 1) -> dict[str, np.ndarray]:
    """Samples of every metric over ``drops`` independent drops.

    PT-BR: Amostras de toda métrica sobre ``drops`` realizações independentes.
    """
    from vektorran.core.engine import Simulator

    sim = Simulator("3gpp_uma", seed=seed, overrides=camp.overrides())
    out: dict[str, list[np.ndarray]] = {m: [] for m in METRICS}
    for d in range(drops):
        if d:
            sim.reset(seed + d)
        for k, v in drop_metrics(sim, camp).items():
            out[k].append(v)
    return {k: np.concatenate(v) for k, v in out.items()}


def load_reference(path: Path = REF_CSV) -> dict[tuple[str, float, str], dict[str, np.ndarray]]:
    """{(scenario, fc_ghz, metric): {"p", "mean", "std", "min", "max"}} (percentiles 0..100).

    PT-BR: {(scenario, fc_ghz, metric): {"p", "mean", "std", "min", "max"}} (percentis 0..100).
    """
    rows: dict[tuple[str, float, str], list[dict[str, str]]] = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(line for line in f if not line.startswith("#")):
            rows.setdefault((r["scenario"], float(r["fc_ghz"]), r["metric"]), []).append(r)
    return {
        k: {
            c: np.array([float(r[c if c != "p" else "percentile"]) for r in v])
            for c in ("p", "mean", "std", "min", "max")
        }
        for k, v in rows.items()
    }


def compare(samples: np.ndarray, ref: dict[str, np.ndarray], percentiles=PERCENTILES) -> dict:
    """Percentile deltas, C-3 tolerance, and KS distance to the mean reference CDF.

    PT-BR: Diferenças de percentil, tolerância C-3 e distância KS até a CDF de referência média.
    """
    p = np.asarray(percentiles, dtype=float)
    ours = np.percentile(samples, p)
    mean = np.interp(p, ref["p"], ref["mean"])
    std = np.interp(p, ref["p"], ref["std"])
    tol = np.maximum(1.0, 2.0 * std)
    inner = (ref["p"] >= 1) & (ref["p"] <= 99)  # 0/100 % are the (noisy) extremes
    # PT: 0/100 % são os extremos (ruidosos)
    x = np.sort(samples)
    f_ours = np.arange(1, x.size + 1) / x.size
    xr, pr = np.maximum.accumulate(ref["mean"][inner]), ref["p"][inner] / 100.0
    f_ref = np.interp(x, xr, pr, left=0.0, right=1.0)
    rng = (x >= xr[0]) & (x <= xr[-1])
    ks = float(np.max(np.abs(f_ours - f_ref)[rng])) if rng.any() else 1.0
    return {
        "p": p,
        "ours": ours,
        "ref": mean,
        "delta": ours - mean,
        "tol": tol,
        "pass": np.abs(ours - mean) <= tol,
        "ks": ks,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("campaigns", nargs="*", help="scenario:fc_ghz, e.g. uma:6 (default: all 9)")
    ap.add_argument("--drops", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    camps = (
        [Campaign(s, float(f)) for s, f in (c.split(":") for c in a.campaigns)]
        if a.campaigns
        else [Campaign(s, f) for s, f in CAMPAIGNS]
    )
    ref = load_reference()
    ok_all = True
    print("| campaign | metric | " + " | ".join(f"p{int(p)} VR / ref (d, tol)" for p in PERCENTILES) + " | KS |")
    print("|---" * (3 + len(PERCENTILES)) + "|")
    for camp in camps:
        s = run_campaign(camp, a.drops, a.seed)
        for m in METRICS:
            c = compare(s[m], ref[(camp.scenario, camp.fc_ghz, m)])
            ok_all &= bool(c["pass"].all())
            cells = [
                f"{o:.1f} / {r:.1f} ({d:+.1f}, {t:.1f}){'' if ok else ' FAIL'}"
                for o, r, d, t, ok in zip(c["ours"], c["ref"], c["delta"], c["tol"], c["pass"], strict=True)
            ]
            print(
                f"| {camp.scenario} {camp.fc_ghz:g} GHz | {m} | " + " | ".join(cells) + f" | {c['ks']:.3f} |",
                flush=True,
            )
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
