"""IMT-2020 downlink spectral-efficiency evaluation (ITU-R M.2412-0 §7.1.1-7.1.2, M.2410-0 §4.4-4.5).

Runs full-buffer system-level drops of the eMBB test environments of M.2412-0 Table 5 (configuration A)
through the plain user-facing API (``Simulator`` + YAML overrides) and reports

* average spectral efficiency  SE_avg = sum_i R_i / (T · W · M)   [bit/s/Hz/TRxP]  (§7.1.1),
* 5th-percentile user spectral efficiency, the 5 % point of the CDF of R_i / (T · W)  [bit/s/Hz] (§7.1.2),

with R_i the correctly received bits of UE i in the measurement window T (full buffer: T_i = T), W the
simulated (FDD downlink) channel bandwidth and M the number of TRxPs; both pooled over all drops. The result is
compared with the M.2410-0 minimum requirements. The geometry (coupling gain, wideband SINR) CDF percentiles of
each drop are reported too. See ``docs/imt2020.md`` for the parameter mapping and the deviations.

Usage::

    python scripts/imt2020_eval.py                          # dense_urban, inh, rural; defaults below
    python scripts/imt2020_eval.py dense_urban --drops 10 --slots 400 --seed 1
    python scripts/imt2020_eval.py inh --smoke              # tiny run (for tests)

PT-BR: Avaliação de eficiência espectral de enlace de descida (DL) IMT-2020 (ITU-R M.2412-0 §7.1.1-7.1.2, M.2410-0
§4.4-4.5).

Executa realizações em nível de sistema com buffer cheio dos ambientes de teste eMBB da Tabela 5 da M.2412-0
(configuração A) pela API pública (``Simulator`` + sobrescritas YAML) e reporta a eficiência espectral média
SE_avg = soma_i R_i / (T · W · M) [bit/s/Hz/TRxP] (§7.1.1) e a eficiência espectral do usuário no 5º percentil, o
ponto de 5 % da CDF de R_i / (T · W) [bit/s/Hz] (§7.1.2), com R_i os bits recebidos corretamente pelo UE i na
janela de medição T (buffer cheio: T_i = T), W a banda do canal simulado (DL FDD) e M o número de TRxPs;
ambos agregados sobre todas as realizações. O resultado é comparado com os requisitos mínimos da M.2410-0. Os percentis
da CDF de geometria (ganho de acoplamento, SINR de banda larga) de cada realização também são reportados. Ver
``docs/imt2020.md`` para o mapeamento de parâmetros e os desvios. Uso: ver os comandos acima.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field

import numpy as np

#: M.2410-0 Tables 1-2, downlink: (average SE [bit/s/Hz/TRxP], 5th-percentile user SE [bit/s/Hz]).
# PT: M.2410-0 Tabelas 1-2, DL: (SE média [bit/s/Hz/TRxP], SE do usuário no 5º percentil [bit/s/Hz]).
REQUIREMENTS = {"inh": (9.0, 0.3), "dense_urban": (7.8, 0.225), "rural": (3.3, 0.12)}

#: PDSCH REs per PRB and slot after the L1 overhead of 3GPP TR 37.910 V16.1.0 Table B.3.1.1-2 (OH1, FDD, FR1) at
#: 10 MHz / 15 kHz (52 PRB, 1 ms slots; see ``docs/imt2020.md`` §3): 168 REs minus PDCCH 24 PRB x 12 RE / 52 PRB
#: (5.54), DMRS 16, TRS 12/20 (0.60), CSI-RS 8/20 (0.40) and one SSB of 960 RE per 20 slots / 52 PRB (0.92)
#: = 144.5, rounded down.
# PT: REs de PDSCH por PRB e slot após a sobrecarga de L1 da 3GPP TR 37.910 V16.1.0 Tabela B.3.1.1-2 (OH1, FDD, FR1)
# PT: em 10 MHz / 15 kHz (52 PRB, slots de 1 ms; ver ``docs/imt2020.md`` §3): 168 REs menos PDCCH 24 PRB x 12 RE /
# PT: 52 PRB (5,54), DMRS 16, TRS 12/20 (0,60), CSI-RS 8/20 (0,40) e um SSB de 960 RE a cada 20 slots / 52 PRB
# PT: (0,92) = 144,5, arredondado para baixo.
N_RE_OVERHEAD = 144
THERMAL_DBM_HZ = -174.0


@dataclass(frozen=True)
class Environment:
    """M.2412-0 Table 5 configuration A of one eMBB test environment, as mapped to VektorRAN.

    PT-BR: Configuração A da Tabela 5 da M.2412-0 de um ambiente de teste eMBB, mapeada para o VektorRAN.
    """

    name: str
    fc_ghz: float
    tx_power_dbm: float  # per TRxP for the 10 MHz FDD DL carrier / PT: por TRxP para a portadora DL FDD de 10 MHz
    deployment: dict
    scenario: str
    elec_tilt_deg: float
    g_max_dbi: float
    speed_indoor_kmh: float
    speed_outdoor_kmh: float
    los: dict | None = None
    extra: dict = field(default_factory=dict)


ENVIRONMENTS = {
    "dense_urban": Environment(
        name="dense_urban",
        fc_ghz=4.0,
        tx_power_dbm=41.0,  # Tab. 5b: 41 dBm for 10 MHz / PT: Tab. 5b: 41 dBm para 10 MHz
        deployment={
            "name": "imt2020_dense_urban",
            "params": {"n_rings": 2, "isd_m": 200.0, "ue_per_cell": 10},
        },
        scenario="uma",
        elec_tilt_deg=102.0,
        g_max_dbi=8.0,
        speed_indoor_kmh=3.0,
        speed_outdoor_kmh=30.0,
    ),
    "inh": Environment(
        name="inh",
        fc_ghz=4.0,
        tx_power_dbm=21.0,  # Tab. 5a: 21 dBm for 10 MHz / PT: Tab. 5a: 21 dBm para 10 MHz
        deployment={
            "name": "inh_office",
            "params": {"n_sectors": 3, "ue_per_cell": 10, "h_ut_m": 1.5},
        },
        scenario="inh_office",
        elec_tilt_deg=110.0,
        g_max_dbi=5.0,
        speed_indoor_kmh=3.0,
        speed_outdoor_kmh=3.0,
        los={"name": "tr38901", "params": {"variant": "open"}},
    ),
    "rural": Environment(
        name="rural",
        fc_ghz=0.7,
        tx_power_dbm=46.0,  # Tab. 5c: 46 dBm for 10 MHz / PT: Tab. 5c: 46 dBm para 10 MHz
        deployment={
            "name": "imt2020_rural",
            "params": {"n_rings": 2, "isd_m": 1732.0, "ue_per_cell": 10},
        },
        scenario="rma",
        elec_tilt_deg=92.0,
        g_max_dbi=8.0,
        speed_indoor_kmh=3.0,
        speed_outdoor_kmh=120.0,
    ),
}

BANDWIDTH_MHZ = 10.0  # FDD 10 MHz + 10 MHz (Tab. 5): only the DL carrier is simulated / PT: só a portadora DL
UE_NOISE_FIGURE_DB = 7.0  # Tab. 5a-c / PT: Tab. 5a-c


def overrides(
    env: Environment, *, n_tx: int, n_rx: int, layers: int, n_re: int, mu_users: int = 1, smoke: bool = False
) -> dict:
    """Override dict (on top of the ``3gpp_uma_mimo`` catalog scenario) for one environment.

    PT-BR: Dicionário de sobrescritas (sobre o cenário de catálogo ``3gpp_uma_mimo``) para um ambiente.
    """
    dep = json.loads(json.dumps(env.deployment))
    if smoke:  # 7 sites (or the 12-site room) and 2 UEs per TRxP / PT: 7 sítios (ou a sala de 12 sítios) e 2 UEs
        if "n_rings" in dep["params"]:
            dep["params"]["n_rings"] = 1
        dep["params"]["ue_per_cell"] = 2
    out = {
        "results.record": False,
        "simulation.numerology": 0,  # 15 kHz SCS: 52 PRB in 10 MHz / PT: SCS de 15 kHz: 52 PRB em 10 MHz
        "carrier.fc_ghz": env.fc_ghz,
        "carrier.bandwidth_mhz": BANDWIDTH_MHZ,
        "carrier.bs_tx_power_dbm": env.tx_power_dbm,
        "carrier.ue_noise_figure_db": UE_NOISE_FIGURE_DB,
        "carrier.n_tx": n_tx,
        "carrier.n_rx": n_rx,
        "phy.max_layers": layers,
        "phy.n_re_per_rb": n_re,
        "deployment": dep,
        "channel.scenario": env.scenario,
        "antenna": {
            "name": "tr38901_panel",
            "params": {"m": 10, "n": 1, "p": 1, "elec_tilt_deg": env.elec_tilt_deg, "g_max_dbi": env.g_max_dbi},
        },
        "mobility": {
            "name": "linear",  # fixed speed per class, uniform direction (Tab. 5)
            # PT: velocidade fixa por classe, direção uniforme (Tab. 5)
            "params": {
                "speed_dist": "per_class",
                "speed_indoor_kmh": env.speed_indoor_kmh,
                "speed_outdoor_kmh": env.speed_outdoor_kmh,
            },
        },
        "traffic": {"name": "full_buffer", "params": {}},
    }
    if mu_users > 1:  # MU-MIMO: semi-orthogonal user selection over PF / PT: MU-MIMO: seleção semi-ortogonal sobre PF
        out["mac.scheduler"] = {"name": "mu_sus", "params": {"max_users": mu_users}}
    if env.los is not None:
        out["channel.los"] = env.los
    out.update(env.extra)
    return out


class _BitCounter:
    """Observer: per-UE delivered bits after ``warmup`` slots of the current drop.

    PT-BR: Observador: bits entregues por UE após ``warmup`` slots da realização atual.
    """

    def __init__(self, n_ues: int, warmup: int):
        self.bits = np.zeros(n_ues)
        self.warmup = warmup
        self.slot = 0
        self.measured = 0

    def on_slot(self, report) -> None:
        self.slot += 1
        if self.slot > self.warmup:
            self.bits += np.asarray(report.ue["served_bits"], dtype=float)
            self.measured += 1


def spectral_efficiency(bits: np.ndarray, t_s: float, w_hz: float, n_trxp: int) -> tuple[np.ndarray, float]:
    """Per-UE SE r_i = R_i / (T · W) (§7.1.2) and the drop's average SE sum_i R_i / (T · W · M) (§7.1.1).

    PT-BR: SE por UE r_i = R_i / (T · W) (§7.1.2) e a SE média da realização soma_i R_i / (T · W · M) (§7.1.1).
    """
    se_u = np.asarray(bits, dtype=float) / (t_s * w_hz)
    return se_u, float(se_u.sum() / n_trxp)


def geometry(sim, env: Environment) -> dict[str, np.ndarray]:
    """Coupling gain and wideband geometry SINR of the serving TRxP (all TRxPs at full power) of the drop.

    PT-BR: Ganho de acoplamento e SINR de geometria de banda larga do TRxP servidor (todos os TRxPs em potência
    plena) da realização.
    """
    cg = np.asarray(sim.links.coupling_db, dtype=float)  # [C,U] G − PL + SF (dB)
    # PT: [C,U] G − PL + SF (dB)
    serv = np.argmax(cg, axis=0)
    u = np.arange(cg.shape[1])
    p = 10.0 ** ((env.tx_power_dbm + cg) / 10.0)
    s = p[serv, u]
    noise = 10.0 ** ((THERMAL_DBM_HZ + 10.0 * math.log10(BANDWIDTH_MHZ * 1e6) + UE_NOISE_FIGURE_DB) / 10.0)
    return {"coupling_gain_db": cg[serv, u], "geometry_sinr_db": 10.0 * np.log10(s / (p.sum(axis=0) - s + noise))}


def evaluate(
    env_name: str,
    *,
    drops: int = 5,
    slots: int = 400,
    warmup: int = 100,
    seed: int = 1,
    n_tx: int = 4,
    n_rx: int = 2,
    layers: int = 2,
    n_re: int = N_RE_OVERHEAD,
    mu_users: int = 1,
    smoke: bool = False,
    verbose: bool = False,
) -> dict:
    """Run ``drops`` drops of ``slots`` slots (first ``warmup`` discarded) and return the M.2410 metrics.

    PT-BR: Executa ``drops`` realizações de ``slots`` slots (os primeiros ``warmup`` descartados) e retorna as métricas
    da M.2410.
    """
    from vektorran.core.engine import Simulator

    if not 0 <= warmup < slots:
        raise ValueError(f"need 0 <= warmup < slots, got warmup={warmup}, slots={slots}")
    env = ENVIRONMENTS[env_name]
    ov = overrides(env, n_tx=n_tx, n_rx=n_rx, layers=layers, n_re=n_re, mu_users=mu_users, smoke=smoke)
    t0 = time.perf_counter()
    sim = Simulator("3gpp_uma_mimo", seed=seed, overrides=ov)
    n_cells, n_ues = sim.info.n_cells, sim.info.n_ues
    w_hz = BANDWIDTH_MHZ * 1e6
    se_user: list[np.ndarray] = []
    se_cell: list[float] = []
    geo: dict[str, list[np.ndarray]] = {"coupling_gain_db": [], "geometry_sinr_db": []}
    for d in range(drops):
        if d:
            sim.reset(seed + d)
        for k, v in geometry(sim, env).items():
            geo[k].append(v)
        ctr = _BitCounter(n_ues, warmup)
        sim.add_observer(ctr)
        sim.run(slots)
        sim.remove_observer(ctr)
        t_meas = ctr.measured * sim.info.slot_duration_s
        se_u, se_c = spectral_efficiency(ctr.bits, t_meas, w_hz, n_cells)
        se_user.append(se_u)
        se_cell.append(se_c)
        if verbose:
            print(
                f"  [{env_name}] drop {d + 1}/{drops} seed {seed + d}: SE_avg {se_cell[-1]:.3f}, "
                f"p5 {np.percentile(se_u, 5):.4f} ({time.perf_counter() - t0:.0f} s)",
                file=sys.stderr,
                flush=True,
            )
    users = np.concatenate(se_user)
    req_avg, req_p5 = REQUIREMENTS[env_name]
    avg = float(np.mean(se_cell))
    p5 = float(np.percentile(users, 5))
    g = {k: np.concatenate(v) for k, v in geo.items()}
    return {
        "env": env_name,
        "avg_se": avg,
        "avg_se_ci95": float(1.96 * np.std(se_cell, ddof=1) / math.sqrt(drops)) if drops > 1 else float("nan"),
        "p5_se": p5,
        "p50_se": float(np.percentile(users, 50)),
        "req_avg_se": req_avg,
        "req_p5_se": req_p5,
        "pass_avg": avg >= req_avg,
        "pass_p5": p5 >= req_p5,
        "n_trxp": n_cells,
        "n_ues": n_ues,
        "drops": drops,
        "slots": slots,
        "warmup": warmup,
        "seeds": [seed + d for d in range(drops)],
        "n_tx": n_tx,
        "n_rx": n_rx,
        "layers": layers,
        "n_re_per_rb": n_re,
        "mu_users": mu_users,
        "geometry_pct": {
            k: dict(zip(("p5", "p50", "p95"), np.percentile(v, (5, 50, 95)).round(2).tolist(), strict=True))
            for k, v in g.items()
        },
        "runtime_s": time.perf_counter() - t0,
    }


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point: run the selected environments and print the M.2410 comparison table.

    PT-BR: Ponto de entrada de linha de comando: executa os ambientes escolhidos e imprime a tabela de comparação
    com a M.2410.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("envs", nargs="*", help=f"any of {list(ENVIRONMENTS)} (default: all three)")
    ap.add_argument("--drops", type=int, default=10)
    ap.add_argument("--slots", type=int, default=400, help="slots per drop (1 ms each at 15 kHz)")
    ap.add_argument("--warmup", type=int, default=100, help="slots discarded at the start of each drop")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-tx", type=int, default=4)
    ap.add_argument("--n-rx", type=int, default=2)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--n-re", type=int, default=N_RE_OVERHEAD, help="PDSCH REs per PRB after overhead")
    ap.add_argument("--mu-users", type=int, default=1, help=">1: MU-MIMO (mu_sus) with this many UEs per RB")
    ap.add_argument("--smoke", action="store_true", help="tiny layout (CI)")
    ap.add_argument("--json", help="write the results to this JSON file")
    a = ap.parse_args(argv)
    if not 0 <= a.warmup < a.slots:
        ap.error(f"need 0 <= --warmup < --slots (got {a.warmup}, {a.slots})")
    envs = a.envs or list(ENVIRONMENTS)
    bad = [e for e in envs if e not in ENVIRONMENTS]
    if bad:
        ap.error(f"unknown environment(s) {bad}; choose from {list(ENVIRONMENTS)}")
    rows = []
    print("| environment | avg SE [bit/s/Hz/TRxP] | req. | 5th-pct user SE [bit/s/Hz] | req. | TRxP | drops |")
    print("|---|---|---|---|---|---|---|")
    for e in envs:
        r = evaluate(
            e,
            drops=a.drops,
            slots=a.slots,
            warmup=a.warmup,
            seed=a.seed,
            n_tx=a.n_tx,
            n_rx=a.n_rx,
            layers=a.layers,
            n_re=a.n_re,
            mu_users=a.mu_users,
            smoke=a.smoke,
            verbose=True,
        )
        rows.append(r)
        print(
            f"| {e} | {r['avg_se']:.2f} +/- {r['avg_se_ci95']:.2f} | {r['req_avg_se']:g} "
            f"{'PASS' if r['pass_avg'] else 'FAIL'} | {r['p5_se']:.3f} | {r['req_p5_se']:g} "
            f"{'PASS' if r['pass_p5'] else 'FAIL'} | {r['n_trxp']} | {r['drops']} |",
            flush=True,
        )
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
