"""Cross-simulator comparison with Simu5G 1.9.0 (OMNeT++ 6.5.0 + INET 4.7.0) on a shared UMa drop.

The case: TR 38.901 UMa at 2 GHz, 7 sites x 3 sectors (ISD 500 m, no wrap-around, BS at 25 m, outdoor UEs at
1.5 m), 10 MHz FDD downlink at 15 kHz (52 RBs), 46 dBm, SISO, the 3-sector element pattern that both tools have
(65 deg horizontal and vertical HPBW, 30 dB front-back, no tilt, 8 dBi), ``--ue-per-cell`` stationary UEs per
sector attached to the strongest cell, saturated downlink traffic and a PF (or max C/I, round-robin) scheduler.
Both simulators get the same UE positions: ``gen`` builds each drop with VektorRAN (seed ``--seed`` + drop) and
writes them into the Simu5G ini files.

Subcommands:

* ``gen`` writes the Simu5G case (network NED, IPv4 config, one ini per drop with the gNB and UE positions,
  and a layout CSV per drop) from the templates in ``validation/reference/simu5g``;
* ``run`` runs VektorRAN on the same drops (``Simulator`` + overrides of the ``3gpp_uma`` catalog scenario) and
  writes one CSV row per UE and drop;
* ``parse`` turns the Simu5G scalars (``opp_scavetool export -F CSV-R``) into a per-UE CSV with the same
  columns, inferring the serving cell from the serving distance and the sector boresights;
* ``compare`` prints the percentiles, their differences and the two-sample Kolmogorov-Smirnov statistic of each
  metric (per UE and per cell), optionally a CDF plot.

SINR quantities (dB): ``wb_sinr_db`` is the per-UE mean, over the CQI computations, of the dB-average over all
RBs of the per-RB SINR with every other cell transmitting (Simu5G ``measuredSinrDl``); ``rx_sinr_db`` is the
per-UE mean, over the received transport blocks, of the dB-average over the allocated RBs (Simu5G
``rcvdSinrDl``). ``throughput_mbps`` is the MAC throughput after the warm-up (VektorRAN: decoded TB bits; Simu5G:
the bytes the UE MAC hands to RLC).

Usage::

    python scripts/cross_sim_simu5g.py gen --drops 4 --out <CASE_DIR>
    python scripts/cross_sim_simu5g.py run --drops 4 --scheduler pf --out validation/results/cross_sim_simu5g/vr_pf.csv
    python scripts/cross_sim_simu5g.py parse --case <CASE_DIR> --scalars <CSV_DIR> --config PF --out s5g_pf.csv
    python scripts/cross_sim_simu5g.py compare --simu5g s5g_pf.csv --vr vr_pf.csv --plot cdf.png
    python scripts/cross_sim_simu5g.py run --smoke --out /tmp/x.csv      # tiny run (tests)

PT-BR: Comparação entre simuladores com o Simu5G 1.9.0 (OMNeT++ 6.5.0 + INET 4.7.0) sobre uma mesma realização de
UMa. O caso: UMa da TR 38.901 em 2 GHz, 7 sítios x 3 setores (ISD de 500 m, sem wrap-around, ERB a 25 m, UEs
externos a 1,5 m), enlace de descida (DL) FDD de 10 MHz em 15 kHz (52 RBs), 46 dBm, SISO, o diagrama de elemento
setorial que as duas ferramentas têm (HPBW horizontal e vertical de 65 graus, 30 dB de razão frente-costas, sem
inclinação, 8 dBi), ``--ue-per-cell`` UEs estacionários por setor ligados à célula mais forte, tráfego de DL saturado
e escalonador PF (ou max C/I, round robin). Os dois simuladores recebem as mesmas posições de UE: ``gen`` monta cada
realização com o VektorRAN (semente ``--seed`` + realização) e as grava nos ini do Simu5G. ``gen`` grava o caso do
Simu5G (NED da rede, configuração IPv4, um ini por realização com as posições das gNBs e dos UEs e um CSV de layout
por realização) a partir dos modelos em ``validation/reference/simu5g``; ``run`` executa o VektorRAN nas mesmas
realizações (``Simulator`` + sobrescritas do cenário de catálogo ``3gpp_uma``) e grava uma linha de CSV por UE e
realização; ``parse`` converte os escalares do Simu5G (``opp_scavetool export -F CSV-R``) num CSV por UE com as
mesmas colunas, inferindo a célula servidora pela distância à servidora e pelos apontamentos dos setores;
``compare`` imprime os percentis, suas diferenças e a estatística de Kolmogorov-Smirnov de duas amostras de cada
métrica (por UE e por célula), opcionalmente um gráfico das CDFs. Grandezas de SINR (dB): ``wb_sinr_db`` é a média
por UE, sobre os cálculos de CQI, da média em dB sobre todos os RBs da SINR por RB com todas as outras células
transmitindo (``measuredSinrDl`` do Simu5G); ``rx_sinr_db`` é a média por UE, sobre os blocos de transporte
recebidos, da média em dB sobre os RBs alocados (``rcvdSinrDl`` do Simu5G). ``throughput_mbps`` é a vazão de MAC
após o aquecimento (VektorRAN: bits de TB decodificados; Simu5G: os bytes que a MAC do UE entrega ao RLC). Uso: ver
os comandos acima.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "validation" / "reference" / "simu5g"

PERCENTILES = (5, 10, 50, 90, 95)

#: Scheduler names: VektorRAN registry name and Simu5G ``schedulingDisciplineDl`` / ini config.
# PT: Nomes de escalonador: nome no registry do VektorRAN e ``schedulingDisciplineDl`` / config do ini do Simu5G.
SCHEDULERS = {"pf": ("proportional_fair", "PF"), "maxci": ("max_ci", "MAXCI"), "rr": ("round_robin", "DRR")}

#: Per-UE metrics compared by ``compare`` (unit for the plot label).
# PT: Métricas por UE comparadas por ``compare`` (unidade do rótulo do gráfico).
METRICS = {"wb_sinr_db": "dB", "rx_sinr_db": "dB", "throughput_mbps": "Mbit/s"}

#: Shared case (both simulators). ``n_rb`` is what VektorRAN derives for 10 MHz at 15 kHz (TS 38.101-1).
# PT: Caso comum (os dois simuladores). ``n_rb`` é o que o VektorRAN deriva para 10 MHz em 15 kHz (TS 38.101-1).
CASE: dict[str, Any] = {
    "n_rings": 1,
    "isd_m": 500.0,
    "h_bs_m": 25.0,
    "h_ut_m": 1.5,
    "min_d2d_m": 35.0,
    "fc_ghz": 2.0,
    "bandwidth_mhz": 10.0,
    "n_rb": 52,
    "tx_power_dbm": 46.0,
    "bs_gain_dbi": 8.0,
    "ue_nf_db": 7.0,
    # PF average: VektorRAN tc_slots = 100 <-> Simu5G pfAlpha = 1/100 (weight of the newest slot)
    # PT: média do PF: tc_slots = 100 no VektorRAN <-> pfAlpha = 1/100 no Simu5G (peso do slot mais novo)
    "pf_tc_slots": 100.0,
    # Simu5G CQI period (fbPeriod default, 6 TTI) and delay (fbDelay default, 1 TTI)
    # PT: período (fbPeriod padrão, 6 TTI) e atraso (fbDelay padrão, 1 TTI) do CQI do Simu5G
    "cqi_period_slots": 6,
    "cqi_delay_slots": 1,
}

#: Offset added to the VektorRAN coordinates in Simu5G (its constraint area starts at 0).
# PT: Deslocamento somado às coordenadas do VektorRAN no Simu5G (a área de restrição começa em 0).
OFFSET_M = 2000.0
#: UDP port of the UE receivers and first source port of the server senders (one per UE).
# PT: Porta UDP dos receptores dos UEs e primeira porta de origem dos emissores do servidor (uma por UE).
UE_PORT = 5001
SERVER_PORT0 = 20000


def thermal_noise_dbm(n_rb: int) -> float:
    """kTB of ``n_rb`` x 180 kHz at 290 K (-174 dBm/Hz), without the noise figure.

    PT-BR: kTB de ``n_rb`` x 180 kHz a 290 K (-174 dBm/Hz), sem a figura de ruído.
    """
    return -174.0 + 10.0 * math.log10(n_rb * 180e3)


# ----------------------------------------------------------------------------- fading / desvanecimento
FADING_NAME = "cross_sim_serving_rb_iid"


def _register_fading() -> None:
    """Register the script-local fading component once (idempotent).

    Static, independent per-RB power gains on the serving link only, every other link at its mean power: the
    small-scale model of Simu5G for stationary UEs (Jakes paths per RB at zero Doppler; the interferers are not
    faded). ``dist='jakes6'`` draws ``|sum_i exp(j phi_i)|^2 / 6`` over 6 uniform phases, the Simu5G default of
    ``numFadingPaths``; ``dist='rayleigh'`` draws Exp(1).

    PT-BR: Registra uma única vez (idempotente) o componente de desvanecimento local do script: ganhos de potência
    estáticos e independentes por RB apenas no enlace servidor, todo outro enlace em sua potência média: o modelo de
    pequena escala do Simu5G para UEs estacionários (caminhos de Jakes por RB com Doppler nulo; os interferentes não
    sofrem desvanecimento). ``dist='jakes6'`` sorteia ``|soma_i exp(j phi_i)|^2 / 6`` sobre 6 fases uniformes, o
    padrão ``numFadingPaths`` do Simu5G; ``dist='rayleigh'`` sorteia Exp(1).
    """
    from vektorran.core.registry import UnknownComponentError, get, register

    try:
        get("fading", FADING_NAME)
        return
    except UnknownComponentError:  # not registered yet / PT: ainda não registrado
        pass
    from pydantic import Field

    from vektorran.core.component import Component, ParamsModel
    from vektorran.core.interfaces import FadingOutput

    @register(
        "fading",
        FADING_NAME,
        summary="Cross-simulator helper: static i.i.d. per-RB gains on the serving link only (Simu5G-like).",
        status="experimental",
        author="VektorRAN contributors",
    )
    class ServingRbIid(Component):
        class Params(ParamsModel):
            dist: Literal["jakes6", "rayleigh"] = Field("jakes6", description="Per-RB gain distribution.")
            n_paths: int = Field(6, ge=1, le=64, description="Phasors of the 'jakes6' sum.")

        params: Params

        def reset(self, info) -> None:
            super().reset(info)
            self._g: np.ndarray | None = None
            self._serv: np.ndarray | None = None
            self._cells: np.ndarray | None = None
            self._ver = 0

        def _draw(self, shape: tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
            if self.params.dist == "rayleigh":
                return rng.standard_exponential(shape).astype(np.float32)
            ph = rng.uniform(0.0, 2.0 * np.pi, (*shape, self.params.n_paths))
            h = np.exp(1j * ph).sum(axis=-1)
            return (np.abs(h) ** 2 / self.params.n_paths).astype(np.float32)

        def channel(self, links: Any, t_s: float, rng: np.random.Generator) -> Any:
            info = self.info
            assert info is not None
            rx = np.asarray(links.rx_rb_mw, dtype=float)
            n_c, n_u = rx.shape
            if self._g is None or self._g.shape[:2] != (n_c, n_u):
                self._g = self._draw((n_c, n_u, info.n_rb), rng)
            serv = getattr(links, "serving_cell", None)
            if serv is None or np.shape(serv) != (n_u,) or np.any(np.asarray(serv) < 0):
                serv = np.argmax(rx, axis=0)
            serv = np.asarray(serv, dtype=np.int64)
            if self._serv is None or not np.array_equal(serv, self._serv):
                self._serv, self._cells, self._ver = serv.copy(), serv.copy(), self._ver + 1
            ues = np.arange(n_u, dtype=np.int64)
            return FadingOutput(
                gain=self._g[self._cells, ues],
                cells=self._cells,
                ues=ues,
                background=1.0,
                selection_version=self._ver,
                includes_antenna_gain=False,
                normalized=True,
            )


# ----------------------------------------------------------------------------- VektorRAN side / lado VektorRAN
def overrides(
    *,
    scheduler: str = "pf",
    ue_per_cell: int = 5,
    fading: str = "jakes6",
    subband: bool = False,
    deterministic: bool = False,
    smoke: bool = False,
) -> dict:
    """Override dict (on top of the ``3gpp_uma`` catalog scenario) of the shared case.

    ``scheduler``: ``pf`` / ``maxci`` / ``rr``. ``fading``: ``jakes6`` / ``rayleigh`` (serving link only, static
    per RB, as Simu5G) or ``none``. The CQI is wideband (no sub-band report), like the single CQI the Simu5G AMC
    selects for all bands with ``AVG_CQI``, so every scheduler gives the whole band of a slot to one UE, as in
    Simu5G; ``subband=True`` reports sub-band CQIs and the scheduler allocates per RB (the counterpart of the
    Simu5G default ``ROBUST_CQI``, which restricts a UE to its better bands). ``deterministic=True``: every link
    LOS, no shadowing, no fast fading (the Simu5G config ``PF_DET``).

    PT-BR: Dicionário de sobrescritas (sobre o cenário de catálogo ``3gpp_uma``) do caso comum. ``scheduler``:
    ``pf`` / ``maxci`` / ``rr``. ``fading``: ``jakes6`` / ``rayleigh`` (apenas o enlace servidor, estático por RB,
    como no Simu5G) ou ``none``. O CQI é de banda larga (sem relato por sub-banda), como o CQI único que o AMC do
    Simu5G escolhe para todas as bandas com ``AVG_CQI``, então todo escalonador dá a banda inteira de um slot a um UE,
    como no Simu5G; ``subband=True`` relata CQIs por sub-banda e o escalonador aloca por RB (a contrapartida do
    padrão ``ROBUST_CQI`` do Simu5G, que restringe um UE às suas bandas melhores). ``deterministic=True``: todo
    enlace LOS, sem sombreamento, sem desvanecimento rápido (a config ``PF_DET`` do Simu5G).
    """
    if scheduler not in SCHEDULERS:
        raise ValueError(f"unknown scheduler {scheduler!r} (choices: {sorted(SCHEDULERS)})")
    if fading not in ("jakes6", "rayleigh", "none"):
        raise ValueError(f"unknown fading {fading!r}")
    c = CASE
    if fading == "none" or deterministic:
        fad: Any = "flat"
    else:
        _register_fading()
        fad = {"name": FADING_NAME, "params": {"dist": fading}}
    out = {
        "results.record": False,
        "simulation.numerology": 0,  # 15 kHz: 52 RBs in 10 MHz / PT: 15 kHz: 52 RBs em 10 MHz
        "carrier.fc_ghz": c["fc_ghz"],
        "carrier.bandwidth_mhz": c["bandwidth_mhz"],
        "carrier.bs_tx_power_dbm": c["tx_power_dbm"],
        "carrier.ue_noise_figure_db": c["ue_nf_db"],
        "deployment": {
            "name": "hex_38901",
            "params": {
                "n_rings": c["n_rings"],
                "isd_m": c["isd_m"],
                "h_bs_m": c["h_bs_m"],
                "ue_per_cell": 1 if smoke else ue_per_cell,
                "ue_drop": "per_cell",
                "min_d2d_m": c["min_d2d_m"],
                "wrap_around": False,
                "mech_downtilt_deg": 0.0,
                "indoor_ratio": 0.0,
                "in_car_ratio": 0.0,
                "ue_height_model": "fixed",
                "h_ut_m": c["h_ut_m"],
            },
        },
        "mobility": {"name": "static", "params": {"virtual_velocity": False}},
        # one i.i.d. log-normal value per (site, UE), as the Simu5G medium keeps it per site and UE
        # PT: um valor log-normal i.i.d. por (sítio, UE), como o meio do Simu5G o guarda por sítio e UE
        "channel.shadowing": "iid",
        "channel.fading": fad,
        # TR 38.901 element: 65 deg H/V HPBW, 30 dB caps, 8 dBi, no tilt (= Simu5G ANISOTROPIC pattern)
        # PT: elemento da TR 38.901: HPBW H/V de 65 graus, limites de 30 dB, 8 dBi, sem inclinação
        "antenna": {"name": "tr38901_element", "params": {"g_max_dbi": c["bs_gain_dbi"]}},
        "phy.csi": {
            "name": "cqi",
            "params": {
                "period_slots": c["cqi_period_slots"],
                "delay_slots": c["cqi_delay_slots"],
                "report_subband": subband,
                "cqi_table": 2,
            },
        },
        # 256QAM tables, as the Simu5G NR AMC / PT: tabelas 256QAM, como o AMC NR do Simu5G
        "phy.link_adaptation": {"name": "olla", "params": {"bler_target": 0.1, "mcs_table": 2}},
        "mac.scheduler": SCHEDULERS[scheduler][0],
        "mac.tc_slots": c["pf_tc_slots"],
        "traffic": {"name": "full_buffer", "params": {}},
        "rrm.association": "max_rx_power",
    }
    if deterministic:
        out.update({"channel.los": "always_los", "channel.shadowing": "none"})
    return out


def _serving_sinr_rb(sim: Any, active: Any) -> np.ndarray:
    """[U, B] linear SINR per RB on the serving link with the interferers active on ``active`` [C, B] (``None`` =
    every cell on every RB). The engine has no public per-RB accessor (``Simulator.sinr_wb_matrix_db`` is wideband
    only), so this is the one place that calls the private ``Simulator._sinr_rb``.

    PT-BR: [U, B] SINR linear por RB no enlace servidor com os interferentes ativos em ``active`` [C, B] (``None`` =
    toda célula em todo RB). O motor não tem acesso público por RB (``Simulator.sinr_wb_matrix_db`` é só de banda
    larga), então este é o único lugar que chama o privado ``Simulator._sinr_rb``.
    """
    return np.asarray(sim._sinr_rb(active), dtype=float)


class _Collector:
    """Observer: per-UE sums of the SINR quantities, delivered bits and first-transmission outcomes after warm-up.

    PT-BR: Observador: somas por UE das grandezas de SINR, dos bits entregues e dos resultados de primeira
    transmissão após o aquecimento.
    """

    def __init__(self, sim: Any, warmup: int, wb_period: int):
        n = sim.info.n_ues
        self.sim, self.warmup, self.wb_period = sim, warmup, wb_period
        self.rx_sum = np.zeros(n)
        self.n_tb = np.zeros(n, dtype=np.int64)
        self.wb_sum = np.zeros(n)
        self.n_wb = 0
        self.bits = np.zeros(n)
        self.first = np.zeros(n, dtype=np.int64)
        self.first_nack = np.zeros(n, dtype=np.int64)
        self.mcs_sum = np.zeros(n)  # MCS index of the first transmissions / PT: índice MCS das primeiras transmissões
        self.n_rb = np.zeros(n)
        self.slot = 0
        self.measured = 0

    def on_slot(self, report: Any) -> None:
        self.slot += 1
        if self.slot <= self.warmup:
            return
        self.measured += 1
        ue = report.ue
        self.bits += np.asarray(ue["served_bits"], dtype=float)
        if (self.measured - 1) % self.wb_period == 0:  # all cells on every RB / PT: toda célula em todo RB
            wb = _serving_sinr_rb(self.sim, None)
            self.wb_sum += np.mean(10.0 * np.log10(np.maximum(wb, 1e-30)), axis=-1)
            self.n_wb += 1
        alloc = report.allocation
        serv = np.asarray(ue["serving_cell"])
        mask = np.asarray(alloc.ue_rb_mask(serv), dtype=bool)  # [U,B]
        n_rb = mask.sum(axis=1)
        sched = n_rb > 0
        if not sched.any():
            return
        sinr_db = 10.0 * np.log10(
            np.maximum(np.broadcast_to(_serving_sinr_rb(self.sim, alloc.cell_active()), mask.shape), 1e-30)
        )
        self.rx_sum += np.where(sched, (sinr_db * mask).sum(axis=1) / np.maximum(n_rb, 1), 0.0)
        self.n_tb += sched
        self.n_rb += n_rb
        first = sched & ~np.asarray(ue["is_retx"], dtype=bool)
        self.first += first
        self.first_nack += first & ~np.asarray(ue["ack"], dtype=bool)
        self.mcs_sum += np.where(first, np.asarray(ue["mcs"], dtype=float), 0.0)


def geometry_sinr_db(sim: Any) -> np.ndarray:
    """[U] wideband SINR on the serving cell from the large-scale coupling only, every cell at full power.

    PT-BR: [U] SINR de banda larga na célula servidora só com o acoplamento de larga escala, toda célula em potência
    plena.
    """
    car = sim.config.carrier
    cg = np.asarray(sim.links.coupling_db, dtype=float)
    u = np.arange(cg.shape[1])
    p = 10.0 ** ((car.bs_tx_power_dbm + cg) / 10.0)
    s = p[np.asarray(sim.ues.serving_cell), u]
    noise = 10.0 ** ((thermal_noise_dbm(sim.info.n_rb) + car.ue_noise_figure_db) / 10.0)
    return 10.0 * np.log10(s / (p.sum(axis=0) - s + noise))


def build(
    *,
    seed: int = 1,
    scheduler: str = "pf",
    ue_per_cell: int = 5,
    fading: str = "jakes6",
    subband: bool = False,
    deterministic: bool = False,
    smoke: bool = False,
) -> Any:
    """The VektorRAN ``Simulator`` of the case.

    PT-BR: O ``Simulator`` do VektorRAN do caso.
    """
    from vektorran.core.engine import Simulator

    ov = overrides(
        scheduler=scheduler,
        ue_per_cell=ue_per_cell,
        fading=fading,
        subband=subband,
        deterministic=deterministic,
        smoke=smoke,
    )
    return Simulator("3gpp_uma", seed=seed, overrides=ov)


def run(
    *,
    drops: int = 4,
    slots: int = 2000,
    warmup: int = 200,
    seed: int = 1,
    scheduler: str = "pf",
    ue_per_cell: int = 5,
    fading: str = "jakes6",
    subband: bool = False,
    deterministic: bool = False,
    smoke: bool = False,
    verbose: bool = False,
) -> tuple[list[dict], dict]:
    """Run the drops; return the per-UE rows and a run summary (runtime, percentiles).

    PT-BR: Executa as realizações; retorna as linhas por UE e um resumo da execução (tempo, percentis).
    """
    if not 0 <= warmup < slots:
        raise ValueError(f"need 0 <= warmup < slots, got warmup={warmup}, slots={slots}")
    t0 = time.perf_counter()
    sim = build(
        seed=seed,
        scheduler=scheduler,
        ue_per_cell=ue_per_cell,
        fading=fading,
        subband=subband,
        deterministic=deterministic,
        smoke=smoke,
    )
    t_build = time.perf_counter() - t0
    rows: list[dict] = []
    t_run: list[float] = []
    for d in range(drops):
        if d:
            sim.reset(seed + d)
        lay = sim.layout
        geo = geometry_sinr_db(sim)
        col = _Collector(sim, warmup, CASE["cqi_period_slots"])
        sim.add_observer(col)
        td = time.perf_counter()
        sim.run(slots)
        t_run.append(time.perf_counter() - td)
        sim.remove_observer(col)
        serv = np.asarray(sim.ues.serving_cell)
        site = np.asarray(lay.cell_site)
        t_meas = col.measured * sim.info.slot_duration_s
        pos = np.asarray(lay.ue_pos_m)
        for u in range(sim.info.n_ues):
            rows.append(
                {
                    "drop": d,
                    "seed": seed + d,
                    "ue": u,
                    "cell": int(serv[u]),
                    "site": int(site[serv[u]]),
                    "x_m": round(float(pos[u, 0]), 3),
                    "y_m": round(float(pos[u, 1]), 3),
                    "geometry_sinr_db": round(float(geo[u]), 4),
                    "wb_sinr_db": round(float(col.wb_sum[u] / col.n_wb), 4) if col.n_wb else float("nan"),
                    "rx_sinr_db": round(float(col.rx_sum[u] / col.n_tb[u]), 4) if col.n_tb[u] else float("nan"),
                    "n_tb": int(col.n_tb[u]),
                    "mean_rb_per_tb": round(float(col.n_rb[u] / col.n_tb[u]), 3) if col.n_tb[u] else 0.0,
                    "bler_1st": round(float(col.first_nack[u] / col.first[u]), 5) if col.first[u] else float("nan"),
                    "mcs_mean": round(float(col.mcs_sum[u] / col.first[u]), 3) if col.first[u] else float("nan"),
                    "throughput_mbps": round(col.bits[u] / t_meas / 1e6, 5) if t_meas else float("nan"),
                }
            )
        if verbose:
            v = np.array([r["wb_sinr_db"] for r in rows if r["drop"] == d])
            tp = np.array([r["throughput_mbps"] for r in rows if r["drop"] == d])
            print(
                f"  drop {d + 1}/{drops} seed {seed + d}: wb SINR p5/p50/p95 "
                f"{' / '.join(f'{x:.2f}' for x in np.nanpercentile(v, (5, 50, 95)))} dB, mean tput "
                f"{np.nanmean(tp):.2f} Mbit/s ({t_run[-1]:.1f} s)",
                file=sys.stderr,
                flush=True,
            )
    sim_s = slots * sim.info.slot_duration_s
    summary = {
        "simulator": "VektorRAN",
        "scheduler": scheduler,
        "fading": fading,
        "subband": subband,
        "deterministic": deterministic,
        "drops": drops,
        "slots": slots,
        "warmup": warmup,
        "n_ues": int(sim.info.n_ues),
        "n_cells": int(sim.info.n_cells),
        "n_rb": int(sim.info.n_rb),
        "build_s": round(t_build, 3),
        "wall_s_per_drop": round(float(np.mean(t_run)), 3),
        "wall_s_per_sim_s": round(float(np.mean(t_run)) / sim_s, 3),
    }
    return rows, summary


# ----------------------------------------------------------------------------- Simu5G case / caso Simu5G
def _fill(template: str, values: dict[str, Any]) -> str:
    out = template
    for k, v in values.items():
        out = out.replace(f"@{k}@", str(v))
    left = re.findall(r"@[A-Z_]+@", out)
    if left:
        raise ValueError(f"unfilled template tokens: {sorted(set(left))}")
    return out


def gen(
    out: str | Path,
    *,
    drops: int = 4,
    seed: int = 1,
    ue_per_cell: int = 5,
    sim_time_s: float = 2.0,
    warmup_s: float = 0.2,
    rate_mbps: float = 30.0,
    rate_maxci_mbps: float = 60.0,
    packet_bytes: int = 4000,
    fading: bool = True,
    pilot_mode: str = "AVG_CQI",
) -> list[Path]:
    """Write the Simu5G case to ``out``: NED, IPv4 config, one ``drop<d>.ini`` and ``layout_drop<d>.csv`` per drop.

    Each UE gets a CBR/UDP flow of ``rate_mbps`` (``rate_maxci_mbps`` with max C/I; ``packet_bytes`` packets),
    above what one cell can carry per UE, so the queues stay backlogged. ``pilot_mode`` is the Simu5G AMC band and
    CQI selection (``AVG_CQI``: one mean CQI on every band, the setting that matches the wideband CQI of ``run``;
    ``ROBUST_CQI``: the Simu5G default).

    PT-BR: Grava o caso do Simu5G em ``out``: NED, configuração IPv4, um ``drop<d>.ini`` e um ``layout_drop<d>.csv``
    por realização. Cada UE recebe um fluxo CBR/UDP de ``rate_mbps`` (pacotes de ``packet_bytes``), acima do
    que uma célula consegue entregar por UE (``rate_maxci_mbps`` com max C/I), então as filas ficam sempre com dados.
    ``pilot_mode`` é a seleção de bandas e de CQI do AMC do Simu5G (``AVG_CQI``: um CQI médio em toda banda, a
    configuração que corresponde ao CQI de banda larga de ``run``; ``ROBUST_CQI``: o padrão do Simu5G).
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    c = CASE
    sim = build(seed=seed, ue_per_cell=ue_per_cell, fading="none")
    n_cells, n_ues = int(sim.info.n_cells), int(sim.info.n_ues)
    if int(sim.info.n_rb) != c["n_rb"]:
        raise RuntimeError(f"VektorRAN derived {sim.info.n_rb} RBs, the case expects {c['n_rb']}")
    pf_alpha = 1.0 / c["pf_tc_slots"]
    values = {
        "SIM_TIME": f"{sim_time_s:g}",
        "WARMUP": f"{warmup_s:g}",
        "N_GNB": n_cells,
        "N_UE": n_ues,
        "FC_GHZ": f"{c['fc_ghz']:g}",
        "N_RB": c["n_rb"],
        "FADING": "true" if fading else "false",
        "THERMAL_NOISE_DBM": f"{thermal_noise_dbm(c['n_rb']):.4f}",
        "TX_POWER_DBM": f"{c['tx_power_dbm']:g}",
        "BS_GAIN_DBI": f"{c['bs_gain_dbi']:g}",
        "UE_NF_DB": f"{c['ue_nf_db']:g}",
        "PF_ALPHA": f"{pf_alpha:g}",
        "PF_TC": f"{c['pf_tc_slots']:g}",
        "AREA_M": f"{2 * OFFSET_M:g}",
        "PKT_BYTES": packet_bytes,
        "PKT_INTERVAL_S": f"{packet_bytes * 8 / (rate_mbps * 1e6):.9g}",
        "PKT_INTERVAL_MAXCI_S": f"{packet_bytes * 8 / (rate_maxci_mbps * 1e6):.9g}",
        "PILOT_MODE": pilot_mode,
        "UE_PORT": UE_PORT,
    }
    base = _fill((TEMPLATES / "base.ini").read_text(encoding="utf-8"), values)
    k = base.index("\n# ---- configurations")
    general, configs = base[:k].rstrip() + "\n", base[k:]
    for name in ("VrHexNetwork.ned", "run_cases.sh"):
        (out / name).write_text((TEMPLATES / name).read_text(encoding="utf-8"), "utf-8", newline="\n")
    written = []
    for d in range(drops):
        if d:
            sim.reset(seed + d)
        lay = sim.layout
        cpos, az = np.asarray(lay.cell_pos_m), np.asarray(lay.cell_azimuth_deg)
        site = np.asarray(lay.cell_site)
        upos = np.asarray(lay.ue_pos_m)
        serv = np.asarray(sim.ues.serving_cell)
        lines = [
            "",
            f"# ---- drop {d}: VektorRAN seed {seed + d}, {n_cells} cells, {n_ues} UEs (cross_sim_simu5g.py gen)",
            f"# PT: realização {d}: semente {seed + d} do VektorRAN, {n_cells} células, {n_ues} UEs",
            f"seed-set = {d}",
            f"result-dir = results/drop{d}",
        ]
        for i in range(n_cells):
            lines += [
                f"*.gnb[{i}].macNodeId = {i + 1}",
                f'*.gnb[{i}].site = "s{int(site[i])}"',
                f"*.gnb[{i}].mobility.initialX = {cpos[i, 0] + OFFSET_M:.3f}m",
                f"*.gnb[{i}].mobility.initialY = {cpos[i, 1] + OFFSET_M:.3f}m",
                f"*.gnb[{i}].cellularNic.antenna.txAngle = {az[i] % 360.0:g}deg",
            ]
        for u in range(n_ues):
            lines += [
                f"*.ue[{u}].mobility.initialX = {upos[u, 0] + OFFSET_M:.3f}m",
                f"*.ue[{u}].mobility.initialY = {upos[u, 1] + OFFSET_M:.3f}m",
                f'*.server.app[{u}].destAddress = "ue[{u}]"',
                f"*.server.app[{u}].localPort = {SERVER_PORT0 + u}",
            ]
        p = out / f"drop{d}.ini"
        txt = general + "\n".join(lines) + "\n" + configs
        p.write_text(txt, "utf-8", newline="\n")
        written.append(p)
        with (out / f"layout_drop{d}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["kind", "index", "site", "x_m", "y_m", "azimuth_deg", "vr_cell"])
            for i in range(n_cells):
                w.writerow(["gnb", i, int(site[i]), f"{cpos[i, 0]:.3f}", f"{cpos[i, 1]:.3f}", f"{az[i]:g}", i])
            for u in range(n_ues):
                w.writerow(["ue", u, "", f"{upos[u, 0]:.3f}", f"{upos[u, 1]:.3f}", "", int(serv[u])])
    meta = {"drops": drops, "seed": seed, "ue_per_cell": ue_per_cell, "values": values, "case": CASE}
    (out / "case.json").write_text(json.dumps(meta, indent=2), "utf-8", newline="\n")
    return written


# ----------------------------------------------------------------------------- Simu5G results / resultados
def read_export(path: str | Path) -> tuple[dict[tuple[str, str], float], dict[str, str]]:
    """Scalars ``{(module, name): value}`` and config entries ``{key: value}`` of an ``opp_scavetool export -F
    CSV-R`` file (the first entry of a key is the one in effect).

    PT-BR: Escalares ``{(módulo, nome): valor}`` e entradas de configuração ``{chave: valor}`` de um arquivo
    ``opp_scavetool export -F CSV-R`` (a primeira entrada de uma chave é a que vale).
    """
    out: dict[tuple[str, str], float] = {}
    cfg: dict[str, str] = {}
    with Path(path).open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("type") == "scalar" and r.get("value", "") != "":
                out[(r["module"], r["name"])] = float(r["value"])
            elif r.get("type") == "config":
                cfg.setdefault(r["attrname"], r["attrvalue"])
    return out, cfg


def _seconds(text: str | None, default: float) -> float:
    if not text:
        return default
    m = re.fullmatch(r"\s*([0-9.eE+-]+)\s*(s|ms)?\s*", text)
    if m is None:
        raise ValueError(f"cannot read a time from {text!r}")
    return float(m.group(1)) * (1e-3 if m.group(2) == "ms" else 1.0)


def read_layout(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """gNB positions [C,2], boresights [C], sites [C], UE positions [U,2] and VektorRAN serving cells [U].

    PT-BR: Posições das gNBs [C,2], apontamentos [C], sítios [C], posições dos UEs [U,2] e células servidoras do
    VektorRAN [U].
    """
    g, a, s, u, v = [], [], [], [], []
    with Path(path).open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["kind"] == "gnb":
                g.append((float(r["x_m"]), float(r["y_m"])))
                a.append(float(r["azimuth_deg"]))
                s.append(int(r["site"]))
            else:
                u.append((float(r["x_m"]), float(r["y_m"])))
                v.append(int(r["vr_cell"]))
    return np.array(g), np.array(a), np.array(s), np.array(u), np.array(v)


def infer_serving_cell(
    dist_m: np.ndarray, gnb_xy: np.ndarray, azimuth_deg: np.ndarray, ue_xy: np.ndarray, *, h_m: float = 23.5
) -> tuple[np.ndarray, np.ndarray]:
    """Serving cell of each UE from its Simu5G ``distance`` (3D, antenna to antenna) and the sector boresights.

    The site is the one whose 3D distance matches; among its sectors, which share the LOS state and shadowing in
    Simu5G and differ by the antenna pattern only, the one whose boresight is closest to the UE azimuth. Returns the
    cells and the distance mismatch [m] (large = ambiguous).

    PT-BR: Célula servidora de cada UE a partir da ``distance`` do Simu5G (3D, de antena a antena) e dos apontamentos
    dos setores. O sítio é aquele cuja distância 3D coincide; entre seus setores, que no Simu5G compartilham o estado
    LOS e o sombreamento e diferem só pelo diagrama de antena, o de apontamento mais próximo do azimute do UE.
    Retorna as células e o erro de distância [m] (grande = ambíguo).
    """
    d2 = np.linalg.norm(ue_xy[:, None, :] - gnb_xy[None, :, :], axis=-1)  # [U,C]
    d3 = np.sqrt(d2**2 + h_m**2)
    err = np.abs(d3 - np.asarray(dist_m)[:, None])
    best = err.min(axis=1)
    rel = ue_xy[:, None, :] - gnb_xy[None, :, :]
    phi = np.degrees(np.arctan2(rel[..., 1], rel[..., 0]))
    off = np.abs((phi - azimuth_deg[None, :] + 180.0) % 360.0 - 180.0)
    cand = err <= best[:, None] + 1e-3
    cell = np.argmin(np.where(cand, off, np.inf), axis=1)
    return cell, best


def parse(case: str | Path, scalars: str | Path, *, config: str = "PF") -> tuple[list[dict], dict]:
    """Per-UE rows from the Simu5G scalars of every drop (``<scalars>/drop<d>_<config>.csv``).

    The layout's ``vr_cell`` is the VektorRAN serving cell with random LOS / shadowing; for the deterministic
    ``*_DET`` configs it does not apply, so ``vr_cell`` is -1 and ``cells_differing_from_vektorran`` is None (compare
    the cells with ``compare --paired`` against the ``run --deterministic`` CSV instead).

    PT-BR: Linhas por UE a partir dos escalares do Simu5G de cada realização (``<scalars>/drop<d>_<config>.csv``).
    O ``vr_cell`` do layout é a célula servidora do VektorRAN com LOS / sombreamento aleatórios; nas configs
    determinísticas ``*_DET`` ele não se aplica, então ``vr_cell`` vale -1 e ``cells_differing_from_vektorran`` é
    None (compare as células com ``compare --paired`` contra o CSV de ``run --deterministic``).
    """
    case, scalars = Path(case), Path(scalars)
    det = config.endswith("_DET")
    meta = json.loads((case / "case.json").read_text("utf-8"))
    interval = meta["values"]["PKT_INTERVAL_MAXCI_S" if config.startswith("MAXCI") else "PKT_INTERVAL_S"]
    offered = float(meta["values"]["PKT_BYTES"]) * 8 / float(interval) / 1e6
    h = CASE["h_bs_m"] - CASE["h_ut_m"]
    rows: list[dict] = []
    n_amb = 0
    n_disagree = 0
    for d in range(int(meta["drops"])):
        f = scalars / f"drop{d}_{config}.csv"
        if not f.exists():
            raise FileNotFoundError(f"{f}: export the scalars with opp_scavetool (see the README)")
        sc, ini = read_export(f)
        t_meas = _seconds(ini.get("sim-time-limit"), float(meta["values"]["SIM_TIME"])) - _seconds(
            ini.get("warmup-period"), float(meta["values"]["WARMUP"])
        )
        gxy, az, site, uxy, vr_cell = read_layout(case / f"layout_drop{d}.csv")
        net = next(iter(sc))[0].split(".")[0]

        def get(mod: str, name: str, _sc: dict = sc, _net: str = net) -> float:
            return _sc.get((f"{_net}.{mod}", name), float("nan"))

        n_u = uxy.shape[0]
        dist = np.array([get(f"ue[{u}].cellularNic.nrPhy", "distance:mean") for u in range(n_u)])
        cell, err = infer_serving_cell(dist, gxy, az, uxy, h_m=h)
        for u in range(n_u):
            mac_bytes = get(f"ue[{u}].cellularNic.nrMac", "sentPacketToUpperLayer:sum(packetBytes)")
            app_bytes = get(f"ue[{u}].app[0]", "cbrReceivedBytes:sum")
            ambiguous = bool(err[u] > 1.0 or not math.isfinite(dist[u]))
            n_amb += ambiguous
            n_disagree += int(cell[u] != vr_cell[u]) if not det else 0
            rows.append(
                {
                    "drop": d,
                    "seed": int(meta["seed"]) + d,
                    "ue": u,
                    "cell": int(cell[u]),
                    "site": int(site[cell[u]]),
                    "x_m": round(float(uxy[u, 0]), 3),
                    "y_m": round(float(uxy[u, 1]), 3),
                    "cell_ambiguous": int(ambiguous),
                    "vr_cell": -1 if det else int(vr_cell[u]),
                    "wb_sinr_db": round(get(f"ue[{u}].cellularNic.nrRadio.receiver", "measuredSinrDl:mean"), 4),
                    "rx_sinr_db": round(get(f"ue[{u}].cellularNic.nrRadio.receiver", "rcvdSinrDl:mean"), 4),
                    "cqi_mean": round(get(f"ue[{u}].cellularNic.nrPhy", "averageCqiDl:mean"), 4),
                    "bler_1st": round(get(f"ue[{u}].cellularNic.nrMac", "harqErrorRate_1st_Dl:mean"), 5),
                    "throughput_mbps": round(mac_bytes * 8 / t_meas / 1e6, 5),
                    "app_throughput_mbps": round(app_bytes * 8 / t_meas / 1e6, 5),
                }
            )
    tp = np.array([r["throughput_mbps"] for r in rows], dtype=float)
    summary = {
        "simulator": "Simu5G",
        "config": config,
        "n_rows": len(rows),
        "ambiguous_cells": n_amb,
        "cells_differing_from_vektorran": None if det else n_disagree,
        "offered_mbps_per_ue": round(offered, 3),
        "max_throughput_mbps": float(np.nanmax(tp)) if tp.size else float("nan"),
        "ues_above_90pct_offered": int(np.sum(tp > 0.9 * offered)),
    }
    return rows, summary


# ----------------------------------------------------------------------------- statistics / estatística
def write_csv(rows: list[dict], path: str | Path) -> None:
    """Write the rows to ``path`` (parent folders created).

    PT-BR: Grava as linhas em ``path`` (pastas criadas).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_rows(path: str | Path) -> list[dict[str, str]]:
    """Rows of a CSV file.

    PT-BR: Linhas de um arquivo CSV.
    """
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def column(rows: list[dict[str, str]], name: str) -> np.ndarray:
    """Finite values of column ``name``.

    PT-BR: Valores finitos da coluna ``name``.
    """
    if rows and name not in rows[0]:
        raise ValueError(f"no column {name!r} (columns: {list(rows[0])})")
    v = np.array([float(r[name]) if r[name] not in ("", "nan", "NaN") else np.nan for r in rows], dtype=float)
    return v[np.isfinite(v)]


def n_cells_of_case() -> int:
    """Number of cells of :data:`CASE` (3 sectors per site, 1 + 3 n (n + 1) sites for n rings).

    PT-BR: Número de células de :data:`CASE` (3 setores por sítio, 1 + 3 n (n + 1) sítios para n anéis).
    """
    n = int(CASE["n_rings"])
    return 3 * (1 + 3 * n * (n + 1))


def cell_throughput(rows: list[dict[str, str]], n_cells: int | None = None) -> np.ndarray:
    """Per-(drop, cell) sum of ``throughput_mbps`` over the UEs it serves; every one of the ``n_cells`` cells of a
    drop is counted, cells without UEs as 0 (default: the cells of :data:`CASE`).

    PT-BR: Soma por (realização, célula) de ``throughput_mbps`` sobre os UEs que ela serve; toda uma das ``n_cells``
    células de uma realização entra, as sem UE como 0 (padrão: as células de :data:`CASE`).
    """
    tot: dict[tuple[int, int], float] = {}
    drops = sorted({int(r["drop"]) for r in rows})
    n_c = n_cells_of_case() if n_cells is None else n_cells
    for d in drops:
        for c in range(n_c):
            tot[(d, c)] = 0.0
    for r in rows:
        v = float(r["throughput_mbps"])
        if math.isfinite(v):
            tot[(int(r["drop"]), int(r["cell"]))] += v
    return np.array(list(tot.values()), dtype=float)


def ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic sup_x |F_a(x) - F_b(x)|.

    PT-BR: Estatística de Kolmogorov-Smirnov de duas amostras sup_x |F_a(x) - F_b(x)|.
    """
    a, b = np.sort(np.asarray(a, dtype=float)), np.sort(np.asarray(b, dtype=float))
    x = np.concatenate([a, b])
    fa = np.searchsorted(a, x, side="right") / a.size
    fb = np.searchsorted(b, x, side="right") / b.size
    return float(np.max(np.abs(fa - fb)))


def ks_pvalue(d: float, n: int, m: int) -> float:
    """Asymptotic p-value of the two-sample KS statistic (Kolmogorov distribution, Stephens' correction).

    PT-BR: p-valor assintótico da estatística KS de duas amostras (distribuição de Kolmogorov, correção de Stephens).
    """
    ne = n * m / (n + m)
    lam = (math.sqrt(ne) + 0.12 + 0.11 / math.sqrt(ne)) * d
    if lam < 1e-3:
        return 1.0
    s = sum(2.0 * (-1) ** (k - 1) * math.exp(-2.0 * k * k * lam * lam) for k in range(1, 101))
    return float(min(max(s, 0.0), 1.0))


def compare(s5g: np.ndarray, vr: np.ndarray, *, name: str = "") -> dict:
    """Percentiles of both samples, their differences (VektorRAN - Simu5G) and the KS statistic.

    PT-BR: Percentis das duas amostras, suas diferenças (VektorRAN - Simu5G) e a estatística KS.
    """
    ps = np.percentile(s5g, PERCENTILES)
    pv = np.percentile(vr, PERCENTILES)
    d = ks_statistic(s5g, vr)
    return {
        "metric": name,
        "n_simu5g": int(s5g.size),
        "n_vr": int(vr.size),
        "mean_simu5g": float(np.mean(s5g)),
        "mean_vr": float(np.mean(vr)),
        "pct": {p: (float(a), float(b), float(b - a)) for p, a, b in zip(PERCENTILES, ps, pv, strict=True)},
        "ks": d,
        "ks_pvalue": ks_pvalue(d, s5g.size, vr.size),
    }


def compare_files(s5g_path: str | Path, vr_path: str | Path) -> list[dict]:
    """:func:`compare` of every per-UE metric present in both files, plus the per-cell throughput.

    PT-BR: :func:`compare` de toda métrica por UE presente nos dois arquivos, mais a vazão por célula.
    """
    rs, rv = read_rows(s5g_path), read_rows(vr_path)
    out = []
    for m in METRICS:
        if rs and rv and m in rs[0] and m in rv[0]:
            a, b = column(rs, m), column(rv, m)
            if a.size and b.size:
                out.append(compare(a, b, name=m))
    out.append(compare(cell_throughput(rs), cell_throughput(rv), name="cell_throughput_mbps"))
    return out


def paired(s5g_rows: list[dict[str, str]], vr_rows: list[dict[str, str]], metric: str = "wb_sinr_db") -> dict:
    """Per-UE differences (VektorRAN - Simu5G) of ``metric`` over the (drop, UE) pairs served by the same cell.

    Meaningful when the two simulators see the same channel (e.g. the deterministic ``PF_DET`` case); with random
    LOS states and shadowing the two drops share only the positions.

    PT-BR: Diferenças por UE (VektorRAN - Simu5G) de ``metric`` sobre os pares (realização, UE) servidos pela mesma
    célula. Têm sentido quando os dois simuladores veem o mesmo canal (por exemplo, o caso determinístico
    ``PF_DET``); com estados LOS e sombreamento aleatórios as duas realizações compartilham apenas as posições.
    """
    vr = {(r["drop"], r["ue"]): r for r in vr_rows}
    d, n_pairs = [], 0
    for r in s5g_rows:
        o = vr.get((r["drop"], r["ue"]))
        if o is None:
            continue
        n_pairs += 1
        if o["cell"] == r["cell"]:
            a, b = float(r[metric]), float(o[metric])
            if math.isfinite(a) and math.isfinite(b):
                d.append(b - a)
    x = np.asarray(d, dtype=float)
    return {
        "metric": metric,
        "n_pairs": n_pairs,
        "n_same_cell": int(x.size),
        "mean_diff": float(x.mean()) if x.size else float("nan"),
        "median_abs_diff": float(np.median(np.abs(x))) if x.size else float("nan"),
        "p95_abs_diff": float(np.percentile(np.abs(x), 95)) if x.size else float("nan"),
        "max_abs_diff": float(np.max(np.abs(x))) if x.size else float("nan"),
    }


def print_comparison(r: dict) -> None:
    """Print the result of :func:`compare` as a Markdown table.

    PT-BR: Imprime o resultado de :func:`compare` como tabela Markdown.
    """
    print(f"\n{r['metric']}: Simu5G n={r['n_simu5g']}, VektorRAN n={r['n_vr']}")
    print("| percentile | Simu5G | VektorRAN | VR - Simu5G |")
    print("|---|---|---|---|")
    for p, (a, b, dd) in r["pct"].items():
        print(f"| p{p} | {a:.2f} | {b:.2f} | {dd:+.2f} |")
    print(f"| mean | {r['mean_simu5g']:.2f} | {r['mean_vr']:.2f} | {r['mean_vr'] - r['mean_simu5g']:+.2f} |")
    print(f"KS statistic D = {r['ks']:.3f} (asymptotic p = {r['ks_pvalue']:.3g})")


def plot_cdf(panels: dict[str, dict[str, np.ndarray]], path: str | Path) -> None:
    """Empirical CDFs, one panel per metric, to ``path`` (matplotlib, Agg backend).

    PT-BR: CDFs empíricas, um painel por métrica, em ``path`` (matplotlib, backend Agg).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = ("#0072B2", "#E69F00", "#009E73")  # Okabe-Ito
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6), squeeze=False)
    for ax, (label, samples) in zip(axes[0], panels.items(), strict=True):
        for i, (name, v) in enumerate(samples.items()):
            x = np.sort(v)
            ax.step(
                x, np.arange(1, x.size + 1) / x.size, where="post", color=colours[i % 3], label=f"{name} (n={x.size})"
            )
        ax.set_xlabel(label)
        ax.set_ylabel("CDF")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (``gen`` / ``run`` / ``parse`` / ``compare``).

    PT-BR: Ponto de entrada de linha de comando (``gen`` / ``run`` / ``parse`` / ``compare``).
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen", help="write the Simu5G case (NED, ini per drop, layouts)")
    g.add_argument("--out", required=True, help="case directory")
    g.add_argument("--drops", type=int, default=4)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--ue-per-cell", type=int, default=5)
    g.add_argument("--sim-time", type=float, default=2.0, help="simulated time per drop [s]")
    g.add_argument("--warmup", type=float, default=0.2, help="warm-up discarded from the statistics [s]")
    g.add_argument("--rate-mbps", type=float, default=30.0, help="offered CBR rate per UE (PF, DRR)")
    g.add_argument("--rate-maxci-mbps", type=float, default=60.0, help="offered CBR rate per UE (MAXCI)")
    g.add_argument("--pilot-mode", choices=("AVG_CQI", "ROBUST_CQI"), default="AVG_CQI")
    g.add_argument("--packet-bytes", type=int, default=4000)
    g.add_argument("--no-fading", action="store_true")
    r = sub.add_parser("run", help="run the VektorRAN drops and write the per-UE CSV")
    r.add_argument("--drops", type=int, default=4)
    r.add_argument("--slots", type=int, default=2000, help="slots per drop (1 ms each at 15 kHz)")
    r.add_argument("--warmup", type=int, default=200, help="slots discarded at the start of each drop")
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--ue-per-cell", type=int, default=5)
    r.add_argument("--scheduler", choices=sorted(SCHEDULERS), default="pf")
    r.add_argument("--fading", choices=("jakes6", "rayleigh", "none"), default="jakes6")
    r.add_argument("--subband", action="store_true", help="sub-band CQI and per-RB allocation (vs ROBUST_CQI)")
    r.add_argument("--deterministic", action="store_true", help="all LOS, no shadowing / fading (vs PF_DET)")
    r.add_argument("--smoke", action="store_true", help="tiny run: 1 UE per sector, few slots (tests)")
    r.add_argument("--out", required=True, help="output CSV")
    r.add_argument("--summary", help="also write the run summary (JSON) here")
    p = sub.add_parser("parse", help="Simu5G scalars (CSV-R exports) -> per-UE CSV")
    p.add_argument("--case", required=True, help="case directory written by gen")
    p.add_argument("--scalars", required=True, help="directory with drop<d>_<config>.csv exports")
    p.add_argument(
        "--config",
        default="PF",
        choices=[f"{v[1]}{x}" for v in SCHEDULERS.values() for x in ("", "_ROBUST", "_FLAT")] + ["PF_DET"],
    )
    p.add_argument("--out", required=True)
    c = sub.add_parser("compare", help="compare a Simu5G per-UE CSV with a VektorRAN one")
    c.add_argument("--simu5g", required=True)
    c.add_argument("--vr", required=True)
    c.add_argument("--plot", help="write a CDF plot (PNG/PDF) here")
    c.add_argument("--json", help="also write the comparison (JSON) here")
    c.add_argument("--paired", action="store_true", help="also print per-UE differences (same drop, UE and cell)")
    a = ap.parse_args(argv)
    if a.cmd == "gen":
        files = gen(
            a.out,
            drops=a.drops,
            seed=a.seed,
            ue_per_cell=a.ue_per_cell,
            sim_time_s=a.sim_time,
            warmup_s=a.warmup,
            rate_mbps=a.rate_mbps,
            rate_maxci_mbps=a.rate_maxci_mbps,
            packet_bytes=a.packet_bytes,
            fading=not a.no_fading,
            pilot_mode=a.pilot_mode,
        )
        print(f"wrote {len(files)} drop ini files to {a.out}")
        return 0
    if a.cmd == "run":
        slots, warmup, drops = (a.slots, a.warmup, a.drops) if not a.smoke else (40, 10, 1)
        if not 0 <= warmup < slots:
            ap.error(f"need 0 <= --warmup < --slots (got {warmup}, {slots})")
        rows, s = run(
            drops=drops,
            slots=slots,
            warmup=warmup,
            seed=a.seed,
            scheduler=a.scheduler,
            ue_per_cell=a.ue_per_cell,
            fading=a.fading,
            subband=a.subband,
            deterministic=a.deterministic,
            smoke=a.smoke,
            verbose=True,
        )
        write_csv(rows, a.out)
        if a.summary:
            Path(a.summary).write_text(json.dumps(s, indent=2), "utf-8")
        print(f"{a.out}: {len(rows)} UEs ({s['drops']} drops x {s['n_ues']}), {s['wall_s_per_sim_s']} s per sim. s")
        return 0
    if a.cmd == "parse":
        rows, s = parse(a.case, a.scalars, config=a.config)
        write_csv(rows, a.out)
        print(json.dumps(s, indent=2))
        return 0
    res = compare_files(a.simu5g, a.vr)
    for x in res:
        print_comparison(x)
    if a.paired:
        rs, rv = read_rows(a.simu5g), read_rows(a.vr)
        for m in METRICS:
            if rs and rv and m in rs[0] and m in rv[0]:
                pr = paired(rs, rv, m)
                res.append({"paired": pr})
                print(
                    f"\npaired {m}: {pr['n_same_cell']}/{pr['n_pairs']} UEs on the same cell; VR - Simu5G mean "
                    f"{pr['mean_diff']:+.3f}, median |d| {pr['median_abs_diff']:.3f}, p95 |d| "
                    f"{pr['p95_abs_diff']:.3f}, max |d| {pr['max_abs_diff']:.3f}"
                )
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=2), "utf-8")
    if a.plot:
        rs, rv = read_rows(a.simu5g), read_rows(a.vr)
        panels = {
            f"{x['metric']} [{METRICS.get(x['metric'], 'Mbit/s')}]": (
                {"Simu5G": column(rs, x["metric"]), "VektorRAN": column(rv, x["metric"])}
                if x["metric"] in METRICS
                else {"Simu5G": cell_throughput(rs), "VektorRAN": cell_throughput(rv)}
            )
            for x in res
            if "metric" in x
        }
        plot_cdf(panels, a.plot)
        print(f"wrote {a.plot}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
