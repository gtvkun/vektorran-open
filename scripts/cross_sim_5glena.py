"""Cross-simulator comparison with 5G-LENA (ns-3 ``nr``): the VektorRAN half of the "DenseA" calibration case.

``run`` configures VektorRAN as close as it allows to the predefined scenario ``DenseA`` of the 5G-LENA example
``cttc-nr-3gpp-calibration-user`` (TR 38.901 UMa at 4 GHz, 7 sites x 3 sectors without wrap-around, ISD 200 m,
10 UEs per sector, 10 MHz FDD downlink at 15 kHz, 41 dBm, 4x8 single-polarized panel with an ideal per-UE beam
search, round robin, full buffer) through the plain user API (``Simulator`` + overrides of the ``3gpp_uma``
catalog scenario), runs ``--drops`` independent drops and writes one CSV row per UE and drop with the per-UE mean
downlink SINR. The SINR of a UE in a slot is the linear mean of the SINR over the RBs of its transport block
(the quantity of the 5G-LENA ``DlDataSinr`` trace); the per-UE value is the linear mean over its transport
blocks, in dB. ``compare`` reads a 5G-LENA per-UE CSV and the VektorRAN CSV and prints the percentiles of both
CDFs, their differences and the two-sample Kolmogorov-Smirnov statistic (optionally a CDF plot).

The large-scale defaults of ``run`` (``--o2i-loss tr36873 --channel-site sector --sf-sigma ns3 --plos-distance d2d
--o2i-draw link``) deliberately depart from TR 38.901 to reproduce the choices of the ns-3 propagation models
(docs/cross_sim_5glena.md §2); ``--o2i-loss 38901 --channel-site site --sf-sigma 38901 --plos-distance d2d_out
--o2i-draw ue`` gives the TR 38.901 settings, and ``--plos-distance d2d_out --o2i-draw ue`` alone the settings of the
campaigns made before these two options existed. The VektorRAN engine defaults are unchanged.

Usage::

    python scripts/cross_sim_5glena.py run --beamforming cellscan --drops 8 --slots 1050 --warmup 50 \\
        --out validation/results/cross_sim_5glena/vektorran_densea_cellscan.csv
    python scripts/cross_sim_5glena.py run --association max_rsrp --o2i-loss 38901 --channel-site site \\
        --sf-sigma 38901 --plos-distance d2d_out --o2i-draw ue --out ..._maxrsrp.csv
    python scripts/cross_sim_5glena.py compare --lena lena.csv --vr vektorran_densea.csv --plot cdf.png
    python scripts/cross_sim_5glena.py run --smoke --out /tmp/x.csv     # tiny run (tests)

PT-BR: Comparação entre simuladores com o 5G-LENA (``nr`` do ns-3): a metade VektorRAN do caso de calibração
"DenseA". ``run`` configura o VektorRAN o mais próximo que ele permite do cenário predefinido ``DenseA`` do exemplo
``cttc-nr-3gpp-calibration-user`` do 5G-LENA (UMa da TR 38.901 em 4 GHz, 7 sítios x 3 setores sem wrap-around,
ISD de 200 m, 10 UEs por setor, enlace de descida (DL) FDD de 10 MHz em 15 kHz, 41 dBm, painel 4x8 de polarização única
com busca ideal de feixe por UE, round robin, buffer cheio) pela API pública (``Simulator`` + sobrescritas do cenário
de catálogo ``3gpp_uma``), executa ``--drops`` realizações independentes e grava uma linha de CSV por UE e realização
com a SINR média de DL do UE. A SINR de um UE em um slot é a média linear da SINR sobre os RBs do seu bloco de
transporte (a grandeza do trace ``DlDataSinr`` do 5G-LENA); o valor por UE é a média linear sobre seus blocos de
transporte, em dB. ``compare`` lê um CSV por UE do 5G-LENA e o CSV do VektorRAN e imprime os percentis das duas
CDFs, suas diferenças e a estatística de Kolmogorov-Smirnov de duas amostras (opcionalmente um gráfico das CDFs).
Os padrões de larga escala de ``run`` (``--o2i-loss tr36873 --channel-site sector --sf-sigma ns3 --plos-distance d2d
--o2i-draw link``) se afastam de propósito da TR 38.901 para reproduzir as escolhas dos modelos de propagação do ns-3
(docs/cross_sim_5glena.pt.md §2); ``--o2i-loss 38901 --channel-site site --sf-sigma 38901 --plos-distance d2d_out
--o2i-draw ue`` dá as configurações da TR 38.901, e só ``--plos-distance d2d_out --o2i-draw ue`` as das campanhas feitas
antes dessas duas opções existirem. Os padrões do motor do VektorRAN não mudam. Uso: ver os comandos acima.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np

PERCENTILES = (5, 10, 50, 90, 95)

#: LCS beam grid of the ideal beam search (8 columns at 0.5 lambda: ~13 deg azimuth HPBW; 4 rows at 0.8 lambda:
#: ~16 deg zenith HPBW). Zenith 90..130 deg covers the UEs from the horizon (high floors) down to ~30 m.
# PT: Grade de feixes no LCS da busca ideal de feixe (8 colunas a 0,5 lambda: HPBW de azimute ~13 graus; 4 linhas
# PT: a 0,8 lambda: HPBW de zênite ~16 graus). Zênite de 90 a 130 graus cobre os UEs do horizonte (andares altos)
# PT: até ~30 m.
BEAM_GRID = {"n_az": 9, "n_zen": 6, "az_min_deg": -60.0, "az_max_deg": 60.0, "zen_min_deg": 90.0, "zen_max_deg": 130.0}


BEAMFORMING = ("analog_grid", "mimo_dft", "cellscan")

#: Building penetration loss models (``deployment.params.o2i_model`` and ``channel.pathloss.params.o2i_model``).
# PT: Modelos de perda de penetração em prédio (``deployment.params.o2i_model`` e
# PT: ``channel.pathloss.params.o2i_model``).
O2I_LOSS = ("tr36873", "38901")

#: Per-UE short-window mean: the first ``SHORT_WINDOW`` measured slots (20 ms at 15 kHz).
# PT: Média por UE em janela curta: os primeiros ``SHORT_WINDOW`` slots medidos (20 ms em 15 kHz).
SHORT_WINDOW = 20


def overrides(
    *,
    association: str = "dropped_cell",
    o2i: str = "height",
    o2i_loss: str = "tr36873",
    channel_site: str = "sector",
    sf_sigma: str = "ns3",
    plos_distance: str = "d2d",
    o2i_draw: str = "link",
    cqi0: str = "lowest_mcs",
    beamforming: str = "analog_grid",
    smoke: bool = False,
) -> dict:
    """Override dict (on top of the ``3gpp_uma`` catalog scenario) reproducing 5G-LENA DenseA.

    ``association``: ``dropped_cell`` (5G-LENA: UE attached to the sector it was dropped in) or ``max_rsrp``.
    ``o2i``: ``height`` (O2I only for UEs above the ground floor, the 5G-LENA convention) or ``indoor_flag``
    (every indoor-drawn UE is O2I, the TR 38.901 convention).
    ``o2i_loss``: building penetration loss model. ``tr36873`` (default): the TR 38.901 Tab. 7.4.3-3 model
    (20 dB + 0.5·d2D-in, d2D-in ~ U(0, 25 m), σ_SF = 7 dB for O2I links), which is what ns-3 applies below
    6 GHz whatever the low/high-loss split; ``38901``: Tab. 7.4.3-2 low/high-loss mixture
    (``o2i_high_loss_ratio`` 0.2).
    ``channel_site``: ``sector`` (default: LOS state, shadowing, LSPs, pathloss h_E, clusters and TDL delay spread
    drawn independently per sector, as ns-3 draws them per gNB node) or ``site`` (TR 38.901: shared by co-sited
    sectors).
    ``sf_sigma``: ``ns3`` (default: σ_SF = 7 dB on every link, what ns-3 uses for UMa below 6 GHz) or ``38901``
    (Tab. 7.4.1-1: 4 dB LOS, 6 dB NLOS; O2I links: 7 dB in both).
    ``plos_distance``: 2D distance of the LOS probability of indoor UEs: ``d2d`` (default: the full 2D distance,
    as ns-3 ``ThreeGppUmaChannelConditionModel::ComputePlos``) or ``d2d_out`` (TR 38.901 §7.4.2: d2D − d2D-in).
    ``o2i_draw``: O2I depth d2D-in ``link`` (default: per channel-draw key and UE, i.e. per sector with
    ``channel_site='sector'``, as ns-3 draws it per gNB-UE link) or ``ue`` (TR 38.901: one per UE).
    ``cqi0``: UEs whose wideband CQI is 0 (out of range): ``lowest_mcs`` (default: still scheduled, at MCS 0, as the
    5G-LENA AMC maps CQI 0 to MCS 0 and its round robin serves every UE with data) or ``ineligible`` (VektorRAN
    default: no new data, so such a UE may never be scheduled and has no SINR sample).
    ``beamforming``: ``analog_grid`` (beam management: 54 fixed beams, gains from the LOS direction of each link
    on top of SISO TDL fading) or ``mimo_dft`` (MIMO path: 32 single-polarized ports, TR 38.901 §7.5 cluster
    channel with the array response of every ray, best oversampled DFT beam per scheduled UE on its actual
    channel; interferers transmit the beam of their own scheduled UE) or ``cellscan`` (as ``mimo_dft`` with the
    32-beam cell-scan set of ``antenna.codebook.cellscan_grid``, beam per UE updated every 10 ms).

    PT-BR: Dicionário de sobrescritas (sobre o cenário de catálogo ``3gpp_uma``) que reproduz o DenseA do 5G-LENA.
    ``association``: ``dropped_cell`` (5G-LENA: UE ligado ao setor em que foi distribuído) ou ``max_rsrp``.
    ``o2i``: ``height`` (O2I apenas para UEs acima do térreo, a convenção do 5G-LENA) ou ``indoor_flag`` (todo UE
    sorteado indoor é O2I, a convenção da TR 38.901).
    ``o2i_loss``: modelo de perda de penetração em prédio. ``tr36873`` (padrão): o modelo da Tab. 7.4.3-3 da
    TR 38.901 (20 dB + 0,5·d2D-in, d2D-in ~ U(0, 25 m), σ_SF = 7 dB para enlaces O2I), que é o que o ns-3 aplica
    abaixo de 6 GHz qualquer que seja a divisão baixa/alta perda; ``38901``: mistura baixa/alta perda da
    Tab. 7.4.3-2 (``o2i_high_loss_ratio`` 0,2).
    ``channel_site``: ``sector`` (padrão: estado LOS, sombreamento, LSPs, h_E da perda de percurso, clusters e
    espalhamento de atraso do TDL sorteados de forma independente por setor, como o ns-3 os sorteia por nó gNB) ou
    ``site`` (TR 38.901: compartilhados pelos setores co-localizados).
    ``sf_sigma``: ``ns3`` (padrão: σ_SF = 7 dB em todo enlace, o que o ns-3 usa no UMa abaixo de 6 GHz) ou
    ``38901`` (Tab. 7.4.1-1: 4 dB LOS, 6 dB NLOS; enlaces O2I: 7 dB em ambos).
    ``plos_distance``: distância 2D da probabilidade de LOS de UEs indoor: ``d2d`` (padrão: a distância 2D inteira,
    como o ``ThreeGppUmaChannelConditionModel::ComputePlos`` do ns-3) ou ``d2d_out`` (TR 38.901 §7.4.2:
    d2D − d2D-in).
    ``o2i_draw``: profundidade O2I d2D-in ``link`` (padrão: por chave de sorteio do canal e UE, isto é, por setor com
    ``channel_site='sector'``, como o ns-3 a sorteia por enlace gNB-UE) ou ``ue`` (TR 38.901: uma por UE).
    ``cqi0``: UEs cujo CQI de banda larga é 0 (fora da faixa): ``lowest_mcs`` (padrão: continuam escalonados, com MCS
    0, como o AMC do 5G-LENA mapeia o CQI 0 no MCS 0 e o seu round robin serve todo UE com dados) ou ``ineligible``
    (padrão do VektorRAN: sem dados novos, então um UE assim pode nunca ser escalonado e fica sem amostra de SINR).
    ``beamforming``: ``analog_grid`` (gerenciamento de feixes: 54 feixes fixos, ganhos pela direção LOS de cada enlace
    sobre desvanecimento TDL SISO) ou ``mimo_dft`` (caminho MIMO: 32 portas de polarização única, canal por
    clusters da TR 38.901 §7.5 com a resposta do arranjo em cada raio, melhor feixe DFT sobreamostrado por UE
    escalonado no seu canal real; os interferentes transmitem o feixe do seu próprio UE escalonado) ou ``cellscan``
    (como ``mimo_dft`` com o conjunto de 32 feixes de varredura de célula de ``antenna.codebook.cellscan_grid``,
    feixe por UE atualizado a cada 10 ms).
    """
    if association not in ("dropped_cell", "max_rsrp"):
        raise ValueError(f"unknown association {association!r}")
    if o2i not in ("height", "indoor_flag"):
        raise ValueError(f"unknown o2i rule {o2i!r}")
    if beamforming not in BEAMFORMING:
        raise ValueError(f"unknown beamforming {beamforming!r}")
    if o2i_loss not in O2I_LOSS:
        raise ValueError(f"unknown o2i loss model {o2i_loss!r}")
    if channel_site not in ("site", "sector"):
        raise ValueError(f"unknown channel_site {channel_site!r}")
    if sf_sigma not in ("ns3", "38901"):
        raise ValueError(f"unknown sf_sigma {sf_sigma!r}")
    if plos_distance not in ("d2d", "d2d_out"):
        raise ValueError(f"unknown plos_distance {plos_distance!r}")
    if o2i_draw not in ("link", "ue"):
        raise ValueError(f"unknown o2i_draw {o2i_draw!r}")
    if cqi0 not in ("lowest_mcs", "ineligible"):
        raise ValueError(f"unknown cqi0 policy {cqi0!r}")
    out = {
        "results.record": False,
        "simulation.numerology": 0,  # 15 kHz: 52 PRB in 10 MHz / PT: 15 kHz: 52 PRB em 10 MHz
        "carrier.fc_ghz": 4.0,
        "carrier.bandwidth_mhz": 10.0,
        "carrier.bs_tx_power_dbm": 41.0,
        "carrier.ue_noise_figure_db": 7.0,
        "deployment": {
            "name": "hex_38901",
            "params": {
                "n_rings": 1,
                "isd_m": 200.0,
                "h_bs_m": 25.0,
                "ue_per_cell": 2 if smoke else 10,
                "ue_drop": "sector_hexagon",
                # 5G-LENA lattice: ring-1 sites at 30/90/.../330 deg (cloverleaf, the sector hexagons tile)
                # PT: rede do 5G-LENA: sítios do anel 1 em 30/90/.../330 graus (cloverleaf, os hexágonos ladrilham)
                "site_rotation_deg": 30.0,
                "min_d2d_m": 10.0,
                "wrap_around": False,
                "mech_downtilt_deg": 0.0,
                "indoor_ratio": 0.8,
                "in_car_ratio": 0.0,
                "o2i_high_loss_ratio": 0.2,
                "ue_height_model": "tr36873_floors",
                "ground_floor_outdoor": o2i == "height",
                "o2i_model": o2i_loss,
                "channel_site": channel_site,
                "o2i_draw": o2i_draw,
            },
        },
        "channel.los": {"name": "tr38901", "params": {"indoor_plos_distance": plos_distance}},
        "channel.pathloss": {"name": "tr38901", "params": {"o2i_model": o2i_loss}},
        "antenna": {
            "name": "tr38901_panel",
            "params": {"m": 4, "n": 8, "p": 1, "d_h": 0.5, "d_v": 0.8, "weighting": "element", "g_max_dbi": 8.0},
        },
        "beam_management": {
            "codebook": dict(BEAM_GRID),
            "enforce_ssb_l_max": False,
            "n_rf_chains": 1,
            "scheduler": "round_robin",
            "ssb_period_ms": 5.0,
            "report": {"period_slots": 1, "delay_slots": 0, "n_reported": 1, "quantize": False},
            "failure": {"enabled": False},
        },
        "mobility": {
            "name": "linear",
            "params": {"speed_dist": "per_class", "speed_indoor_kmh": 3.0, "speed_outdoor_kmh": 30.0},
        },
        "mac.scheduler": "round_robin",
        # catalog OLLA (BLER target 0.1) with the CQI-0 policy / PT: OLLA do catálogo (BLER alvo 0,1) com a política
        # PT: de CQI 0
        "phy.link_adaptation": {"name": "olla", "params": {"bler_target": 0.1, "cqi0_policy": cqi0}},
        "traffic": {"name": "full_buffer", "params": {}},
        "rrm.association": association,
    }
    if beamforming in ("mimo_dft", "cellscan"):
        out.update(
            {
                "beam_management": None,
                "carrier.n_tx": 32,
                "carrier.n_rx": 1,
                "phy.max_layers": 1,
                "phy.mimo": {"mode": "mimo", "n1": 8, "n2": 4, "n_pol": 1, "o1": 2, "o2": 2, "receiver": "mrc"},
                "phy.precoder": "dft_grid",
                "phy.csi": {"name": "beam_cqi", "params": {"period_slots": 5}},
                # one port = one 3GPP element; the array response of every ray is inside H
                # PT: uma porta = um elemento 3GPP; a resposta do arranjo em cada raio está dentro de H
                "antenna": {
                    "name": "tr38901_panel",
                    "params": {"m": 1, "n": 1, "p": 1, "weighting": "element", "g_max_dbi": 8.0},
                },
                "channel.shadowing": "lsp_coupled",
                "channel.fading": {
                    "name": "stochastic_38901",
                    "params": {
                        "top_k_cells": 8,
                        "bs_spacing_h": 0.5,
                        "bs_spacing_v": 0.8,
                        "bs_g_max_dbi": 8.0,
                        "antenna_normalization": "los",
                        # channel re-evaluated every 5 slots (5 ms) and held in between: ~4x faster; the
                        # coherence time at 30 km/h / 4 GHz is ~4 ms (indoor UEs, 3 km/h: ~40 ms)
                        # PT: canal reavaliado a cada 5 slots (5 ms) e mantido entre eles: ~4x mais rápido; o tempo
                        # PT: de coerência a 30 km/h / 4 GHz é ~4 ms (UEs indoor, 3 km/h: ~40 ms)
                        "update_period_slots": 5,
                    },
                },
            }
        )
    if (
        beamforming == "cellscan"
    ):  # 32 directional beams, best per UE every 10 ms / PT: 32 feixes, melhor por UE a cada 10 ms
        out["phy.precoder"] = {"name": "cellscan_grid", "params": {"d_h": 0.5, "d_v": 0.8, "period_slots": 10}}
        out["phy.csi"] = {
            "name": "beam_cqi",
            "params": {"period_slots": 5, "beams": "cellscan", "d_h": 0.5, "d_v": 0.8},
        }
    if sf_sigma == "ns3":
        name = out.get("channel.shadowing", "spatial")  # catalog 3gpp_uma: spatial / PT: catálogo: spatial
        out["channel.shadowing"] = {"name": name, "params": {"sigma_los_db": 7.0, "sigma_nlos_db": 7.0}}
    return out


class _SinrCollector:
    """Observer: per-UE sums of the TB SINR (linear mean over its RBs) and delivered bits after ``warmup`` slots.

    PT-BR: Observador: somas por UE da SINR do TB (média linear sobre seus RBs) e dos bits entregues após ``warmup``
    slots.
    """

    def __init__(self, sim, warmup: int):
        n = sim.info.n_ues
        self.sim, self.warmup = sim, warmup
        self.sinr_sum = np.zeros(n)
        self.n_tb = np.zeros(n, dtype=np.int64)
        self.bits = np.zeros(n)
        self.sinr_sum_short = np.zeros(n)
        self.n_tb_short = np.zeros(n, dtype=np.int64)
        self.slot = 0
        self.measured = 0
        self._mimo_sinr: tuple | None = None
        mimo = getattr(sim, "_mimo", None)
        if mimo is not None:  # capture the per-RB SINR the TB pipeline uses / PT: captura a SINR por RB usada no TB
            orig = mimo.slot_sinr

            def slot_sinr(*a, **k):
                out = orig(*a, **k)
                self._mimo_sinr = out
                return out

            mimo.slot_sinr = slot_sinr

    def on_slot(self, report) -> None:
        self.slot += 1
        if self.slot <= self.warmup:
            return
        self.measured += 1
        self.bits += np.asarray(report.ue["served_bits"], dtype=float)
        alloc = report.allocation
        serv = np.asarray(report.ue["serving_cell"])
        mask = np.asarray(alloc.ue_rb_mask(serv), dtype=bool)  # [U,B]
        n_rb = mask.sum(axis=1)
        sched = n_rb > 0
        if not sched.any():
            return
        # per-RB SINR of the slot with the interference of the actual allocations and beams (the same quantity
        # the TB pipeline used; recomputed because the slot report carries only the effective SINR)
        # PT: SINR por RB do slot com a interferência das alocações e feixes reais (a mesma grandeza usada pelo
        # PT: pipeline de TB; recalculada porque o relatório do slot traz apenas a SINR efetiva)
        if self._mimo_sinr is not None:  # MIMO path: layer-0 SINR of the scheduled UEs [K,B,L]
            # PT: caminho MIMO: SINR da camada 0 dos UEs escalonados [K,B,L]
            k_ue, s_kbl, m_kbl, _ = self._mimo_sinr
            self._mimo_sinr = None
            sinr = np.zeros(mask.shape)
            sinr[np.asarray(k_ue)] = np.where(np.asarray(m_kbl)[..., 0], np.nan_to_num(s_kbl[..., 0]), 0.0)
        else:
            sinr = np.broadcast_to(np.asarray(self.sim._sinr_rb(alloc.cell_active()), dtype=float), mask.shape)
        mean_tb = np.where(sched, (sinr * mask).sum(axis=1) / np.maximum(n_rb, 1), 0.0)
        self.sinr_sum += mean_tb
        self.n_tb += sched
        if self.measured <= SHORT_WINDOW:
            self.sinr_sum_short += mean_tb
            self.n_tb_short += sched


def run(
    *,
    drops: int = 8,
    slots: int = 200,
    warmup: int = 50,
    seed: int = 1,
    association: str = "dropped_cell",
    o2i: str = "height",
    o2i_loss: str = "tr36873",
    channel_site: str = "sector",
    sf_sigma: str = "ns3",
    plos_distance: str = "d2d",
    o2i_draw: str = "link",
    cqi0: str = "lowest_mcs",
    beamforming: str = "analog_grid",
    smoke: bool = False,
    fading: dict | None = None,
    verbose: bool = False,
) -> tuple[list[dict], dict]:
    """Run the drops; return the per-UE rows and a run summary (runtime, percentiles).

    PT-BR: Executa as realizações; retorna as linhas por UE e um resumo da execução (tempo, percentis).
    """
    from vektorran.core.engine import Simulator

    if not 0 <= warmup < slots:
        raise ValueError(f"need 0 <= warmup < slots, got warmup={warmup}, slots={slots}")
    t0 = time.perf_counter()
    sim = Simulator(
        "3gpp_uma",
        seed=seed,
        overrides=_with_fading(
            overrides(
                association=association,
                o2i=o2i,
                o2i_loss=o2i_loss,
                channel_site=channel_site,
                sf_sigma=sf_sigma,
                plos_distance=plos_distance,
                o2i_draw=o2i_draw,
                cqi0=cqi0,
                beamforming=beamforming,
                smoke=smoke,
            ),
            fading,
        ),
    )
    t_build = time.perf_counter() - t0
    rows: list[dict] = []
    t_drop: list[float] = []
    for d in range(drops):
        td = time.perf_counter()
        if d:
            sim.reset(seed + d)
        lay = sim.layout
        geo = geometry_sinr_db(sim)
        col = _SinrCollector(sim, warmup)
        sim.add_observer(col)
        sim.run(slots)
        sim.remove_observer(col)
        serv = np.asarray(sim.ues.serving_cell)
        t_meas = col.measured * sim.info.slot_duration_s
        pos = np.asarray(lay.ue_pos_m)
        indoor = np.asarray(lay.ue_indoor, dtype=bool)
        hint = lay.ue_cell_hint
        for u in range(sim.info.n_ues):
            m = col.sinr_sum[u] / col.n_tb[u] if col.n_tb[u] else float("nan")
            ms = col.sinr_sum_short[u] / col.n_tb_short[u] if col.n_tb_short[u] else float("nan")
            rows.append(
                {
                    "drop": d,
                    "seed": seed + d,
                    "ue": u,
                    "cell": int(serv[u]),
                    "drop_cell": int(hint[u]) if hint is not None else -1,
                    "indoor": int(indoor[u]),
                    "height_m": round(float(pos[u, 2]), 2),
                    "n_tb": int(col.n_tb[u]),
                    "geometry_sinr_db": round(float(geo[u]), 4),
                    "mean_dl_sinr_db": round(10.0 * math.log10(m), 4) if m > 0 else float("nan"),
                    f"mean_dl_sinr_{SHORT_WINDOW}ms_db": round(10.0 * math.log10(ms), 4) if ms > 0 else float("nan"),
                    "throughput_mbps": round(col.bits[u] / t_meas / 1e6, 5) if t_meas else float("nan"),
                }
            )
        t_drop.append(time.perf_counter() - td)
        if verbose:
            v = np.array([r["mean_dl_sinr_db"] for r in rows if r["drop"] == d])
            print(
                f"  drop {d + 1}/{drops} seed {seed + d}: SINR p5/p50/p95 "
                f"{' / '.join(f'{x:.2f}' for x in np.nanpercentile(v, (5, 50, 95)))} dB ({t_drop[-1]:.1f} s)",
                file=sys.stderr,
                flush=True,
            )
    vals = np.array([r["mean_dl_sinr_db"] for r in rows], dtype=float)
    summary = {
        "association": association,
        "o2i": o2i,
        "o2i_loss": o2i_loss,
        "channel_site": channel_site,
        "sf_sigma": sf_sigma,
        "plos_distance": plos_distance,
        "o2i_draw": o2i_draw,
        "cqi0": cqi0,
        "beamforming": beamforming,
        "drops": drops,
        "slots": slots,
        "warmup": warmup,
        "n_ues": int(sim.info.n_ues),
        "n_cells": int(sim.info.n_cells),
        "build_s": t_build,
        "s_per_drop": float(np.mean(t_drop)),
        "sinr_pct": dict(zip(PERCENTILES, np.nanpercentile(vals, PERCENTILES).tolist(), strict=True)),
    }
    return rows, summary


def geometry_sinr_db(sim) -> np.ndarray:
    """[U] wideband geometry SINR on the serving cell, every cell at full power, no fast fading.

    It uses the large-scale coupling of the drop (pathloss, O2I, shadowing and the antenna gain of the
    configuration): the single-element gain with ``mimo_dft``, the best-beam gain of every link with
    ``analog_grid``.

    PT-BR: [U] SINR de geometria de banda larga na célula servidora, toda célula em potência plena, sem desvanecimento
    rápido. Usa o acoplamento de larga escala da realização (perda de percurso, O2I, sombreamento e o ganho de antena
    da configuração): o ganho de um elemento com ``mimo_dft``, o ganho do melhor feixe de todo enlace com
    ``analog_grid``.
    """
    car = sim.config.carrier
    cg = np.asarray(sim.links.coupling_db, dtype=float)
    u = np.arange(cg.shape[1])
    p = 10.0 ** ((car.bs_tx_power_dbm + cg) / 10.0)
    s = p[np.asarray(sim.ues.serving_cell), u]
    noise = 10.0 ** ((-174.0 + 10.0 * math.log10(car.bandwidth_mhz * 1e6) + car.ue_noise_figure_db) / 10.0)
    return 10.0 * np.log10(s / (p.sum(axis=0) - s + noise))


def _with_fading(ov: dict, fading: dict | None) -> dict:
    """``ov`` with extra ``channel.fading.params`` (only for the MIMO variants, which set a fading section).

    PT-BR: ``ov`` com ``channel.fading.params`` extras (apenas para as variantes MIMO, que definem uma seção de
    desvanecimento).
    """
    if fading:
        if "channel.fading" not in ov:
            raise ValueError("fading parameters need beamforming mimo_dft or cellscan")
        ov["channel.fading"]["params"].update(fading)
    return ov


def write_csv(rows: list[dict], path: str | Path) -> None:
    """Write the per-UE rows to ``path`` (parent folders created).

    PT-BR: Grava as linhas por UE em ``path`` (pastas criadas).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_column(path: str | Path, column: str = "mean_dl_sinr_db") -> np.ndarray:
    """Finite values of ``column`` of a CSV file.

    PT-BR: Valores finitos da coluna ``column`` de um arquivo CSV.
    """
    with Path(path).open(newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if rd.fieldnames is None or column not in rd.fieldnames:
            raise ValueError(f"{path}: no column {column!r} (columns: {rd.fieldnames})")
        v = np.array([float(r[column]) for r in rd if r[column] not in ("", "nan", "NaN")], dtype=float)
    return v[np.isfinite(v)]


def count_missing(path: str | Path, column: str = "mean_dl_sinr_db") -> int:
    """Rows of a CSV file whose ``column`` is empty or not finite (VektorRAN: UEs never scheduled).

    PT-BR: Linhas de um arquivo CSV cuja ``column`` está vazia ou não é finita (VektorRAN: UEs nunca escalonados).
    """
    with Path(path).open(newline="", encoding="utf-8") as f:
        vals = [r.get(column, "") for r in csv.DictReader(f)]
    return sum(1 for v in vals if v in ("", "nan", "NaN") or not math.isfinite(float(v)))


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

    PT-BR: p-valor assintótico da estatística KS de duas amostras (distribuição de Kolmogorov, correção de
    Stephens).
    """
    ne = n * m / (n + m)
    lam = (math.sqrt(ne) + 0.12 + 0.11 / math.sqrt(ne)) * d
    if lam < 1e-3:
        return 1.0
    s = sum(2.0 * (-1) ** (k - 1) * math.exp(-2.0 * k * k * lam * lam) for k in range(1, 101))
    return float(min(max(s, 0.0), 1.0))


def compare(lena: np.ndarray, vr: np.ndarray, *, column: str = "mean_dl_sinr_db") -> dict:
    """Percentiles of both samples, their differences (VektorRAN - 5G-LENA) and the KS statistic.

    PT-BR: Percentis das duas amostras, suas diferenças (VektorRAN - 5G-LENA) e a estatística KS.
    """
    pl = np.percentile(lena, PERCENTILES)
    pv = np.percentile(vr, PERCENTILES)
    d = ks_statistic(lena, vr)
    return {
        "column": column,
        "n_lena": int(lena.size),
        "n_vr": int(vr.size),
        "mean_lena": float(np.mean(lena)),
        "mean_vr": float(np.mean(vr)),
        "pct": {p: (float(a), float(b), float(b - a)) for p, a, b in zip(PERCENTILES, pl, pv, strict=True)},
        "ks": d,
        "ks_pvalue": ks_pvalue(d, lena.size, vr.size),
    }


def print_comparison(r: dict) -> None:
    """Print the result of :func:`compare` as a Markdown table.

    PT-BR: Imprime o resultado de :func:`compare` como tabela Markdown.
    """
    print(f"{r['column']}: 5G-LENA n={r['n_lena']}, VektorRAN n={r['n_vr']}")
    print("| percentile | 5G-LENA | VektorRAN | VR - LENA |")
    print("|---|---|---|---|")
    for p, (a, b, dd) in r["pct"].items():
        print(f"| p{p} | {a:.2f} | {b:.2f} | {dd:+.2f} |")
    print(f"| mean | {r['mean_lena']:.2f} | {r['mean_vr']:.2f} | {r['mean_vr'] - r['mean_lena']:+.2f} |")
    print(f"KS statistic D = {r['ks']:.3f} (asymptotic p = {r['ks_pvalue']:.3g})")


def plot_cdf(samples: dict[str, np.ndarray], path: str | Path, xlabel: str) -> None:
    """Empirical CDFs of the samples to ``path`` (matplotlib, Agg backend).

    PT-BR: CDFs empíricas das amostras em ``path`` (matplotlib, backend Agg).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for name, v in samples.items():
        x = np.sort(v)
        ax.step(x, np.arange(1, x.size + 1) / x.size, where="post", label=f"{name} (n={x.size})")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("CDF")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _fading_args(a: argparse.Namespace) -> dict:
    out: dict = {}
    if a.top_k_cells is not None:
        out["top_k_cells"] = None if a.top_k_cells == "all" else int(a.top_k_cells)
    if a.antenna_normalization is not None:
        out["antenna_normalization"] = a.antenna_normalization
    return out


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (``run`` / ``compare``).

    PT-BR: Ponto de entrada de linha de comando (``run`` / ``compare``).
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the VektorRAN DenseA drops and write the per-UE CSV")
    r.add_argument("--drops", type=int, default=8)
    r.add_argument("--slots", type=int, default=200, help="slots per drop (1 ms each at 15 kHz)")
    r.add_argument("--warmup", type=int, default=50, help="slots discarded at the start of each drop")
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--association", choices=("dropped_cell", "max_rsrp"), default="dropped_cell")
    r.add_argument("--o2i", choices=("height", "indoor_flag"), default="height")
    r.add_argument(
        "--o2i-loss",
        choices=O2I_LOSS,
        default="tr36873",
        help="building penetration loss: tr36873 (Tab. 7.4.3-3, what ns-3 uses below 6 GHz) or 38901 (low/high loss)",
    )
    r.add_argument(
        "--channel-site",
        choices=("sector", "site"),
        default="sector",
        help="LOS / shadowing / LSPs / clusters drawn per sector (sector, as ns-3) or per site (site)",
    )
    r.add_argument(
        "--sf-sigma",
        choices=("ns3", "38901"),
        default="ns3",
        help="shadowing sigma: 7 dB on every link (ns3, UMa below 6 GHz) or Tab. 7.4.1-1 (38901)",
    )
    r.add_argument(
        "--plos-distance",
        choices=("d2d", "d2d_out"),
        default="d2d",
        help="LOS probability of indoor UEs from the full d2D (d2d, as ns-3) or from d2D-out (d2d_out, TR 38.901)",
    )
    r.add_argument(
        "--o2i-draw",
        choices=("link", "ue"),
        default="link",
        help="O2I depth d2D-in per link (link, as ns-3; per sector with --channel-site sector) or per UE (ue)",
    )
    r.add_argument(
        "--cqi0",
        choices=("lowest_mcs", "ineligible"),
        default="lowest_mcs",
        help="wideband CQI 0: schedule at MCS 0 (lowest_mcs, as 5G-LENA) or no new data (ineligible, VR default)",
    )
    r.add_argument("--beamforming", choices=BEAMFORMING, default="analog_grid")
    r.add_argument(
        "--top-k-cells",
        default=None,
        help="MIMO variants: detailed (ray-channel) links per UE, int or 'all' (default 8)",
    )
    r.add_argument("--antenna-normalization", choices=("mean", "los", "none"), default=None, help="MIMO variants")
    r.add_argument("--smoke", action="store_true", help="tiny run: 2 UEs per sector (tests)")
    r.add_argument("--out", required=True, help="output CSV")
    c = sub.add_parser("compare", help="compare a 5G-LENA per-UE CSV with a VektorRAN one")
    c.add_argument("--lena", required=True)
    c.add_argument("--vr", required=True)
    c.add_argument("--column", default="mean_dl_sinr_db")
    c.add_argument("--plot", help="write a CDF plot (PNG/PDF) here")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        if not 0 <= a.warmup < a.slots:
            ap.error(f"need 0 <= --warmup < --slots (got {a.warmup}, {a.slots})")
        rows, s = run(
            drops=a.drops,
            slots=a.slots,
            warmup=a.warmup,
            seed=a.seed,
            association=a.association,
            o2i=a.o2i,
            o2i_loss=a.o2i_loss,
            channel_site=a.channel_site,
            sf_sigma=a.sf_sigma,
            plos_distance=a.plos_distance,
            o2i_draw=a.o2i_draw,
            cqi0=a.cqi0,
            beamforming=a.beamforming,
            smoke=a.smoke,
            fading=_fading_args(a),
            verbose=True,
        )
        write_csv(rows, a.out)
        pct = " / ".join(f"p{p} {v:.2f}" for p, v in s["sinr_pct"].items())
        print(
            f"{a.out}: {len(rows)} UEs ({s['drops']} drops x {s['n_ues']}), association {s['association']}, "
            f"o2i {s['o2i']} / {s['o2i_loss']}, channel site {s['channel_site']}, sigma_SF {s['sf_sigma']}, "
            f"P_LOS distance {s['plos_distance']}, d2D-in per {s['o2i_draw']}, CQI 0 {s['cqi0']}, "
            f"beamforming {s['beamforming']}; mean DL SINR [dB] {pct}; "
            f"{s['s_per_drop']:.1f} s/drop (build {s['build_s']:.1f} s)"
        )
        return 0
    lena, vr = read_column(a.lena, a.column), read_column(a.vr, a.column)
    res = compare(lena, vr, column=a.column)
    print_comparison(res)
    for name, path in (("5G-LENA", a.lena), ("VektorRAN", a.vr)):
        n_miss = count_missing(path, a.column)
        if n_miss:  # never-scheduled UEs are left out of the CDF / PT: UEs nunca escalonados ficam fora da CDF
            print(f"{name}: {n_miss} rows without a value (UEs never scheduled) are not in the CDF")
    if a.plot:
        unit = " [dB]" if a.column.endswith("_db") else (" [Mbit/s]" if a.column.endswith("_mbps") else "")
        plot_cdf({"5G-LENA": lena, "VektorRAN": vr}, a.plot, a.column + unit)
        print(f"wrote {a.plot}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
