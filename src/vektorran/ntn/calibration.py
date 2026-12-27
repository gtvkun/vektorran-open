"""Reduced NTN system-level calibration (TR 38.821 V16.2.0 §6.1.1).

The downlink calibration of TR 38.821 §6.1.1 compares, between companies, the CDFs of the
**coupling loss** (pathloss + shadowing − antenna gains of the serving beam) and of the
**geometry SINR** (full-load wideband SINR) of UEs dropped in the 19 central
"metric" beams of a satellite seen at 90° elevation, with 2 extra tiers of interfering beams (61
beams) for frequency reuse 1 and 4 extra tiers (127 beams) for reuse 3 (Tables 6.1.1.1-4/-5; cases
SC9/SC10 of Table 6.1.1.1-9 for LEO-600 set-1 S-band, results in Table 6.1.1.2-1). The channel is
LOS with gaseous absorption, no scintillation, clutter or extra losses; handheld UEs, 10 per metric
beam.

:func:`run` builds that configuration with the catalog components (``deployment/ntn_beams``,
``antenna/ntn_satellite``, ``pathloss/ntn_38811``, ``los/ntn_38811`` forced LOS, no shadow fading)
through :class:`~vektorran.core.engine.Simulator` (only the reset is needed: no slot is simulated)
and returns the samples and their percentiles. Reuse 3 (and 4) is evaluated on the same drop by
keeping only the interferers of the serving beam's colour (:func:`~vektorran.ntn.deployment.beam_colors`).

PT-BR: Calibração em nível de sistema NTN reduzida (TR 38.821 V16.2.0 §6.1.1).

A calibração de enlace de descida (DL) da TR 38.821 §6.1.1 compara, entre empresas, as CDFs da **perda de acoplamento**
(perda de percurso + sombreamento − ganhos de antena do feixe servidor) e da **SINR de
geometria** (SINR wideband a plena carga) de UEs distribuídos nos 19 feixes centrais "de métrica" de um satélite
visto a 90° de elevação, com 2 anéis extras de feixes interferentes (61 feixes) para reúso de frequência 1 e 4
anéis extras (127 feixes) para reúso 3 (Tabelas 6.1.1.1-4/-5; casos SC9/SC10 da Tabela 6.1.1.1-9 para LEO-600
set-1 banda S, resultados na Tabela 6.1.1.2-1). O canal é LOS com absorção gasosa, sem cintilação, clutter ou
perdas extras; UEs handheld, 10 por feixe de métrica.

:func:`run` monta essa configuração com os componentes do catálogo (``deployment/ntn_beams``,
``antenna/ntn_satellite``, ``pathloss/ntn_38811``, ``los/ntn_38811`` com LOS forçado, sem sombreamento) através do
:class:`~vektorran.core.engine.Simulator` (apenas o reset é necessário: nenhum slot é simulado) e retorna as amostras e
os seus percentis. O reúso 3 (e 4) é avaliado na mesma realização mantendo apenas os interferentes da cor do feixe
servidor (:func:`~vektorran.ntn.deployment.beam_colors`).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vektorran.ntn.deployment import beam_colors

PERCENTILES = (5.0, 50.0, 95.0)


def calibration_scenario(
    orbit: str = "leo600",
    param_set: str = "set1",
    reuse: int = 1,
    ue_per_beam: int = 10,
    seed: int = 1,
) -> dict[str, Any]:
    """Scenario dict of the TR 38.821 §6.1.1 downlink calibration (S-band, handheld, nadir).

    PT-BR: Dicionário de cenário da calibração de DL da TR 38.821 §6.1.1 (banda S, handheld, nadir).
    """
    n_tiers = 4 if reuse == 1 else 6
    return {
        "name": f"ntn_calibration_{orbit}_{param_set}_reuse{reuse}",
        "simulation": {"n_slots": 1, "numerology": 0, "seed": seed},
        "carrier": {"fc_ghz": 2.0, "bandwidth_mhz": 30, "ue_noise_figure_db": 7.0},
        "deployment": {
            "name": "ntn_beams",
            "params": {
                "orbit": orbit,
                "param_set": param_set,
                "band": "s",
                "elevation_deg": 90.0,
                "n_tiers": n_tiers,
                "ue_tiers": 2,
                "ue_per_beam": ue_per_beam,
                "bandwidth_mhz": 30,
            },
        },
        "mobility": {"name": "static", "params": {"virtual_velocity": False}},
        "channel": {
            "los": {"name": "ntn_38811", "params": {"force": "los"}},
            "pathloss": {"name": "ntn_38811", "params": {"scenario": "suburban_rural"}},
            "shadowing": "none",
            "fading": "flat",
        },
        "antenna": {"name": "ntn_satellite", "params": {"orbit": orbit, "param_set": param_set}},
        "phy": {"csi": "ideal", "link_abstraction": "shannon", "link_adaptation": "shannon", "harq": "none"},
        "mac": {"scheduler": "round_robin"},
        "traffic": "full_buffer",
        "rrm": {"association": "max_rx_power"},
        "metrics": ["sinr"],
        "results": {"record": False},
    }


def run(
    orbit: str = "leo600",
    param_set: str = "set1",
    reuse: int = 1,
    n_drops: int = 1,
    ue_per_beam: int = 10,
    seed: int = 1,
) -> dict[str, Any]:
    """Coupling loss and geometry SINR samples of ``n_drops`` drops.

    Returns ``{"coupling_loss_db": [N], "geometry_sinr_db": [N], "percentiles": {name: {p: value}}}``.

    PT-BR: Amostras de perda de acoplamento e de SINR de geometria de ``n_drops`` realizações. Retorna
    ``{"coupling_loss_db": [N], "geometry_sinr_db": [N], "percentiles": {nome: {p: valor}}}``.
    """
    from vektorran.core.engine import Simulator

    n_tiers = 4 if reuse == 1 else 6
    colors = beam_colors(n_tiers, reuse)
    cl_all: list[np.ndarray] = []
    sinr_all: list[np.ndarray] = []
    for d in range(n_drops):
        sim = Simulator(calibration_scenario(orbit, param_set, reuse, ue_per_beam, seed + d))
        rx = np.asarray(sim.links.rx_rb_mw, dtype=float)  # [C,U] per-RB received power, full load
        u = np.arange(sim.info.n_ues)
        serv = sim.ues.serving_cell
        same = colors[:, None] == colors[serv][None, :]
        s = rx[serv, u]
        interf = np.sum(np.where(same, rx, 0.0), axis=0) - s
        sinr_all.append(10.0 * np.log10(s / (interf + sim.noise_rb_mw)))
        cl_all.append(-np.asarray(sim.links.coupling_db)[serv, u])
    cl = np.concatenate(cl_all)
    sinr = np.concatenate(sinr_all)
    pct = {
        "coupling_loss_db": dict(zip(PERCENTILES, np.percentile(cl, PERCENTILES).tolist(), strict=True)),
        "geometry_sinr_db": dict(zip(PERCENTILES, np.percentile(sinr, PERCENTILES).tolist(), strict=True)),
    }
    return {"coupling_loss_db": cl, "geometry_sinr_db": sinr, "percentiles": pct}
