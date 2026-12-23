"""Small synthetic inputs (interfaces v1) for contract tests and unit tests of components.

PT-BR: Entradas sintéticas pequenas (interfaces v1) para testes de contrato e testes unitários de componentes.
"""

from __future__ import annotations

from typing import cast

import numpy as np

from vektorran.core import registry
from vektorran.core.interfaces import (
    Allocation,
    CsiReport,
    HarqEvents,
    Layout,
    LinkAbstraction,
    LinkAdaptation,
    QosArrays,
    RetxList,
    SlotContext,
    SlotReport,
    SystemInfo,
)
from vektorran.core.state import LinkState, gcs_angles, link_geometry


def make_info(n_cells: int = 3, n_ues: int = 12, n_rb: int = 8, numerology: int = 0) -> SystemInfo:
    scs = 15e3 * 2**numerology
    return SystemInfo(
        n_cells=n_cells,
        n_ues=n_ues,
        n_rb=n_rb,
        n_sites=max(1, n_cells // 3),
        fc_hz=3.5e9,
        bandwidth_hz=n_rb * 12 * scs / 0.9,
        numerology=numerology,
        scs_hz=scs,
        slot_duration_s=1e-3 / 2**numerology,
        bs_tx_power_dbm=46.0,
        noise_figure_db=9.0,
    )


def make_positions(info: SystemInfo, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """cell_pos [C,3], cell_az [C], ue_pos [U,3] in a ~1 km square.

    PT-BR: cell_pos [C,3], cell_az [C], ue_pos [U,3] num quadrado de ~1 km.
    """
    c, u = info.n_cells, info.n_ues
    cell_pos = np.column_stack([rng.uniform(-300, 300, c), rng.uniform(-300, 300, c), np.full(c, 25.0)])
    cell_az = rng.uniform(0, 360, c)
    ue_pos = np.column_stack([rng.uniform(-500, 500, u), rng.uniform(-500, 500, u), np.full(u, 1.5)])
    return cell_pos, cell_az, ue_pos


def make_layout(info: SystemInfo, rng: np.random.Generator) -> Layout:
    cp, az, up = make_positions(info, rng)
    return Layout(
        cell_pos_m=cp,
        cell_azimuth_deg=az,
        cell_site=np.arange(info.n_cells) // 3,
        ue_pos_m=up,
        ue_indoor=np.zeros(info.n_ues, dtype=bool),
    )


def make_links(info: SystemInfo, rng: np.random.Generator) -> LinkState:
    cell_pos, cell_az, ue_pos = make_positions(info, rng)
    d2d, d3d, az, el = link_geometry(cell_pos, cell_az, ue_pos)
    theta, phi = gcs_angles(az, el, cell_az)
    pl = 32.45 + 20 * np.log10(info.fc_ghz) + 20 * np.log10(np.maximum(d3d, 1.0))
    zeros = np.zeros_like(d2d)
    rx = 10 ** ((info.bs_tx_power_dbm - 10 * np.log10(info.n_rb) - pl) / 10)
    return LinkState(
        d2d_m=d2d,
        d3d_m=d3d,
        az_rel_deg=az,
        el_deg=el,
        los=np.ones_like(d2d, dtype=bool),
        pathloss_db=pl,
        shadowing_db=zeros,
        antenna_gain_db=zeros,
        coupling_db=-pl,
        rx_rb_mw=rx,
        theta_deg=theta,
        phi_deg=phi,
        ue_vel_mps=np.zeros((info.n_ues, 3)),
        serving_cell=np.argmax(rx, axis=0).astype(np.int32),
        ue_pos_m=ue_pos,
    )


def make_csi(info: SystemInfo, sinr_lin: np.ndarray) -> CsiReport:
    n = info.n_ues
    return CsiReport(
        ri=np.ones(n, dtype=np.int8),
        age_slots=np.zeros(n, dtype=np.int64),
        valid=np.ones(n, dtype=bool),
        sinr_rb_lin=sinr_lin,
        pmi=np.full(n, -1),
    )


def phy_pair(info: SystemInfo) -> tuple[LinkAdaptation, LinkAbstraction]:
    """Reference (link_adaptation, link_abstraction) instances, reset to ``info``.

    PT-BR: Instâncias de referência (link_adaptation, link_abstraction), reiniciadas para ``info``.
    """
    la = registry.create("link_adaptation", "shannon")
    link = registry.create("link_abstraction", "shannon")
    la.reset(info)
    link.reset(info)
    return cast(LinkAdaptation, la), cast(LinkAbstraction, link)


def make_context(
    info: SystemInfo,
    seed: int = 0,
    slot: int = 0,
    buffer_bits: np.ndarray | None = None,
    p_empty: float = 0.25,
    sinr_db_range: tuple[float, float] = (-5.0, 25.0),
    serving_cell: np.ndarray | None = None,
    retx: RetxList | None = None,
    harq_free: np.ndarray | None = None,
) -> SlotContext:
    """A random but reproducible v1 :class:`SlotContext` (Shannon LA estimates).

    PT-BR: Um :class:`SlotContext` v1 aleatório mas reproduzível (estimativas de LA Shannon).
    """
    rng = np.random.default_rng(seed)
    n_u, n_b = info.n_ues, info.n_rb
    serving = (
        np.asarray(serving_cell, dtype=np.int32)
        if serving_cell is not None
        else (np.arange(n_u) % info.n_cells).astype(np.int32)
    )
    sinr_db = rng.uniform(*sinr_db_range, size=(n_u, n_b))
    if buffer_bits is None:
        buffer_bits = rng.uniform(1e3, 1e5, n_u)
        buffer_bits[rng.random(n_u) < p_empty] = 0.0
    buffer_bits = np.asarray(buffer_bits, dtype=float)
    la, link = phy_pair(info)
    csi = make_csi(info, 10 ** (sinr_db / 10))
    est = la.rb_estimates(csi, np.ones(n_u, dtype=np.int8))
    return SlotContext(
        slot=slot,
        t_s=slot * info.slot_duration_s,
        info=info,
        serving_cell=serving,
        eligible_base=np.ones(n_u, dtype=bool),
        csi=csi,
        sinr_est_db=est.sinr_db,
        mcs_rb=est.mcs,
        bits_per_rb=est.bits,
        rate_rb_bps=est.bits / info.slot_duration_s,
        avg_tput_bps=rng.uniform(1e5, 1e7, n_u),
        wideband_sinr_db=sinr_db.mean(axis=1),
        buffer_bits=buffer_bits,
        hol_delay_s=np.where(buffer_bits > 0, rng.uniform(0, 0.05, n_u), 0.0),
        deadline_remaining_s=np.full(n_u, np.inf),
        qos=QosArrays.default(n_u),
        harq_free=np.ones(n_u, dtype=bool) if harq_free is None else np.asarray(harq_free, dtype=bool),
        retx=retx if retx is not None else RetxList.empty(n_b),
        rng=np.random.default_rng(seed + 1),
        link_adaptation=la,
        link_abstraction=link,
    )


def make_retx(ctx: SlotContext, ues: list[int], n_rb: int = 2) -> RetxList:
    """A synthetic RetxList for the given UEs (adaptive retx of ``n_rb`` RBs).

    PT-BR: Uma RetxList sintética para os UEs dados (retx adaptativa de ``n_rb`` RBs).
    """
    k = len(ues)
    b = ctx.info.n_rb
    rbs = np.zeros((k, b), dtype=bool)
    rbs[:, :n_rb] = True
    i = np.arange(k)
    return RetxList(
        ue=np.asarray(ues),
        proc=i % 4,
        tb_id=1000 + i,
        tbs_bits=np.full(k, 500),
        mcs=np.full(k, -1),
        modcod=np.full(k, -1),
        layers=np.ones(k, dtype=np.int64),
        n_rb=np.full(k, n_rb),
        rbs=rbs,
        rv=np.full(k, 2),
        n_tx=np.ones(k, dtype=np.int64),
        t_first_tx=i,
    )


def fake_report(ctx: SlotContext, alloc: Allocation, success: bool = True) -> SlotReport:
    """A plausible :class:`SlotReport` for ``alloc`` (all blocks delivered if ``success``).

    PT-BR: Um :class:`SlotReport` plausível para ``alloc`` (todos os blocos entregues se ``success``).
    """
    info = ctx.info
    n_rb = alloc.n_rb()
    scheduled = n_rb > 0
    served = np.where(scheduled & success, np.minimum(alloc.tbs_bits, ctx.buffer_bits), 0.0).astype(float)
    eff_db = np.full(ctx.n_ues, np.nan)
    eff_db[scheduled] = ctx.wideband_sinr_db[scheduled]
    return SlotReport(
        slot=ctx.slot,
        t_s=ctx.t_s,
        ue={
            "serving_cell": ctx.serving_cell,
            "n_rb": n_rb,
            "scheduled": scheduled,
            "mcs": alloc.mcs,
            "layers": alloc.layers,
            "tbs_bits": alloc.tbs_bits,
            "is_retx": alloc.is_retx,
            "ack": scheduled & success,
            "bler": np.zeros(ctx.n_ues),
            "served_bits": served,
            "buffer_bits": np.maximum(ctx.buffer_bits - served, 0.0),
            "sinr_eff_db": eff_db,
            "wideband_sinr_db": ctx.wideband_sinr_db,
            "avg_tput_bps": ctx.avg_tput_bps,
        },
        cell={
            "rb_used": (alloc.rb_owner >= 0).sum(axis=1),
            "served_bits": np.bincount(ctx.serving_cell, weights=served, minlength=info.n_cells),
        },
        allocation=alloc,
        extra={"harq_events": HarqEvents.empty()},
    )
