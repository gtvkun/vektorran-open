"""TR 38.901 system-level layouts: hexagonal macro grid (UMa/UMi/RMa presets, wrap-around)
and the InH-Office room (``docs/specs/deployment.md``).

Hexagonal grid (§4.1): sites on the lattice of eq. (D-1) in canonical order, cells
``c = s·n_sectors + k`` with boresights 30°/150°/270° (TR 38.901 Tab. 7.8-1). Wrap-around
(§4.2, eq. D-3) is exposed as ``Layout.wrap_offsets_m``; the engine's link geometry picks the
closest image (eq. D-4). UEs are dropped uniformly in the sector rhombus (§4.6, direct
parallelogram sampling) or in the union of the hexagons, with rejection of ``d2D < min_d2d``,
then indoor/in-car/floor/d2D-in/building type are drawn (:mod:`.ue_attributes`).

InH-Office (§4.7, TR 38.901 Tab. 7.2-2 / Fig. 7.2-1): 120 m × 50 m room, 12 sites on a 6×2
grid with ISD 20 m at 3 m height.

PT-BR: Layouts em nível de sistema da TR 38.901: grade macro hexagonal (presets UMa/UMi/RMa, wrap-around) e a sala
InH-Office (``docs/specs/deployment.md``).

Grade hexagonal (§4.1): sítios no reticulado da eq. (D-1) em ordem canônica, células ``c = s·n_sectors + k``
com apontamentos 30°/150°/270° (TR 38.901 Tab. 7.8-1). O wrap-around (§4.2, eq. D-3) é exposto como
``Layout.wrap_offsets_m``; a geometria de enlace do motor escolhe a imagem mais próxima (eq. D-4). Os UEs são
distribuídos uniformemente no losango do setor (§4.6, amostragem direta do paralelogramo) ou na união dos
hexágonos, com rejeição de ``d2D < min_d2d``; depois são sorteados indoor/no carro/andar/d2D-in/tipo de
prédio (:mod:`.ue_attributes`).

InH-Office (§4.7, TR 38.901 Tab. 7.2-2 / Fig. 7.2-1): sala de 120 m × 50 m, 12 sítios em grade 6×2 com ISD de
20 m a 3 m de altura.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from vektorran.core.component import Component
from vektorran.core.interfaces import Layout
from vektorran.core.registry import register
from vektorran.deployment.geometry import (
    SQRT3,
    hex_site_positions,
    hex_vertices,
    hex_wrap_offsets,
    nearest_site_distance,
    rectangle_polygon,
    union_outline,
)
from vektorran.deployment.ue_attributes import UeAttributeParams, draw_link_d2d_in, draw_ue_attributes

Array = np.ndarray

_REF_LAYOUT = "3GPP TR 38.901 V17.0.0 §7.2, Table 7.2-1 (UMa/UMi layout), Table 7.2-3 (RMa)"
_REF_WRAP = "3GPP TR 38.901 V17.0.0 §7.8, Table 7.8-1 (sectorisation 30/150/270°, wrap-around)"
_REF_O2I = "3GPP TR 38.901 V17.0.0 §7.4.3, Table 7.4.3-2 (d2D-in, low/high loss buildings)"
_REF_H = "3GPP TR 36.873 V12.7.0 Table 6-1 (indoor UE height 3(n_fl-1)+1.5 m, N_fl ~ U{4..8})"
_REF_STEP = "3GPP TR 38.901 V17.0.0 §7.5 steps 1-2 (wrap copies are separate BSs; UT-specific indoor state)"

_MAX_REJECTION_ROUNDS = 10_000


def _wrap_deg(x: Array) -> Array:
    return (np.asarray(x, dtype=float) + 180.0) % 360.0 - 180.0


def _default_azimuths(n_sectors: int) -> list[float]:
    return [30.0, 150.0, 270.0] if n_sectors == 3 else [0.0]


def _rhombus(rng: np.random.Generator, origin: Array, az_deg: Array, big_r: float) -> Array:
    """Uniform points in the rhombus O, O+R∠(az−60°), O+R∠az, O+R∠(az+60°) (§4.6).

    PT-BR: Pontos uniformes no losango O, O+R∠(az−60°), O+R∠az, O+R∠(az+60°) (§4.6).
    """
    n = int(origin.shape[0])
    u, v = rng.random(n), rng.random(n)
    a1, a3 = np.radians(az_deg - 60.0), np.radians(az_deg + 60.0)
    p1 = big_r * np.column_stack([np.cos(a1), np.sin(a1)])
    p3 = big_r * np.column_stack([np.cos(a3), np.sin(a3)])
    return origin + u[:, None] * p1 + v[:, None] * p3


def _in_hexagon(rng: np.random.Generator, origin: Array, big_r: float, rot_deg: float = 0.0) -> Array:
    """Uniform points in the hexagons centred at ``origin`` with vertices at ``30° + rot + 60°·k`` (one of 3 rhombi).

    PT-BR: Pontos uniformes nos hexágonos centrados em ``origin`` com vértices em ``30° + rot + 60°·k``
    (um de 3 losangos).
    """
    k = rng.integers(0, 3, int(origin.shape[0]))
    return _rhombus(rng, origin, 30.0 + rot_deg + 120.0 * k, big_r)


def _rotate(xy: Array, deg: float) -> Array:
    """Rotate ``[..., 2]`` points counter-clockwise by ``deg`` about the origin.

    PT-BR: Gira pontos ``[..., 2]`` no sentido anti-horário de ``deg`` em torno da origem.
    """
    if deg == 0.0:
        return xy
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.stack([c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1]], axis=-1)


class _HexParams(UeAttributeParams):
    n_rings: int = Field(
        2,
        ge=0,
        le=4,
        description="Rings around the centre site (1 -> 7 sites, 2 -> 19 sites).",
        json_schema_extra={"description_pt": "Anéis em torno do site central (1 -> 7 sites, 2 -> 19 sites)."},
    )
    isd_m: float = Field(
        500.0,
        ge=10,
        le=10000,
        description="Inter-site distance D.",
        json_schema_extra={"unit": "m", "description_pt": "Distância entre sites D."},
    )
    n_sectors: Literal[1, 3] = Field(
        3, description="Sectors (cells) per site.", json_schema_extra={"description_pt": "Setores (células) por site."}
    )
    sector_azimuths_deg: list[float] | None = Field(
        None,
        description="Boresight bearing per sector; default [30,150,270] (3 sectors) or [0] (1 sector).",
        json_schema_extra={
            "unit": "deg",
            "description_pt": ("Azimute de apontamento por setor; padrão [30,150,270] (3 setores) ou [0] (1 setor)."),
        },
    )
    mech_downtilt_deg: float = Field(
        0.0,
        ge=0,
        le=30,
        description="Mechanical downtilt β (positive = down).",
        json_schema_extra={
            "unit": "deg",
            "description_pt": "Inclinação mecânica (downtilt) β (positiva = para baixo).",
        },
    )
    h_bs_m: float = Field(
        25.0,
        ge=1,
        le=150,
        description="BS antenna height.",
        json_schema_extra={"unit": "m", "description_pt": "Altura da antena da BS."},
    )
    ue_per_cell: int = Field(
        10,
        ge=0,
        le=100000,
        description="UEs per cell (sector).",
        json_schema_extra={"unit": "UE", "description_pt": "UEs por célula (setor)."},
    )
    ue_drop: Literal["per_cell", "sector_hexagon", "uniform_area"] = Field(
        "per_cell",
        description=(
            "Drop UEs per sector rhombus, per sector-cell hexagon (radius ISD/3, centred ISD/3 along the "
            "boresight, the site at one vertex) or uniformly in the union of the hexagons."
        ),
        json_schema_extra={
            "description_pt": (
                "Sorteia os UEs por losango de setor, por hexágono de célula-setor (raio ISD/3, "
                "centrado a ISD/3 ao longo do boresight, com o site em um vértice) ou "
                "uniformemente na união dos hexágonos."
            )
        },
    )
    site_rotation_deg: float = Field(
        0.0,
        ge=-180,
        le=180,
        description=(
            "Rotate the site lattice (and the wrap-around offsets) about the centre site while keeping the "
            "boresights; 30° puts ring-1 sites at 30/90/…/330°, the 'cloverleaf' lattice in which the "
            "sector_hexagon cells of all sites tile the plane."
        ),
        json_schema_extra={
            "unit": "deg",
            "description_pt": (
                "Gira o reticulado de sites (e os deslocamentos de wrap-around) em torno do site "
                "central mantendo os apontamentos; 30° coloca os sites do anel 1 em 30/90/…/330°, "
                "o reticulado 'cloverleaf' em que as células sector_hexagon de todos os sites ladrilham "
                "o plano."
            ),
        },
    )
    min_d2d_m: float = Field(
        35.0,
        ge=0,
        description="Minimum BS-UE 2D distance.",
        json_schema_extra={"unit": "m", "description_pt": "Distância 2D mínima BS-UE."},
    )
    wrap_around: bool = Field(
        True,
        description="Expose wrap-around offsets (eq. D-3; needs n_rings >= 1).",
        json_schema_extra={"description_pt": "Expõe os deslocamentos de wrap-around (eq. D-3; exige n_rings >= 1)."},
    )
    channel_site: Literal["site", "sector"] = Field(
        "site",
        description=(
            "Key of the channel draws of a cell (Layout.cell_channel_site): 'site' (TR 38.901: co-sited sectors "
            "share the LOS state, shadowing / large-scale parameters, the pathloss h_E draw, the clusters and the "
            "TDL delay spread) or 'sector' (opt-in, deviates from TR 38.901: every sector draws these "
            "independently, as simulators that draw them per gNB node do, e.g. ns-3 / 5G-LENA; for "
            "cross-simulator comparisons). The O2I depth d2D-in and the O2I σ_P stay per UE. Layout.cell_site, "
            "positions and the site lattice are unchanged (cell_site stays the physical gNB)."
        ),
        json_schema_extra={
            "description_pt": (
                "Chave dos sorteios de canal de uma célula (Layout.cell_channel_site): 'site' (TR "
                "38.901: setores co-localizados compartilham o estado LOS, o sombreamento / "
                "parâmetros de larga escala, o sorteio de h_E da perda de percurso, os clusters e "
                "o espalhamento de atraso do TDL) ou 'sector' (opcional, diverge do TR 38.901: "
                "cada setor sorteia esses valores de forma independente, como fazem simuladores "
                "que os sorteiam por nó gNB, p. ex. ns-3 / 5G-LENA; para comparações entre "
                "simuladores). A profundidade O2I d2D-in e o σ_P de O2I continuam por UE. "
                "Layout.cell_site, as posições e o reticulado de sites não mudam (cell_site continua "
                "sendo o gNB físico)."
            )
        },
    )
    o2i_draw: Literal["ue", "link"] = Field(
        "ue",
        description=(
            "Granularity of the O2I depth d2D-in: 'ue' (TR 38.901 §7.4.3: one d2D-in per UE, default) or 'link' "
            "(opt-in, deviates from TR 38.901: one d2D-in per channel-draw key of the cell (Layout.channel_site(), "
            "so per sector with channel_site 'sector') and UE, as ns-3 / 5G-LENA draws it per gNB-UE link; for "
            "cross-simulator comparisons). Sets Layout.link_d2d_in_m [C,U]; the O2I state, the building type and "
            "the O2I σ_P stay per UE. The extra numbers are drawn after every other draw of the deployment."
        ),
        json_schema_extra={
            "description_pt": (
                "Granularidade da profundidade O2I d2D-in: 'ue' (TR 38.901 §7.4.3: um d2D-in por "
                "UE, padrão) ou 'link' (opcional, diverge do TR 38.901: um d2D-in por chave de "
                "sorteio de canal da célula (Layout.channel_site(), ou seja, por setor com "
                "channel_site 'sector') e UE, como o ns-3 / 5G-LENA sorteia por enlace gNB-UE; "
                "para comparações entre simuladores). Define Layout.link_d2d_in_m [C,U]; o estado "
                "O2I, o tipo de edifício e o σ_P de O2I continuam por UE. Os números extras são "
                "sorteados após todos os demais sorteios da implantação."
            )
        },
    )

    @model_validator(mode="after")
    def _check_hex(self) -> _HexParams:
        az = self.sector_azimuths_deg
        if az is not None and len(az) != self.n_sectors:
            raise ValueError("sector_azimuths_deg must have n_sectors entries")
        if self.min_d2d_m >= 0.95 * self.isd_m / SQRT3:
            raise ValueError("min_d2d_m too large for the cell radius ISD/sqrt(3)")
        return self


@register(
    "deployment",
    "hex_38901",
    summary="TR 38.901 hexagonal grid (19/7 sites x 3 sectors, wrap-around) with indoor/floor/O2I UE drop.",
    summary_pt=(
        "Grade hexagonal do TR 38.901 (19/7 sites x 3 setores, wrap-around) com sorteio de UEs indoor/andar/O2I."
    ),
    description=(
        "Hexagonal macro layout of TR 38.901 Tab. 7.2-1 (default values = UMa). Sites in canonical order "
        "(centre, ring 1 counter-clockwise from 0°, ring 2...), cells c = site*n_sectors + sector, boresights "
        "30/150/270°. Wrap-around offsets of eq. (D-3) in Layout.wrap_offsets_m. UEs uniform per sector "
        "rhombus (or over the whole area) with d2D >= min_d2d, then indoor (Bernoulli), in-car, floor/height "
        "(TR 36.873), d2D-in = min(U1,U2)*d_max and high/low-loss building type."
    ),
    references=[_REF_LAYOUT, _REF_WRAP, _REF_O2I, _REF_H, _REF_STEP],
    status="tested",
    author="VektorRAN contributors",
    examples=[
        {"n_rings": 1, "ue_per_cell": 2},
        {"n_rings": 0, "n_sectors": 1, "ue_per_cell": 3, "ue_drop": "uniform_area"},
    ],
)
class Hex38901(Component):
    """TR 38.901 hexagonal layout with wrap-around (UMa defaults).

    PT-BR: Layout hexagonal da TR 38.901 com wrap-around (valores padrão de UMa).
    """

    class Params(_HexParams):
        pass

    params: _HexParams

    def place(self, rng: np.random.Generator) -> Layout:
        p = self.params
        rot = float(p.site_rotation_deg)
        sites = _rotate(hex_site_positions(p.n_rings, p.isd_m), rot)
        n_s, n_sec = sites.shape[0], p.n_sectors
        az = np.asarray(p.sector_azimuths_deg or _default_azimuths(n_sec), dtype=float)
        cell_xy = np.repeat(sites, n_sec, axis=0)
        n_c = cell_xy.shape[0]
        cell_az = np.tile(az, n_s)
        cell_site = np.repeat(np.arange(n_s, dtype=np.int32), n_sec)
        # opt-in: independent channel draws per sector (cell_site stays physical)
        # PT: opcional: sorteios do canal independentes por setor (cell_site continua físico)
        chan_site = np.arange(n_s * n_sec, dtype=np.int32) if p.channel_site == "sector" else None
        wrap = np.zeros((1, 2))
        if p.wrap_around and p.n_rings >= 1:
            wrap = _rotate(hex_wrap_offsets(p.n_rings, p.isd_m), rot)
        big_r = p.isd_m / SQRT3

        if p.ue_drop == "per_cell":
            hint = np.repeat(np.arange(n_c, dtype=np.int32), p.ue_per_cell)
            ue_xy = self._drop_per_cell(rng, cell_xy[hint], cell_az[hint], big_r, n_sec, rot)
        elif p.ue_drop == "sector_hexagon":
            hint = np.repeat(np.arange(n_c, dtype=np.int32), p.ue_per_cell)
            ue_xy = self._drop_sector_hexagon(rng, cell_xy[hint], cell_az[hint], p.isd_m / 3.0, n_sec, rot)
        else:
            hint = None
            ue_xy = self._drop_uniform(rng, sites, n_c * p.ue_per_cell, big_r, wrap, rot)

        d_near, _ = nearest_site_distance(ue_xy, sites, wrap)
        att = draw_ue_attributes(rng, ue_xy.shape[0], p, d_near)
        link_d_in = None
        if p.o2i_draw == "link":  # opt-in: d2D-in per (channel key, UE), drawn last / PT: por (chave, UE), por último
            keys = cell_site if chan_site is None else chan_site  # = Layout.channel_site()
            _, key_idx = np.unique(keys, return_inverse=True)
            per_key = draw_link_d2d_in(rng, int(np.max(key_idx)) + 1 if n_c else 0, att.indoor, p, d_near)
            link_d_in = per_key[key_idx.ravel()]
        return Layout(
            cell_pos_m=np.column_stack([cell_xy, np.full(n_c, p.h_bs_m)]),
            cell_azimuth_deg=cell_az,
            cell_site=cell_site,
            cell_channel_site=chan_site,
            link_d2d_in_m=link_d_in,
            ue_pos_m=np.column_stack([ue_xy, att.height_m]),
            ue_indoor=att.indoor,
            ue_cell_hint=hint,
            cell_downtilt_deg=np.full(n_c, p.mech_downtilt_deg),
            site_pos_m=np.column_stack([sites, np.full(n_s, p.h_bs_m)]),
            ue_in_car=att.in_car,
            ue_floor=att.floor,
            ue_d2d_in_m=att.d2d_in_m,
            ue_o2i_high_loss=att.o2i_high_loss,
            wrap_offsets_m=wrap,
            area_polygon_m=union_outline(_rotate(hex_vertices(_rotate(sites, -rot), p.isd_m), rot)),
        )

    # ------------------------------------------------------------------ drops / distribuição de UEs
    def _drop_per_cell(
        self, rng: np.random.Generator, origin: Array, az: Array, big_r: float, n_sec: int, rot: float = 0.0
    ) -> Array:
        p = self.params
        standard = n_sec == 3 and np.allclose(np.mod(az - 30.0 - rot, 60.0), 0.0) if az.size else True

        def draw(idx: Array) -> Array:
            if n_sec == 1:
                return _in_hexagon(rng, origin[idx], big_r, rot)
            if standard:
                return _rhombus(rng, origin[idx], az[idx], big_r)
            out = np.empty((idx.size, 2))
            todo = np.arange(idx.size)
            for _ in range(_MAX_REJECTION_ROUNDS):
                if todo.size == 0:
                    return out
                cand = _in_hexagon(rng, origin[idx[todo]], big_r, rot)
                ang = np.degrees(np.arctan2(*(cand - origin[idx[todo]]).T[::-1]))
                ok = np.abs(_wrap_deg(ang - az[idx[todo]])) <= 180.0 / n_sec
                out[todo[ok]] = cand[ok]
                todo = todo[~ok]
            raise RuntimeError("sector drop did not converge")

        xy = draw(np.arange(origin.shape[0]))
        for _ in range(_MAX_REJECTION_ROUNDS):
            bad = np.flatnonzero(np.hypot(*(xy - origin).T) < p.min_d2d_m)
            if bad.size == 0:
                return xy
            xy[bad] = draw(bad)
        raise RuntimeError("min_d2d rejection did not converge")

    def _drop_sector_hexagon(
        self, rng: np.random.Generator, site: Array, az: Array, r_sec: float, n_sec: int, rot: float = 0.0
    ) -> Array:
        """Uniform points in the sector-cell hexagon of each UE, with ``d2D(site) >= min_d2d``.

        The hexagon has circumradius ``r_sec = ISD/3``, is centred ``r_sec`` from the site along the boresight and
        has its vertices at ``az + 60°·k`` from the centre, so the site is one of its vertices and the 3 hexagons
        of a site tile the site's neighbourhood. The hexagons of *all* sites tile the plane only on the
        'cloverleaf' lattice, i.e. with ``site_rotation_deg = 30`` (ring-1 sites at 30/90/…/330° for boresights
        30/150/270°); with the default lattice (ring-1 sites at 0/60/…/300°) neighbouring sites' hexagons
        overlap and leave gaps. One sector: the site hexagon itself (radius ISD/√3).

        PT-BR: Pontos uniformes no hexágono da célula-setor de cada UE, com ``d2D(sítio) >= min_d2d``. O hexágono tem
        circunraio ``r_sec = ISD/3``, centro a ``r_sec`` do sítio na direção do apontamento e vértices em
        ``az + 60°·k`` a partir do centro, de modo que o sítio é um de seus vértices e os 3 hexágonos de um sítio
        ladrilham a vizinhança do sítio. Os hexágonos de *todos* os sítios apenas ladrilham o plano na rede
        'cloverleaf', i.e. com ``site_rotation_deg = 30`` (sítios do anel 1 em 30/90/…/330° para apontamentos
        30/150/270°); na rede padrão (sítios do anel 1 em 0/60/…/300°) os hexágonos de sítios vizinhos se
        sobrepõem e deixam lacunas. Um setor: o próprio hexágono do sítio (raio ISD/√3).
        """
        p = self.params
        if n_sec == 1:
            centre, r_hex, base = site, r_sec * SQRT3, np.full(site.shape[0], 30.0 + rot)
        else:
            a = np.radians(az)
            centre, r_hex, base = site + r_sec * np.column_stack([np.cos(a), np.sin(a)]), r_sec, az

        def draw(idx: Array) -> Array:
            k = rng.integers(0, 3, idx.size)
            return _rhombus(rng, centre[idx], base[idx] + 120.0 * k, r_hex)

        xy = draw(np.arange(site.shape[0]))
        for _ in range(_MAX_REJECTION_ROUNDS):
            bad = np.flatnonzero(np.hypot(*(xy - site).T) < p.min_d2d_m)
            if bad.size == 0:
                return xy
            xy[bad] = draw(bad)
        raise RuntimeError("min_d2d rejection did not converge")

    def _drop_uniform(
        self, rng: np.random.Generator, sites: Array, n: int, big_r: float, wrap: Array, rot: float = 0.0
    ) -> Array:
        p = self.params

        def draw(m: int) -> Array:
            return _in_hexagon(rng, sites[rng.integers(0, sites.shape[0], m)], big_r, rot)

        xy = draw(n)
        for _ in range(_MAX_REJECTION_ROUNDS):
            bad = np.flatnonzero(nearest_site_distance(xy, sites, wrap)[0] < p.min_d2d_m)
            if bad.size == 0:
                return xy
            xy[bad] = draw(bad.size)
        raise RuntimeError("min_d2d rejection did not converge")


# ----------------------------------------------------------------------------- presets
@register(
    "deployment",
    "uma",
    summary="TR 38.901 UMa: 19 sites x 3 sectors, ISD 500 m, h_BS 25 m, 80 % indoor, min d2D 35 m.",
    summary_pt=("TR 38.901 UMa: 19 sites x 3 setores, ISD 500 m, h_BS 25 m, 80 % indoor, d2D mínima de 35 m."),
    references=[_REF_LAYOUT, _REF_WRAP, _REF_O2I, _REF_H],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"n_rings": 1, "ue_per_cell": 2}],
)
class Uma(Hex38901):
    """UMa preset (TR 38.901 Tab. 7.2-1).

    PT-BR: Preset UMa (TR 38.901 Tab. 7.2-1).
    """

    class Params(_HexParams):
        pass

    params: Params


@register(
    "deployment",
    "umi",
    summary="TR 38.901 UMi-Street Canyon: 19 sites x 3 sectors, ISD 200 m, h_BS 10 m, 80 % indoor, min d2D 10 m.",
    summary_pt=(
        "TR 38.901 UMi-Street Canyon: 19 sites x 3 setores, ISD 200 m, h_BS 10 m, 80 % indoor, d2D mínima de 10 m."
    ),
    references=[_REF_LAYOUT, _REF_WRAP, _REF_O2I, _REF_H],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"n_rings": 1, "ue_per_cell": 2}],
)
class Umi(Hex38901):
    """UMi-Street Canyon preset (TR 38.901 Tab. 7.2-1).

    PT-BR: Preset UMi-Street Canyon (TR 38.901 Tab. 7.2-1).
    """

    class Params(_HexParams):
        isd_m: float = Field(
            200.0,
            ge=10,
            le=10000,
            description="Inter-site distance D.",
            json_schema_extra={"unit": "m", "description_pt": "Distância entre sites D."},
        )
        h_bs_m: float = Field(
            10.0,
            ge=1,
            le=150,
            description="BS antenna height.",
            json_schema_extra={"unit": "m", "description_pt": "Altura da antena da BS."},
        )
        min_d2d_m: float = Field(
            10.0,
            ge=0,
            description="Minimum BS-UE 2D distance.",
            json_schema_extra={"unit": "m", "description_pt": "Distância 2D mínima BS-UE."},
        )

    params: Params


class _RmaParams(_HexParams):
    isd_m: float = Field(
        1732.0,
        ge=10,
        le=10000,
        description="Inter-site distance D (1732 or 5000 m).",
        json_schema_extra={"unit": "m", "description_pt": "Distância entre sites D (1732 ou 5000 m)."},
    )
    h_bs_m: float = Field(
        35.0,
        ge=10,
        le=150,
        description="BS antenna height.",
        json_schema_extra={"unit": "m", "description_pt": "Altura da antena da BS."},
    )
    indoor_ratio: float = Field(
        0.5,
        ge=0,
        le=1,
        description="Fraction of indoor UEs (Tab. 7.2-3: 50 %).",
        json_schema_extra={"description_pt": "Fração de UEs indoor (Tabela 7.2-3: 50 %)."},
    )
    in_car_ratio: float = Field(
        0.5,
        ge=0,
        le=1,
        description="Fraction of in-car UEs (Tab. 7.2-3: 50 %).",
        json_schema_extra={"description_pt": "Fração de UEs em veículo (Tabela 7.2-3: 50 %)."},
    )
    o2i_high_loss_ratio: float = Field(
        0.0,
        ge=0,
        le=1,
        description="RMa: only the low-loss O2I model applies (TR 38.901 §7.4.3.1).",
        json_schema_extra={"description_pt": "RMa: aplica-se apenas o modelo O2I de baixa perda (TR 38.901 §7.4.3.1)."},
    )
    ue_height_model: Literal["fixed", "tr36873_floors"] = Field(
        "fixed", description="RMa: h_UT = 1.5 m.", json_schema_extra={"description_pt": "RMa: h_UT = 1.5 m."}
    )
    d2d_in_max_m: float = Field(
        10.0,
        ge=0,
        description="d2D-in upper bound (Tab. 7.4.3-2, RMa).",
        json_schema_extra={"unit": "m", "description_pt": "Limite superior de d2D-in (Tabela 7.4.3-2, RMa)."},
    )


@register(
    "deployment",
    "rma",
    summary="TR 38.901 RMa: 19 sites x 3 sectors, ISD 1732 m, h_BS 35 m, 50 % indoor / 50 % in car, h_UT 1.5 m.",
    summary_pt=(
        "TR 38.901 RMa: 19 sites x 3 setores, ISD 1732 m, h_BS 35 m, 50 % indoor / 50 % em veículo, h_UT 1.5 m."
    ),
    references=["3GPP TR 38.901 V17.0.0 §7.2, Table 7.2-3", _REF_WRAP, _REF_O2I],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"n_rings": 1, "ue_per_cell": 2}],
)
class Rma(Hex38901):
    """RMa preset (TR 38.901 Tab. 7.2-3).

    PT-BR: Preset RMa (TR 38.901 Tab. 7.2-3).
    """

    class Params(_RmaParams):
        pass

    params: Params


@register(
    "deployment",
    "imt2020_dense_urban",
    summary="ITU-R M.2412 Dense Urban-eMBB macro: UMa grid, ISD 200 m, 80 % indoor / 20 % in car, 20 % high-loss O2I.",
    summary_pt=(
        "ITU-R M.2412 Dense Urban-eMBB macro: grade UMa, ISD 200 m, 80 % indoor / 20 % em "
        "veículo, 20 % O2I de alta perda."
    ),
    references=["ITU-R Report M.2412-0 (10/2017) §8.4, Table 5b", _REF_LAYOUT, _REF_WRAP],
    status="experimental",
    author="VektorRAN contributors",
    examples=[{"n_rings": 1, "ue_per_cell": 2}],
)
class Imt2020DenseUrban(Hex38901):
    """IMT-2020 Dense Urban-eMBB preset (macro layer).

    PT-BR: Preset IMT-2020 Dense Urban-eMBB (camada macro).
    """

    class Params(_HexParams):
        isd_m: float = Field(
            200.0,
            ge=10,
            le=10000,
            description="Inter-site distance D.",
            json_schema_extra={"unit": "m", "description_pt": "Distância entre sites D."},
        )
        indoor_ratio: float = Field(
            0.8,
            ge=0,
            le=1,
            description="Fraction of indoor UEs (M.2412: 80 %).",
            json_schema_extra={"description_pt": "Fração de UEs indoor (M.2412: 80 %)."},
        )
        in_car_ratio: float = Field(
            0.2,
            ge=0,
            le=1,
            description="Fraction of in-car UEs (M.2412: 20 %).",
            json_schema_extra={"description_pt": "Fração de UEs em veículo (M.2412: 20 %)."},
        )
        o2i_high_loss_ratio: float = Field(
            0.2,
            ge=0,
            le=1,
            description="Fraction of indoor UEs in high-loss buildings (M.2412-0 Tab. 5b: 20 %).",
            json_schema_extra={
                "description_pt": "Fração de UEs indoor em edifícios de alta perda (M.2412-0 Tabela 5b: 20 %)."
            },
        )

    params: Params


@register(
    "deployment",
    "imt2020_rural",
    summary="ITU-R M.2412 Rural-eMBB: RMa grid, ISD 1732 m (6000 m config C), 50 % indoor / 50 % in car.",
    summary_pt=("ITU-R M.2412 Rural-eMBB: grade RMa, ISD 1732 m (6000 m na config. C), 50 % indoor / 50 % em veículo."),
    references=["ITU-R Report M.2412-0 (10/2017) §8.4, Table 5c", "3GPP TR 38.901 V17.0.0 Table 7.2-3"],
    status="experimental",
    author="VektorRAN contributors",
    examples=[{"n_rings": 1, "ue_per_cell": 2}],
)
class Imt2020Rural(Hex38901):
    """IMT-2020 Rural-eMBB preset.

    PT-BR: Preset IMT-2020 Rural-eMBB.
    """

    class Params(_RmaParams):
        pass

    params: Params


# ----------------------------------------------------------------------------- InH
INH_X_M = (-60.0, 60.0)
INH_Y_M = (-25.0, 25.0)
INH_SITE_X_M = (-50.0, -30.0, -10.0, 10.0, 30.0, 50.0)
INH_SITE_Y_M = (-10.0, 10.0)


@register(
    "deployment",
    "inh_office",
    summary="TR 38.901 InH-Office: 120x50 m room, 12 sites (ISD 20 m, 3 m high), UEs uniform at 1 m.",
    summary_pt=("TR 38.901 InH-Office: sala de 120x50 m, 12 sites (ISD 20 m, 3 m de altura), UEs uniformes a 1 m."),
    description=(
        "Sites on the 6x2 grid of eq. (D-8); UEs uniform in the room (default) or per sector (Voronoi "
        "rectangle of the site cut into angular sectors). UEs are not O2I (indoor=False), no wrap-around."
    ),
    references=["3GPP TR 38.901 V17.0.0 §7.2, Table 7.2-2 and Fig. 7.2-1", _REF_WRAP],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"ue_per_cell": 1}, {"n_sectors": 1, "ue_drop": "per_cell", "ue_per_cell": 2}],
)
class InhOffice(Component):
    """InH-Office layout (open or mixed office use the same geometry).

    PT-BR: Layout InH-Office (escritório aberto ou misto usam a mesma geometria).
    """

    class Params(UeAttributeParams):
        n_sectors: Literal[1, 3] = Field(
            3,
            description="Sectors per site (Tab. 7.8-1 calibration uses 3).",
            json_schema_extra={"description_pt": "Setores por site (a calibração da Tabela 7.8-1 usa 3)."},
        )
        sector_azimuths_deg: list[float] | None = Field(
            None,
            description="Boresights; default [30,150,270] or [0].",
            json_schema_extra={
                "unit": "deg",
                "description_pt": "Apontamentos (boresights); padrão [30,150,270] ou [0].",
            },
        )
        h_bs_m: float = Field(
            3.0,
            gt=0,
            le=3.0,
            description="BS height (ceiling).",
            json_schema_extra={"unit": "m", "description_pt": "Altura da BS (teto)."},
        )
        mech_downtilt_deg: float = Field(
            0.0,
            ge=0,
            le=90,
            description="Mechanical downtilt β.",
            json_schema_extra={"unit": "deg", "description_pt": "Inclinação mecânica (downtilt) β."},
        )
        ue_per_cell: int = Field(
            10,
            ge=0,
            le=100000,
            description="UEs per cell.",
            json_schema_extra={"unit": "UE", "description_pt": "UEs por célula."},
        )
        ue_drop: Literal["per_cell", "uniform_area"] = Field(
            "uniform_area",
            description="UE drop mode.",
            json_schema_extra={"description_pt": "Modo de sorteio dos UEs."},
        )
        min_d2d_m: float = Field(
            0.0,
            ge=0,
            le=5.0,
            description="Minimum BS-UE 2D distance.",
            json_schema_extra={"unit": "m", "description_pt": "Distância 2D mínima BS-UE."},
        )
        indoor_ratio: float = Field(
            0.0,
            ge=0,
            le=1,
            description="O2I indoor flag (0: InH UEs are not O2I).",
            json_schema_extra={"description_pt": "Indicador indoor de O2I (0: UEs InH não são O2I)."},
        )
        ue_height_model: Literal["fixed", "tr36873_floors"] = Field(
            "fixed", description="UE height model.", json_schema_extra={"description_pt": "Modelo de altura do UE."}
        )
        h_ut_m: float = Field(
            1.0,
            gt=0,
            le=3.0,
            description="UE height (Tab. 7.2-2: 1 m).",
            json_schema_extra={"unit": "m", "description_pt": "Altura do UE (Tabela 7.2-2: 1 m)."},
        )
        d2d_in_max_m: float = Field(
            0.0,
            ge=0,
            description="Unused for InH.",
            json_schema_extra={"unit": "m", "description_pt": "Não utilizado em InH."},
        )

    params: Params

    def place(self, rng: np.random.Generator) -> Layout:
        p = self.params
        sx, sy = np.meshgrid(np.asarray(INH_SITE_X_M), np.asarray(INH_SITE_Y_M))
        sites = np.column_stack([sx.ravel(), sy.ravel()])
        n_s, n_sec = sites.shape[0], p.n_sectors
        az = np.asarray(p.sector_azimuths_deg or _default_azimuths(n_sec), dtype=float)
        cell_xy = np.repeat(sites, n_sec, axis=0)
        n_c = cell_xy.shape[0]
        cell_az = np.tile(az, n_s)
        room = rectangle_polygon(INH_X_M[0], INH_X_M[1], INH_Y_M[0], INH_Y_M[1])
        n_u = n_c * p.ue_per_cell
        if p.ue_drop == "uniform_area":
            hint = None
            ue_xy = self._reject(
                rng, lambda m: rng.uniform((INH_X_M[0], INH_Y_M[0]), (INH_X_M[1], INH_Y_M[1]), (m, 2)), n_u, sites
            )
        else:
            hint = np.repeat(np.arange(n_c, dtype=np.int32), p.ue_per_cell)
            ue_xy = self._drop_per_cell(rng, cell_xy[hint], cell_az[hint], n_sec, sites)
        d_near, _ = nearest_site_distance(ue_xy, sites)
        att = draw_ue_attributes(rng, n_u, p, d_near)
        return Layout(
            cell_pos_m=np.column_stack([cell_xy, np.full(n_c, p.h_bs_m)]),
            cell_azimuth_deg=cell_az,
            cell_site=np.repeat(np.arange(n_s, dtype=np.int32), n_sec),
            ue_pos_m=np.column_stack([ue_xy, att.height_m]),
            ue_indoor=att.indoor,
            ue_cell_hint=hint,
            cell_downtilt_deg=np.full(n_c, p.mech_downtilt_deg),
            site_pos_m=np.column_stack([sites, np.full(n_s, p.h_bs_m)]),
            ue_in_car=att.in_car,
            ue_floor=att.floor,
            ue_d2d_in_m=att.d2d_in_m,
            ue_o2i_high_loss=att.o2i_high_loss,
            wrap_offsets_m=np.zeros((1, 2)),
            area_polygon_m=room,
        )

    def _reject(self, rng: np.random.Generator, draw, n: int, sites: Array) -> Array:
        xy = draw(n)
        for _ in range(_MAX_REJECTION_ROUNDS):
            bad = np.flatnonzero(nearest_site_distance(xy, sites)[0] < self.params.min_d2d_m)
            if bad.size == 0:
                return xy
            xy[bad] = draw(bad.size)
        raise RuntimeError("min_d2d rejection did not converge")

    def _drop_per_cell(self, rng: np.random.Generator, origin: Array, az: Array, n_sec: int, sites: Array) -> Array:
        """Uniform in the site's Voronoi rectangle (20 m wide), restricted to the sector wedge.

        PT-BR: Uniforme no retângulo de Voronoi do sítio (20 m de largura), restrito à cunha do setor.
        """
        p = self.params
        x_lo = origin[:, 0] - 10.0
        y_lo = np.where(origin[:, 1] > 0, 0.0, INH_Y_M[0])
        out = np.empty_like(origin)
        todo = np.arange(origin.shape[0])
        for _ in range(_MAX_REJECTION_ROUNDS):
            if todo.size == 0:
                return out
            cand = np.column_stack(
                [x_lo[todo] + 20.0 * rng.random(todo.size), y_lo[todo] + 25.0 * rng.random(todo.size)]
            )
            rel = cand - origin[todo]
            ok = np.hypot(*rel.T) >= p.min_d2d_m
            if n_sec > 1:
                ang = np.degrees(np.arctan2(rel[:, 1], rel[:, 0]))
                ok &= np.abs(_wrap_deg(ang - az[todo])) <= 180.0 / n_sec
            out[todo[ok]] = cand[ok]
            todo = todo[~ok]
        raise RuntimeError("InH per-cell drop did not converge")


__all__ = [
    "Hex38901",
    "Imt2020DenseUrban",
    "Imt2020Rural",
    "InhOffice",
    "Rma",
    "Uma",
    "Umi",
]
