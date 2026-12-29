"""Poisson point process (PPP) of sites in a rectangle (``deployment.md`` §4.8).

``S ~ Poisson(λ·A)`` sites (re-drawn while S = 0), uniform i.i.d. positions; sector bearings
``θ0 + {0, 120°, 240°}`` with ``θ0 ~ U(0, 360°)`` per site (or fixed 30/150/270°). Optional
toroidal wrap-around with the 9 offsets ``(i·Lx, j·Ly)``, i, j ∈ {−1, 0, 1}. UEs are uniform in
the rectangle: ``C·ue_per_cell`` of them, or ``Poisson(λ_UE·A)`` if ``ue_density_per_km2`` is set.
Reference: M. Haenggi, *Stochastic Geometry for Wireless Networks*, CUP 2012, ch. 2.

PT-BR: Processo pontual de Poisson (PPP) de sítios em um retângulo (``deployment.md`` §4.8).

``S ~ Poisson(λ·A)`` sítios (sorteado de novo enquanto S = 0), posições uniformes i.i.d.; orientações de setor
``θ0 + {0, 120°, 240°}`` com ``θ0 ~ U(0, 360°)`` por sítio (ou fixas em 30/150/270°). Wrap-around toroidal
opcional com os 9 deslocamentos ``(i·Lx, j·Ly)``, i, j ∈ {−1, 0, 1}. UEs uniformes no retângulo:
``C·ue_per_cell`` deles, ou ``Poisson(λ_UE·A)`` se ``ue_density_per_km2`` estiver definido.
Referência: M. Haenggi, *Stochastic Geometry for Wireless Networks*, CUP 2012, cap. 2.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field

from vektorran.core.component import Component
from vektorran.core.interfaces import Layout
from vektorran.core.registry import register
from vektorran.deployment.geometry import nearest_site_distance, rectangle_polygon
from vektorran.deployment.ue_attributes import UeAttributeParams, draw_ue_attributes

_MAX_ROUNDS = 10_000


def torus_offsets(lx: float, ly: float) -> np.ndarray:
    """[9,2] offsets of a rectangular torus, row 0 = (0, 0).

    PT-BR: [9,2] deslocamentos de um toro retangular, linha 0 = (0, 0).
    """
    ij = [(0, 0)] + [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)]
    return np.array([(i * lx, j * ly) for i, j in ij], dtype=float)


@register(
    "deployment",
    "ppp",
    summary="Poisson point process of 1- or 3-sector sites in a rectangle, uniform UEs, optional torus wrap.",
    summary_pt=(
        "Processo pontual de Poisson de sites com 1 ou 3 setores em um retângulo, UEs "
        "uniformes, wrap toroidal opcional."
    ),
    references=[
        "M. Haenggi, Stochastic Geometry for Wireless Networks, Cambridge Univ. Press, 2012, ch. 2 (PPP)",
        "3GPP TR 38.901 V17.0.0 Table 7.8-1 (sector bearings 30/150/270°)",
    ],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"site_density_per_km2": 2.0, "ue_per_cell": 2, "wrap_around": True}],
)
class Ppp(Component):
    """PPP site layout.

    PT-BR: Layout de sítios PPP.
    """

    class Params(UeAttributeParams):
        site_density_per_km2: float = Field(
            5.0,
            gt=0,
            le=1e5,
            description="Site density λ.",
            json_schema_extra={"unit": "sites/km^2", "description_pt": "Densidade de sites λ."},
        )
        area_x_m: float = Field(
            2000.0,
            gt=0,
            description="Rectangle width Lx.",
            json_schema_extra={"unit": "m", "description_pt": "Largura Lx do retângulo."},
        )
        area_y_m: float = Field(
            2000.0,
            gt=0,
            description="Rectangle height Ly.",
            json_schema_extra={"unit": "m", "description_pt": "Altura Ly do retângulo."},
        )
        n_sectors: Literal[1, 3] = Field(
            3, description="Sectors per site.", json_schema_extra={"description_pt": "Setores por site."}
        )
        random_orientation: bool = Field(
            True,
            description="θ0 ~ U(0,360°) per site; else 30/150/270°.",
            json_schema_extra={"description_pt": "θ0 ~ U(0,360°) por site; caso contrário, 30/150/270°."},
        )
        h_bs_m: float = Field(
            25.0,
            ge=1,
            le=150,
            description="BS antenna height.",
            json_schema_extra={"unit": "m", "description_pt": "Altura da antena da BS."},
        )
        mech_downtilt_deg: float = Field(
            0.0,
            ge=0,
            le=30,
            description="Mechanical downtilt β.",
            json_schema_extra={"unit": "deg", "description_pt": "Inclinação mecânica (downtilt) β."},
        )
        ue_per_cell: int = Field(
            10,
            ge=0,
            le=100000,
            description="UEs per cell (if no UE density).",
            json_schema_extra={"unit": "UE", "description_pt": "UEs por célula (se não houver densidade de UEs)."},
        )
        ue_density_per_km2: float | None = Field(
            None,
            gt=0,
            description="If set: UEs are a PPP of this density.",
            json_schema_extra={
                "unit": "UE/km^2",
                "description_pt": "Se definida: os UEs formam um PPP com esta densidade.",
            },
        )
        min_d2d_m: float = Field(
            0.0,
            ge=0,
            description="Minimum BS-UE 2D distance.",
            json_schema_extra={"unit": "m", "description_pt": "Distância 2D mínima BS-UE."},
        )
        wrap_around: bool = Field(
            False,
            description="Toroidal wrap-around (9 offsets).",
            json_schema_extra={"description_pt": "Wrap-around toroidal (9 deslocamentos)."},
        )

    params: Params

    def place(self, rng: np.random.Generator) -> Layout:
        p = self.params
        lx, ly = p.area_x_m, p.area_y_m
        mean_sites = p.site_density_per_km2 * lx * ly / 1e6
        n_s, self.n_empty_redraws = 0, 0  # empty draws are re-drawn and counted (§4.8)
        # PT: sorteios vazios são refeitos e contados (§4.8)
        while n_s < 1:
            n_s = int(rng.poisson(mean_sites))
            if n_s < 1:
                self.n_empty_redraws += 1
                if self.n_empty_redraws > _MAX_ROUNDS:
                    raise RuntimeError("PPP produced no site")
        lo, hi = np.array([-lx / 2, -ly / 2]), np.array([lx / 2, ly / 2])
        sites = rng.uniform(lo, hi, (n_s, 2))
        n_sec = p.n_sectors
        base = rng.uniform(0.0, 360.0, n_s) if p.random_orientation else np.full(n_s, 30.0 if n_sec == 3 else 0.0)
        cell_az = ((base[:, None] + (120.0 * np.arange(n_sec))[None, :]) % 360.0).ravel()
        cell_xy = np.repeat(sites, n_sec, axis=0)
        n_c = cell_xy.shape[0]
        wrap = torus_offsets(lx, ly) if p.wrap_around else np.zeros((1, 2))

        n_u = int(rng.poisson(p.ue_density_per_km2 * lx * ly / 1e6)) if p.ue_density_per_km2 else n_c * p.ue_per_cell
        ue_xy = rng.uniform(lo, hi, (n_u, 2))
        for _ in range(_MAX_ROUNDS):
            bad: np.ndarray | list[int] = (
                np.flatnonzero(nearest_site_distance(ue_xy, sites, wrap)[0] < p.min_d2d_m) if n_u else []
            )
            if len(bad) == 0:
                break
            ue_xy[bad] = rng.uniform(lo, hi, (len(bad), 2))
        d_near = nearest_site_distance(ue_xy, sites, wrap)[0] if n_u else np.zeros(0)
        att = draw_ue_attributes(rng, n_u, p, d_near)
        return Layout(
            cell_pos_m=np.column_stack([cell_xy, np.full(n_c, p.h_bs_m)]),
            cell_azimuth_deg=cell_az,
            cell_site=np.repeat(np.arange(n_s, dtype=np.int32), n_sec),
            ue_pos_m=np.column_stack([ue_xy, att.height_m]),
            ue_indoor=att.indoor,
            cell_downtilt_deg=np.full(n_c, p.mech_downtilt_deg),
            site_pos_m=np.column_stack([sites, np.full(n_s, p.h_bs_m)]),
            ue_in_car=att.in_car,
            ue_floor=att.floor,
            ue_d2d_in_m=att.d2d_in_m,
            ue_o2i_high_loss=att.o2i_high_loss,
            wrap_offsets_m=wrap,
            area_polygon_m=rectangle_polygon(lo[0], hi[0], lo[1], hi[1]),
        )
