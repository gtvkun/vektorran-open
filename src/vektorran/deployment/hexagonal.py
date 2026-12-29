"""Simple hexagonal macro layout (reference/minimal component).

Sites on a hexagonal grid (TR 38.901 §7.2, Table 7.2-1 uses ISD 500 m / 200 m and
3 sectors with boresights 30°, 150°, 270°). No wrap-around; UEs dropped uniformly
(by area) in each sector's 120° wedge of a disc of radius ISD/√3, at least
``min_distance_m`` from the site.

PT-BR: Layout macro hexagonal simples (componente de referência/mínimo).

Sítios em grade hexagonal (TR 38.901 §7.2; a Tabela 7.2-1 usa ISD de 500 m / 200 m e 3 setores com
apontamentos de 30°, 150°, 270°). Sem wrap-around; UEs distribuídos uniformemente (por área) na cunha de 120°
de cada setor de um disco de raio ISD/√3, a pelo menos ``min_distance_m`` do sítio.
"""

from __future__ import annotations

import numpy as np
from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import Layout
from vektorran.core.registry import register


def hex_site_positions(n_rings: int, isd_m: float) -> np.ndarray:
    """[S,2] site coordinates: centre + ``n_rings`` hexagonal rings (axial coordinates).

    PT-BR: [S,2] coordenadas dos sítios: centro + ``n_rings`` anéis hexagonais (coordenadas axiais).
    """
    pts = []
    for q in range(-n_rings, n_rings + 1):
        for r in range(max(-n_rings, -q - n_rings), min(n_rings, -q + n_rings) + 1):
            x = isd_m * (q + r / 2.0)
            y = isd_m * (np.sqrt(3.0) / 2.0) * r
            pts.append((x, y))
    arr = np.asarray(pts, dtype=float)
    # order: centre first, then by ring, then by angle (stable, human friendly)
    # PT: ordem: centro primeiro, depois por anel, depois por ângulo (estável, legível)
    ring = np.round(np.hypot(arr[:, 0], arr[:, 1]) / isd_m, 6)
    ang = np.mod(np.arctan2(arr[:, 1], arr[:, 0]), 2 * np.pi)
    return arr[np.lexsort((ang, ring))]


@register(
    "deployment",
    "hex_simple",
    summary="Hexagonal grid, N rings, 3 sectors/site, uniform UE drop per sector (no wrap-around).",
    summary_pt=("Grade hexagonal, N anéis, 3 setores/site, sorteio uniforme de UEs por setor (sem wrap-around)."),
    references=["3GPP TR 38.901 V17.0.0 §7.2, Table 7.2-1 (layout, sector boresights)"],
    status="experimental",
    author="VektorRAN contributors",
    examples=[{"n_rings": 0, "ue_per_cell": 3}],
)
class HexSimple(Component):
    """Hexagonal grid with 3-sector sites and uniform UE drop.

    PT-BR: Grade hexagonal com sítios de 3 setores e distribuição uniforme de UEs.
    """

    class Params(ParamsModel):
        n_rings: int = Field(
            1,
            ge=0,
            le=6,
            description="Rings around the centre site (1 -> 7 sites).",
            json_schema_extra={"description_pt": "Anéis em torno do site central (1 -> 7 sites)."},
        )
        isd_m: float = Field(
            500.0,
            gt=0,
            description="Inter-site distance.",
            json_schema_extra={"unit": "m", "description_pt": "Distância entre sites."},
        )
        sectors_per_site: int = Field(
            3, ge=1, le=6, description="Sectors per site.", json_schema_extra={"description_pt": "Setores por site."}
        )
        first_azimuth_deg: float = Field(
            30.0,
            description="Boresight of sector 0.",
            json_schema_extra={"unit": "deg", "description_pt": "Apontamento (boresight) do setor 0."},
        )
        bs_height_m: float = Field(
            25.0,
            gt=0,
            description="BS antenna height.",
            json_schema_extra={"unit": "m", "description_pt": "Altura da antena da BS."},
        )
        ue_per_cell: int = Field(
            10,
            ge=0,
            description="UEs dropped per sector.",
            json_schema_extra={"description_pt": "UEs sorteados por setor."},
        )
        ue_height_m: float = Field(
            1.5, gt=0, description="UE height.", json_schema_extra={"unit": "m", "description_pt": "Altura do UE."}
        )
        min_distance_m: float = Field(
            35.0,
            ge=0,
            description="Minimum 2D BS-UE distance.",
            json_schema_extra={"unit": "m", "description_pt": "Distância 2D mínima BS-UE."},
        )

    params: Params

    def place(self, rng: np.random.Generator) -> Layout:
        p = self.params
        sites = hex_site_positions(p.n_rings, p.isd_m)
        n_sites, n_sec = sites.shape[0], p.sectors_per_site
        az = (p.first_azimuth_deg + 360.0 / n_sec * np.arange(n_sec)) % 360.0
        cell_xy = np.repeat(sites, n_sec, axis=0)
        cell_pos = np.column_stack([cell_xy, np.full(cell_xy.shape[0], p.bs_height_m)])
        cell_az = np.tile(az, n_sites)
        cell_site = np.repeat(np.arange(n_sites), n_sec)

        n_cells = cell_pos.shape[0]
        hint = np.repeat(np.arange(n_cells), p.ue_per_cell)
        n_ues = hint.shape[0]
        r_max = p.isd_m / np.sqrt(3.0)
        r_min = min(p.min_distance_m, 0.99 * r_max)
        r = np.sqrt(rng.uniform(r_min**2, r_max**2, n_ues))
        half = 180.0 / n_sec
        phi = np.radians(cell_az[hint] + rng.uniform(-half, half, n_ues))
        ue_xy = cell_xy[hint] + np.column_stack([r * np.cos(phi), r * np.sin(phi)])
        ue_pos = np.column_stack([ue_xy, np.full(n_ues, p.ue_height_m)])
        return Layout(
            cell_pos_m=cell_pos,
            cell_azimuth_deg=cell_az,
            cell_site=cell_site,
            ue_pos_m=ue_pos,
            ue_indoor=np.zeros(n_ues, dtype=bool),
            ue_cell_hint=hint,
        )
