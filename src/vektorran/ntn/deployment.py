"""Satellite beam layout: one LEO/GEO satellite, a hexagonal grid of beams, UEs dropped per beam.

TR 38.821 V16.2.0 §6.1.1.1: satellite parameter sets (Tables 6.1.1.1-1/-2), beam layout as a
hexagonal grid in the UV plane of the satellite antenna (beam spacing of Table 6.1.1.1-6), the
satellite seen at elevation ``elevation_deg`` from the reference point (centre of the central
beam; 90° = nadir, the calibration case), UEs dropped uniformly in each beam footprint.

* ``grid = "uv"`` (default): beam centres on a hexagonal grid of spacing ``Δuv`` in the (u, v)
  direction-cosine plane of an antenna frame whose boresight points at the reference point; each
  beam footprint is the ground image of its hexagonal Voronoi cell in that plane (footprints stretch
  at low elevation, as on a real satellite).
* ``grid = "ground"``: beam centres on a hexagonal grid on the ground with spacing
  ``beam_diameter·√3/2`` (each 3 dB footprint circumscribes its hexagon).

Each beam is a cell at the satellite position ``(0, 0, h_sat)``; ``cell_azimuth_deg`` and
``cell_downtilt_deg`` encode the beam boresight (towards the footprint centre), all beams share
``cell_site = 0`` (one satellite: shared LOS state and shadowing). The conducted power per beam is
``EIRP density + 10 log10(bandwidth) − G_max`` (``bandwidth_mhz`` must match ``carrier``). UEs are
dropped uniformly on the ground inside each footprint (rejection sampling in the grid plane), in
the beams of the first ``ue_tiers`` tiers (``None`` = every beam). Earth-fixed beams are this
snapshot; Earth-moving beams add ``mobility/ntn_earth_moving``.

PT-BR: Layout de feixes de satélite: um satélite LEO/GEO, uma grade hexagonal de feixes, UEs distribuídos por
feixe.

TR 38.821 V16.2.0 §6.1.1.1: conjuntos de parâmetros de satélite (Tabelas 6.1.1.1-1/-2), layout de feixes como
grade hexagonal no plano UV da antena do satélite (espaçamento da Tabela 6.1.1.1-6), satélite visto na
elevação ``elevation_deg`` a partir do ponto de referência (centro do feixe central; 90° = nadir, o caso de
calibração), UEs distribuídos uniformemente na pegada de cada feixe.

* ``grid = "uv"`` (padrão): centros dos feixes numa grade hexagonal de espaçamento ``Δuv`` no plano (u, v) de
  cossenos diretores de um referencial de antena cujo apontamento mira o ponto de referência; a pegada de cada
  feixe é a imagem no solo da sua célula de Voronoi hexagonal nesse plano (as pegadas se alongam em baixa
  elevação, como num satélite real).
* ``grid = "ground"``: centros dos feixes numa grade hexagonal no solo com espaçamento ``beam_diameter·√3/2``
  (cada pegada de 3 dB circunscreve o seu hexágono).

Cada feixe é uma célula na posição do satélite ``(0, 0, h_sat)``; ``cell_azimuth_deg`` e ``cell_downtilt_deg``
codificam o apontamento do feixe (para o centro da pegada), todos os feixes compartilham ``cell_site = 0`` (um
satélite: estado LOS e sombreamento compartilhados). A potência conduzida por feixe é
``densidade de EIRP + 10 log10(banda) − G_max`` (``bandwidth_mhz`` deve corresponder a ``carrier``). Os UEs são
distribuídos uniformemente no solo dentro de cada pegada (amostragem por rejeição no plano da grade), nos
feixes dos primeiros ``ue_tiers`` anéis (``None`` = todo feixe). Feixes fixos na Terra são este instantâneo;
feixes que se movem com o satélite acrescentam ``mobility/ntn_earth_moving``.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import Layout
from vektorran.core.registry import register
from vektorran.deployment.hexagonal import hex_site_positions
from vektorran.ntn import geometry as geo
from vektorran.ntn.presets import ALTITUDE_KM, SatellitePreset, satellite_preset

#: Unit normals of the six sides of a hexagonal Voronoi cell of :func:`hex_site_positions`.
# PT: Normais unitárias dos seis lados de uma célula de Voronoi hexagonal de :func:`hex_site_positions`.
_HEX_NORMALS = np.array([[math.cos(a), math.sin(a)] for a in np.radians(np.arange(0.0, 360.0, 60.0))])


def in_hexagon(p: np.ndarray, center: np.ndarray, spacing: float) -> np.ndarray:
    """[N] bool: points ``p [N,2]`` inside the Voronoi hexagon of ``center`` in a grid of ``spacing``.

    PT-BR: [N] bool: pontos ``p [N,2]`` dentro do hexágono de Voronoi de ``center`` numa grade de ``spacing``.
    """
    proj = (np.asarray(p, dtype=float) - center) @ _HEX_NORMALS.T
    return np.all(np.abs(proj) <= spacing / 2.0 + 1e-12, axis=1)


def n_beams(n_tiers: int) -> int:
    """Beams of a grid with ``n_tiers`` tiers around the central beam (1 + 3t(t+1): 1, 7, 19, 37, 61, 91, 127).

    PT-BR: Feixes de uma grade com ``n_tiers`` anéis em torno do feixe central (1 + 3t(t+1)).
    """
    return 1 + 3 * n_tiers * (n_tiers + 1)


def beam_colors(n_tiers: int, reuse: int) -> np.ndarray:
    """[B] frequency-reuse colour of each beam (order of :func:`hex_site_positions`); reuse 1, 3 or 4.

    Reuse 3: ``(q − r) mod 3`` in axial coordinates; reuse 4: ``(q mod 2) + 2 (r mod 2)``; adjacent beams
    never share a colour.

    PT-BR: [B] cor de reúso de frequência de cada feixe (ordem de :func:`hex_site_positions`); reúso 1, 3 ou 4.
    Reúso 3: ``(q − r) mod 3`` em coordenadas axiais; reúso 4: ``(q mod 2) + 2 (r mod 2)``; feixes adjacentes nunca
    compartilham uma cor.
    """
    xy = hex_site_positions(n_tiers, 1.0)
    r = np.rint(xy[:, 1] / (math.sqrt(3.0) / 2.0)).astype(np.int64)
    q = np.rint(xy[:, 0] - r / 2.0).astype(np.int64)
    if reuse == 1:
        return np.zeros(xy.shape[0], dtype=np.int64)
    if reuse == 3:
        return np.mod(q - r, 3)
    if reuse == 4:
        return np.mod(q, 2) + 2 * np.mod(r, 2)
    raise ValueError("reuse must be 1, 3 or 4")


@register(
    "deployment",
    "ntn_beams",
    summary="One LEO-600/LEO-1200/GEO satellite with a hexagonal beam grid (UV plane or ground) and UEs dropped "
    "uniformly per beam footprint (TR 38.821 §6.1.1.1).",
    summary_pt=(
        "Um satélite LEO-600/LEO-1200/GEO com grade hexagonal de feixes (plano UV ou "
        "solo) e UEs sorteados uniformemente por pegada de feixe (TR 38.821 §6.1.1.1)."
    ),
    description=__doc__ or "",
    references=[
        "3GPP TR 38.821 V16.2.0 §6.1.1.1, Tables 6.1.1.1-1/-2 (satellite parameters), 6.1.1.1-3 (UE), "
        "6.1.1.1-6 (UV beam spacing)",
        "3GPP TR 38.811 V15.4.0 §4.2 (NTN geometry), §6.4.1 (satellite antenna)",
    ],
    status="tested",
    author="VektorRAN contributors",
    examples=[
        {"n_tiers": 1, "ue_per_beam": 2},
        {"orbit": "leo1200", "elevation_deg": 45.0, "n_tiers": 1, "ue_per_beam": 2},
        {"orbit": "geo", "elevation_deg": 40.0, "grid": "ground", "n_tiers": 1, "ue_per_beam": 2},
        {"param_set": "set2", "n_tiers": 2, "ue_tiers": 1, "ue_per_beam": 1},
    ],
)
class NtnBeams(Component):
    """Satellite beams as cells (see module docstring).

    PT-BR: Feixes de satélite como células (ver a docstring do módulo).
    """

    class Params(ParamsModel):
        orbit: Literal["leo600", "leo1200", "geo"] = Field(
            "leo600",
            description="Orbit (altitude) preset.",
            json_schema_extra={"description_pt": "Predefinição de órbita (preset) (altitude)."},
        )
        param_set: Literal["set1", "set2"] = Field(
            "set1",
            description="TR 38.821 satellite parameter set.",
            json_schema_extra={"description_pt": "Conjunto de parâmetros de satélite do TR 38.821."},
        )
        band: Literal["s", "ka"] = Field(
            "s",
            description="Band of the satellite preset (S 2 GHz, Ka 20 GHz).",
            json_schema_extra={"description_pt": "Banda da predefinição de satélite (S 2 GHz, Ka 20 GHz)."},
        )
        altitude_km: float | None = Field(
            None,
            gt=0,
            description="Override of the orbit altitude.",
            json_schema_extra={"unit": "km", "description_pt": "Substitui a altitude da órbita."},
        )
        elevation_deg: float = Field(
            90.0, ge=10.0, le=90.0, description="Satellite elevation at the reference point (90 = nadir).",
            json_schema_extra={
                "unit": "deg",
                "description_pt": "Elevação do satélite no ponto de referência (90 = nadir).",
            },
        )  # fmt: skip
        grid: Literal["uv", "ground"] = Field(
            "uv",
            description="Plane of the hexagonal beam grid.",
            json_schema_extra={"description_pt": "Plano da grade hexagonal de feixes."},
        )
        beam_spacing_uv: float | None = Field(
            None,
            gt=0,
            lt=1,
            description="UV spacing of adjacent beams (None: Table 6.1.1.1-6 / sin(HPBW)·√3/2).",
            json_schema_extra={
                "description_pt": "Espaçamento UV entre feixes adjacentes (None: Tabela 6.1.1.1-6 / sin(HPBW)·√3/2)."
            },
        )
        beam_spacing_km: float | None = Field(
            None, gt=0, description="Ground spacing (grid=ground; None: diameter·√3/2).",
            json_schema_extra={
                "unit": "km",
                "description_pt": "Espaçamento no solo (grid=ground; None: diâmetro·√3/2).",
            },
        )  # fmt: skip
        n_tiers: int = Field(
            2,
            ge=0,
            le=8,
            description="Tiers of beams around the central beam (2 -> 19 beams).",
            json_schema_extra={"description_pt": "Camadas de feixes em torno do feixe central (2 -> 19 feixes)."},
        )
        ue_tiers: int | None = Field(
            None,
            ge=0,
            description="Tiers whose beams get UEs (None: every beam).",
            json_schema_extra={"description_pt": "Camadas cujos feixes recebem UEs (None: todos os feixes)."},
        )
        ue_per_beam: int = Field(
            10,
            ge=0,
            description="UEs dropped per beam with UEs.",
            json_schema_extra={"description_pt": "UEs sorteados por feixe com UEs."},
        )
        ue_height_m: float = Field(
            1.5, gt=0, description="UE height.", json_schema_extra={"unit": "m", "description_pt": "Altura do UE."}
        )
        bandwidth_mhz: float = Field(
            30.0, gt=0, description="Channel bandwidth of the EIRP → power conversion (= carrier.bandwidth_mhz).",
            json_schema_extra={
                "unit": "MHz",
                "description_pt": "Largura de banda do canal na conversão EIRP → potência (= carrier.bandwidth_mhz).",
            },
        )  # fmt: skip
        eirp_dbw_per_mhz: float | None = Field(
            None,
            description="Override of the EIRP density.",
            json_schema_extra={"unit": "dBW/MHz", "description_pt": "Substitui a densidade de EIRP."},
        )
        g_max_dbi: float | None = Field(
            None,
            description="Override of the maximum antenna gain (EIRP → power).",
            json_schema_extra={
                "unit": "dBi",
                "description_pt": "Substitui o ganho máximo da antena (EIRP → potência).",
            },
        )
        tx_power_dbm: float | None = Field(
            None, description="Conducted power per beam (overrides the EIRP conversion).",
            json_schema_extra={
                "unit": "dBm",
                "description_pt": "Potência conduzida por feixe (substitui a conversão de EIRP).",
            },
        )  # fmt: skip

    params: Params

    # ------------------------------------------------------------------ preset / preset
    def preset(self) -> SatellitePreset:
        p = self.params
        try:
            return satellite_preset(p.orbit, p.param_set, p.band)
        except KeyError:
            if p.eirp_dbw_per_mhz is None or p.g_max_dbi is None:
                raise
            alt = ALTITUDE_KM[p.orbit]
            return SatellitePreset(p.orbit, p.param_set, p.band, alt, p.eirp_dbw_per_mhz, p.g_max_dbi, 0.0, 0.0, 0.0)

    @property
    def altitude_m(self) -> float:
        p = self.params
        return 1e3 * (p.altitude_km if p.altitude_km is not None else ALTITUDE_KM[p.orbit])

    def reference_point(self) -> np.ndarray:
        """Plane coordinates [2] of the reference point (centre of the central beam).

        PT-BR: Coordenadas no plano [2] do ponto de referência (centro do feixe central).
        """
        return np.array([geo.ground_distance_from_elevation(self.params.elevation_deg, self.altitude_m), 0.0])

    def beam_centers(self) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        """``(centers_grid [B,2], centers_ground [B,2], spacing, frame)`` of the beam grid.

        PT-BR: ``(centers_grid [B,2], centers_ground [B,2], spacing, frame)`` da grade de feixes.
        """
        p = self.params
        pre = self.preset()
        h = self.altitude_m
        ref = self.reference_point()
        frame = geo.antenna_frame(h, ref, p.ue_height_m)
        if p.grid == "uv":
            sp = p.beam_spacing_uv if p.beam_spacing_uv is not None else pre.beam_spacing_uv
            grid = hex_site_positions(p.n_tiers, sp)
            ground = geo.uv_to_plane(grid, h, frame, p.ue_height_m)
            if not np.all(np.isfinite(ground)):
                raise ValueError("ntn_beams: some beams miss the Earth (lower n_tiers or raise the elevation)")
        else:
            sp = 1e3 * (p.beam_spacing_km if p.beam_spacing_km is not None else pre.beam_diameter_km * math.sqrt(3) / 2)
            grid = hex_site_positions(p.n_tiers, sp) + ref
            ground = grid.copy()
        return grid, ground, float(sp), frame

    def _to_grid(self, xy: np.ndarray, frame: np.ndarray) -> np.ndarray:
        if self.params.grid == "uv":
            return geo.plane_to_uv(xy, self.altitude_m, frame, self.params.ue_height_m)
        return xy

    # ------------------------------------------------------------------ place / posicionar
    def place(self, rng: np.random.Generator) -> Layout:
        p = self.params
        h = self.altitude_m
        grid, ground, sp, frame = self.beam_centers()
        n_b = grid.shape[0]
        # beam boresights (satellite -> footprint centre) / PT: apontamentos (satélite -> centro da pegada)
        sat = geo.satellite_position(h)
        d = geo.plane_to_earth(ground, p.ue_height_m) - sat
        d = d / np.linalg.norm(d, axis=1, keepdims=True)
        alpha, beta = geo.orientation_of(d)
        pre = self.preset()
        if p.tx_power_dbm is not None:
            tx = p.tx_power_dbm
        else:
            eirp = pre.eirp_dbw_per_mhz if p.eirp_dbw_per_mhz is None else p.eirp_dbw_per_mhz
            g = pre.g_max_dbi if p.g_max_dbi is None else p.g_max_dbi
            tx = eirp + 10.0 * math.log10(p.bandwidth_mhz) + 30.0 - g
        # UE drop: uniform on the ground inside each footprint (rejection in the grid plane)
        # PT: distribuição de UEs: uniforme no solo dentro de cada pegada (rejeição no plano da grade)
        tiers = p.n_tiers if p.ue_tiers is None else min(p.ue_tiers, p.n_tiers)
        with_ues = np.arange(n_beams(tiers))
        ue_xy: list[np.ndarray] = []
        hint: list[np.ndarray] = []
        corner = sp / math.sqrt(3.0)
        verts = grid[:, None, :] + corner * np.stack(
            [np.cos(np.radians(30.0 + 60.0 * np.arange(6))), np.sin(np.radians(30.0 + 60.0 * np.arange(6)))], axis=1
        )
        for b in with_ues:
            if p.ue_per_beam == 0:
                break
            vg = geo.uv_to_plane(verts[b], h, frame, p.ue_height_m) if p.grid == "uv" else verts[b]
            radius = 1.05 * float(np.max(np.hypot(*(vg - ground[b]).T)))
            got: list[np.ndarray] = []
            n_got = 0
            while n_got < p.ue_per_beam:
                m = 4 * p.ue_per_beam + 8
                r = radius * np.sqrt(rng.uniform(0.0, 1.0, m))
                a = rng.uniform(0.0, 2.0 * np.pi, m)
                cand = ground[b] + np.column_stack([r * np.cos(a), r * np.sin(a)])
                ok = in_hexagon(self._to_grid(cand, frame), grid[b], sp)
                got.append(cand[ok])
                n_got += int(ok.sum())
            ue_xy.append(np.concatenate(got)[: p.ue_per_beam])
            hint.append(np.full(p.ue_per_beam, b, dtype=np.int64))
        xy = np.concatenate(ue_xy) if ue_xy else np.zeros((0, 2))
        n_u = xy.shape[0]
        return Layout(
            cell_pos_m=np.tile(np.array([0.0, 0.0, h]), (n_b, 1)),
            cell_azimuth_deg=np.asarray(alpha, dtype=float),
            cell_site=np.zeros(n_b, dtype=np.int64),
            ue_pos_m=np.column_stack([xy, np.full(n_u, p.ue_height_m)]),
            ue_indoor=np.zeros(n_u, dtype=bool),
            ue_cell_hint=np.concatenate(hint) if hint else np.zeros(0, dtype=np.int64),
            cell_tx_power_dbm=np.full(n_b, tx),
            cell_downtilt_deg=np.asarray(beta, dtype=float),
            site_pos_m=np.array([[0.0, 0.0, h]]),
        )
