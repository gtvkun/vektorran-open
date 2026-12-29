"""NTN large scale of 3GPP TR 38.811 V15.4.0 §6.6: LOS probability, pathloss and shadow fading.

Every component recovers the exact elevation of the UE from the engine's planar cell→UE distance
(the ground distance from the satellite nadir, :mod:`vektorran.ntn.geometry`) and the satellite
altitude (the cell height). Total basic loss (§6.6.1):

``PL = FSPL(d, f_c) + CL(ε, f_c)·[NLOS] + PL_g(ε, f_c) + PL_s + L_extra``

* ``FSPL = 32.45 + 20 log10(f_c/GHz) + 20 log10(d/m)`` on the slant range d (§6.6.2);
* ``CL``: clutter loss of NLOS links, Tables 6.6.2-1..3 (0 dB in LOS);
* ``PL_g``: gaseous absorption ``A_zenith/sin ε`` (§6.6.4);
* ``PL_s``: scintillation (§6.6.6), a constant margin here (``scintillation_db``; TR 38.821 link
  budgets use such a fixed margin; the ionospheric/tropospheric time series is not modelled);
* ``L_extra``: other fixed losses (polarisation mismatch, body loss...).

The shadow fading of §6.6.2 (``SF ~ N(0, σ_SF²)`` with σ_SF per elevation) is the separate
``shadowing/ntn_38811`` component (the engine adds ``−SF``), as for the terrestrial models.

PT-BR: Larga escala NTN da 3GPP TR 38.811 V15.4.0 §6.6: probabilidade de LOS, perda de percurso e sombreamento.

Todo componente recupera a elevação exata do UE a partir da distância planar célula→UE do motor (a distância no
solo a partir do nadir do satélite, :mod:`vektorran.ntn.geometry`) e da altitude do satélite (a altura da
célula). A perda básica total (§6.6.1) é a soma acima: espaço livre na distância oblíqua (§6.6.2), perda de
clutter dos enlaces NLOS (Tabelas 6.6.2-1..3; 0 dB em LOS), absorção gasosa ``A_zenith/sin ε`` (§6.6.4),
cintilação (§6.6.6) como margem constante (``scintillation_db``; os link budgets da TR 38.821 usam uma margem
fixa assim; a série temporal ionosférica/troposférica não é modelada) e outras perdas fixas (descasamento de
polarização, perda de corpo...).

O sombreamento da §6.6.2 (``SF ~ N(0, σ_SF²)`` com σ_SF por elevação) é o componente separado
``shadowing/ntn_38811`` (o motor soma ``−SF``), como nos modelos terrestres.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field

from vektorran.channel.shadowing.fields import hash_normal, hash_uniform
from vektorran.core.component import Component, ParamsModel
from vektorran.core.registry import register
from vektorran.ntn import tables
from vektorran.ntn.geometry import layout_geometry, slant_geometry
from vektorran.ntn.presets import band_of

_REFS = [
    "3GPP TR 38.811 V15.4.0 §6.6.1 (Table 6.6.1-1, LOS probability), §6.6.2 (Tables 6.6.2-1..3: σ_SF, clutter "
    "loss), §6.6.4 (gaseous absorption), §6.6.6 (scintillation)",
    "3GPP TR 38.821 V16.2.0 §4.2 (spherical-Earth geometry, R_E = 6371 km)",
    "ITU-R P.525-4 (free-space loss); ITU-R P.676 (gaseous attenuation)",
]

Scenario = Literal["dense_urban", "urban", "suburban_rural"]
BandChoice = Literal["auto", "s", "ka"]
_SALT_SF = 811
_SALT_LOS = 812


def _band(choice: str, fc_ghz: float) -> str:
    return band_of(fc_ghz) if choice == "auto" else choice


def _elevation(d2d_m: np.ndarray, h_bs_m: np.ndarray, h_ut_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(slant_m, elevation_deg)`` [C,U] from the engine's link arguments.

    PT-BR: ``(slant_m, elevation_deg)`` [C,U] a partir dos argumentos de enlace do motor.
    """
    h_bs = np.asarray(h_bs_m, dtype=float).reshape(-1, 1)
    h_ut = np.asarray(h_ut_m, dtype=float).reshape(1, -1)
    d, e, _ = slant_geometry(np.asarray(d2d_m, dtype=float), h_bs, h_ut)
    return d, e


# ============================================================================ LOS
@register(
    "los",
    "ntn_38811",
    summary="NTN LOS probability per satellite elevation (TR 38.811 Table 6.6.1-1: dense urban, urban, "
    "suburban/rural).",
    summary_pt=(
        "Probabilidade de LOS em NTN por elevação do satélite (TR 38.811 Tabela 6.6.1-1: "
        "urbano denso, urbano, suburbano/rural)."
    ),
    description=(
        "p_LOS(ε) from Table 6.6.1-1, linearly interpolated (or nearest) between 10° and 90°; elevations below "
        "10° use the 10° value. The elevation is the exact spherical-Earth one (vektorran.ntn.geometry). One "
        "uniform per (satellite = cell site, UE) from a counter-based generator decides the state (LOS if u < p): "
        "every beam of a satellite shares it, and a moving UE (Earth-moving beams) keeps it until p_LOS crosses u."
    ),
    references=_REFS[:2],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"scenario": "dense_urban"}, {"scenario": "urban", "interp": "nearest"}],
)
class NtnLos(Component):
    """Elevation-dependent LOS probability of TR 38.811.

    PT-BR: Probabilidade de LOS dependente da elevação da TR 38.811.
    """

    class Params(ParamsModel):
        scenario: Scenario = Field(
            "suburban_rural",
            description="TR 38.811 scenario of Table 6.6.1-1.",
            json_schema_extra={"description_pt": "Cenário do TR 38.811 da Tabela 6.6.1-1."},
        )
        interp: tables.Interp = Field(
            "linear",
            description="Interpolation between tabulated elevations.",
            json_schema_extra={"description_pt": "Interpolação entre as elevações tabeladas."},
        )
        force: Literal["none", "los", "nlos"] = Field(
            "none",
            description="Force every link LOS (calibration: TR 38.821 §6.1.1) or NLOS.",
            json_schema_extra={"description_pt": "Força todo enlace a LOS (calibração: TR 38.821 §6.1.1) ou a NLOS."},
        )

    params: Params

    def p_los(self, d2d_m: np.ndarray, h_bs_m: np.ndarray, h_ut_m: np.ndarray, indoor: np.ndarray) -> np.ndarray:
        p = self.params
        d2d = np.asarray(d2d_m, dtype=float)
        if p.force != "none":
            return np.full(d2d.shape, 1.0 if p.force == "los" else 0.0)
        _, e = _elevation(d2d, h_bs_m, h_ut_m)
        return tables.p_los(p.scenario, e, p.interp)

    def reset(self, info) -> None:
        super().reset(info)
        self._seed: int | None = None

    def sample(
        self, prob: np.ndarray, rng: np.random.Generator, cell_site: np.ndarray, *, ue_idx: np.ndarray | None = None
    ) -> np.ndarray:
        """LOS state [C,U]: ``u(site, UE) < p`` with one counter-based uniform per (satellite, UE).

        PT-BR: Estado LOS [C,U]: ``u(sítio, UE) < p`` com um uniforme baseado em contador por (satélite, UE).
        """
        if self._seed is None:
            self._seed = int(rng.integers(0, 2**63 - 1))
        pr = np.asarray(prob, dtype=float)
        idx = np.arange(pr.shape[1], dtype=np.int64) if ue_idx is None else np.asarray(ue_idx, dtype=np.int64)
        site = np.asarray(cell_site, dtype=np.int64).reshape(-1, 1)
        return hash_uniform(self._seed, _SALT_LOS, site + 1, idx[None, :]) < pr


# ============================================================================ pathloss
@register(
    "pathloss",
    "ntn_38811",
    summary="NTN basic loss (TR 38.811 §6.6): FSPL on the slant range + NLOS clutter loss + gaseous absorption + "
    "scintillation and fixed margins, per elevation.",
    summary_pt=(
        "Perda básica em NTN (TR 38.811 §6.6): FSPL na distância oblíqua + perda por "
        "clutter em NLOS + absorção gasosa + cintilação e margens fixas, por elevação."
    ),
    description=(
        "PL = FSPL(d) + CL(ε)·NLOS + A_zenith/sin ε + scintillation_db + extra_loss_db. d and ε are the exact "
        "spherical-Earth slant range and elevation recovered from the ground distance to the nadir and the "
        "satellite altitude (the cell height). Clutter loss from Tables 6.6.2-1..3 (S-band below 6 GHz, Ka-band "
        "above, or band=s/ka). Shadow fading is the shadowing/ntn_38811 component."
    ),
    references=_REFS,
    status="tested",
    author="VektorRAN contributors",
    examples=[
        {"scenario": "dense_urban", "band": "s"},
        {"scenario": "urban", "gas_zenith_db": 0.0, "scintillation_db": 2.2, "extra_loss_db": 3.0},
        {"clutter": False, "interp": "nearest"},
    ],
)
class NtnPathloss(Component):
    """TR 38.811 NTN pathloss (shadow fading excluded).

    PT-BR: Perda de percurso NTN da TR 38.811 (sombreamento excluído).
    """

    class Params(ParamsModel):
        scenario: Scenario = Field(
            "suburban_rural",
            description="TR 38.811 scenario of Tables 6.6.2-1..3.",
            json_schema_extra={"description_pt": "Cenário do TR 38.811 das Tabelas 6.6.2-1..3."},
        )
        band: BandChoice = Field(
            "auto",
            description="Clutter-loss band: auto (S below 6 GHz, else Ka), s or ka.",
            json_schema_extra={
                "description_pt": "Banda da perda por clutter: auto (S abaixo de 6 GHz, senão Ka), s ou ka."
            },
        )
        interp: tables.Interp = Field(
            "linear",
            description="Interpolation between tabulated elevations.",
            json_schema_extra={"description_pt": "Interpolação entre as elevações tabeladas."},
        )
        clutter: bool = Field(
            True,
            description="Add the clutter loss of NLOS links.",
            json_schema_extra={"description_pt": "Soma a perda por clutter dos enlaces NLOS."},
        )
        gas_zenith_db: float | None = Field(
            None, ge=0, description="Zenith gaseous attenuation (None: coarse ITU-R P.676 reading).",
            json_schema_extra={
                "unit": "dB",
                "description_pt": "Atenuação gasosa no zênite (None: leitura aproximada da ITU-R P.676).",
            },
        )  # fmt: skip
        scintillation_db: float = Field(
            0.0,
            ge=0,
            description="Scintillation margin (TR 38.811 §6.6.6).",
            json_schema_extra={"unit": "dB", "description_pt": "Margem de cintilação (TR 38.811 §6.6.6)."},
        )
        extra_loss_db: float = Field(
            0.0,
            ge=0,
            description="Other fixed losses (polarisation, body).",
            json_schema_extra={"unit": "dB", "description_pt": "Outras perdas fixas (polarização, corpo)."},
        )

    params: Params

    def compute(
        self,
        d2d_m: np.ndarray,
        d3d_m: np.ndarray,
        h_bs_m: np.ndarray,
        h_ut_m: np.ndarray,
        fc_ghz: float,
        los: np.ndarray,
        *,
        rng: np.random.Generator | None = None,
        indoor: np.ndarray | None = None,
        d2d_in_m: np.ndarray | None = None,
        o2i_high_loss: np.ndarray | None = None,
        in_car: np.ndarray | None = None,
    ) -> np.ndarray:
        p = self.params
        d, e = _elevation(d2d_m, h_bs_m, h_ut_m)
        pl = 32.45 + 20.0 * np.log10(fc_ghz) + 20.0 * np.log10(np.maximum(d, 1.0))
        if p.clutter:
            cl = tables.clutter_loss_db(p.scenario, _band(p.band, fc_ghz), e, p.interp)
            pl = pl + np.where(np.asarray(los, dtype=bool), 0.0, cl)
        a_z = tables.gas_zenith_db(fc_ghz) if p.gas_zenith_db is None else p.gas_zenith_db
        if a_z > 0.0:
            pl = pl + tables.gas_loss_db(a_z, e)
        return pl + (p.scintillation_db + p.extra_loss_db)


# ============================================================================ shadowing / sombreamento
@register(
    "shadowing",
    "ntn_38811",
    summary="NTN log-normal shadow fading with σ_SF per elevation and LOS state (TR 38.811 Tables 6.6.2-1..3), "
    "i.i.d. per (satellite, UE, state).",
    summary_pt=(
        "Sombreamento log-normal em NTN com σ_SF por elevação e estado LOS (TR 38.811 "
        "Tabelas 6.6.2-1..3), i.i.d. por (satélite, UE, estado)."
    ),
    description=(
        "sf = σ_SF(ε, LOS/NLOS)·z, z ~ N(0,1) from a counter-based generator per (satellite = cell site, UE "
        "index, state): fixed in the drop and shared by every beam of a satellite (same propagation path). The "
        "elevation comes from the bound layout (satellite = cell position) and the UE positions. No spatial "
        "correlation (TR 38.811 gives correlation distances of tens of metres, far below the beam size)."
    ),
    references=_REFS[:2],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"scenario": "dense_urban", "band": "ka"}, {"scale": 0.0}],
)
class NtnShadowing(Component):
    """Elevation-dependent i.i.d. shadow fading of TR 38.811.

    PT-BR: Sombreamento i.i.d. dependente da elevação da TR 38.811.
    """

    class Params(ParamsModel):
        scenario: Scenario = Field(
            "suburban_rural",
            description="TR 38.811 scenario of Tables 6.6.2-1..3.",
            json_schema_extra={"description_pt": "Cenário do TR 38.811 das Tabelas 6.6.2-1..3."},
        )
        band: BandChoice = Field(
            "auto",
            description="σ_SF band: auto (S below 6 GHz, else Ka), s or ka.",
            json_schema_extra={"description_pt": "Banda de σ_SF: auto (S abaixo de 6 GHz, senão Ka), s ou ka."},
        )
        interp: tables.Interp = Field(
            "linear",
            description="Interpolation between tabulated elevations.",
            json_schema_extra={"description_pt": "Interpolação entre as elevações tabeladas."},
        )
        scale: float = Field(
            1.0,
            ge=0,
            description="Multiplier of σ_SF (0 = no shadowing, sensitivity studies).",
            json_schema_extra={
                "description_pt": "Multiplicador de σ_SF (0 = sem sombreamento, estudos de sensibilidade)."
            },
        )

    params: Params

    def reset(self, info) -> None:
        super().reset(info)
        self._seed: int | None = None

    def sample(
        self,
        ue_pos_m: np.ndarray,
        los: np.ndarray,
        rng: np.random.Generator,
        *,
        ue_idx: np.ndarray | None = None,
        indoor: np.ndarray | None = None,
        floor: np.ndarray | None = None,
        cell_site: np.ndarray | None = None,
    ) -> np.ndarray:
        p = self.params
        if self._seed is None:
            self._seed = int(rng.integers(0, 2**63 - 1))
        los_b = np.asarray(los, dtype=bool)
        n_c, n_u = los_b.shape
        up = np.asarray(ue_pos_m, dtype=float)
        lay = self.layout
        if lay is not None and np.shape(lay.cell_pos_m)[0] == n_c:
            _, e, _ = layout_geometry(np.asarray(lay.cell_pos_m), up)
            site = np.asarray(lay.channel_site() if cell_site is None else cell_site, dtype=np.int64)
        else:  # no layout: satellite overhead / PT: sem layout: satélite no zênite
            e = np.full((n_c, n_u), 90.0)
            site = np.arange(n_c, dtype=np.int64) if cell_site is None else np.asarray(cell_site, dtype=np.int64)
        assert self.info is not None
        sig = tables.sigma_sf_db(p.scenario, _band(p.band, self.info.fc_ghz), los_b, e, p.interp)
        idx = np.arange(n_u, dtype=np.int64) if ue_idx is None else np.asarray(ue_idx, dtype=np.int64)
        state = np.where(los_b, 0, 1).astype(np.int64)
        z = hash_normal(self._seed, _SALT_SF, site[:, None] + 1, state, idx[None, :])
        return p.scale * sig * z
