"""TR 38.901 antenna models: element pattern, LCS↔GCS, polarization, uniform planar panels
(``docs/specs/antenna.md`` §4.1–4.5; codebooks are out of scope here).

* Element power pattern of Table 7.3-1 (eqs. A-1..A-3), in dBi including G_E,max.
* GCS → LCS angles and polarization rotation ψ for a bearing/downtilt/slant (α, β, γ),
  TR 38.901 §7.1.3 eqs. 7.1-7, 7.1-8, 7.1-15 (A-4..A-7); R = R_Z(α) R_Y(β) R_X(γ) (eq. 7.1-2).
* Field patterns, polarization models 1 and 2 (§7.3.2, eqs. 7.3-3..7.3-5, A-8/A-9).
* Panel geometry (Mg, Ng, M, N, P) with spacings in wavelengths (§7.3, Fig. 7.3-1, A-10),
  element index ``e = (((p·Mg + mg)·Ng + ng)·N + n)·M + m`` (polarization slowest).
* Electrical tilt by column weights w_m = M^-1/2 exp(−j2π(m−1) d_V cos θ_etilt) (eq. 7.3-1, A-12).
  The array response is a_m = exp(j2π(m−1) d_V cos θ'); the port gain uses ``|Σ_m w_m a_m|²``,
  whose maximum lies at θ' = θ_etilt (applying the weights to the response as in the
  channel coefficient of §7.5, i.e. without conjugation — CONFERIR, see ``docs/standards_check.md``).

Angles in degrees; GCS zenith θ ∈ [0, 180], azimuth φ; orientation rows (α, β, γ).

PT-BR: Modelos de antena da TR 38.901: padrão de elemento, LCS↔GCS, polarização, painéis planares uniformes
(``docs/specs/antenna.md`` §4.1–4.5; codebooks ficam fora daqui).

* Padrão de potência do elemento da Tabela 7.3-1 (eqs. A-1..A-3), em dBi incluindo G_E,max.
* Ângulos GCS → LCS e rotação de polarização ψ para orientação/downtilt/slant (α, β, γ), TR 38.901 §7.1.3
  eqs. 7.1-7, 7.1-8, 7.1-15 (A-4..A-7); R = R_Z(α) R_Y(β) R_X(γ) (eq. 7.1-2).
* Padrões de campo, modelos de polarização 1 e 2 (§7.3.2, eqs. 7.3-3..7.3-5, A-8/A-9).
* Geometria do painel (Mg, Ng, M, N, P) com espaçamentos em comprimentos de onda (§7.3, Fig. 7.3-1, A-10),
  índice de elemento ``e = (((p·Mg + mg)·Ng + ng)·N + n)·M + m`` (polarização varia mais devagar).
* Tilt elétrico por pesos de coluna w_m = M^-1/2 exp(−j2π(m−1) d_V cos θ_etilt) (eq. 7.3-1, A-12). A resposta
  do arranjo é a_m = exp(j2π(m−1) d_V cos θ'); o ganho da porta usa ``|Σ_m w_m a_m|²``, cujo máximo fica em
  θ' = θ_etilt (aplicando os pesos à resposta como no coeficiente de canal da §7.5, isto é, sem conjugação —
  CONFERIR, ver ``docs/standards_check.md``).

Ângulos em graus; zênite GCS θ ∈ [0, 180], azimute φ; linhas de orientação (α, β, γ).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from vektorran.core.component import Component, ParamsModel
from vektorran.core.registry import register

Array = np.ndarray

_REF_ELEM = "3GPP TR 38.901 V17.0.0 §7.3, Table 7.3-1 (BS element radiation power pattern)"
_REF_LCS = "3GPP TR 38.901 V17.0.0 §7.1.3, eqs. 7.1-2, 7.1-7, 7.1-8, 7.1-11, 7.1-15 (LCS/GCS)"
_REF_PANEL = "3GPP TR 38.901 V17.0.0 §7.3, Fig. 7.3-1, eq. 7.3-1 (panel array, electrical tilt), §7.3.2 (polarization)"
_REF_CAL = "3GPP TR 38.901 V17.0.0 Tables 7.8-1/7.8-2 (calibration antenna configurations)"


# ----------------------------------------------------------------------------- element / elemento
def element_pattern_db(
    theta_lcs_deg: Array,
    phi_lcs_deg: Array,
    theta_3db_deg: float = 65.0,
    phi_3db_deg: float = 65.0,
    sla_v_db: float = 30.0,
    a_max_db: float = 30.0,
    g_max_dbi: float = 8.0,
) -> Array:
    """A'_dB(θ', φ') in dBi, Table 7.3-1 (eqs. A-1..A-3).

    PT-BR: A'_dB(θ', φ') em dBi, Tabela 7.3-1 (eqs. A-1..A-3).
    """
    th = np.asarray(theta_lcs_deg, dtype=float)
    ph = (np.asarray(phi_lcs_deg, dtype=float) + 180.0) % 360.0 - 180.0
    a_v = -np.minimum(12.0 * ((th - 90.0) / theta_3db_deg) ** 2, sla_v_db)
    a_h = -np.minimum(12.0 * (ph / phi_3db_deg) ** 2, a_max_db)
    return g_max_dbi - np.minimum(-(a_v + a_h), a_max_db)


# ----------------------------------------------------------------------------- rotations / rotações
def rotation_matrix(alpha_deg: Array, beta_deg: Array, gamma_deg: Array) -> Array:
    """[...,3,3] R = R_Z(α) R_Y(β) R_X(γ) (TR 38.901 eq. 7.1-2).

    PT-BR: [...,3,3] R = R_Z(α) R_Y(β) R_X(γ) (TR 38.901 eq. 7.1-2).
    """
    a, b, g = (np.radians(np.asarray(x, dtype=float)) for x in (alpha_deg, beta_deg, gamma_deg))
    a, b, g = np.broadcast_arrays(a, b, g)
    ca, sa, cb, sb, cg, sg = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(g), np.sin(g)
    r = np.empty((*a.shape, 3, 3))
    r[..., 0, 0] = ca * cb
    r[..., 0, 1] = ca * sb * sg - sa * cg
    r[..., 0, 2] = ca * sb * cg + sa * sg
    r[..., 1, 0] = sa * cb
    r[..., 1, 1] = sa * sb * sg + ca * cg
    r[..., 1, 2] = sa * sb * cg - ca * sg
    r[..., 2, 0] = -sb
    r[..., 2, 1] = cb * sg
    r[..., 2, 2] = cb * cg
    return r


def gcs_to_lcs(
    theta_deg: Array, phi_deg: Array, alpha_deg: Array, beta_deg: Array, gamma_deg: Array
) -> tuple[Array, Array, Array]:
    """(θ', φ', ψ) in degrees for GCS (θ, φ) and orientation (α, β, γ) (eqs. A-4..A-6).

    PT-BR: (θ', φ', ψ) em graus para (θ, φ) GCS e orientação (α, β, γ) (eqs. A-4..A-6).
    """
    th, ph = np.radians(np.asarray(theta_deg, dtype=float)), np.radians(np.asarray(phi_deg, dtype=float))
    a, b, g = (np.radians(np.asarray(x, dtype=float)) for x in (alpha_deg, beta_deg, gamma_deg))
    cb, sb, cg, sg = np.cos(b), np.sin(b), np.cos(g), np.sin(g)
    cd, sd = np.cos(ph - a), np.sin(ph - a)
    ct, st = np.cos(th), np.sin(th)
    cos_tp = np.clip(cb * cg * ct + (sb * cg * cd - sg * sd) * st, -1.0, 1.0)
    theta_p = np.degrees(np.arccos(cos_tp))
    phi_p = np.degrees(np.arctan2(cb * sg * ct + (sb * sg * cd + cg * sd) * st, cb * st * cd - sb * ct))
    psi = np.degrees(np.arctan2(sg * cd + sb * cg * sd, sg * ct * sd + cg * (cb * st - sb * ct * cd)))
    return theta_p, phi_p, psi


def direction_vector(theta_deg: Array, phi_deg: Array) -> Array:
    """[...,3] unit vector r̂(θ, φ).

    PT-BR: [...,3] vetor unitário r̂(θ, φ).
    """
    th, ph = np.radians(np.asarray(theta_deg, dtype=float)), np.radians(np.asarray(phi_deg, dtype=float))
    return np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], axis=-1)


# ----------------------------------------------------------------------------- polarization / polarização
def field_lcs(
    a_lin: Array, theta_lcs_deg: Array, phi_lcs_deg: Array, zeta_deg: Array, model: int = 2
) -> tuple[Array, Array]:
    """(F'_θ', F'_φ') for slant ζ: model 2 (eq. 7.3-4/5) or model 1 (eq. 7.3-3).

    PT-BR: (F'_θ', F'_φ') para o slant ζ: modelo 2 (eq. 7.3-4/5) ou modelo 1 (eq. 7.3-3).
    """
    amp = np.sqrt(np.asarray(a_lin, dtype=float))
    z = np.radians(np.asarray(zeta_deg, dtype=float))
    if model == 2:
        return amp * np.cos(z), amp * np.sin(z)
    th, ph = np.radians(np.asarray(theta_lcs_deg, dtype=float)), np.radians(np.asarray(phi_lcs_deg, dtype=float))
    num_c = np.cos(z) * np.sin(th) + np.sin(z) * np.sin(ph) * np.cos(th)
    num_s = np.sin(z) * np.cos(ph)
    psi = np.arctan2(num_s, num_c)  # denominator common and positive (eq. A-9)
    # PT: denominador comum e positivo (eq. A-9)
    psi = np.where((np.abs(num_c) < 1e-12) & (np.abs(num_s) < 1e-12), 0.0, psi)
    return amp * np.cos(psi), amp * np.sin(psi)


# ----------------------------------------------------------------------------- panel / painel
def panel_element_positions(
    m_g: int, n_g: int, m: int, n: int, p: int, d_h: float, d_v: float, d_gh: float, d_gv: float
) -> tuple[Array, Array]:
    """LCS element positions [E,3] (wavelengths, eq. A-10) and polarization index [E].

    PT-BR: Posições dos elementos no LCS [E,3] (comprimentos de onda, eq. A-10) e índice de polarização [E].
    """
    pp, mg, ng, nn, mm = np.meshgrid(
        np.arange(p), np.arange(m_g), np.arange(n_g), np.arange(n), np.arange(m), indexing="ij"
    )
    pos = np.column_stack([np.zeros(pp.size), (nn * d_h + ng * d_gh).ravel(), (mm * d_v + mg * d_gv).ravel()]).astype(
        float
    )
    return pos, pp.ravel()


def column_tilt_weights(m: int, d_v: float, etilt_deg: float) -> Array:
    """[M] w_m = M^-1/2 exp(−j2π(m−1) d_V cos θ_etilt) (eq. 7.3-1); ‖w‖ = 1.

    PT-BR: [M] w_m = M^-1/2 exp(−j2π(m−1) d_V cos θ_etilt) (eq. 7.3-1); ‖w‖ = 1.
    """
    k = np.arange(m)
    return np.exp(-2j * np.pi * k * d_v * np.cos(np.radians(etilt_deg))) / np.sqrt(m)


def steering_lcs(theta_lcs_deg: Array, phi_lcs_deg: Array, pos_lambda: Array) -> Array:
    """[...,E] exp(j2π r̂(θ', φ')·d'_e) (eq. A-11 in the LCS).

    PT-BR: [...,E] exp(j2π r̂(θ', φ')·d'_e) (eq. A-11 no LCS).
    """
    return np.exp(2j * np.pi * (direction_vector(theta_lcs_deg, phi_lcs_deg) @ np.asarray(pos_lambda).T))


# ----------------------------------------------------------------------------- components / componentes
class _ElementParams(ParamsModel):
    theta_3db_deg: float = Field(
        65.0,
        ge=10,
        le=180,
        description="Vertical HPBW θ_3dB (Tab. 7.3-1).",
        json_schema_extra={"unit": "deg", "description_pt": "HPBW vertical θ_3dB (Tabela 7.3-1)."},
    )
    phi_3db_deg: float = Field(
        65.0,
        ge=10,
        le=360,
        description="Horizontal HPBW φ_3dB (Tab. 7.3-1).",
        json_schema_extra={"unit": "deg", "description_pt": "HPBW horizontal φ_3dB (Tabela 7.3-1)."},
    )
    sla_v_db: float = Field(
        30.0,
        ge=0,
        le=100,
        description="Side-lobe level limit SLA_V (Tab. 7.3-1).",
        json_schema_extra={"unit": "dB", "description_pt": "Limite do nível de lóbulo lateral SLA_V (Tabela 7.3-1)."},
    )
    a_max_db: float = Field(
        30.0,
        ge=0,
        le=100,
        description="Front-back ratio A_max (Tab. 7.3-1).",
        json_schema_extra={"unit": "dB", "description_pt": "Razão frente-costas A_max (Tabela 7.3-1)."},
    )
    g_max_dbi: float = Field(
        8.0,
        ge=-10,
        le=30,
        description="Max element gain G_E,max (Tab. 7.3-1).",
        json_schema_extra={"unit": "dBi", "description_pt": "Ganho máximo do elemento G_E,max (Tabela 7.3-1)."},
    )
    extra_downtilt_deg: float = Field(
        0.0,
        ge=-90,
        le=90,
        description="Mechanical downtilt added to the layout's β.",
        json_schema_extra={"unit": "deg", "description_pt": "Inclinação mecânica (downtilt) somada ao β do layout."},
    )


class _ElementBase(Component):
    params: _ElementParams

    def _lcs(self, theta_deg: Array, phi_deg: Array, orientation_deg: Array) -> tuple[Array, Array, Array]:
        o = np.asarray(orientation_deg, dtype=float).reshape(-1, 3)
        th = np.asarray(theta_deg, dtype=float)
        lead = (slice(None),) + (None,) * max(th.ndim - 1, 0)
        return gcs_to_lcs(
            theta_deg, phi_deg, o[:, 0][lead], (o[:, 1] + self.params.extra_downtilt_deg)[lead], o[:, 2][lead]
        )

    def element_gain_db(self, theta_lcs_deg: Array, phi_lcs_deg: Array) -> Array:
        """A'_dB in the LCS (isotropic elements: 0 dBi).

        PT-BR: A'_dB no LCS (elementos isotrópicos: 0 dBi).
        """
        p = self.params
        if getattr(p, "element", "tr38901") == "isotropic":
            return np.zeros(np.broadcast_shapes(np.shape(theta_lcs_deg), np.shape(phi_lcs_deg)))
        return element_pattern_db(
            theta_lcs_deg, phi_lcs_deg, p.theta_3db_deg, p.phi_3db_deg, p.sla_v_db, p.a_max_db, p.g_max_dbi
        )


@register(
    "antenna",
    "tr38901_element",
    summary="TR 38.901 3D element pattern (Tab. 7.3-1, 8 dBi, 65° HPBW) with bearing/mechanical downtilt/slant.",
    summary_pt=(
        "Padrão 3D de elemento do TR 38.901 (Tabela 7.3-1, 8 dBi, HPBW de 65°) com "
        "orientação/inclinação mecânica (downtilt)/inclinação de polarização."
    ),
    description=(
        "Single BS element. The GCS direction is converted to the LCS of the cell orientation (α, β, γ) "
        "(β = layout downtilt + extra_downtilt_deg) and A'_dB(θ', φ') of Tab. 7.3-1 is returned in dBi."
    ),
    references=[_REF_ELEM, _REF_LCS],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"extra_downtilt_deg": 10.0}],
)
class Tr38901Element(_ElementBase):
    """TR 38.901 single-element BS antenna.

    PT-BR: Antena de BS de elemento único da TR 38.901.
    """

    class Params(_ElementParams):
        pass

    params: Params

    def gain_db(self, theta_deg: Array, phi_deg: Array, orientation_deg: Array) -> Array:
        th_p, ph_p, _ = self._lcs(theta_deg, phi_deg, orientation_deg)
        return self.element_gain_db(th_p, ph_p)


@register(
    "antenna",
    "tr38901_panel",
    summary="TR 38.901 uniform planar panel (Mg x Ng panels of M x N x P elements) with column tilt or fixed beam.",
    summary_pt=(
        "Painel planar uniforme do TR 38.901 (Mg x Ng painéis de M x N x P elementos) com "
        "inclinação por coluna ou feixe fixo."
    ),
    description=(
        "Element pattern of Tab. 7.3-1 (or isotropic, e.g. UE panels) plus array factor. weighting='column_tilt': "
        "large-scale gain of one port = one vertical column of M elements with the electrical-tilt weights of "
        "eq. 7.3-1 (Tab. 7.8-1: M=10, θ_etilt=102°); 'fixed_beam': matched weights on all elements of the first "
        "polarization steered to (beam_theta_deg, beam_phi_deg) in the LCS; 'element': no array gain. Also "
        "exposes element positions, slants, steering vectors and polarized field patterns (models 1/2)."
    ),
    references=[_REF_ELEM, _REF_LCS, _REF_PANEL, _REF_CAL],
    status="tested",
    author="VektorRAN contributors",
    examples=[
        {"m": 10, "n": 1, "p": 1},
        {"m": 8, "n": 8, "p": 1, "weighting": "fixed_beam", "beam_theta_deg": 90.0},
        {"element": "isotropic", "m": 1, "n": 2, "p": 2, "weighting": "element", "pol_slants_deg": [0, 90]},
    ],
)
class Tr38901Panel(_ElementBase):
    """TR 38.901 panel array antenna.

    PT-BR: Antena de arranjo em painel da TR 38.901.
    """

    class Params(_ElementParams):
        element: Literal["tr38901", "isotropic"] = Field(
            "tr38901",
            description="Element pattern (isotropic: UE).",
            json_schema_extra={"description_pt": "Padrão do elemento (isotrópico: UE)."},
        )
        m_g: int = Field(
            1, ge=1, le=16, description="Panel rows Mg.", json_schema_extra={"description_pt": "Linhas de painéis Mg."}
        )
        n_g: int = Field(
            1,
            ge=1,
            le=16,
            description="Panel columns Ng.",
            json_schema_extra={"description_pt": "Colunas de painéis Ng."},
        )
        m: int = Field(
            4,
            ge=1,
            le=64,
            description="Element rows M (vertical) per panel.",
            json_schema_extra={"description_pt": "Linhas de elementos M (vertical) por painel."},
        )
        n: int = Field(
            8,
            ge=1,
            le=64,
            description="Element columns N (horizontal) per panel.",
            json_schema_extra={"description_pt": "Colunas de elementos N (horizontal) por painel."},
        )
        p: Literal[1, 2] = Field(
            2, description="Polarizations P.", json_schema_extra={"description_pt": "Polarizações P."}
        )
        d_h: float = Field(
            0.5,
            gt=0,
            le=10,
            description="Horizontal element spacing.",
            json_schema_extra={"unit": "lambda", "description_pt": "Espaçamento horizontal entre elementos."},
        )
        d_v: float = Field(
            0.5,
            gt=0,
            le=10,
            description="Vertical element spacing.",
            json_schema_extra={"unit": "lambda", "description_pt": "Espaçamento vertical entre elementos."},
        )
        d_gh: float | None = Field(
            None,
            gt=0,
            description="Horizontal panel spacing (default N·d_h).",
            json_schema_extra={
                "unit": "lambda",
                "description_pt": "Espaçamento horizontal entre painéis (padrão N·d_h).",
            },
        )
        d_gv: float | None = Field(
            None,
            gt=0,
            description="Vertical panel spacing (default M·d_v).",
            json_schema_extra={
                "unit": "lambda",
                "description_pt": "Espaçamento vertical entre painéis (padrão M·d_v).",
            },
        )
        pol_slants_deg: list[float] | None = Field(
            None,
            description="Slant ζ per polarization (default P=1: [0], P=2: [+45, -45]).",
            json_schema_extra={
                "unit": "deg",
                "description_pt": "Inclinação ζ por polarização (padrão P=1: [0], P=2: [+45, -45]).",
            },
        )
        pol_model: Literal[1, 2] = Field(
            2,
            description="Polarization model of §7.3.2.",
            json_schema_extra={"description_pt": "Modelo de polarização do §7.3.2."},
        )
        weighting: Literal["column_tilt", "fixed_beam", "element"] = Field(
            "column_tilt",
            description="Weights used for the large-scale gain.",
            json_schema_extra={"description_pt": "Pesos usados para o ganho de larga escala."},
        )
        elec_tilt_deg: float = Field(
            102.0,
            ge=0,
            le=180,
            description="Electrical tilt θ_etilt (Tab. 7.8-1: 102° UMa/UMi, 110° InH).",
            json_schema_extra={
                "unit": "deg",
                "description_pt": "Inclinação elétrica (tilt) θ_etilt (Tabela 7.8-1: 102° UMa/UMi, 110° InH).",
            },
        )
        beam_theta_deg: float | None = Field(
            None,
            ge=0,
            le=180,
            description="LCS zenith of the fixed beam (default elec_tilt_deg).",
            json_schema_extra={"unit": "deg", "description_pt": "Zênite no LCS do feixe fixo (padrão elec_tilt_deg)."},
        )
        beam_phi_deg: float = Field(
            0.0,
            ge=-180,
            le=180,
            description="LCS azimuth of the fixed beam.",
            json_schema_extra={"unit": "deg", "description_pt": "Azimute no LCS do feixe fixo."},
        )

        @model_validator(mode="after")
        def _check_pol(self) -> Tr38901Panel.Params:
            if self.pol_slants_deg is not None and len(self.pol_slants_deg) != self.p:
                raise ValueError("pol_slants_deg must have p entries")
            return self

    params: Params

    def __init__(self, params=None, **overrides) -> None:
        super().__init__(params, **overrides)
        p = self.params
        d_gh = p.d_gh if p.d_gh is not None else p.n * p.d_h
        d_gv = p.d_gv if p.d_gv is not None else p.m * p.d_v
        self.element_pos, self.element_pol = panel_element_positions(
            p.m_g, p.n_g, p.m, p.n, p.p, p.d_h, p.d_v, d_gh, d_gv
        )
        slants = p.pol_slants_deg if p.pol_slants_deg is not None else ([0.0] if p.p == 1 else [45.0, -45.0])
        self.element_slant = np.asarray(slants, dtype=float)[self.element_pol]
        self.n_elements = int(self.element_pos.shape[0])
        self.weights = self._weights()

    # ------------------------------------------------------------------ weights / pesos
    def _weights(self) -> Array:
        """[E] complex weights used for the large-scale gain (‖w‖ = 1).

        PT-BR: [E] pesos complexos usados no ganho de larga escala (‖w‖ = 1).
        """
        p = self.params
        w = np.zeros(self.n_elements, dtype=complex)
        if p.weighting == "element":
            w[0] = 1.0
        elif p.weighting == "column_tilt":
            w[: p.m] = column_tilt_weights(p.m, p.d_v, p.elec_tilt_deg)  # port 0 = first column (e = m)
            # PT: porta 0 = primeira coluna (e = m)
        else:
            sel = self.element_pol == 0
            th_b = p.beam_theta_deg if p.beam_theta_deg is not None else p.elec_tilt_deg
            a_b = steering_lcs(np.array(th_b), np.array(p.beam_phi_deg), self.element_pos[sel])
            w[sel] = np.conj(a_b) / np.sqrt(sel.sum())
        return w

    def array_factor_db(self, theta_lcs_deg: Array, phi_lcs_deg: Array, weights: Array | None = None) -> Array:
        """10log10|Σ_e w_e a_e(θ', φ')|² (LCS).

        PT-BR: 10log10|Σ_e w_e a_e(θ', φ')|² (LCS).
        """
        w = self.weights if weights is None else np.asarray(weights)
        nz = np.flatnonzero(np.abs(w) > 0)
        a = steering_lcs(theta_lcs_deg, phi_lcs_deg, self.element_pos[nz])
        return 10.0 * np.log10(np.maximum(np.abs(a @ w[nz]) ** 2, 1e-30))

    # ------------------------------------------------------------------ interface
    def gain_db(self, theta_deg: Array, phi_deg: Array, orientation_deg: Array, weights: Array | None = None) -> Array:
        th_p, ph_p, _ = self._lcs(theta_deg, phi_deg, orientation_deg)
        return self.element_gain_db(th_p, ph_p) + self.array_factor_db(th_p, ph_p, weights)

    def steering(self, theta_deg: Array, phi_deg: Array, orientation_deg: Array) -> Array:
        """[...,E] exp(j2π r̂(θ, φ)ᵀ R d'_e) in the GCS (eq. A-11); orientation [C,3].

        PT-BR: [...,E] exp(j2π r̂(θ, φ)ᵀ R d'_e) no GCS (eq. A-11); orientação [C,3].
        """
        o = np.asarray(orientation_deg, dtype=float).reshape(-1, 3)
        rot = rotation_matrix(o[:, 0], o[:, 1] + self.params.extra_downtilt_deg, o[:, 2])  # [C,3,3]
        d_gcs = np.einsum("cij,ej->cei", rot, self.element_pos)  # [C,E,3]
        r = direction_vector(theta_deg, phi_deg)  # [C,...,3]
        lead = r.shape[:-1]
        r2 = r.reshape(lead[0], -1, 3)
        ph = np.einsum("cuk,cek->cue", r2, d_gcs).reshape(*lead, self.n_elements)
        return np.exp(2j * np.pi * ph)

    def field_gcs(self, theta_deg: Array, phi_deg: Array, orientation_deg: Array) -> tuple[Array, Array]:
        """(F_θ, F_φ) [...,E] in the GCS (√linear), polarization model ``pol_model`` (eq. A-7).

        PT-BR: (F_θ, F_φ) [...,E] no GCS (√linear), modelo de polarização ``pol_model`` (eq. A-7).
        """
        th_p, ph_p, psi = self._lcs(theta_deg, phi_deg, orientation_deg)
        a_lin = 10.0 ** (self.element_gain_db(th_p, ph_p) / 10.0)
        f_t, f_p = field_lcs(
            a_lin[..., None], th_p[..., None], ph_p[..., None], self.element_slant, self.params.pol_model
        )
        c, s = np.cos(np.radians(psi))[..., None], np.sin(np.radians(psi))[..., None]
        return c * f_t - s * f_p, s * f_t + c * f_p


def ue_isotropic_gain_db(shape: tuple[int, ...]) -> Array:
    """Isotropic UE antenna gain (0 dBi, TR 38.901 Tab. 7.8-1/7.8-2).

    PT-BR: Ganho de antena isotrópica do UE (0 dBi, TR 38.901 Tab. 7.8-1/7.8-2).
    """
    return np.zeros(shape)
