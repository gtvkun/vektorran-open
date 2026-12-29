"""TR 38.901 pathloss models, Table 7.4.1-1 (``docs/specs/pathloss_los.md`` §4.1–4.6, 4.11).

Units: distances in m, ``fc`` in GHz in the PL formulas and in Hz in the breakpoint distances
(Tab. 7.4.1-1 notes 1, 5, 6). ``compute`` returns ``PL_b + L_O2I`` (shadow fading excluded).

* Distances below ``d2d_min_m`` are clamped and d3D recomputed (§4.1, implementation choice);
  beyond the validity range the formulas are extrapolated.
* UMa: the effective environment height h_E is 1 m with probability 1/(1 + C(d2D, h_UT)) and
  otherwise uniform on {12, 15, …, h_UT − 1.5} m (note 1), drawn independently per (site, UE)
  (co-sited sectors share it); without ``rng`` h_E = 1 m.
* Random parts (h_E per (site, UE), O2I N(0, σ_P²) per UE) use a stateless hash RNG keyed by
  (seed, site, global UE index) — interfaces v1.1 ``ue_idx``/``cell_site`` — so they stay fixed
  when the large scale of a UE is recomputed (mobility, partial updates). The seed is drawn
  once from the ``rng`` of the first call.
* ``tr38901`` dispatches to the model of ``SystemInfo.scenario`` (or its ``scenario`` param).
* NLOS = max(PL_LOS, PL'_NLOS) (the "optional" NLOS formulas are used as given).
* O2I (:mod:`.o2i`) is added per UE for ``indoor`` (building) and ``in_car`` UEs.

PT-BR: Modelos de perda de percurso da TR 38.901, Tabela 7.4.1-1 (``docs/specs/pathloss_los.md`` §4.1–4.6, 4.11).

Unidades: distâncias em m, ``fc`` em GHz nas fórmulas de PL e em Hz nas distâncias de breakpoint
(Tab. 7.4.1-1 notas 1, 5, 6). ``compute`` retorna ``PL_b + L_O2I`` (sombreamento excluído).

* Distâncias abaixo de ``d2d_min_m`` são saturadas e d3D recalculada (§4.1, escolha de implementação); além da
  faixa de validade as fórmulas são extrapoladas.
* UMa: a altura efetiva do ambiente h_E é 1 m com probabilidade 1/(1 + C(d2D, h_UT)) e, caso contrário,
  uniforme em {12, 15, …, h_UT − 1.5} m (nota 1), sorteada independentemente por (sítio, UE) (setores
  co-localizados a compartilham); sem ``rng`` h_E = 1 m.
* As partes aleatórias (h_E por (sítio, UE), O2I N(0, σ_P²) por UE) usam um RNG por hash sem estado indexado por
  (semente, sítio, índice global do UE) — ``ue_idx``/``cell_site`` das interfaces v1.1 — de modo que ficam
  fixas quando a larga escala de um UE é recalculada (mobilidade, atualizações parciais). A semente é
  sorteada uma vez do ``rng`` da primeira chamada.
* ``tr38901`` despacha para o modelo de ``SystemInfo.scenario`` (ou do seu parâmetro ``scenario``).
* NLOS = max(PL_LOS, PL'_NLOS) (as fórmulas NLOS "opcionais" são usadas como dadas).
* O2I (:mod:`.o2i`) é somada por UE para UEs ``indoor`` (prédio) e ``in_car``.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field

from vektorran.channel import scenario as _scn
from vektorran.channel.pathloss.o2i import o2i_loss_db
from vektorran.channel.shadowing.fields import hash_normal, hash_uniform
from vektorran.core.component import Component, ParamsModel
from vektorran.core.registry import register

Array = np.ndarray

C_MPS = 3.0e8  # Tab. 7.4.1-1 note 1 / PT: Tab. 7.4.1-1 nota 1
_SALT_HE1, _SALT_HE2, _SALT_O2I = 301, 302, 303


class _LinkKeys:
    """Hash-RNG keys of the [C,U] block being computed: seed, site [C], global UE index [U].

    PT-BR: Chaves de RNG por hash do bloco [C,U] sendo calculado: semente, sítio [C], índice global do UE [U].
    """

    def __init__(self, seed: int, site: Array, ue_idx: Array):
        self.seed = seed
        self.site = np.asarray(site, dtype=np.int64)
        self.ue = np.asarray(ue_idx, dtype=np.int64)

    def uniform(self, salt: int) -> Array:
        """U(0,1) [C,U], identical for co-sited cells.

        PT-BR: U(0,1) [C,U], idêntico para células co-localizadas.
        """
        return hash_uniform(self.seed, salt, self.site[:, None] + 1, self.ue[None, :])

    def normal_ue(self, salt: int) -> Array:
        """N(0,1) [U] per UE.

        PT-BR: N(0,1) [U] por UE.
        """
        return hash_normal(self.seed, salt, self.ue)


_REF_PL = "3GPP TR 38.901 V17.0.0 §7.4.1, Table 7.4.1-1 and notes 1-6"
_REF_O2I = "3GPP TR 38.901 V17.0.0 §7.4.3, eq. 7.4-2..7.4-4, Tables 7.4.3-1/2/3"
_REF_SF = "3GPP TR 38.901 V17.0.0 Table 7.5-6 (O2I shadow fading 7 dB UMa/UMi, 8 dB RMa)"


# ----------------------------------------------------------------------------- formulas / fórmulas
def breakpoint_uma_umi_m(h_bs_m: Array, h_ut_m: Array, fc_ghz: float, h_e_m: Array | float = 1.0) -> Array:
    """d'_BP = 4 h'_BS h'_UT fc / c with h' = h − h_E (eq. P-2, fc in Hz).

    PT-BR: d'_BP = 4 h'_BS h'_UT fc / c com h' = h − h_E (eq. P-2, fc em Hz).
    """
    return 4.0 * (np.asarray(h_bs_m) - h_e_m) * (np.asarray(h_ut_m) - h_e_m) * fc_ghz * 1e9 / C_MPS


def breakpoint_rma_m(h_bs_m: Array | float, h_ut_m: Array | float, fc_ghz: float) -> Array:
    """d_BP = 2π h_BS h_UT fc / c (eq. P-3, fc in Hz).

    PT-BR: d_BP = 2π h_BS h_UT fc / c (eq. P-3, fc em Hz).
    """
    return 2.0 * np.pi * np.asarray(h_bs_m) * np.asarray(h_ut_m) * fc_ghz * 1e9 / C_MPS


def uma_c(d2d_m: Array, h_ut_m: Array) -> Array:
    """C(d2D, h_UT) of eqs. (P-4)/(P-5).

    PT-BR: C(d2D, h_UT) das eqs. (P-4)/(P-5).
    """
    d = np.asarray(d2d_m, dtype=float)
    h = np.asarray(h_ut_m, dtype=float)
    g = np.where(d <= 18.0, 0.0, 1.25 * (d / 100.0) ** 3 * np.exp(-d / 150.0))
    return np.where(h < 13.0, 0.0, ((np.clip(h, 13.0, 23.0) - 13.0) / 10.0) ** 1.5 * g)


def uma_los_db(d2d: Array, d3d: Array, h_bs: Array, h_ut: Array, fc_ghz: float, h_e: Array | float = 1.0) -> Array:
    """Eqs. (P-6)/(P-7).

    PT-BR: Eqs. (P-6)/(P-7).
    """
    dbp = breakpoint_uma_umi_m(h_bs, h_ut, fc_ghz, h_e)
    lf = 20.0 * np.log10(fc_ghz)
    pl1 = 28.0 + 22.0 * np.log10(d3d) + lf
    pl2 = 28.0 + 40.0 * np.log10(d3d) + lf - 9.0 * np.log10(dbp**2 + (h_bs - h_ut) ** 2)
    return np.where(d2d <= dbp, pl1, pl2)


def uma_nlos_prime_db(d3d: Array, h_ut: Array, fc_ghz: float) -> Array:
    """Eq. (P-8).

    PT-BR: Eq. (P-8).
    """
    return 13.54 + 39.08 * np.log10(d3d) + 20.0 * np.log10(fc_ghz) - 0.6 * (h_ut - 1.5)


def umi_los_db(d2d: Array, d3d: Array, h_bs: Array, h_ut: Array, fc_ghz: float) -> Array:
    """Eqs. (P-10)/(P-11), h_E = 1 m.

    PT-BR: Eqs. (P-10)/(P-11), h_E = 1 m.
    """
    dbp = breakpoint_uma_umi_m(h_bs, h_ut, fc_ghz, 1.0)
    lf = 20.0 * np.log10(fc_ghz)
    pl1 = 32.4 + 21.0 * np.log10(d3d) + lf
    pl2 = 32.4 + 40.0 * np.log10(d3d) + lf - 9.5 * np.log10(dbp**2 + (h_bs - h_ut) ** 2)
    return np.where(d2d <= dbp, pl1, pl2)


def umi_nlos_prime_db(d3d: Array, h_ut: Array, fc_ghz: float) -> Array:
    """Eq. (P-12).

    PT-BR: Eq. (P-12).
    """
    return 35.3 * np.log10(d3d) + 22.4 + 21.3 * np.log10(fc_ghz) - 0.3 * (h_ut - 1.5)


def _rma_pl1(d: Array, fc_ghz: float, h: float) -> Array:
    """Eq. (P-14).

    PT-BR: Eq. (P-14).
    """
    return (
        20.0 * np.log10(40.0 * np.pi * d * fc_ghz / 3.0)
        + min(0.03 * h**1.72, 10.0) * np.log10(d)
        - min(0.044 * h**1.72, 14.77)
        + 0.002 * np.log10(h) * d
    )


def rma_los_db(d2d: Array, d3d: Array, h_bs: Array, h_ut: Array, fc_ghz: float, h: float = 5.0) -> Array:
    """Eqs. (P-14)/(P-15); PL1 evaluated at d = d_BP literally (``pathloss_los.md`` §4.5).

    PT-BR: Eqs. (P-14)/(P-15); PL1 avaliada em d = d_BP literalmente (``pathloss_los.md`` §4.5).
    """
    dbp = breakpoint_rma_m(h_bs, h_ut, fc_ghz)
    pl1 = _rma_pl1(d3d, fc_ghz, h)
    pl2 = _rma_pl1(dbp, fc_ghz, h) + 40.0 * np.log10(d3d / dbp)
    return np.where(d2d <= dbp, pl1, pl2)


def rma_nlos_prime_db(d3d: Array, h_bs: Array, h_ut: Array, fc_ghz: float, h: float = 5.0, w: float = 20.0) -> Array:
    """Eq. (P-16).

    PT-BR: Eq. (P-16).
    """
    lb = np.log10(h_bs)
    return (
        161.04
        - 7.1 * np.log10(w)
        + 7.5 * np.log10(h)
        - (24.37 - 3.7 * (h / h_bs) ** 2) * lb
        + (43.42 - 3.1 * lb) * (np.log10(d3d) - 3.0)
        + 20.0 * np.log10(fc_ghz)
        - (3.2 * np.log10(11.75 * h_ut) ** 2 - 4.97)
    )


def inh_los_db(d3d: Array, fc_ghz: float) -> Array:
    """Eq. (P-17).

    PT-BR: Eq. (P-17).
    """
    return 32.4 + 17.3 * np.log10(d3d) + 20.0 * np.log10(fc_ghz)


def inh_nlos_prime_db(d3d: Array, fc_ghz: float) -> Array:
    """Eq. (P-18).

    PT-BR: Eq. (P-18).
    """
    return 38.3 * np.log10(d3d) + 17.30 + 24.9 * np.log10(fc_ghz)


def optional_nlos_db(d3d: Array, fc_ghz: float, slope: float) -> Array:
    """Optional NLOS models (P-9, P-13, P-19): 32.4 + 20log10(fc) + slope·log10(d3D).

    PT-BR: Modelos NLOS opcionais (P-9, P-13, P-19): 32.4 + 20log10(fc) + inclinação·log10(d3D).
    """
    return 32.4 + 20.0 * np.log10(fc_ghz) + slope * np.log10(d3d)


# ----------------------------------------------------------------------------- base class / classe base
class _PathlossParams(ParamsModel):
    d2d_min_m: float = Field(
        10.0,
        ge=0,
        description="d2D clamped to this minimum (validity range).",
        json_schema_extra={
            "unit": "m",
            "description_pt": "d2D limitado inferiormente a este mínimo (faixa de validade).",
        },
    )
    o2i_model: Literal["38901", "tr36873"] = Field(
        "38901",
        description="Building O2I: Tab. 7.4.3-2 low/high loss, or TR 36.873 compatible (Tab. 7.4.3-3).",
        json_schema_extra={
            "description_pt": (
                "O2I de edificação: baixa/alta perda da Tabela 7.4.3-2, ou compatível com o TR 36.873 (Tabela 7.4.3-3)."
            )
        },
    )
    car_mu_db: float = Field(
        9.0,
        description="Car penetration loss mean (20 dB: metallized windows).",
        json_schema_extra={
            "unit": "dB",
            "description_pt": "Média da perda de penetração em veículo (20 dB: janelas metalizadas).",
        },
    )
    car_sigma_db: float = Field(
        5.0,
        ge=0,
        description="Car penetration loss std.",
        json_schema_extra={"unit": "dB", "description_pt": "Desvio-padrão da perda de penetração em veículo."},
    )
    o2i_sigma_from_lsp: bool = Field(
        True,
        description=(
            "sigma_sf_db for O2I UEs from Tab. 7.5-6 (7 dB UMa/UMi, 8 dB RMa), as the shadowing kinds draw it; "
            "False = Tab. 7.4.1-1 by the LOS state of the outdoor part (docs/standards_check.md item 44)."
        ),
        json_schema_extra={
            "description_pt": (
                "sigma_sf_db para UEs O2I a partir da Tabela 7.5-6 (7 dB UMa/UMi, 8 dB RMa), como "
                "os tipos de sombreamento o sorteiam; False = Tabela 7.4.1-1 pelo estado LOS da "
                "parte externa (docs/standards_check.md item 44)."
            )
        },
    )


class _Tr38901Pathloss(Component):
    """Common clamp / O2I / sigma handling; subclasses implement ``_pl_b`` and ``_sigma``.

    PT-BR: Tratamento comum de saturação / O2I / sigma; as subclasses implementam ``_pl_b`` e ``_sigma``.
    """

    params: _PathlossParams
    _seed: int | None

    Params = _PathlossParams
    allow_high_loss = True
    sigma_o2i_db: float | None = 7.0

    def compute(
        self,
        d2d_m: Array,
        d3d_m: Array,
        h_bs_m: Array,
        h_ut_m: Array,
        fc_ghz: float,
        los: Array,
        *,
        rng: np.random.Generator | None = None,
        indoor: Array | None = None,
        d2d_in_m: Array | None = None,
        o2i_high_loss: Array | None = None,
        in_car: Array | None = None,
        ue_idx: Array | None = None,
        cell_site: Array | None = None,
    ) -> Array:
        d2d_raw = np.asarray(d2d_m, dtype=float)
        h_bs = np.asarray(h_bs_m, dtype=float).reshape(-1, 1)
        h_ut = np.asarray(h_ut_m, dtype=float).reshape(1, -1)
        d2d, d3d = self._clamp(d2d_raw, np.asarray(d3d_m, dtype=float), h_bs, h_ut)
        los = np.asarray(los, dtype=bool)
        keys = self._keys(d2d.shape, rng, ue_idx, cell_site)
        pl = self._pl_b(d2d, d3d, h_bs, h_ut, float(fc_ghz), los, keys)
        if indoor is not None or in_car is not None:
            p = self.params
            o2i = o2i_loss_db(
                float(fc_ghz),
                d2d_in_m,
                o2i_high_loss,
                in_car,
                indoor,
                None,
                model=p.o2i_model,
                car_mu_db=p.car_mu_db,
                car_sigma_db=p.car_sigma_db,
                allow_high_loss=self.allow_high_loss,
                z=None if keys is None else keys.normal_ue(_SALT_O2I),
            )
            if o2i.size:  # [U] per UE or [C,U] per link (o2i_draw: link) / PT: [U] por UE ou [C,U] por enlace
                pl = pl + (o2i if o2i.ndim == 2 else o2i[None, :])
        return pl

    def _keys(
        self, shape: tuple[int, ...], rng: np.random.Generator | None, ue_idx: Array | None, cell_site: Array | None
    ) -> _LinkKeys | None:
        """Hash keys of this call (``None`` without ``rng``: deterministic means).

        PT-BR: Chaves de hash desta chamada (``None`` sem ``rng``: médias determinísticas).
        """
        if rng is None:
            return None
        seed = getattr(self, "_seed", None)
        if seed is None:
            seed = self._seed = int(rng.integers(0, 2**63 - 1))
        n_c, n_u = shape
        if cell_site is None:
            lay = self.layout
            cell_site = lay.channel_site() if lay is not None and np.shape(lay.cell_site) == (n_c,) else np.arange(n_c)
        idx = np.arange(n_u) if ue_idx is None else np.asarray(ue_idx)
        return _LinkKeys(seed, np.asarray(cell_site), idx)

    def reset(self, info) -> None:
        super().reset(info)
        self._seed = None

    def _clamp(self, d2d: Array, d3d: Array, h_bs: Array, h_ut: Array) -> tuple[Array, Array]:
        dmin = self.params.d2d_min_m
        low = d2d < dmin
        if not np.any(low):
            return d2d, d3d
        d2c = np.maximum(d2d, dmin)
        return d2c, np.where(low, np.sqrt(d2c**2 + (h_bs - h_ut) ** 2), d3d)

    def _pl_b(
        self, d2d: Array, d3d: Array, h_bs: Array, h_ut: Array, fc: float, los: Array, keys: _LinkKeys | None
    ) -> Array:
        raise NotImplementedError

    # ---------------------------------------------------------------- shadow fading std / desvio-padrão do sombreamento
    def sigma_sf_db(
        self,
        d2d_m: Array,
        los: Array,
        indoor: Array | None = None,
        *,
        h_bs_m: Array | None = None,
        h_ut_m: Array | None = None,
        fc_ghz: float | None = None,
    ) -> Array:
        """σ_SF [C,U] (Tab. 7.4.1-1; O2I UEs: Tab. 7.5-6 if ``o2i_sigma_from_lsp`` (default, the
        value the shadowing kinds draw; not InH), 7 dB for ``o2i_model='tr36873'`` per Tab. 7.4.3-3
        (UMa/UMi only, the scenarios of that table)). This is the shadow-fading σ only: the random part of
        the O2I penetration loss (σ_P = 4.4 / 6.5 dB low / high loss, Tab. 7.4.3-2; 5 dB in car) is drawn
        separately by ``o2i_loss_db``, so the total spread of an O2I link is √(σ_SF² + σ_P²).

        PT-BR: σ_SF [C,U] (Tab. 7.4.1-1; UEs O2I: Tab. 7.5-6 se ``o2i_sigma_from_lsp`` (padrão, o valor que os
        kinds de sombreamento sorteiam; não InH), 7 dB para ``o2i_model='tr36873'`` conforme a Tab. 7.4.3-3 (apenas
        UMa/UMi, os cenários dessa tabela)). É apenas o σ do sombreamento: a parte aleatória da perda de penetração O2I
        (σ_P = 4,4 / 6,5 dB baixa / alta perda, Tab. 7.4.3-2; 5 dB em carro) é sorteada à parte por ``o2i_loss_db``,
        então o espalhamento total de um enlace O2I é √(σ_SF² + σ_P²).
        """
        d2d = np.asarray(d2d_m, dtype=float)
        los = np.broadcast_to(np.asarray(los, dtype=bool), d2d.shape)
        sig = self._sigma(d2d, los, h_bs_m, h_ut_m, fc_ghz)
        if indoor is not None:
            ind = np.asarray(indoor, dtype=bool)[None, :]
            # InH has no O2I state; the TR 36.873 option (Tab. 7.4.3-3) covers UMa/UMi only
            # PT: o InH não tem estado O2I; a opção TR 36.873 (Tab. 7.4.3-3) cobre apenas UMa/UMi
            if self.sigma_o2i_db is not None:
                if self.params.o2i_model == "tr36873" and self.allow_high_loss:
                    sig = np.where(ind, 7.0, sig)
                elif self.params.o2i_sigma_from_lsp:
                    sig = np.where(ind, self.sigma_o2i_db, sig)
        return np.broadcast_to(sig, d2d.shape).astype(float)

    def _sigma(self, d2d: Array, los: Array, h_bs: Array | None, h_ut: Array | None, fc: float | None) -> Array:
        raise NotImplementedError

    def _fc(self, fc_ghz: float | None) -> float:
        if fc_ghz is not None:
            return float(fc_ghz)
        return float(self.info.fc_ghz) if self.info is not None else 3.5


# ----------------------------------------------------------------------------- UMa
@register(
    "pathloss",
    "uma",
    summary="TR 38.901 UMa pathloss (LOS with breakpoint and random h_E, NLOS = max(LOS, NLOS')) + O2I.",
    summary_pt=(
        "Perda de percurso do TR 38.901 UMa (LOS com breakpoint e h_E aleatório, NLOS = max(LOS, NLOS')) + O2I."
    ),
    references=[_REF_PL, _REF_O2I, _REF_SF],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"o2i_model": "tr36873"}],
)
class PathlossUma(_Tr38901Pathloss):
    """UMa pathloss (Tab. 7.4.1-1).

    PT-BR: Perda de percurso UMa (Tab. 7.4.1-1).
    """

    class Params(_PathlossParams):
        pass

    params: Params

    nlos_optional = False

    def _h_e(self, d2d: Array, h_ut: Array, keys: _LinkKeys | None) -> Array | float:
        """Effective environment height per link (note 1), shared by co-sited cells and fixed
        per (site, UE) (hash RNG).

        PT-BR: Altura efetiva do ambiente por enlace (nota 1), compartilhada por células co-localizadas e fixa por
        (sítio, UE) (RNG por hash).
        """
        if keys is None or d2d.size == 0:
            return 1.0
        u1 = keys.uniform(_SALT_HE1)
        u2 = keys.uniform(_SALT_HE2)
        p1 = 1.0 / (1.0 + uma_c(d2d, h_ut))
        n_set = np.maximum(np.floor((np.broadcast_to(h_ut, d2d.shape) - 1.5 - 12.0) / 3.0 + 1e-9) + 1.0, 0.0)
        he = 12.0 + 3.0 * np.minimum(np.floor(u2 * n_set), np.maximum(n_set - 1.0, 0.0))
        return np.where((u1 < p1) | (n_set < 1.0), 1.0, he)

    def _pl_b(
        self, d2d: Array, d3d: Array, h_bs: Array, h_ut: Array, fc: float, los: Array, keys: _LinkKeys | None
    ) -> Array:
        h_e = self._h_e(d2d, h_ut, keys)
        pl_los = uma_los_db(d2d, d3d, h_bs, h_ut, fc, h_e)
        if self.nlos_optional:
            pl_nlos = optional_nlos_db(d3d, fc, 30.0)
        else:
            pl_nlos = np.maximum(pl_los, uma_nlos_prime_db(d3d, h_ut, fc))
        return np.where(los, pl_los, pl_nlos)

    def _sigma(self, d2d: Array, los: Array, h_bs: Array | None, h_ut: Array | None, fc: float | None) -> Array:
        return np.where(los, 4.0, 7.8 if self.nlos_optional else 6.0)


@register(
    "pathloss",
    "uma_optional",
    summary="TR 38.901 UMa pathloss with the optional NLOS formula (32.4 + 20log10 fc + 30log10 d3D, σ 7.8 dB).",
    summary_pt=(
        "Perda de percurso do TR 38.901 UMa com a fórmula NLOS opcional (32.4 + 20log10 fc + 30log10 d3D, σ 7.8 dB)."
    ),
    references=[_REF_PL, _REF_O2I],
    status="tested",
    author="VektorRAN contributors",
)
class PathlossUmaOptional(PathlossUma):
    """UMa pathloss, optional NLOS model.

    PT-BR: Perda de percurso UMa, modelo NLOS opcional.
    """

    nlos_optional = True


# ----------------------------------------------------------------------------- UMi
@register(
    "pathloss",
    "umi",
    summary="TR 38.901 UMi-Street Canyon pathloss (breakpoint with h_E = 1 m, NLOS = max(LOS, NLOS')) + O2I.",
    summary_pt=(
        "Perda de percurso do TR 38.901 UMi-Street Canyon (breakpoint com h_E = 1 m, NLOS = max(LOS, NLOS')) + O2I."
    ),
    references=[_REF_PL, _REF_O2I, _REF_SF],
    status="tested",
    author="VektorRAN contributors",
)
class PathlossUmi(_Tr38901Pathloss):
    """UMi-Street Canyon pathloss (Tab. 7.4.1-1).

    PT-BR: Perda de percurso UMi-Street Canyon (Tab. 7.4.1-1).
    """

    class Params(_PathlossParams):
        pass

    params: Params

    nlos_optional = False

    def _pl_b(
        self, d2d: Array, d3d: Array, h_bs: Array, h_ut: Array, fc: float, los: Array, keys: _LinkKeys | None
    ) -> Array:
        pl_los = umi_los_db(d2d, d3d, h_bs, h_ut, fc)
        if self.nlos_optional:
            pl_nlos = optional_nlos_db(d3d, fc, 31.9)
        else:
            pl_nlos = np.maximum(pl_los, umi_nlos_prime_db(d3d, h_ut, fc))
        return np.where(los, pl_los, pl_nlos)

    def _sigma(self, d2d: Array, los: Array, h_bs: Array | None, h_ut: Array | None, fc: float | None) -> Array:
        return np.where(los, 4.0, 8.2 if self.nlos_optional else 7.82)


@register(
    "pathloss",
    "umi_optional",
    summary="TR 38.901 UMi pathloss with the optional NLOS formula (32.4 + 20log10 fc + 31.9log10 d3D, σ 8.2 dB).",
    summary_pt=(
        "Perda de percurso do TR 38.901 UMi com a fórmula NLOS opcional (32.4 + 20log10 fc + 31.9log10 d3D, σ 8.2 dB)."
    ),
    references=[_REF_PL, _REF_O2I],
    status="tested",
    author="VektorRAN contributors",
)
class PathlossUmiOptional(PathlossUmi):
    """UMi pathloss, optional NLOS model.

    PT-BR: Perda de percurso UMi, modelo NLOS opcional.
    """

    nlos_optional = True


# ----------------------------------------------------------------------------- RMa
@register(
    "pathloss",
    "rma",
    summary="TR 38.901 RMa pathloss (LOS with breakpoint 2π h_BS h_UT fc/c, NLOS = max(LOS, NLOS')) + low-loss O2I.",
    summary_pt=(
        "Perda de percurso do TR 38.901 RMa (LOS com breakpoint 2π h_BS h_UT fc/c, NLOS = "
        "max(LOS, NLOS')) + O2I de baixa perda."
    ),
    references=[_REF_PL, _REF_O2I, _REF_SF],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"h_building_m": 10.0, "street_width_m": 30.0}],
)
class PathlossRma(_Tr38901Pathloss):
    """RMa pathloss (Tab. 7.4.1-1); only the low-loss O2I model applies (§7.4.3.1).

    PT-BR: Perda de percurso RMa (Tab. 7.4.1-1); apenas o modelo O2I de baixa perda se aplica (§7.4.3.1).
    """

    class Params(_PathlossParams):
        h_building_m: float = Field(
            5.0,
            ge=5,
            le=50,
            description="Average building height h.",
            json_schema_extra={"unit": "m", "description_pt": "Altura média das edificações h."},
        )
        street_width_m: float = Field(
            20.0,
            ge=5,
            le=50,
            description="Average street width W.",
            json_schema_extra={"unit": "m", "description_pt": "Largura média das ruas W."},
        )

    params: Params

    allow_high_loss = False
    sigma_o2i_db = 8.0

    def _pl_b(
        self, d2d: Array, d3d: Array, h_bs: Array, h_ut: Array, fc: float, los: Array, keys: _LinkKeys | None
    ) -> Array:
        p = self.params
        pl_los = rma_los_db(d2d, d3d, h_bs, h_ut, fc, p.h_building_m)
        pl_nlos = np.maximum(pl_los, rma_nlos_prime_db(d3d, h_bs, h_ut, fc, p.h_building_m, p.street_width_m))
        return np.where(los, pl_los, pl_nlos)

    def _sigma(self, d2d: Array, los: Array, h_bs: Array | None, h_ut: Array | None, fc: float | None) -> Array:
        hb = 35.0 if h_bs is None else np.asarray(h_bs, dtype=float).reshape(-1, 1)
        hu = 1.5 if h_ut is None else np.asarray(h_ut, dtype=float).reshape(1, -1)
        dbp = breakpoint_rma_m(hb, hu, self._fc(fc))
        return np.where(los, np.where(d2d <= dbp, 4.0, 6.0), 8.0)


# ----------------------------------------------------------------------------- InH
class _InhParams(_PathlossParams):
    d2d_min_m: float = Field(
        0.0,
        ge=0,
        description="d2D clamp (InH uses d3D >= d3d_min_m).",
        json_schema_extra={"unit": "m", "description_pt": "Limite de d2D (o InH usa d3D >= d3d_min_m)."},
    )
    d3d_min_m: float = Field(
        1.0,
        gt=0,
        description="d3D clamped to this minimum.",
        json_schema_extra={"unit": "m", "description_pt": "d3D limitado inferiormente a este mínimo."},
    )


@register(
    "pathloss",
    "inh_office",
    summary="TR 38.901 InH-Office pathloss (LOS 17.3log10 d3D, NLOS = max(LOS, NLOS')), 1 m <= d3D <= 150 m.",
    summary_pt=(
        "Perda de percurso do TR 38.901 InH-Office (LOS 17.3log10 d3D, NLOS = max(LOS, NLOS')), 1 m <= d3D <= 150 m."
    ),
    references=[_REF_PL],
    status="tested",
    author="VektorRAN contributors",
)
class PathlossInhOffice(_Tr38901Pathloss):
    """InH-Office pathloss (mixed and open office share the formula).

    PT-BR: Perda de percurso InH-Office (escritório misto e aberto compartilham a fórmula).
    """

    class Params(_InhParams):
        pass

    params: Params

    nlos_optional = False
    # InH has no O2I state (Tab. 7.5-6 has no O2I column for InH): σ_SF stays Tab. 7.4.1-1
    # PT: o InH não tem estado O2I (a Tab. 7.5-6 não tem coluna O2I para InH): σ_SF fica na Tab. 7.4.1-1
    sigma_o2i_db = None

    def _clamp(self, d2d: Array, d3d: Array, h_bs: Array, h_ut: Array) -> tuple[Array, Array]:
        d2d, d3d = super()._clamp(d2d, d3d, h_bs, h_ut)
        return d2d, np.maximum(d3d, self.params.d3d_min_m)

    def _pl_b(
        self, d2d: Array, d3d: Array, h_bs: Array, h_ut: Array, fc: float, los: Array, keys: _LinkKeys | None
    ) -> Array:
        pl_los = inh_los_db(d3d, fc)
        if self.nlos_optional:
            pl_nlos = optional_nlos_db(d3d, fc, 31.9)
        else:
            pl_nlos = np.maximum(pl_los, inh_nlos_prime_db(d3d, fc))
        return np.where(los, pl_los, pl_nlos)

    def _sigma(self, d2d: Array, los: Array, h_bs: Array | None, h_ut: Array | None, fc: float | None) -> Array:
        return np.where(los, 3.0, 8.29 if self.nlos_optional else 8.03)


@register(
    "pathloss",
    "inh_office_optional",
    summary="TR 38.901 InH-Office pathloss with the optional NLOS formula (31.9log10 d3D, σ 8.29 dB).",
    summary_pt=("Perda de percurso do TR 38.901 InH-Office com a fórmula NLOS opcional (31.9log10 d3D, σ 8.29 dB)."),
    references=[_REF_PL],
    status="tested",
    author="VektorRAN contributors",
)
class PathlossInhOfficeOptional(PathlossInhOffice):
    """InH-Office pathloss, optional NLOS model.

    PT-BR: Perda de percurso InH-Office, modelo NLOS opcional.
    """

    nlos_optional = True


# ----------------------------------------------------------------------------- dispatcher / despachante
_BY_SCENARIO: dict[str, tuple[type[_Tr38901Pathloss], type[_Tr38901Pathloss]]] = {
    "uma": (PathlossUma, PathlossUmaOptional),
    "umi": (PathlossUmi, PathlossUmiOptional),
    "rma": (PathlossRma, PathlossRma),
    "inh_office": (PathlossInhOffice, PathlossInhOfficeOptional),
}


@register(
    "pathloss",
    "tr38901",
    summary="TR 38.901 pathloss of the run's scenario (SystemInfo.scenario: uma/umi/rma/inh_office) + O2I.",
    summary_pt=(
        "Perda de percurso do TR 38.901 para o cenário da execução (SystemInfo.scenario: uma/umi/rma/inh_office) + O2I."
    ),
    description=(
        "Dispatches to uma / umi / rma / inh_office (or their *_optional NLOS variants with optional_nlos) "
        "according to SystemInfo.scenario (config channel.scenario, inferred from the deployment); the "
        "`scenario` parameter overrides it. Parameters left at None use the defaults of the selected model."
    ),
    references=[_REF_PL, _REF_O2I, _REF_SF],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"scenario": "umi"}, {"scenario": "rma"}, {"scenario": "uma", "optional_nlos": True}],
)
class PathlossTr38901(Component):
    """Scenario-dispatching TR 38.901 pathloss.

    PT-BR: Perda de percurso da TR 38.901 com despacho por cenário.
    """

    class Params(ParamsModel):
        scenario: _scn.Scenario | None = Field(
            None,
            description="Override SystemInfo.scenario (None = use it).",
            json_schema_extra={"description_pt": "Substitui SystemInfo.scenario (None = usá-lo)."},
        )
        optional_nlos: bool = Field(
            False,
            description="Use the optional NLOS formula (not for RMa).",
            json_schema_extra={"description_pt": "Usa a fórmula NLOS opcional (não para RMa)."},
        )
        d2d_min_m: float | None = Field(
            None,
            ge=0,
            description="d2D clamp (None = model default).",
            json_schema_extra={"unit": "m", "description_pt": "Limite de d2D (None = padrão do modelo)."},
        )
        o2i_model: Literal["38901", "tr36873"] = Field(
            "38901",
            description="Building O2I model.",
            json_schema_extra={"description_pt": "Modelo O2I de edificação."},
        )
        car_mu_db: float = Field(
            9.0,
            description="Car penetration loss mean.",
            json_schema_extra={"unit": "dB", "description_pt": "Média da perda de penetração em veículo."},
        )
        car_sigma_db: float = Field(
            5.0,
            ge=0,
            description="Car penetration loss std.",
            json_schema_extra={"unit": "dB", "description_pt": "Desvio-padrão da perda de penetração em veículo."},
        )
        o2i_sigma_from_lsp: bool = Field(
            True,
            description="O2I σ_SF from Tab. 7.5-6 (False: Tab. 7.4.1-1).",
            json_schema_extra={"description_pt": "σ_SF de O2I a partir da Tabela 7.5-6 (False: Tabela 7.4.1-1)."},
        )
        h_building_m: float = Field(
            5.0,
            ge=5,
            le=50,
            description="RMa building height.",
            json_schema_extra={"unit": "m", "description_pt": "Altura das edificações no RMa."},
        )
        street_width_m: float = Field(
            20.0,
            ge=5,
            le=50,
            description="RMa street width.",
            json_schema_extra={"unit": "m", "description_pt": "Largura das ruas no RMa."},
        )

    params: Params

    def _build(self, info: object) -> _Tr38901Pathloss:
        p = self.params
        sc = _scn.resolve(p.scenario, info)
        if sc not in _BY_SCENARIO:
            raise ValueError(f"pathloss/tr38901: no TR 38.901 pathloss for scenario {sc!r}")
        cls = _BY_SCENARIO[sc][1 if p.optional_nlos else 0]
        kw: dict[str, object] = {
            "o2i_model": p.o2i_model,
            "car_mu_db": p.car_mu_db,
            "car_sigma_db": p.car_sigma_db,
            "o2i_sigma_from_lsp": p.o2i_sigma_from_lsp,
        }
        if p.d2d_min_m is not None:
            kw["d2d_min_m"] = p.d2d_min_m
        if sc == "rma":
            kw.update(h_building_m=p.h_building_m, street_width_m=p.street_width_m)
        return cls(kw)

    def bind(self, layout) -> None:
        super().bind(layout)
        self.model: _Tr38901Pathloss = self._build(self.info)
        self.model.bind(layout)

    def reset(self, info) -> None:
        super().reset(info)
        self.model = self._build(info)
        if self.layout is not None:
            self.model.bind(self.layout)
        self.model.reset(info)

    @property
    def scenario(self) -> str:
        return _scn.resolve(self.params.scenario, self.info)

    def compute(self, *args, **kwargs) -> Array:
        return self.model.compute(*args, **kwargs)

    def sigma_sf_db(self, *args, **kwargs) -> Array:
        return self.model.sigma_sf_db(*args, **kwargs)
