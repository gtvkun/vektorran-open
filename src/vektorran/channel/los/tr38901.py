"""LOS probability of TR 38.901 Table 7.4.2-1 (``docs/specs/pathloss_los.md`` §4.8).

``p_los`` uses the *outdoor* 2D distance ``d2D-out`` (the engine passes ``d2D − d2D-in``);
for InH the distance is the in-building 2D BS-UT distance of the link. ``sample`` decides
one state per (site, UE) so that co-sited sectors share it (§7.5 step 2/4); by default the draw
is keyed by (site, UE index) and stays fixed under mobility (``draw``: hash / spatial / rng, see
:mod:`vektorran.channel.los.consistent`).
``tr38901`` uses the model of ``SystemInfo.scenario`` (interfaces v1.1) or its ``scenario`` param.

PT-BR: Probabilidade de LOS da TR 38.901 Tabela 7.4.2-1 (``docs/specs/pathloss_los.md`` §4.8).

``p_los`` usa a distância 2D *externa* ``d2D-out`` (o motor passa ``d2D − d2D-in``); para InH a distância é a
distância 2D BS-UT do enlace dentro do prédio. ``sample`` decide um estado por (sítio, UE) para que setores
co-localizados o compartilhem (§7.5 passo 2/4); por padrão o sorteio é indexado por (sítio, índice do UE) e
fica fixo sob mobilidade (``draw``: hash / spatial / rng, ver :mod:`vektorran.channel.los.consistent`).
``tr38901`` usa o modelo de ``SystemInfo.scenario`` (interfaces v1.1) ou o seu parâmetro ``scenario``.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field

from vektorran.channel import scenario as _scn
from vektorran.channel.los.consistent import ConsistentLosMixin, LosParams
from vektorran.core.registry import register

Array = np.ndarray

_REF = "3GPP TR 38.901 V17.0.0 §7.4.2, Table 7.4.2-1 (LOS probability)"
_REF_DRAW = "3GPP TR 38.901 V17.0.0 §7.5 steps 2 and 4 (LOS state per link; co-sited sectors share LSPs)"
_REF_SC = "3GPP TR 38.901 V17.0.0 §7.6.3.3, Tab. 7.6.3.1-2 (spatially consistent / soft LOS state)"


def p_los_rma(d2d_out: Array) -> Array:
    """Eq. (P-21).

    PT-BR: Eq. (P-21).
    """
    d = np.asarray(d2d_out, dtype=float)
    return np.where(d <= 10.0, 1.0, np.exp(-(d - 10.0) / 1000.0))


def p_los_umi(d2d_out: Array) -> Array:
    """Eq. (P-22), UMi-Street Canyon.

    PT-BR: Eq. (P-22), UMi-Street Canyon.
    """
    d = np.maximum(np.asarray(d2d_out, dtype=float), 1e-9)
    far = 18.0 / d + np.exp(-d / 36.0) * (1.0 - 18.0 / d)
    return np.where(d <= 18.0, 1.0, far)


def c_prime_uma(h_ut_m: Array) -> Array:
    """C'(h_UT) of eq. (P-23): 0 for h_UT <= 13 m, ((h_UT − 13)/10)^1.5 up to 23 m (clipped).

    PT-BR: C'(h_UT) da eq. (P-23): 0 para h_UT <= 13 m, ((h_UT − 13)/10)^1.5 até 23 m (saturado).
    """
    h = np.clip(np.asarray(h_ut_m, dtype=float), 13.0, 23.0)
    return ((h - 13.0) / 10.0) ** 1.5


def p_los_uma(d2d_out: Array, h_ut_m: Array) -> Array:
    """Eq. (P-23); ``h_ut_m`` broadcastable to ``d2d_out``.

    PT-BR: Eq. (P-23); ``h_ut_m`` difundível para ``d2d_out``.
    """
    d = np.maximum(np.asarray(d2d_out, dtype=float), 1e-9)
    base = 18.0 / d + np.exp(-d / 63.0) * (1.0 - 18.0 / d)
    corr = 1.0 + c_prime_uma(h_ut_m) * 1.25 * (d / 100.0) ** 3 * np.exp(-d / 150.0)
    return np.where(d <= 18.0, 1.0, np.clip(base * corr, 0.0, 1.0))


def p_los_inh_mixed(d2d: Array) -> Array:
    """Eq. (P-24), InH-Mixed office.

    PT-BR: Eq. (P-24), escritório misto InH.
    """
    d = np.asarray(d2d, dtype=float)
    return np.where(d <= 1.2, 1.0, np.where(d < 6.5, np.exp(-(d - 1.2) / 4.7), np.exp(-(d - 6.5) / 32.6) * 0.32))


def p_los_inh_open(d2d: Array) -> Array:
    """Eq. (P-25), InH-Open office (note the jump at 49 m, a property of the standard).

    PT-BR: Eq. (P-25), escritório aberto InH (note o salto em 49 m, uma propriedade da norma).
    """
    d = np.asarray(d2d, dtype=float)
    return np.where(d <= 5.0, 1.0, np.where(d <= 49.0, np.exp(-(d - 5.0) / 70.8), np.exp(-(d - 49.0) / 211.7) * 0.54))


def sample_site_shared(prob: Array, rng: np.random.Generator, cell_site: Array | None) -> Array:
    """One U(0,1) per (site, UE): ``los = U[site(c), u] < prob[c, u]`` (co-sited cells agree).

    PT-BR: Um U(0,1) por (sítio, UE): ``los = U[site(c), u] < prob[c, u]`` (células co-localizadas concordam).
    """
    prob = np.asarray(prob, dtype=float)
    n_c, n_u = prob.shape
    if cell_site is None or np.shape(cell_site) != (n_c,):
        site_idx = np.arange(n_c)
    else:
        _, site_idx = np.unique(np.asarray(cell_site), return_inverse=True)
        site_idx = site_idx.ravel()
    u = rng.random((int(np.max(site_idx)) + 1 if n_c else 0, n_u))
    return u[site_idx] < prob


class _LosBase(ConsistentLosMixin):
    """LOS probability + consistent draw (``sample``/``soft_los`` of :mod:`.consistent`).

    PT-BR: Probabilidade de LOS + sorteio consistente (``sample``/``soft_los`` de :mod:`.consistent`).
    """

    Params = LosParams

    def p_los(self, d2d_m: Array, h_bs_m: Array, h_ut_m: Array, indoor: Array) -> Array:
        raise NotImplementedError


@register(
    "los",
    "uma",
    summary="TR 38.901 UMa LOS probability (Tab. 7.4.2-1, with the h_UT term C'(h_UT)); site-shared draw.",
    summary_pt=(
        "Probabilidade de LOS do TR 38.901 UMa (Tabela 7.4.2-1, com o termo de h_UT "
        "C'(h_UT)); sorteio compartilhado por site."
    ),
    references=[_REF, _REF_DRAW, _REF_SC],
    status="tested",
    author="VektorRAN contributors",
)
class LosUma(_LosBase):
    """UMa LOS probability.

    PT-BR: Probabilidade de LOS UMa.
    """

    _scenario = "uma"

    def p_los(self, d2d_m: Array, h_bs_m: Array, h_ut_m: Array, indoor: Array) -> Array:
        return p_los_uma(d2d_m, np.asarray(h_ut_m, dtype=float)[None, :])


@register(
    "los",
    "umi",
    summary="TR 38.901 UMi-Street Canyon LOS probability (Tab. 7.4.2-1); site-shared draw.",
    summary_pt=(
        "Probabilidade de LOS do TR 38.901 UMi-Street Canyon (Tabela 7.4.2-1); sorteio compartilhado por site."
    ),
    references=[_REF, _REF_DRAW, _REF_SC],
    status="tested",
    author="VektorRAN contributors",
)
class LosUmi(_LosBase):
    """UMi-Street Canyon LOS probability.

    PT-BR: Probabilidade de LOS UMi-Street Canyon.
    """

    _scenario = "umi"

    def p_los(self, d2d_m: Array, h_bs_m: Array, h_ut_m: Array, indoor: Array) -> Array:
        return p_los_umi(d2d_m)


@register(
    "los",
    "rma",
    summary="TR 38.901 RMa LOS probability (Tab. 7.4.2-1); site-shared draw.",
    summary_pt=("Probabilidade de LOS do TR 38.901 RMa (Tabela 7.4.2-1); sorteio compartilhado por site."),
    references=[_REF, _REF_DRAW, _REF_SC],
    status="tested",
    author="VektorRAN contributors",
)
class LosRma(_LosBase):
    """RMa LOS probability.

    PT-BR: Probabilidade de LOS RMa.
    """

    _scenario = "rma"

    def p_los(self, d2d_m: Array, h_bs_m: Array, h_ut_m: Array, indoor: Array) -> Array:
        return p_los_rma(d2d_m)


@register(
    "los",
    "inh_office",
    summary="TR 38.901 InH-Office LOS probability, mixed or open office (Tab. 7.4.2-1); site-shared draw.",
    summary_pt=(
        "Probabilidade de LOS do TR 38.901 InH-Office, escritório misto ou aberto (Tabela "
        "7.4.2-1); sorteio compartilhado por site."
    ),
    references=[_REF, _REF_DRAW, _REF_SC],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"variant": "open"}],
)
class LosInhOffice(_LosBase):
    """InH-Office (mixed/open) LOS probability.

    PT-BR: Probabilidade de LOS InH-Office (misto/aberto).
    """

    _scenario = "inh_office"

    class Params(LosParams):
        variant: Literal["mixed", "open"] = Field(
            "mixed",
            description="Office type (Tab. 7.4.2-1).",
            json_schema_extra={"description_pt": "Tipo de escritório (Tabela 7.4.2-1)."},
        )

    params: Params

    def p_los(self, d2d_m: Array, h_bs_m: Array, h_ut_m: Array, indoor: Array) -> Array:
        return p_los_inh_open(d2d_m) if self.params.variant == "open" else p_los_inh_mixed(d2d_m)


@register(
    "los",
    "tr38901",
    summary="TR 38.901 LOS probability of the run's scenario (SystemInfo.scenario: uma/umi/rma/inh_office).",
    summary_pt=(
        "Probabilidade de LOS do TR 38.901 para o cenário da execução (SystemInfo.scenario: uma/umi/rma/inh_office)."
    ),
    description="Dispatches to uma / umi / rma / inh_office; the `scenario` parameter overrides SystemInfo.scenario.",
    references=[_REF, _REF_DRAW, _REF_SC],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"scenario": "umi"}, {"scenario": "inh_office", "variant": "open"}, {"draw": "spatial"}],
)
class LosTr38901(_LosBase):
    """Scenario-dispatching TR 38.901 LOS probability.

    PT-BR: Probabilidade de LOS da TR 38.901 com despacho por cenário.
    """

    class Params(LosParams):
        scenario: _scn.Scenario | None = Field(
            None,
            description="Override SystemInfo.scenario (None = use it).",
            json_schema_extra={"description_pt": "Substitui SystemInfo.scenario (None = usá-lo)."},
        )
        variant: Literal["mixed", "open"] = Field(
            "mixed",
            description="InH office type (Tab. 7.4.2-1).",
            json_schema_extra={"description_pt": "Tipo de escritório InH (Tabela 7.4.2-1)."},
        )

    params: Params

    def p_los(self, d2d_m: Array, h_bs_m: Array, h_ut_m: Array, indoor: Array) -> Array:
        sc = _scn.resolve(self.params.scenario, self.info)
        if sc == "uma":
            return p_los_uma(d2d_m, np.asarray(h_ut_m, dtype=float)[None, :])
        if sc == "umi":
            return p_los_umi(d2d_m)
        if sc == "rma":
            return p_los_rma(d2d_m)
        if sc == "inh_office":
            return p_los_inh_open(d2d_m) if self.params.variant == "open" else p_los_inh_mixed(d2d_m)
        raise ValueError(f"los/tr38901: no TR 38.901 LOS model for scenario {sc!r}")
