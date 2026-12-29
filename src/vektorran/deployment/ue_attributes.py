"""Per-UE drop attributes shared by the deployments (``deployment.md`` §4.4–4.6).

Draw order (part of the reproducibility contract, ``deployment.md`` §5 step 4), after the
horizontal positions: indoor/in-car → floor/height → d2D-in → building type (O2I loss).
Every random variable is drawn for *all* UEs (common random numbers), then masked.

PT-BR: Atributos de realização por UE compartilhados pelas implantações (``deployment.md`` §4.4–4.6).

Ordem dos sorteios (parte do contrato de reprodutibilidade, ``deployment.md`` §5 passo 4), após as posições
horizontais: indoor/no carro → andar/altura → d2D-in → tipo de prédio (perda O2I). Toda variável aleatória é
sorteada para *todos* os UEs (números aleatórios comuns) e depois mascarada.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from vektorran.core.component import ParamsModel

Array = np.ndarray

FLOOR_HEIGHT_M = 3.0  # TR 36.873 Table 6-1: h_UT = 3 (n_fl - 1) + 1.5 m
# PT: TR 36.873 Tabela 6-1: h_UT = 3 (n_fl - 1) + 1.5 m


class UeAttributeParams(ParamsModel):
    """UE indoor/in-car/height/O2I parameters (mixed into the deployment ``Params``).

    PT-BR: Parâmetros de UE indoor/no carro/altura/O2I (misturados nos ``Params`` da implantação).
    """

    indoor_ratio: float = Field(
        0.8,
        ge=0,
        le=1,
        description="Fraction of indoor UEs (TR 38.901 Tab. 7.2-1: 80 %).",
        json_schema_extra={"unit": "-", "description_pt": "Fração de UEs indoor (TR 38.901 Tabela 7.2-1: 80 %)."},
    )
    in_car_ratio: float = Field(
        0.0,
        ge=0,
        le=1,
        description="Fraction of in-car UEs (TR 38.901 Tab. 7.2-3, RMa: 50 %).",
        json_schema_extra={
            "unit": "-",
            "description_pt": "Fração de UEs em veículo (TR 38.901 Tabela 7.2-3, RMa: 50 %).",
        },
    )
    o2i_high_loss_ratio: float = Field(
        0.5,
        ge=0,
        le=1,
        description="Fraction of indoor UEs in high-loss buildings (TR 38.901 Tab. 7.8-1).",
        json_schema_extra={
            "unit": "-",
            "description_pt": "Fração de UEs indoor em edifícios de alta perda (TR 38.901 Tabela 7.8-1).",
        },
    )
    ue_height_model: Literal["fixed", "tr36873_floors"] = Field(
        "tr36873_floors",
        description="Indoor UE height: fixed h_ut_m or floors per TR 36.873 Tab. 6-1 (eq. D-6).",
        json_schema_extra={
            "description_pt": (
                "Altura do UE indoor: h_ut_m fixa ou por andares conforme TR 36.873 Tabela 6-1 (eq. D-6)."
            )
        },
    )
    h_ut_m: float = Field(
        1.5,
        gt=0,
        le=300,
        description="Outdoor/in-car (and ground-floor) UE height.",
        json_schema_extra={"unit": "m", "description_pt": "Altura do UE outdoor/em veículo (e no térreo)."},
    )
    n_fl_min: int = Field(
        4,
        ge=1,
        le=30,
        description="Minimum building floors N_fl (TR 36.873).",
        json_schema_extra={"description_pt": "Número mínimo de andares do edifício N_fl (TR 36.873)."},
    )
    n_fl_max: int = Field(
        8,
        ge=1,
        le=30,
        description="Maximum building floors N_fl (TR 36.873).",
        json_schema_extra={"description_pt": "Número máximo de andares do edifício N_fl (TR 36.873)."},
    )
    d2d_in_max_m: float = Field(
        25.0,
        ge=0,
        description="d2D-in upper bound (TR 38.901 Tab. 7.4.3-2).",
        json_schema_extra={"unit": "m", "description_pt": "Limite superior de d2D-in (TR 38.901 Tabela 7.4.3-2)."},
    )
    o2i_model: Literal["38901", "tr36873"] = Field(
        "38901",
        description="d2D-in = min(U1,U2) (38901) or a single U(0,d_max) (tr36873, Tab. 7.4.3-3).",
        json_schema_extra={
            "description_pt": "d2D-in = min(U1,U2) (38901) ou um único U(0,d_max) (tr36873, Tabela 7.4.3-3)."
        },
    )

    ground_floor_outdoor: bool = Field(
        False,
        description=(
            "Treat indoor UEs drawn on floor 1 (h_UT = h_ut_m) as outdoor, i.e. the O2I state follows the UE "
            "height (O2I only above the ground floor), as in simulators that link the O2I condition to the "
            "antenna height."
        ),
        json_schema_extra={
            "description_pt": (
                "Trata como outdoor os UEs indoor sorteados no andar 1 (h_UT = h_ut_m), isto é, o "
                "estado O2I segue a altura do UE (O2I só acima do térreo), como em simuladores "
                "que vinculam a condição O2I à altura da antena."
            )
        },
    )

    @model_validator(mode="after")
    def _check(self) -> UeAttributeParams:
        if self.indoor_ratio + self.in_car_ratio > 1.0 + 1e-12:
            raise ValueError("indoor_ratio + in_car_ratio must be <= 1")
        if self.n_fl_min > self.n_fl_max:
            raise ValueError("n_fl_min must be <= n_fl_max")
        if self.ground_floor_outdoor and self.ue_height_model != "tr36873_floors":
            # every UE is on floor 1 without floors, so the flag would make all UEs outdoor
            # PT: sem andares todo UE está no andar 1, então a opção tornaria todos os UEs outdoor
            raise ValueError("ground_floor_outdoor needs ue_height_model='tr36873_floors'")
        return self


@dataclass
class UeAttributes:
    indoor: Array
    in_car: Array
    floor: Array
    height_m: Array
    d2d_in_m: Array
    o2i_high_loss: Array


def draw_ue_attributes(
    rng: np.random.Generator, n: int, p: UeAttributeParams, d2d_nearest_m: Array | None = None
) -> UeAttributes:
    """Draw the per-UE attributes; ``d2d_nearest_m`` [n] enforces d2D-in ≤ d2D (§4.5).

    PT-BR: Sorteia os atributos por UE; ``d2d_nearest_m`` [n] impõe d2D-in ≤ d2D (§4.5).
    """
    # 1. indoor / in-car (global in-car fraction = in_car_ratio)
    # PT: 1. indoor / no carro (fração global no carro = in_car_ratio)
    u_in, u_car = rng.random(n), rng.random(n)
    indoor = u_in < p.indoor_ratio
    p_car = p.in_car_ratio / (1.0 - p.indoor_ratio) if p.indoor_ratio < 1.0 else 0.0
    in_car = ~indoor & (u_car < p_car)
    # 2. floor / height (eq. D-6): N_fl ~ U{min..max}, n_fl ~ U{1..N_fl}
    # PT: 2. andar / altura (eq. D-6): N_fl ~ U{min..max}, n_fl ~ U{1..N_fl}
    n_bld = rng.integers(p.n_fl_min, p.n_fl_max + 1, n)
    n_fl = np.floor(rng.random(n) * n_bld).astype(np.int64) + 1
    if p.ue_height_model == "tr36873_floors":
        floor = np.where(indoor, n_fl, 1).astype(np.int16)
    else:
        floor = np.ones(n, dtype=np.int16)
    height = p.h_ut_m + FLOOR_HEIGHT_M * (floor.astype(float) - 1.0)
    if p.ground_floor_outdoor:  # O2I state from the height: ground-floor UEs are outdoor (no extra draw)
        # PT: estado O2I pela altura: UEs do térreo são outdoor (sem sorteio extra)
        indoor = indoor & (floor > 1)
    # 3. d2D-in (eq. D-7), re-drawn where it would exceed the 2D distance to the nearest site
    # PT: 3. d2D-in (eq. D-7), sorteado de novo onde excederia a distância 2D ao sítio mais próximo
    d_in = _draw_d2d_in(rng, n, p)
    if d2d_nearest_m is not None and n:
        lim = np.asarray(d2d_nearest_m, dtype=float)
        for _ in range(100):
            bad = np.flatnonzero(indoor & (d_in > lim))
            if bad.size == 0:
                break
            d_in[bad] = _draw_d2d_in(rng, bad.size, p)
        d_in = np.where(indoor, np.minimum(d_in, lim), d_in)
    d_in = np.where(indoor, d_in, 0.0)
    # 4. building type
    # PT: 4. tipo de prédio
    high = indoor & (rng.random(n) < p.o2i_high_loss_ratio)
    return UeAttributes(indoor, in_car, floor, height, d_in, high)


def draw_link_d2d_in(
    rng: np.random.Generator, n_keys: int, indoor: Array, p: UeAttributeParams, d2d_nearest_m: Array | None = None
) -> Array:
    """[n_keys, U] O2I depth d2D-in drawn independently per channel-draw key and UE (opt-in ``o2i_draw: link``).

    Same distribution and d2D bound as the per-UE draw (eq. D-7, re-drawn where it would exceed the 2D distance to
    the nearest site; that distance is <= the d2D of every link, so the per-link depth never exceeds its link's d2D),
    one row per key of ``Layout.channel_site()``; 0 for outdoor UEs. Called after every other
    draw of the deployment, so the positions and the per-UE attributes are unchanged.

    PT-BR: [n_keys, U] profundidade O2I d2D-in sorteada de forma independente por chave de sorteio do canal e UE
    (opcional ``o2i_draw: link``). Mesma distribuição e mesmo limite de d2D do sorteio por UE (eq. D-7, sorteada de
    novo onde excederia a distância 2D ao sítio mais próximo; essa distância é <= o d2D de todo enlace, então a
    profundidade por enlace nunca excede o d2D do seu enlace), uma linha por chave de ``Layout.channel_site()``; 0
    para UEs outdoor. É chamada depois de todos os outros sorteios da implantação, então as posições e os atributos
    por UE não mudam.
    """
    ind = np.asarray(indoor, dtype=bool)
    n = ind.size
    rows = []
    for _ in range(int(n_keys)):
        d_in = _draw_d2d_in(rng, n, p)
        if d2d_nearest_m is not None and n:
            lim = np.asarray(d2d_nearest_m, dtype=float)
            for _ in range(100):
                bad = np.flatnonzero(ind & (d_in > lim))
                if bad.size == 0:
                    break
                d_in[bad] = _draw_d2d_in(rng, bad.size, p)
            d_in = np.where(ind, np.minimum(d_in, lim), d_in)
        rows.append(np.where(ind, d_in, 0.0))
    return np.asarray(rows, dtype=float).reshape(int(n_keys), n)


def _draw_d2d_in(rng: np.random.Generator, n: int, p: UeAttributeParams) -> Array:
    if p.o2i_model == "38901":
        return np.minimum(rng.random(n), rng.random(n)) * p.d2d_in_max_m
    return rng.random(n) * p.d2d_in_max_m
