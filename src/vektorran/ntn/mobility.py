"""Earth-moving satellite beams as a ground drift in the satellite frame.

TR 38.821 distinguishes Earth-fixed beams (the footprints stay on the ground while the satellite
passes; the beams are steered) from Earth-moving beams (the footprints sweep the ground with the
satellite, TR 38.821 §4.1/§7.3). The simulation plane is attached to the satellite nadir
(:mod:`vektorran.ntn.geometry`), so with Earth-moving beams every point of the ground — and every
UE — drifts at the ground-track speed ``v_g = v·R/(R+h)`` opposite to the satellite heading:

``pos(t + dt) = inner(pos)(t + dt) − v_g dt ĥ``

where ``inner`` is the UE's own mobility (default static). The returned velocity is the UE's own
one: the satellite-induced Doppler is a common shift that the UE pre-compensates
(TS 38.300 §16.14.1) and is not a small-scale Doppler spread. UEs leaving the dropped area along
the track re-enter on the opposite side (``wrap``), so the beam load stays stationary. Earth
rotation and the drift of the elevation of the reference point over the run are neglected.

PT-BR: Feixes de satélite que se movem com o satélite, como deriva no solo no referencial do satélite.

A TR 38.821 distingue feixes fixos na Terra (as pegadas ficam no solo enquanto o satélite passa; os feixes são
apontados) de feixes móveis (as pegadas varrem o solo com o satélite, TR 38.821 §4.1/§7.3). O plano da simulação
está preso ao nadir do satélite (:mod:`vektorran.ntn.geometry`), então com feixes móveis todo ponto do solo — e
todo UE — deriva na velocidade do traço no solo ``v_g = v·R/(R+h)`` no sentido oposto ao do satélite (fórmula
acima), onde ``inner`` é a mobilidade própria do UE (padrão estática). A velocidade retornada é a própria do UE:
o Doppler induzido pelo satélite é um desvio comum que o UE pré-compensa (TS 38.300 §16.14.1) e não um
espalhamento Doppler de pequena escala. UEs que saem da área distribuída ao longo do traço reentram pelo lado
oposto (``wrap``), de modo que a carga dos feixes fica estacionária. A rotação da Terra e a deriva da elevação do
ponto de referência durante a execução são desprezadas.
"""

from __future__ import annotations

import math
from typing import Any, cast

import numpy as np
from pydantic import Field

from vektorran.core import registry
from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import Layout, Mobility, SystemInfo
from vektorran.core.registry import register
from vektorran.ntn import geometry as geo


@register(
    "mobility",
    "ntn_earth_moving",
    summary="Earth-moving satellite beams: UEs drift at the ground-track speed opposite to the satellite heading "
    "(satellite-fixed frame), on top of their own mobility; wrap-around along the track.",
    summary_pt=(
        "Feixes de satélite móveis em relação à Terra: os UEs derivam à velocidade do "
        "traço no solo, em sentido oposto ao rumo do satélite (referencial fixo no satélite), "
        "somada à própria mobilidade; wrap-around ao longo do traço."
    ),
    description=__doc__ or "",
    references=[
        "3GPP TR 38.821 V16.2.0 §4.1, §7.3 (Earth-fixed / Earth-moving beams)",
        "3GPP TS 38.300 V17 §16.14.1 (UE pre-compensation of the satellite Doppler)",
    ],
    status="tested",
    author="VektorRAN contributors",
    examples=[
        {"heading_deg": 90.0, "wrap": False},
        {"inner": {"name": "linear", "params": {}}, "altitude_km": 1200.0},
        {"speed_mps": 100.0},
    ],
)
class NtnEarthMoving(Component):
    """Ground drift of Earth-moving beams + an inner UE mobility.

    PT-BR: Deriva no solo de feixes móveis + uma mobilidade interna do UE.
    """

    class Params(ParamsModel):
        inner: dict[str, Any] = Field(
            default_factory=lambda: {"name": "static", "params": {}},
            description="UE own mobility {name, params}.",
            json_schema_extra={"description_pt": "Mobilidade própria do UE {name, params}."},
        )
        altitude_km: float | None = Field(
            None, gt=0, description="Satellite altitude (None: highest cell of the bound layout).",
            json_schema_extra={
                "unit": "km",
                "description_pt": "Altitude do satélite (None: célula mais alta do layout associado).",
            },
        )  # fmt: skip
        heading_deg: float = Field(
            0.0,
            description="Direction of the satellite motion in the plane.",
            json_schema_extra={"unit": "deg", "description_pt": "Direção do movimento do satélite no plano."},
        )
        speed_mps: float | None = Field(
            None, ge=0, description="Drift speed override (None: ground-track speed of a circular orbit).",
            json_schema_extra={
                "unit": "m/s",
                "description_pt": "Substitui a velocidade de deriva (None: velocidade do traço no solo de uma "
                "órbita circular).",
            },
        )  # fmt: skip
        wrap: bool = Field(
            True,
            description="Re-enter UEs leaving the dropped area along the track.",
            json_schema_extra={"description_pt": "Reinsere ao longo do traço os UEs que saem da área de sorteio."},
        )

    params: Params

    def __init__(self, params: Any = None, **overrides: Any):
        super().__init__(params, **overrides)
        i = self.params.inner
        self.inner = cast(Mobility, registry.create("mobility", i.get("name", "static"), i.get("params") or {}))

    def bind(self, layout: Layout) -> None:
        super().bind(layout)
        cast(Component, self.inner).bind(layout)

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        cast(Component, self.inner).reset(info)
        p = self.params
        lay = self.layout
        if p.altitude_km is not None:
            h = 1e3 * p.altitude_km
        elif lay is not None and np.shape(lay.cell_pos_m)[0]:
            h = float(np.max(np.asarray(lay.cell_pos_m, dtype=float)[:, 2]))
        else:
            h = 600e3
        self.drift_mps = geo.ground_track_speed_mps(h) if p.speed_mps is None else float(p.speed_mps)
        hd = math.radians(p.heading_deg)
        self.track = np.array([math.cos(hd), math.sin(hd)])
        self._span: tuple[float, float] | None = None
        if p.wrap and lay is not None and np.shape(lay.ue_pos_m)[0] > 1:
            a = np.asarray(lay.ue_pos_m, dtype=float)[:, :2] @ self.track
            n = a.size
            lo, hi = float(a.min()), float(a.max())
            pad = (hi - lo) / max(n - 1, 1)
            self._span = (lo - pad / 2.0, hi - lo + pad)

    def init_velocity(self, ue_pos_m: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return np.asarray(self.inner.init_velocity(ue_pos_m, rng), dtype=float)

    def update(
        self, ue_pos_m: np.ndarray, ue_vel_mps: np.ndarray, dt_s: float, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        pos, vel = self.inner.update(ue_pos_m, ue_vel_mps, dt_s, rng)
        out = np.array(pos, dtype=float, copy=True)
        out[:, :2] -= self.drift_mps * dt_s * self.track
        if self._span is not None:
            lo, length = self._span
            a = out[:, :2] @ self.track
            wrapped = lo + np.mod(a - lo, length)
            out[:, :2] += (wrapped - a)[:, None] * self.track
        return out, np.asarray(vel, dtype=float)

    def mark_large_scale_updated(self, mask: np.ndarray) -> None:
        fn = getattr(self.inner, "mark_large_scale_updated", None)
        if callable(fn):
            fn(mask)
