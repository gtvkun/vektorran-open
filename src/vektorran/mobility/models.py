"""Mobility models: linear, random walk, random direction, Gauss-Markov (``docs/specs/mobility.md``).

Movement is horizontal only (TR 38.901 Tab. 7.2-1: "UT mobility (horizontal plane only)"):
``vel[:, 2] = 0`` and ``z`` never changes. All models are vectorized over UEs.

Boundaries (§4.6), taken from the bound :class:`~vektorran.core.interfaces.Layout`:

* ``wrap`` — hexagonal layouts: translate by the wrap offset of the closest site image
  (``deployment.md`` eq. D-4); rectangles: modulo in x and y;
* ``reflect`` — mirror the position and the normal velocity component at the crossed edge
  of ``area_polygon_m`` (speed is conserved);
* ``redrop`` — re-draw the UE uniformly in the area;
* ``none``; ``auto`` = ``wrap`` if the layout has wrap offsets, else ``reflect`` if it has an
  area polygon, else ``none``.

Optional ``min_d2d_m``: a UE closer than this to its nearest site is pushed back onto the
circle and its radial velocity is inverted (§4.6).

Note on the engine call order: ``init_velocity`` is called *after* ``bind`` and *before*
``reset``; the model state (timers) is created in ``init_velocity`` and kept by ``reset``.

PT-BR: Modelos de mobilidade: linear, random walk, random direction, Gauss-Markov (``docs/specs/mobility.md``).

O movimento é apenas horizontal (TR 38.901 Tab. 7.2-1: "UT mobility (horizontal plane only)"): ``vel[:, 2] = 0`` e
``z`` nunca muda. Todos os modelos são vetorizados sobre os UEs.

Fronteiras (§4.6), tiradas do :class:`~vektorran.core.interfaces.Layout` vinculado:

* ``wrap`` — layouts hexagonais: translada pelo deslocamento de wrap da imagem de sítio mais próxima
  (``deployment.md`` eq. D-4); retângulos: módulo em x e y;
* ``reflect`` — espelha a posição e a componente normal da velocidade na aresta atravessada de
  ``area_polygon_m`` (a rapidez é conservada);
* ``redrop`` — sorteia o UE de novo uniformemente na área;
* ``none``; ``auto`` = ``wrap`` se o layout tiver deslocamentos de wrap, senão ``reflect`` se tiver polígono
  de área, senão ``none``.

``min_d2d_m`` opcional: um UE mais perto que isso do seu sítio mais próximo é empurrado de volta para o círculo
e tem a velocidade radial invertida (§4.6).

Nota sobre a ordem de chamada do motor: ``init_velocity`` é chamado *depois* de ``bind`` e *antes* de
``reset``; o estado do modelo (temporizadores) é criado em ``init_velocity`` e mantido por ``reset``.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import SystemInfo
from vektorran.core.registry import register
from vektorran.deployment.geometry import (
    fold_by_nearest_site,
    hex_site_positions,
    in_hex_cluster,
    is_axis_rectangle,
    n_hex_sites,
    points_in_polygon,
    sample_in_polygon,
)

Array = np.ndarray
KMH = 1.0 / 3.6  # km/h -> m/s
SPEED_OF_LIGHT_MPS = 3.0e8  # TR 38.901 Tab. 7.4.1-1 note 1 / PT: TR 38.901 Tab. 7.4.1-1 nota 1

_REF_TR = "3GPP TR 38.901 V17.0.0 Tab. 7.2-1/7.2-2 (3 km/h, horizontal plane only), §7.5 step 1f, §7.6.3.2"
_REF_CAMP = "T. Camp, J. Boleng, V. Davies, A survey of mobility models for ad hoc network research, WCMC 2(5), 2002"
_REF_ROYER = (
    "E. M. Royer, P. M. Melliar-Smith, L. E. Moser, An analysis of the optimum node density for ad hoc mobile "
    "networks, IEEE ICC 2001 (random direction)"
)


def doppler_hz(speed_mps: Array | float, fc_hz: float) -> Array:
    """Maximum Doppler shift f_D = v·fc/c (TR 38.901 eq. 7.5-25 with c of Tab. 7.4.1-1).

    PT-BR: Desvio Doppler máximo f_D = v·fc/c (TR 38.901 eq. 7.5-25 com o c da Tab. 7.4.1-1).
    """
    return np.asarray(speed_mps, dtype=float) * fc_hz / SPEED_OF_LIGHT_MPS


def _signed_area(poly: Array) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def first_crossing(old: Array, new: Array, poly: Array) -> tuple[Array, Array, Array]:
    """For segments old→new [K,2] and polygon edges: ``(hit [K], t [K], edge [K])`` of the
    first edge crossed (smallest segment parameter t ∈ [0,1]).

    PT-BR: Para segmentos antigo→novo [K,2] e as arestas do polígono: ``(hit [K], t [K], edge [K])`` da primeira aresta
    atravessada (menor parâmetro de segmento t ∈ [0,1]).
    """
    e0 = poly
    s = np.roll(poly, -1, axis=0) - poly  # [V,2]
    r = new - old  # [K,2]
    qp = e0[None, :, :] - old[:, None, :]  # [K,V,2]
    denom = r[:, None, 0] * s[None, :, 1] - r[:, None, 1] * s[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (qp[..., 0] * s[None, :, 1] - qp[..., 1] * s[None, :, 0]) / denom
        u = (qp[..., 0] * r[:, None, 1] - qp[..., 1] * r[:, None, 0]) / denom
    ok = (np.abs(denom) > 1e-15) & (t >= -1e-12) & (t <= 1 + 1e-12) & (u >= -1e-12) & (u <= 1 + 1e-12)
    t = np.where(ok, t, np.inf)
    edge = np.argmin(t, axis=1)
    tmin = t[np.arange(t.shape[0]), edge]
    return np.isfinite(tmin), np.where(np.isfinite(tmin), tmin, 0.0), edge


class _MobilityParams(ParamsModel):
    speed_kmh: float = Field(
        3.0,
        ge=0,
        le=500,
        description="Speed (TR 38.901 Tab. 7.2-1: 3 km/h).",
        json_schema_extra={"unit": "km/h", "description_pt": "Velocidade (TR 38.901 Tabela 7.2-1: 3 km/h)."},
    )
    speed_dist: Literal["fixed", "uniform", "per_class", "groups"] = Field(
        "fixed",
        description=(
            "fixed: speed_kmh; uniform: U(speed_min, speed_max); per_class: indoor/outdoor speeds; "
            "groups: UE u gets speed_groups_kmh[u mod G]."
        ),
        json_schema_extra={
            "description_pt": (
                "fixed: speed_kmh; uniform: U(speed_min, speed_max); per_class: velocidades "
                "indoor/outdoor; groups: o UE u recebe speed_groups_kmh[u mod G]."
            )
        },
    )
    speed_groups_kmh: list[float] = Field(
        [30.0, 60.0, 120.0],
        min_length=1,
        description="Speeds of the UE groups (speed_dist='groups'; UE u is in group u mod G).",
        json_schema_extra={
            "unit": "km/h",
            "description_pt": (
                "Velocidades dos grupos de UEs (speed_dist='groups'; o UE u pertence ao grupo u mod G)."
            ),
        },
    )
    speed_min_kmh: float = Field(
        0.0,
        ge=0,
        le=500,
        description="Lower bound (uniform).",
        json_schema_extra={"unit": "km/h", "description_pt": "Limite inferior (uniform)."},
    )
    speed_max_kmh: float = Field(
        3.0,
        ge=0,
        le=500,
        description="Upper bound (uniform).",
        json_schema_extra={"unit": "km/h", "description_pt": "Limite superior (uniform)."},
    )
    speed_indoor_kmh: float = Field(
        3.0,
        ge=0,
        le=500,
        description="Indoor speed (per_class; M.2412-0 Tab. 5b Dense Urban: 3 km/h).",
        json_schema_extra={
            "unit": "km/h",
            "description_pt": "Velocidade indoor (per_class; M.2412-0 Tabela 5b Dense Urban: 3 km/h).",
        },
    )
    speed_outdoor_kmh: float = Field(
        30.0,
        ge=0,
        le=500,
        description="Outdoor/in-car speed (per_class; M.2412-0 Tab. 5b Dense Urban: 30 km/h).",
        json_schema_extra={
            "unit": "km/h",
            "description_pt": ("Velocidade outdoor/em veículo (per_class; M.2412-0 Tabela 5b Dense Urban: 30 km/h)."),
        },
    )
    direction_dist: Literal["uniform", "fixed"] = Field(
        "uniform",
        description="Direction φ ~ U[0,360°) or fixed (TR 38.901 Tab. 7.8-5: random direction).",
        json_schema_extra={
            "description_pt": "Direção φ ~ U[0,360°) ou fixa (TR 38.901 Tabela 7.8-5: direção aleatória)."
        },
    )
    direction_deg: float = Field(
        0.0,
        description="Direction if fixed (GCS azimuth).",
        json_schema_extra={"unit": "deg", "description_pt": "Direção, se fixa (azimute no GCS)."},
    )
    boundary: Literal["auto", "none", "wrap", "reflect", "redrop"] = Field(
        "auto", description="Boundary rule (§4.6).", json_schema_extra={"description_pt": "Regra de borda (§4.6)."}
    )
    min_d2d_m: float = Field(
        0.0,
        ge=0,
        description="Keep UEs at least this far from sites (0 = off).",
        json_schema_extra={
            "unit": "m",
            "description_pt": "Mantém os UEs pelo menos a esta distância dos sites (0 = desligado).",
        },
    )

    @model_validator(mode="after")
    def _check_speeds(self) -> _MobilityParams:
        if self.speed_min_kmh > self.speed_max_kmh:
            raise ValueError("speed_min_kmh must be <= speed_max_kmh")
        if any(not 0 <= v <= 500 for v in self.speed_groups_kmh):
            raise ValueError("speed_groups_kmh must be in [0, 500] km/h")
        return self


class _MobilityBase(Component):
    """Shared machinery: speed/direction draws, boundaries, distance bookkeeping.

    PT-BR: Maquinaria comum: sorteios de rapidez/direção, fronteiras, contabilidade de distância.
    """

    params: _MobilityParams
    _hex_key: int | None
    _hex_cache: tuple[int, float, Array] | None

    Params = _MobilityParams

    def __init__(self, params=None, **overrides) -> None:
        super().__init__(params, **overrides)
        self.moved_since_ls: Array = np.zeros(0)
        self._n: int = -1

    # ------------------------------------------------------------------ lifecycle / ciclo de vida
    def reset(self, info: SystemInfo) -> None:
        # state is created in init_velocity (called before reset by the engine)
        # PT: o estado é criado em init_velocity (chamado antes de reset pelo motor)
        self.info = info

    def mark_large_scale_updated(self, mask: Array) -> None:
        """Zero the distance counter of the UEs whose large scale was refreshed.

        PT-BR: Zera o contador de distância dos UEs cuja larga escala foi atualizada.
        """
        self.moved_since_ls[np.asarray(mask)] = 0.0

    # ------------------------------------------------------------------ draws / sorteios
    def _directions(self, rng: np.random.Generator, n: int) -> Array:
        if self.params.direction_dist == "fixed":
            return np.full(n, np.radians(self.params.direction_deg))
        return rng.uniform(0.0, 2.0 * np.pi, n)

    def _speeds(self, rng: np.random.Generator, idx: Array) -> Array:
        p = self.params
        if p.speed_dist == "uniform":
            return rng.uniform(p.speed_min_kmh, p.speed_max_kmh, idx.size) * KMH
        if p.speed_dist == "per_class":
            indoor = self._indoor()[idx]
            return np.where(indoor, p.speed_indoor_kmh, p.speed_outdoor_kmh) * KMH
        if p.speed_dist == "groups":
            g = np.asarray(p.speed_groups_kmh, dtype=float)
            return g[np.asarray(idx) % g.size] * KMH
        return np.full(idx.size, p.speed_kmh * KMH)

    def _indoor(self) -> Array:
        lay = self.layout
        if lay is not None and np.shape(lay.ue_indoor) == (self._n,):
            return np.asarray(lay.ue_indoor, dtype=bool)
        return np.zeros(self._n, dtype=bool)

    @staticmethod
    def _vel(phi: Array, s: Array) -> Array:
        return np.column_stack([s * np.cos(phi), s * np.sin(phi), np.zeros_like(s)])

    # ------------------------------------------------------------------ interface
    def init_velocity(self, ue_pos_m: Array, rng: np.random.Generator) -> Array:
        n = np.asarray(ue_pos_m).shape[0]
        self._n = n
        self.moved_since_ls = np.zeros(n)
        phi = self._directions(rng, n)
        s = self._speeds(rng, np.arange(n))
        self._init_state(rng, n)
        return self._vel(phi, s)

    def _init_state(self, rng: np.random.Generator, n: int) -> None:
        """Model-specific state (after the direction and speed draws).

        PT-BR: Estado específico do modelo (após os sorteios de direção e rapidez).
        """

    def update(self, ue_pos_m: Array, ue_vel_mps: Array, dt_s: float, rng: np.random.Generator) -> tuple[Array, Array]:
        pos = np.asarray(ue_pos_m, dtype=float)
        vel = np.array(ue_vel_mps, dtype=float)
        vel[:, 2] = 0.0
        if self._n != pos.shape[0]:
            self._n = pos.shape[0]
            self.moved_since_ls = np.zeros(self._n)
            self._init_state(rng, self._n)
        speed = np.hypot(vel[:, 0], vel[:, 1])
        new = pos.copy()
        new[:, :2] += vel[:, :2] * dt_s
        new, vel = self._boundary(pos, new, vel, rng)
        new, vel = self._keep_min_d2d(new, vel)
        vel = self._update_velocity(pos, new, vel, dt_s, rng)
        self.moved_since_ls += speed * dt_s
        if not np.any(new[:, :2] != pos[:, :2]):
            return ue_pos_m, vel
        return new, vel

    def _update_velocity(self, old: Array, new: Array, vel: Array, dt_s: float, rng: np.random.Generator) -> Array:
        return vel

    # ------------------------------------------------------------------ boundaries / fronteiras
    def _area(self) -> Array | None:
        lay = self.layout
        if lay is None or lay.area_polygon_m is None or len(lay.area_polygon_m) < 3:
            return None
        poly = np.asarray(lay.area_polygon_m, dtype=float)[:, :2]
        return poly if _signed_area(poly) > 0 else poly[::-1].copy()

    def _hex_lattice(self) -> tuple[int, float, Array] | None:
        """(n_rings, isd, centre) if the bound layout's sites form a full hexagonal cluster.

        PT-BR: (n_rings, isd, centro) se os sítios do layout vinculado formam um cluster hexagonal completo.
        """
        lay = self.layout
        key = id(lay)
        if getattr(self, "_hex_key", None) == key:
            return self._hex_cache
        self._hex_key, self._hex_cache = key, None
        if lay is None or lay.site_pos_m is None:
            return None
        s = np.asarray(lay.site_pos_m, dtype=float)[:, :2]
        n_s = s.shape[0]
        n_rings = int(np.rint((-3 + np.sqrt(9 + 12 * (n_s - 1))) / 6)) if n_s > 1 else 0
        if n_s < 7 or n_hex_sites(n_rings) != n_s:
            return None
        centre = s[0]
        isd = float(np.min(np.hypot(*(s[1:] - centre).T)))
        ref = hex_site_positions(n_rings, isd) + centre
        if not np.allclose(np.sort(ref, axis=0), np.sort(s, axis=0), atol=1e-6 * isd):
            return None
        self._hex_cache = (n_rings, isd, centre)
        return self._hex_cache

    def _rule(self) -> str:
        rule = self.params.boundary
        if rule != "auto":
            return rule
        lay = self.layout
        if lay is not None and lay.wrap_offsets_m is not None and len(lay.wrap_offsets_m) > 1:
            return "wrap"
        return "reflect" if self._area() is not None else "none"

    def _boundary(self, old: Array, new: Array, vel: Array, rng: np.random.Generator) -> tuple[Array, Array]:
        rule = self._rule()
        poly = self._area()
        lay = self.layout
        if rule == "none" or (poly is None and rule != "wrap"):
            return new, vel
        if rule == "wrap":
            assert lay is not None
            if is_axis_rectangle(poly):
                assert poly is not None
                lo, hi = poly.min(axis=0), poly.max(axis=0)
                new[:, :2] = lo + np.mod(new[:, :2] - lo, hi - lo)
            elif lay.site_pos_m is not None and lay.wrap_offsets_m is not None and len(lay.wrap_offsets_m) > 1:
                hexp = self._hex_lattice()
                if hexp is not None:  # O(U) lattice test instead of point-in-polygon
                    # PT: teste O(U) no reticulado em vez de ponto-em-polígono
                    out = np.flatnonzero(~in_hex_cluster(new[:, :2] - hexp[2], hexp[0], hexp[1]))
                elif poly is not None:
                    out = np.flatnonzero(~points_in_polygon(new[:, :2], poly))
                else:
                    out = np.arange(len(new))
                if out.size:
                    new[out, :2] = fold_by_nearest_site(new[out, :2], lay.site_pos_m, lay.wrap_offsets_m)
            elif poly is not None:
                return self._reflect(old, new, vel, poly)
            return new, vel
        assert poly is not None
        if rule == "redrop":
            out = np.flatnonzero(~points_in_polygon(new[:, :2], poly))
            if out.size:
                new[out, :2] = sample_in_polygon(rng, poly, out.size)
            return new, vel
        return self._reflect(old, new, vel, poly)

    @staticmethod
    def _reflect(old: Array, new: Array, vel: Array, poly: Array) -> tuple[Array, Array]:
        out = np.flatnonzero(~points_in_polygon(new[:, :2], poly))
        if out.size == 0:
            return new, vel
        hit, _, edge = first_crossing(old[out, :2], new[out, :2], poly)
        s = np.roll(poly, -1, axis=0) - poly
        nrm = np.column_stack([-s[:, 1], s[:, 0]]) / np.hypot(s[:, 0], s[:, 1])[:, None]  # inward (ccw)
        # PT: para dentro (anti-horário)
        n_k, e0 = nrm[edge], poly[edge]
        p = new[out, :2]
        refl = p - 2.0 * np.sum((p - e0) * n_k, axis=1)[:, None] * n_k
        v = vel[out, :2]
        v_refl = v - 2.0 * np.sum(v * n_k, axis=1)[:, None] * n_k
        ok = hit & points_in_polygon(refl, poly)
        new[out[ok], :2] = refl[ok]
        new[out[~ok], :2] = old[out[~ok], :2]  # corner / numerical case: stay
        # PT: caso de canto / numérico: fica parado
        vel[out, :2] = np.where(hit[:, None], v_refl, -v)
        return new, vel

    def _keep_min_d2d(self, new: Array, vel: Array) -> tuple[Array, Array]:
        p, lay = self.params, self.layout
        if p.min_d2d_m <= 0 or lay is None or lay.site_pos_m is None:
            return new, vel
        site = np.asarray(lay.site_pos_m, dtype=float)[:, :2]
        off = np.zeros((1, 2)) if lay.wrap_offsets_m is None else np.asarray(lay.wrap_offsets_m, dtype=float)[:, :2]
        img = (site[None] + off[:, None]).reshape(-1, 2)
        d = new[:, None, :2] - img[None]
        dist = np.hypot(d[..., 0], d[..., 1])
        j = np.argmin(dist, axis=1)
        bad = np.flatnonzero(dist[np.arange(new.shape[0]), j] < p.min_d2d_m)
        if bad.size:
            rel = d[bad, j[bad]]
            r = np.hypot(rel[:, 0], rel[:, 1])
            rhat = np.where(r[:, None] > 1e-12, rel / np.maximum(r, 1e-12)[:, None], np.array([1.0, 0.0]))
            new[bad, :2] = img[j[bad]] + p.min_d2d_m * rhat
            vr = np.sum(vel[bad, :2] * rhat, axis=1)
            vel[bad, :2] -= 2.0 * np.minimum(vr, 0.0)[:, None] * rhat
        return new, vel


# ============================================================================ linear
@register(
    "mobility",
    "linear",
    summary="Constant velocity (direction ~ U[0,360°), fixed/uniform/per-class speed), boundary wrap/reflect.",
    summary_pt=(
        "Velocidade constante (direção ~ U[0,360°), módulo fixo/uniforme/por classe), borda com wrap/reflexão."
    ),
    description="p(t+dt) = p(t) + v dt (eq. M-2); v drawn once at init_velocity.",
    references=[_REF_TR, _REF_CAMP],
    status="tested",
    author="VektorRAN contributors",
    examples=[
        {"speed_kmh": 30.0, "boundary": "none"},
        {"speed_dist": "uniform", "speed_min_kmh": 1, "speed_max_kmh": 5},
        {"speed_dist": "groups", "speed_groups_kmh": [30, 60, 120]},
    ],
)
class Linear(_MobilityBase):
    """Straight-line motion at constant velocity.

    PT-BR: Movimento retilíneo com velocidade constante.
    """

    class Params(_MobilityParams):
        pass

    params: Params


# ============================================================================ random walk
@register(
    "mobility",
    "random_walk",
    summary="Random walk: legs of fixed or exponential duration, new uniform direction/speed per leg.",
    summary_pt=(
        "Passeio aleatório: trechos de duração fixa ou exponencial, nova direção/velocidade uniforme por trecho."
    ),
    description=(
        "Per UE a leg timer τ; when τ <= 0 a new direction φ ~ U[0,2π), speed and duration are drawn "
        "(in that order). Without boundaries E|p(nT)-p(0)|^2 = n L^2 (eq. M-3)."
    ),
    references=[_REF_CAMP, _REF_TR],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"epoch_dist": "exponential", "epoch_time_s": 0.01}],
)
class RandomWalk(_MobilityBase):
    """Random walk with fixed or exponential leg durations.

    PT-BR: Random walk com pernas de duração fixa ou exponencial.
    """

    class Params(_MobilityParams):
        epoch_time_s: float = Field(
            1.0,
            gt=0,
            description="(Mean) leg duration.",
            json_schema_extra={"unit": "s", "description_pt": "Duração (média) dos trechos."},
        )
        epoch_dist: Literal["fixed", "exponential"] = Field(
            "fixed",
            description="Leg duration distribution.",
            json_schema_extra={"description_pt": "Distribuição da duração dos trechos."},
        )

    params: Params

    def _durations(self, rng: np.random.Generator, n: int) -> Array:
        p = self.params
        if p.epoch_dist == "exponential":
            return rng.exponential(p.epoch_time_s, n)
        return np.full(n, p.epoch_time_s)

    def _init_state(self, rng: np.random.Generator, n: int) -> None:
        self.timer_s = self._durations(rng, n)
        self.n_legs = np.zeros(n, dtype=np.int64)

    def _update_velocity(self, old: Array, new: Array, vel: Array, dt_s: float, rng: np.random.Generator) -> Array:
        self.timer_s = self.timer_s - dt_s
        due = np.flatnonzero(self.timer_s <= 1e-9 * max(dt_s, 1e-12))
        if due.size:
            phi = self._directions(rng, due.size)
            s = self._speeds(rng, due)
            self.timer_s[due] += self._durations(rng, due.size)  # carry the overshoot (exact leg timing)
            # PT: carrega o excedente (temporização exata das pernas)
            vel[due] = self._vel(phi, s)
            self.n_legs[due] += 1
        return vel


# ============================================================================ random direction
@register(
    "mobility",
    "random_direction",
    summary="Random direction (Royer 2001): straight to the area boundary, pause, new inward direction.",
    summary_pt=(
        "Direção aleatória (random direction; Royer 2001): em linha "
        "reta até a borda da área, pausa, nova direção para dentro."
    ),
    description=(
        "UEs travel straight until they reach the boundary of Layout.area_polygon_m, stop there for "
        "pause_time_s and leave with a new direction in the inward half-plane: uniform φ_n + U(-90°, 90°) "
        "('uniform', spec §4.4) or cosine-weighted φ_n + asin(U(-1,1)) ('cosine', keeps the stationary "
        "density exactly uniform). Without area polygon it is linear motion."
    ),
    references=[_REF_ROYER, _REF_CAMP, _REF_TR],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"pause_time_s": 0.002, "reentry": "uniform"}],
)
class RandomDirection(_MobilityBase):
    """Random direction mobility model.

    PT-BR: Modelo de mobilidade random direction.
    """

    class Params(_MobilityParams):
        pause_time_s: float = Field(
            0.0,
            ge=0,
            description="Pause at the boundary.",
            json_schema_extra={"unit": "s", "description_pt": "Pausa na borda."},
        )
        reentry: Literal["cosine", "uniform"] = Field(
            "cosine",
            description="Distribution of the new direction around the inward normal.",
            json_schema_extra={"description_pt": "Distribuição da nova direção em torno da normal para dentro."},
        )

    params: Params

    def _init_state(self, rng: np.random.Generator, n: int) -> None:
        self.pause_s = np.full(n, -1.0)  # < 0: moving / PT: < 0: em movimento
        self.normal_rad = np.zeros(n)

    def _boundary(self, old: Array, new: Array, vel: Array, rng: np.random.Generator) -> tuple[Array, Array]:
        poly = self._area()
        if poly is None:
            return new, vel
        out = np.flatnonzero(~points_in_polygon(new[:, :2], poly))
        if out.size == 0:
            return new, vel
        hit, t, edge = first_crossing(old[out, :2], new[out, :2], poly)
        s = np.roll(poly, -1, axis=0) - poly
        nrm = np.column_stack([-s[:, 1], s[:, 0]]) / np.hypot(s[:, 0], s[:, 1])[:, None]
        n_k = nrm[edge]
        stop = old[out, :2] + t[:, None] * (new[out, :2] - old[out, :2]) + 1e-9 * n_k
        stop = np.where(hit[:, None], stop, old[out, :2])
        new[out, :2] = stop
        vel[out, :2] = 0.0
        self.pause_s[out] = self.params.pause_time_s
        self.normal_rad[out] = np.arctan2(n_k[:, 1], n_k[:, 0])
        self._just_stopped = out
        return new, vel

    def _update_velocity(self, old: Array, new: Array, vel: Array, dt_s: float, rng: np.random.Generator) -> Array:
        stopped = getattr(self, "_just_stopped", np.zeros(0, dtype=np.int64))
        self._just_stopped = np.zeros(0, dtype=np.int64)
        waiting = self.pause_s >= 0
        waiting_before = waiting.copy()
        waiting_before[stopped] = False
        self.pause_s[waiting_before] -= dt_s
        due = np.flatnonzero(waiting & (self.pause_s <= 1e-12))
        if due.size:
            u = rng.uniform(-1.0, 1.0, due.size)
            dev = np.arcsin(u) if self.params.reentry == "cosine" else u * (np.pi / 2.0)
            phi = self.normal_rad[due] + dev
            s = self._speeds(rng, due)
            vel[due] = self._vel(phi, s)
            self.pause_s[due] = -1.0
        return vel


# ============================================================================ Gauss-Markov
_REF_GM = (
    "B. Liang, Z. J. Haas, Predictive distance-based mobility management for PCS networks, IEEE INFOCOM 1999 "
    "(Gauss-Markov mobility); T. Camp et al., WCMC 2(5), 2002, §2.7"
)


@register(
    "mobility",
    "gauss_markov",
    summary="Gauss-Markov (Liang & Haas 1999): speed and direction AR(1) around per-UE means, every gm_step_s.",
    summary_pt=(
        "Gauss-Markov (Liang & Haas 1999): velocidade e direção AR(1) em torno de médias por UE, a cada gm_step_s."
    ),
    description=(
        "Every gm_step_s: s_n = α s_{n-1} + (1-α) s̄ + sqrt(1-α²) σ_s w, φ_n = φ̄ + α wrap(φ_{n-1} - φ̄) + "
        "sqrt(1-α²) σ_φ w' (eq. M-4; the angular difference is wrapped to (-π, π]), s_n = max(s_n, 0). "
        "s̄ from speed_dist (fixed/uniform/per_class/groups), φ̄ ~ U[0, 2π) per UE (or direction_deg). "
        "gm_edge_m > 0: within that distance of the area polygon edge φ̄ points to the area centroid "
        "(Liang & Haas edge rule). Boundary rules as for the other models."
    ),
    references=[_REF_GM, _REF_TR],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"gm_alpha": 0.5, "gm_step_s": 0.001, "speed_kmh": 36.0}, {"gm_edge_m": 20.0, "boundary": "reflect"}],
)
class GaussMarkov(_MobilityBase):
    """Gauss-Markov mobility (eq. M-4).

    PT-BR: Mobilidade Gauss-Markov (eq. M-4).
    """

    class Params(_MobilityParams):
        gm_alpha: float = Field(
            0.9,
            ge=0,
            le=1,
            description="Memory α per gm_step_s (eq. M-4).",
            json_schema_extra={"description_pt": "Memória α por gm_step_s (eq. M-4)."},
        )
        gm_step_s: float = Field(
            0.1,
            gt=0,
            description="Update period Δ.",
            json_schema_extra={"unit": "s", "description_pt": "Período de atualização Δ."},
        )
        gm_sigma_speed_kmh: float = Field(
            1.0,
            ge=0,
            description="Stationary speed std σ_s (engineering default).",
            json_schema_extra={
                "unit": "km/h",
                "description_pt": "Desvio-padrão estacionário da velocidade σ_s (valor de engenharia).",
            },
        )
        gm_sigma_dir_deg: float = Field(
            20.0,
            ge=0,
            description="Stationary direction std σ_φ (engineering default).",
            json_schema_extra={
                "unit": "deg",
                "description_pt": "Desvio-padrão estacionário da direção σ_φ (valor de engenharia).",
            },
        )
        gm_edge_m: float = Field(
            0.0,
            ge=0,
            description="Edge zone where φ̄ points to the centroid (0 = off).",
            json_schema_extra={
                "unit": "m",
                "description_pt": "Zona de borda em que φ̄ aponta para o centroide (0 = desligado).",
            },
        )

    params: Params

    def init_velocity(self, ue_pos_m: Array, rng: np.random.Generator) -> Array:
        n = np.asarray(ue_pos_m).shape[0]
        self._n = n
        self.moved_since_ls = np.zeros(n)
        phi = self._directions(rng, n)
        s = self._speeds(rng, np.arange(n))
        self.mean_speed = s.copy()
        self.mean_dir = phi.copy()
        self.dir = phi.copy()
        self.speed = s.copy()
        self.timer_s = np.full(n, self.params.gm_step_s)
        return self._vel(phi, s)

    def _init_state(self, rng: np.random.Generator, n: int) -> None:  # size change without init_velocity
        # PT: mudança de tamanho sem init_velocity
        self.mean_speed = self._speeds(rng, np.arange(n))
        self.mean_dir = self._directions(rng, n)
        self.dir = self.mean_dir.copy()
        self.speed = self.mean_speed.copy()
        self.timer_s = np.full(n, self.params.gm_step_s)

    def _edge_bias(self, pos: Array, idx: Array) -> None:
        poly = self._area()
        if self.params.gm_edge_m <= 0 or poly is None or idx.size == 0:
            return
        p = pos[idx, :2]
        a, b = poly, np.roll(poly, -1, axis=0)
        ab = b - a
        t = np.clip(np.einsum("kvi,vi->kv", p[:, None, :] - a[None], ab) / np.sum(ab * ab, axis=1), 0.0, 1.0)
        closest = a[None] + t[..., None] * ab[None]
        dist = np.hypot(*(p[:, None, :] - closest).transpose(2, 0, 1)).min(axis=1)
        near = dist < self.params.gm_edge_m
        if near.any():
            c = poly.mean(axis=0)
            d = c - p[near]
            self.mean_dir[idx[near]] = np.arctan2(d[:, 1], d[:, 0])

    def _update_velocity(self, old: Array, new: Array, vel: Array, dt_s: float, rng: np.random.Generator) -> Array:
        p = self.params
        # follow boundary reflections (velocity changed outside the model)
        # PT: acompanha reflexões na fronteira (velocidade alterada fora do modelo)
        sp = np.hypot(vel[:, 0], vel[:, 1])
        moving = sp > 0
        self.dir[moving] = np.arctan2(vel[moving, 1], vel[moving, 0])
        self.timer_s = self.timer_s - dt_s
        due = np.flatnonzero(self.timer_s <= 1e-9 * max(dt_s, 1e-12))
        if due.size == 0:
            return vel
        self.timer_s[due] += p.gm_step_s
        self._edge_bias(new, due)
        a = p.gm_alpha
        k = np.sqrt(max(1.0 - a * a, 0.0))
        w_s = rng.standard_normal(due.size)
        w_d = rng.standard_normal(due.size)
        s = a * self.speed[due] + (1 - a) * self.mean_speed[due] + k * p.gm_sigma_speed_kmh * KMH * w_s
        dphi = np.angle(np.exp(1j * (self.dir[due] - self.mean_dir[due])))
        phi = self.mean_dir[due] + a * dphi + k * np.radians(p.gm_sigma_dir_deg) * w_d
        self.speed[due] = s  # untruncated AR(1) state (stationary mean s̄, variance σ_s²)
        # PT: estado AR(1) sem truncamento (média estacionária s̄, variância σ_s²)
        self.dir[due] = phi
        vel[due] = self._vel(phi, np.maximum(s, 0.0))
        return vel
