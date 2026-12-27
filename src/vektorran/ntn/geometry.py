"""Satellite geometry on a spherical Earth (TR 38.811 §4.2/§6.6, TR 38.821 §4.2/§5.3).

Frames. The Earth is a sphere of radius ``R_E`` = 6371 km (TR 38.821 §4.2). The Earth-centred
frame ``E`` has its z axis through the satellite nadir; the satellite is at ``(0, 0, R_E + h)``.
The simulation plane is the azimuthal equidistant projection of the sphere centred on the nadir:
a point at great-circle distance ``s`` and azimuth ``φ`` from the nadir has plane coordinates
``s·(cos φ, sin φ)``. Radial distances and azimuths seen from the nadir are exact; local distances
near a point at central angle γ are shrunk tangentially by ``sin γ / γ`` (0.4 % at 950 km, which
is the ground range of a LEO-600 satellite at 30° elevation).

Closed forms (central angle ``γ = s / R_E``, ``r_s = R_E + h_sat``, ``r_u = R_E + h_ut``):

* slant range ``d = √(r_s² + r_u² − 2 r_s r_u cos γ)``;
* elevation at the UE ``sin ε = (r_s cos γ − r_u) / d``;
* nadir angle at the satellite ``cos η = (r_s − r_u cos γ) / d``;
* slant range from the elevation (TR 38.821 §4.2, eq. for d)
  ``d(ε) = −R_E sin ε + √(R_E² sin² ε + h² + 2 h R_E)``;
* circular-orbit speed ``v = √(GM / r_s)``; Doppler of a satellite with velocity ``V`` seen at
  ``U`` (Earth rotation ignored) ``f_D = f_c/c · (U − P)·V / |U − P|``;
* round-trip time of the UE ↔ gNB link: ``2 d_service / c`` (regenerative payload) or
  ``2 (d_service + d_feeder) / c`` (transparent payload, TR 38.821 §5.3.2); K_offset ≥ RTT in slots
  (TS 38.213 §9.2.3, TS 38.300 §16.14.2).

PT-BR: Geometria do satélite sobre uma Terra esférica (TR 38.811 §4.2/§6.6, TR 38.821 §4.2/§5.3).

Referenciais. A Terra é uma esfera de raio ``R_E`` = 6371 km (TR 38.821 §4.2). O referencial centrado na Terra
``E`` tem o eixo z passando pelo nadir do satélite; o satélite fica em ``(0, 0, R_E + h)``. O plano da simulação
é a projeção azimutal equidistante da esfera centrada no nadir: um ponto a distância de grande círculo ``s`` e
azimute ``φ`` a partir do nadir tem coordenadas no plano ``s·(cos φ, sin φ)``. Distâncias radiais e azimutes
vistos do nadir são exatos; distâncias locais perto de um ponto de ângulo central γ encolhem tangencialmente por
``sin γ / γ`` (0,4 % a 950 km, que é o alcance no solo de um satélite LEO-600 a 30° de elevação).

Formas fechadas: ver a lista acima (distância oblíqua, elevação no UE, ângulo de nadir no satélite, distância
oblíqua a partir da elevação, velocidade de órbita circular, Doppler sem rotação da Terra, tempo de ida e volta
do enlace UE ↔ gNB com carga útil regenerativa ou transparente, K_offset ≥ RTT em slots).
"""

from __future__ import annotations

import math

import numpy as np

#: Earth radius [m] (TR 38.821 §4.2) / PT: raio da Terra [m] (TR 38.821 §4.2).
EARTH_RADIUS_M = 6_371_000.0
#: Standard gravitational parameter of the Earth [m³/s²] / PT: parâmetro gravitacional padrão da Terra [m³/s²].
GM_EARTH = 3.986004418e14
#: Speed of light [m/s] / PT: velocidade da luz [m/s].
SPEED_OF_LIGHT = 299_792_458.0


# ----------------------------------------------------------------------------- closed forms / formas fechadas
def slant_geometry(
    s_m: np.ndarray, h_sat_m: np.ndarray | float, h_ut_m: np.ndarray | float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(slant_m, elevation_deg, nadir_deg)`` of a UE at ground distance ``s_m`` from the nadir.

    Arrays broadcast (e.g. ``s [C,U]``, ``h_sat [C,1]``, ``h_ut [1,U]``). A UE below the horizon has a
    negative elevation.

    PT-BR: ``(slant_m, elevation_deg, nadir_deg)`` de um UE a distância no solo ``s_m`` do nadir. Os arrays fazem
    broadcast (p.ex. ``s [C,U]``, ``h_sat [C,1]``, ``h_ut [1,U]``). Um UE abaixo do horizonte tem elevação negativa.
    """
    g = np.asarray(s_m, dtype=float) / EARTH_RADIUS_M
    rs = EARTH_RADIUS_M + np.asarray(h_sat_m, dtype=float)
    ru = EARTH_RADIUS_M + np.asarray(h_ut_m, dtype=float)
    cg = np.cos(g)
    d = np.sqrt(np.maximum(rs * rs + ru * ru - 2.0 * rs * ru * cg, 1e-12))
    sin_e = np.clip((rs * cg - ru) / d, -1.0, 1.0)
    cos_n = np.clip((rs - ru * cg) / d, -1.0, 1.0)
    return d, np.degrees(np.arcsin(sin_e)), np.degrees(np.arccos(cos_n))


def slant_from_elevation(elevation_deg: np.ndarray | float, h_sat_m: float) -> np.ndarray:
    """Slant range [m] at elevation ε (TR 38.821 §4.2): ``−R sin ε + √(R² sin² ε + h² + 2hR)``.

    PT-BR: Distância oblíqua [m] na elevação ε (TR 38.821 §4.2): ``−R sin ε + √(R² sin² ε + h² + 2hR)``.
    """
    se = np.sin(np.radians(np.asarray(elevation_deg, dtype=float)))
    r = EARTH_RADIUS_M
    return -r * se + np.sqrt(r * r * se * se + h_sat_m * h_sat_m + 2.0 * h_sat_m * r)


def ground_distance_from_elevation(elevation_deg: float, h_sat_m: float) -> float:
    """Great-circle distance [m] from the nadir to the point that sees the satellite at elevation ε.

    γ = 90° − ε − η with sin η = R cos ε / (R + h) (sine rule in the Earth-centre/UE/satellite triangle).

    PT-BR: Distância de grande círculo [m] do nadir ao ponto que vê o satélite na elevação ε. γ = 90° − ε − η com
    sin η = R cos ε / (R + h) (lei dos senos no triângulo centro da Terra/UE/satélite).
    """
    e = math.radians(elevation_deg)
    eta = math.asin(EARTH_RADIUS_M * math.cos(e) / (EARTH_RADIUS_M + h_sat_m))
    return EARTH_RADIUS_M * max(math.pi / 2.0 - e - eta, 0.0)


def orbital_speed_mps(h_sat_m: float) -> float:
    """Speed of a circular orbit at altitude ``h_sat_m`` (``√(GM/r)``).

    PT-BR: Velocidade de uma órbita circular na altitude ``h_sat_m`` (``√(GM/r)``).
    """
    return math.sqrt(GM_EARTH / (EARTH_RADIUS_M + h_sat_m))


def ground_track_speed_mps(h_sat_m: float) -> float:
    """Speed of the nadir on the ground, ``v·R/(R+h)`` (Earth rotation ignored).

    PT-BR: Velocidade do nadir no solo, ``v·R/(R+h)`` (rotação da Terra ignorada).
    """
    return orbital_speed_mps(h_sat_m) * EARTH_RADIUS_M / (EARTH_RADIUS_M + h_sat_m)


# ----------------------------------------------------------------------------- frames / referenciais
def plane_to_earth(xy: np.ndarray, h_m: np.ndarray | float = 0.0) -> np.ndarray:
    """Plane coordinates ``[...,2]`` (azimuthal equidistant, nadir at the origin) → frame ``E`` ``[...,3]``.

    PT-BR: Coordenadas do plano ``[...,2]`` (azimutal equidistante, nadir na origem) → referencial ``E`` ``[...,3]``.
    """
    xy = np.asarray(xy, dtype=float)
    s = np.hypot(xy[..., 0], xy[..., 1])
    g = s / EARTH_RADIUS_M
    phi = np.arctan2(xy[..., 1], xy[..., 0])
    r = EARTH_RADIUS_M + np.asarray(h_m, dtype=float)
    sg = np.sin(g)
    return np.stack([r * sg * np.cos(phi), r * sg * np.sin(phi), r * np.cos(g)], axis=-1)


def earth_to_plane(p: np.ndarray) -> np.ndarray:
    """Frame ``E`` point ``[...,3]`` → plane coordinates ``[...,2]`` of its ground projection.

    PT-BR: Ponto do referencial ``E`` ``[...,3]`` → coordenadas no plano ``[...,2]`` da sua projeção no solo.
    """
    p = np.asarray(p, dtype=float)
    rho = np.hypot(p[..., 0], p[..., 1])
    s = EARTH_RADIUS_M * np.arctan2(rho, p[..., 2])
    phi = np.arctan2(p[..., 1], p[..., 0])
    return np.stack([s * np.cos(phi), s * np.sin(phi)], axis=-1)


def satellite_position(h_sat_m: float) -> np.ndarray:
    """Satellite position ``[3]`` in frame ``E`` (above the origin of the plane).

    PT-BR: Posição do satélite ``[3]`` no referencial ``E`` (acima da origem do plano).
    """
    return np.array([0.0, 0.0, EARTH_RADIUS_M + h_sat_m])


def direction_from_orientation(alpha_deg: np.ndarray, beta_deg: np.ndarray) -> np.ndarray:
    """Unit boresight ``[...,3]`` of a satellite beam: azimuth α from +x, downtilt β below the local horizontal.

    PT-BR: Apontamento unitário ``[...,3]`` de um feixe de satélite: azimute α a partir de +x, inclinação β abaixo
    da horizontal local.
    """
    a = np.radians(np.asarray(alpha_deg, dtype=float))
    b = np.radians(np.asarray(beta_deg, dtype=float))
    return np.stack([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), -np.sin(b)], axis=-1)


def orientation_of(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of :func:`direction_from_orientation`: ``(alpha_deg, beta_deg)`` of unit vectors ``[...,3]``.

    PT-BR: Inversa de :func:`direction_from_orientation`: ``(alpha_deg, beta_deg)`` de vetores unitários ``[...,3]``.
    """
    d = np.asarray(direction, dtype=float)
    alpha = np.degrees(np.arctan2(d[..., 1], d[..., 0]))
    beta = np.degrees(np.arcsin(np.clip(-d[..., 2], -1.0, 1.0)))
    return alpha, beta


def antenna_frame(h_sat_m: float, ref_xy: np.ndarray, h_ref_m: float = 0.0) -> np.ndarray:
    """``[3,3]`` rows ``(x_a, y_a, z_a)`` of the satellite antenna frame whose boresight ``z_a`` points at the
    reference point ``ref_xy`` (centre of the beam grid). Direction cosines in this frame are the (u, v)
    coordinates of TR 38.821 §6.1.1.1 (beam layout in the UV plane).

    PT-BR: Linhas ``(x_a, y_a, z_a)`` ``[3,3]`` do referencial da antena do satélite cujo apontamento ``z_a`` aponta
    para o ponto de referência ``ref_xy`` (centro da grade de feixes). Os cossenos diretores nesse referencial são as
    coordenadas (u, v) da TR 38.821 §6.1.1.1 (layout de feixes no plano UV).
    """
    p = satellite_position(h_sat_m)
    z = plane_to_earth(np.asarray(ref_xy, dtype=float), h_ref_m) - p
    z = z / np.linalg.norm(z)
    # x_a: in the plane (z_a, +x), perpendicular to z_a; y_a completes a right-handed frame
    # PT: x_a: no plano (z_a, +x), perpendicular a z_a; y_a completa um referencial dextrógiro
    ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = ref - np.dot(ref, z) * z
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])


def uv_to_plane(uv: np.ndarray, h_sat_m: float, frame: np.ndarray, h_ut_m: float = 0.0) -> np.ndarray:
    """Ground point ``[...,2]`` hit by the ray of direction cosines ``uv [...,2]`` (NaN if it misses the Earth).

    PT-BR: Ponto no solo ``[...,2]`` atingido pelo raio de cossenos diretores ``uv [...,2]`` (NaN se não atinge a
    Terra).
    """
    uv = np.asarray(uv, dtype=float)
    n = np.sqrt(np.maximum(1.0 - uv[..., 0] ** 2 - uv[..., 1] ** 2, 0.0))
    w = uv[..., :1] * frame[0] + uv[..., 1:2] * frame[1] + n[..., None] * frame[2]
    p = satellite_position(h_sat_m)
    ru = EARTH_RADIUS_M + h_ut_m
    b = w @ p
    disc = b * b - (p @ p - ru * ru)
    t = -b - np.sqrt(np.where(disc >= 0.0, disc, np.nan))
    hit = p + t[..., None] * w
    return earth_to_plane(hit)


def plane_to_uv(xy: np.ndarray, h_sat_m: float, frame: np.ndarray, h_ut_m: float = 0.0) -> np.ndarray:
    """Direction cosines ``[...,2]`` in the antenna frame of the ground points ``xy [...,2]``.

    PT-BR: Cossenos diretores ``[...,2]`` no referencial da antena dos pontos no solo ``xy [...,2]``.
    """
    w = plane_to_earth(xy, h_ut_m) - satellite_position(h_sat_m)
    w = w / np.linalg.norm(w, axis=-1, keepdims=True)
    return np.stack([w @ frame[0], w @ frame[1]], axis=-1)


# ----------------------------------------------------------------------------- per-link quantities / por enlace
def layout_geometry(cell_pos_m: np.ndarray, ue_pos_m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(slant_m, elevation_deg, nadir_deg)`` ``[C,U]`` for satellites at ``cell_pos_m [C,3]`` (nadir = cell x, y)
    and UEs at ``ue_pos_m [U,3]`` (the engine's planar distance is the ground distance from the nadir).

    PT-BR: ``(slant_m, elevation_deg, nadir_deg)`` ``[C,U]`` para satélites em ``cell_pos_m [C,3]`` (nadir = x, y da
    célula) e UEs em ``ue_pos_m [U,3]`` (a distância planar do motor é a distância no solo a partir do nadir).
    """
    cp = np.asarray(cell_pos_m, dtype=float)
    up = np.asarray(ue_pos_m, dtype=float)
    s = np.hypot(up[None, :, 0] - cp[:, None, 0], up[None, :, 1] - cp[:, None, 1])
    return slant_geometry(s, cp[:, 2:3], up[None, :, 2])


def doppler_hz(
    ue_pos_m: np.ndarray, h_sat_m: float, fc_hz: float, heading_deg: float = 0.0, speed_mps: float | None = None
) -> np.ndarray:
    """Doppler shift ``[U]`` of the service link of each UE (satellite above the origin, moving along
    ``heading_deg``; ``speed_mps`` None = circular-orbit speed, 0 for a geostationary satellite).

    PT-BR: Desvio Doppler ``[U]`` do enlace de serviço de cada UE (satélite acima da origem, movendo-se na direção
    ``heading_deg``; ``speed_mps`` None = velocidade de órbita circular, 0 para um satélite geoestacionário).
    """
    up = np.asarray(ue_pos_m, dtype=float)
    v = orbital_speed_mps(h_sat_m) if speed_mps is None else float(speed_mps)
    hd = math.radians(heading_deg)
    vel = v * np.array([math.cos(hd), math.sin(hd), 0.0])
    rel = plane_to_earth(up[..., :2], up[..., 2]) - satellite_position(h_sat_m)
    rng = np.linalg.norm(rel, axis=-1)
    return fc_hz / SPEED_OF_LIGHT * (rel @ vel) / rng


def rtt_s(
    slant_service_m: np.ndarray | float,
    h_sat_m: float,
    payload: str = "transparent",
    feeder_elevation_deg: float = 10.0,
    feeder_length_m: float | None = None,
) -> np.ndarray:
    """UE ↔ gNB round-trip time [s] (TR 38.821 §5.3.2). Transparent payload: the feeder link (gateway at
    ``feeder_elevation_deg``, or ``feeder_length_m``) is added; regenerative: service link only.

    PT-BR: Tempo de ida e volta UE ↔ gNB [s] (TR 38.821 §5.3.2). Carga útil transparente: o enlace de alimentação
    (gateway em ``feeder_elevation_deg``, ou ``feeder_length_m``) é somado; regenerativo: apenas o enlace de serviço.
    """
    d = np.asarray(slant_service_m, dtype=float)
    if payload == "regenerative":
        return 2.0 * d / SPEED_OF_LIGHT
    if payload != "transparent":
        raise ValueError("payload must be 'transparent' or 'regenerative'")
    feeder = float(slant_from_elevation(feeder_elevation_deg, h_sat_m)) if feeder_length_m is None else feeder_length_m
    return 2.0 * (d + feeder) / SPEED_OF_LIGHT


def k_offset_slots(rtt: float, slot_duration_s: float) -> int:
    """Smallest K_offset [slot] covering ``rtt`` (TS 38.300 §16.14.2: K_offset ≥ the UE-gNB RTT).

    PT-BR: Menor K_offset [slot] que cobre ``rtt`` (TS 38.300 §16.14.2: K_offset ≥ o RTT UE-gNB).
    """
    return max(0, math.ceil(rtt / slot_duration_s - 1e-9))
