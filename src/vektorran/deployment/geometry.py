"""Planar geometry helpers for deployments (hexagonal lattice, wrap-around, polygons).

Conventions (``deployment.md`` §4): hexagonal lattice with basis
``a1 = D (1, 0)``, ``a2 = D (1/2, √3/2)`` (eq. D-1), sites at axial coordinates ``(q, r)``
with ``max(|q|, |r|, |q + r|) ≤ n_rings``; the Voronoi cell of a site is a pointy-top
hexagon of circumradius ``R = D/√3`` with vertices at 30° + 60° k. Wrap-around offsets
follow eq. (D-3): ``w_1 = (n+1) a1 + n a2`` rotated by multiples of 60°.

Everything is vectorized over points (``[N,2]`` arrays); no per-UE Python loops.

PT-BR: Utilitários de geometria plana para implantações (reticulado hexagonal, wrap-around, polígonos).

Convenções (``deployment.md`` §4): reticulado hexagonal com base ``a1 = D (1, 0)``, ``a2 = D (1/2, √3/2)``
(eq. D-1), sítios nas coordenadas axiais ``(q, r)`` com ``max(|q|, |r|, |q + r|) ≤ n_rings``; a célula de
Voronoi de um sítio é um hexágono "pointy-top" de circunraio ``R = D/√3`` com vértices em 30° + 60° k. Os
deslocamentos de wrap-around seguem a eq. (D-3): ``w_1 = (n+1) a1 + n a2`` girado de múltiplos de 60°.

Tudo é vetorizado sobre pontos (arrays ``[N,2]``); sem laços Python por UE.
"""

from __future__ import annotations

import numpy as np

Array = np.ndarray

SQRT3 = float(np.sqrt(3.0))


# ----------------------------------------------------------------------------- hex lattice / reticulado hexagonal
def n_hex_sites(n_rings: int) -> int:
    """S = 1 + 3 n (n + 1) (``deployment.md`` §4.1).

    PT-BR: S = 1 + 3 n (n + 1) (``deployment.md`` §4.1).
    """
    return 1 + 3 * n_rings * (n_rings + 1)


def axial_to_xy(q: Array, r: Array, isd_m: float) -> Array:
    """[N,2] positions ``q a1 + r a2`` (eq. D-1).

    PT-BR: [N,2] posições ``q a1 + r a2`` (eq. D-1).
    """
    q = np.asarray(q, dtype=float)
    r = np.asarray(r, dtype=float)
    return np.column_stack([isd_m * (q + 0.5 * r), isd_m * (SQRT3 / 2.0) * r])


def xy_to_axial_round(xy: Array, isd_m: float) -> tuple[Array, Array]:
    """Axial coordinates (int) of the lattice site whose hexagon contains each point.

    Cube rounding of the fractional axial coordinates gives the nearest lattice point
    (the hexagons are the Voronoi cells of the triangular lattice).

    PT-BR: Coordenadas axiais (int) do sítio do reticulado cujo hexágono contém cada ponto.

    O arredondamento cúbico das coordenadas axiais fracionárias dá o ponto do reticulado mais próximo (os hexágonos
    são as células de Voronoi do reticulado triangular).
    """
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    r = xy[:, 1] / (isd_m * SQRT3 / 2.0)
    q = xy[:, 0] / isd_m - r / 2.0
    s = -q - r
    rq, rr, rs = np.round(q), np.round(r), np.round(s)
    dq, dr, ds = np.abs(rq - q), np.abs(rr - r), np.abs(rs - s)
    fix_q = (dq > dr) & (dq > ds)
    fix_r = ~fix_q & (dr > ds)
    rq = np.where(fix_q, -rr - rs, rq)
    rr = np.where(fix_r, -rq - rs, rr)
    return rq.astype(np.int64), rr.astype(np.int64)


def hex_ring(q: Array, r: Array) -> Array:
    """Hex distance of axial coordinates to the origin (ring index).

    PT-BR: Distância hexagonal das coordenadas axiais à origem (índice do anel).
    """
    q, r = np.asarray(q), np.asarray(r)
    return np.maximum(np.maximum(np.abs(q), np.abs(r)), np.abs(q + r))


def hex_site_axial(n_rings: int) -> tuple[Array, Array]:
    """Axial coordinates of the S sites in canonical order: centre, then ring 1
    counter-clockwise starting at azimuth 0°, then ring 2, ... (``deployment.md`` §4.1).

    PT-BR: Coordenadas axiais dos S sítios em ordem canônica: centro, depois o anel 1 em sentido anti-horário a partir
    do
    azimute 0°, depois o anel 2, ... (``deployment.md`` §4.1).
    """
    qs, rs = [], []
    for q in range(-n_rings, n_rings + 1):
        for r in range(max(-n_rings, -q - n_rings), min(n_rings, -q + n_rings) + 1):
            qs.append(q)
            rs.append(r)
    qa, ra = np.asarray(qs, dtype=np.int64), np.asarray(rs, dtype=np.int64)
    xy = axial_to_xy(qa, ra, 1.0)
    ang = np.round(np.mod(np.degrees(np.arctan2(xy[:, 1], xy[:, 0])), 360.0), 9) % 360.0
    order = np.lexsort((ang, hex_ring(qa, ra)))
    return qa[order], ra[order]


def hex_site_positions(n_rings: int, isd_m: float) -> Array:
    """[S,2] site positions in canonical order.

    PT-BR: [S,2] posições dos sítios em ordem canônica.
    """
    q, r = hex_site_axial(n_rings)
    return axial_to_xy(q, r, isd_m)


def hex_wrap_offsets(n_rings: int, isd_m: float) -> Array:
    """[7,2] wrap-around offsets ``[(0,0), w_1, …, w_6]`` (eq. D-3, i = n+1, j = n).

    PT-BR: [7,2] deslocamentos de wrap-around ``[(0,0), w_1, …, w_6]`` (eq. D-3, i = n+1, j = n).
    """
    w1 = axial_to_xy(np.array([n_rings + 1]), np.array([n_rings]), isd_m)[0]
    ang = np.radians(60.0 * np.arange(6))
    c, s = np.cos(ang), np.sin(ang)
    w = np.column_stack([c * w1[0] - s * w1[1], s * w1[0] + c * w1[1]])
    return np.vstack([np.zeros((1, 2)), w])


def hex_vertices(center_xy: Array, isd_m: float) -> Array:
    """[S,6,2] vertices (counter-clockwise, at 30° + 60° k) of the site hexagons.

    PT-BR: [S,6,2] vértices (anti-horário, em 30° + 60° k) dos hexágonos dos sítios.
    """
    center_xy = np.asarray(center_xy, dtype=float).reshape(-1, 2)
    big_r = isd_m / SQRT3
    ang = np.radians(30.0 + 60.0 * np.arange(6))
    off = big_r * np.column_stack([np.cos(ang), np.sin(ang)])
    return center_xy[:, None, :] + off[None, :, :]


def in_hex_cluster(xy: Array, n_rings: int, isd_m: float) -> Array:
    """[N] bool — point lies in the union of the hexagons of the ``n_rings`` cluster
    (centred at the origin).

    PT-BR: [N] bool — o ponto está na união dos hexágonos do cluster de ``n_rings`` (centrado na origem).
    """
    q, r = xy_to_axial_round(xy, isd_m)
    return hex_ring(q, r) <= n_rings


def union_outline(polys: Array, decimals: int = 6) -> Array:
    """[V,2] outer boundary of the union of edge-sharing convex polygons ``[P,K,2]``
    (each counter-clockwise). Interior edges (shared by two polygons in opposite
    directions) are removed and the remaining edges are chained.

    PT-BR: [V,2] contorno externo da união de polígonos convexos que compartilham arestas ``[P,K,2]`` (cada um
    anti-horário). As arestas internas (compartilhadas por dois polígonos em sentidos opostos) são removidas e as
    restantes são encadeadas.
    """
    polys = np.asarray(polys, dtype=float)
    starts = polys.reshape(-1, 2)
    ends = np.roll(polys, -1, axis=1).reshape(-1, 2)

    def key(p: Array) -> tuple[float, float]:
        return (round(float(p[0]), decimals) + 0.0, round(float(p[1]), decimals) + 0.0)

    edges = {(key(a), key(b)): (a, b) for a, b in zip(starts, ends, strict=True)}
    boundary = {k: v for k, v in edges.items() if (k[1], k[0]) not in edges}
    nxt = {k[0]: k[1] for k in boundary}
    if not nxt:
        return np.zeros((0, 2))
    first = min(nxt)
    out = [first]
    cur = nxt[first]
    while cur != first and len(out) <= len(nxt):
        out.append(cur)
        cur = nxt[cur]
    return np.asarray(out, dtype=float)


# ----------------------------------------------------------------------------- wrap-around
def effective_cell_positions(cell_pos_m: Array, ue_pos_m: Array, wrap_offsets_m: Array | None) -> tuple[Array, Array]:
    """Eq. (D-4): for each (cell c, UE u) the wrap image ``x_c + w_k*`` closest (2D) to the UE.

    Returns ``pos_eff [C,U,3]`` and ``k_star [C,U]`` (index into ``wrap_offsets_m``).

    PT-BR: Eq. (D-4): para cada (célula c, UE u), a imagem de wrap ``x_c + w_k*`` mais próxima (2D) do UE.

    Devolve ``pos_eff [C,U,3]`` e ``k_star [C,U]`` (índice em ``wrap_offsets_m``).
    """
    cell = np.asarray(cell_pos_m, dtype=float)
    ue = np.asarray(ue_pos_m, dtype=float)
    n_c, n_u = cell.shape[0], ue.shape[0]
    if wrap_offsets_m is None or len(wrap_offsets_m) <= 1:
        return np.broadcast_to(cell[:, None, :], (n_c, n_u, 3)).copy(), np.zeros((n_c, n_u), dtype=np.int64)
    off = np.asarray(wrap_offsets_m, dtype=float)[:, :2]
    img = cell[None, :, None, :2] + off[:, None, None, :]  # [W,C,1,2]
    d2 = np.sum((ue[None, None, :, :2] - img) ** 2, axis=-1)  # [W,C,U]
    k = np.argmin(d2, axis=0)
    pos = np.broadcast_to(cell[:, None, :], (n_c, n_u, 3)).copy()
    pos[..., :2] += off[k]
    return pos, k


def nearest_site_distance(xy: Array, site_xy: Array, wrap_offsets_m: Array | None = None) -> tuple[Array, Array]:
    """2D distance from each point to the nearest site (or wrap image) and its index.

    PT-BR: Distância 2D de cada ponto ao sítio (ou imagem de wrap) mais próximo e o seu índice.
    """
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    site = np.asarray(site_xy, dtype=float)[:, :2]
    off = np.zeros((1, 2)) if wrap_offsets_m is None or len(wrap_offsets_m) == 0 else np.asarray(wrap_offsets_m)[:, :2]
    img = (site[None, :, :] + off[:, None, :]).reshape(-1, 2)  # [W*S,2]
    d = np.hypot(xy[:, None, 0] - img[None, :, 0], xy[:, None, 1] - img[None, :, 1])
    j = np.argmin(d, axis=1)
    return d[np.arange(xy.shape[0]), j], j % site.shape[0]


def fold_by_nearest_site(xy: Array, site_xy: Array, wrap_offsets_m: Array) -> Array:
    """Map points back into the wrap-around cluster: find the closest site image
    ``s + w_k`` and translate by ``-w_k`` (hexagonal layouts, ``mobility.md`` §4.6).

    PT-BR: Traz pontos de volta para dentro do cluster de wrap-around: acha a imagem de sítio ``s + w_k`` mais próxima e
    translada por ``-w_k`` (layouts hexagonais, ``mobility.md`` §4.6).
    """
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    site = np.asarray(site_xy, dtype=float)[:, :2]
    off = np.asarray(wrap_offsets_m, dtype=float)[:, :2]
    img = site[None, :, :] + off[:, None, :]  # [W,S,2]
    d2 = np.sum((xy[:, None, None, :] - img[None]) ** 2, axis=-1).reshape(xy.shape[0], -1)
    k = np.argmin(d2, axis=1) // site.shape[0]
    return xy - off[k]


# ----------------------------------------------------------------------------- polygons / polígonos
def points_in_polygon(xy: Array, poly: Array) -> Array:
    """[N] bool — even-odd ray casting (points on the boundary may go either way).

    PT-BR: [N] bool — ray casting par-ímpar (pontos sobre o contorno podem cair de qualquer lado).
    """
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    poly = np.asarray(poly, dtype=float)
    if is_axis_rectangle(poly):  # fast path / PT: caminho rápido
        lo, hi = poly.min(axis=0), poly.max(axis=0)
        return np.all((xy > lo) & (xy < hi), axis=1)
    x, y = xy[:, 0:1], xy[:, 1:2]
    x1, y1 = poly[None, :, 0], poly[None, :, 1]
    x2, y2 = np.roll(poly[:, 0], -1)[None, :], np.roll(poly[:, 1], -1)[None, :]
    cond = (y1 > y) != (y2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xint = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
    cross = cond & (x < xint)
    return (np.count_nonzero(cross, axis=1) % 2) == 1


def is_axis_rectangle(poly: Array | None) -> bool:
    """True if ``poly`` is a 4-vertex axis-aligned rectangle.

    PT-BR: True se ``poly`` for um retângulo de 4 vértices alinhado aos eixos.
    """
    if poly is None:
        return False
    p = np.asarray(poly, dtype=float)
    if p.shape != (4, 2):
        return False
    xs, ys = np.unique(np.round(p[:, 0], 9)), np.unique(np.round(p[:, 1], 9))
    return xs.size == 2 and ys.size == 2


def rectangle_polygon(x0: float, x1: float, y0: float, y1: float) -> Array:
    """[4,2] counter-clockwise rectangle.

    PT-BR: [4,2] retângulo em sentido anti-horário.
    """
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def sample_in_polygon(rng: np.random.Generator, poly: Array, n: int) -> Array:
    """[n,2] uniform points in a polygon (rejection in the bounding box, batched).

    PT-BR: [n,2] pontos uniformes em um polígono (rejeição na caixa envolvente, em lotes).
    """
    poly = np.asarray(poly, dtype=float)
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    out = np.empty((n, 2))
    filled = 0
    while filled < n:
        need = n - filled
        cand = rng.uniform(lo, hi, size=(max(2 * need, 16), 2))
        ok = cand[points_in_polygon(cand, poly)][:need]
        out[filled : filled + ok.shape[0]] = ok
        filled += ok.shape[0]
    return out
