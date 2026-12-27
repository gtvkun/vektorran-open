"""RIS panel geometry, plane-wave steering phases and the :class:`RisView` (``docs/specs/ris.md`` §2–§3).

A panel is a planar array of ``N = N_h·N_v`` elements centred at ``c`` with unit normal ``n`` (azimuth ``α``,
downward tilt ``β``), horizontal axis ``u_h`` and vertical axis ``u_v = n × u_h``::

    n   = (cos α cos β, sin α cos β, −sin β)
    u_h = (−sin α, cos α, 0)
    p_n = (i_h − (N_h−1)/2)·d_x·u_h + (i_v − (N_v−1)/2)·d_y·u_v,   n = i_h·N_v + i_v

Far-field (plane-wave) phases of the element ``n`` for a source/destination in the unit direction ``r`` seen from
the panel centre: ``exp(j k r·p_n)`` with ``k = 2π/λ`` (the common term ``exp(−jk(d_1+d_2))`` is dropped: it only
rotates the whole cascaded path and the direct and RIS paths are combined in power, ``ris.md`` §3.3).

PT-BR: Geometria do painel RIS, fases de apontamento de onda plana e a :class:`RisView` (``docs/specs/ris.md``
§2–§3).

Um painel é um arranjo plano de ``N = N_h·N_v`` elementos centrado em ``c`` com normal unitária ``n`` (azimute
``α``, inclinação para baixo ``β``), eixo horizontal ``u_h`` e eixo vertical ``u_v = n × u_h`` (fórmulas acima).
Fases de campo distante (onda plana) do elemento ``n`` para uma fonte/destino na direção unitária ``r`` vista do
centro do painel: ``exp(j k r·p_n)`` com ``k = 2π/λ`` (o termo comum ``exp(−jk(d_1+d_2))`` é descartado: apenas gira
todo o caminho em cascata, e os caminhos direto e RIS são combinados em potência, ``ris.md`` §3.3).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Array = np.ndarray

C_LIGHT_MPS = 299_792_458.0


@dataclass
class PanelGeometry:
    """One panel: centre ``center_m`` [3], ``normal`` / ``u_h`` / ``u_v`` [3], element offsets ``elements_m``
    [N,3] (from the centre), spacings ``dx_m`` / ``dy_m`` and the controller ``cell`` (-1 = not yet chosen).

    PT-BR: Um painel: centro ``center_m`` [3], ``normal`` / ``u_h`` / ``u_v`` [3], deslocamentos dos elementos
    ``elements_m`` [N,3] (a partir do centro), espaçamentos ``dx_m`` / ``dy_m`` e a ``cell`` controladora (-1 =
    ainda não escolhida).
    """

    center_m: Array
    normal: Array
    u_h: Array
    u_v: Array
    n_h: int
    n_v: int
    dx_m: float
    dy_m: float
    elements_m: Array
    cell: int = -1

    @property
    def n_elements(self) -> int:
        return self.n_h * self.n_v

    @property
    def aperture_m(self) -> float:
        """Largest dimension D of the panel (diagonal), used by the Fraunhofer distance 2D²/λ.

        PT-BR: Maior dimensão D do painel (diagonal), usada pela distância de Fraunhofer 2D²/λ.
        """
        return float(np.hypot(self.n_h * self.dx_m, self.n_v * self.dy_m))


def panel_axes(azimuth_deg: float, tilt_deg: float) -> tuple[Array, Array, Array]:
    """Unit normal, horizontal and vertical axes of a panel (module docstring).

    PT-BR: Normal unitária e eixos horizontal e vertical de um painel (docstring do módulo).
    """
    a, b = np.radians(azimuth_deg), np.radians(tilt_deg)
    n = np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), -np.sin(b)])
    u_h = np.array([-np.sin(a), np.cos(a), 0.0])
    u_v = np.cross(n, u_h)
    return n, u_h, u_v


def make_panel(
    center_m: Array,
    azimuth_deg: float,
    tilt_deg: float,
    n_h: int,
    n_v: int,
    dx_m: float,
    dy_m: float,
    cell: int | None = None,
) -> PanelGeometry:
    """Build a :class:`PanelGeometry` (element order ``n = i_h·N_v + i_v``).

    PT-BR: Constrói uma :class:`PanelGeometry` (ordem dos elementos ``n = i_h·N_v + i_v``).
    """
    n, u_h, u_v = panel_axes(azimuth_deg, tilt_deg)
    ih, iv = np.meshgrid(np.arange(n_h) - (n_h - 1) / 2.0, np.arange(n_v) - (n_v - 1) / 2.0, indexing="ij")
    el = (ih.reshape(-1, 1) * dx_m) * u_h[None, :] + (iv.reshape(-1, 1) * dy_m) * u_v[None, :]
    return PanelGeometry(
        center_m=np.asarray(center_m, dtype=float).reshape(3),
        normal=n,
        u_h=u_h,
        u_v=u_v,
        n_h=int(n_h),
        n_v=int(n_v),
        dx_m=float(dx_m),
        dy_m=float(dy_m),
        elements_m=el,
        cell=-1 if cell is None else int(cell),
    )


def directions(center_m: Array, points_m: Array) -> tuple[Array, Array]:
    """Unit vectors [K,3] from the panel centre to ``points_m`` [K,3] and the distances [K] (m, ≥ 1 cm).

    PT-BR: Vetores unitários [K,3] do centro do painel até ``points_m`` [K,3] e as distâncias [K] (m, ≥ 1 cm).
    """
    d = np.asarray(points_m, dtype=float).reshape(-1, 3) - np.asarray(center_m, dtype=float)[None, :]
    r = np.maximum(np.linalg.norm(d, axis=1), 1e-2)
    return d / r[:, None], r


def steering(dirs: Array, elements_m: Array, k: float) -> Array:
    """Plane-wave phases ``exp(j k r·p_n)`` [K,N] of the directions ``dirs`` [K,3].

    PT-BR: Fases de onda plana ``exp(j k r·p_n)`` [K,N] das direções ``dirs`` [K,3].
    """
    return np.exp(1j * k * (np.asarray(dirs, dtype=float) @ np.asarray(elements_m, dtype=float).T))


def quantize_phases(theta: Array, bits: int | None) -> Array:
    """Uniform ``bits``-bit phase quantization to multiples of 2π/2^b (``None`` = unchanged).

    PT-BR: Quantização uniforme de fase em ``bits`` bits para múltiplos de 2π/2^b (``None`` = inalterada).
    """
    if bits is None:
        return np.asarray(theta, dtype=float)
    step = 2.0 * np.pi / (1 << int(bits))
    return np.round(np.asarray(theta, dtype=float) / step) * step


@dataclass
class RisView:
    """What a ``ris_control`` policy sees (``ris.md`` §4).

    ``panels`` [P], ``k`` wavenumber (rad/m), ``cell_dir[p]`` [C,3] / ``ue_dir[p]`` [U,3] unit vectors from the
    panel centre to the cells / UEs, ``controller`` [P] (cell of each panel), ``serving`` [U] (serving cell; before
    the first association the strongest direct link), ``visible[p]`` [U] (the UE can be reached by the RIS path:
    front half-space, and outdoor unless ``ris.indoor_loss_db`` is set) and ``version`` (changes whenever the
    geometry, the visibility or the serving cells change: a policy may cache on it).

    PT-BR: O que uma política ``ris_control`` vê (``ris.md`` §4). ``panels`` [P], ``k`` número de onda (rad/m),
    ``cell_dir[p]`` [C,3] / ``ue_dir[p]`` [U,3] vetores unitários do centro do painel até as células / UEs,
    ``controller`` [P] (célula de cada painel), ``serving`` [U] (célula servidora; antes da primeira associação o
    enlace direto mais forte), ``visible[p]`` [U] (o UE pode ser alcançado pelo caminho RIS: semiespaço frontal, e
    externo a menos que ``ris.indoor_loss_db`` seja dado) e ``version`` (muda sempre que a geometria, a
    visibilidade ou as células servidoras mudam: uma política pode usar cache nela).
    """

    panels: list[PanelGeometry]
    k: float
    cell_dir: list[Array]
    ue_dir: list[Array]
    controller: Array
    serving: Array
    visible: list[Array]
    version: int = 0
    _incident: dict[int, Array] = field(default_factory=dict, repr=False)

    @property
    def n_panels(self) -> int:
        return len(self.panels)

    @property
    def n_ues(self) -> int:
        return int(self.serving.size)

    def incident(self, p: int) -> Array:
        """[C,N] incident phases ``a_{c,n}`` of every cell on panel ``p`` (cached).

        PT-BR: [C,N] fases incidentes ``a_{c,n}`` de toda célula no painel ``p`` (em cache).
        """
        a = self._incident.get(p)
        if a is None:
            a = steering(self.cell_dir[p], self.panels[p].elements_m, self.k)
            self._incident[p] = a
        return a

    def outgoing(self, p: int, ues: Array | None = None) -> Array:
        """[n,N] outgoing phases ``b_{u,n}`` of panel ``p`` towards ``ues`` (``None`` = all).

        PT-BR: [n,N] fases de saída ``b_{u,n}`` do painel ``p`` na direção de ``ues`` (``None`` = todos).
        """
        d = self.ue_dir[p] if ues is None else self.ue_dir[p][np.asarray(ues)]
        return steering(d, self.panels[p].elements_m, self.k)

    def cascade(self, p: int, ues: Array | None = None) -> Array:
        """[n,N] phases of the controller-cell path ``a_{ctrl,n}·b_{u,n}`` (the coherent target of ``aligned``).

        PT-BR: [n,N] fases do caminho da célula controladora ``a_{ctrl,n}·b_{u,n}`` (o alvo coerente do ``aligned``).
        """
        a = self.incident(p)[int(self.controller[p])]
        return a[None, :] * self.outgoing(p, ues)

    def targets(self, p: int) -> Array:
        """[U] bool: UEs served by the controller cell of panel ``p`` and reachable through it.

        PT-BR: [U] bool: UEs servidos pela célula controladora do painel ``p`` e alcançáveis por ele.
        """
        return (self.serving == int(self.controller[p])) & self.visible[p]


def synthetic_view(
    n_cells: int = 3, n_ues: int = 12, seed: int = 0, n_panels: int = 2, n_h: int = 4, n_v: int = 4
) -> RisView:
    """Random but valid :class:`RisView` (contract tests, examples): panels at the origin region, cells and UEs
    in front of them.

    PT-BR: :class:`RisView` aleatória mas válida (testes de contrato, exemplos): painéis perto da origem, células e
    UEs na frente deles.
    """
    rng = np.random.default_rng(seed)
    lam = C_LIGHT_MPS / 3.5e9
    panels = [
        make_panel(np.array([0.0, 20.0 * p, 10.0]), 0.0, 0.0, n_h, n_v, lam / 2, lam / 2, cell=p % n_cells)
        for p in range(n_panels)
    ]
    cells = np.column_stack([rng.uniform(50, 300, n_cells), rng.uniform(-200, 200, n_cells), np.full(n_cells, 25.0)])
    ues = np.column_stack([rng.uniform(10, 200, n_ues), rng.uniform(-150, 150, n_ues), np.full(n_ues, 1.5)])
    cell_dir = [directions(pn.center_m, cells)[0] for pn in panels]
    ue_dir = [directions(pn.center_m, ues)[0] for pn in panels]
    serving = rng.integers(0, n_cells, n_ues).astype(np.int64)
    visible = [rng.random(n_ues) < 0.8 for _ in panels]
    return RisView(
        panels=panels,
        k=2 * np.pi / lam,
        cell_dir=cell_dir,
        ue_dir=ue_dir,
        controller=np.array([pn.cell for pn in panels], dtype=np.int64),
        serving=serving,
        visible=visible,
        version=1,
    )
