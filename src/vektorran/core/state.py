"""Struct-of-arrays state containers and vectorized geometry/unit helpers.

Nothing here holds one Python object per UE: every attribute is a NumPy column.

PT-BR: Contêineres de estado struct-of-arrays e utilitários vetorizados de geometria/unidades.

Nada aqui guarda um objeto Python por UE: todo atributo é uma coluna NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Array = np.ndarray


# ----------------------------------------------------------------------------- units / unidades
def db2lin(x_db: Array | float) -> Array:
    return np.power(10.0, np.asarray(x_db) / 10.0)


def lin2db(x_lin: Array | float, floor: float = 1e-30) -> Array:
    return 10.0 * np.log10(np.maximum(np.asarray(x_lin, dtype=float), floor))


def dbm2mw(x_dbm: Array | float) -> Array:
    return db2lin(x_dbm)


def mw2dbm(x_mw: Array | float) -> Array:
    return lin2db(x_mw)


def thermal_noise_dbm(bandwidth_hz: float, noise_figure_db: float = 0.0) -> float:
    """kTB at 290 K (-174 dBm/Hz) plus noise figure.

    PT-BR: kTB a 290 K (-174 dBm/Hz) mais a figura de ruído.
    """
    return float(-174.0 + 10.0 * np.log10(bandwidth_hz) + noise_figure_db)


# ----------------------------------------------------------------------------- state / estado
@dataclass
class CellState:
    """[C] columns. ``pos_m`` [C,3], ``azimuth_deg`` [C], ``site`` [C], ``tx_power_dbm`` [C].

    PT-BR: Colunas [C]. ``pos_m`` [C,3], ``azimuth_deg`` [C], ``site`` [C], ``tx_power_dbm`` [C].
    """

    pos_m: Array
    azimuth_deg: Array
    site: Array
    tx_power_dbm: Array

    @property
    def n(self) -> int:
        return int(self.pos_m.shape[0])

    @property
    def height_m(self) -> Array:
        return self.pos_m[:, 2]


@dataclass
class UeState:
    """[U] columns. ``pos_m``/``vel_mps`` [U,3], ``indoor`` [U] bool, ``serving_cell`` [U].

    PT-BR: Colunas [U]. ``pos_m``/``vel_mps`` [U,3], ``indoor`` [U] bool, ``serving_cell`` [U].
    """

    pos_m: Array
    vel_mps: Array
    indoor: Array
    serving_cell: Array

    @property
    def n(self) -> int:
        return int(self.pos_m.shape[0])

    @property
    def height_m(self) -> Array:
        return self.pos_m[:, 2]


@dataclass
class LinkState:
    """[C,U] link columns (large scale), refreshed per UE column when the UE has moved more
    than ``simulation.ls_update_distance_m`` (``LinkSet`` of the fading spec).

    Geometry: ``d2d_m``, ``d3d_m`` (wrap-around applied), GCS angles of the UE seen from the
    cell ``theta_deg`` (zenith) / ``phi_deg`` (azimuth), plus ``az_rel_deg`` (relative to the
    boresight, [-180,180)) and ``el_deg`` (elevation). Large scale: ``los`` bool,
    ``pathloss_db`` (incl. O2I), ``shadowing_db`` (positive = gain), ``antenna_gain_db``,
    ``coupling_db = G - PL + SF`` and ``rx_rb_mw`` (received power per RB if the cell
    transmits on it). ``ue_vel_mps`` [U,3] is a reference to the UE velocities (Doppler).
    v1.1: ``serving_cell`` [U] (current serving cell, -1 none) and ``ue_pos_m`` [U,3] (current
    UE positions) — kept up to date by the engine; ``version`` is bumped whenever the large
    scale *or the serving cell* of any UE changes.

    PT-BR: Colunas de enlace [C,U] (grande escala), atualizadas por coluna de UE quando o UE se moveu mais que
    ``simulation.ls_update_distance_m`` (``LinkSet`` da spec de desvanecimento).

    Geometria: ``d2d_m``, ``d3d_m`` (com wrap-around), ângulos GCS do UE visto da célula ``theta_deg`` (zênite) /
    ``phi_deg`` (azimute), mais ``az_rel_deg`` (relativo ao apontamento, [-180,180)) e ``el_deg`` (elevação). Grande
    escala: ``los`` bool, ``pathloss_db`` (incl. O2I), ``shadowing_db`` (positivo = ganho), ``antenna_gain_db``,
    ``coupling_db = G - PL + SF`` e ``rx_rb_mw`` (potência recebida por RB se a célula transmitir nele).
    ``ue_vel_mps`` [U,3] é uma referência às velocidades dos UEs (Doppler). v1.1: ``serving_cell`` [U] (célula
    servidora atual, -1 nenhuma) e ``ue_pos_m`` [U,3] (posições atuais dos UEs) — mantidos atualizados pelo motor;
    ``version`` é incrementado sempre que a grande escala *ou a célula servidora* de qualquer UE muda.
    """

    d2d_m: Array
    d3d_m: Array
    az_rel_deg: Array
    el_deg: Array
    los: Array
    pathloss_db: Array
    shadowing_db: Array
    antenna_gain_db: Array
    coupling_db: Array
    rx_rb_mw: Array
    theta_deg: Array | None = None
    phi_deg: Array | None = None
    ue_vel_mps: Array | None = None
    serving_cell: Array | None = None
    ue_pos_m: Array | None = None
    version: int = 0
    extra: dict[str, Array] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        return self.d2d_m.shape  # type: ignore[return-value]

    def rx_rb_dbm(self) -> Array:
        return mw2dbm(self.rx_rb_mw)


LinkSet = LinkState


# ----------------------------------------------------------------------------- geometry / geometria
def link_geometry(
    cell_pos_m: Array,
    cell_azimuth_deg: Array,
    ue_pos_m: Array,
    wrap_offsets_m: Array | None = None,
) -> tuple[Array, Array, Array, Array]:
    """Vectorized cell→UE geometry.

    Returns ``d2d_m, d3d_m, az_rel_deg, el_deg`` each [C,U]. With ``wrap_offsets_m`` [W,2]
    (wrap-around, TR 38.901 §7.8 / ``deployment.md`` §4.2) every cell is seen at the image
    ``cell + offset_w`` closest (in 2D) to the UE. Use :func:`gcs_angles` for θ/φ.

    PT-BR: Geometria célula→UE vetorizada.

    Devolve ``d2d_m, d3d_m, az_rel_deg, el_deg``, cada um [C,U]. Com ``wrap_offsets_m`` [W,2] (wrap-around,
    TR 38.901 §7.8 / ``deployment.md`` §4.2) toda célula é vista na imagem ``cell + offset_w`` mais próxima (em 2D)
    do UE. Use :func:`gcs_angles` para θ/φ.
    """
    delta = _delta(cell_pos_m, ue_pos_m, wrap_offsets_m)
    d2d = np.hypot(delta[..., 0], delta[..., 1])
    d3d = np.sqrt(d2d**2 + delta[..., 2] ** 2)
    az = np.degrees(np.arctan2(delta[..., 1], delta[..., 0]))
    az_rel = (az - cell_azimuth_deg[:, None] + 180.0) % 360.0 - 180.0
    el = np.degrees(np.arctan2(delta[..., 2], np.maximum(d2d, 1e-9)))
    return d2d, d3d, az_rel, el


def _delta(cell_pos_m: Array, ue_pos_m: Array, wrap_offsets_m: Array | None) -> Array:
    delta = ue_pos_m[None, :, :] - cell_pos_m[:, None, :]  # [C,U,3]
    if wrap_offsets_m is None or len(wrap_offsets_m) <= 1:
        return delta
    off = np.asarray(wrap_offsets_m, dtype=float)[:, :2]  # [W,2]
    cand = delta[None, :, :, :2] - off[:, None, None, :]  # [W,C,U,2]
    best = np.argmin(np.einsum("wcuk,wcuk->wcu", cand, cand), axis=0)  # [C,U]
    out = delta.copy()
    out[..., :2] = np.take_along_axis(cand, best[None, ..., None], axis=0)[0]
    return out


def gcs_angles(az_rel_deg: Array, el_deg: Array, cell_azimuth_deg: Array) -> tuple[Array, Array]:
    """GCS zenith θ and azimuth φ (wrapped to (-180,180]) of the UE seen from each cell.

    PT-BR: Zênite θ e azimute φ GCS (reduzido a (-180,180]) do UE visto de cada célula.
    """
    phi = (az_rel_deg + cell_azimuth_deg[:, None] + 180.0) % 360.0 - 180.0
    return 90.0 - el_deg, phi


def group_by(index: Array, n_groups: int) -> tuple[Array, Array]:
    """Stable grouping helper: returns ``(order, starts)`` such that
    ``index[order]`` is sorted and group ``g`` occupies ``order[starts[g]:starts[g+1]]``
    (``starts`` has ``n_groups + 1`` entries).

    PT-BR: Utilitário de agrupamento estável: devolve ``(order, starts)`` tais que ``index[order]`` está ordenado e o
    grupo
    ``g`` ocupa ``order[starts[g]:starts[g+1]]`` (``starts`` tem ``n_groups + 1`` entradas).
    """
    order = np.argsort(index, kind="stable")
    counts = np.bincount(index, minlength=n_groups)
    starts = np.concatenate(([0], np.cumsum(counts)))
    return order, starts
