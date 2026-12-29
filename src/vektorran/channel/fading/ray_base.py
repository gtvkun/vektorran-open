"""Common machinery of the ray-based fading components (``cdl``, ``stochastic_38901``).

* Selection of the detailed links: the ``top_k_cells`` strongest cells of each UE (by
  ``links.rx_rb_mw``; the serving cell is always included), refreshed when ``links.version``
  changes. Links that stay selected keep their state (continuous Doppler processes).
* Per-link geometry from :class:`~vektorran.core.state.LinkState` (LOS angles, distances,
  heights) and the bound layout (sites, orientation, indoor/floor).
* Two independent coefficient states built lazily: SISO (``channel``: one BS element, one UE
  element) and MIMO (``matrix``, interfaces v1.2: ``info.n_tx`` BS ports in the
  :class:`~vektorran.core.interfaces.PortLayout` order, ``info.n_rx`` UE antennas).
* Antenna normalization ``mean`` (default): each link is scaled so that its incoherent ray
  power Σ_r ‖c_r‖²_F equals R·T (interfaces: ``E‖H_b‖²_F = R·T``, no antenna gain — the engine
  applies ``links.antenna_gain_db``); patterns and polarization (XPR) shape the spatial,
  frequency and Doppler structure only. ``los``: divide by the element power gain in the LOS
  direction instead (keeps the angular gain relative to the LOS-direction antenna gain, e.g.
  back-lobe links receive more than the large-scale gain predicts). ``none``: absolute.

Subclasses implement :meth:`_rays` (deterministic in the link keys) and optionally
:meth:`_signature` (rows whose signature changes are rebuilt) and :meth:`_evolve` (mobility
update of the ray geometry, e.g. TR 38.901 §7.6.3.2 procedure A).

PT-BR: Maquinaria comum dos componentes de desvanecimento baseados em raios (``cdl``, ``stochastic_38901``).

* Seleção dos enlaces detalhados: as ``top_k_cells`` células mais fortes de cada UE (por ``links.rx_rb_mw``; a
  célula servidora é sempre incluída), atualizada quando ``links.version`` muda. Enlaces que continuam
  selecionados mantêm o estado (processos Doppler contínuos).
* Geometria por enlace a partir de :class:`~vektorran.core.state.LinkState` (ângulos LOS, distâncias, alturas)
  e do layout vinculado (sítios, orientação, indoor/andar).
* Dois estados de coeficientes independentes construídos sob demanda: SISO (``channel``: um elemento na BS, um
  elemento no UE) e MIMO (``matrix``, interfaces v1.2: ``info.n_tx`` portas da BS na ordem de
  :class:`~vektorran.core.interfaces.PortLayout`, ``info.n_rx`` antenas do UE).
* Normalização de antena ``mean`` (padrão): cada enlace é escalado para que sua potência incoerente de raios
  Σ_r ‖c_r‖²_F seja igual a R·T (interfaces: ``E‖H_b‖²_F = R·T``, sem ganho de antena — o motor aplica
  ``links.antenna_gain_db``); padrões e polarização (XPR) moldam apenas a estrutura espacial, em frequência e
  Doppler. ``los``: divide pelo ganho de potência do elemento na direção LOS (mantém o ganho angular relativo ao
  ganho da antena na direção LOS; p.ex. enlaces no lóbulo traseiro recebem mais do que o ganho de larga escala
  prevê). ``none``: absoluto.

As subclasses implementam :meth:`_rays` (determinístico nas chaves do enlace) e opcionalmente
:meth:`_signature` (linhas cuja assinatura muda são reconstruídas) e :meth:`_evolve` (atualização da geometria
dos raios por mobilidade, p.ex. procedimento A da TR 38.901 §7.6.3.2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
from pydantic import Field

from vektorran.antenna.tr38901 import Tr38901Panel
from vektorran.channel.fading._hold import same_serving, serving_copy
from vektorran.channel.fading.rays import (
    SPEED_OF_LIGHT,
    ArrayModel,
    ElementArray,
    PanelArray,
    RaySet,
    RayState,
    doppler_hz,
    freq_kernel,
    ray_coefficients,
    rb_frequencies,
)
from vektorran.channel.shadowing.fields import hash_uniform
from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import ChannelMatrix, FadingOutput

_SALT_UE_BEARING, _SALT_UE_HEADING = 401, 402


@dataclass
class LinkGeometry:
    """Per-link quantities of K links (rows).

    PT-BR: Grandezas por enlace de K enlaces (linhas).
    """

    cells: np.ndarray
    ues: np.ndarray
    sites: np.ndarray
    los: np.ndarray
    indoor: np.ndarray
    floor: np.ndarray
    d2d: np.ndarray
    d3d: np.ndarray
    h_bs: np.ndarray
    h_ut: np.ndarray
    zod_los: np.ndarray
    aod_los: np.ndarray
    ue_xy: np.ndarray
    vel: np.ndarray
    bs_orient: np.ndarray
    ue_orient: np.ndarray

    @property
    def zoa_los(self) -> np.ndarray:
        return 180.0 - self.zod_los

    @property
    def aoa_los(self) -> np.ndarray:
        return self.aod_los + 180.0

    def take(self, rows: np.ndarray) -> LinkGeometry:
        return LinkGeometry(**{k: getattr(self, k)[rows] for k in self.__dataclass_fields__})


class RayFadingParams(ParamsModel):
    top_k_cells: int | None = Field(
        10,
        ge=1,
        description="Detailed links per UE (strongest cells); None = all.",
        json_schema_extra={"description_pt": "Enlaces detalhados por UE (células mais fortes); None = todos."},
    )
    speed_kmh: float | None = Field(
        None,
        ge=0,
        description="Doppler speed override for every UE (None = UE velocity).",
        json_schema_extra={
            "unit": "km/h",
            "description_pt": "Velocidade Doppler imposta a todos os UEs (None = velocidade do UE).",
        },
    )
    subcarriers_per_rb_eval: int = Field(
        1,
        ge=1,
        le=12,
        description="Frequency points averaged per RB (channel()).",
        json_schema_extra={"description_pt": "Pontos de frequência usados na média por RB (channel())."},
    )
    output: Literal["auto", "dense", "sparse"] = Field(
        "auto",
        description="FadingOutput form: sparse [K,B] for the detailed links (auto: when K < C·U).",
        json_schema_extra={
            "description_pt": (
                "Forma do FadingOutput: [K,B] esparso para os enlaces detalhados (auto: quando K < C·U)."
            )
        },
    )
    bs_element: Literal["tr38901", "isotropic"] = Field(
        "tr38901",
        description="BS element field pattern inside H (Tab. 7.3-1) or isotropic.",
        json_schema_extra={
            "description_pt": "Padrão de campo do elemento da BS dentro de H (Tabela 7.3-1) ou isotrópico."
        },
    )
    bs_theta_3db_deg: float = Field(
        65.0,
        ge=10,
        le=180,
        description="BS element θ_3dB.",
        json_schema_extra={"unit": "deg", "description_pt": "θ_3dB do elemento da BS."},
    )
    bs_phi_3db_deg: float = Field(
        65.0,
        ge=10,
        le=360,
        description="BS element φ_3dB.",
        json_schema_extra={"unit": "deg", "description_pt": "φ_3dB do elemento da BS."},
    )
    bs_g_max_dbi: float = Field(
        8.0,
        ge=-10,
        le=30,
        description="BS element gain.",
        json_schema_extra={"unit": "dBi", "description_pt": "Ganho do elemento da BS."},
    )
    extra_downtilt_deg: float = Field(
        0.0,
        ge=-90,
        le=90,
        description="Mechanical downtilt added to the layout's β.",
        json_schema_extra={"unit": "deg", "description_pt": "Inclinação mecânica (downtilt) somada ao β do layout."},
    )
    bs_spacing_h: float = Field(
        0.5,
        gt=0,
        le=10,
        description="BS port spacing (horizontal).",
        json_schema_extra={"unit": "lambda", "description_pt": "Espaçamento entre portas da BS (horizontal)."},
    )
    bs_spacing_v: float = Field(
        0.5,
        gt=0,
        le=10,
        description="BS port spacing (vertical).",
        json_schema_extra={"unit": "lambda", "description_pt": "Espaçamento entre portas da BS (vertical)."},
    )
    ue_spacing_h: float = Field(
        0.5,
        gt=0,
        le=10,
        description="UE antenna spacing.",
        json_schema_extra={"unit": "lambda", "description_pt": "Espaçamento entre antenas do UE."},
    )
    ue_bearing: Literal["random", "zero"] = Field(
        "random",
        description="UE array bearing Ω_UT,α: uniform [0,360) per UE (Tab. 7.8-2) or 0.",
        json_schema_extra={
            "description_pt": ("Orientação do arranjo do UE Ω_UT,α: uniforme em [0,360) por UE (Tabela 7.8-2) ou 0.")
        },
    )
    antenna_normalization: Literal["mean", "los", "none"] = Field(
        "mean",
        description="mean: per-link E‖H‖² = R·T (incoherent ray power, pattern/polarization shape H only); "
        "los: divide by the element gain in the LOS direction (keeps the angular gain vs. the LOS-direction "
        "antenna gain); none: absolute (includes the element gain).",
        json_schema_extra={
            "description_pt": (
                "mean: E‖H‖² = R·T por enlace (potência incoerente dos raios; padrão/polarização "
                "só moldam H); los: divide pelo ganho do elemento na direção LOS (mantém o ganho "
                "angular relativo ao ganho da antena na direção LOS); none: absoluto (inclui o "
                "ganho do elemento)."
            )
        },
    )
    polarization: bool = Field(
        True,
        description="Polarized coefficients with XPR (eq. 7.5-22); False: scalar phase.",
        json_schema_extra={"description_pt": "Coeficientes polarizados com XPR (eq. 7.5-22); False: fase escalar."},
    )
    resync_every: int = Field(
        2000,
        ge=1,
        description="Slots between exact re-evaluations of the Doppler phasors.",
        json_schema_extra={"description_pt": "Slots entre reavaliações exatas dos fasores Doppler."},
    )
    update_period_slots: int = Field(
        1,
        ge=1,
        le=1000,
        description="Opt-in speed/accuracy trade-off: re-evaluate the channel every N slots and hold it in "
        "between (block fading; link re-selection and mobility updates also wait). 1 = every slot (exact).",
        json_schema_extra={
            "description_pt": (
                "Compromisso opcional velocidade/precisão: reavalia o canal a cada N slots e o "
                "mantém entre avaliações (desvanecimento em blocos; a reseleção de enlaces e as "
                "atualizações de mobilidade também aguardam). 1 = todo slot (exato)."
            )
        },
    )


class RayFadingBase(Component):
    """Base of the ray-based fading components (see module docstring).

    PT-BR: Base dos componentes de desvanecimento baseados em raios (ver a docstring do módulo).
    """

    params: RayFadingParams

    Params = RayFadingParams

    # ------------------------------------------------------------------ lifecycle / ciclo de vida
    def reset(self, info) -> None:
        super().reset(info)
        self._seed: int | None = None
        self._version: Any = object()
        self._shape: tuple[int, int] = (0, 0)
        self._keys = np.zeros(0, dtype=np.int64)
        self._sig = np.zeros(0, dtype=np.int64)
        self._states: dict[str, RayState] = {}
        self._state_keys: dict[str, np.ndarray] = {}
        self._geo: LinkGeometry | None = None
        self._cache: dict[str, tuple[float, Any]] = {}
        self._arrays: dict[str, tuple[ArrayModel, ArrayModel]] = {}
        self._t: float | None = None
        self._stale = np.zeros(0, dtype=np.int64)

    # ------------------------------------------------------------------ subclass hooks / ganchos das subclasses
    def _rays(self, geo: LinkGeometry, t: float) -> RaySet:  # pragma: no cover - abstract
        raise NotImplementedError

    def _structure(self) -> tuple[np.ndarray, int]:  # pragma: no cover - abstract
        """(path_starts [P], number of ray slots R_r) of every link's :class:`RaySet`.

        PT-BR: (path_starts [P], número de posições de raio R_r) do :class:`RaySet` de cada enlace.
        """
        raise NotImplementedError

    def _signature(self, geo: LinkGeometry) -> np.ndarray:
        """Integer per link; a change rebuilds the link (default: LOS state).

        PT-BR: Inteiro por enlace; uma mudança reconstrói o enlace (padrão: estado LOS).
        """
        return geo.los.astype(np.int64)

    def _evolve(self, geo: LinkGeometry, t: float) -> np.ndarray:
        """Rows (into the current selection) whose rays changed since the last call.

        PT-BR: Linhas (na seleção atual) cujos raios mudaram desde a última chamada.
        """
        return np.zeros(0, dtype=np.intp)

    def _on_select(self, geo: LinkGeometry, new_rows: np.ndarray) -> None:
        """Called after a (re)selection with the rows of links that are new.

        PT-BR: Chamado após uma (re)seleção com as linhas dos enlaces novos.
        """

    @property
    def _hseed(self) -> int:
        """Per-run hash seed, drawn from ``rng`` on the first channel call.

        PT-BR: Semente de hash da execução, sorteada do ``rng`` na primeira chamada de canal.
        """
        seed = self._seed
        assert seed is not None, "hash seed not drawn yet"
        return seed

    # ------------------------------------------------------------------ geometry / geometria
    def _velocity(self, links: Any, n_u: int) -> np.ndarray:
        v = getattr(links, "ue_vel_mps", None)
        v = np.zeros((n_u, 3)) if v is None else np.asarray(v, dtype=float).reshape(n_u, 3)
        sp = self.params.speed_kmh
        if sp is None:
            return v
        nrm = np.linalg.norm(v, axis=1)
        head = np.radians(360.0 * hash_uniform(self._hseed, _SALT_UE_HEADING, np.arange(n_u)))
        d = np.column_stack([np.cos(head), np.sin(head), np.zeros(n_u)])
        d = np.where(nrm[:, None] > 0, v / np.maximum(nrm, 1e-12)[:, None], d)
        return d * (sp / 3.6)

    def _geometry(self, links: Any, cells: np.ndarray, ues: np.ndarray) -> LinkGeometry:
        n_c, n_u = np.shape(links.rx_rb_mw)
        lay = self.layout
        lay_ok = lay is not None and lay.n_cells == n_c and lay.n_ues == n_u
        th = np.asarray(links.theta_deg, dtype=float)[cells, ues]
        ph = np.asarray(links.phi_deg, dtype=float)[cells, ues]
        d3d = np.maximum(np.asarray(links.d3d_m, dtype=float)[cells, ues], 1e-3)
        d2d = np.asarray(links.d2d_m, dtype=float)[cells, ues]
        upos = getattr(links, "ue_pos_m", None)
        if upos is None and lay is not None and lay_ok:
            upos = lay.ue_pos_m
        upos = np.zeros((n_u, 3)) + np.array([0.0, 0.0, 1.5]) if upos is None else np.asarray(upos, dtype=float)
        h_ut = upos[ues, 2] if upos.shape[1] > 2 else np.full(cells.size, 1.5)
        h_bs = h_ut - d3d * np.cos(np.radians(th))
        if lay is not None and lay_ok:
            orient = np.asarray(lay.cell_orientation_deg(), dtype=float)
            sites = np.asarray(lay.channel_site(), dtype=np.int64)
            indoor = np.asarray(lay.ue_indoor, dtype=bool)
            fl = lay.ue_floor
            floor = np.zeros(n_u, dtype=np.int64) if fl is None else np.asarray(fl, dtype=np.int64)
        else:
            az = np.asarray(links.phi_deg, dtype=float)[:, 0] - np.asarray(links.az_rel_deg, dtype=float)[:, 0]
            orient = np.column_stack([az, np.zeros(n_c), np.zeros(n_c)])
            sites = np.arange(n_c, dtype=np.int64)
            indoor = np.zeros(n_u, dtype=bool)
            floor = np.zeros(n_u, dtype=np.int64)
        vel = self._velocity(links, n_u)
        if self.params.ue_bearing == "random":
            bear = 360.0 * hash_uniform(self._hseed, _SALT_UE_BEARING, np.arange(n_u))
        else:
            bear = np.zeros(n_u)
        ue_or = np.column_stack([bear, np.zeros(n_u), np.zeros(n_u)])
        return LinkGeometry(
            cells=cells,
            ues=ues,
            sites=sites[cells],
            los=np.asarray(links.los, dtype=bool)[cells, ues],
            indoor=indoor[ues],
            floor=floor[ues],
            d2d=d2d,
            d3d=d3d,
            h_bs=h_bs,
            h_ut=h_ut,
            zod_los=th,
            aod_los=ph,
            ue_xy=upos[ues, :2],
            vel=vel[ues],
            bs_orient=orient[cells],
            ue_orient=ue_or[ues],
        )

    # ------------------------------------------------------------------ selection / seleção
    def _select(self, links: Any) -> tuple[np.ndarray, np.ndarray]:
        rx = np.asarray(links.rx_rb_mw, dtype=float)
        n_c, n_u = rx.shape
        k = n_c if self.params.top_k_cells is None else min(self.params.top_k_cells, n_c)
        if k < n_c:
            serv = getattr(links, "serving_cell", None)
            if serv is not None and np.shape(serv) == (n_u,):
                sv = np.asarray(serv, dtype=np.int64)
                ok = sv >= 0
                rx = rx.copy()
                rx[sv[ok], np.flatnonzero(ok)] = np.inf
            top = np.argpartition(-rx, k - 1, axis=0)[:k]
        else:
            top = np.broadcast_to(np.arange(n_c)[:, None], (n_c, n_u))
        cells = top.ravel().astype(np.int64)
        ues = np.tile(np.arange(n_u, dtype=np.int64), k)
        key = cells * n_u + ues
        o = np.argsort(key, kind="stable")
        return cells[o], ues[o]

    def _refresh(self, links: Any, t: float) -> bool:
        """(Re)select the detailed links if the large scale changed. True if anything changed.

        PT-BR: (Re)seleciona os enlaces detalhados se a larga escala mudou. True se algo mudou.
        """
        n_c, n_u = np.shape(links.rx_rb_mw)
        version = getattr(links, "version", None)
        if version == self._version and self._shape == (n_c, n_u) and self._geo is not None:
            # positions/velocities may change between versions (mobility): refresh cheaply
            # PT: posições/velocidades podem mudar entre versões (mobilidade): atualizar de forma barata
            self._geo.vel = self._velocity(links, n_u)[self._geo.ues]
            upos = getattr(links, "ue_pos_m", None)
            if upos is not None:
                self._geo.ue_xy = np.asarray(upos, dtype=float)[self._geo.ues, :2]
            return False
        cells, ues = self._select(links)
        geo = self._geometry(links, cells, ues)
        keys = cells * n_u + ues
        sig = self._signature(geo)
        if self._shape != (n_c, n_u):
            self._keys = np.zeros(0, dtype=np.int64)
            self._sig = np.zeros(0, dtype=np.int64)
            self._states.clear()
        pos = np.searchsorted(self._keys, keys)
        pos_c = np.minimum(pos, max(self._keys.size - 1, 0))
        kept = (self._keys.size > 0) & (self._keys[pos_c] == keys) if self._keys.size else np.zeros(keys.size, bool)
        same_sig = (self._sig[pos_c] == sig) & kept if self._sig.size else np.zeros(keys.size, bool)
        self._stale = keys[kept & ~same_sig]
        kept &= same_sig
        self._keys, self._sig, self._geo = keys, sig, geo
        self._version, self._shape = version, (n_c, n_u)
        self._on_select(geo, np.flatnonzero(~kept))
        for mode in list(self._states):
            self._rebuild_state(mode, t)
        self._stale = np.zeros(0, dtype=np.int64)
        return True

    # ------------------------------------------------------------------ arrays
    def _array_models(self, mode: str) -> tuple[ArrayModel, ArrayModel]:
        am = self._arrays.get(mode)
        if am is not None:
            return am
        p = self.params
        info = self.info
        assert info is not None
        elem_kw = dict(theta_3db_deg=p.bs_theta_3db_deg, phi_3db_deg=p.bs_phi_3db_deg, g_max_dbi=p.bs_g_max_dbi)
        if mode == "siso":
            tx: ArrayModel = ElementArray(p.bs_element, 0.0, extra_downtilt_deg=p.extra_downtilt_deg, **elem_kw)
            rx: ArrayModel = ElementArray("isotropic", 0.0)
        else:
            n_tx, n_rx = int(info.n_tx), int(info.n_rx)
            ports = getattr(info, "ports", None)
            if ports is not None:
                n1, n2, npol = int(ports.n1), int(ports.n2), int(ports.n_pol)
            elif n_tx > 1 and n_tx % 2 == 0:
                n1, n2, npol = n_tx // 2, 1, 2
            else:
                n1, n2, npol = n_tx, 1, 1
            if n1 * n2 * npol != n_tx:
                raise ValueError(f"port layout {n1}x{n2}x{npol} does not match n_tx={n_tx}")
            slants = [45.0, -45.0] if npol == 2 else [0.0]
            if p.bs_element == "isotropic":
                tx_panel = Tr38901Panel(element="isotropic", m=n2, n=n1, p=npol, d_h=p.bs_spacing_h,
                                        d_v=p.bs_spacing_v, pol_slants_deg=slants, weighting="element",
                                        extra_downtilt_deg=p.extra_downtilt_deg)  # fmt: skip
            else:
                tx_panel = Tr38901Panel(element="tr38901", m=n2, n=n1, p=npol, d_h=p.bs_spacing_h,
                                        d_v=p.bs_spacing_v, pol_slants_deg=slants, weighting="element",
                                        extra_downtilt_deg=p.extra_downtilt_deg, theta_3db_deg=p.bs_theta_3db_deg,
                                        phi_3db_deg=p.bs_phi_3db_deg, g_max_dbi=p.bs_g_max_dbi)  # fmt: skip
            if n_rx == 1:
                ue_panel = Tr38901Panel(element="isotropic", m=1, n=1, p=1, pol_slants_deg=[0.0], weighting="element")
            else:
                ue_p = 2 if n_rx % 2 == 0 else 1
                ue_panel = Tr38901Panel(element="isotropic", m=1, n=n_rx // ue_p, p=ue_p, d_h=p.ue_spacing_h,
                                        pol_slants_deg=[0.0, 90.0][:ue_p], weighting="element")  # fmt: skip
            tx, rx = PanelArray(tx_panel), PanelArray(ue_panel)
        self._arrays[mode] = (tx, rx)
        return tx, rx

    # ------------------------------------------------------------------ states / estados
    def _freqs(self, mode: str) -> np.ndarray:
        info = self.info
        assert info is not None
        s = self.params.subcarriers_per_rb_eval if mode == "siso" else 1
        return rb_frequencies(info.n_rb, info.scs_hz, s)

    def _coefficients(self, mode: str, geo: LinkGeometry, rs: RaySet) -> tuple[np.ndarray, np.ndarray]:
        """(coef [K,Rr,Q], ν [K,Rr]) of ``rs`` for array ``mode``.

        PT-BR: (coef [K,Rr,Q], ν [K,Rr]) de ``rs`` para o arranjo ``mode``.
        """
        info = self.info
        assert info is not None
        tx, rx = self._array_models(mode)
        tx_ref = rx_ref = None
        if self.params.antenna_normalization == "los":
            tx_ref = tx.ref_gain_lin(geo.zod_los, geo.aod_los, geo.bs_orient)
            rx_ref = rx.ref_gain_lin(geo.zoa_los, geo.aoa_los, geo.ue_orient)
        if not self.params.polarization:
            rs = RaySet(rs.zoa, rs.aoa, rs.zod, rs.aod, rs.power, np.zeros_like(rs.inv_xpr), rs.phases, rs.los,
                        rs.path_starts, rs.tau_s)  # fmt: skip
        c = ray_coefficients(rs, tx, rx, geo.bs_orient, geo.ue_orient, tx_ref, rx_ref)
        k, r = c.shape[:2]
        if self.params.antenna_normalization == "mean":
            pw = np.abs(c.reshape(k, -1)).astype(np.float64)
            pw = np.einsum("ki,ki->k", pw, pw) / (c.shape[2] * c.shape[3])
            c = (c / np.sqrt(np.maximum(pw, 1e-30))[:, None, None, None].astype(np.float32)).astype(np.complex64)
        nu = doppler_hz(rs, geo.vel, info.fc_hz)
        return c.reshape(k, r, -1), nu

    def _build_rows(self, mode: str, rows: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self._geo is not None
        geo = self._geo.take(rows)
        rs = self._rays(geo, t)
        coef, nu = self._coefficients(mode, geo, rs)
        E = freq_kernel(rs.tau_s, self._freqs(mode))
        return coef, nu, E

    def _rebuild_state(self, mode: str, t: float) -> None:
        """Make the ``mode`` state match the current selection (kept rows keep their phasors).

        PT-BR: Ajusta o estado ``mode`` à seleção atual (linhas mantidas preservam seus fasores).
        """
        assert self._geo is not None and self.info is not None
        old = self._states.get(mode)
        old_keys = self._state_keys.get(mode, np.zeros(0, dtype=np.int64))
        keys = self._keys
        n = keys.size
        if old is not None and old.size and old_keys.size:
            pos = np.searchsorted(old_keys, keys)
            pos_c = np.minimum(pos, old_keys.size - 1)
            found = old_keys[pos_c] == keys
            if self._stale.size:
                found &= ~np.isin(keys, self._stale)
        else:
            found = np.zeros(n, dtype=bool)
            pos_c = np.zeros(n, dtype=np.intp)
        new_rows = np.flatnonzero(~found)
        starts, n_r = self._structure()
        tx, rx = self._array_models(mode)
        n_q = tx.n_elements * rx.n_elements
        n_f = self._freqs(mode).size
        st = RayState(starts, n_q, n_f)
        coef = np.zeros((n, n_r, n_q), dtype=np.complex64)
        nu = np.zeros((n, n_r))
        psi0 = np.zeros((n, n_r))
        t0 = np.full(n, t)
        E = np.zeros((n, starts.size, n_f), dtype=np.complex64)
        if found.any() and old is not None:
            src = pos_c[found]
            coef[found], nu[found], E[found] = old.coef[src], old.nu[src], old.E[src]
            psi0[found] = old.psi(t, src)
        if new_rows.size:
            c, v, e = self._build_rows(mode, new_rows, t)
            coef[new_rows], nu[new_rows], E[new_rows] = c, v, e
        st.set_rows(keys.copy(), coef, nu, psi0, t0, E)
        self._states[mode] = st
        self._state_keys[mode] = keys.copy()

    def _state(self, mode: str, t: float) -> RayState:
        st = self._states.get(mode)
        if st is None:
            self._rebuild_state(mode, t)
            st = self._states[mode]
        return st

    def _step(self, links: Any, t_s: float, rng: np.random.Generator, mode: str) -> tuple[RayState, bool]:
        info = self.info
        assert info is not None, "reset(info) must be called first"
        if self._seed is None:
            self._seed = int(rng.integers(0, 2**63 - 1))
        t = float(t_s)
        changed = self._refresh(links, t)
        st = self._state(mode, t)
        assert self._geo is not None
        rows = self._evolve(self._geo, t)
        if rows.size:
            changed = True
            for m, s in self._states.items():
                c, v, e = self._build_rows(m, rows, t)
                s.update_rows(rows, c, v, t, e)
        else:
            # velocity changes (mobility) only change the Doppler of the rays
            # PT: mudanças de velocidade (mobilidade) alteram apenas o Doppler dos raios
            for m, s in self._states.items():
                if s.size:
                    nu = self._doppler_rows(m, s)
                    if nu is not None:
                        s.update_rows(np.arange(s.size), s.coef, nu, t, s.E)
                        changed = True
        prev_t = st.t
        st.advance(t, self.params.resync_every)
        if prev_t != t and not st.is_static():
            changed = True
        return st, changed

    def _doppler_rows(self, mode: str, st: RayState) -> np.ndarray | None:
        """New Doppler [K,Rr] if the UE velocities changed (else None).

        PT-BR: Novo Doppler [K,Rr] se as velocidades dos UEs mudaram (senão None).
        """
        geo = self._geo
        assert geo is not None and self.info is not None
        last = self._cache.get("vel_" + mode)
        if last is not None and last[1].shape == geo.vel.shape and np.array_equal(last[1], geo.vel):
            return None
        self._cache["vel_" + mode] = (0.0, geo.vel.copy())
        if last is None:
            return None
        rs = self._rays(geo, st.t if st.t is not None else 0.0)
        return doppler_hz(rs, geo.vel, self.info.fc_hz)

    # ------------------------------------------------------------------ outputs / saídas
    def _held(self, key: str, links: Any, t_s: float) -> Any:
        """Cached output ``key`` while the opt-in hold of ``update_period_slots`` lasts (else None).

        PT-BR: Saída ``key`` em cache enquanto dura a retenção opcional de ``update_period_slots`` (senão None).
        """
        period = self.params.update_period_slots
        if period <= 1:
            return None
        cached = self._cache.get(key)
        snap = self._cache.get(key + "_serv")
        if (
            cached is None
            or snap is None
            or self.info is None
            or self._shape != tuple(np.shape(links.rx_rb_mw))
            # a large-scale or serving-cell change (handover) re-selects at once, so that the new serving link is
            # detailed
            # PT: uma mudança de larga escala ou de célula servidora (handover) re-seleciona na hora, para que o
            # PT: novo enlace servidor seja detalhado
            or getattr(links, "version", None) != self._version
            or not same_serving(links, snap[1])
        ):
            return None
        return cached[1] if float(t_s) - cached[0] < (period - 0.5) * self.info.slot_duration_s else None

    def _snap_serving(self, key: str, links: Any) -> None:
        """Remember the serving cells the output ``key`` was evaluated for (hold only).

        PT-BR: Guarda as células servidoras para as quais a saída ``key`` foi avaliada (apenas com retenção).
        """
        if self.params.update_period_slots > 1:
            self._cache[key + "_serv"] = (0.0, serving_copy(links))

    def channel(self, links: Any, t_s: float, rng: np.random.Generator) -> FadingOutput:
        held = self._held("siso_out", links, t_s)
        if held is not None:
            return cast(FadingOutput, held)
        st, changed = self._step(links, t_s, rng, "siso")
        self._snap_serving("siso_out", links)
        cached = self._cache.get("siso_out")
        if not changed and cached is not None:
            return cached[1]
        info = self.info
        assert info is not None and self._geo is not None
        n_c, n_u = self._shape
        h = st.response()[:, 0, :]  # [K,F]
        g = np.abs(h)
        np.square(g, out=g)
        s = self.params.subcarriers_per_rb_eval
        gain = (g if s == 1 else g.reshape(g.shape[0], info.n_rb, s).mean(axis=2)).astype(np.float32)
        k = gain.shape[0]
        mode = self.params.output
        if mode == "sparse" or (mode == "auto" and k < n_c * n_u):
            cells, ues = self._geo.cells.copy(), self._geo.ues.copy()
            for arr in (cells, ues, gain):
                arr.flags.writeable = False
            fo = FadingOutput(gain=gain, cells=cells, ues=ues, includes_antenna_gain=False, normalized=True)
        else:
            out = np.ones((n_c, n_u, info.n_rb), dtype=np.float32)
            out[self._geo.cells, self._geo.ues] = gain
            out.flags.writeable = False
            fo = FadingOutput(gain=out, includes_antenna_gain=False, normalized=True)
        self._cache["siso_out"] = (float(t_s), fo)
        return fo

    def matrix(self, links: Any, t_s: float, rng: np.random.Generator) -> ChannelMatrix:
        """MIMO channel of the detailed links (interfaces v1.2): H [K, n_rx, n_tx, B].

        PT-BR: Canal MIMO dos enlaces detalhados (interfaces v1.2): H [K, n_rx, n_tx, B].
        """
        held = self._held("mimo_out", links, t_s)
        if held is not None:
            return cast(ChannelMatrix, held)
        st, changed = self._step(links, t_s, rng, "mimo")
        self._snap_serving("mimo_out", links)
        cached = self._cache.get("mimo_out")
        if not changed and cached is not None:
            return cached[1]
        assert self.info is not None and self._geo is not None
        tx, rx = self._array_models("mimo")
        h = st.response()  # [K, R·T, B]
        k = h.shape[0]
        H = h.reshape(k, rx.n_elements, tx.n_elements, -1)
        cells, ues = self._geo.cells.copy(), self._geo.ues.copy()
        for arr in (cells, ues, H):
            arr.flags.writeable = False
        cm = ChannelMatrix(cells=cells, ues=ues, H=H)
        self._cache["mimo_out"] = (float(t_s), cm)
        return cm

    # ------------------------------------------------------------------ introspection / introspecção
    def n_detailed_links(self) -> int:
        return int(self._keys.size)

    @staticmethod
    def wavelength(fc_hz: float) -> float:
        return SPEED_OF_LIGHT / fc_hz

    @staticmethod
    def _deg_wrap(a: np.ndarray) -> np.ndarray:
        return (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0
