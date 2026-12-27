"""MIMO path of the engine (interfaces v1.2): channel matrices of the detailed links, CSI
measurement input and per-RB/per-layer post-receiver SINR with real, precoded interference
(``docs/specs/link_abstraction.md`` §3, ``docs/INTERFACES.md`` "Changes in v1.2"). Physics, so it
lives in ``vektorran.phy`` since interfaces v1.6 (formerly ``vektorran.core.mimo``, now a shim).

Signal model per RB b and UE u served by s (link_abstraction.md §3.1)::

    y = √(P_s,b) H_s,u,b X_s,b x + Σ_{c≠s} √(P_c,b) H_c,u,b X_c,b x_c + n,   n ~ CN(0, N_rb I_R)

``P_c,b`` = received power per RB of the link (``links.rx_rb_mw``: tx power/N_RB × coupling with
the gain of one port), ``H`` the normalized small-scale channel (``E‖H‖²_F = R·T``) and ``X_c,b``
[T,Λ] the transmitted streams of cell c on RB b: the precoders of every co-scheduled UE stacked,
scaled by ``1/√Λ`` (equal power per stream, ``tr(XXᴴ) = 1``). Links without a detailed channel
(not in the sparse set) are spatially white with power ``P·background`` per receive antenna.

Classes:

* :class:`SpatialFallback` — ``ChannelMatrix`` from the SISO per-RB gains of any ``fading``
  component: ``H_b = √g_b · G_b/‖G_b‖_F·√(RT)``, with ``G_b = C_r Z_b C_tᵀ`` Kronecker-correlated
  (exponential correlation, DFT phase from the link angles, cross-polarized ports uncorrelated;
  Kermoal et al., IEEE JSAC 20(6), 2002), ``Z`` i.i.d. CN(0,1) anchors every ``coherence_rb`` RBs
  (linear interpolation, renormalized) evolving as AR(1) with the Jakes correlation
  ``J0(2π f_D Δt)`` (Jakes 1974). The SISO-equivalent power ``‖H_b‖²_F/(RT)`` is exactly the
  component's gain, so 1×1 reproduces the SISO path.
* :class:`MimoPath` — per slot: channel, CSI measurement (whitened serving channel), precoders,
  stream construction (SU / MU groups), interference covariances and receiver SINR.

PT-BR: Caminho MIMO do motor (interfaces v1.2): matrizes de canal dos enlaces detalhados, entrada da medição de CSI e
SINR pós-receptor por RB/por camada com interferência real e precodificada (``docs/specs/link_abstraction.md``
§3, ``docs/INTERFACES.md`` "Changes in v1.2"). É física, por isso fica em ``vektorran.phy`` desde as interfaces
v1.6 (antes ``vektorran.core.mimo``, agora um shim).

Modelo de sinal por RB b e UE u servido por s (link_abstraction.md §3.1): ver a fórmula acima.

``P_c,b`` = potência recebida por RB do enlace (``links.rx_rb_mw``: potência de tx/N_RB × acoplamento com o
ganho de uma porta), ``H`` o canal de pequena escala normalizado (``E‖H‖²_F = R·T``) e ``X_c,b`` [T,Λ] os
fluxos transmitidos pela célula c no RB b: os pré-codificadores de todo UE co-escalonado empilhados, escalados por
``1/√Λ`` (potência igual por fluxo, ``tr(XXᴴ) = 1``). Enlaces sem canal detalhado (fora do conjunto esparso)
são espacialmente brancos com potência ``P·background`` por antena de recepção.

Classes:

* :class:`SpatialFallback` — ``ChannelMatrix`` a partir dos ganhos SISO por RB de qualquer componente
  ``fading``: ``H_b = √g_b · G_b/‖G_b‖_F·√(RT)``, com ``G_b = C_r Z_b C_tᵀ`` com correlação de Kronecker
  (correlação exponencial, fase DFT a partir dos ângulos do enlace, portas de polarização cruzada
  descorrelacionadas; Kermoal et al., IEEE JSAC 20(6), 2002), âncoras ``Z`` i.i.d. CN(0,1) a cada
  ``coherence_rb`` RBs (interpolação linear, renormalizada) evoluindo como AR(1) com a correlação de Jakes
  ``J0(2π f_D Δt)`` (Jakes 1974). A potência SISO equivalente ``‖H_b‖²_F/(RT)`` é exatamente o ganho do
  componente, então 1×1 reproduz o caminho SISO.
* :class:`MimoPath` — por slot: canal, medição de CSI (canal servidor branqueado), pré-codificadores, construção dos
  fluxos (grupos SU / MU), covariâncias de interferência e SINR do receptor.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.special import j0

from vektorran.core.component import accepts
from vektorran.core.config import is_mimo
from vektorran.core.interfaces import ChannelMatrix, FadingOutput, PortLayout, SinrMeasurement, SystemInfo
from vektorran.phy.precoding.linear import bmm, rzf_precoder, stream_sinr

__all__ = ["LinkChannels", "MimoPath", "SpatialFallback", "is_mimo", "port_layout_for"]

SPEED_OF_LIGHT = 299_792_458.0
_MAX_PHASE = 0.05  # rad, Doppler phase drift between spatial-signature updates
# PT: rad, deriva de fase Doppler entre atualizações da assinatura espacial


def port_layout_for(n_tx: int, cfg: Any) -> PortLayout | None:
    """Antenna-port layout of an ``n_tx``-port gNB from the ``phy.mimo`` config (codebook ``N1, N2, O1, O2``).

    PT-BR: Layout de portas de antena de um gNB com ``n_tx`` portas a partir da config ``phy.mimo`` (``N1, N2, O1, O2``
    do codebook).
    """
    from vektorran.antenna.codebook import port_layout

    return port_layout(n_tx, cfg.n1, cfg.n2, cfg.o1, cfg.o2, getattr(cfg, "n_pol", 2))


def _exp_sqrt(n: int, rho: float) -> np.ndarray:
    """Hermitian square root of the exponential correlation matrix ρ^|i−j| (n×n).

    This is the exponential (Loyka) model (S. L. Loyka, IEEE Commun. Lett. 5(9), 2001), not the
    TS 36.101 Annex B.2.3 matrices (co-pol exponent ((i−j)/(N−1))², see docs/standards_check.md
    item 27).

    PT-BR: Raiz quadrada hermitiana da matriz de correlação exponencial ρ^|i−j| (n×n).

    Este é o modelo exponencial (Loyka) (S. L. Loyka, IEEE Commun. Lett. 5(9), 2001), não as matrizes da TS 36.101
    Anexo B.2.3 (expoente co-pol ((i−j)/(N−1))², ver docs/standards_check.md item 27).
    """
    if n == 1 or rho == 0.0:
        return np.eye(n)
    i = np.arange(n)
    r = rho ** np.abs(i[:, None] - i[None, :])
    w, v = np.linalg.eigh(r)
    return (v * np.sqrt(np.maximum(w, 0.0))) @ v.conj().T


def _port_indices(ports: PortLayout | None, n_tx: int) -> tuple[np.ndarray, np.ndarray]:
    """(n1, n2) index of every port (order of :class:`PortLayout`).

    PT-BR: Índice (n1, n2) de toda porta (ordem de :class:`PortLayout`).
    """
    if ports is None:
        return np.zeros(n_tx, dtype=np.int64), np.zeros(n_tx, dtype=np.int64)
    t = np.arange(n_tx) % (ports.n1 * ports.n2)
    return t // ports.n2, t % ports.n2


def top_k_mask(cells: np.ndarray, ues: np.ndarray, rx: np.ndarray, serving: np.ndarray | None, k: int) -> np.ndarray:
    """[K] bool: the ``k`` strongest links (``rx[cells, ues]``) of every UE, plus its serving link.

    PT-BR: [K] bool: os ``k`` enlaces mais fortes (``rx[cells, ues]``) de todo UE, mais o seu enlace servidor.
    """
    n = cells.size
    if n == 0:
        return np.zeros(0, dtype=bool)
    p = rx[cells, ues]
    order = np.lexsort((-p, ues))  # by UE, strongest first / PT: por UE, o mais forte primeiro
    u_sorted = ues[order]
    first = np.r_[0, np.flatnonzero(np.diff(u_sorted)) + 1]
    start = np.repeat(first, np.diff(np.r_[first, n]))
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n) - start
    keep = rank < k
    if serving is not None:
        keep |= cells == np.asarray(serving)[ues]
    return keep


class LinkChannels:
    """Channel matrices ``H`` [K,B',R,T] of the detailed links of one slot, evaluated **per link on
    demand** (:meth:`rows`, :meth:`at`) and cached for the slot.

    Built either from an explicit array (``fading.matrix``) or from a row function (the
    :class:`SpatialFallback`): then only the links the slot actually needs (serving links of the
    measuring / scheduled UEs, interfering links of the scheduled UEs) are computed. A row is
    computed by the same operations whatever subset it is evaluated in, so the result does not
    depend on what was requested.

    PT-BR: Matrizes de canal ``H`` [K,B',R,T] dos enlaces detalhados de um slot, avaliadas **por enlace sob demanda**
    (:meth:`rows`, :meth:`at`) e guardadas em cache durante o slot.

    Construídas a partir de um array explícito (``fading.matrix``) ou de uma função de linhas (o
    :class:`SpatialFallback`): nesse caso apenas os enlaces de que o slot realmente precisa (enlaces servidores dos UEs
    que medem / escalonados, enlaces interferentes dos UEs escalonados) são calculados. Uma linha é calculada pelas
    mesmas operações em qualquer subconjunto em que for avaliada, então o resultado não depende do que foi pedido.
    """

    def __init__(
        self,
        cells: np.ndarray,
        ues: np.ndarray,
        gain: np.ndarray,
        background: float,
        *,
        H: np.ndarray | None = None,
        rows_fn: Any = None,
        at_fn: Any = None,
        shape: tuple[int, int, int, int] | None = None,
        dtype: Any = np.complex64,
        buffer: np.ndarray | None = None,
    ):
        self.cells, self.ues, self.gain, self.background = cells, ues, gain, float(background)
        # links of the fading output without a matrix (``phy.mimo.matrix_top_k``): spatially white
        # interferers with their per-RB SISO gain (cells, ues, gain [E,B'])
        # PT: enlaces da saída de desvanecimento sem matriz (``phy.mimo.matrix_top_k``): interferentes espacialmente
        # brancos
        # com o seu ganho SISO por RB (cells, ues, gain [E,B'])
        self.white: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.siso: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None = None  # all links (if white)
        # PT: todos os enlaces (se brancos)
        self._H = H
        self._fn = rows_fn
        self._at_fn = at_fn
        if H is None:
            assert shape is not None and rows_fn is not None
            if buffer is None or buffer.shape != shape or buffer.dtype != np.dtype(dtype):
                buffer = np.empty(shape, dtype=dtype)
            self._buf = buffer
            self._have = np.zeros(shape[0], dtype=bool)
            self.shape = shape
        else:
            self.shape = H.shape

    @property
    def n_b(self) -> int:
        return int(self.shape[1])

    @property
    def buffer(self) -> np.ndarray | None:
        return None if self._H is not None else self._buf

    def rows(self, idx: np.ndarray) -> np.ndarray:
        """[n,B',R,T] channels of links ``idx``.

        PT-BR: [n,B',R,T] canais dos enlaces ``idx``.
        """
        if self._H is not None:
            return self._H[idx]
        idx = np.asarray(idx, dtype=np.int64)
        need = idx[~self._have[idx]]
        if need.size:
            need = np.unique(need)
            self._buf[need] = self._fn(need)
            self._have[need] = True
        return self._buf[idx]

    def at(self, k: np.ndarray, b: np.ndarray) -> np.ndarray:
        """[n,R,T] channels of links ``k`` on RBs ``b`` (RB index ignored if frequency-flat).

        PT-BR: [n,R,T] canais dos enlaces ``k`` nos RBs ``b`` (índice de RB ignorado se plano em frequência).
        """
        if self._at_fn is not None:
            return self._at_fn(k, b)
        if self._H is None:
            self.rows(np.unique(k))
            h = self._buf
        else:
            h = self._H
        return h[k, b if h.shape[1] > 1 else 0]

    def full(self) -> np.ndarray:
        """[K,B',R,T] every link (materializes the lazy rows).

        PT-BR: [K,B',R,T] todo enlace (materializa as linhas preguiçosas).
        """
        if self._H is not None:
            return self._H
        return self.rows(np.arange(self.shape[0]))


class SpatialFallback:
    """``ChannelMatrix`` from the SISO gains of a ``fading`` component without ``matrix``.

    PT-BR: ``ChannelMatrix`` a partir dos ganhos SISO de um componente ``fading`` sem ``matrix``.
    """

    def __init__(self, info: SystemInfo, cfg: Any, rng: np.random.Generator):
        self.info = info
        self.rng = rng
        self.cfg = cfg
        r, t = info.n_rx, info.n_tx
        self.r, self.t = r, t
        ports = info.ports
        # fixed Kronecker square roots: C_t = I_P ⊗ C_h ⊗ C_v (co-pol), C_r exponential
        # PT: raízes de Kronecker fixas: C_t = I_P ⊗ C_h ⊗ C_v (co-pol), C_r exponencial
        ct: np.ndarray
        if ports is None or t == 1:
            ct = np.eye(t)
        else:
            co = np.kron(_exp_sqrt(ports.n1, cfg.tx_corr), _exp_sqrt(ports.n2, cfg.tx_corr))
            ct = np.kron(np.eye(ports.n_pol), co) if ports.n_pol * co.shape[0] == t else _exp_sqrt(t, cfg.tx_corr)
        self.ct_T = ct.T.astype(np.complex128)
        self.cr = _exp_sqrt(r, cfg.rx_corr).astype(np.complex128)
        self._ct_T64 = self.ct_T.astype(np.complex64)
        self._cr64 = self.cr.astype(np.complex64)
        self.n1_idx, self.n2_idx = _port_indices(ports, t)
        n_b = info.n_rb
        coh = max(int(cfg.coherence_rb), 1)
        self.n_anchor = 1 if n_b <= 1 else math.ceil((n_b - 1) / coh) + 1
        pos = np.arange(n_b) / coh
        i0 = np.minimum(np.floor(pos).astype(np.int64), self.n_anchor - 1)
        i1 = np.minimum(i0 + 1, self.n_anchor - 1)
        fr = pos - np.floor(pos)
        w0, w1 = 1.0 - fr, fr
        nrm = np.sqrt(w0**2 + w1**2)
        self.i0, self.i1, self.w0, self.w1 = i0, i1, w0 / nrm, w1 / nrm
        interp = np.zeros((n_b, self.n_anchor), dtype=np.complex64)  # [B,NA] interpolation matrix
        # PT: [B,NA] matriz de interpolação
        np.add.at(interp, (np.arange(n_b), i0), self.w0)
        np.add.at(interp, (np.arange(n_b), i1), self.w1)
        self.interp = interp
        self.keys = np.zeros(0, dtype=np.int64)
        self.Z = np.zeros((0, self.n_anchor, r, t), dtype=np.complex128)
        self._sel_version: Any = None
        self._sel: tuple[np.ndarray, np.ndarray] | None = None
        self._t_last: float | None = None
        self._steps = 0
        # per-link caches: DFT phases (geometry: valid while links.version and the link set are
        # unchanged, e.g. static UEs), normalized signatures G (valid until the link's anchors evolve)
        # PT: caches por enlace: fases DFT (geometria: válidas enquanto links.version e o conjunto de enlaces não mudam,
        # p.ex.
        # UEs estáticos), assinaturas normalizadas G (válidas até as âncoras do enlace evoluírem)
        self._d: np.ndarray | None = None
        self._d_key: Any = None
        self._G = np.zeros((0, 1, r, t), dtype=np.complex64)
        self._G_ok = np.zeros(0, dtype=bool)
        self._sorted: tuple[Any, ...] | None = None
        self._split: tuple[Any, ...] | None = None
        self._hbuf: np.ndarray | None = None
        self.trivial = r == 1 and t == 1

    # ------------------------------------------------------------------ links / enlaces
    def _dense_selection(self, links: Any) -> tuple[np.ndarray, np.ndarray]:
        version = getattr(links, "version", None)
        if self._sel is not None and version == self._sel_version:
            return self._sel
        rx = np.asarray(links.rx_rb_mw)
        n_c, n_u = rx.shape
        k = min(int(self.cfg.top_k_cells), n_c)
        top = np.argsort(-rx, axis=0, kind="stable")[:k]  # [k,U]
        cells = top.ravel()
        ues = np.tile(np.arange(n_u), k)
        serv = getattr(links, "serving_cell", None)
        if serv is not None:
            serv = np.asarray(serv)
            miss = np.flatnonzero((serv >= 0) & ~np.any(top == serv[None, :], axis=0))
            cells = np.concatenate([cells, serv[miss]])
            ues = np.concatenate([ues, miss])
        order = np.argsort(cells * n_u + ues, kind="stable")
        self._sel = (cells[order].astype(np.int64), ues[order].astype(np.int64))
        self._sel_version = version
        return self._sel

    def _remap(self, keys: np.ndarray) -> np.ndarray:
        """Rows of the anchor state for ``keys`` (sorted); new links get fresh anchors.

        PT-BR: Linhas do estado das âncoras para ``keys`` (ordenadas); enlaces novos recebem âncoras novas.
        """
        if np.array_equal(keys, self.keys):
            return self.Z
        shape = (keys.size, self.n_anchor, self.r, self.t)
        z = np.empty(shape, dtype=np.complex128)
        pos = np.searchsorted(self.keys, keys)
        pos_c = np.minimum(pos, max(self.keys.size - 1, 0))
        found = (self.keys.size > 0) & (self.keys[pos_c] == keys) if self.keys.size else np.zeros(keys.size, bool)
        if found.any():
            z[found] = self.Z[pos_c[found]]
        n_new = int((~found).sum())
        if n_new:
            z[~found] = self._cn((n_new, *shape[1:]))
        self.keys, self.Z = keys, z
        self._G_ok = np.zeros(keys.size, dtype=bool)
        self._d = None
        return z

    def _cn(self, shape: tuple[int, ...]) -> np.ndarray:
        x = self.rng.standard_normal((*shape, 2))
        return x.view(np.complex128)[..., 0] * np.sqrt(0.5)

    # ------------------------------------------------------------------ main / principal
    def _links(self, fo: FadingOutput, links: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """(cells, ues, g [K,B'], background) of the detailed links, sorted by ``cell·U + ue``.

        PT-BR: (cells, ues, g [K,B'], background) dos enlaces detalhados, ordenados por ``cell·U + ue``.
        """
        info = self.info
        n_u = info.n_ues
        if fo.is_sparse and fo.gain is not None:
            cells_in, ues_in = fo.cells, fo.ues
            g = np.asarray(fo.gain, dtype=np.float64)
            bg = float(fo.background)
            if g.ndim == 1:
                g = g[:, None]
            # the link set of a sparse output rarely changes (static UEs): reuse the sort
            # PT: o conjunto de enlaces de uma saída esparsa raramente muda (UEs estáticos): reutiliza a ordenação
            st = self._sorted
            if st is not None and np.array_equal(st[0], cells_in) and np.array_equal(st[1], ues_in):
                _, _, order, cells, ues = st
            else:
                cells = np.asarray(cells_in, dtype=np.int64)
                ues = np.asarray(ues_in, dtype=np.int64)
                order = np.argsort(cells * n_u + ues, kind="stable")
                if np.array_equal(order, np.arange(order.size)):
                    order = None
                else:
                    cells, ues = cells[order], ues[order]
                self._sorted = (np.array(cells_in, copy=True), np.array(ues_in, copy=True), order, cells, ues)
            if order is not None:
                g = g[order]
            return cells, ues, g, bg
        cells, ues = self._dense_selection(links)
        dense = fo.dense(info.n_cells, n_u, info.n_rb) if fo.gain is not None else None
        if dense is None:
            raise ValueError("fading output has neither gain nor a sparse form")
        d = np.broadcast_to(np.asarray(dense, dtype=np.float64), (info.n_cells, n_u, np.shape(dense)[-1]))
        g = d[cells, ues]
        if g.ndim == 1:
            g = g[:, None]
        return cells, ues, g, 1.0

    def channels(self, fo: FadingOutput, links: Any, t_s: float) -> LinkChannels:
        """Lazy :class:`LinkChannels` of the slot (anchors evolved for every link, matrices of a
        link computed only when requested).

        PT-BR: :class:`LinkChannels` preguiçoso do slot (âncoras evoluídas para todo enlace, matrizes de um enlace
        calculadas apenas quando pedidas).
        """
        cells, ues, g, bg = self._links(fo, links)
        white = siso = None
        k_mat = getattr(self.cfg, "matrix_top_k", None)
        if k_mat is not None and not self.trivial:
            key = (getattr(links, "version", None), cells.size, int(k_mat))
            if self._split is None or self._split[0] != key or not np.array_equal(self._split[1], cells):
                serv = getattr(links, "serving_cell", None)
                keep = top_k_mask(cells, ues, np.asarray(links.rx_rb_mw), serv, int(k_mat))
                self._split = (key, cells.copy(), ues.copy(), keep, cells[keep], ues[keep])
            keep = self._split[3]
            if not keep.all():
                white = (cells[~keep], ues[~keep], g[~keep])
                siso = (cells, ues, g, bg)
                cells, ues, g = self._split[4], self._split[5], g[keep]
        keys = cells * self.info.n_ues + ues
        if self.trivial:
            h = np.sqrt(g)[:, :, None, None].astype(np.complex128)
            return LinkChannels(cells, ues, g, bg, H=h)
        z = self._remap(keys)
        self._evolve(z, links, ues, t_s)
        self._phases(links, cells, ues)
        n_b = max(self.info.n_rb if self.n_anchor > 1 else 1, g.shape[1])
        g_b = np.broadcast_to(g, (g.shape[0], n_b))

        def rows(idx: np.ndarray) -> np.ndarray:
            G = self._signature_rows(idx)  # [n,B or 1,R,T], ‖G_b‖²_F = RT
            assert G is not None
            sg = np.sqrt(g[idx]).astype(np.float32)[:, :, None, None]  # keep complex64 / PT: mantém complex64
            h = sg * G if G.shape[1] == n_b else sg * G[:, :1]
            if h.shape[1] != n_b:
                h = np.broadcast_to(h, (h.shape[0], n_b, self.r, self.t))
            return h

        def at(k: np.ndarray, b: np.ndarray) -> np.ndarray:  # only the requested (link, RB) pairs
            # PT: apenas os pares (enlace, RB) pedidos
            self._signature_rows(np.unique(k), gather=False)
            G = self._G[k, b if self._G.shape[1] > 1 else 0]  # [n,R,T]
            sg = np.sqrt(g[k, b if g.shape[1] > 1 else 0]).astype(np.float32)[:, None, None]
            return sg * G

        lc = LinkChannels(
            cells, ues, g_b, bg, rows_fn=rows, at_fn=at, shape=(keys.size, n_b, self.r, self.t), buffer=self._hbuf
        )
        lc.white, lc.siso = white, siso
        self._hbuf = lc.buffer
        return lc

    def matrix(self, fo: FadingOutput, links: Any, t_s: float) -> ChannelMatrix:
        """Every detailed link materialized as a :class:`ChannelMatrix` (``H`` [K,R,T,B']).

        PT-BR: Todo enlace detalhado materializado como :class:`ChannelMatrix` (``H`` [K,R,T,B']).
        """
        lc = self.channels(fo, links, t_s)
        h = np.array(lc.full(), copy=True)
        return ChannelMatrix(
            cells=lc.cells, ues=lc.ues, H=np.moveaxis(h, 1, -1), gain=lc.gain, background=lc.background
        )

    def _evolve(self, z: np.ndarray, links: Any, ues: np.ndarray, t_s: float) -> None:
        if self._t_last is None:
            self._t_last = t_s
            return
        self._steps += 1
        if self._steps % max(int(self.cfg.update_slots), 1):
            return
        dt = t_s - self._t_last
        if dt <= 0:
            return
        vel = getattr(links, "ue_vel_mps", None)
        if vel is None:
            return
        speed = np.hypot(np.asarray(vel)[:, 0], np.asarray(vel)[:, 1])[ues]
        fd = speed * self.info.fc_hz / SPEED_OF_LIGHT
        # Doppler-adaptive: update once the largest Doppler phase drift reaches _MAX_PHASE rad
        # (J0(0.05) = 0.99938: the skipped decorrelation is negligible at any speed)
        # PT: adaptativo ao Doppler: atualiza quando a maior deriva de fase Doppler atinge _MAX_PHASE rad (J0(0.05) =
        # 0.99938: a descorrelação ignorada é desprezível em qualquer velocidade)
        if fd.size == 0 or 2.0 * np.pi * float(fd.max()) * dt < _MAX_PHASE:
            return
        self._t_last = t_s
        rho = j0(2.0 * np.pi * fd * dt)
        moving = np.abs(rho) < 1.0 - 1e-12
        if not moving.any():
            return
        idx = np.flatnonzero(moving)
        rr = rho[idx][:, None, None, None]
        noise = self._cn((idx.size, *z.shape[1:]))
        noise *= np.sqrt(np.maximum(1.0 - rr**2, 0.0))
        if idx.size == z.shape[0]:  # every link moves (e.g. virtual velocity): in place
            # PT: todo enlace se move (p.ex. velocidade virtual): in place
            z *= rr
            z += noise
            self._G_ok[:] = False
        else:
            z[idx] = rr * z[idx] + noise
            self._G_ok[idx] = False

    def _phases(self, links: Any, cells: np.ndarray, ues: np.ndarray) -> None:
        """[K,T] DFT phase of every link from its angles (recomputed only when the geometry changes).

        PT-BR: [K,T] fase DFT de todo enlace a partir dos seus ângulos (recalculada apenas quando a geometria muda).
        """
        key = (getattr(links, "version", None), id(self.keys))
        if self._d is not None and self._d_key == key:
            return
        az = np.radians(np.asarray(links.az_rel_deg)[cells, ues])
        el = np.radians(np.asarray(links.el_deg)[cells, ues])
        ph_h = np.pi * (np.sin(az) * np.cos(el))[:, None] * self.n1_idx[None, :]
        ph = ph_h + np.pi * np.sin(el)[:, None] * self.n2_idx[None, :]
        d = np.exp(1j * ph).astype(np.complex64)
        if self._d is not None and self._d.shape == d.shape and self._G_ok.any():
            self._G_ok &= np.all(d == self._d, axis=1)  # links whose angles changed / PT: enlaces cujos ângulos mudaram
        self._d, self._d_key = d, key

    def _signature_rows(self, idx: np.ndarray, gather: bool = True) -> np.ndarray | None:
        """[n,B,R,T] normalized spatial signatures of links ``idx`` (cached in ``self._G`` until they
        evolve; ``gather=False`` only makes them valid).

        PT-BR: [n,B,R,T] assinaturas espaciais normalizadas dos enlaces ``idx`` (em cache em ``self._G`` até evoluírem;
        ``gather=False`` apenas as torna válidas).
        """
        k_all, _, r, t = self.Z.shape
        nb = self.info.n_rb if self.n_anchor > 1 else 1
        if self._G.shape != (k_all, nb, r, t):
            self._G = np.empty((k_all, nb, r, t), dtype=np.complex64)
            self._G_ok = np.zeros(k_all, dtype=bool)
        need = idx[~self._G_ok[idx]]
        if need.size:
            need = np.unique(need)
            self._G[need] = self._signature(need)
            self._G_ok[need] = True
        return self._G[idx] if gather else None

    def _signature(self, idx: np.ndarray) -> np.ndarray:
        assert self._d is not None
        d = self._d[idx][:, None, None, :]  # [K,1,1,T]
        k, na, r, t = idx.size, self.n_anchor, self.r, self.t
        z = self.Z[idx].astype(np.complex64) * np.conj(d)
        zt = (z.reshape(-1, t) @ self._ct_T64).reshape(k, na, r, t)  # BLAS, flattened batch / PT: BLAS, lote achatado
        if r > 1:  # C_r Z: explicit sum over the R receive antennas (= the einsum, much faster)
            # PT: C_r Z: soma explícita sobre as R antenas de recepção (= o einsum, bem mais rápido)
            cr = self._cr64
            acc = cr[:, 0, None] * zt[:, :, None, 0, :]
            for s_ in range(1, r):
                acc = acc + cr[:, s_, None] * zt[:, :, None, s_, :]
            zt = acc
        a_ = (zt * d).reshape(k, na, r * t)  # C_r Z (D C_t Dᴴ)ᵀ per anchor / PT: C_r Z (D C_t Dᴴ)ᵀ por âncora
        G = np.matmul(self.interp[None], a_) if self.n_anchor > 1 else a_  # [K,B,RT] (linear interpolation)
        # PT: [K,B,RT] (interpolação linear)
        pw = np.einsum("kbx,kbx->kb", G.real, G.real) + np.einsum("kbx,kbx->kb", G.imag, G.imag)
        sc = np.sqrt((r * t) / np.maximum(pw, 1e-30)).astype(np.float32)
        Gf = G.view(np.float32).reshape(k, G.shape[1], 2 * r * t)
        Gf *= sc[..., None]  # real scaling of re/im (= complex × real) / PT: escala real de re/im (= complexo × real)
        return G.reshape(k, G.shape[1], r, t)


class MimoPath:
    """Per-slot MIMO computations of the engine (see module docstring).

    PT-BR: Cálculos MIMO por slot do motor (ver a docstring do módulo).
    """

    def __init__(self, info: SystemInfo, cfg: Any, precoder: Any, mu_precoder: Any, rng: np.random.Generator):
        self.info = info
        self.receiver = cfg.receiver
        self.precoder = precoder
        self.mu_precoder = mu_precoder
        self._pre_kw = {k for k in ("ues", "layers") if accepts(precoder.weights, k)}
        self.fallback = SpatialFallback(info, cfg, rng)
        self.matrix_top_k: int | None = getattr(cfg, "matrix_top_k", None)
        #: evaluate every link and every UE eagerly (reference mode for tests; same results)
        # PT: avalia todo enlace e todo UE de forma ansiosa (modo de referência para testes; mesmos resultados)
        self.eager = False
        self._white: tuple[Any, ...] | None = None
        self.max_streams = min(info.n_rx, info.n_tx)
        self.cm: ChannelMatrix | None = None
        self._cache: dict[str, Any] = {}

    # ------------------------------------------------------------------ channel / canal
    def update_channel(self, fading: Any, links: Any, t_s: float, rng: np.random.Generator) -> FadingOutput:
        """Channel matrices of the slot; returns the SISO-equivalent sparse :class:`FadingOutput`
        (for the scalar CSI interference and the legacy ``RxPower``).

        PT-BR: Matrizes de canal do slot; retorna o :class:`FadingOutput` esparso SISO equivalente (para a interferência
        escalar da CSI e o ``RxPower`` legado).
        """
        info = self.info
        mat = getattr(fading, "matrix", None)
        if mat is not None:
            cm = mat(links, t_s, rng)
            if cm.includes_antenna_gain:
                raise ValueError("ChannelMatrix.includes_antenna_gain=True is not supported (interfaces v1.2)")
            h = np.asarray(cm.H)
            if h.ndim != 4 or h.shape[1] != info.n_rx or h.shape[2] != info.n_tx:
                raise ValueError(f"ChannelMatrix.H must be [K,{info.n_rx},{info.n_tx},B'], got {h.shape}")
            cells_n = np.asarray(cm.cells, dtype=np.int64)
            ues_n = np.asarray(cm.ues, dtype=np.int64)
            g_n = np.asarray(cm.siso_gain(), dtype=np.float64)
            hk = np.moveaxis(h, -1, 1)  # [K,B',R,T]
            k_mat = self.matrix_top_k
            keep = None
            if k_mat is not None:
                keep = top_k_mask(cells_n, ues_n, np.asarray(links.rx_rb_mw), links.serving_cell, k_mat)
            if keep is not None and not keep.all():
                g2 = g_n if g_n.ndim == 2 else g_n[:, None]
                lc = LinkChannels(cells_n[keep], ues_n[keep], g_n[keep], float(cm.background), H=hk[keep])
                lc.white = (cells_n[~keep], ues_n[~keep], g2[~keep])
                lc.siso = (cells_n, ues_n, g_n, float(cm.background))
            else:
                lc = LinkChannels(cells_n, ues_n, g_n, float(cm.background), H=hk)
        else:
            lc = self.fallback.channels(fading.channel(links, t_s, rng), links, t_s)
        if self.eager:
            lc.full()
            lc._at_fn = None
        self.lc = lc
        cells, ues = lc.cells, lc.ues
        self.gk = np.asarray(lc.gain, dtype=np.float64)
        if self.gk.ndim == 1:
            self.gk = self.gk[:, None]
        self.cells, self.ues, self.bg = cells, ues, lc.background
        rx = np.asarray(links.rx_rb_mw)
        c = self._cache
        version = getattr(links, "version", None)
        same = (
            c.get("version") == version
            and c.get("rx") is rx
            and c["cells"].size == cells.size
            and np.array_equal(c["cells"], cells)
            and np.array_equal(c["ues"], ues)
        )
        if not same:  # link set or large scale changed (static UEs: built once)
            # PT: o conjunto de enlaces ou a grande escala mudou (UEs estáticos: construído uma vez)
            n_u = info.n_ues
            k = cells.size
            lk = cells * n_u + ues
            c["version"], c["rx"], c["cells"], c["ues"] = version, rx, cells.copy(), ues.copy()
            c["S"] = sp.csr_matrix((np.ones(k), (ues, np.arange(k))), shape=(n_u, k))
            c["rx_k"] = rx[cells, ues]
            c["link_key"] = np.sort(lk)
            c["order"] = np.argsort(lk, kind="stable")
        self.S, self.rx_k = c["S"], c["rx_k"]
        self.rx = rx
        wh = lc.white
        if wh is not None:  # [U,E] UE -> white link map, per-RB received power of those links
            # PT: [U,E] mapa UE -> enlace branco, potência recebida por RB desses enlaces
            n_e = wh[0].size
            s_w = sp.csr_matrix((np.ones(n_e), (wh[1], np.arange(n_e))), shape=(info.n_ues, n_e))
            rx_e = rx[wh[0], wh[1]]
            self._white = (s_w, wh[0], rx_e, rx_e[:, None] * wh[2])
        else:
            self._white = None
        if lc.siso is not None:  # the SISO-equivalent output keeps every link of the fading output
            # PT: a saída SISO equivalente mantém todo enlace da saída de desvanecimento
            c_all, u_all, g_all, bg_all = lc.siso
            return FadingOutput(gain=np.asarray(g_all, dtype=np.float64), cells=c_all, ues=u_all, background=bg_all)
        return FadingOutput(gain=self.gk, cells=cells, ues=ues, background=self.bg)

    @property
    def H(self) -> np.ndarray:
        """[K,B',R,T] channel of every detailed link of the slot (materializes the lazy rows).

        PT-BR: [K,B',R,T] canal de todo enlace detalhado do slot (materializa as linhas preguiçosas).
        """
        return self.lc.full()

    def serving_links(self, serv: np.ndarray) -> np.ndarray:
        """[U] index of the serving link of every UE in the detailed set.

        PT-BR: [U] índice do enlace servidor de todo UE no conjunto detalhado.
        """
        n_u = serv.shape[0]
        key = serv.astype(np.int64) * n_u + np.arange(n_u)
        lk, order = self._cache["link_key"], self._cache["order"]
        pos = np.minimum(np.searchsorted(lk, key), max(lk.size - 1, 0))
        if lk.size == 0 or np.any(lk[pos] != key):
            raise ValueError("fading.matrix must contain the serving link of every UE (interfaces v1.2)")
        return order[pos]

    # ------------------------------------------------------------------ CSI
    def measurement(
        self,
        slot: int,
        serv: np.ndarray,
        rxp: Any,
        active: np.ndarray | None,
        noise_mw: float,
        kind: str,
        only: np.ndarray | None = None,
    ) -> SinrMeasurement:
        """Whitened serving channel with the scalar (spatially white) noise + interference of
        ``active`` [C,B] (None = full load). ``only`` [U'] restricts the evaluation to the UEs that
        measure in this slot (rows of the other UEs are NaN, ``measured`` marks the valid rows).

        PT-BR: Canal servidor branqueado com o ruído + interferência escalares (espacialmente brancos) de ``active``
        [C,B] (None = plena carga). ``only`` [U'] restringe a avaliação aos UEs que medem neste slot (as linhas dos
        outros UEs são NaN, ``measured`` marca as linhas válidas).
        """
        n_b = self.info.n_rb
        n_u = serv.shape[0]
        _, interf = rxp.signal_interference(serv, active)
        ks = self.serving_links(serv)
        if self.eager:
            only = None
        if only is None:
            u = np.arange(n_u)
        else:
            u = np.asarray(only, dtype=np.int64)
        hs = self.lc.rows(ks[u])  # [U',B',R,T]
        rx_s = self.rx[serv[u], u]
        scale = np.sqrt(rx_s[:, None] / (np.maximum(interf[u], 0.0) + noise_mw))  # [U',B]
        hw = hs * scale[:, :, None, None] if hs.shape[1] == n_b else hs[:, :1] * scale[:, :, None, None]
        sinr = np.sum(np.abs(hw) ** 2, axis=(2, 3)) / self.info.n_tx
        if only is None:
            return SinrMeasurement(slot=slot, sinr_rb_lin=sinr, interference=kind, h_white=hw)
        # same memory layout as the full evaluation (downstream reductions depend on it)
        # PT: mesmo layout de memória da avaliação completa (as reduções seguintes dependem dele)
        hw_all = np.empty_like(hw, shape=(n_u, *hw.shape[1:]))
        hw_all.fill(np.nan)
        hw_all[u] = hw
        s_all = np.full((n_u, n_b), np.nan)
        s_all[u] = sinr
        measured = np.zeros(n_u, dtype=bool)
        measured[u] = True
        return SinrMeasurement(slot=slot, sinr_rb_lin=s_all, interference=kind, h_white=hw_all, measured=measured)

    # ------------------------------------------------------------------ data SINR / SINR de dados
    def slot_sinr(
        self, alloc: Any, mask: np.ndarray, serv: np.ndarray, csi: Any, noise_mw: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Per-layer SINR of the scheduled UEs.

        Returns ``(sched [K], sinr_layer [K,B,L], mask3 [K,B,L], layers [K])`` (nan where not allocated).

        PT-BR: SINR por camada dos UEs escalonados.

        Retorna ``(sched [K], sinr_layer [K,B,L], mask3 [K,B,L], layers [K])`` (nan onde não alocado).
        """
        info = self.info
        n_c, n_b = info.n_cells, info.n_rb
        sched = np.flatnonzero(mask.any(axis=1))
        ns = sched.size
        if ns == 0:
            z = np.zeros((0, n_b, 1))
            return sched, z, z.astype(bool), np.zeros(0, np.int64)
        nu = np.clip(np.asarray(alloc.layers, dtype=np.int64)[sched], 1, self.max_streams)
        ks_all = self.serving_links(serv)
        ks = ks_all[sched]
        hs = self.lc.rows(ks)  # [K,B',R,T]
        # 1. single-user precoders
        # PT: 1. pré-codificadores monousuário
        kw: dict[str, Any] = {}
        if "ues" in self._pre_kw:
            kw["ues"] = sched
        if "layers" in self._pre_kw:
            kw["layers"] = nu
        W = np.asarray(self.precoder.weights(hs, csi, **kw))
        if W.ndim == 3:
            W = W[:, None]
        l_max = int(nu.max())
        if W.shape[-1] < l_max:
            W = np.concatenate([W, np.zeros((*W.shape[:-1], l_max - W.shape[-1]), W.dtype)], axis=-1)
        W = W * (np.arange(W.shape[-1])[None, :] < nu[:, None])[:, None, None, :]
        pos = np.full(info.n_ues, -1, dtype=np.int64)
        pos[sched] = np.arange(ns)
        # 2. streams per (cell, RB)
        # PT: 2. fluxos por (célula, RB)
        users = np.asarray(alloc.rb_users) if alloc.rb_users is not None else np.asarray(alloc.rb_owner)[..., None]
        users = np.where(users >= 0, users, -1)
        cnt = (users >= 0).sum(axis=2)  # [C,B]
        n_str = np.where(users >= 0, nu[np.maximum(pos[np.maximum(users, 0)], 0)], 0).sum(axis=2)  # streams [C,B]
        # PT: fluxos [C,B]
        lam = max(int(n_str.max()), 1)
        X = np.zeros((n_c, n_b, info.n_tx, lam), dtype=np.complex128)
        own = np.full((n_c, n_b, lam), -1, dtype=np.int64)
        lay = np.zeros((n_c, n_b, lam), dtype=np.int64)
        wb = W.shape[1]
        cs, bs = np.nonzero(cnt == 1)
        if cs.size:
            u = users[cs, bs].max(axis=1)
            p = pos[u]
            X[cs, bs, :, :l_max] = W[p, bs if wb > 1 else 0] / np.sqrt(nu[p])[:, None, None]
            ll = np.arange(l_max)[None, :]
            ok = ll < nu[p][:, None]
            own[cs, bs, :l_max] = np.where(ok, u[:, None], -1)
            lay[cs, bs, :l_max] = np.where(ok, ll, 0)
        cm_, bm_ = np.nonzero(cnt > 1)
        if cm_.size:
            self._mu_streams(cm_, bm_, users, pos, nu, W, X, own, lay, n_str)
        # 3. desired streams and interference per (UE, RB) pair
        # PT: 3. fluxos desejados e interferência por par (UE, RB)
        pu, pb = np.nonzero(mask[sched])
        s_cell = serv[sched][pu]
        hp = hs[pu, pb if hs.shape[1] > 1 else 0]  # [P,R,T]
        rx_s = self.rx[serv[sched], sched]
        A = np.sqrt(rx_s[pu])[:, None, None] * bmm(hp, X[s_cell, pb])  # [P,R,Λ]
        Kp = self._interference(sched, serv, X, pu, pb, noise_mw)  # [P,R,R]
        # 4. receiver per number of streams on the RB
        # PT: 4. receptor por número de fluxos no RB
        gam = np.zeros((pu.size, lam))
        nstr_p = n_str[s_cell, pb]
        for n in np.unique(nstr_p):
            sel = nstr_p == n
            if n <= 0:
                continue
            gam[sel, :n] = stream_sinr(A[sel][..., :n], Kp[sel], self.receiver)
        sinr_layer = np.full((ns, n_b, l_max), np.nan)
        own_p = own[s_cell, pb]  # [P,Λ]
        lay_p = lay[s_cell, pb]
        mine = own_p == sched[pu][:, None]
        pi, si = np.nonzero(mine)
        sinr_layer[pu[pi], pb[pi], lay_p[pi, si]] = gam[pi, si]
        mask3 = mask[sched][..., None] & (np.arange(l_max)[None, None, :] < nu[:, None, None])
        mask3 &= np.isfinite(sinr_layer)
        return sched, sinr_layer, mask3, nu

    def _mu_streams(
        self,
        cm_: np.ndarray,
        bm_: np.ndarray,
        users: np.ndarray,
        pos: np.ndarray,
        nu: np.ndarray,
        W: np.ndarray,
        X: np.ndarray,
        own: np.ndarray,
        lay: np.ndarray,
        n_str: np.ndarray,
    ) -> None:
        """Multi-user streams on RBs with several co-scheduled UEs: ZF/RZF (``mu_precoder``) on
        the effective channels ``w_u,lᴴ`` (the UEs' single-user precoder columns, i.e. the
        reported PMI beams).

        PT-BR: Fluxos multiusuário em RBs com vários UEs co-escalonados: ZF/RZF (``mu_precoder``) sobre os canais
        efetivos ``w_u,lᴴ`` (as colunas do pré-codificador monousuário dos UEs, isto é, os feixes de PMI reportados).
        """
        wb = W.shape[1]
        k_mu = users.shape[2]
        l_max = W.shape[-1]
        for n in np.unique(n_str[cm_, bm_]):
            sel = n_str[cm_, bm_] == n
            c, b = cm_[sel], bm_[sel]
            g = c.size
            heff = np.zeros((g, n, W.shape[2]), dtype=np.complex128)
            o = np.full((g, n), -1, dtype=np.int64)
            ly = np.zeros((g, n), dtype=np.int64)
            j = np.zeros(g, dtype=np.int64)
            for m in range(k_mu):
                u = users[c, b, m]
                valid = u >= 0
                p = pos[np.maximum(u, 0)]
                for li in range(l_max):
                    use = valid & (li < nu[np.maximum(p, 0)])
                    if not use.any():
                        continue
                    r = np.flatnonzero(use)
                    heff[r, j[r]] = np.conj(W[p[r], b[r] if wb > 1 else 0, :, li])
                    o[r, j[r]] = u[r]
                    ly[r, j[r]] = li
                    j[r] += 1
            if self.mu_precoder is not None:
                wmu = np.asarray(self.mu_precoder.weights(heff, None))
            else:
                wmu = rzf_precoder(heff)
            X[c, b, :, :n] = wmu / np.sqrt(n)
            own[c, b, :n] = o
            lay[c, b, :n] = ly

    def _interference(
        self, sched: np.ndarray, serv: np.ndarray, X: np.ndarray, pu: np.ndarray, pb: np.ndarray, noise_mw: float
    ) -> np.ndarray:
        """[P,R,R] noise + inter-cell interference covariance of the allocated pairs
        ``(sched[pu], pb)``: detailed interfering links precoded with the cells' actual streams
        ``H_c,u,b X_c,b``, plus the white power of every other active cell.

        PT-BR: [P,R,R] covariância de ruído + interferência intercelular dos pares alocados ``(sched[pu], pb)``: enlaces
        interferentes detalhados precodificados com os fluxos reais das células ``H_c,u,b X_c,b``, mais a potência
        branca de toda outra célula ativa.
        """
        r = self.info.n_rx
        n_p = pu.size
        S_sub = self.S[sched].tocsr()  # [K, links] / PT: [K, enlaces]
        active = np.any(X != 0, axis=(2, 3))  # [C,B]
        cov = np.zeros((n_p, r, r), dtype=np.complex128)
        # expand pairs x detailed links of the pair's UE
        # PT: expande pares x enlaces detalhados do UE do par
        indptr, idx = S_sub.indptr, S_sub.indices
        deg = np.diff(indptr)[pu]
        if deg.sum():
            pair = np.repeat(np.arange(n_p), deg)
            start = np.repeat(indptr[pu], deg)
            within = np.arange(pair.size) - np.repeat(np.cumsum(deg) - deg, deg)
            lk = idx[start + within]
            b = pb[pair]
            c = self.cells[lk]
            keep = (c != serv[sched][pu[pair]]) & active[c, b]
            pair, lk, b, c = pair[keep], lk[keep], b[keep], c[keep]
            if lk.size:
                hk = self.lc.at(lk, b)  # [N,R,T]
                gk = bmm(hk, X[c, b])  # [N,R,Λ]
                q = bmm(gk, np.conj(np.swapaxes(gk, -1, -2))) * self.rx_k[lk][:, None, None]
                agg = sp.csr_matrix((np.ones(pair.size), (pair, np.arange(pair.size))), shape=(n_p, pair.size))
                cov += (agg @ q.reshape(pair.size, -1)).reshape(n_p, r, r)
        # white part: every non-detailed active cell, power P·bg per receive antenna
        # PT: parte branca: toda célula ativa não detalhada, potência P·bg por antena de recepção
        a = active.astype(np.float64)
        tot = (self.rx[:, sched].T @ a)[pu, pb]  # all cells / PT: todas as células
        det = (S_sub @ (self.rx_k[:, None] * a[self.cells]))[pu, pb]  # detailed (incl. serving)
        # PT: detalhadas (incl. a servidora)
        white = np.maximum(self.bg * (tot - det), 0.0) + noise_mw
        if self._white is not None:  # detailed links without a matrix: white, with their per-RB power
            # PT: enlaces detalhados sem matriz: brancos, com a sua potência por RB
            s_w, c_w, rx_e, p_e = self._white
            s_sub = s_w[sched]
            a_e = a[c_w]  # [E,B]
            det_e = (s_sub @ (rx_e[:, None] * a_e))[pu, pb]
            fad_e = (s_sub @ (p_e * a_e))[pu, pb]  # Σ_E P·g_b (p_e [E,B'] broadcasts over B)
            # PT: Σ_E P·g_b (p_e [E,B'] é difundido sobre B)
            white = np.maximum(self.bg * (tot - det - det_e), 0.0) + fad_e + noise_mw
        cov += white[:, None, None] * np.eye(r)
        return cov
