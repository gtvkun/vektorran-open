"""Type I single-panel codebook, ``codebookMode = 1``, ranks 1–4 (3GPP TS 38.214 V17
§5.2.2.2.1; ``docs/specs/antenna.md`` §4.6).

Port layout ``(N1, N2, O1, O2)`` per Tab. 5.2.2.2.1-2 (:func:`port_layout`); 2 ports per
Tab. 5.2.2.2.1-1. Port order (interfaces v1.2, :class:`~vektorran.core.interfaces.PortLayout`):
``t = pol·N1N2 + n1·N2 + n2`` — the first half of the ports is the +45° slant.

DFT vectors (TS 38.214 §5.2.2.2.1):

    u_m      = [1, e^{j2πm/(O2N2)}, …, e^{j2πm(N2−1)/(O2N2)}]          (u_m = 1 if N2 = 1)
    v_{l,m}  = [u_m, e^{j2πl/(O1N1)} u_m, …, e^{j2πl(N1−1)/(O1N1)} u_m]
    φ_n      = e^{jπn/2},  θ_p = e^{jπp/4}

* rank 1: ``W = [v_{l,m}; φ_n v_{l,m}]/√P``, i11 ∈ [0, N1O1), i12 ∈ [0, N2O2), i2 ∈ 0..3;
* rank 2: ``W = [v_{l,m} v_{l',m'}; φ_n v_{l,m} −φ_n v_{l',m'}]/√(2P)``, (l', m') = (l+k1, m+k2)
  with (k1, k2) from i13 (Tab. 5.2.2.2.1-3), i2 ∈ {0, 1};
* ranks 3/4, P < 16: ``[v v' v (v'); φv φv' −φv (−φv')]/√(νP)``, (k1, k2) from i13
  (Tab. 5.2.2.2.1-4), i2 ∈ {0, 1};
* ranks 3/4, P ≥ 16: ṽ_{l,m} over the first N1/2 horizontal ports, i11 ∈ [0, N1O1/2),
  i13 = p ∈ 0..3 (θ_p), i2 ∈ {0, 1} — **CONFERIR** the block structure against TS 38.214
  (not settled in ``docs/standards_check.md``).

v_{l,m} is periodic in l (period N1O1) and m (period N2O2), so l' = l + k1 needs no explicit
modulo (TS 38.214 V17.5.0 §5.2.2.2.1; ``docs/standards_check.md`` item 2). The TS normalization gives ‖W‖_F = 1;
:meth:`TypeICodebook.matrices` returns unit-norm **columns** (‖W‖²_F = ν, interfaces v1.2) unless
``ts_norm=True``. Flat PMI index: lexicographic over ``(i11, i12, i13, i2)`` (i2 fastest);
:meth:`TypeICodebook.indices` gives the tuple of each PMI.

PT-BR: Codebook Type I de painel único, ``codebookMode = 1``, ranks 1–4 (3GPP TS 38.214 V17 §5.2.2.2.1;
``docs/specs/antenna.md`` §4.6).

Layout de portas ``(N1, N2, O1, O2)`` conforme a Tab. 5.2.2.2.1-2 (:func:`port_layout`); 2 portas conforme a
Tab. 5.2.2.2.1-1. Ordem das portas (interfaces v1.2, :class:`~vektorran.core.interfaces.PortLayout`):
``t = pol·N1N2 + n1·N2 + n2`` — a primeira metade das portas é a polarização inclinada de +45°.

Vetores DFT (TS 38.214 §5.2.2.2.1): u_m, v_{l,m}, φ_n e θ_p como nas fórmulas acima.

* rank 1: ``W = [v_{l,m}; φ_n v_{l,m}]/√P``, i11 ∈ [0, N1O1), i12 ∈ [0, N2O2), i2 ∈ 0..3;
* rank 2: ``W = [v_{l,m} v_{l',m'}; φ_n v_{l,m} −φ_n v_{l',m'}]/√(2P)``, (l', m') = (l+k1, m+k2) com (k1, k2) dado
  por i13 (Tab. 5.2.2.2.1-3), i2 ∈ {0, 1};
* ranks 3/4, P < 16: ``[v v' v (v'); φv φv' −φv (−φv')]/√(νP)``, (k1, k2) dado por i13 (Tab. 5.2.2.2.1-4),
  i2 ∈ {0, 1};
* ranks 3/4, P ≥ 16: ṽ_{l,m} sobre as primeiras N1/2 portas horizontais, i11 ∈ [0, N1O1/2), i13 = p ∈ 0..3 (θ_p),
  i2 ∈ {0, 1} — **CONFERIR** a estrutura de blocos contra a TS 38.214 (não resolvido em
  ``docs/standards_check.md``).

v_{l,m} é periódico em l (período N1O1) e em m (período N2O2), então l' = l + k1 dispensa módulo explícito
(TS 38.214 V17.5.0 §5.2.2.2.1; ``docs/standards_check.md`` item 2). A normalização da TS dá ‖W‖_F = 1;
:meth:`TypeICodebook.matrices` retorna **colunas** de norma unitária (‖W‖²_F = ν, interfaces v1.2), a menos que
``ts_norm=True``. Índice PMI plano: lexicográfico sobre ``(i11, i12, i13, i2)`` (i2 varia mais rápido);
:meth:`TypeICodebook.indices` dá a tupla de cada PMI.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from vektorran.core.interfaces import PortLayout

__all__ = [
    "SUPPORTED_LAYOUTS",
    "TypeICodebook",
    "cellscan_grid",
    "codebook_for",
    "copol_grid",
    "dft_grid",
    "port_layout",
]

#: TS 38.214 Tab. 5.2.2.2.1-2 — supported (N1, N2) per number of CSI-RS ports (first = default).
# PT: TS 38.214 Tab. 5.2.2.2.1-2 — (N1, N2) suportados por número de portas CSI-RS (o primeiro é o valor padrão).
SUPPORTED_LAYOUTS: dict[int, tuple[tuple[int, int], ...]] = {
    4: ((2, 1),),
    8: ((2, 2), (4, 1)),
    12: ((3, 2), (6, 1)),
    16: ((4, 2), (8, 1)),
    24: ((4, 3), (6, 2), (12, 1)),
    32: ((4, 4), (8, 2), (16, 1)),
}


def port_layout(
    n_tx: int,
    n1: int | None = None,
    n2: int | None = None,
    o1: int | None = None,
    o2: int | None = None,
    n_pol: int = 2,
) -> PortLayout | None:
    """Port layout of ``n_tx`` BS ports: ``None`` for 1 port, the 2-port codebook for 2, else
    (N1, N2) of Tab. 5.2.2.2.1-2 (``n1``/``n2`` override the first row) and (O1, O2) = (4, 4), or
    (4, 1) when N2 = 1 (Tab. 5.2.2.2.1-2).

    PT-BR: Layout das ``n_tx`` portas da BS: ``None`` para 1 porta, o codebook de 2 portas para 2; caso contrário (N1,
    N2) da Tab. 5.2.2.2.1-2 (``n1``/``n2`` substituem a primeira linha) e (O1, O2) = (4, 4), ou (4, 1) quando N2 = 1
    (Tab. 5.2.2.2.1-2).
    """
    n_tx = int(n_tx)
    if n_tx == 1:
        return None
    if n_pol == 1:  # single-polarized N1 x N2 array (no Type I codebook) / PT: arranjo N1 x N2 de polarização única
        if n1 is None or n2 is None or n1 * n2 != n_tx:
            raise ValueError(f"single-polarized ports need n1·n2 = n_tx = {n_tx} (got n1={n1}, n2={n2})")
        o1 = 4 if o1 is None else int(o1)
        o2 = (4 if n2 > 1 else 1) if o2 is None else int(o2)
        return PortLayout(int(n1), int(n2), o1, o2, 1)
    if n_tx == 2:
        return PortLayout(1, 1, 1, 1, 2)
    if n1 is None or n2 is None:
        rows = SUPPORTED_LAYOUTS.get(n_tx)
        if rows is None:
            raise ValueError(f"n_tx={n_tx} not in TS 38.214 Tab. 5.2.2.2.1-2; give phy.mimo.n1/n2")
        cand = [r for r in rows if (n1 is None or r[0] == n1) and (n2 is None or r[1] == n2)]
        if not cand:
            raise ValueError(f"no (N1,N2) for n_tx={n_tx} with n1={n1}, n2={n2}")
        n1, n2 = cand[0]
    if 2 * n1 * n2 != n_tx:
        raise ValueError(f"2·N1·N2 = {2 * n1 * n2} != n_tx = {n_tx}")
    o1 = 4 if o1 is None else int(o1)
    o2 = (4 if n2 > 1 else 1) if o2 is None else int(o2)
    return PortLayout(int(n1), int(n2), o1, o2, 2)


# TS 38.214 Tab. 5.2.2.2.1-3 (rank 2): i13 -> (k1, k2) in units of (O1, O2)
# PT: TS 38.214 Tab. 5.2.2.2.1-3 (rank 2): i13 -> (k1, k2) em unidades de (O1, O2)
def _k_rank2(n1: int, n2: int) -> list[tuple[int, int]]:
    if n1 > n2 > 1:
        return [(0, 0), (1, 0), (0, 1), (2, 0)]
    if n1 == n2:
        return [(0, 0), (1, 0), (0, 1), (1, 1)]
    if n1 == 2 and n2 == 1:
        return [(0, 0), (1, 0)]
    if n1 > 2 and n2 == 1:
        return [(0, 0), (1, 0), (2, 0), (3, 0)]
    raise ValueError(f"(N1,N2)=({n1},{n2}) not covered by Tab. 5.2.2.2.1-3")


# TS 38.214 Tab. 5.2.2.2.1-4 (ranks 3-4, P < 16): i13 -> (k1, k2) in units of (O1, O2)
# PT: TS 38.214 Tab. 5.2.2.2.1-4 (ranks 3-4, P < 16): i13 -> (k1, k2) em unidades de (O1, O2)
_K_RANK34: dict[tuple[int, int], list[tuple[int, int]]] = {
    (2, 1): [(1, 0)],
    (4, 1): [(1, 0), (2, 0), (3, 0)],
    (6, 1): [(1, 0), (2, 0), (3, 0), (4, 0)],
    (2, 2): [(1, 0), (0, 1), (1, 1)],
    (3, 2): [(1, 0), (0, 1), (1, 1), (2, 0)],
}


def _v(
    l_idx: np.ndarray, m_idx: np.ndarray, n1: int, n2: int, o1: int, o2: int, n1_len: int | None = None
) -> np.ndarray:
    """[..., n1_len·N2] DFT vectors v_{l,m} (n1_len = N1, or N1/2 for ṽ with phase step 4π).

    PT-BR: Vetores DFT v_{l,m} [..., n1_len·N2] (n1_len = N1, ou N1/2 para ṽ com passo de fase 4π).
    """
    step = 1
    if n1_len is not None and n1_len != n1:
        step = 2  # ṽ: e^{j4πl·i/(O1N1)}
    n1_len = n1 if n1_len is None else n1_len
    i1 = np.arange(n1_len)
    i2 = np.arange(n2)
    a = np.exp(2j * np.pi * step * np.asarray(l_idx)[..., None] * i1 / (o1 * n1))  # [...,n1_len]
    b = np.exp(2j * np.pi * np.asarray(m_idx)[..., None] * i2 / (o2 * n2))  # [...,N2]
    return (a[..., :, None] * b[..., None, :]).reshape(*np.shape(l_idx), n1_len * n2)


class TypeICodebook:
    """Type I single-panel codebook (mode 1) for a :class:`PortLayout`; ``None`` = 1 port.

    PT-BR: Codebook Type I de painel único (modo 1) para um :class:`PortLayout`; ``None`` = 1 porta.
    """

    def __init__(self, layout: PortLayout | None):
        self.layout = layout
        self.n_ports = 1 if layout is None else layout.n_ports
        self._cache: dict[tuple[int, bool], tuple[np.ndarray, np.ndarray]] = {}

    @property
    def max_rank(self) -> int:
        if self.layout is None:
            return 1
        if self.n_ports == 2:
            return 2
        lay = self.layout
        if self.n_ports < 16 and (lay.n1, lay.n2) not in _K_RANK34:
            return 2
        return 4

    def n_pmi(self, rank: int) -> int:
        return int(self._build(rank)[0].shape[0])

    def matrices(self, rank: int, ts_norm: bool = False) -> np.ndarray:
        """[n_pmi, T, rank] complex. Unit-norm columns (‖W‖²_F = rank), or the TS 38.214
        normalization ‖W‖_F = 1 with ``ts_norm``. Read-only (cached).

        PT-BR: [n_pmi, T, rank] complexo. Colunas de norma unitária (‖W‖²_F = rank), ou a normalização da TS 38.214
        ‖W‖_F = 1 com ``ts_norm``. Somente leitura (em cache).
        """
        w = self._build(rank)[0]
        if ts_norm:
            return w / np.sqrt(rank)
        return w

    def indices(self, rank: int) -> np.ndarray:
        """[n_pmi, 4] int: (i11, i12, i13, i2) of each flat PMI (i13 = 0 where unused).

        PT-BR: [n_pmi, 4] int: (i11, i12, i13, i2) de cada PMI plano (i13 = 0 onde não é usado).
        """
        return self._build(rank)[1]

    # ------------------------------------------------------------------ construction / construção
    def _build(self, rank: int) -> tuple[np.ndarray, np.ndarray]:
        rank = int(rank)
        if not 1 <= rank <= self.max_rank:
            raise ValueError(f"rank {rank} not supported with {self.n_ports} ports (max {self.max_rank})")
        key = (rank, False)
        if key not in self._cache:
            w, idx = self._generate(rank)
            # unit-norm columns: every TS column has the same norm, rescale to 1
            # PT: colunas de norma unitária: toda coluna da TS tem a mesma norma; reescalar para 1
            w = w / np.linalg.norm(w, axis=1, keepdims=True)
            w.flags.writeable = False
            idx.flags.writeable = False
            self._cache[key] = (w, idx)
        return self._cache[key]

    def _generate(self, rank: int) -> tuple[np.ndarray, np.ndarray]:
        lay = self.layout
        if lay is None:
            return np.ones((1, 1, 1), dtype=np.complex128), np.zeros((1, 4), dtype=np.int64)
        if self.n_ports == 2:  # Tab. 5.2.2.2.1-1
            if rank == 1:
                phi = np.exp(1j * np.pi * np.arange(4) / 2)
                w = np.stack([np.ones(4), phi], axis=1)[:, :, None] / np.sqrt(2)
                idx = np.column_stack([np.zeros((4, 3), np.int64), np.arange(4)])
            else:
                w = np.array([[[1, 1], [1, -1]], [[1, 1], [1j, -1j]]], dtype=np.complex128) / 2
                idx = np.column_stack([np.zeros((2, 3), np.int64), np.arange(2)])
            return w.astype(np.complex128), idx
        n1, n2, o1, o2 = lay.n1, lay.n2, lay.o1, lay.o2
        p = self.n_ports
        if rank >= 3 and p >= 16:
            return self._rank34_large(rank)
        n_i2 = 4 if rank == 1 else 2
        if rank == 1:
            ks = [(0, 0)]
        elif rank == 2:
            ks = _k_rank2(n1, n2)
        else:
            ks = _K_RANK34[(n1, n2)]
        n_i12 = n2 * o2
        l_, m_, k_, n_ = np.meshgrid(
            np.arange(n1 * o1), np.arange(n_i12), np.arange(len(ks)), np.arange(n_i2), indexing="ij"
        )
        l_, m_, k_, n_ = (a.ravel() for a in (l_, m_, k_, n_))
        k1 = np.array([k[0] for k in ks])[k_] * o1
        k2 = np.array([k[1] for k in ks])[k_] * o2
        v = _v(l_, m_, n1, n2, o1, o2)  # [N,N1N2]
        vp = _v(l_ + k1, m_ + k2, n1, n2, o1, o2)
        phi = np.exp(1j * np.pi * n_ / 2)[:, None]
        if rank == 1:
            cols = [np.concatenate([v, phi * v], axis=1)]
        elif rank == 2:
            cols = [np.concatenate([v, phi * v], axis=1), np.concatenate([vp, -phi * vp], axis=1)]
        else:
            cols = [
                np.concatenate([v, phi * v], axis=1),
                np.concatenate([vp, phi * vp], axis=1),
                np.concatenate([v, -phi * v], axis=1),
            ]
            if rank == 4:
                cols.append(np.concatenate([vp, -phi * vp], axis=1))
        w = np.stack(cols, axis=2) / np.sqrt(rank * p)
        idx = np.column_stack([l_, m_, k_ if rank > 1 else np.zeros_like(k_), n_]).astype(np.int64)
        return w, idx

    def _rank34_large(self, rank: int) -> tuple[np.ndarray, np.ndarray]:
        """Ranks 3/4 with P ≥ 16 (TS 38.214 §5.2.2.2.1, ṽ and θ_p) — CONFERIR, see docs/standards_check.md.

        PT-BR: Ranks 3/4 com P ≥ 16 (TS 38.214 §5.2.2.2.1, ṽ e θ_p) — CONFERIR, ver docs/standards_check.md.
        """
        lay = self.layout
        assert lay is not None
        n1, n2, o1, o2 = lay.n1, lay.n2, lay.o1, lay.o2
        p = self.n_ports
        l_, m_, p_, n_ = np.meshgrid(
            np.arange(n1 * o1 // 2), np.arange(n2 * o2), np.arange(4), np.arange(2), indexing="ij"
        )
        l_, m_, p_, n_ = (a.ravel() for a in (l_, m_, p_, n_))
        vt = _v(l_, m_, n1, n2, o1, o2, n1_len=n1 // 2)  # [N, N1N2/2]
        th = np.exp(1j * np.pi * p_ / 4)[:, None]
        ph = np.exp(1j * np.pi * n_ / 2)[:, None]
        # sign pattern per column: (θ block, φ block, φθ block)
        # PT: padrão de sinais por coluna: (bloco θ, bloco φ, bloco φθ)
        signs = [(1, 1, 1), (-1, 1, -1), (1, -1, -1), (-1, -1, 1)][:rank]
        cols = [
            np.concatenate([vt, s_t * th * vt, s_p * ph * vt, s_pt * ph * th * vt], axis=1) for s_t, s_p, s_pt in signs
        ]
        w = np.stack(cols, axis=2) / np.sqrt(rank * p)
        idx = np.column_stack([l_, m_, p_, n_]).astype(np.int64)
        return w, idx

    # ------------------------------------------------------------------ helpers / auxiliares
    def convert(self, pmi: np.ndarray, from_rank: np.ndarray | int, to_rank: np.ndarray | int) -> np.ndarray:
        """Map PMIs reported for ``from_rank`` to the closest PMI of ``to_rank`` (same beam
        (i11, i12), i13 = 0, i2 clipped) — used when a transmission rank differs from the RI.

        PT-BR: Mapeia os PMIs reportados para ``from_rank`` no PMI mais próximo de ``to_rank`` (mesmo feixe (i11, i12),
        i13 = 0, i2 saturado) — usado quando o rank de transmissão difere do RI.
        """
        pmi = np.asarray(pmi, dtype=np.int64).copy()
        fr = np.broadcast_to(np.asarray(from_rank, dtype=np.int64), pmi.shape)
        tr = np.broadcast_to(np.asarray(to_rank, dtype=np.int64), pmi.shape)
        out = np.where(pmi >= 0, pmi, 0)
        for r_from in np.unique(fr):
            for r_to in np.unique(tr):
                sel = (fr == r_from) & (tr == r_to) & (pmi >= 0)
                if not sel.any() or r_from == r_to:
                    continue
                if not (1 <= r_from <= self.max_rank and 1 <= r_to <= self.max_rank):
                    out[sel] = 0
                    continue
                src = self.indices(int(r_from))[np.clip(pmi[sel], 0, self.n_pmi(int(r_from)) - 1)]
                dst = self.indices(int(r_to))
                i11, i12, i2 = src[:, 0], src[:, 1], src[:, 3]
                big_from = r_from >= 3 and self.n_ports >= 16
                big_to = r_to >= 3 and self.n_ports >= 16
                if big_from and not big_to:
                    i11 = i11 * 2
                elif big_to and not big_from:
                    i11 = i11 // 2
                n_i2 = int(dst[:, 3].max()) + 1
                i2 = np.minimum(i2, n_i2 - 1)
                key = dst[:, 0] * 1_000_000 + dst[:, 1] * 1000 + dst[:, 2] * 10 + dst[:, 3]
                want = i11 * 1_000_000 + i12 * 1000 + i2
                pos = np.searchsorted(key, want)
                pos = np.clip(pos, 0, key.size - 1)
                out[sel] = np.where(key[pos] == want, pos, 0)
        return out


@lru_cache(maxsize=32)
def codebook_for(layout: PortLayout | None) -> TypeICodebook:
    """Shared (cached) codebook instance for a layout.

    PT-BR: Instância de codebook compartilhada (em cache) para um layout.
    """
    return TypeICodebook(layout)


def copol_grid(grid: np.ndarray, n_pol: int) -> np.ndarray:
    """Extend a single-polarization beam grid ``[T', NB]`` to a port layout with ``n_pol`` polarizations.

    ``n_pol = 1``: the grid itself. ``n_pol = 2``: ``[2T', 4·NB]`` beams ``[v; φ·v]/√2`` with the co-phasing
    ``φ = j^p``, p = 0..3 (port order ``t = pol·T' + …``, beam index ``p·NB + b``), as in a rank-1 Type I PMI.

    PT-BR: Estende uma grade de feixes de polarização única ``[T', NB]`` para um layout de portas com ``n_pol``
    polarizações. ``n_pol = 1``: a própria grade. ``n_pol = 2``: ``[2T', 4·NB]`` feixes ``[v; φ·v]/√2`` com a
    co-fase ``φ = j^p``, p = 0..3 (ordem das portas ``t = pol·T' + …``, índice do feixe ``p·NB + b``), como num PMI
    Tipo I de rank 1.
    """
    if n_pol == 1:
        return grid
    phi = 1j ** np.arange(4)
    w = np.concatenate([np.vstack([grid, f * grid]) for f in phi], axis=1) / np.sqrt(2.0)
    w.flags.writeable = False
    return w


def dft_grid(ports: PortLayout) -> np.ndarray:
    """[T, N1O1·N2O2·(4 if dual-pol)] unit-norm oversampled 2D DFT beams ``v_{l,m}`` of a port layout (port
    order ``t = pol·N1N2 + n1·N2 + n2``), beam index ``l·N2O2 + m`` (dual-pol: co-phased, see ``copol_grid``).

    PT-BR: [T, N1O1·N2O2·(4 se dupla pol.)] feixes DFT 2D sobreamostrados ``v_{l,m}`` de norma unitária de um
    layout de portas (ordem das portas ``t = pol·N1N2 + n1·N2 + n2``), índice do feixe ``l·N2O2 + m`` (dupla
    polarização: co-fasados, ver ``copol_grid``).
    """
    return _dft_grid(int(ports.n1), int(ports.n2), int(ports.o1), int(ports.o2), int(ports.n_pol))


@lru_cache(maxsize=16)
def _dft_grid(n1: int, n2: int, o1: int, o2: int, n_pol: int = 1) -> np.ndarray:
    ls = np.arange(n1 * o1)
    m = np.arange(n2 * o2)
    v1 = np.exp(2j * np.pi * np.outer(np.arange(n1), ls) / (o1 * n1))  # [N1, L]
    v2 = np.exp(2j * np.pi * np.outer(np.arange(n2), m) / (o2 * n2))  # [N2, M]
    w = np.einsum("al,bm->ablm", v1, v2).reshape(n1 * n2, -1) / np.sqrt(n1 * n2)
    w.flags.writeable = False
    return copol_grid(w, n_pol)


@lru_cache(maxsize=16)
def cellscan_grid(n1: int, n2: int, d_h: float = 0.5, d_v: float = 0.5, n_pol: int = 1) -> np.ndarray:
    """[n_pol·N1·N2, N1·N2·(4 if n_pol = 2 else 1)] unit-norm directional beams of an ideal cell-scan search on an
    N1 x N2 array (single-polarized, or dual-polarized with 4 co-phasings per beam).

    Port ``t = i1·N2 + i2`` sits at LCS ``(0, d_h·i1, d_v·i2)`` (wavelengths, boresight +x). Beam ``k·N1 + s``
    points at zenith ``θ_k = (180/N2)·k + 90/N2`` and azimuth ``φ_s = 180·s/N1 − 90`` (deg), with weights
    ``w_t = exp(−j2π r̂(θ_k, φ_s)·d_t)/√T`` (matched to the array response ``exp(+j2π r̂·d)``). With N2 = 4,
    N1 = 8: θ ∈ {22.5, 67.5, 112.5, 157.5}°, φ ∈ {−90, −67.5, …, 67.5}° (32 beams). ``n_pol = 2``: co-phased on
    both polarizations (``copol_grid``).

    PT-BR: [n_pol·N1·N2, N1·N2·(4 se n_pol = 2, senão 1)] feixes direcionais de norma unitária de uma busca ideal de
    varredura de célula num arranjo N1 x N2 (de polarização única, ou dupla com 4 co-fases por feixe).
    A porta ``t = i1·N2 + i2`` fica no LCS em ``(0, d_h·i1, d_v·i2)`` (comprimentos de
    onda, apontamento +x). O feixe ``k·N1 + s`` aponta para o zênite ``θ_k = (180/N2)·k + 90/N2`` e o azimute
    ``φ_s = 180·s/N1 − 90`` (graus), com pesos ``w_t = exp(−j2π r̂(θ_k, φ_s)·d_t)/√T`` (casados com a resposta
    do arranjo ``exp(+j2π r̂·d)``). ``n_pol = 2``: co-fasado nas duas polarizações (``copol_grid``).
    """
    t = np.arange(n1 * n2)
    y, z = d_h * (t // n2), d_v * (t % n2)
    th = np.radians(180.0 / n2 * np.arange(n2) + 90.0 / n2)
    ph = np.radians(180.0 * np.arange(n1) / n1 - 90.0)
    th_b, ph_b = np.repeat(th, n1), np.tile(ph, n2)  # beam k·N1 + s / PT: feixe k·N1 + s
    phase = np.outer(y, np.sin(th_b) * np.sin(ph_b)) + np.outer(z, np.cos(th_b))  # [T, NB]
    w = np.exp(-2j * np.pi * phase) / np.sqrt(t.size)
    w.flags.writeable = False
    return copol_grid(w, n_pol)
