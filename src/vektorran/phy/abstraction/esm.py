"""Effective SINR mappings (``docs/specs/link_abstraction.md`` §4).

* EESM: γ_eff = −β·ln((1/N) Σ exp(−γ_i/β))  (Ericsson R1-031303, 2003; Brueninghaus et al.,
  PIMRC 2005), evaluated as a stable log-sum-exp around the per-group minimum.
* MIESM (default): γ_eff = α₂·I_m^{-1}((1/N) Σ I_m(γ_i/α₁)) with the BICM MI of
  :mod:`vektorran.phy.mi` (Brueninghaus et al. 2005; IEEE 802.16m-08/004r5 EMD).
* ``mean`` (linear average) and ``min`` baselines; ``capacity`` = Gaussian-capacity average
  2^{mean log2(1+γ)} − 1 (used when the modulation is unknown).

All functions work on a *gathered* representation — values ``vals`` [N] (linear SINR) with
their group id ``rows`` [N] — so masks of any shape (``[U,B,L]`` allocations, ``[U,S,B]``
sub-bands) are handled by one vectorized code path.

PT-BR: Mapeamentos de SINR efetiva (``docs/specs/link_abstraction.md`` §4).

* EESM: γ_eff = −β·ln((1/N) Σ exp(−γ_i/β)) (Ericsson R1-031303, 2003; Brueninghaus et al., PIMRC 2005),
  avaliado como um log-sum-exp estável em torno do mínimo de cada grupo.
* MIESM (default): γ_eff = α₂·I_m^{-1}((1/N) Σ I_m(γ_i/α₁)) com a MI BICM de :mod:`vektorran.phy.mi`
  (Brueninghaus et al. 2005; IEEE 802.16m-08/004r5 EMD).
* Referências ``mean`` (média linear) e ``min``; ``capacity`` = média de capacidade gaussiana
  2^{mean log2(1+γ)} − 1 (usada quando a modulação é desconhecida).

Todas as funções trabalham sobre uma representação *reunida* — valores ``vals`` [N] (SINR linear) com o id de
grupo ``rows`` [N] — de modo que máscaras de qualquer formato (alocações ``[U,B,L]``, sub-bandas ``[U,S,B]``)
são tratadas por um único caminho vetorizado.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from vektorran.phy._fastnp import uclip
from vektorran.phy.mi import bicm_mi, bicm_mi_inverse_db

__all__ = ["EsmMethod", "esm_masked", "esm_rows", "lin2db_safe", "miesm_rows_multi"]

EsmMethod = Literal["miesm", "eesm", "mean", "min", "capacity"]


def lin2db_safe(x: np.ndarray) -> np.ndarray:
    """10·log10(x) without warnings (0 → −inf, NaN kept).

    PT-BR: 10·log10(x) sem avisos (0 → −inf, NaN mantido).
    """
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10.0 * np.log10(x)


def _group_stats(
    vals: np.ndarray, rows: np.ndarray, n_rows: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(count, non-empty flag, min, max) per group; ``vals`` ≥ 0. Sorted ``rows`` (the usual
    ``np.nonzero`` order) use ``reduceat`` instead of the much slower ``ufunc.at``; both give
    the same (exact) min/max.

    PT-BR: (contagem, flag de não vazio, mínimo, máximo) por grupo; ``vals`` ≥ 0. ``rows`` ordenados (a ordem usual
    de ``np.nonzero``) usam ``reduceat`` em vez do ``ufunc.at``, bem mais lento; ambos dão o mesmo mínimo/máximo
    (exato).
    """
    cnt = np.bincount(rows, minlength=n_rows)
    has = cnt > 0
    mn = np.full(n_rows, np.inf)
    mx = np.zeros(n_rows)
    if rows.size > 1 and bool(np.all(rows[1:] >= rows[:-1])):
        g = np.flatnonzero(has)
        starts = np.r_[0, np.cumsum(cnt[g])[:-1]]
        mn[g] = np.minimum.reduceat(vals, starts)
        mx[g] = np.maximum(np.maximum.reduceat(vals, starts), 0.0)
    else:
        np.minimum.at(mn, rows, vals)
        np.maximum.at(mx, rows, vals)
    return cnt, has, mn, mx


def miesm_rows_multi(
    vals: np.ndarray,
    groupings: list[tuple[np.ndarray, int]],
    qms: np.ndarray,
    *,
    alpha1: float = 1.0,
    alpha2: float = 1.0,
) -> list[np.ndarray]:
    """MIESM of the same values ``vals`` [N] for several groupings ``[(rows [N], n_rows), ...]``
    and several modulation orders ``qms`` [Q] at once: returns one [n_rows, Q] linear array per
    grouping. Equal, element by element, to ``esm_rows(vals, rows, n_rows, "miesm",
    qm_row=np.full(n_rows, q))`` for each ``q`` (the per-value MI and the group min/max are
    computed once instead of once per call).

    PT-BR: MIESM dos mesmos valores ``vals`` [N] para vários agrupamentos ``[(rows [N], n_rows), ...]`` e várias
    ordens de modulação ``qms`` [Q] de uma vez: devolve um array linear [n_rows, Q] por agrupamento. Igual,
    elemento a elemento, a ``esm_rows(vals, rows, n_rows, "miesm", qm_row=np.full(n_rows, q))`` para cada ``q``
    (a MI por valor e o mínimo/máximo por grupo são calculados uma vez em vez de uma vez por chamada).
    """
    vals = np.maximum(np.asarray(vals, dtype=np.float64), 0.0)
    qm_list = [int(q) for q in np.asarray(qms).reshape(-1)]
    sdb = lin2db_safe(vals / alpha1)
    mi = {q: bicm_mi(sdb, q) for q in dict.fromkeys(qm_list)}
    out: list[np.ndarray] = []
    for rows, n_rows in groupings:
        rows = np.asarray(rows, dtype=np.int64)
        res = np.full((n_rows, len(qm_list)), np.nan)
        if rows.size == 0:
            out.append(res)
            continue
        cnt, has, mn, mx = _group_stats(vals, rows, n_rows)
        safe_cnt = np.maximum(cnt, 1)
        done: dict[int, np.ndarray] = {}
        for j, q in enumerate(qm_list):
            if q not in done:
                mean_mi = np.bincount(rows, weights=mi[q], minlength=n_rows) / safe_cnt
                eff = alpha2 * 10.0 ** (bicm_mi_inverse_db(mean_mi[has], q) / 10.0)
                col = np.full(n_rows, np.nan)
                col[has] = uclip(eff, mn[has], mx[has])
                done[q] = col
            res[:, j] = done[q]
        out.append(res)
    return out


def esm_rows(
    vals: np.ndarray,
    rows: np.ndarray,
    n_rows: int,
    method: EsmMethod,
    *,
    qm_row: np.ndarray | None = None,
    beta_row: np.ndarray | None = None,
    alpha1: float = 1.0,
    alpha2: float = 1.0,
) -> np.ndarray:
    """Effective SINR (linear) per group: ``vals`` [N] linear SINRs ≥ 0, ``rows`` [N] group
    ids in ``[0, n_rows)``. Returns [n_rows]; NaN for empty groups. The result is clipped to
    [min, max] of the group (guards numerical saturation of the MI tables).

    PT-BR: SINR efetiva (linear) por grupo: ``vals`` [N] SINRs lineares ≥ 0, ``rows`` [N] ids de grupo em
    ``[0, n_rows)``. Devolve [n_rows]; NaN para grupos vazios. O resultado é cortado em [min, max] do grupo
    (protege contra saturação numérica das tabelas de MI).
    """
    vals = np.maximum(np.asarray(vals, dtype=np.float64), 0.0)
    rows = np.asarray(rows, dtype=np.int64)
    out = np.full(n_rows, np.nan)
    if rows.size == 0:
        return out
    cnt, has, mn, mx = _group_stats(vals, rows, n_rows)
    safe_cnt = np.maximum(cnt, 1)

    if method == "mean":
        eff = np.bincount(rows, weights=vals, minlength=n_rows) / safe_cnt
    elif method == "min":
        eff = mn.copy()
    elif method == "capacity":
        c = np.bincount(rows, weights=np.log2(1.0 + vals), minlength=n_rows) / safe_cnt
        eff = np.exp2(c) - 1.0
    elif method == "eesm":
        if beta_row is None:
            raise ValueError("EESM needs beta_row")
        beta = np.asarray(beta_row, dtype=np.float64)
        b = beta[rows]
        x = vals / b
        xmin = np.where(has, mn / beta, 0.0)
        t = np.exp(-(x - xmin[rows]))
        mean_t = np.bincount(rows, weights=t, minlength=n_rows) / safe_cnt
        with np.errstate(divide="ignore"):
            eff = beta * (xmin - np.log(np.where(has, mean_t, 1.0)))
    elif method == "miesm":
        if qm_row is None:
            raise ValueError("MIESM needs qm_row")
        qm_row = np.asarray(qm_row)
        q = qm_row[rows]
        mi = np.empty(vals.shape)
        sdb = lin2db_safe(vals / alpha1)
        for qv in np.unique(q):
            sel = q == qv
            mi[sel] = bicm_mi(sdb[sel], int(qv))
        mean_mi = np.bincount(rows, weights=mi, minlength=n_rows) / safe_cnt
        eff = np.zeros(n_rows)
        for qv in np.unique(qm_row[has]):
            sel = has & (qm_row == qv)
            eff[sel] = alpha2 * 10.0 ** (bicm_mi_inverse_db(mean_mi[sel], int(qv)) / 10.0)
    else:
        raise ValueError(f"unknown ESM method {method!r}")
    out[has] = uclip(eff[has], mn[has], mx[has])
    return out


def esm_masked(
    sinr_lin: np.ndarray,
    mask: np.ndarray,
    method: EsmMethod,
    *,
    qm_row: np.ndarray | None = None,
    beta_row: np.ndarray | None = None,
    alpha1: float = 1.0,
    alpha2: float = 1.0,
) -> np.ndarray:
    """ESM over the masked entries of ``sinr_lin`` (broadcastable to ``mask`` [R, ...]); one
    group per leading index. Returns linear [R] (NaN where nothing is masked).

    PT-BR: ESM sobre as entradas mascaradas de ``sinr_lin`` (difundível para ``mask`` [R, ...]); um grupo por índice
    inicial. Devolve linear [R] (NaN onde nada está mascarado).
    """
    mask = np.asarray(mask, dtype=bool)
    n = mask.shape[0]
    m2 = mask.reshape(n, -1)
    rows, cols = np.nonzero(m2)
    s2 = np.broadcast_to(np.asarray(sinr_lin, dtype=np.float64), mask.shape).reshape(n, -1)
    return esm_rows(s2[rows, cols], rows, n, method, qm_row=qm_row, beta_row=beta_row, alpha1=alpha1, alpha2=alpha2)
