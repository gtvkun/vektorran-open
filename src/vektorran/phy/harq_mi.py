"""Mutual-information helpers for HARQ incremental-redundancy abstraction.

Thin vectorized layer over :mod:`vektorran.phy.mi` (the single BICM-MI implementation of the
simulator) and :mod:`vektorran.phy.tables` (the MCS tables of TS 38.214 §5.1.3.1):

* :func:`bitwise_mi` — per-bit BICM MI ``I_Qm(γ)`` ∈ [0, 1] for an array of modulation
  orders (Qm ∈ {2, 4, 6, 8, 10}); Qm = 0 denotes a Gaussian-input (capacity) link,
  ``I(γ) = log2(1 + γ)`` bits per RE and layer (Shannon link adaptation, no MCS).
* :func:`bitwise_mi_inverse_db` — its inverse.
* :func:`qm_of_mcs` — modulation order of an MCS index (reserved indices keep the Qm used for
  retransmissions; ``-1`` → 0).

References: G. Caire, G. Taricco, E. Biglieri, "Bit-interleaved coded modulation", IEEE Trans.
Inf. Theory 44(3), 1998; K. Brueninghaus et al., IEEE PIMRC 2005 (MIESM); 3GPP TS 38.214 §5.1.3.1.

PT-BR: Utilitários de informação mútua para a abstração de redundância incremental do HARQ.

Camada vetorizada fina sobre :mod:`vektorran.phy.mi` (a única implementação de MI BICM do simulador) e
:mod:`vektorran.phy.tables` (as tabelas MCS da TS 38.214 §5.1.3.1):

* :func:`bitwise_mi` — MI BICM por bit ``I_Qm(γ)`` ∈ [0, 1] para um array de ordens de modulação
  (Qm ∈ {2, 4, 6, 8, 10}); Qm = 0 denota um enlace com entrada gaussiana (capacidade), ``I(γ) = log2(1 + γ)``
  bits por RE e camada (adaptação de enlace Shannon, sem MCS).
* :func:`bitwise_mi_inverse_db` — sua inversa.
* :func:`qm_of_mcs` — ordem de modulação de um índice MCS (índices reservados mantêm o Qm usado nas
  retransmissões; ``-1`` → 0).

Referências: G. Caire, G. Taricco, E. Biglieri, "Bit-interleaved coded modulation", IEEE Trans. Inf. Theory
44(3), 1998; K. Brueninghaus et al., IEEE PIMRC 2005 (MIESM); 3GPP TS 38.214 §5.1.3.1.
"""

from __future__ import annotations

import numpy as np

from vektorran.phy.mi import bicm_mi, bicm_mi_inverse_db
from vektorran.phy.tables import MCS_TABLES

#: MCS table names used by the HARQ component → TS 38.214 table number.
# PT: Nomes das tabelas MCS usados pelo componente HARQ → número da tabela na TS 38.214.
MCS_TABLE_IDS: dict[str, int] = {"qam64": 1, "qam256": 2, "qam64_lowse": 3}

#: Qm per MCS index (reserved rows included) for each named table.
# PT: Qm por índice MCS (linhas reservadas incluídas) para cada tabela nomeada.
MCS_QM_TABLES: dict[str, np.ndarray] = {name: MCS_TABLES[t][:, 0].astype(np.int8) for name, t in MCS_TABLE_IDS.items()}


def qm_of_mcs(mcs: np.ndarray, table: str = "qam64") -> np.ndarray:
    """Modulation order per MCS index; ``-1`` (no MCS, e.g. Shannon LA) → 0 (Gaussian input).

    PT-BR: Ordem de modulação por índice MCS; ``-1`` (sem MCS, p.ex. LA Shannon) → 0 (entrada gaussiana).
    """
    m = np.asarray(mcs, dtype=np.int64)
    if table == "gaussian":
        return np.zeros(m.shape, dtype=np.int8)
    q = MCS_QM_TABLES[table]
    ok = (m >= 0) & (m < q.size)
    return np.where(ok, q[np.clip(m, 0, q.size - 1)], 0).astype(np.int8)


def bitwise_mi(sinr_db: np.ndarray, qm: np.ndarray | int) -> np.ndarray:
    """Per-bit MI ``I_Qm(γ)``; Qm = 0 → Gaussian ``log2(1+γ)`` (bits/RE).

    PT-BR: MI por bit ``I_Qm(γ)``; Qm = 0 → gaussiana ``log2(1+γ)`` (bits/RE).
    """
    s = np.asarray(sinr_db, dtype=float)
    q = np.broadcast_to(np.asarray(qm, dtype=np.int64), s.shape)
    out = np.empty(s.shape)
    for qv in np.unique(q):
        sel = q == qv
        if qv == 0:
            out[sel] = np.log2(1.0 + 10.0 ** (s[sel] / 10.0))
        else:
            out[sel] = bicm_mi(s[sel], int(qv))
    return out


def bitwise_mi_inverse_db(mi: np.ndarray, qm: np.ndarray | int) -> np.ndarray:
    """Inverse of :func:`bitwise_mi`: SINR (dB) with per-bit MI ``mi``.

    PT-BR: Inversa de :func:`bitwise_mi`: SINR (dB) com MI por bit ``mi``.
    """
    v = np.asarray(mi, dtype=float)
    q = np.broadcast_to(np.asarray(qm, dtype=np.int64), v.shape)
    out = np.empty(v.shape)
    for qv in np.unique(q):
        sel = q == qv
        if qv == 0:
            out[sel] = 10.0 * np.log10(np.maximum(np.exp2(np.maximum(v[sel], 0.0)) - 1.0, 1e-30))
        else:
            out[sel] = bicm_mi_inverse_db(v[sel], int(qv))
    return out
