"""Per-cell fixed-size views of a slot (``docs/specs/rl.md`` §1.5).

An RL agent controls one cell (or several). Its observation and action have a fixed size
``U_max`` (UE slots) × ``B`` (RBs) whatever the number of UEs actually served: the UEs of the
cell, ordered by global UE index, fill the first slots; the remaining slots are padding
(``valid = False``). UEs beyond ``U_max`` (``overflow``) are not visible to the agent and receive
the neutral action of the mode (e.g. PF for ``scores``).

PT-BR: Visões de tamanho fixo por célula de um slot (``docs/specs/rl.md`` §1.5).

Um agente de RL controla uma célula (ou várias). Sua observação e ação têm tamanho fixo ``U_max`` (posições de
UE) × ``B`` (RBs), seja qual for o número de UEs realmente servidos: os UEs da célula, ordenados pelo índice
global, preenchem as primeiras posições; as restantes são preenchimento (``valid = False``). UEs além de
``U_max`` (``overflow``) não são visíveis ao agente e recebem a ação neutra do modo (ex.: PF para ``scores``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from vektorran.core.interfaces import SystemInfo

#: Largest spectral efficiency of the NR MCS tables, 948/1024 · 8 = 7.4063 bit/s/Hz
#: (TS 38.214 Table 5.1.3.1-2, MCS 27, 256QAM). Used for physical (scenario-independent)
#: normalization of rates.
#: PT-BR: Maior eficiência espectral das tabelas de MCS do NR, 948/1024 · 8 = 7,4063 bit/s/Hz (TS 38.214 Tabela
#: 5.1.3.1-2, MCS 27, 256QAM). Usada na normalização física (independente do cenário) das taxas.
SE_MAX = 948.0 / 1024.0 * 8.0


@dataclass
class CellView:
    """UE slots of one agent cell for one slot.

    PT-BR: Posições de UE de uma célula agente num slot.
    """

    cell: int
    ues: np.ndarray  # [U_max] int64 global UE index, -1 = padding
    # PT: [U_max] int64 índice global do UE, -1 = preenchimento
    valid: np.ndarray  # [U_max] bool
    overflow: np.ndarray  # [*] int64 global UEs of the cell beyond U_max
    # PT: [*] int64 UEs globais da célula além de U_max

    @property
    def u_max(self) -> int:
        return int(self.ues.shape[0])

    @property
    def safe(self) -> np.ndarray:
        """``ues`` with padding replaced by 0 (for gathers; mask the result with ``valid``).

        PT-BR: ``ues`` com o preenchimento trocado por 0 (para gathers; mascare o resultado com ``valid``).
        """
        return np.where(self.valid, self.ues, 0)

    @property
    def members(self) -> np.ndarray:
        """Visible UEs (global indices).

        PT-BR: UEs visíveis (índices globais).
        """
        return self.ues[self.valid]

    def gather(self, values: np.ndarray, fill: float = 0.0) -> np.ndarray:
        """``values[ues]`` along axis 0 with ``fill`` on padding slots.

        PT-BR: ``values[ues]`` ao longo do eixo 0 com ``fill`` nas posições de preenchimento.
        """
        v = np.asarray(values)
        out = v[self.safe]
        mask = self.valid.reshape((-1,) + (1,) * (out.ndim - 1))
        return np.where(mask, out, fill)


def cell_view(serving_cell: np.ndarray, cell: int, u_max: int) -> CellView:
    """View of ``cell``: its UEs (by global index), padded/truncated to ``u_max``.

    PT-BR: Visão de ``cell``: seus UEs (por índice global), preenchidos/truncados até ``u_max``.
    """
    idx = np.flatnonzero(np.asarray(serving_cell) == cell).astype(np.int64)
    ues = np.full(u_max, -1, dtype=np.int64)
    n = min(idx.size, u_max)
    ues[:n] = idx[:n]
    return CellView(cell=int(cell), ues=ues, valid=ues >= 0, overflow=idx[n:])


def auto_u_max(info: SystemInfo) -> int:
    """Default ``U_max``: twice the mean number of UEs per cell (at least 4).

    PT-BR: ``U_max`` padrão: o dobro do número médio de UEs por célula (no mínimo 4).
    """
    return max(4, math.ceil(2.0 * info.n_ues / max(info.n_cells, 1)))


def bits_max_rb(info: SystemInfo) -> float:
    """Largest number of bits one RB can carry in one slot (all layers): n_RE · SE_max · L_max.

    PT-BR: Maior número de bits que um RB pode levar num slot (todas as camadas): n_RE · SE_max · L_max.
    """
    return float(info.n_re_per_rb * SE_MAX * max(int(info.max_layers), 1))
