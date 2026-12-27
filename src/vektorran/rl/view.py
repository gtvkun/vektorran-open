"""Per-cell fixed-size views of a slot (``docs/specs/rl.md`` §1.5).

An RL agent controls one cell (or several). Its observation and action have a fixed size
``U_max`` (UE slots) × ``B`` (RBs) whatever the number of UEs actually served. Slot assignment
(``ue_slots`` of the environment):

* ``"sorted"`` (default): the UEs of the cell, ordered by global UE index, fill the first slots;
  the remaining slots are padding (``valid = False``). When a UE enters or leaves the cell, the
  UEs of larger index shift by one slot.
* ``"persistent"`` (:func:`cell_view` with ``prev``): a UE keeps its slot while it stays in the
  cell; a freed slot becomes padding and is reused by the next UE that enters (lowest free slot,
  newcomers by global index). Valid slots are then not necessarily a prefix.

UEs beyond ``U_max`` (``overflow``) are not visible to the agent and receive the neutral action
of the mode (e.g. PF for ``scores``). :func:`hold_view` freezes the slot→UE mapping of a decision
while the action is held over ``decision_period`` slots (``rl.md`` §2.1).

PT-BR: Visões de tamanho fixo por célula de um slot (``docs/specs/rl.md`` §1.5).

Um agente de RL controla uma célula (ou várias). Sua observação e ação têm tamanho fixo ``U_max`` (posições de
UE) × ``B`` (RBs), seja qual for o número de UEs realmente servidos. Atribuição de posições (``ue_slots`` do
ambiente):

* ``"sorted"`` (padrão): os UEs da célula, ordenados pelo índice global, preenchem as primeiras posições; as
  restantes são preenchimento (``valid = False``). Quando um UE entra ou sai da célula, os UEs de índice maior
  andam uma posição.
* ``"persistent"`` (:func:`cell_view` com ``prev``): um UE mantém sua posição enquanto estiver na célula; uma
  posição liberada se torna preenchimento e é reaproveitada pelo próximo UE que entrar (menor posição livre, novos UEs
  pelo índice global). As posições válidas então não são necessariamente um prefixo.

UEs além de ``U_max`` (``overflow``) não são visíveis ao agente e recebem a ação neutra do modo (ex.: PF para
``scores``). :func:`hold_view` congela o mapeamento posição→UE de uma decisão enquanto a ação é mantida por
``decision_period`` slots (``rl.md`` §2.1).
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


def cell_view(serving_cell: np.ndarray, cell: int, u_max: int, prev: CellView | None = None) -> CellView:
    """View of ``cell``: its UEs, padded/truncated to ``u_max``.

    Without ``prev`` the UEs fill the first slots by global index (``"sorted"``). With ``prev``
    (the view of the same cell at the previous decision, ``"persistent"``) every UE of ``prev``
    still in the cell keeps its slot; the other UEs of the cell (newcomers and former overflow,
    by global index) fill the free slots from the lowest one; the rest is ``overflow``.

    PT-BR: Visão de ``cell``: seus UEs, preenchidos/truncados até ``u_max``. Sem ``prev`` os UEs preenchem as
    primeiras posições pelo índice global (``"sorted"``). Com ``prev`` (a visão da mesma célula na decisão
    anterior, ``"persistent"``) todo UE de ``prev`` ainda na célula mantém a posição; os demais UEs da célula
    (novos e antigos excedentes, pelo índice global) ocupam as posições livres a partir da menor; o resto é
    ``overflow``.
    """
    idx = np.flatnonzero(np.asarray(serving_cell) == cell).astype(np.int64)
    ues = np.full(u_max, -1, dtype=np.int64)
    if prev is None or prev.u_max != u_max or prev.cell != int(cell):
        n = min(idx.size, u_max)
        ues[:n] = idx[:n]
        return CellView(cell=int(cell), ues=ues, valid=ues >= 0, overflow=idx[n:])
    keep = prev.valid & np.isin(prev.ues, idx)
    ues[keep] = prev.ues[keep]
    new = idx[~np.isin(idx, prev.ues[keep])]  # sorted by global index / PT: ordenados pelo índice global
    free = np.flatnonzero(~keep)
    n = min(free.size, new.size)
    ues[free[:n]] = new[:n]
    return CellView(cell=int(cell), ues=ues, valid=ues >= 0, overflow=new[n:])


def hold_view(view: CellView, serving_cell: np.ndarray) -> CellView:
    """``view`` (taken when the action was chosen) re-checked against the current association.

    Used while an action is held over ``decision_period`` slots: action row ``i`` keeps meaning
    the UE ``view.ues[i]`` (identity, not position). A UE that left the cell becomes padding (its
    action row is ignored); a UE that entered the cell after the decision goes to ``overflow``
    (neutral action, like any UE beyond ``U_max``) until the next decision gives it a slot.

    PT-BR: ``view`` (tomada quando a ação foi escolhida) reconferida com a associação atual. Usada enquanto uma ação é
    mantida por ``decision_period`` slots: a linha ``i`` da ação continua significando o UE ``view.ues[i]``
    (identidade, não posição). Um UE que saiu da célula se torna preenchimento (sua linha da ação é ignorada); um UE que
    entrou na célula depois da decisão vai para ``overflow`` (ação neutra, como qualquer UE além de ``U_max``) até a
    próxima decisão lhe dar uma posição.
    """
    serv = np.asarray(serving_cell)
    stay = view.valid & (serv[view.safe] == view.cell)
    ues = np.where(stay, view.ues, -1).astype(np.int64)
    idx = np.flatnonzero(serv == view.cell).astype(np.int64)
    return CellView(cell=view.cell, ues=ues, valid=stay, overflow=idx[~np.isin(idx, ues[stay])])


def ordered_ues(view: CellView, serving_cell: np.ndarray) -> np.ndarray:
    """Every UE of the view's cell: the visible ones in slot order, then the others by global index.

    Row ``k < n_valid`` of a per-UE action restricted to ``view.valid`` refers to
    ``ordered_ues(...)[k]``; the remaining UEs (overflow) get the neutral treatment.

    PT-BR: Todo UE da célula da visão: os visíveis na ordem das posições, depois os demais pelo índice global. A
    linha ``k < n_valid`` de uma ação por UE restrita a ``view.valid`` refere-se a ``ordered_ues(...)[k]``; os
    UEs restantes (excedentes) recebem o tratamento neutro.
    """
    vis = view.members
    idx = np.flatnonzero(np.asarray(serving_cell) == view.cell).astype(np.int64)
    return np.concatenate([vis, idx[~np.isin(idx, vis)]]).astype(np.int64)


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
