"""Kind ``beam_scheduler``: the analog beams every cell points in a slot (``docs/specs/beam_management.md`` §6).

With analog beamforming a panel forms one beam per RF chain and slot, so a cell can only serve the UEs whose
serving beam it points in that slot. ``select(slot, view, rng)`` returns ``[C, K]`` beam indices (``K`` = RF
chains, ``-1`` = unused chain); the engine then lets the ordinary scheduler (``mac.scheduler``) allocate the RBs
among the UEs of the active beams.

* ``round_robin`` — cycles over the beams that have UEs with data (or a pending retransmission);
* ``max_weight`` — the ``K`` beams with the largest aggregate weight (number of UEs, PF ``Σ 1/R̄`` or queue);
* ``external`` — beams commanded from outside (``set_beams``; a DRL agent through the RL action ``beam_select``),
  applied at the next slot; cells without a command fall back to ``round_robin``.

PT-BR: Kind ``beam_scheduler``: os feixes analógicos que toda célula aponta num slot
(``docs/specs/beam_management.md`` §6).

Com conformação de feixe analógica um painel forma um feixe por cadeia de RF e por slot, então uma célula pode apenas
atender os UEs cujo feixe servidor ela aponta naquele slot. ``select(slot, view, rng)`` retorna ``[C, K]`` índices de
feixe (``K`` = cadeias de RF, ``-1`` = cadeia sem uso); o motor então deixa o escalonador comum (``mac.scheduler``)
alocar os RBs entre os UEs dos feixes ativos.

* ``round_robin`` — percorre ciclicamente os feixes que têm UEs com dados (ou uma retransmissão pendente);
* ``max_weight`` — os ``K`` feixes com o maior peso agregado (número de UEs, PF ``Σ 1/R̄`` ou fila);
* ``external`` — feixes comandados de fora (``set_beams``; um agente de DRL pela ação de RL ``beam_select``),
  aplicados no próximo slot; células sem comando recaem no ``round_robin``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import SystemInfo
from vektorran.core.registry import register

Array = np.ndarray

_REF_213 = "3GPP TS 38.213 V17 §4.1 (SS/PBCH block candidates, analog beam sweeping)"
_REF_BM = (
    "M. Giordani, M. Polese, A. Roy, D. Castor, M. Zorzi, 'A tutorial on beam management for 3GPP NR at mmWave "
    "frequencies', IEEE Commun. Surveys Tuts. 21(1), 2019"
)


@dataclass
class BeamView:
    """What a ``beam_scheduler`` sees at the start of a slot (``beam_management.md`` §6).

    ``serving_cell`` [U]; ``serving_beam`` [U] the beam the gNB uses for each UE (``-1`` = not schedulable, e.g.
    during beam failure recovery); ``demand`` [U] the UE has data or a pending retransmission; ``retx`` [U] a
    retransmission is pending; ``buffer_bits`` [U] (``inf`` = full buffer); ``avg_tput_bps`` [U] the scheduler's
    EWMA throughput.

    PT-BR: O que um ``beam_scheduler`` vê no início de um slot (``beam_management.md`` §6). ``serving_cell`` [U];
    ``serving_beam`` [U] o feixe que o gNB usa para cada UE (``-1`` = não escalonável, p.ex. durante a recuperação de
    falha de feixe); ``demand`` [U] o UE tem dados ou uma retransmissão pendente; ``retx`` [U] há uma retransmissão
    pendente; ``buffer_bits`` [U] (``inf`` = buffer cheio); ``avg_tput_bps`` [U] a vazão EWMA do escalonador.
    """

    slot: int
    n_cells: int
    n_beams: int
    n_rf: int
    serving_cell: Array
    serving_beam: Array
    demand: Array
    retx: Array
    buffer_bits: Array
    avg_tput_bps: Array

    @property
    def n_ues(self) -> int:
        return int(self.serving_cell.shape[0])

    def beam_weight(self, per_ue: Array, only: Array | None = None) -> Array:
        """[C, NB] sum of ``per_ue`` [U] over the schedulable UEs with demand of each (cell, beam) (``only`` [U]
        restricts the UEs further).

        PT-BR: [C, NB] soma de ``per_ue`` [U] sobre os UEs escalonáveis com demanda de cada (célula, feixe) (``only``
        [U] restringe ainda mais os UEs).
        """
        ok = self.demand & (self.serving_beam >= 0) & (self.serving_cell >= 0)
        if only is not None:
            ok = ok & only
        w = np.zeros((self.n_cells, self.n_beams))
        np.add.at(w, (self.serving_cell[ok], self.serving_beam[ok]), np.asarray(per_ue, dtype=float)[ok])
        return w


def synthetic_view(
    n_cells: int = 3, n_ues: int = 12, n_beams: int = 8, n_rf: int = 1, seed: int = 0, slot: int = 0
) -> BeamView:
    """A random :class:`BeamView` for contract tests (some UEs idle, some in recovery).

    PT-BR: Uma :class:`BeamView` aleatória para testes de contrato (alguns UEs ociosos, alguns em recuperação).
    """
    rng = np.random.default_rng(seed)
    beam = rng.integers(0, n_beams, n_ues)
    beam[rng.random(n_ues) < 0.1] = -1
    buf = np.where(rng.random(n_ues) < 0.7, rng.uniform(1e3, 1e5, n_ues), 0.0)
    retx = rng.random(n_ues) < 0.1
    return BeamView(
        slot=slot,
        n_cells=n_cells,
        n_beams=n_beams,
        n_rf=n_rf,
        serving_cell=np.arange(n_ues) % n_cells,
        serving_beam=beam,
        demand=(buf > 0) | retx,
        retx=retx,
        buffer_bits=buf,
        avg_tput_bps=rng.uniform(1e5, 1e7, n_ues),
    )


class BeamSchedulerBase(Component):
    """Common base: ``Params.retx_first`` and the helper :meth:`take` (``K`` distinct beams of a ranking).

    PT-BR: Base comum: ``Params.retx_first`` e o auxiliar :meth:`take` (``K`` feixes distintos de uma ordenação).
    """

    # False for greedy policies: the ``beam_scheduler_no_starvation`` contract does not apply
    # PT: False para políticas gulosas: o contrato ``beam_scheduler_no_starvation`` não se aplica
    starvation_free: bool = True

    class Params(ParamsModel):
        retx_first: bool = Field(
            True,
            description="Beams with a pending retransmission are pointed first.",
            json_schema_extra={"description_pt": "Feixes com retransmissão pendente são apontados primeiro."},
        )

    params: Params

    def select(self, slot: int, view: BeamView, rng: np.random.Generator) -> Array:
        raise NotImplementedError

    @staticmethod
    def take(order: Array, ok: Array, k: int, first: Array | None = None) -> Array:
        """[k] the first ``k`` beams of ``order`` with ``ok`` (those with ``first`` before the others), ``-1``
        padded.

        PT-BR: [k] os primeiros ``k`` feixes de ``order`` com ``ok`` (os com ``first`` antes dos demais), completados
        com ``-1``.
        """
        cand = order[ok[order]]
        if first is not None and cand.size:
            f = first[cand]
            cand = np.concatenate([cand[f], cand[~f]])
        out = np.full(k, -1, dtype=np.int64)
        out[: min(k, cand.size)] = cand[:k]
        return out


@register(
    "beam_scheduler",
    "round_robin",
    summary="Cycle over the beams of each cell that have UEs with data (K beams per slot, K = RF chains).",
    summary_pt=(
        "Percorre ciclicamente os feixes de cada célula que têm UEs com dados (K feixes por slot, K = cadeias de RF)."
    ),
    references=["docs/specs/beam_management.md §6", _REF_213, _REF_BM],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"retx_first": False}],
)
class RoundRobinBeams(BeamSchedulerBase):
    """Round robin over the beams with demand (``beam_management.md`` §6).

    PT-BR: Round robin sobre os feixes com demanda (``beam_management.md`` §6).
    """

    class Params(BeamSchedulerBase.Params):
        pass

    params: Params

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        self._ptr: Array | None = None

    def select(self, slot: int, view: BeamView, rng: np.random.Generator) -> Array:
        if self._ptr is None or self._ptr.shape != (view.n_cells,):
            self._ptr = np.zeros(view.n_cells, dtype=np.int64)
        has = view.beam_weight(np.ones(view.n_ues)) > 0
        rx = view.beam_weight(np.ones(view.n_ues), view.retx) > 0 if self.params.retx_first else None
        # vectorized over the cells: rank the beams with demand by (retransmission first, round-robin position)
        # PT: vetorizado nas células: ordena os feixes com demanda por (retransmissão primeiro, posição round-robin)
        nb = view.n_beams
        pos = np.arange(nb)
        order = (pos[None, :] + self._ptr[:, None]) % nb  # [C,NB] / PT: [C,NB]
        ok = np.take_along_axis(has, order, 1)
        late = np.zeros_like(ok) if rx is None else ~np.take_along_axis(rx, order, 1)
        key = np.where(ok, late * nb + pos[None, :], 2 * nb)
        idx = np.argsort(key, axis=1, kind="stable")[:, : view.n_rf]
        sel = np.take_along_axis(key, idx, 1) < 2 * nb
        out = np.where(sel, np.take_along_axis(order, idx, 1), -1).astype(np.int64)
        # the pointer moves past the last beam of the plain round-robin order that was served
        # PT: o ponteiro avança além do último feixe da ordem round-robin simples que foi servido
        last = np.where(sel, idx, -1).max(axis=1)
        upd = last >= 0
        self._ptr[upd] = (self._ptr[upd] + last[upd] + 1) % nb
        return out


@register(
    "beam_scheduler",
    "max_weight",
    summary="The K beams of each cell with the largest aggregate weight (UE count, PF sum 1/avg rate, or queue).",
    summary_pt=(
        "Os K feixes de cada célula com maior peso agregado (número de UEs, soma PF de 1/taxa média, ou fila)."
    ),
    references=["docs/specs/beam_management.md §6", _REF_BM],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"metric": "pf"}, {"metric": "queue", "retx_first": False}],
)
class MaxWeightBeams(BeamSchedulerBase):
    """Greedy beam selection by aggregate weight (``beam_management.md`` §6); ties → lower beam index.

    PT-BR: Seleção gulosa de feixes por peso agregado (``beam_management.md`` §6); empates → menor índice de feixe.
    """

    starvation_free = False  # greedy: may starve beams / PT: guloso: pode deixar feixes sem serviço

    class Params(BeamSchedulerBase.Params):
        metric: Literal["count", "pf", "queue"] = Field(
            "pf",
            description="Per-UE weight: 1 (count), 1/avg_tput (pf) or min(buffer, 1e12) bits (queue).",
            json_schema_extra={
                "description_pt": "Peso por UE: 1 (count), 1/avg_tput (pf) ou min(buffer, 1e12) bits (queue)."
            },
        )

    params: Params

    def select(self, slot: int, view: BeamView, rng: np.random.Generator) -> Array:
        m = self.params.metric
        if m == "count":
            per = np.ones(view.n_ues)
        elif m == "pf":
            per = 1.0 / np.maximum(np.asarray(view.avg_tput_bps, dtype=float), 1e-9)
        else:
            per = np.minimum(np.asarray(view.buffer_bits, dtype=float), 1e12)
            per = np.where(view.retx, np.maximum(per, 1.0), per)
        w = view.beam_weight(per)
        has = view.beam_weight(np.ones(view.n_ues)) > 0
        rx = view.beam_weight(np.ones(view.n_ues), view.retx) > 0 if self.params.retx_first else None
        out = np.full((view.n_cells, view.n_rf), -1, dtype=np.int64)
        for c in range(view.n_cells):
            if not has[c].any():
                continue
            order = np.argsort(-w[c], kind="stable")
            out[c] = self.take(order, has[c], view.n_rf, None if rx is None else rx[c])
        return out


@register(
    "beam_scheduler",
    "external",
    summary="Beams commanded from outside (set_beams, RL action beam_select), applied at the next slot.",
    summary_pt=("Feixes comandados externamente (set_beams, ação RL beam_select), aplicados no próximo slot."),
    description=(
        "Cells without a command (or after clear()) use round robin over the beams with demand; chains a command "
        "leaves at -1 are filled by that round robin. A command is kept until replaced; invalid commands (cell, "
        "non-integer, duplicate or out-of-range beams) raise ValueError."
    ),
    references=["docs/specs/beam_management.md §6, §8", _REF_BM],
    status="tested",
    author="VektorRAN contributors",
)
class ExternalBeams(RoundRobinBeams):
    """Externally commanded beams with a round-robin fallback (``beam_management.md`` §8).

    PT-BR: Feixes comandados de fora com recaída em round robin (``beam_management.md`` §8).
    """

    class Params(RoundRobinBeams.Params):
        pass

    params: Params

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        self._cmd: dict[int, Array] = {}
        self._n_cells = int(info.n_cells)

    def set_beams(self, cell: int, beams: Array | list[int]) -> None:
        """Command the beams of ``cell`` from the next slot on (``-1`` = chain left to the round-robin fallback).
        Raises ``ValueError`` for a cell outside ``[0, n_cells)``, non-integer values, values below ``-1`` or the
        same beam twice; beams ``≥ n_beams`` are rejected at the next :meth:`select`.

        PT-BR: Comanda os feixes da ``cell`` a partir do próximo slot (``-1`` = cadeia deixada ao round robin de
        reserva). Levanta ``ValueError`` para uma célula fora de ``[0, n_cells)``, valores não inteiros, valores
        abaixo de ``-1`` ou o mesmo feixe duas vezes; feixes ``≥ n_beams`` são rejeitados no próximo :meth:`select`.
        """
        c = int(cell)
        if not 0 <= c < self._n_cells:
            raise ValueError(f"beam_scheduler/external: cell {c} outside [0, {self._n_cells})")
        raw = np.asarray(beams).reshape(-1)
        if raw.dtype.kind == "f" and not np.all(np.isfinite(raw) & (raw == np.round(raw))):
            raise ValueError("beam_scheduler/external: beam indices must be integers")
        b = raw.astype(np.int64)
        if np.any(b < -1):
            raise ValueError("beam_scheduler/external: beam indices must be >= -1 (-1 = fallback)")
        on = b[b >= 0]
        if np.unique(on).size != on.size:
            raise ValueError(f"beam_scheduler/external: cell {c} commands the same beam twice")
        self._cmd[c] = b.copy()

    def clear(self, cell: int | None = None) -> None:
        """Drop the command of ``cell`` (``None`` = every cell).

        PT-BR: Descarta o comando da ``cell`` (``None`` = toda célula).
        """
        if cell is None:
            self._cmd.clear()
        else:
            self._cmd.pop(int(cell), None)

    def select(self, slot: int, view: BeamView, rng: np.random.Generator) -> Array:
        out = super().select(slot, view, rng)
        for c, cmd in self._cmd.items():
            if np.any(cmd >= view.n_beams):
                raise ValueError(f"beam_scheduler/external: cell {c} commands a beam >= n_beams = {view.n_beams}")
            ok = cmd[cmd >= 0][: view.n_rf]
            fill = out[c][(out[c] >= 0) & ~np.isin(out[c], ok)]
            row = np.full(view.n_rf, -1, dtype=np.int64)
            both = np.concatenate([ok, fill])[: view.n_rf]
            row[: both.size] = both
            out[c] = row
        return out
