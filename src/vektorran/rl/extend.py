"""Base classes for your own observation, reward and action (developer API).

Subclass one of these, decorate it with :func:`vektorran.core.registry.register` (kinds
``observation``, ``reward``, ``action``), list the file under ``plugins:`` in a scenario, and
select it by name in the ``rl:`` section, like any built-in component::

    # my_obs.py
    from vektorran.core.registry import register
    from vektorran.rl.extend import PerUeObservation

    @register("observation", "my_obs", summary="CQI and a starvation counter.", status="experimental")
    class MyObs(PerUeObservation):
        FEATURES = ("starved",)
        def ue_features(self, ctx, last_report, view):
            ...                       # [U_max, 1], values in [0, 1]

    # env.yaml
    extends: bench_fullbuffer_7_v2
    plugins: [my_obs.py]
    rl:
      observation: {name: my_obs, params: {base_columns: [valid, cqi_wb, pf_rel]}}

* :class:`PerUeObservation` — per-UE feature matrix ``[U_max, F]``: you compute the rows of the
  visible UEs; padding, clipping to [0, 1], NaN handling, optional built-in columns and
  flattening are done for you.
* :class:`CellRewardTerm` — one scalar per agent cell and slot from a :class:`CellSlot` (the
  cell's UEs, bits served, throughput averages before/after, slot capacity, HOL delays).
* :class:`PfModulationAction` — a continuous action ``a ∈ [-1, 1]^U_max`` that modulates the PF
  metric; you write ``modulate(a, pf, ctx, view)``. The action ``a = 0`` must give PF back (the
  contract test :func:`vektorran.testing.rl.check_neutral_is_pf` checks it).

The contract tests of :mod:`vektorran.testing` (``assert_contracts``) and
:mod:`vektorran.testing.rl` apply to these classes unchanged.

PT-BR: Classes base para a sua própria observação, recompensa e ação (API de desenvolvimento).

Derive uma delas, decore-a com :func:`vektorran.core.registry.register` (kinds
``observation``, ``reward``, ``action``), liste o arquivo em ``plugins:`` num cenário e
selecione-a pelo nome na seção ``rl:``, como qualquer componente embutido (exemplo acima).

* :class:`PerUeObservation` — matriz de atributos por UE ``[U_max, F]``: o usuário calcula as linhas
  dos UEs visíveis; preenchimento, recorte para [0, 1], tratamento de NaN, colunas embutidas
  opcionais e achatamento ficam por conta da base.
* :class:`CellRewardTerm` — um escalar por célula agente e slot a partir de um :class:`CellSlot`
  (UEs da célula, bits servidos, médias de vazão antes/depois, capacidade do slot, atrasos HOL).
* :class:`PfModulationAction` — ação contínua ``a ∈ [-1, 1]^U_max`` que modula a métrica PF;
  o usuário escreve ``modulate(a, pf, ctx, view)``. A ação ``a = 0`` deve retornar o PF (o teste de
  contrato :func:`vektorran.testing.rl.check_neutral_is_pf` confere).

Os testes de contrato de :mod:`vektorran.testing` (``assert_contracts``) e
:mod:`vektorran.testing.rl` valem para estas classes sem mudanças.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from pydantic import Field

from vektorran.core.interfaces import SlotContext, SlotReport, SystemInfo
from vektorran.rl.actions import ActionBase, pf_rows
from vektorran.rl.base import RlComponent, gym_spaces
from vektorran.rl.materialize import Decision
from vektorran.rl.observations import REL_FEATURES, UE_FEATURES, relative_feature_matrix, ue_feature_matrix
from vektorran.rl.rewards import RewardTerm, StepData
from vektorran.rl.view import CellView, bits_max_rb

__all__ = ["CellRewardTerm", "CellSlot", "PerUeObservation", "PfModulationAction"]


# ============================================================================ observation / observação
class PerUeObservation(RlComponent):
    """Per-UE observation ``[U_max, F]`` (or flattened ``[U_max·F]``) in [0, 1].

    Subclass and set :attr:`FEATURES` (names of your columns) and implement
    :meth:`ue_features`. ``params.base_columns`` prepends built-in ``ue_features`` columns
    (any of :data:`~vektorran.rl.observations.UE_FEATURES` and
    :data:`~vektorran.rl.observations.REL_FEATURES`). Padding rows are zero; NaN becomes 0 and
    values are clipped to [0, 1] (``params.clip``), so the observation is always inside its space.

    The component is reset at every episode (``reset(info)``), so instance attributes can keep
    per-episode state (counters, previous values); ``last_report`` is the report of the previous
    slot (``None`` right after the reset).

    PT-BR: Observação por UE ``[U_max, F]`` (ou achatada ``[U_max·F]``) em [0, 1].

    Derive e defina :attr:`FEATURES` (nomes das suas colunas) e implemente :meth:`ue_features`.
    ``params.base_columns`` antepõe colunas embutidas de ``ue_features``. Linhas de
    preenchimento são zero; NaN se torna 0 e os valores são recortados para [0, 1] (``params.clip``),
    então a observação está sempre dentro do seu espaço.

    O componente é reiniciado a cada episódio (``reset(info)``), então atributos de instância
    podem guardar estado por episódio; ``last_report`` é o relatório do slot anterior (``None``
    logo após o reset).
    """

    #: Names of the columns returned by :meth:`ue_features`.
    #: PT-BR: Nomes das colunas devolvidas por :meth:`ue_features`.
    FEATURES: ClassVar[tuple[str, ...]] = ()

    class Params(RlComponent.Params):
        flatten: bool = Field(True, description="Return a 1-D vector [U_max·F] (MLP policies).")
        base_columns: list[str] = Field(
            default_factory=list, description="Built-in ue_features / relative columns prepended to yours."
        )
        clip: bool = Field(True, description="Clip to [0, 1] (False: your values must already be in range).")
        csi_age_ref_slots: float = Field(10.0, gt=0, description="CSI age normalization of the built-in columns.")

    params: Params

    @property
    def features(self) -> tuple[str, ...]:
        """All column names (built-in first, then :attr:`FEATURES`).

        PT-BR: Todos os nomes de coluna (embutidas primeiro, depois :attr:`FEATURES`).
        """
        return tuple(self.params.base_columns) + tuple(self.FEATURES)

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        known = UE_FEATURES + REL_FEATURES
        bad = [c for c in self.params.base_columns if c not in known]
        if bad:
            raise ValueError(f"{type(self).__name__}: unknown base_columns {bad} (available: {', '.join(known)})")
        if not self.features:
            raise ValueError(f"{type(self).__name__}: no columns (set FEATURES and/or params.base_columns)")
        self._rel = any(c in REL_FEATURES for c in self.params.base_columns)

    def shape(self) -> tuple[int, ...]:
        s = (self.u_max, len(self.features))
        return (s[0] * s[1],) if self.params.flatten else s

    def space(self, info: SystemInfo) -> Any:
        return gym_spaces().Box(0.0, 1.0, self.shape(), dtype=np.float32)

    def ue_features(self, ctx: SlotContext, last_report: SlotReport | None, view: CellView) -> np.ndarray:
        """Your columns: an array ``[U_max, len(FEATURES)]`` (rows of padding slots are ignored).

        ``view.members`` are the global indices of the visible UEs (rows ``view.valid``);
        ``view.gather(x)`` picks ``x[ue]`` per slot. Use what the gNB knows at decision time:
        ``ctx.rate_rb_bps``, ``ctx.avg_tput_bps``, ``ctx.csi``, ``ctx.buffer_bits``,
        ``ctx.hol_delay_s``, ``ctx.qos`` ... (:class:`~vektorran.core.interfaces.SlotContext`).

        PT-BR: Suas colunas: um array ``[U_max, len(FEATURES)]`` (linhas de preenchimento são
        ignoradas). ``view.members`` são os índices globais dos UEs visíveis; ``view.gather(x)``
        obtém ``x[ue]`` por posição. Use o que o gNB sabe no momento da decisão (``ctx``).
        """
        raise NotImplementedError("implement ue_features(ctx, last_report, view)")

    # mypy: the Observation kind defines observe(ctx, last_report), not Component.observe(report)
    # PT: mypy: o kind Observation define observe(ctx, last_report), não Component.observe(report)
    def observe(  # type: ignore[override]
        self, ctx: SlotContext, last_report: SlotReport | None, *, view: CellView | None = None
    ) -> Any:
        v = self.view_of(ctx, view)
        parts = []
        if self.params.base_columns:
            allf = UE_FEATURES + (REL_FEATURES if self._rel else ())
            x = ue_feature_matrix(ctx, v, self.params.csi_age_ref_slots)
            if self._rel:
                x = np.concatenate([x, relative_feature_matrix(ctx, v)], axis=1)
            parts.append(x[:, [allf.index(c) for c in self.params.base_columns]])
        if self.FEATURES:
            own = np.asarray(self.ue_features(ctx, last_report, v), dtype=np.float64)
            want = (v.u_max, len(self.FEATURES))
            if own.shape != want:
                raise ValueError(f"{type(self).__name__}.ue_features returned shape {own.shape}, expected {want}")
            parts.append(own)
        x = np.concatenate(parts, axis=1)
        x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        if self.params.clip:
            x = np.clip(x, 0.0, 1.0)
        x[~v.valid] = 0.0
        x = x.astype(np.float32)
        return x.reshape(-1) if self.params.flatten else x


# ============================================================================ reward / recompensa
@dataclass
class CellSlot:
    """What happened in one agent cell during one slot (input of :meth:`CellRewardTerm.value`).

    Arrays are per UE of the cell (global indices ``ues``), in the same order.

    PT-BR: O que aconteceu numa célula agente durante um slot (entrada de
    :meth:`CellRewardTerm.value`). Os arrays são por UE da célula (índices globais ``ues``), na
    mesma ordem.
    """

    cell: int
    ues: np.ndarray  # [n] global UE indices / PT: índices globais dos UEs
    served_bits: np.ndarray  # [n] bits ACKed in the slot / PT: bits confirmados no slot
    avg_tput_before_bps: np.ndarray  # [n] EWMA throughput before the slot / PT: vazão EWMA antes do slot
    avg_tput_after_bps: np.ndarray  # [n] EWMA throughput after the slot / PT: vazão EWMA depois do slot
    hol_delay_s: np.ndarray  # [n] head-of-line delay after the slot (NaN if unknown) / PT: atraso HOL depois
    capacity_bits: float  # largest number of bits the cell can carry in one slot / PT: capacidade do slot
    slot_s: float  # slot duration [s] / PT: duração do slot [s]
    report: SlotReport  # full slot report (advanced use) / PT: relatório completo (uso avançado)
    ctx: SlotContext | None  # state before the slot (advanced use) / PT: estado antes do slot

    @property
    def n(self) -> int:
        return int(self.ues.size)


class CellRewardTerm(RewardTerm):
    """Reward term computed from a :class:`CellSlot`; implement :meth:`value`.

    The scenario combines terms with weights, ``rl.reward: {throughput: 1.0, my_term: 0.5}``;
    each term should return a value of order 1 per slot (normalize by ``capacity_bits`` or by a
    fixed constant, never by statistics of the episode), and must be finite.

    PT-BR: Termo de recompensa calculado a partir de um :class:`CellSlot`; implemente
    :meth:`value`. O cenário combina termos com pesos; cada termo deve retornar um valor da
    ordem de 1 por slot (normalize por ``capacity_bits`` ou por uma constante fixa, nunca por
    estatísticas do episódio) e deve ser finito.
    """

    def value(self, s: CellSlot) -> float:
        """The reward of one slot for one cell.

        PT-BR: A recompensa de um slot para uma célula.
        """
        raise NotImplementedError("implement value(cell_slot)")

    def reward(
        self,
        report: SlotReport,
        prev: SlotReport | None,
        ctx: SlotContext | None,
        *,
        view: CellView | None = None,
        data: StepData | None = None,
    ) -> float:
        info = ctx.info if ctx is not None else self.info
        assert info is not None
        u = self._ues(report, view)
        after = np.asarray(report.ue["avg_tput_bps"], dtype=float)[u]
        before = np.asarray(ctx.avg_tput_bps, dtype=float)[u] if ctx is not None else after
        hol = (
            np.asarray(data.hol_delay_s, dtype=float)[u]
            if data is not None and data.hol_delay_s is not None
            else np.full(u.size, np.nan)
        )
        s = CellSlot(
            cell=self._cell(view),
            ues=u,
            served_bits=np.asarray(report.ue["served_bits"], dtype=float)[u],
            avg_tput_before_bps=before,
            avg_tput_after_bps=after,
            hol_delay_s=hol,
            capacity_bits=float(info.n_rb * bits_max_rb(info)),
            slot_s=float(info.slot_duration_s),
            report=report,
            ctx=ctx,
        )
        return float(self.value(s))


# ============================================================================ action / ação
class PfModulationAction(ActionBase):
    """Continuous action ``a ∈ [-1, 1]^U_max`` (one value per UE slot) that modulates PF.

    Implement :meth:`modulate`; the base builds the space, the neutral action (zeros), clips and
    cleans the action, and hands the metric to the MAC pipeline (HARQ retransmissions first,
    eligibility, buffer-aware trimming, link adaptation). UEs beyond ``U_max`` keep the plain PF
    metric. Keep ``modulate(0, pf, ...) == pf`` so that ``a = 0`` is PF bit for bit: the
    PF-residual start of DDPG/TD3/SAC relies on it.

    PT-BR: Ação contínua ``a ∈ [-1, 1]^U_max`` (um valor por posição de UE) que modula o PF.

    Implemente :meth:`modulate`; a base monta o espaço, a ação neutra (zeros), recorta e limpa
    a ação e entrega a métrica ao pipeline da MAC (retransmissões HARQ primeiro, elegibilidade,
    corte por buffer, adaptação de enlace). UEs além de ``U_max`` ficam com a métrica PF pura.
    Mantenha ``modulate(0, pf, ...) == pf`` para que ``a = 0`` seja o PF bit a bit: o início
    residual-PF do DDPG/TD3/SAC depende disso.
    """

    #: The neutral action reproduces proportional fair (checked by the contract tests).
    #: PT-BR: A ação neutra reproduz o proportional fair (conferido pelos testes de contrato).
    neutral_is_pf: ClassVar[bool] = True

    def space(self, info: SystemInfo) -> Any:
        return gym_spaces().Box(-1.0, 1.0, (self.u_max,), dtype=np.float32)

    def neutral(self) -> Any:
        return np.zeros(self.u_max, dtype=np.float32)

    def modulate(self, a: np.ndarray, pf: np.ndarray, ctx: SlotContext, view: CellView) -> np.ndarray:
        """Scheduling metric ``[n, B]`` (larger wins) of the ``n`` visible UEs.

        ``a`` [n] is the cleaned action of the visible UEs (in [-1, 1]), ``pf`` [n, B] their PF
        metric r_{u,b} / R̄_u (exactly the expression of ``proportional_fair``).

        PT-BR: Métrica de escalonamento ``[n, B]`` (maior vence) dos ``n`` UEs visíveis. ``a``
        [n] é a ação limpa dos UEs visíveis (em [-1, 1]), ``pf`` [n, B] a métrica PF deles.
        """
        raise NotImplementedError("implement modulate(a, pf, ctx, view)")

    def to_scheduler(self, action: Any, ctx: SlotContext, *, view: CellView | None = None) -> Decision:
        v = self.view_of(ctx, view)
        ues = self._ues(ctx, v)
        nv = int(v.valid.sum())
        # rows of the visible UEs in slot order (holes allowed); ``ues[:nv]`` is the same order
        # PT: linhas dos UEs visíveis na ordem das posições (buracos permitidos); ``ues[:nv]`` tem a mesma ordem
        a = np.clip(np.nan_to_num(np.asarray(action, dtype=np.float64).reshape(-1), nan=0.0), -1.0, 1.0)[v.valid]
        pf = pf_rows(ctx, ues)
        m = pf.copy()
        if nv:
            got = np.asarray(self.modulate(a, pf[:nv], ctx, v), dtype=np.float64)
            if got.shape != pf[:nv].shape:
                raise ValueError(f"{type(self).__name__}.modulate returned {got.shape}, expected {pf[:nv].shape}")
            m[:nv] = got
        return Decision(view=v, ues=ues, metric=m)
