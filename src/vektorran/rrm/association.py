"""Initial cell association (``docs/specs/rrm.md`` §4).

* ``max_rx_power`` — reference/minimal component: argmax(RSRP + engine bias), ties to the
  lowest cell index.
* ``max_rsrp`` — argmax over cells of (RSRP + CRE bias) (TS 38.304 §5.2.4 cell selection on
  RSRP, approximated) or of the full-load wideband SINR, with Cell Range Expansion for small
  cells (TR 36.839 / TR 36.932: bias 0–12 dB studied), random tie-breaking (``association``
  stream) and optional admission limit ``max_ues_per_cell`` (UEs in random order; a UE that
  finds its best cell full goes to the next best one with room).
* ``dropped_cell`` — geometric association: every UE stays on the cell whose area it was dropped in
  (``Layout.ue_cell_hint``), whatever the received powers (fallback ``max_rx_power`` for UEs without a hint).

PT-BR: Associação inicial de célula (``docs/specs/rrm.md`` §4).

* ``max_rx_power`` — componente de referência/mínimo: argmax(RSRP + bias do motor); empates vão para o menor
  índice de célula.
* ``max_rsrp`` — argmax sobre as células de (RSRP + bias CRE) (seleção de célula por RSRP da TS 38.304 §5.2.4,
  aproximada) ou da SINR wideband a plena carga, com Cell Range Expansion para small cells (TR 36.839 /
  TR 36.932: bias de 0–12 dB estudados), desempate aleatório (stream ``association``) e limite de admissão
  opcional ``max_ues_per_cell`` (UEs em ordem aleatória; um UE que encontra sua melhor célula cheia vai para a
  próxima melhor com vaga).
* ``dropped_cell`` — associação geométrica: todo UE fica na célula em cuja área foi distribuído
  (``Layout.ue_cell_hint``), quaisquer que sejam as potências recebidas (alternativa ``max_rx_power`` para UEs sem
  dica).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.registry import register

Array = np.ndarray


@register(
    "association",
    "max_rx_power",
    summary="Serving cell = argmax(RSRP + CRE bias); ties to the lowest cell index.",
    references=["3GPP TS 38.304 §5.2.4 (cell selection on RSRP)", "3GPP TS 38.215 §5.1.1 (RSRP)"],
    status="experimental",
    author="VektorRAN contributors",
    summary_pt="Célula servidora = argmax(RSRP + viés CRE); empates vão para o menor índice de célula.",
)
class MaxRxPower(Component):
    """argmax over cells of RSRP + bias.

    PT-BR: argmax sobre as células de RSRP + bias.
    """

    def associate(
        self,
        rsrp_dbm: np.ndarray,
        sinr_wb_db: np.ndarray | None,
        cell_bias_db: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        return np.argmax(rsrp_dbm + np.asarray(cell_bias_db)[:, None], axis=0).astype(np.int32)


def argmax_random_ties(score: Array, rng: np.random.Generator, tol: float = 1e-9) -> Array:
    """Column-wise argmax of ``score`` [C,U]; exact ties (within ``tol``) broken uniformly at random.

    PT-BR: argmax por coluna de ``score`` [C,U]; empates exatos (dentro de ``tol``) desfeitos uniformemente ao acaso.
    """
    best = score.max(axis=0, keepdims=True)
    ties = score >= best - tol
    r = rng.random(score.shape)
    return np.argmax(np.where(ties, r, -1.0), axis=0).astype(np.int32)


@register(
    "association",
    "max_rsrp",
    summary="Serving cell = argmax(RSRP + CRE bias) or max wideband SINR; random ties; optional admission cap.",
    description=(
        "Score = RSRP [dBm/RE] + engine bias (rrm.cell_bias_db) + per-cell bias (cell_bias_db list) + "
        "cre_bias_db for small cells (layout cell_tx_power_dbm <= small_cell_max_power_dbm). rule=max_sinr "
        "uses the full-load wideband SINR instead of RSRP (falls back to RSRP when the engine passes none). "
        "max_ues_per_cell: UEs processed in random order, each takes its best cell with room."
    ),
    references=[
        "3GPP TS 38.304 §5.2.4 (cell selection on RSRP)",
        "3GPP TS 38.215 §5.1.1 (RSRP)",
        "3GPP TR 36.839 V11.1.0 / TR 36.932 (cell range expansion for small cells)",
    ],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"cre_bias_db": 6.0}, {"rule": "max_sinr", "max_ues_per_cell": 6}],
    summary_pt=(
        "Célula servidora = argmax(RSRP + viés CRE) ou máxima SINR de banda "
        "larga; empates aleatórios; limite de admissão opcional."
    ),
)
class MaxRsrp(Component):
    """Max-RSRP (or max-SINR) association with CRE bias.

    PT-BR: Associação por máximo RSRP (ou máxima SINR) com bias CRE.
    """

    class Params(ParamsModel):
        rule: Literal["max_rsrp", "max_sinr"] = Field(
            "max_rsrp",
            description="Selection quantity (rrm.md §4).",
            json_schema_extra={"description_pt": "Grandeza de seleção (rrm.md §4)."},
        )
        cre_bias_db: float = Field(
            0.0,
            ge=0,
            le=24,
            description="CRE bias of small cells (TR 36.839: 0–12 dB).",
            json_schema_extra={"description_pt": "Viés CRE das small cells (TR 36.839: 0–12 dB).", "unit": "dB"},
        )
        small_cell_max_power_dbm: float = Field(
            40.0,
            description="Cells with layout.cell_tx_power_dbm at or below this get cre_bias_db.",
            json_schema_extra={
                "description_pt": (
                    "Células com layout.cell_tx_power_dbm menor ou igual a este valor recebem cre_bias_db."
                ),
                "unit": "dBm",
            },
        )
        cell_bias_db: list[float] | None = Field(
            None,
            description="Explicit per-cell bias [C] added to the score (None = 0).",
            json_schema_extra={
                "description_pt": "Viés explícito por célula [C] somado ao escore (None = 0).",
                "unit": "dB",
            },
        )
        max_ues_per_cell: int | None = Field(
            None,
            ge=1,
            description="Admission limit per cell (None = no limit).",
            json_schema_extra={"description_pt": "Limite de admissão por célula (None = sem limite)."},
        )
        tie_tol_db: float = Field(
            1e-9,
            ge=0,
            description="Scores within this of the best are ties (random pick).",
            json_schema_extra={
                "description_pt": "Escores a até este valor do melhor contam como empate (escolha aleatória)."
            },
        )

    params: Params

    def bias_db(self, n_cells: int) -> Array:
        """Component bias per cell [C] (explicit list + CRE for small cells).

        PT-BR: Bias do componente por célula [C] (lista explícita + CRE para small cells).
        """
        p = self.params
        b = np.zeros(n_cells)
        if p.cell_bias_db is not None:
            cb = np.asarray(p.cell_bias_db, dtype=float)
            if cb.size not in (1, n_cells):
                raise ValueError(f"cell_bias_db has {cb.size} values for {n_cells} cells")
            b += cb
        lay = self.layout
        if p.cre_bias_db and lay is not None and lay.cell_tx_power_dbm is not None:
            ptx = np.asarray(lay.cell_tx_power_dbm, dtype=float)
            if ptx.shape == (n_cells,):
                b += np.where(ptx <= p.small_cell_max_power_dbm, p.cre_bias_db, 0.0)
        return b

    def associate(
        self,
        rsrp_dbm: Array,
        sinr_wb_db: Array | None,
        cell_bias_db: Array,
        rng: np.random.Generator,
    ) -> Array:
        p = self.params
        base = np.asarray(sinr_wb_db if (p.rule == "max_sinr" and sinr_wb_db is not None) else rsrp_dbm, dtype=float)
        n_c, n_u = base.shape
        score = base + (np.broadcast_to(np.asarray(cell_bias_db, dtype=float), (n_c,)) + self.bias_db(n_c))[:, None]
        best = argmax_random_ties(score, rng, p.tie_tol_db)
        if p.max_ues_per_cell is None:
            return best
        # admission (rrm.md §4): random UE order, best cell with room; if every cell is full the
        # UE stays on its best cell (over-subscription rather than no service)
        # PT: admissão (rrm.md §4): ordem aleatória de UEs, melhor célula com vaga; se todas as células estiverem cheias
        # o
        # UE fica na sua melhor célula (sobreinscrição em vez de ficar sem serviço)
        order = np.argsort(-score, axis=0, kind="stable")
        order[0] = best
        load = np.zeros(n_c, dtype=np.int64)
        out = best.copy()
        for u in rng.permutation(n_u):
            for c in order[:, u]:
                if load[c] < p.max_ues_per_cell:
                    out[u] = c
                    break
            load[out[u]] += 1
        return out


@register(
    "association",
    "dropped_cell",
    summary="Serving cell = the cell the UE was dropped in (Layout.ue_cell_hint); geometric, not RSRP-based.",
    description=(
        "Geometric association used by some calibration campaigns: each UE is attached to the sector whose area "
        "(rhombus or sector hexagon) it was dropped in, independently of RSRP, shadowing and fading. Needs a "
        "deployment that fills Layout.ue_cell_hint (hex_38901 family with ue_drop per_cell or sector_hexagon); "
        "UEs with a negative or missing hint fall back to argmax(RSRP + bias)."
    ),
    references=["3GPP TR 38.901 V17.0.0 §7.2 (UEs dropped per cell)"],
    status="experimental",
    author="VektorRAN contributors",
    summary_pt=(
        "Célula servidora = a célula em que o UE foi sorteado (Layout.ue_cell_hint); geométrica, não baseada em RSRP."
    ),
)
class DroppedCell(Component):
    """Geometric association to the cell of the drop (``Layout.ue_cell_hint``).

    PT-BR: Associação geométrica à célula sorteada (``Layout.ue_cell_hint``).
    """

    def associate(
        self,
        rsrp_dbm: Array,
        sinr_wb_db: Array | None,
        cell_bias_db: Array,
        rng: np.random.Generator,
    ) -> Array:
        best = np.argmax(rsrp_dbm + np.asarray(cell_bias_db)[:, None], axis=0).astype(np.int32)
        hint = None if self.layout is None else self.layout.ue_cell_hint
        if hint is None:
            return best
        hint = np.asarray(hint, dtype=np.int64)
        if hint.shape != best.shape:
            raise ValueError(f"dropped_cell: ue_cell_hint has shape {hint.shape}, expected {best.shape}")
        ok = (hint >= 0) & (hint < rsrp_dbm.shape[0])
        return np.where(ok, hint, best).astype(np.int32)
