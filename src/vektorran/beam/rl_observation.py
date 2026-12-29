"""RL observation ``beam_features``: the beam-management state of the agent cell (``docs/specs/beam_management.md``
§8).

``Dict({"ue": Box(0, 1, (U_max, 5 + 2·N)), "beam": Box(0, 1, (NB, 3))})`` (or one flat ``Box`` with
``flatten: true``), what the gNB knows at decision time:

* per UE of the cell (``ue``): ``valid``, ``in_recovery``, serving beam ``(b + 1)/NB`` (0 = none / recovering),
  ``serving_pointed`` (its beam was pointed in the last slot), BFD link quality ``clip((q + 10)/40)`` and, for each
  of the ``N`` beams of the last L1-RSRP report, ``(b + 1)/NB`` and ``(RSRP + 140)/96``;
* per codebook beam (``beam``): pointed by the cell in the last slot, UEs of the cell served by the beam / U_max,
  UEs with data served by the beam / U_max.

Without an attached simulator (contract tests) only ``valid`` is filled and the sizes come from ``n_beams`` /
``n_reported``.

PT-BR: Observação de RL ``beam_features``: o estado do gerenciamento de feixes da célula agente
(``docs/specs/beam_management.md`` §8).

``Dict({"ue": Box(0, 1, (U_max, 5 + 2·N)), "beam": Box(0, 1, (NB, 3))})`` (ou um único ``Box`` plano com
``flatten: true``), o que o gNB sabe no momento da decisão:

* por UE da célula (``ue``): ``valid``, ``in_recovery``, feixe servidor ``(b + 1)/NB`` (0 = nenhum / em
  recuperação), ``serving_pointed`` (o seu feixe foi apontado no último slot), qualidade do enlace do BFD
  ``clip((q + 10)/40)`` e, para cada um dos ``N`` feixes do último relatório de L1-RSRP, ``(b + 1)/NB`` e
  ``(RSRP + 140)/96``;
* por feixe do codebook (``beam``): apontado pela célula no último slot, UEs da célula servidos pelo feixe / U_max,
  UEs com dados servidos pelo feixe / U_max.

Sem um simulador anexado (testes de contrato) apenas ``valid`` é preenchido e os tamanhos vêm de ``n_beams`` /
``n_reported``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field

from vektorran.core.interfaces import SlotContext, SlotReport, SystemInfo
from vektorran.core.registry import register
from vektorran.rl.base import RlComponent, gym_spaces
from vektorran.rl.observations import sinr_norm
from vektorran.rl.view import CellView

#: Fixed per-UE columns of ``beam_features`` (the report columns follow).
# PT: Colunas fixas por UE de ``beam_features`` (as colunas do relatório vêm depois).
BEAM_UE_FEATURES: tuple[str, ...] = ("valid", "in_recovery", "serving_beam", "serving_pointed", "link_quality")
#: Per-beam columns of ``beam_features``.
# PT: Colunas por feixe de ``beam_features``.
BEAM_FEATURES: tuple[str, ...] = ("active", "ues", "ues_with_data")


@register(
    "observation",
    "beam_features",
    summary="Beam-management state of the agent cell: per-UE serving beam/reports/recovery, per-beam load.",
    summary_pt=(
        "Estado de gerenciamento de feixes da célula do agente: feixe "
        "servidor/relatórios/recuperação por UE, carga por feixe."
    ),
    description=(
        f"Dict(ue [U_max, {len(BEAM_UE_FEATURES)} + 2N]: {', '.join(BEAM_UE_FEATURES)}, then (beam+1)/NB and "
        f"(RSRP+140)/96 of the N reported beams; beam [NB, {len(BEAM_FEATURES)}]: {', '.join(BEAM_FEATURES)}); "
        "flatten=True returns one vector. Needs a beam_management: section to be informative."
    ),
    references=["docs/specs/beam_management.md §8", "3GPP TS 38.214 §5.2.1.4.3"],
    status="tested",
    author="VektorRAN contributors",
    requires_extra="rl",
    examples=[{"flatten": True}, {"n_beams": 8, "n_reported": 2}],
)
class BeamFeatures(RlComponent):
    """Beam-management observation of the agent cell (module docstring).

    PT-BR: Observação do gerenciamento de feixes da célula agente (docstring do módulo).
    """

    class Params(RlComponent.Params):
        n_beams: int = Field(
            32,
            ge=1,
            description="Beams of the codebook when no simulator is attached.",
            json_schema_extra={"description_pt": "Feixes do codebook quando nenhum simulador está acoplado."},
        )
        n_reported: int = Field(
            1,
            ge=1,
            le=4,
            description="Reported beams when no simulator is attached.",
            json_schema_extra={"description_pt": "Feixes relatados quando nenhum simulador está acoplado."},
        )
        flatten: bool = Field(
            False,
            description="Return one flat vector [U_max·F + NB·3].",
            json_schema_extra={"description_pt": "Retorna um único vetor plano [U_max·F + NB·3]."},
        )

    params: Params

    def _sizes(self) -> tuple[int, int]:
        bm = getattr(self.sim, "bm", None) if self.sim is not None else None
        if bm is not None:
            return int(bm.n_beams), int(bm.n_report)
        return self.params.n_beams, self.params.n_reported

    def _shapes(self) -> tuple[tuple[int, int], tuple[int, int]]:
        n_b, n_r = self._sizes()
        return (self.u_max, len(BEAM_UE_FEATURES) + 2 * n_r), (n_b, len(BEAM_FEATURES))

    def space(self, info: SystemInfo) -> Any:
        sp = gym_spaces()
        a, b = self._shapes()
        if self.params.flatten:
            return sp.Box(0.0, 1.0, (a[0] * a[1] + b[0] * b[1],), dtype=np.float32)
        return sp.Dict({"ue": sp.Box(0.0, 1.0, a, dtype=np.float32), "beam": sp.Box(0.0, 1.0, b, dtype=np.float32)})

    # mypy: the Observation kind defines observe(ctx, last_report), not Component.observe(report)
    # PT: mypy: o kind Observation define observe(ctx, last_report), não Component.observe(report)
    def observe(  # type: ignore[override]
        self, ctx: SlotContext, last_report: SlotReport | None, *, view: CellView | None = None
    ) -> Any:
        v = self.view_of(ctx, view)
        (nu, nf), (n_b, nbf) = self._shapes()
        x = np.zeros((nu, nf), dtype=np.float32)
        y = np.zeros((n_b, nbf), dtype=np.float32)
        x[:, 0] = v.valid
        bm = getattr(self.sim, "bm", None) if self.sim is not None else None
        if bm is not None:
            u, ok = v.safe, v.valid
            rec = bm.in_recovery[u]
            sb = np.where(rec, -1, bm.serving_beam[u])
            act = bm.active[int(v.cell)]
            n_r = bm.n_report
            x[:, 1] = rec
            x[:, 2] = (sb + 1) / n_b
            x[:, 3] = (sb >= 0) & np.isin(sb, act[act >= 0])
            x[:, 4] = sinr_norm(np.nan_to_num(bm.link_quality_db[u], nan=-10.0))
            rb = bm.report_beams[u]
            rr = np.nan_to_num(bm.report_rsrp_dbm[u], nan=-140.0)
            x[:, 5 : 5 + n_r] = np.where(rb >= 0, (rb + 1) / n_b, 0.0)
            x[:, 5 + n_r : 5 + 2 * n_r] = np.clip((rr + 140.0) / 96.0, 0.0, 1.0)
            x[~ok, 1:] = 0.0
            y[act[act >= 0], 0] = 1.0
            data = np.asarray(ctx.buffer_bits, dtype=float)[u] > 0
            for col, sel in ((1, ok), (2, ok & data)):
                b = sb[sel & (sb >= 0)]
                y[:, col] = np.bincount(b, minlength=n_b)[:n_b] / max(nu, 1)
            y = np.clip(y, 0.0, 1.0)
        x = np.clip(x, 0.0, 1.0)
        if self.params.flatten:
            return np.concatenate([x.reshape(-1), y.reshape(-1)]).astype(np.float32)
        return {"ue": x, "beam": y}
