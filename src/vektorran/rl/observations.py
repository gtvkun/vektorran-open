"""Observation builders (kind ``observation``, ``docs/specs/rl.md`` §5).

All observations are what the gNB knows at decision time (delayed CSI, LA estimates, queues,
HARQ state, the framework EWMA) — never the true channel of the slot. Normalization is
**fixed and physical** (same constants in every scenario, so a policy transfers between
scenarios and an exported ONNX model needs no normalization statistics); every value is in
[0, 1] and padding UE slots are all-zero.

``observe(ctx, last_report, *, view=None)``: ``view`` (:class:`~vektorran.rl.view.CellView`)
selects the agent cell; without it the cell ``params.cell`` is used.

PT-BR: Construtores de observação (kind ``observation``, ``docs/specs/rl.md`` §5).

Todas as observações são o que o gNB sabe no momento da decisão (CSI atrasada, estimativas da LA, filas, estado
do HARQ, a EWMA do arcabouço) — nunca o canal verdadeiro do slot. A normalização é **fixa e física** (mesmas
constantes em todo cenário, para que uma política se transfira entre cenários e um modelo ONNX exportado não
precise de estatísticas de normalização); todo valor está em [0, 1] e as posições de UE de preenchimento são
todas zero.

``observe(ctx, last_report, *, view=None)``: ``view`` (:class:`~vektorran.rl.view.CellView`) seleciona a célula
agente; sem ela é usada a célula ``params.cell``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field

from vektorran.core.interfaces import SlotContext, SlotReport, SystemInfo
from vektorran.core.registry import register
from vektorran.rl.base import RlComponent, gym_spaces
from vektorran.rl.view import CellView, bits_max_rb

#: Column order of the per-UE feature matrix (``rl.md`` §5.1 + ``eligible``).
#: PT-BR: Ordem das colunas da matriz de features por UE (``rl.md`` §5.1 + ``eligible``).
UE_FEATURES: tuple[str, ...] = (
    "valid",
    "eligible",
    "cqi_wb",
    "sinr_est_db",
    "rate_wb",
    "avg_tput",
    "buffer",
    "hol_over_pdb",
    "pdb",
    "is_gbr",
    "is_rt",
    "gbr_ratio",
    "harq_free",
    "retx_pending",
    "ri",
    "csi_age",
    "priority",
    "olla_offset",
)

_LOG_TPUT = np.log1p(1e9)  # 1 Gbit/s
_LOG_BUF = np.log1p(1e8)  # 100 MB
_LOG_PDB = np.log10(1100.0)  # largest PDB of TS 23.501 Table 5.7.4-1 is 1000 ms (+10 %)
# PT: o maior PDB da TS 23.501 Tabela 5.7.4-1 é 1000 ms (+10 %)


def _clip01(x: np.ndarray) -> np.ndarray:
    return np.clip(np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


def sinr_norm(x_db: np.ndarray) -> np.ndarray:
    """clip((x + 10) / 40, 0, 1): −10 dB → 0, 30 dB → 1.

    PT-BR: clip((x + 10) / 40, 0, 1): −10 dB → 0, 30 dB → 1.
    """
    return _clip01((np.asarray(x_db, dtype=float) + 10.0) / 40.0)


#: Optional within-cell relative columns of ``ue_features`` (``relative=True``): each value is
#: divided by its maximum over the visible UEs of the cell (scale-free; 1 = best UE of the cell).
#: PT-BR: Colunas relativas opcionais dentro da célula de ``ue_features`` (``relative=True``): cada valor é dividido
#: pelo
#: seu máximo sobre os UEs visíveis da célula (sem escala; 1 = melhor UE da célula).
REL_FEATURES: tuple[str, ...] = ("rate_rel", "tput_rel", "pf_rel", "hol_rel", "cell_load")

#: Encoding of the duplex slot type in the optional ``slot_type`` column (``slot_type=True``):
#: full DL (``"D"``, or ``"F"`` in FDD / without a duplex pattern) = 1, special = 0.5, UL = 0.
#: PT-BR: Codificação do tipo de slot de duplexação na coluna opcional ``slot_type`` (``slot_type=True``): DL
#: completo (``"D"``, ou ``"F"`` em FDD / sem padrão de duplexação) = 1, especial = 0,5, UL = 0.
SLOT_TYPE_VALUE: dict[str, float] = {"D": 1.0, "F": 1.0, "S": 0.5, "U": 0.0}


def slot_type_of(sim: Any, slot: int) -> str:
    """Duplex slot type of ``slot`` (``"F"`` without a duplex pattern or simulator).

    PT-BR: Tipo de slot de duplexação de ``slot`` (``"F"`` sem padrão de duplexação ou simulador).
    """
    d = getattr(sim, "duplex", None) if sim is not None else None
    return "F" if d is None else str(d.slot_type(int(slot)))


def relative_feature_matrix(ctx: SlotContext, view: CellView) -> np.ndarray:
    """[U_max, 5] float32 matrix of :data:`REL_FEATURES` for ``view`` (padding rows = 0).

    ``rate_rel`` = r̂_u / max r̂ (r̂ = mean bits/RB of the LA estimate), ``tput_rel`` = R̄_u / max R̄,
    ``pf_rel`` = (r̂_u/R̄_u) / max(r̂/R̄) (the wideband PF metric), ``hol_rel`` = W_u / max W
    (0 when no UE has data waiting), ``cell_load`` = visible UEs / U_max (same in every row).

    PT-BR: Matriz float32 [U_max, 5] de :data:`REL_FEATURES` para ``view`` (linhas de preenchimento = 0). ``rate_rel`` =
    r̂_u / max r̂ (r̂ = bits/RB médios da estimativa da LA), ``tput_rel`` = R̄_u / max R̄, ``pf_rel`` = (r̂_u/R̄_u) /
    max(r̂/R̄) (a métrica PF de banda larga), ``hol_rel`` = W_u / max W (0 quando nenhum UE tem dados esperando),
    ``cell_load`` = UEs visíveis / U_max (igual em toda linha).
    """
    u = view.safe
    valid = view.valid
    nb = ctx.info.n_rb
    bits = np.broadcast_to(np.asarray(ctx.bits_per_rb, dtype=float), (ctx.n_ues, nb))[u].mean(axis=1)
    avg = np.maximum(np.asarray(ctx.avg_tput_bps, dtype=float)[u], 1.0)
    hol = np.nan_to_num(np.asarray(ctx.hol_delay_s, dtype=float)[u], nan=0.0, posinf=0.0)

    def rel(x: np.ndarray) -> np.ndarray:
        x = np.where(valid, np.maximum(x, 0.0), 0.0)
        m = float(x.max()) if x.size else 0.0
        return x / m if m > 0 else np.zeros_like(x)

    load = np.full(u.size, float(valid.sum()) / max(view.u_max, 1))
    x = _clip01(np.stack([rel(bits), rel(avg), rel(bits / avg), rel(hol), load], axis=1))
    x[~valid] = 0.0
    return x.astype(np.float32)


def ue_feature_matrix(ctx: SlotContext, view: CellView, csi_age_ref_slots: float = 10.0) -> np.ndarray:
    """[U_max, F] float32 matrix of :data:`UE_FEATURES` for ``view`` (padding rows = 0).

    PT-BR: Matriz float32 [U_max, F] de :data:`UE_FEATURES` para ``view`` (linhas de preenchimento = 0).
    """
    info = ctx.info
    u = view.safe
    valid = view.valid
    nb = info.n_rb
    bmax = bits_max_rb(info)
    sinr_est = np.asarray(ctx.sinr_est_db, dtype=float)
    sinr_est = np.broadcast_to(sinr_est, (ctx.n_ues, nb))[u]
    bits = np.broadcast_to(np.asarray(ctx.bits_per_rb, dtype=float), (ctx.n_ues, nb))[u]
    csi = ctx.csi
    q = ctx.qos
    avg = np.asarray(ctx.avg_tput_bps, dtype=float)[u]
    buf_bytes = np.asarray(ctx.buffer_bits, dtype=float)[u] / 8.0
    hol = np.asarray(ctx.hol_delay_s, dtype=float)[u]
    pdb = np.asarray(q.pdb_s, dtype=float)[u]
    gbr = np.asarray(q.gbr_bps, dtype=float)[u]
    is_gbr = np.asarray(q.is_gbr, dtype=bool)[u]
    retx_ues = np.asarray(ctx.retx.ue, dtype=np.int64) if ctx.retx.size else np.zeros(0, dtype=np.int64)
    la_off = getattr(ctx.link_adaptation, "offset_db", None)
    with np.errstate(divide="ignore", invalid="ignore"):
        cols = [
            np.ones(u.size),
            np.asarray(ctx.eligible(), dtype=float)[u],
            (np.asarray(csi.cqi_wb, dtype=float)[u] / 15.0) if csi.cqi_wb is not None else np.zeros(u.size),
            sinr_norm(np.nanmean(np.where(np.isfinite(sinr_est), sinr_est, np.nan), axis=1)),
            bits.mean(axis=1) / bmax,
            np.log1p(np.maximum(avg, 0.0)) / _LOG_TPUT,
            np.where(np.isinf(buf_bytes), 1.0, np.log1p(np.maximum(buf_bytes, 0.0)) / _LOG_BUF),
            np.where(np.isfinite(pdb) & (pdb > 0), np.clip(hol / pdb, 0.0, 2.0) / 2.0, 0.0),
            np.where(np.isfinite(pdb) & (pdb > 0), np.log10(np.maximum(pdb * 1e3, 1.0)) / _LOG_PDB, 1.0),
            is_gbr.astype(float),
            np.asarray(q.is_rt, dtype=float)[u],
            np.where(is_gbr & (gbr > 0), np.clip(avg / np.where(gbr > 0, gbr, 1.0), 0.0, 2.0) / 2.0, 0.0),
            np.asarray(ctx.harq_free, dtype=float)[u],
            np.isin(u, retx_ues).astype(float),
            np.asarray(csi.ri, dtype=float)[u] / 4.0 if csi.ri is not None else np.full(u.size, 0.25),
            np.clip(np.asarray(csi.age_slots, dtype=float)[u] / csi_age_ref_slots, 0.0, 2.0) / 2.0,
            np.asarray(q.priority, dtype=float)[u] / 100.0,
            (np.asarray(la_off, dtype=float)[u] + 10.0) / 20.0 if la_off is not None else np.full(u.size, 0.5),
        ]
    x = _clip01(np.stack(cols, axis=1))
    x[~valid] = 0.0
    return x.astype(np.float32)


@register(
    "observation",
    "ue_features",
    summary="Per-UE features [U_max, F] in [0,1] with fixed physical normalization (column 0 = valid mask).",
    description=(
        f"Columns: {', '.join(UE_FEATURES)}. CQI/15; SINR estimate (LA, mean over RBs) clip((x+10)/40); "
        "rate = mean bits/RB over n_RE·SE_max·L_max (SE_max = 7.4063, TS 38.214 Tab. 5.1.3.1-2); "
        "log1p(R̄ [bit/s])/log1p(1e9); log1p(Q [B])/log1p(1e8) (full buffer = 1); HOL/PDB clip(·,0,2)/2; "
        "log10(PDB [ms])/log10(1100); GBR ratio clip(R̄/GBR,0,2)/2; RI/4; CSI age clip(age/ref,0,2)/2; "
        "priority/100; OLLA offset (Δ+10)/20. Padding rows are 0. `flatten=True` returns [U_max·F]. "
        f"`relative=True` appends the within-cell relative columns {', '.join(REL_FEATURES)} (value / max over "
        "the cell's UEs: scale-free, so a policy sees which UE is best now and which is starved); "
        "`slot_type=True` appends a `slot_type` column (TDD slot of the decision: D/F = 1, S = 0.5, U = 0; "
        "same in every valid row); `columns` keeps only the named columns (in the given order)."
    ),
    references=["docs/specs/rl.md §5.1", "3GPP TS 38.214 Table 5.1.3.1-2", "3GPP TS 23.501 Table 5.7.4-1"],
    status="tested",
    author="VektorRAN contributors",
    requires_extra="rl",
    examples=[{"flatten": True}, {"flatten": True, "relative": True}, {"columns": ["valid", "cqi_wb", "avg_tput"]}],
    summary_pt="Features por UE [U_max, F] em [0,1] com normalização física fixa (coluna 0 = máscara de validade).",
)
class UeFeatures(RlComponent):
    class Params(RlComponent.Params):
        flatten: bool = Field(
            False,
            description="Return a 1-D vector [U_max·F].",
            json_schema_extra={"description_pt": "Retorna um vetor 1-D [U_max·F]."},
        )
        csi_age_ref_slots: float = Field(
            10.0,
            gt=0,
            description="CSI age normalization (slots).",
            json_schema_extra={"description_pt": "Normalização da idade da CSI (slots)."},
        )
        relative: bool = Field(
            False,
            description=f"Append the within-cell relative columns {REL_FEATURES}.",
            json_schema_extra={
                "description_pt": (
                    "Acrescenta as colunas relativas dentro da célula ('rate_rel', "
                    "'tput_rel', 'pf_rel', 'hol_rel', 'cell_load')."
                )
            },
        )
        columns: list[str] | None = Field(
            None,
            description="Keep only these columns (None = all).",
            json_schema_extra={"description_pt": "Mantém apenas estas colunas (None = todas)."},
        )
        slot_type: bool = Field(
            False,
            description="Append the duplex slot type column (D/F=1, S=0.5, U=0).",
            json_schema_extra={"description_pt": "Acrescenta a coluna do tipo de slot do duplex (D/F=1, S=0.5, U=0)."},
        )

    params: Params

    def _all(self) -> tuple[str, ...]:
        p = self.params
        return UE_FEATURES + (REL_FEATURES if p.relative else ()) + (("slot_type",) if p.slot_type else ())

    @property
    def features(self) -> tuple[str, ...]:
        """Column names of the observation matrix.

        PT-BR: Nomes das colunas da matriz de observação.
        """
        allf = self._all()
        return tuple(self.params.columns) if self.params.columns else allf

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        allf = self._all()
        unknown = set(self.params.columns or ()) - set(allf)
        if unknown:
            raise ValueError(f"ue_features: unknown columns {sorted(unknown)} (available: {', '.join(allf)})")
        self._cols = [allf.index(c) for c in self.params.columns] if self.params.columns else None

    def shape(self) -> tuple[int, ...]:
        s = (self.u_max, len(self.features))
        return (s[0] * s[1],) if self.params.flatten else s

    def space(self, info: SystemInfo) -> Any:
        return gym_spaces().Box(0.0, 1.0, self.shape(), dtype=np.float32)

    # mypy: the Observation kind defines observe(ctx, last_report), not Component.observe(report)
    # PT: mypy: o kind Observation define observe(ctx, last_report), não Component.observe(report)
    def observe(  # type: ignore[override]
        self, ctx: SlotContext, last_report: SlotReport | None, *, view: CellView | None = None
    ) -> Any:
        v = self.view_of(ctx, view)
        x = ue_feature_matrix(ctx, v, self.params.csi_age_ref_slots)
        if self.params.relative:
            x = np.concatenate([x, relative_feature_matrix(ctx, v)], axis=1)
        if self.params.slot_type:
            st = SLOT_TYPE_VALUE.get(slot_type_of(self.sim, ctx.slot), 1.0)
            x = np.concatenate([x, np.where(v.valid, st, 0.0).astype(np.float32)[:, None]], axis=1)
        if self._cols is not None:
            x = np.ascontiguousarray(x[:, self._cols])
        return x.reshape(-1) if self.params.flatten else x


@register(
    "observation",
    "ue_rb_tensor",
    summary="UE×RB tensor [U_max, B, F_rb] in [0,1]: per-RB SINR estimate, rate, sub-band CQI (+UE features).",
    description=(
        "Channels: clip((sinr_est_db+10)/40), bits_per_rb/(n_RE·SE_max·L_max), CQI_sb/15 (wideband CQI when "
        "the CSI has no sub-band report, 0 without CQI); with broadcast_ue=True the ue_features columns are "
        "appended (broadcast over RBs). Suited to CNN/Transformer policies."
    ),
    references=["docs/specs/rl.md §5.2"],
    status="tested",
    author="VektorRAN contributors",
    requires_extra="rl",
    examples=[{"broadcast_ue": True}],
    summary_pt=(
        "Tensor UE×RB [U_max, B, F_rb] em [0,1]: estimativa de SINR por RB, taxa, CQI de sub-banda (+features do UE)."
    ),
)
class UeRbTensor(RlComponent):
    class Params(RlComponent.Params):
        broadcast_ue: bool = Field(
            False,
            description="Append the per-UE features to every RB.",
            json_schema_extra={"description_pt": "Acrescenta as features por UE a cada RB."},
        )

    params: Params

    def n_channels(self) -> int:
        return 3 + (len(UE_FEATURES) if self.params.broadcast_ue else 0)

    def space(self, info: SystemInfo) -> Any:
        return gym_spaces().Box(0.0, 1.0, (self.u_max, info.n_rb, self.n_channels()), dtype=np.float32)

    # mypy: the Observation kind defines observe(ctx, last_report), not Component.observe(report)
    # PT: mypy: o kind Observation define observe(ctx, last_report), não Component.observe(report)
    def observe(  # type: ignore[override]
        self, ctx: SlotContext, last_report: SlotReport | None, *, view: CellView | None = None
    ) -> Any:
        v = self.view_of(ctx, view)
        info = ctx.info
        nu, nb = ctx.n_ues, info.n_rb
        u = v.safe
        sinr = sinr_norm(np.broadcast_to(np.asarray(ctx.sinr_est_db, dtype=float), (nu, nb))[u])
        rate = np.broadcast_to(np.asarray(ctx.bits_per_rb, dtype=float), (nu, nb))[u] / bits_max_rb(info)
        cqi = _cqi_rb(ctx, u, nb)
        chans = [sinr, _clip01(rate), cqi]
        x = np.stack(chans, axis=2)
        if self.params.broadcast_ue:
            f = ue_feature_matrix(ctx, v)
            x = np.concatenate([x, np.broadcast_to(f[:, None, :], (v.u_max, nb, f.shape[1]))], axis=2)
        x = _clip01(x)
        x[~v.valid] = 0.0
        return x.astype(np.float32)


def _cqi_rb(ctx: SlotContext, u: np.ndarray, nb: int) -> np.ndarray:
    csi = ctx.csi
    if csi.cqi_sb is not None and csi.subband_size_rb:
        sb = np.asarray(csi.cqi_sb, dtype=float)[u]
        idx = np.minimum(np.arange(nb) // int(csi.subband_size_rb), sb.shape[1] - 1)
        return _clip01(sb[:, idx] / 15.0)
    if csi.cqi_wb is not None:
        return np.repeat(_clip01(np.asarray(csi.cqi_wb, dtype=float)[u] / 15.0)[:, None], nb, axis=1)
    return np.zeros((u.size, nb))


@register(
    "observation",
    "graph",
    summary="Heterogeneous graph (UE / RB / cell nodes, UE–RB and cell→UE interference edges) as a Dict of arrays.",
    description=(
        "Keys: x_ue [U_max,F] (ue_features), x_rb [B,2] (own-cell occupancy in the previous slot, mean SINR "
        "estimate of the cell's UEs), x_cell [C,3] (UEs/U_max, RB utilization of the previous slot, mean "
        "buffer feature), edge_index_ue_rb [2,U_max·B] + edge_attr_ue_rb [U_max·B,2] (rate, SINR), "
        "edge_index_cell_ue [2,U_max·k] + edge_attr_cell_ue [U_max·k,1] (top-k interferers by large-scale "
        "received power, (I−S+40)/40 dB clipped), mask_ue, mask_ue_rb, mask_cell_ue. Padding edges are −1. "
        "No PyTorch Geometric dependency (see vektorran.rl.graph_to_pyg)."
    ),
    references=["docs/specs/rl.md §5.3"],
    status="tested",
    author="VektorRAN contributors",
    requires_extra="rl",
    examples=[{"k": 2}],
    summary_pt=(
        "Grafo heterogêneo (nós UE / RB / célula, arestas UE–RB e de interferência célula→UE) como um Dict de arrays."
    ),
)
class GraphObservation(RlComponent):
    class Params(RlComponent.Params):
        k: int = Field(
            3,
            ge=1,
            description="Interfering cells per UE (graph_k).",
            json_schema_extra={"description_pt": "Células interferentes por UE (graph_k)."},
        )

    params: Params

    def space(self, info: SystemInfo) -> Any:
        sp = gym_spaces()
        um, nb, nc, k = self.u_max, info.n_rb, info.n_cells, min(self.params.k, max(info.n_cells - 1, 1))
        f = len(UE_FEATURES)
        hi = max(um, nb, nc)
        box = lambda shape: sp.Box(0.0, 1.0, shape, dtype=np.float32)  # noqa: E731
        idx = lambda shape: sp.Box(-1, hi, shape, dtype=np.int64)  # noqa: E731
        return sp.Dict(
            {
                "x_ue": box((um, f)),
                "x_rb": box((nb, 2)),
                "x_cell": box((nc, 3)),
                "edge_index_ue_rb": idx((2, um * nb)),
                "edge_attr_ue_rb": box((um * nb, 2)),
                "edge_index_cell_ue": idx((2, um * k)),
                "edge_attr_cell_ue": box((um * k, 1)),
                "mask_ue": sp.MultiBinary(um),
                "mask_ue_rb": sp.MultiBinary(um * nb),
                "mask_cell_ue": sp.MultiBinary(um * k),
            }
        )

    # mypy: the Observation kind defines observe(ctx, last_report), not Component.observe(report)
    # PT: mypy: o kind Observation define observe(ctx, last_report), não Component.observe(report)
    def observe(  # type: ignore[override]
        self, ctx: SlotContext, last_report: SlotReport | None, *, view: CellView | None = None
    ) -> Any:
        v = self.view_of(ctx, view)
        info = ctx.info
        nu, nb, nc = ctx.n_ues, info.n_rb, info.n_cells
        um = v.u_max
        k = min(self.params.k, max(nc - 1, 1))
        x_ue = ue_feature_matrix(ctx, v)
        u = v.safe
        sinr = sinr_norm(np.broadcast_to(np.asarray(ctx.sinr_est_db, dtype=float), (nu, nb))[u])
        rate = _clip01(np.broadcast_to(np.asarray(ctx.bits_per_rb, dtype=float), (nu, nb))[u] / bits_max_rb(info))
        sinr[~v.valid] = 0.0
        rate[~v.valid] = 0.0
        # RB nodes
        # PT: nós de RB
        occ = np.zeros(nb)
        if last_report is not None:
            occ = (np.asarray(last_report.allocation.rb_owner)[v.cell] >= 0).astype(float)
        nvalid = max(int(v.valid.sum()), 1)
        x_rb = np.stack([occ, sinr.sum(axis=0) / nvalid], axis=1)
        # cell nodes
        # PT: nós de célula
        serv = np.asarray(ctx.serving_cell)
        n_per = np.bincount(serv[serv >= 0], minlength=nc)[:nc].astype(float)
        util = np.zeros(nc)
        if last_report is not None:
            util = np.asarray(last_report.cell["rb_used"], dtype=float) / nb
        bufq = np.asarray(ctx.buffer_bits, dtype=float) / 8.0
        bufn = np.where(np.isinf(bufq), 1.0, np.log1p(np.maximum(bufq, 0.0)) / _LOG_BUF)
        sb = np.bincount(serv[serv >= 0], weights=bufn[serv >= 0], minlength=nc)[:nc]
        x_cell = np.stack([np.minimum(n_per / um, 1.0), util, np.divide(sb, np.maximum(n_per, 1.0))], axis=1)
        # UE–RB edges (complete bipartite over the visible UEs)
        # PT: arestas UE–RB (bipartido completo sobre os UEs visíveis)
        uu, bb = np.meshgrid(np.arange(um), np.arange(nb), indexing="ij")
        m_ur = np.repeat(v.valid, nb)
        ei_ur = np.stack([np.where(m_ur, uu.ravel(), -1), np.where(m_ur, bb.ravel(), -1)]).astype(np.int64)
        ea_ur = np.stack([rate.ravel(), sinr.ravel()], axis=1)
        # cell -> UE interference edges (large-scale received power, as reported by L3 RSRP)
        # PT: arestas de interferência célula -> UE (potência recebida de larga escala, como reportada pelo RSRP de L3)
        ei_cu = np.full((2, um * k), -1, dtype=np.int64)
        ea_cu = np.zeros((um * k, 1))
        m_cu = np.zeros(um * k, dtype=bool)
        links = getattr(self.sim, "links", None) if self.sim is not None else None
        if links is not None and nc > 1:
            rx = np.asarray(links.rx_rb_mw, dtype=float)[:, u]  # [C, U_max]
            with np.errstate(divide="ignore"):
                rx_db = 10.0 * np.log10(np.maximum(rx, 1e-300))
            s_db = rx_db[serv[u], np.arange(um)]
            rx_db_i = rx_db.copy()
            rx_db_i[serv[u], np.arange(um)] = -np.inf
            top = np.argsort(-rx_db_i, axis=0, kind="stable")[:k]  # [k, U_max]
            for j in range(k):
                sl = slice(j, um * k, k)
                ei_cu[0, sl] = np.where(v.valid, top[j], -1)
                ei_cu[1, sl] = np.where(v.valid, np.arange(um), -1)
                val = (rx_db_i[top[j], np.arange(um)] - s_db + 40.0) / 40.0
                ea_cu[sl, 0] = np.where(v.valid, _clip01(val), 0.0)
                m_cu[sl] = v.valid
        f32 = np.float32
        return {
            "x_ue": x_ue,
            "x_rb": _clip01(x_rb).astype(f32),
            "x_cell": _clip01(x_cell).astype(f32),
            "edge_index_ue_rb": ei_ur,
            "edge_attr_ue_rb": _clip01(ea_ur).astype(f32),
            "edge_index_cell_ue": ei_cu,
            "edge_attr_cell_ue": ea_cu.astype(f32),
            "mask_ue": v.valid.astype(np.int8),
            "mask_ue_rb": m_ur.astype(np.int8),
            "mask_cell_ue": m_cu.astype(np.int8),
        }


def graph_to_pyg(obs: dict[str, np.ndarray]) -> Any:  # pragma: no cover - optional dependency
    """Convert a ``graph`` observation to ``torch_geometric.data.HeteroData`` (needs PyG).

    PT-BR: Converte uma observação ``graph`` em ``torch_geometric.data.HeteroData`` (precisa do PyG).
    """
    import torch
    from torch_geometric.data import HeteroData

    d = HeteroData()
    d["ue"].x = torch.as_tensor(obs["x_ue"])
    d["rb"].x = torch.as_tensor(obs["x_rb"])
    d["cell"].x = torch.as_tensor(obs["x_cell"])
    m = np.asarray(obs["mask_ue_rb"], dtype=bool)
    d["ue", "on", "rb"].edge_index = torch.as_tensor(obs["edge_index_ue_rb"][:, m])
    d["ue", "on", "rb"].edge_attr = torch.as_tensor(obs["edge_attr_ue_rb"][m])
    m = np.asarray(obs["mask_cell_ue"], dtype=bool)
    d["cell", "interferes", "ue"].edge_index = torch.as_tensor(obs["edge_index_cell_ue"][:, m])
    d["cell", "interferes", "ue"].edge_attr = torch.as_tensor(obs["edge_attr_cell_ue"][m])
    return d
