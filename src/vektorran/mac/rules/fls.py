"""FLS — Frame Level Scheduler, two levels (``docs/specs/schedulers.md`` §4).

Upper level (once per frame of ``frame_s``): for every RT UE i a data quota for the frame,
u_i(k) [bits], from a linear filter over the queue. Default variant **"fls-deadline"** (own
modelling decision, documented in the spec): data that arrived j frames ago (j = 0..N_i−1,
N_i = ⌊τ_i / T_f⌋) and is still queued is spread uniformly over the frames left until its
deadline,

    u_i(k) = Σ_{j=0}^{N_i−1} B_i(k−j) / (N_i − j)  +  Σ_{j≥N_i} B_i(k−j),

B_i(k−j) = bits still queued that arrived in frame k−j. Custom filter taps h_i(n) of the
original paper can be given with ``fls_coeffs`` (u_i(k) = Σ_n h(n)·B_i(k−n), same for all RT UEs).

Arrivals are inferred from the queue: arrivals over a frame = Δbuffer + bits taken by new TBs
(min(TBS, buffer) at allocation); data leaves the per-frame cohorts oldest first.

Lower level (every slot): RT UEs with quota left get RBs first by PF (r/R̄), with the quota
as their need; the remaining RBs go to every eligible UE (NRT and RT) by PF. Without RT UEs
FLS is exactly PF. The quota is decreased by the new-data TBS allocated to each RT UE.

PT-BR: FLS — Frame Level Scheduler, dois níveis (``docs/specs/schedulers.md`` §4).

Nível superior (uma vez por quadro de ``frame_s``): para todo UE RT i, uma cota de dados para o quadro, u_i(k)
[bits], a partir de um filtro linear sobre a fila. Variante padrão **"fls-deadline"** (decisão de modelagem
própria, documentada na especificação): os dados que chegaram há j quadros (j = 0..N_i−1, N_i = ⌊τ_i / T_f⌋) e ainda
estão na fila são distribuídos uniformemente pelos quadros que faltam até o seu prazo (fórmula acima).

B_i(k−j) = bits ainda na fila que chegaram no quadro k−j. Taps de filtro próprios h_i(n) do artigo original
podem ser dados com ``fls_coeffs`` (u_i(k) = Σ_n h(n)·B_i(k−n), iguais para todos os UEs RT).

As chegadas são inferidas a partir da fila: chegadas num quadro = Δbuffer + bits levados por TBs novos
(min(TBS, buffer) na alocação); os dados saem das coortes por quadro, a mais antiga primeiro.

Nível inferior (todo slot): UEs RT com cota restante recebem RBs primeiro por PF (r/R̄), com a cota como sua
necessidade; os RBs restantes vão para todo UE elegível (NRT e RT) por PF. Sem UEs RT o FLS é exatamente PF. A
cota é reduzida pelo TBS de dados novos alocado a cada UE RT.
"""

from __future__ import annotations

import numpy as np
from pydantic import Field

from vektorran.core.interfaces import Allocation, SlotContext, SystemInfo
from vektorran.core.registry import register
from vektorran.mac.proportional_fair import ProportionalFair


@register(
    "scheduler",
    "fls",
    summary="Frame Level Scheduler: per-frame RT data quotas (upper level) served first by PF, then PF.",
    description=(
        "Two-level FLS. Upper level every frame_s: RT quota u_i(k) = Σ_j B_i(k−j)/(N_i−j) "
        "('fls-deadline' variant; or user taps fls_coeffs). Lower level per slot: PF among RT UEs "
        "with quota left (need = quota), then PF among all eligible UEs on the remaining RBs."
    ),
    references=[
        "G. Piro, L. A. Grieco, G. Boggia, R. Fortuna, P. Camarda, 'Two-level downlink scheduling for "
        "real-time multimedia services in LTE networks', IEEE Trans. Multimedia 13(5), 2011",
        "docs/specs/schedulers.md §4",
    ],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"frame_s": 0.005}, {"fls_coeffs": [0.5, 0.25, 0.25]}],
    summary_pt=(
        "Frame Level Scheduler: cotas de dados RT por quadro (nível superior) servidas primeiro por PF, depois PF."
    ),
)
class FLS(ProportionalFair):
    """PF lower level with RT frame quotas from the upper level.

    PT-BR: Nível inferior PF com cotas de quadro RT vindas do nível superior.
    """

    class Params(ProportionalFair.Params):
        frame_s: float = Field(
            0.01,
            gt=0,
            description="Frame duration T_f of the upper level.",
            json_schema_extra={"description_pt": "Duração do quadro T_f do nível superior.", "unit": "s"},
        )
        fls_coeffs: list[float] | None = Field(
            None,
            description="Filter taps h(0..N) (None = fls-deadline).",
            json_schema_extra={"description_pt": "Coeficientes do filtro h(0..N) (None = fls-deadline)."},
        )
        max_frames: int = Field(
            64,
            ge=1,
            le=4096,
            description="Max cohort depth (frames) tracked per UE.",
            json_schema_extra={"description_pt": "Profundidade máxima de coortes (quadros) acompanhada por UE."},
        )

    params: Params
    #: ``frame_s``, ``fls_coeffs`` and ``max_frames`` shape the cohort state built in ``reset``: not runtime.
    # PT: ``frame_s``, ``fls_coeffs`` e ``max_frames`` definem o estado de coortes criado em ``reset``: não são
    # PT: de tempo de execução.
    runtime_params = ProportionalFair.runtime_params

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        self._init(info.n_ues)

    def _init(self, n_u: int) -> None:
        self._cohort = np.zeros((n_u, self.params.max_frames))  # [U,J] bits by arrival age (frames)
        # PT: [U,J] bits por idade de chegada (quadros)
        self._quota = np.zeros(n_u)
        self._frame: int | None = None
        self._buf_ref = np.zeros(n_u)
        self._taken = np.zeros(n_u)

    # ---------------------------------------------------------------- upper level / nível superior
    def slots_per_frame(self, ctx: SlotContext) -> int:
        return max(1, round(self.params.frame_s / ctx.info.slot_duration_s))

    def _drain(self, bits: np.ndarray) -> None:
        """Remove ``bits`` [U] from the cohorts, oldest first.

        PT-BR: Remove ``bits`` [U] das coortes, a mais antiga primeiro.
        """
        c = self._cohort
        rev = c[:, ::-1]
        before = np.cumsum(rev, axis=1) - rev
        take = np.clip(bits[:, None] - before, 0.0, rev)
        self._cohort = (rev - take)[:, ::-1]

    def _upper(self, ctx: SlotContext) -> None:
        buf = np.where(np.isfinite(ctx.buffer_bits), ctx.buffer_bits, 0.0)
        if self._frame is not None:
            arrived = np.maximum(buf - self._buf_ref + self._taken, 0.0)
            self._drain(self._taken)  # data taken during the previous frame, oldest first
            # PT: dados levados durante o quadro anterior, os mais antigos primeiro
            old = self._cohort
            aged = np.zeros_like(old)  # one frame older; the last column accumulates
            # PT: um quadro mais velho; a última coluna acumula
            aged[:, 1:] = old[:, :-1]
            aged[:, -1] += old[:, -1]
            aged[:, 0] += arrived
            self._cohort = aged
        else:
            self._cohort[:, 0] = buf  # first frame: everything queued counts as fresh
            # PT: primeiro quadro: tudo o que está na fila conta como novo
        self._buf_ref = buf.copy()
        self._taken = np.zeros_like(buf)
        J = self._cohort.shape[1]
        j = np.arange(J)
        if self.params.fls_coeffs is not None:
            h = np.zeros(J)
            k = min(J, len(self.params.fls_coeffs))
            h[:k] = self.params.fls_coeffs[:k]
            w = np.broadcast_to(h, self._cohort.shape)
        else:
            n = np.floor(np.asarray(ctx.qos.pdb_s, dtype=float) / self.params.frame_s + 1e-9)
            n = np.minimum(n, J)[:, None]
            w = np.where(j[None, :] < n, 1.0 / np.maximum(n - j[None, :], 1.0), 1.0)
        rt = np.asarray(ctx.qos.is_rt, dtype=bool)
        self._quota = np.where(rt, (self._cohort * w).sum(axis=1), 0.0)

    # ---------------------------------------------------------------- lower level / nível inferior
    def assign_new(self, ctx: SlotContext, owner: np.ndarray, elig: np.ndarray, retx_mask: np.ndarray) -> None:
        if getattr(self, "_quota", None) is None or self._quota.shape[0] != ctx.n_ues:
            self._init(ctx.n_ues)
        frame = ctx.slot // self.slots_per_frame(ctx)
        if frame != self._frame:
            self._upper(ctx)
            self._frame = frame
        metric = self.metric(ctx)
        rt = np.asarray(ctx.qos.is_rt, dtype=bool) & (self._quota > 0) & elig
        if rt.any():
            need = np.where(rt, np.minimum(self._quota, ctx.buffer_bits), ctx.buffer_bits)
            self._assign_new(ctx, owner, rt, retx_mask, metric=metric, need=need)
        self._assign_new(ctx, owner, elig, retx_mask, metric=metric)

    def post_allocate(self, ctx: SlotContext, alloc: Allocation) -> None:
        new_bits = np.where(alloc.is_retx, 0, alloc.tbs_bits).astype(float)
        self._quota = np.maximum(self._quota - new_bits, 0.0)
        buf = np.where(np.isfinite(ctx.buffer_bits), ctx.buffer_bits, 0.0)
        self._taken += np.minimum(new_bits, buf)

    @property
    def quota_bits(self) -> np.ndarray:
        """Current RT quota [U] (bits) left in the frame.

        PT-BR: Cota RT atual [U] (bits) restante no quadro.
        """
        return self._quota
