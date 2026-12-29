"""``scheduler/onnx``: a trained policy as a catalog scheduler (``docs/specs/rl.md`` §9).

Loads an ONNX actor exported by :func:`vektorran.rl.export.to_onnx` and runs it inside the
simulator with ONNX Runtime only (no PyTorch, no Gymnasium): per slot and controlled cell it
builds the observation (``observation`` component), runs the network (one batched call for all
controlled cells) and materializes the action (``action`` component) through the
``MetricScheduler`` pipeline. Cells not controlled use proportional fair. Without a model it is
exactly proportional fair (the neutral policy).

The inference time of every slot is measured (single-threaded CPU by default) and compared with
the per-TTI budget ``inference_budget_us`` (default 0.2 · slot duration, e.g. 100 µs at μ=1 —
engineering choice with no normative value, ``docs/standards_check.md`` item 50); see
:meth:`inference_stats`.

PT-BR: ``scheduler/onnx``: uma política treinada como escalonador do catálogo (``docs/specs/rl.md`` §9).

Carrega um ator ONNX exportado por :func:`vektorran.rl.export.to_onnx` e o executa dentro do simulador apenas com o
ONNX Runtime (sem PyTorch, sem Gymnasium): por slot e célula controlada ele monta a observação (componente
``observation``), executa a rede (uma chamada em lote para todas as células controladas) e materializa a ação
(componente ``action``) pelo pipeline do ``MetricScheduler``. Células não controladas usam proportional fair. Sem
modelo, é exatamente o proportional fair (a política neutra).

O tempo de inferência de cada slot é medido (CPU com uma thread por padrão) e comparado com o orçamento por TTI
``inference_budget_us`` (padrão 0,2 · duração do slot, ex.: 100 µs em μ=1 — escolha de engenharia sem valor
normativo, ``docs/standards_check.md`` item 50); ver :meth:`inference_stats`.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import Field

from vektorran.core import registry
from vektorran.core.interfaces import Allocation, SlotContext, SlotReport, SystemInfo
from vektorran.core.registry import register
from vektorran.mac.proportional_fair import ProportionalFair
from vektorran.rl.materialize import Materializer
from vektorran.rl.view import CellView, auto_u_max, cell_view


def _spec(x: Any, default: str) -> tuple[str, dict[str, Any]]:
    if x is None:
        return default, {}
    if isinstance(x, str):
        return x, {}
    return str(x["name"]), dict(x.get("params") or {})


def sidecar_path(model_path: str | Path) -> Path:
    """JSON file written next to the model by ``to_onnx`` (observation/action/u_max).

    PT-BR: Arquivo JSON escrito ao lado do modelo por ``to_onnx`` (observation/action/u_max).
    """
    return Path(str(model_path) + ".json")


@register(
    "scheduler",
    "onnx",
    summary="Trained RL policy (ONNX actor) run with ONNX Runtime as a scheduler; PF without a model.",
    description=(
        "model_path: .onnx exported by vektorran.rl.export.to_onnx (its JSON sidecar gives observation, action "
        "and u_max; explicit parameters override). cells: controlled cells (None = all); others use PF. "
        "ue_slots: 'sorted' or 'persistent' UE slot assignment, as in training (rl.md §2.1; default: sidecar, "
        "else 'sorted'); the previous view of every cell is kept between slots. Per-slot "
        "inference time is measured against inference_budget_us (default 0.2·slot) — inference_stats()."
    ),
    references=["docs/specs/rl.md §9", "ONNX Runtime, https://onnxruntime.ai"],
    status="tested",
    author="VektorRAN contributors",
    requires_extra="onnx",
    summary_pt="Política de RL treinada (ator ONNX) executada com ONNX Runtime como escalonador; PF sem modelo.",
)
class OnnxScheduler(ProportionalFair):
    class Params(ProportionalFair.Params):
        model_path: str | None = Field(
            None,
            description="Path of the .onnx actor (None = PF).",
            json_schema_extra={"description_pt": "Caminho do ator .onnx (None = PF)."},
        )
        observation: Any = Field(
            None,
            description="Observation spec (name or {name, params}); default: sidecar.",
            json_schema_extra={
                "description_pt": "Especificação da observação (nome ou {name, params}); padrão: sidecar."
            },
        )
        action: Any = Field(
            None,
            description="Action spec (name or {name, params}); default: sidecar.",
            json_schema_extra={"description_pt": "Especificação da ação (nome ou {name, params}); padrão: sidecar."},
        )
        u_max: int | None = Field(
            None,
            ge=1,
            description="UE slots per cell; default: sidecar or 2·U/C.",
            json_schema_extra={"description_pt": "Slots de UE por célula; padrão: sidecar ou 2·U/C."},
        )
        cells: list[int] | None = Field(
            None,
            description="Controlled cells (None = all).",
            json_schema_extra={"description_pt": "Células controladas (None = todas)."},
        )
        inference_budget_us: float | None = Field(
            None,
            gt=0,
            description="Per-slot inference budget (None = 0.2·slot).",
            json_schema_extra={"description_pt": "Orçamento de inferência por slot (None = 0.2·slot).", "unit": "us"},
        )
        threads: int = Field(
            1,
            ge=1,
            description="ONNX Runtime intra-op threads.",
            json_schema_extra={"description_pt": "Threads intra-op do ONNX Runtime."},
        )
        ue_slots: str | None = Field(
            None,
            description="UE slot assignment 'sorted' / 'persistent' (None = sidecar, else 'sorted').",
            json_schema_extra={
                "description_pt": (
                    "Atribuição de slots de UE 'sorted' / 'persistent' (None = sidecar, senão 'sorted')."
                )
            },
        )

    params: Params
    #: ``allocate`` is overridden by the policy: O-RAN-style UE weights and parameter changes would not apply.
    # PT: ``allocate`` é substituído pela política: pesos por UE e mudanças de parâmetros no estilo O-RAN não
    # PT: teriam efeito.
    supports_ue_weight = False
    runtime_params = frozenset()

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        p = self.params
        self.times_us: list[float] = []
        self._last: SlotReport | None = None
        self._sess = None
        self._warned = False
        self._prev: dict[int, CellView] = {}  # last view per cell (ue_slots='persistent')
        # PT: última visão por célula (ue_slots='persistent')
        self.ue_slots = "sorted"
        self.budget_us = p.inference_budget_us or 0.2 * info.slot_duration_s * 1e6
        if p.model_path is None:
            return
        meta: dict[str, Any] = {}
        sc = sidecar_path(p.model_path)
        if sc.exists():
            meta = json.loads(sc.read_text(encoding="utf-8"))
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise registry.MissingExtraError("onnx", "onnxruntime") from exc
        so = ort.SessionOptions()
        so.intra_op_num_threads = p.threads
        so.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(p.model_path), so, providers=["CPUExecutionProvider"])
        self._in = self._sess.get_inputs()[0].name
        self.u_max = int(p.u_max or meta.get("u_max") or auto_u_max(info))
        self.ue_slots = str(p.ue_slots or meta.get("ue_slots") or "sorted")
        if self.ue_slots not in ("sorted", "persistent"):
            raise ValueError(f"onnx scheduler: ue_slots must be 'sorted' or 'persistent', got {self.ue_slots!r}")
        on, op = _spec(p.observation if p.observation is not None else meta.get("observation"), "ue_features")
        an, ap = _spec(p.action if p.action is not None else meta.get("action"), "scores")
        # RL components take the optional ``view`` keyword, outside the Observation/Action Protocols
        # PT: componentes de RL recebem a palavra-chave opcional ``view``, fora dos Protocols Observation/Action
        self.obs: Any = registry.create("observation", on, {**op, "u_max": self.u_max})
        self.act: Any = registry.create("action", an, {**ap, "u_max": self.u_max})
        for c in (self.obs, self.act):
            if self.layout is not None:
                c.bind(self.layout)
            c.reset(info)
        self._mat = Materializer()
        self._mat.reset(info)

    def observe(self, report: SlotReport) -> None:
        self._last = report
        if self._sess is not None:
            self.act.observe(report)

    # mypy: no ``cells`` keyword on purpose: allocate_cells() reads the signature and runs a full allocate
    # PT: mypy: sem a palavra-chave ``cells`` de propósito: allocate_cells() lê a assinatura e executa um allocate
    # PT: completo
    def allocate(self, ctx: SlotContext) -> Allocation:  # type: ignore[override]
        if self._sess is None:
            return super().allocate(ctx)
        info = ctx.info
        cells = list(range(info.n_cells)) if self.params.cells is None else list(self.params.cells)
        base = super().allocate(ctx) if len(cells) < info.n_cells else None
        views = [cell_view(ctx.serving_cell, c, self.u_max, self._prev.get(c)) for c in cells]
        if self.ue_slots == "persistent":
            self._prev = {v.cell: v for v in views}
        obs = np.stack([np.asarray(self.obs.observe(ctx, self._last, view=v), dtype=np.float32) for v in views])
        t0 = time.perf_counter()
        out = self._sess.run(None, {self._in: obs})[0]
        dt = (time.perf_counter() - t0) * 1e6
        self.times_us.append(dt)
        if not self._warned and len(self.times_us) >= 100 and np.percentile(self.times_us, 99) > self.budget_us:
            self._warned = True
            warnings.warn(
                f"onnx scheduler: p99 inference time {np.percentile(self.times_us, 99):.1f} µs exceeds the "
                f"per-TTI budget {self.budget_us:.1f} µs",
                RuntimeWarning,
                stacklevel=2,
            )
        decisions = [self.act.to_scheduler(out[i], ctx, view=v) for i, v in enumerate(views)]
        return self._mat.allocate_decisions(ctx, decisions, base)

    def inference_stats(self) -> dict[str, float]:
        """p50/p99/max per-slot inference time (µs), the budget and the fraction over budget.

        PT-BR: Tempo de inferência por slot p50/p99/máx (µs), o orçamento e a fração acima do orçamento.
        """
        t = np.asarray(self.times_us, dtype=float)
        if t.size == 0:
            return {"n": 0.0, "budget_us": float(self.budget_us)}
        return {
            "n": float(t.size),
            "p50_us": float(np.percentile(t, 50)),
            "p99_us": float(np.percentile(t, 99)),
            "max_us": float(t.max()),
            "budget_us": float(self.budget_us),
            "over_budget": float(np.mean(t > self.budget_us)),
        }
