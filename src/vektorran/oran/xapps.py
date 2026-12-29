"""Built-in xApps (kind ``xapp``, ``docs/specs/oran.md`` §6): simple rule-based baselines.

* ``xapp/slice_delay_balancer`` — per cell, moves a step of PRB share from the slice with the lowest delay
  pressure to the slice whose head-of-line delay is closest to (or above) its delay budget; when no slice is
  under pressure the shares relax back towards their initial values. Needs ``slicing.allocator: external``.
  The xApp keeps its own copy of the shares it commanded and does not read ``prb_quota`` back: with a control
  delay the report still shows the old quota, and another xApp or external code that also sets shares makes
  the two drift apart (run it as the only quota controller).
* ``xapp/pf_fairness_tuner`` — tunes the exponent β of the proportional-fair scheduler(s) so that the Jain index
  of the active UEs' throughputs stays near a target (larger β = fairer).

PT-BR: xApps embutidos (kind ``xapp``, ``docs/specs/oran.md`` §6): referências simples baseadas em regras.

* ``xapp/slice_delay_balancer`` — em cada célula, transfere um passo de fração de PRBs da fatia com a menor pressão
  de atraso para a fatia cujo atraso de cabeça de fila (HOL) está mais próximo do (ou acima do) seu orçamento de
  atraso; quando nenhuma fatia está sob pressão, as frações voltam gradualmente aos valores iniciais. Exige
  ``slicing.allocator: external``. O xApp mantém a sua própria cópia das frações que comandou e não relê
  ``prb_quota``: com atraso de controle o relatório ainda mostra a cota anterior, e outro xApp ou código externo
  que também altere as frações faz as duas divergirem (use-o como o único controlador de cotas).
* ``xapp/pf_fairness_tuner`` — ajusta o expoente β do(s) escalonador(es) proportional fair para que o índice de
  Jain das vazões dos UEs ativos fique próximo de uma meta (β maior = mais justo).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from vektorran.core.registry import register
from vektorran.oran.model import (
    E2NodeInfo,
    KpmReport,
    KpmSubscription,
    RcControl,
    SchedulerParamsControl,
    SliceQuotaControl,
)
from vektorran.oran.xapp import XApp, report_levels

__all__ = ["PfFairnessTuner", "SliceDelayBalancer"]

_REF = "docs/specs/oran.md §6 (O-RAN-style xApp, rule-based baseline)"


@register(
    "xapp",
    "slice_delay_balancer",
    summary="Rule-based xApp: shifts slice PRB shares towards the slice whose HOL delay nears its budget.",
    references=[_REF],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"period_ms": 20.0, "step": 0.1}, {"period_slots": 40, "granularity_slots": 10, "target": 0.5}],
    summary_pt=(
        "xApp baseada em regras: desloca frações de PRB para a fatia cujo atraso HOL se aproxima do seu orçamento."
    ),
)
class SliceDelayBalancer(XApp):
    """Delay-driven slice-share rebalancing (module docstring).

    PT-BR: Rebalanceamento das frações das fatias guiado pelo atraso (docstring do módulo).
    """

    class Params(XApp.Params):
        levels: list[Literal["cell", "slice", "ue"]] = Field(
            default_factory=lambda: report_levels("slice"),
            min_length=1,
            description="Report levels.",
            json_schema_extra={"description_pt": "Níveis de relatório."},
        )
        step: float = Field(
            0.05,
            gt=0,
            le=0.5,
            description="Share moved per control period.",
            json_schema_extra={"description_pt": "Fração deslocada por período de controle."},
        )
        target: float = Field(
            0.8,
            gt=0,
            description="Pressure (delay / budget) above which a slice is served.",
            json_schema_extra={"description_pt": "Pressão (atraso / orçamento) acima da qual uma fatia é atendida."},
        )
        min_share: float = Field(
            0.05,
            ge=0,
            lt=0.5,
            description="No slice share goes below this value.",
            json_schema_extra={"description_pt": "Nenhuma fração de fatia fica abaixo deste valor."},
        )
        delay: Literal["hol_delay_max_s", "hol_delay_s"] = Field(
            "hol_delay_max_s",
            description="Delay measurement of the pressure (maximum or mean HOL delay).",
            json_schema_extra={"description_pt": "Medida de atraso da pressão (atraso HOL máximo ou médio)."},
        )

    params: Params

    def start(self, node: E2NodeInfo) -> list[KpmSubscription]:
        if not node.supports("slice_quota"):
            raise ValueError("xapp/slice_delay_balancer needs RAN slicing with slicing.allocator: external")
        subs = super().start(node)
        init = np.asarray(node.slice_initial_shares, dtype=float)
        init = init / init.sum() if init.sum() > 0 else np.full(node.n_slices, 1.0 / node.n_slices)
        self.initial = np.maximum(init, self.params.min_share)
        self.initial /= self.initial.sum()
        self.shares = np.tile(self.initial, (node.n_cells, 1))
        self.budget = np.asarray(node.slice_delay_budget_s, dtype=float)
        self._changed: list[int] = []
        # only the cells of the subscribed E2 node(s) (every cell by default)
        # PT: só as células do(s) nó(s) E2 assinado(s) (todas por padrão)
        self.cells = self.node.scope_cells
        return subs

    def on_report(self, report: KpmReport) -> None:
        p = self.params
        m = report.mean("slice")
        delay = np.asarray(m[p.delay], dtype=float)
        active = np.asarray(m["active_ues"], dtype=float) > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            pressure = np.where(np.isfinite(self.budget)[None, :], delay / self.budget[None, :], 0.0)
        pressure = np.where(active, pressure, 0.0)
        self._changed = []
        for c in self.cells:
            sh, pr = self.shares[c], pressure[c]
            hot = int(np.argmax(pr))
            old = sh.copy()
            if pr[hot] > p.target:
                donors = [s for s in np.argsort(pr, kind="stable") if s != hot and sh[s] > p.min_share + 1e-12]
                if donors:
                    d = int(donors[0])
                    move = min(p.step, sh[d] - p.min_share)
                    sh[d] -= move
                    sh[hot] += move
            elif pr.max() < 0.5 * p.target:  # relax towards the initial shares / PT: volta às frações iniciais
                diff = self.initial - sh
                sh += np.clip(diff, -p.step / 2, p.step / 2)
                sh /= sh.sum()
            if not np.allclose(sh, old, atol=1e-12):
                self._changed.append(c)

    def control(self) -> list[RcControl]:
        return [SliceQuotaControl(tuple(float(x) for x in self.shares[c]), cell=c) for c in self._changed]


@register(
    "xapp",
    "pf_fairness_tuner",
    summary="Rule-based xApp: tunes the PF exponent beta to keep the Jain index of UE throughputs near a target.",
    references=[_REF, "R. Jain, D. Chiu, W. Hawe, DEC-TR-301 (1984), fairness index"],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"period_ms": 50.0, "target_jain": 0.7}],
    summary_pt=(
        "xApp baseada em regras: ajusta o expoente beta do PF para manter o "
        "índice de Jain das vazões dos UEs perto de um alvo."
    ),
)
class PfFairnessTuner(XApp):
    """Fairness-driven tuning of the PF exponent β (module docstring).

    PT-BR: Ajuste do expoente β do PF guiado pela justiça (docstring do módulo).
    """

    class Params(XApp.Params):
        levels: list[Literal["cell", "slice", "ue"]] = Field(
            default_factory=lambda: report_levels("ue"),
            min_length=1,
            description="Report levels.",
            json_schema_extra={"description_pt": "Níveis de relatório."},
        )
        target_jain: float = Field(
            0.6,
            gt=0,
            le=1,
            description="Target Jain index of the UE throughputs.",
            json_schema_extra={"description_pt": "Índice de Jain alvo das vazões dos UEs."},
        )
        band: float = Field(
            0.05,
            ge=0,
            description="Dead band around the target.",
            json_schema_extra={"description_pt": "Banda morta em torno do alvo."},
        )
        step: float = Field(
            0.25,
            gt=0,
            description="Change of beta per control period.",
            json_schema_extra={"description_pt": "Variação de beta por período de controle."},
        )
        beta_min: float = Field(
            0.5, ge=0, description="Lowest beta.", json_schema_extra={"description_pt": "Menor beta."}
        )
        beta_max: float = Field(
            4.0, gt=0, description="Highest beta.", json_schema_extra={"description_pt": "Maior beta."}
        )

        @model_validator(mode="after")
        def _beta_range(self) -> PfFairnessTuner.Params:
            if self.beta_min > self.beta_max:
                raise ValueError(f"beta_min ({self.beta_min}) must not exceed beta_max ({self.beta_max})")
            return self

    params: Params

    def start(self, node: E2NodeInfo) -> list[KpmSubscription]:
        subs = super().start(node)
        if not self.node.full_scope:
            raise ValueError("xapp/pf_fairness_tuner changes a RAN-wide parameter: subscribe to every E2 node")
        ok = node.supports("scheduler_params") and all("beta" in s.params for s in node.schedulers.values())
        if not ok:
            raise ValueError("xapp/pf_fairness_tuner needs proportional-fair schedulers (parameter beta)")
        first = next(iter(node.schedulers.values()))
        self.beta = float(first.params["beta"])
        self._send = False
        self.jain = float("nan")
        return subs

    def on_report(self, report: KpmReport) -> None:
        p = self.params
        ue = report.level("ue")
        x = np.nan_to_num(np.asarray(report.mean("ue")["thp_bps"], dtype=float))
        # Jain over the UEs active in the window (idle UEs would count as starved).
        # PT: Jain sobre os UEs ativos na janela (UEs ociosos contariam como privados de recurso).
        w = report.weights.get("ue", {}).get("hol_delay_s")
        if w is not None:
            act = np.asarray(w, dtype=float).sum(axis=0) > 0
        else:
            act = np.asarray(ue.get("buffer_bits", np.ones_like(x)), dtype=float).max(axis=0) > 0
        x = x[act | (x > 0)]
        den = x.size * float(np.sum(x**2))
        self.jain = float(np.sum(x) ** 2 / den) if den > 0 else 1.0
        new = self.beta
        if self.jain < p.target_jain - p.band:
            new = min(self.beta + p.step, p.beta_max)
        elif self.jain > p.target_jain + p.band:
            new = max(self.beta - p.step, p.beta_min)
        self._send = new != self.beta
        self.beta = new

    def control(self) -> list[RcControl]:
        return [SchedulerParamsControl({"beta": self.beta})] if self._send else []
