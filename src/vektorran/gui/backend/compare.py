"""Scheduler comparison on the same scenario and seed (common random numbers) and its CSV export.

PT-BR: Comparação de escalonadores no mesmo cenário e com a mesma semente (números aleatórios comuns) e a sua
exportação em CSV.
"""

from __future__ import annotations

import csv
import io
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from vektorran.core.config import (
    ScenarioConfig,
    load_scenario,
)
from vektorran.gui.backend.tasks import Cancelled
from vektorran.gui.i18n import t as _t


# ============================================================================ compare / comparação
@dataclass
class CompareResult:
    scenario: str
    seed: int
    n_slots: int
    rows: list[dict[str, Any]]
    ue_tput_mbps: dict[str, np.ndarray]
    eff_sinr_db: dict[str, np.ndarray]
    errors: dict[str, str] = field(default_factory=dict)

    @property
    def metric_keys(self) -> list[str]:
        keys: list[str] = []
        for r in self.rows:
            keys += [k for k in r if k not in keys and k != "scheduler"]
        return keys


def compare_schedulers(
    scenario: str | Path | Mapping[str, Any] | ScenarioConfig,
    schedulers: list[str],
    n_slots: int | None = None,
    seed: int | None = None,
    scheduler_params: Mapping[str, Mapping[str, Any]] | None = None,
    progress: Callable[[float, str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    lang: str | None = None,
) -> CompareResult:
    """Run the same scenario and seed with each scheduler (common random numbers: the
    deployment, channel and traffic streams are identical across runs). A scheduler that
    fails is reported in ``errors`` and skipped. ``lang`` is the language of the progress messages.

    PT-BR: Executa o mesmo cenário, com a mesma semente, para cada escalonador (números aleatórios comuns: as sequências
    aleatórias de implantação, canal e tráfego são idênticas em todas as execuções). Um escalonador que falha é
    registrado em ``errors`` e ignorado.
    ``lang`` define o idioma das mensagens de progresso.
    """
    from vektorran.core.engine import Simulator

    base = load_scenario(scenario if not isinstance(scenario, Path) else str(scenario), {"results.record": False})
    n = int(n_slots or base.simulation.n_slots)
    s_used = base.simulation.seed if seed is None else int(seed)
    rows, tput, eff, errors = [], {}, {}, {}
    total = max(len(schedulers) * n, 1)
    done = 0
    for name in schedulers:
        if cancelled is not None and cancelled():
            raise Cancelled()
        params = dict((scheduler_params or {}).get(name, {}))
        try:
            cfg = base.with_overrides({"mac.scheduler": {"name": name, "params": params} if params else name})
            sim = Simulator(cfg, seed=s_used)
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
            done += n
            continue
        bits = np.zeros(sim.info.n_ues)
        es, en = np.zeros(sim.info.n_ues), np.zeros(sim.info.n_ues)
        t0 = time.perf_counter()
        try:
            for i in range(n):
                if cancelled is not None and cancelled():
                    raise Cancelled()
                rep = sim.step()
                bits += rep.ue["served_bits"]
                e = np.asarray(rep.ue["sinr_eff_db"], dtype=float)
                ok = np.asarray(rep.ue["scheduled"], dtype=bool) & np.isfinite(e)
                es[ok] += e[ok]
                en[ok] += 1
                done += 1
                if progress is not None and (i % 10 == 0 or i == n - 1):
                    progress(done / total, _t("be.cmp_progress", lang, name=name, slot=i + 1, n_slots=n))
        except Cancelled:
            raise
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
            done += n - i - 1
            continue
        wall = time.perf_counter() - t0
        rows.append({"scheduler": name, **sim.summary(), "wall_s": wall})
        tput[name] = bits / (n * sim.info.slot_duration_s) / 1e6
        with np.errstate(invalid="ignore", divide="ignore"):
            eff[name] = np.where(en > 0, es / np.maximum(en, 1), np.nan)
    if progress is not None:
        progress(1.0, _t("be.cmp_done", lang))
    return CompareResult(
        scenario=base.name, seed=s_used, n_slots=n, rows=rows, ue_tput_mbps=tput, eff_sinr_db=eff, errors=errors
    )


def compare_to_csv(result: CompareResult | list[dict[str, Any]], path: str | Path | None = None) -> str:
    """CSV text of the comparison table (also written to ``path`` when given).

    PT-BR: Texto CSV da tabela de comparação (também gravado em ``path``, se informado).
    """
    rows = result.rows if isinstance(result, CompareResult) else result
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=keys, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    text = buf.getvalue()
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return text
