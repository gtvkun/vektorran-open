"""CSI-prediction datasets (``docs/specs/csi_prediction.md`` §6).

:func:`generate_dataset` runs a scenario once per (UE speed, seed) with its CSI model wrapped
in ``csi/predictive`` (``record: true``) and writes one ``.npz`` per run (format
``vektorran-csi-v1``), skipping runs that already exist (resumable):

==================  ============================================================
key                 content
==================  ============================================================
``ev_slot``         [E] slot at which each report was delivered to the gNB
``ev_ue``           [E] UE of the report
``ev_t_meas``       [E] measurement slot (report age at use = slot − t_meas)
``ev_x``            [E,F] reported features (float32)
``truth``           [T,U,F] fresh report of every UE at every recorded slot
``truth_valid``     [T,U] the UE had a valid report at that slot
``truth_slot``      [T] slot of each truth row
``meta``            JSON: scenario, speed, seed, features, delay, period, μ...
==================  ============================================================

The speed sets the Doppler of the fading model (``channel.fading.params.speed_kmh``, i.e.
fast-fading aging only, positions unchanged) unless ``speed_mode="mobility"`` (the UEs move
in straight lines at that speed; large-scale changes included). :func:`load_csi_dataset`
returns :class:`CsiRun` objects; :func:`replay` feeds the reports to any predictor in
delivery order (the same API as in the simulator) and calls back after each delivery.

PT-BR: Conjuntos de dados de predição de CSI (``docs/specs/csi_prediction.md`` §6).

:func:`generate_dataset` executa um cenário uma vez por (velocidade do UE, semente) com o seu modelo de CSI envolvido
em ``csi/predictive`` (``record: true``) e grava um ``.npz`` por execução (formato ``vektorran-csi-v1``, chaves na
tabela acima: slot de entrega, UE, slot de medição e atributos de cada relatório; verdade fresca de todo UE em todo slot
gravado, máscara de validade, slots e metadados JSON), pulando as execuções que já existem (retomável).

A velocidade define o Doppler do modelo de desvanecimento (``channel.fading.params.speed_kmh``, ou seja, apenas o
envelhecimento do desvanecimento rápido, posições inalteradas), a menos que ``speed_mode="mobility"`` (os UEs se
movem em linha reta nessa velocidade; com variações de larga escala). :func:`load_csi_dataset` retorna objetos
:class:`CsiRun`; :func:`replay` entrega os relatórios a qualquer preditor na ordem de entrega (a mesma API do simulador)
e chama de volta depois de cada entrega.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from vektorran.phy.csi_predict import PredictiveCsi

__all__ = ["FORMAT", "CsiRun", "generate_dataset", "load_csi_dataset", "replay", "run_file_name"]

FORMAT = "vektorran-csi-v1"


@dataclass
class CsiRun:
    """One recorded run (see the module table).

    PT-BR: Uma execução gravada (ver a tabela do módulo).
    """

    ev_slot: np.ndarray
    ev_ue: np.ndarray
    ev_t_meas: np.ndarray
    ev_x: np.ndarray
    truth: np.ndarray
    truth_valid: np.ndarray
    truth_slot: np.ndarray
    meta: dict[str, Any]

    @property
    def n_ues(self) -> int:
        return int(self.truth.shape[1])

    @property
    def features(self) -> list[str]:
        return list(self.meta.get("features", []))

    def truth_at(self, slots: np.ndarray, ue: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Truth rows [K,F] at ``slots`` [K] for ``ue`` [K] and a mask [K] (slot recorded and
        UE valid).

        PT-BR: Linhas de verdade [K,F] nos ``slots`` [K] para ``ue`` [K] e uma máscara [K] (slot gravado e UE
        válido).
        """
        s0 = int(self.truth_slot[0]) if self.truth_slot.size else 0
        row = np.asarray(slots, dtype=np.int64) - s0
        ok = (row >= 0) & (row < self.truth.shape[0])
        r = np.where(ok, row, 0)
        ok &= self.truth_valid[r, ue]
        return self.truth[r, ue].astype(np.float64), ok


def run_file_name(scenario: str, speed_kmh: float, seed: int) -> str:
    stem = Path(str(scenario)).stem
    return f"{stem}_v{speed_kmh:g}_s{seed}.npz"


def _job(args: tuple[Any, ...]) -> str:
    scenario, speed, seed, n_slots, overrides, speed_mode, out = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from vektorran.core.config import load_scenario
    from vektorran.core.engine import Simulator

    cfg0 = load_scenario(scenario, dict(overrides or {}))
    csi = cfg0.phy.csi
    base = {"name": csi.name, "params": dict(csi.params)}
    if csi.name == "predictive":
        base = dict(csi.params.get("base") or {"name": "cqi", "params": {}})
    ov: dict[str, Any] = dict(overrides or {})
    ov.update(
        {
            "simulation.n_slots": int(n_slots),
            "simulation.seed": int(seed),
            "phy.csi": {"name": "predictive", "params": {"base": base, "record": True}},
        }
    )
    if speed_mode == "doppler":
        ov["channel.fading.params.speed_kmh"] = float(speed)
    else:
        ov["mobility"] = {"name": "linear", "params": {"speed_dist": "fixed", "speed_kmh": float(speed)}}
    cfg = load_scenario(scenario, ov)
    sim = Simulator(cfg)
    sim.reset()
    sim.run()
    csi_c = cast("PredictiveCsi", sim.csi)
    rec = csi_c.export_record()
    base_c = csi_c.base
    info = sim.info
    meta = {
        "format": FORMAT,
        "scenario": str(scenario),
        "speed_kmh": float(speed),
        "speed_mode": speed_mode,
        "seed": int(seed),
        "n_slots": int(n_slots),
        "features": rec.pop("features"),
        "base_csi": base,
        "delay_slots": int(getattr(base_c, "_delay", getattr(base_c.params, "delay_slots", 0) or 0)),
        "period_slots": int(getattr(base_c, "_period", getattr(base_c.params, "period_slots", 1))),
        "numerology": int(info.numerology),
        "slot_s": float(info.slot_duration_s),
        "fc_hz": float(info.fc_hz),
        "n_ues": int(info.n_ues),
    }
    path = Path(out)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **rec, meta=np.asarray(json.dumps(meta)))
    tmp.replace(path)
    return str(path)


def generate_dataset(
    scenario: str | Path,
    speeds_kmh: Iterable[float],
    out_dir: str | Path,
    *,
    seeds: Iterable[int] = (1,),
    n_slots: int = 2000,
    overrides: Mapping[str, Any] | None = None,
    speed_mode: str = "doppler",
    workers: int = 1,
    progress: Callable[[str], Any] | None = None,
) -> list[Path]:
    """Generate (or complete) a dataset; returns the run files (existing ones are kept).

    PT-BR: Gera (ou completa) um conjunto de dados; retorna os arquivos das execuções (os existentes são mantidos).
    """
    if speed_mode not in ("doppler", "mobility"):
        raise ValueError("speed_mode must be 'doppler' or 'mobility'")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs, files = [], []
    for v in speeds_kmh:
        for s in seeds:
            f = out / run_file_name(str(scenario), float(v), int(s))
            files.append(f)
            if f.exists():
                if progress:
                    progress(f"skip (exists) {f.name}")
                continue
            jobs.append((str(scenario), float(v), int(s), int(n_slots), dict(overrides or {}), speed_mode, str(f)))
    if workers <= 1 or len(jobs) <= 1:
        for j in jobs:
            done = _job(j)
            if progress:
                progress(f"wrote {Path(done).name}")
    else:
        with ProcessPoolExecutor(max_workers=int(workers)) as ex:
            for done in ex.map(_job, jobs):
                if progress:
                    progress(f"wrote {Path(done).name}")
    return files


def load_csi_dataset(path: str | Path | Sequence[str | Path]) -> list[CsiRun]:
    """Load one run file, every ``*.npz`` of a folder, or a list of files.

    PT-BR: Carrega um arquivo de execução, todo ``*.npz`` de uma pasta ou uma lista de arquivos.
    """
    if isinstance(path, (str, Path)):
        p = Path(path)
        paths = sorted(p.glob("*.npz")) if p.is_dir() else [p]
    else:
        paths = [Path(x) for x in path]
    paths = [p for p in paths if not p.name.endswith(".tmp.npz")]
    runs = []
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        meta = json.loads(str(d.pop("meta")))
        if meta.get("format") != FORMAT:
            continue
        meta["file"] = str(p)
        runs.append(CsiRun(meta=meta, **{k: d[k] for k in CsiRun.__dataclass_fields__ if k != "meta"}))
    if not runs:
        raise FileNotFoundError(f"no {FORMAT} run files in {path}")
    return runs


def replay(run: CsiRun, predictor: Any, on_delivery: Callable[[int, np.ndarray, np.ndarray], Any]) -> None:
    """Feed the reports of ``run`` to ``predictor`` (``reset`` with the run size first) in
    delivery order; after each delivery slot call ``on_delivery(slot, ue, t_meas)``.

    PT-BR: Entrega os relatórios de ``run`` ao ``predictor`` (antes ``reset`` com o tamanho da execução) na ordem de
    entrega; depois de cada slot de entrega chama ``on_delivery(slot, ue, t_meas)``.
    """
    from vektorran.testing.fixtures import make_info

    info = make_info(n_ues=run.n_ues, numerology=int(run.meta.get("numerology", 1)))
    predictor.reset(info)
    order = np.argsort(run.ev_slot, kind="stable")
    sl = run.ev_slot[order]
    cuts = np.flatnonzero(np.diff(sl)) + 1
    for idx in np.split(order, cuts):
        if idx.size == 0:
            continue
        ue, tm = run.ev_ue[idx], run.ev_t_meas[idx]
        predictor.update(ue, tm, run.ev_x[idx].astype(np.float64))
        on_delivery(int(run.ev_slot[idx[0]]), ue, tm)
