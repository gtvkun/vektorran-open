"""Background work: :class:`Task` (cancellable, with progress) and :class:`RunJob` (one simulation run
with live snapshots and the layout).

PT-BR: Trabalho em segundo plano: :class:`Task` (cancelável, com progresso) e :class:`RunJob` (uma execução
da simulação, com estado ao vivo e posicionamento).
"""

from __future__ import annotations

import threading
import time
import traceback
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from vektorran.core.config import (
    ScenarioConfig,
)


# ========================================================================== background tasks / tarefas em segundo plano
class Cancelled(Exception):
    """Raised inside a task when cancellation was requested.

    PT-BR: Levantada dentro de uma tarefa quando o cancelamento foi pedido.
    """


class Task:
    """Run ``fn(progress, cancelled)`` in a daemon thread.

    ``progress(fraction, message)`` updates :attr:`fraction`/:attr:`message`;
    ``cancelled()`` returns True once :meth:`cancel` was called (the function should then
    stop, e.g. by raising :class:`Cancelled`). States: ``idle, running, done, cancelled, error``.

    PT-BR: Executa ``fn(progress, cancelled)`` em uma thread daemon.

    ``progress(fraction, message)`` atualiza :attr:`fraction`/:attr:`message`; ``cancelled()`` devolve True depois
    que :meth:`cancel` foi chamado (a função deve então parar, por exemplo, levantando :class:`Cancelled`). Estados:
    ``idle, running, done, cancelled, error``.
    """

    def __init__(self, fn: Callable[[Callable[[float, str], None], Callable[[], bool]], Any]):
        self.fn = fn
        self.state = "idle"
        self.fraction = 0.0
        self.message = ""
        self.result: Any = None
        self.error = ""
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None

    def _progress(self, fraction: float, message: str = "") -> None:
        self.fraction = float(min(max(fraction, 0.0), 1.0))
        self.message = message

    def _run(self) -> None:
        try:
            self.result = self.fn(self._progress, self._cancel.is_set)
            self.state = "cancelled" if self._cancel.is_set() else "done"
        except Cancelled:
            self.state = "cancelled"
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            self.state = "error"

    def start(self) -> Task:
        if self.state == "running":
            raise RuntimeError("task already running")
        self.state = "running"
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def cancel(self) -> None:
        self._cancel.set()

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    @property
    def running(self) -> bool:
        return self.state == "running"


class RunJob:
    """A scenario run in a background thread with live statistics.

    Usage: ``job = RunJob("minimal", n_slots=200).start()``; poll :meth:`snapshot` and
    :meth:`layout`; :meth:`cancel` stops after the current slot (partial results are kept);
    :attr:`results` is the :class:`~vektorran.core.results.Results` at the end.

    PT-BR: Uma execução de cenário em uma thread em segundo plano, com estatísticas ao vivo.

    Uso: ``job = RunJob("minimal", n_slots=200).start()``; consulte :meth:`snapshot` e :meth:`layout`;
    :meth:`cancel` para após o slot atual (os resultados parciais são mantidos); :attr:`results` é o
    :class:`~vektorran.core.results.Results` ao final.
    """

    def __init__(
        self,
        scenario: str | Path | Mapping[str, Any] | ScenarioConfig,
        n_slots: int | None = None,
        seed: int | None = None,
        overrides: Mapping[str, Any] | None = None,
        record: bool = True,
    ):
        self.scenario = scenario
        self.n_slots_req = n_slots
        self.seed = seed
        self.overrides = dict(overrides or {})
        self.overrides.setdefault("results.record", bool(record))
        self.sim: Any = None
        self.results: Any = None
        self.n_slots = int(n_slots or 0)
        self.slot = 0
        self.state = "idle"
        self.error = ""
        self.wall_s = 0.0
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._cell_tput: list[np.ndarray] = []
        self._nack: list[float] = []
        self._bits: np.ndarray | None = None
        self._eff_sum: np.ndarray | None = None
        self._eff_n: np.ndarray | None = None
        self._wb: np.ndarray | None = None
        self._serving: np.ndarray | None = None
        self._ue_pos: np.ndarray | None = None

    # ------------------------------------------------------------------ control / controle
    def start(self) -> RunJob:
        if self.state in ("building", "running"):
            raise RuntimeError("run already in progress")
        self.state = "building"
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def run_sync(self) -> RunJob:
        """Run in the calling thread (tests, scripts).

        PT-BR: Executa na thread chamadora (testes, scripts).
        """
        self.state = "building"
        self._run()
        return self

    def cancel(self) -> None:
        self._cancel.set()

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    @property
    def done(self) -> bool:
        return self.state in ("done", "cancelled", "error")

    @property
    def fraction(self) -> float:
        return self.slot / self.n_slots if self.n_slots else 0.0

    # ------------------------------------------------------------------ worker
    def _run(self) -> None:
        from vektorran.core.engine import Simulator

        t0 = time.perf_counter()
        try:
            sim = Simulator(self.scenario, seed=self.seed, overrides=self.overrides)
            self.sim = sim
            n = int(self.n_slots_req or sim.config.simulation.n_slots)
            info = sim.info
            with self._lock:
                self.n_slots = n
                self._bits = np.zeros(info.n_ues)
                self._eff_sum = np.zeros(info.n_ues)
                self._eff_n = np.zeros(info.n_ues)
                self._wb = np.asarray(sim.wideband_sinr_db, dtype=float).copy()
                self._serving = np.asarray(sim.ues.serving_cell).copy()
                self._ue_pos = np.asarray(sim.ues.pos_m).copy()
            self.state = "running"
            dt = info.slot_duration_s
            for _ in range(n):
                if self._cancel.is_set():
                    break
                rep = sim.step()
                ue = rep.ue
                sched = np.asarray(ue["scheduled"], dtype=bool)
                eff = np.asarray(ue["sinr_eff_db"], dtype=float)
                ok = sched & np.isfinite(eff)
                nack = float(1.0 - np.asarray(ue["ack"], dtype=bool)[sched].mean()) if sched.any() else float("nan")
                with self._lock:
                    self._bits += np.asarray(ue["served_bits"], dtype=float)
                    self._eff_sum[ok] += eff[ok]
                    self._eff_n[ok] += 1
                    self._cell_tput.append(np.asarray(rep.cell["served_bits"], dtype=float) / dt / 1e6)
                    self._nack.append(nack)
                    self._wb = np.asarray(ue["wideband_sinr_db"], dtype=float).copy()
                    self._serving = np.asarray(ue["serving_cell"]).copy()
                    self._ue_pos = np.asarray(sim.ues.pos_m).copy()
                    self.slot = rep.slot + 1
            self.results = sim.results()
            self.state = "cancelled" if self._cancel.is_set() else "done"
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            self.state = "error"
        finally:
            self.wall_s = time.perf_counter() - t0

    # ------------------------------------------------------------------ views / visões
    def snapshot(self, window: int = 20) -> dict[str, Any]:
        """Live statistics: per-slot mean/total cell throughput (Mb/s, + moving average over
        ``window`` slots), per-slot NACK ratio of the scheduled UEs ("BLER"), per-UE
        throughput so far, wideband SINR and mean effective SINR per UE.

        PT-BR: Estatísticas ao vivo: vazão média/total por célula em cada slot (Mb/s, com média móvel sobre ``window``
        slots), fração de NACKs dos UEs escalonados em cada slot ("BLER"), vazão acumulada por UE, SINR de banda larga e
        SINR efetiva média por UE.
        """
        with self._lock:
            n = len(self._cell_tput)
            cell = np.stack(self._cell_tput) if n else np.zeros((0, 0))
            nack = np.asarray(self._nack, dtype=float)
            bits = None if self._bits is None else self._bits.copy()
            eff = None
            if self._eff_sum is not None and self._eff_n is not None:
                with np.errstate(invalid="ignore", divide="ignore"):
                    eff = np.where(self._eff_n > 0, self._eff_sum / np.maximum(self._eff_n, 1), np.nan)
            wb = None if self._wb is None else self._wb.copy()
        slots = np.arange(n)
        mean_cell = cell.mean(axis=1) if n else np.zeros(0)
        dt = self.sim.info.slot_duration_s if self.sim is not None else 1e-3
        ue_tput = bits / (max(n, 1) * dt) / 1e6 if bits is not None else np.zeros(0)
        return {
            "state": self.state,
            "slot": self.slot,
            "n_slots": self.n_slots,
            "slots": slots,
            "mean_cell_tput_mbps": mean_cell,
            "mean_cell_tput_mbps_ma": _moving_average(mean_cell, window),
            "total_tput_mbps": cell.sum(axis=1) if n else np.zeros(0),
            "bler": nack,
            "bler_ma": _moving_average(nack, window),
            "ue_tput_mbps": ue_tput,
            "wideband_sinr_db": wb if wb is not None else np.zeros(0),
            "eff_sinr_db": eff if eff is not None else np.zeros(0),
        }

    def layout(self) -> dict[str, Any] | None:
        """Cell/UE positions, sector azimuths and current serving cells (None before build).

        PT-BR: Posições de células/UEs, azimutes dos setores e células servidoras atuais (None antes da montagem da
        simulação).
        """
        sim = self.sim
        if sim is None or self._ue_pos is None:
            return None
        lay = sim.layout
        with self._lock:
            ue_pos = self._ue_pos.copy()
            serving = self._serving.copy() if self._serving is not None else None
        return layout_dict(lay.cell_pos_m, lay.cell_azimuth_deg, ue_pos, serving, lay.ue_indoor)

    def summary(self) -> dict[str, float]:
        if self.results is not None:
            return dict(self.results.summary)
        return {}

    def save(self, out_dir: str | Path, formats: tuple[str, ...] = ("netcdf",)) -> dict[str, Path]:
        if self.results is None:
            raise RuntimeError("no results yet")
        return self.results.save(out_dir, formats)


def layout_dict(
    cell_pos_m: np.ndarray,
    cell_azimuth_deg: np.ndarray,
    ue_pos_m: np.ndarray,
    serving: np.ndarray | None,
    ue_indoor: np.ndarray | None = None,
) -> dict[str, Any]:
    cp = np.asarray(cell_pos_m, dtype=float)
    up = np.asarray(ue_pos_m, dtype=float)
    out: dict[str, Any] = {
        "cell_x": cp[:, 0],
        "cell_y": cp[:, 1],
        "cell_azimuth_deg": np.asarray(cell_azimuth_deg, dtype=float),
        "ue_x": up[:, 0],
        "ue_y": up[:, 1],
        "serving": None if serving is None else np.asarray(serving, dtype=int),
        "ue_indoor": None if ue_indoor is None else np.asarray(ue_indoor, dtype=bool),
    }
    if serving is not None:
        s = np.asarray(serving, dtype=int)
        valid = (s >= 0) & (s < cp.shape[0])
        xs = [[float(cp[c, 0]), float(up[u, 0])] for u, c in enumerate(s) if valid[u]]
        ys = [[float(cp[c, 1]), float(up[u, 1])] for u, c in enumerate(s) if valid[u]]
        out["serving_xs"], out["serving_ys"] = xs, ys
    else:
        out["serving_xs"], out["serving_ys"] = [], []
    span = float(np.ptp(np.concatenate([cp[:, 0], up[:, 0]]))) if up.size else 1.0
    L = 0.06 * max(span, 1.0)
    az = np.deg2rad(out["cell_azimuth_deg"])
    out["boresight_xs"] = [[float(x), float(x + L * np.cos(a))] for x, a in zip(cp[:, 0], az, strict=True)]
    out["boresight_ys"] = [[float(y), float(y + L * np.sin(a))] for y, a in zip(cp[:, 1], az, strict=True)]
    return out


def _moving_average(x: np.ndarray, w: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.size == 0 or w <= 1:
        return x.copy()
    v = np.where(np.isfinite(x), x, 0.0)
    m = np.isfinite(x).astype(float)
    cs, cm = np.cumsum(np.insert(v, 0, 0.0)), np.cumsum(np.insert(m, 0, 0.0))
    idx = np.arange(1, x.size + 1)
    lo = np.maximum(idx - w, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (cs[idx] - cs[lo]) / (cm[idx] - cm[lo])
