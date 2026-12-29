"""Trajectories read from a CSV file (``mobility/trajectory``).

File format (header required, comma separated, ``#`` comment lines allowed)::

    t_s,ue,x_m,y_m[,z_m]
    0.0,0,-250.0,10.0
    10.0,0,250.0,10.0
    ...

* ``ue`` is the global UE index (0 … U−1); rows may be in any order. UEs without rows keep
  their deployment position (``missing="static"``) or raise (``missing="error"``).
* Between waypoints the position is interpolated linearly (``interpolation="linear"``; the
  velocity is the slope of the current segment) or held (``"hold"``: jumps, zero velocity).
* Before the first waypoint the UE stays at it; after the last one it holds
  (``after_end="hold"``) or the trajectory restarts (``"loop"``, period = last − first time).
* Motion is horizontal (TR 38.901 Tab. 7.2-1): ``z_m`` is ignored unless ``use_z=true``.

Initial positions: the engine places UEs with the ``deployment`` component, then calls the
optional mobility hook ``init_position`` (interfaces v1.2) before the first large-scale
computation. With ``initial="trajectory"`` (default) it moves every traced UE to its trajectory
position at ``t = 0`` (trace time ``time_offset_s``), so the drop, the association and the large
scale already start on the trace; UEs without rows keep their deployment position. With
``initial="deployment"`` the UEs start where the deployment put them and jump to the trace at
the first ``update`` (``t = dt``). Indoor/O2I flags and heights still come from the deployment.

PT-BR: Trajetórias lidas de um arquivo CSV (``mobility/trajectory``).

Formato do arquivo (cabeçalho obrigatório, separado por vírgulas, linhas de comentário com ``#`` permitidas):
ver o exemplo acima.

* ``ue`` é o índice global do UE (0 … U−1); as linhas podem estar em qualquer ordem. UEs sem linhas mantêm a
  posição da implantação (``missing="static"``) ou geram erro (``missing="error"``).
* Entre waypoints a posição é interpolada linearmente (``interpolation="linear"``; a velocidade é a inclinação
  do segmento atual) ou mantida (``"hold"``: saltos, velocidade zero).
* Antes do primeiro waypoint o UE fica nele; depois do último ele para (``after_end="hold"``) ou a trajetória
  recomeça (``"loop"``, período = último − primeiro instante).
* O movimento é horizontal (TR 38.901 Tab. 7.2-1): ``z_m`` é ignorado a menos que ``use_z=true``.

Posições iniciais: o motor posiciona os UEs com o componente ``deployment`` e depois chama o gancho opcional de
mobilidade ``init_position`` (interfaces v1.2) antes do primeiro cálculo de larga escala. Com
``initial="trajectory"`` (padrão) ele move cada UE rastreado para a posição da trajetória em ``t = 0``
(instante do traço ``time_offset_s``), de modo que a realização, a associação e a larga escala já começam no traço;
UEs sem linhas mantêm a posição da implantação. Com ``initial="deployment"`` os UEs começam onde a implantação
os colocou e saltam para o traço no primeiro ``update`` (``t = dt``). Flags indoor/O2I e alturas continuam
vindo da implantação.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.registry import register

Array = np.ndarray


def read_trajectory_csv(path: str | Path) -> dict[int, Array]:
    """``{ue: array [K, 4] of (t_s, x_m, y_m, z_m)}`` sorted by time (z = nan if absent).

    PT-BR: ``{ue: array [K, 4] de (t_s, x_m, y_m, z_m)}`` ordenado por tempo (z = nan se ausente).
    """
    rows: dict[int, list[tuple[float, float, float, float]]] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        lines = (ln for ln in fh if ln.strip() and not ln.lstrip().startswith("#"))
        reader = csv.DictReader(lines)
        fields = {f.strip() for f in (reader.fieldnames or [])}
        need = {"t_s", "ue", "x_m", "y_m"}
        if not need <= fields:
            raise ValueError(f"{path}: header must contain {sorted(need)} (got {sorted(fields)})")
        for r in reader:
            r = {k.strip(): v for k, v in r.items() if k is not None}
            z = float(r["z_m"]) if r.get("z_m") not in (None, "") else float("nan")
            rows.setdefault(int(r["ue"]), []).append((float(r["t_s"]), float(r["x_m"]), float(r["y_m"]), z))
    out = {}
    for u, lst in rows.items():
        a = np.asarray(lst, dtype=float)
        a = a[np.argsort(a[:, 0], kind="stable")]
        if np.any(np.diff(a[:, 0]) <= 0):
            raise ValueError(f"{path}: UE {u} has repeated time stamps")
        out[u] = a
    return out


@register(
    "mobility",
    "trajectory",
    summary="UE trajectories from a CSV file (t_s, ue, x_m, y_m[, z_m]); linear interpolation or hold.",
    summary_pt=(
        "Trajetórias de UEs a partir de um arquivo CSV (t_s, ue, x_m, y_m[, z_m]); interpolação linear ou retenção."
    ),
    description=(
        "Positions follow the waypoints of each UE (global index `ue`), linearly interpolated (velocity = "
        "segment slope) or held; loop or hold after the last waypoint. UEs absent from the file stay static. "
        "UEs start on their trace at t = 0 (init_position hook) unless initial='deployment'."
    ),
    references=["3GPP TR 38.901 V17.0.0 Tab. 7.2-1 (horizontal plane only)", "docs/specs/mobility.md §2"],
    status="tested",
    author="VektorRAN contributors",
)
class Trajectory(Component):
    """Trace-driven mobility.

    PT-BR: Mobilidade guiada por traço.
    """

    class Params(ParamsModel):
        path: str | None = Field(
            None,
            description="CSV file (None = every UE static; for tests/templates).",
            json_schema_extra={"description_pt": "Arquivo CSV (None = todo UE estático; para testes/modelos)."},
        )
        interpolation: Literal["linear", "hold"] = Field(
            "linear",
            description="Between waypoints.",
            json_schema_extra={"description_pt": "Entre pontos de passagem."},
        )
        after_end: Literal["hold", "loop"] = Field(
            "hold",
            description="After the last waypoint.",
            json_schema_extra={"description_pt": "Após o último ponto de passagem."},
        )
        time_offset_s: float = Field(
            0.0,
            description="Trace time at simulation t = 0.",
            json_schema_extra={
                "unit": "s",
                "description_pt": "Instante do registro (trace) que corresponde a t = 0 da simulação.",
            },
        )
        missing: Literal["static", "error"] = Field(
            "static",
            description="UEs without rows in the file.",
            json_schema_extra={"description_pt": "UEs sem linhas no arquivo."},
        )
        use_z: bool = Field(
            False,
            description="Use the z_m column (motion is horizontal otherwise).",
            json_schema_extra={"description_pt": "Usa a coluna z_m (caso contrário, o movimento é horizontal)."},
        )
        initial: Literal["trajectory", "deployment"] = Field(
            "trajectory",
            description="Start position: the trace at t = 0 (init_position hook) or the deployment.",
            json_schema_extra={
                "description_pt": (
                    "Posição inicial: a trajetória registrada em t = 0 (gancho init_position) ou a implantação."
                )
            },
        )

    params: Params

    def __init__(self, params=None, **overrides) -> None:
        super().__init__(params, **overrides)
        self._traj: dict[int, Array] = {}
        if self.params.path is not None:
            self._traj = read_trajectory_csv(self.params.path)
        self.moved_since_ls: Array = np.zeros(0)

    def set_trajectories(self, traj: dict[int, Array]) -> None:
        """Programmatic alternative to ``path``: ``{ue: [K, 3 or 4] (t_s, x_m, y_m[, z_m])}``.

        PT-BR: Alternativa programática a ``path``: ``{ue: [K, 3 ou 4] (t_s, x_m, y_m[, z_m])}``.
        """
        out = {}
        for u, a in traj.items():
            a = np.asarray(a, dtype=float)
            if a.shape[1] == 3:
                a = np.column_stack([a, np.full(a.shape[0], np.nan)])
            out[int(u)] = a[np.argsort(a[:, 0], kind="stable")]
        self._traj = out

    def initial_positions(self) -> dict[int, Array]:
        """``{ue: (x, y, z)}`` of the first waypoint of each UE.

        PT-BR: ``{ue: (x, y, z)}`` do primeiro waypoint de cada UE.
        """
        return {u: a[0, 1:4] for u, a in self._traj.items()}

    # ------------------------------------------------------------------ state / estado
    def _setup(self, n: int) -> None:
        self._n = n
        self.moved_since_ls = np.zeros(n)
        self._t = 0.0
        bad = [u for u in self._traj if not 0 <= u < n]
        if bad:
            raise ValueError(f"trajectory UEs {bad[:5]} outside 0..{n - 1}")
        if self.params.missing == "error":
            miss = sorted(set(range(n)) - set(self._traj))
            if miss:
                raise ValueError(f"no trajectory for UEs {miss[:5]}{'...' if len(miss) > 5 else ''}")
        # padded arrays [U, K]
        # PT: arrays com padding [U, K]
        k = max((a.shape[0] for a in self._traj.values()), default=1)
        self._ue = np.array(sorted(self._traj), dtype=np.int64)
        m = self._ue.size
        self._tt = np.full((m, k), np.inf)
        self._xyz = np.zeros((m, k, 3))
        self._len = np.zeros(m, dtype=np.int64)
        for i, u in enumerate(self._ue):
            a = self._traj[int(u)]
            self._tt[i, : a.shape[0]] = a[:, 0]
            self._xyz[i, : a.shape[0]] = a[:, 1:4]
            self._xyz[i, a.shape[0] :] = a[-1, 1:4]
            self._len[i] = a.shape[0]

    def _state_at(self, t: float) -> tuple[Array, Array]:
        """Positions [M,3] (z may be nan) and velocities [M,3] of the traced UEs at trace time t.

        PT-BR: Posições [M,3] (z pode ser nan) e velocidades [M,3] dos UEs rastreados no instante t do traço.
        """
        m = self._ue.size
        rows = np.arange(m)
        t0 = self._tt[:, 0]
        t_last = self._tt[rows, self._len - 1]
        tq = np.full(m, float(t))
        if self.params.after_end == "loop":
            per = t_last - t0
            ok = per > 0
            tq[ok] = t0[ok] + np.mod(tq[ok] - t0[ok], per[ok])
        tq = np.clip(tq, t0, t_last)
        last = (self._tt <= tq[:, None]).sum(axis=1) - 1  # index of the last waypoint <= tq (padding = inf)
        # PT: índice do último waypoint <= tq (padding = inf)
        if self.params.interpolation == "hold":
            return self._xyz[rows, np.clip(last, 0, None)], np.zeros((m, 3))
        j = np.clip(last, 0, np.maximum(self._len - 2, 0))
        p0 = self._xyz[rows, j]
        p1 = self._xyz[rows, np.minimum(j + 1, self._len - 1)]
        ta = self._tt[rows, j]
        tb = self._tt[rows, np.minimum(j + 1, self._len - 1)]
        span = np.where(tb > ta, tb - ta, 1.0)
        f = np.clip((tq - ta) / span, 0.0, 1.0)[:, None]
        pos = p0 + f * (p1 - p0)
        vel = np.where((tb > ta)[:, None], (p1 - p0) / span[:, None], 0.0)
        # stationary before the first / after the last waypoint (hold)
        # PT: parado antes do primeiro / depois do último waypoint (hold)
        hold = (float(t) < t0) | ((self.params.after_end == "hold") & (float(t) >= t_last))
        vel[hold] = 0.0
        return pos, vel

    def _apply(self, pos_all: Array, t: float) -> tuple[Array, Array]:
        pos = np.array(pos_all, dtype=float)
        vel = np.zeros_like(pos)
        if self._ue.size:
            p, v = self._state_at(t + self.params.time_offset_s)
            pos[self._ue, :2] = p[:, :2]
            vel[self._ue, :2] = v[:, :2]
            if self.params.use_z:
                z = p[:, 2]
                ok = np.isfinite(z)
                pos[self._ue[ok], 2] = z[ok]
        return pos, vel

    # ------------------------------------------------------------------ interface
    def init_position(self, ue_pos_m: Array, rng: np.random.Generator) -> Array:
        """[U,3] start positions (engine hook, called after ``reset`` and before ``init_velocity``).

        PT-BR: [U,3] posições iniciais (hook do motor, chamado depois de ``reset`` e antes de ``init_velocity``).
        """
        pos = np.asarray(ue_pos_m, dtype=float)
        self._setup(pos.shape[0])
        if self.params.initial == "deployment":
            return pos.copy()
        return self._apply(pos, 0.0)[0]

    def init_velocity(self, ue_pos_m: Array, rng: np.random.Generator) -> Array:
        pos = np.asarray(ue_pos_m, dtype=float)
        self._setup(pos.shape[0])
        return self._apply(pos, 0.0)[1]

    def mark_large_scale_updated(self, mask: Array) -> None:
        self.moved_since_ls[np.asarray(mask)] = 0.0

    def update(self, ue_pos_m: Array, ue_vel_mps: Array, dt_s: float, rng: np.random.Generator) -> tuple[Array, Array]:
        old = np.asarray(ue_pos_m, dtype=float)
        if getattr(self, "_n", -1) != old.shape[0]:
            self._setup(old.shape[0])
        self._t += dt_s
        new, vel = self._apply(old, self._t)
        self.moved_since_ls += np.hypot(*(new[:, :2] - old[:, :2]).T)
        if np.array_equal(new, old):
            return ue_pos_m, vel
        return new, vel
