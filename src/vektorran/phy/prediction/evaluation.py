"""Evaluation of CSI predictors (``docs/specs/csi_prediction.md`` §7).

* :func:`offline_nmse` — NMSE vs horizon on a recorded dataset (any predictor, replayed
  in delivery order); NMSE = Σ(x̂−x)² / Σ(x−x̄_u)², x̄_u = per-UE mean of the fresh report
  (1 = as good as the per-UE mean, 2 ≈ an uncorrelated old sample).
* :func:`coefficient_nmse` — NMSE vs horizon of complex channel coefficients of a
  Clarke/Jakes Rayleigh process (sum of sinusoids, Zheng–Xiao 2002) observed every report
  period with noise: the classical channel-prediction benchmark, NMSE = Σ|ĥ−h|² / Σ|h|².
* :func:`system_eval` — system-level effect: initial BLER, throughput and online prediction
  statistics of ``csi/predictive`` per (speed, predictor, OLLA on/off, seed), resumable
  (one JSON line per finished run), with at most ``workers`` processes.

PT-BR: Avaliação de preditores de CSI (``docs/specs/csi_prediction.md`` §7).

* :func:`offline_nmse` — NMSE vs horizonte num conjunto de dados gravado (qualquer preditor, reproduzido na ordem de
  entrega); NMSE = Σ(x̂−x)² / Σ(x−x̄_u)², x̄_u = média por UE do relatório fresco (1 = tão bom quanto a média por UE, 2
  ≈ uma amostra antiga descorrelacionada).
* :func:`coefficient_nmse` — NMSE vs horizonte de coeficientes complexos de canal de um processo Rayleigh de
  Clarke/Jakes (soma de senoides, Zheng–Xiao 2002) observado a cada período de relatório com ruído: o benchmark
  clássico de predição de canal, NMSE = Σ|ĥ−h|² / Σ|h|².
* :func:`system_eval` — efeito em nível de sistema: BLER inicial, vazão e estatísticas online de predição do
  ``csi/predictive`` por (velocidade, preditor, OLLA ligado/desligado, semente), retomável (uma linha JSON por
  execução terminada), com no máximo ``workers`` processos.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from vektorran.phy.prediction.dataset import CsiRun, replay

if TYPE_CHECKING:  # pragma: no cover
    from vektorran.phy.csi_predict import PredictiveCsi

__all__ = ["coefficient_nmse", "jakes_process", "make_predictor", "offline_nmse", "system_eval"]

_C = 299_792_458.0


def make_predictor(spec: Any) -> Any:
    """Predictor instance from a name, ``{name, params}``, ``(name, params)``, a class or an
    instance (instances are used as given).

    PT-BR: Instância de preditor a partir de um nome, ``{name, params}``, ``(name, params)``, uma classe ou uma
    instância (instâncias são usadas como dadas).
    """
    from vektorran.core import registry

    if isinstance(spec, str):
        return registry.create("csi_predictor", spec, {})
    if isinstance(spec, Mapping):
        return registry.create("csi_predictor", spec["name"], dict(spec.get("params") or {}))
    if isinstance(spec, tuple):
        return registry.create("csi_predictor", spec[0], dict(spec[1] or {}))
    if isinstance(spec, type):
        return spec()
    return spec


def _cols(run: CsiRun, columns: str | Sequence[str] | None) -> np.ndarray:
    names = run.features
    if columns is None:
        return np.arange(len(names))
    want = [columns] if isinstance(columns, str) else list(columns)
    idx = [i for i, n in enumerate(names) if any(n == w or n.startswith(w + "[") for w in want)]
    if not idx:
        raise ValueError(f"no feature matches {want} (features: {names[:6]}...)")
    return np.asarray(idx)


def offline_nmse(
    runs: Iterable[CsiRun],
    predictors: Mapping[str, Any],
    horizons: Sequence[int],
    columns: str | Sequence[str] | None = "cqi_wb",
) -> list[dict[str, Any]]:
    """NMSE / RMSE (and wideband-CQI accuracy) vs horizon h (slots after the measurement)
    for each predictor and run; rows are aggregated per (predictor, speed, h).

    PT-BR: NMSE / RMSE (e acerto do CQI de banda larga) vs horizonte h (slots depois da medição) para cada preditor e
    execução; as linhas são agregadas por (preditor, velocidade, h).
    """
    hs = np.asarray(sorted(set(int(h) for h in horizons)), dtype=np.int64)
    acc: dict[tuple[str, float, int], np.ndarray] = {}
    for run in runs:
        cols = _cols(run, columns)
        tv = run.truth[..., cols].astype(np.float64)
        m = run.truth_valid[..., None]
        n = m.sum(axis=0)
        mean = (tv * m).sum(axis=0) / np.maximum(n, 1)
        var = ((tv - mean) ** 2 * m).sum(axis=0) / np.maximum(n, 1)  # [U,F']
        is_cqi = run.features[cols[0]] == "cqi_wb"
        speed = float(run.meta.get("speed_kmh", float("nan")))
        for label, spec in predictors.items():
            pred = make_predictor(spec)
            sums = np.zeros((hs.size, 5))  # se, var, n, cqi_eq, cqi_over

            def cb(slot: int, ue: np.ndarray, tm: np.ndarray, pred: Any = pred, sums: np.ndarray = sums,
                   run: CsiRun = run, cols: np.ndarray = cols, var: np.ndarray = var,
                   is_cqi: bool = is_cqi) -> None:  # fmt: skip
                for i, h in enumerate(hs):
                    truth, ok = run.truth_at(tm + h, ue)
                    if not ok.any():
                        continue
                    xh = np.real(pred.predict(ue[ok], tm[ok] + h))[:, cols]
                    xt = truth[ok][:, cols]
                    sums[i, 0] += float(((xh - xt) ** 2).sum())
                    sums[i, 1] += float(var[ue[ok]].sum())
                    sums[i, 2] += xt.size
                    if is_cqi:
                        q = np.clip(np.rint(xh[:, 0]), 0, 15)
                        t = np.rint(xt[:, 0])
                        sums[i, 3] += float((q == t).sum())
                        sums[i, 4] += float((q > t).sum())

            replay(run, pred, cb)
            for i, h_slots in enumerate(hs):
                key = (label, speed, int(h_slots))
                acc[key] = acc.get(key, np.zeros(5)) + sums[i]
    rows = []
    for (label, speed, h), s in sorted(acc.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2])):
        nmse = s[0] / s[1] if s[1] > 0 else float("nan")
        row = {
            "predictor": label,
            "speed_kmh": speed,
            "horizon_slots": h,
            "nmse": nmse,
            "nmse_db": 10 * np.log10(max(nmse, 1e-12)),
            "rmse": float(np.sqrt(s[0] / max(s[2], 1))),
        }
        if columns == "cqi_wb":
            row["cqi_acc"] = s[3] / max(s[2], 1)
            row["cqi_over"] = s[4] / max(s[2], 1)
        rows.append(row)
    return rows


def jakes_process(n_links: int, n_samples: int, fd_dt: float, rng: np.random.Generator, n_sin: int = 16) -> np.ndarray:
    """Unit-power Rayleigh fading [L,N] with Clarke's Doppler spectrum (sum of sinusoids,
    Y. R. Zheng, C. Xiao, IEEE Commun. Lett. 6(6), 2002, eq. 6–7); ``fd_dt`` = f_D·Δt.

    PT-BR: Desvanecimento Rayleigh de potência unitária [L,N] com o espectro Doppler de Clarke (soma de senoides,
    Y. R. Zheng, C. Xiao, IEEE Commun. Lett. 6(6), 2002, eq. 6–7); ``fd_dt`` = f_D·Δt.
    """
    m = np.arange(1, n_sin + 1)
    theta = rng.uniform(-np.pi, np.pi, (n_links, 1))
    phi = rng.uniform(-np.pi, np.pi, (n_links, n_sin))
    psi = rng.uniform(-np.pi, np.pi, (n_links, n_sin))
    alpha = (2 * np.pi * m[None, :] - np.pi + theta) / (4 * n_sin)
    t = np.arange(n_samples)[None, None, :] * fd_dt * 2 * np.pi
    re = np.cos(t * np.cos(alpha)[..., None] + phi[..., None]).sum(axis=1)
    im = np.sin(t * np.sin(alpha)[..., None] + psi[..., None]).sum(axis=1)
    return (re + 1j * im) / np.sqrt(n_sin)


def coefficient_nmse(
    predictors: Mapping[str, Any],
    speeds_kmh: Sequence[float],
    horizons: Sequence[int],
    *,
    period_slots: int = 5,
    slot_s: float = 0.5e-3,
    fc_hz: float = 3.5e9,
    snr_db: float = 20.0,
    n_links: int = 64,
    n_reports: int = 200,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """NMSE (dB) vs horizon of complex coefficients (one channel tap per link) predicted from
    noisy reports every ``period_slots`` slots, per speed and predictor.

    PT-BR: NMSE (dB) vs horizonte de coeficientes complexos (um tap de canal por enlace) previstos a partir de
    relatórios ruidosos a cada ``period_slots`` slots, por velocidade e preditor.
    """
    from vektorran.testing.fixtures import make_info

    rows = []
    hmax = int(max(horizons))
    for v in speeds_kmh:
        fd = v / 3.6 * fc_hz / _C
        rng = np.random.default_rng(seed)
        n_slots = n_reports * period_slots + hmax + 1
        h = jakes_process(n_links, n_slots, fd * slot_s, rng)
        noise = (rng.standard_normal(h.shape) + 1j * rng.standard_normal(h.shape)) * np.sqrt(0.5 * 10 ** (-snr_db / 10))
        y = h + noise
        info = make_info(n_ues=n_links)
        ue = np.arange(n_links)
        for label, spec in predictors.items():
            pred = make_predictor(spec)
            pred.reset(info)
            se = np.zeros(len(horizons))
            pw = np.zeros(len(horizons))
            for k in range(n_reports):
                t = k * period_slots
                pred.update(ue, np.full(n_links, t), y[:, t : t + 1])
                if k < n_reports // 4:  # warm-up / PT: aquecimento
                    continue
                for i, hz in enumerate(horizons):
                    xh = pred.predict(ue, np.full(n_links, t + hz))[:, 0]
                    se[i] += float(np.sum(np.abs(xh - h[:, t + hz]) ** 2))
                    pw[i] += float(np.sum(np.abs(h[:, t + hz]) ** 2))
            for i, hz in enumerate(horizons):
                nm = se[i] / pw[i]
                rows.append(
                    {
                        "predictor": label,
                        "speed_kmh": float(v),
                        "horizon_slots": int(hz),
                        "fd_hz": fd,
                        "nmse": nm,
                        "nmse_db": 10 * np.log10(max(nm, 1e-12)),
                    }
                )
    return rows


# ====================================================================== system level / nível de sistema
def _sys_job(args: tuple[Any, ...]) -> dict[str, Any]:
    scenario, label, spec, speed, olla, seed, n_slots, overrides = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from vektorran.core.config import load_scenario
    from vektorran.core.engine import Simulator

    cfg0 = load_scenario(scenario, dict(overrides or {}))
    csi = cfg0.phy.csi
    base = {"name": csi.name, "params": dict(csi.params)}
    if csi.name == "predictive":
        base = dict(csi.params.get("base") or {"name": "cqi", "params": {}})
    pspec = {"name": spec, "params": {}} if isinstance(spec, str) else dict(spec)
    ov = dict(overrides or {})
    ov.update(
        {
            "simulation.n_slots": int(n_slots),
            "simulation.seed": int(seed),
            "channel.fading.params.speed_kmh": float(speed),
            "phy.link_adaptation.params.olla_enabled": bool(olla),
            "phy.csi": {"name": "predictive", "params": {"base": base, "predictor": pspec, "track_truth": True}},
        }
    )
    sim = Simulator(load_scenario(scenario, ov))
    sim.reset()
    res = sim.run()
    s = res.summary
    row: dict[str, Any] = {
        "predictor": label,
        "speed_kmh": float(speed),
        "olla": bool(olla),
        "seed": int(seed),
        "n_slots": int(n_slots),
        "initial_bler": float(s.get("initial_bler", float("nan"))),
        "bler": float(s.get("bler", float("nan"))),
        "mean_ue_tput_mbps": float(s.get("mean_ue_tput_mbps", float("nan"))),
        "p5_ue_tput_mbps": float(s.get("p5_ue_tput_mbps", float("nan"))),
        "mean_cell_tput_mbps": float(s.get("mean_cell_tput_mbps", float("nan"))),
    }
    row.update({k: float(v) for k, v in cast("PredictiveCsi", sim.csi).stats().items()})
    return row


def _key(r: Mapping[str, Any]) -> tuple[Any, ...]:
    return (r["predictor"], float(r["speed_kmh"]), bool(r["olla"]), int(r["seed"]), int(r["n_slots"]))


def system_eval(
    scenario: str | Path,
    predictors: Mapping[str, Any],
    speeds_kmh: Sequence[float],
    out: str | Path,
    *,
    olla: Sequence[bool] = (True, False),
    seeds: Sequence[int] = (1,),
    n_slots: int = 2000,
    overrides: Mapping[str, Any] | None = None,
    workers: int = 1,
    progress: Callable[[str], Any] | None = None,
) -> list[dict[str, Any]]:
    """Run the system-level grid; rows already in ``out`` (JSON lines) are not re-run.

    PT-BR: Executa a grade em nível de sistema; linhas que já estão em ``out`` (linhas JSON) não são reexecutadas.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done: dict[tuple[Any, ...], dict[str, Any]] = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[_key(r)] = r
    jobs = []
    for v in speeds_kmh:
        for lab, spec in predictors.items():
            for o in olla:
                for s in seeds:
                    k = (lab, float(v), bool(o), int(s), int(n_slots))
                    if k not in done:
                        jobs.append((str(scenario), lab, spec, float(v), bool(o), int(s), int(n_slots), overrides))

    def _save(r: dict[str, Any]) -> None:
        done[_key(r)] = r
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
        if progress:
            progress(f"{r['predictor']:>10} v={r['speed_kmh']:g} olla={r['olla']} seed={r['seed']}: "
                     f"BLER={r['initial_bler']:.3f} tput={r['mean_ue_tput_mbps']:.2f}")  # fmt: skip

    if workers <= 1 or len(jobs) <= 1:
        for j in jobs:
            _save(_sys_job(j))
    else:
        with ProcessPoolExecutor(max_workers=int(workers)) as ex:
            for r in ex.map(_sys_job, jobs):
                _save(r)
    want = {(lab, float(v), bool(o), int(s), int(n_slots)) for v in speeds_kmh for lab in predictors for o in olla
            for s in seeds}  # fmt: skip
    return [r for k, r in done.items() if k in want]
