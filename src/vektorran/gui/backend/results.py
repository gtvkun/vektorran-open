"""Results: load a saved run, its curves, the list of saved runs and a provenance overview.

PT-BR: Resultados: carregar uma execução salva, as suas curvas, a lista de execuções salvas e um resumo da
proveniência.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from vektorran.gui.backend.common import get_path
from vektorran.gui.backend.tasks import layout_dict
from vektorran.gui.i18n import t as _t


# ============================================================================ results / resultados
def load_results(path: str | Path, lang: str | None = None) -> dict[str, Any]:
    """Load saved results: a folder written by ``Results.save`` / ``vektor run --out`` or a
    ``results.nc`` file. Returns ``{"path", "summary", "provenance", "dataset"}`` (dataset
    loaded into memory, file closed; ``None`` if absent). ``lang`` is the language of the error messages.

    PT-BR: Carrega resultados salvos: uma pasta escrita por ``Results.save`` / ``vektor run --out`` ou um arquivo
    ``results.nc``. Devolve ``{"path", "summary", "provenance", "dataset"}`` (dataset carregado em memória, arquivo
    fechado; ``None`` se ausente). ``lang`` define o idioma das mensagens de erro.
    """
    p = Path(path)
    if p.is_dir():
        nc = p / "results.nc"
        folder = p
    elif p.is_file():
        nc, folder = p, p.parent
    else:
        raise FileNotFoundError(_t("be.not_exist", lang, path=p))
    summary: dict[str, Any] = {}
    prov: dict[str, Any] = {}
    ds = None
    if nc.is_file() and nc.suffix == ".nc":
        import xarray as xr

        last: Exception | None = None
        for engine in (None, "scipy", "h5netcdf", "netcdf4"):
            try:
                with xr.open_dataset(nc, engine=engine) as f:
                    ds = f.load()
                break
            except Exception as exc:
                last = exc
        if ds is None and last is not None:
            raise last
        assert ds is not None
        if "summary" in ds.attrs:
            summary = json.loads(ds.attrs["summary"])
        if "provenance" in ds.attrs:
            prov = json.loads(ds.attrs["provenance"])
    if (folder / "summary.json").is_file() and (p.is_dir() or not summary):
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if (folder / "provenance.json").is_file() and (p.is_dir() or not prov):
        prov = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
    if ds is None and not summary and not prov:
        raise FileNotFoundError(_t("be.no_results", lang, path=p))
    return {"path": str(p.resolve()), "summary": summary, "provenance": prov, "dataset": ds}


def results_curves(loaded: Mapping[str, Any]) -> dict[str, Any]:
    """Arrays for plotting saved results: per-UE throughput (Mb/s), per-slot mean cell
    throughput, wideband/effective SINR per UE and the layout (if recorded).

    PT-BR: Vetores para traçar os resultados salvos: vazão por UE (Mb/s), vazão média por célula em cada slot, SINR de
    banda larga/efetiva por UE e o posicionamento (se registrado).
    """
    ds = loaded.get("dataset")
    prov = loaded.get("provenance") or {}
    out: dict[str, Any] = {}
    if ds is None:
        return out
    dt = get_path(prov, "config.simulation.slot_duration_s") or get_path(prov, "system.slot_duration_s")
    if not dt:
        t = np.asarray(ds["t_s"].values) if "t_s" in ds.coords else np.zeros(0)
        slots = np.asarray(ds["slot"].values) if "slot" in ds.coords else np.zeros(0)
        dt = float((t[-1] - t[0]) / (slots[-1] - slots[0])) if t.size > 1 and slots[-1] != slots[0] else 1e-3
    dt = float(dt)
    out["slot_duration_s"] = dt
    out["slots"] = np.asarray(ds["slot"].values) if "slot" in ds.coords else None
    if "ue_served_bits" in ds:
        b = np.asarray(ds["ue_served_bits"].values, dtype=float)
        out["ue_tput_mbps"] = b.mean(axis=0) / dt / 1e6 if b.shape[0] else np.zeros(b.shape[1])
    if "cell_served_bits" in ds:
        c = np.asarray(ds["cell_served_bits"].values, dtype=float)
        out["mean_cell_tput_mbps"] = c.mean(axis=1) / dt / 1e6
    if "ue_wideband_sinr_db" in ds:
        w = np.asarray(ds["ue_wideband_sinr_db"].values, dtype=float)
        out["wideband_sinr_db"] = w[-1] if w.shape[0] else np.zeros(0)
    if "ue_sinr_eff_db" in ds:
        e = np.asarray(ds["ue_sinr_eff_db"].values, dtype=float)
        with np.errstate(invalid="ignore"), _warnings_off():
            out["eff_sinr_db"] = np.nanmean(e, axis=0) if e.shape[0] else np.zeros(0)
    if all(k in ds.coords for k in ("cell_x_m", "cell_y_m", "ue_x_m", "ue_y_m")):
        serving = None
        if "ue_serving_cell" in ds and ds["ue_serving_cell"].shape[0]:
            serving = np.asarray(ds["ue_serving_cell"].values)[-1]
        cells = np.stack([ds["cell_x_m"].values, ds["cell_y_m"].values, np.zeros(ds.sizes["cell"])], axis=1)
        ues = np.stack([ds["ue_x_m"].values, ds["ue_y_m"].values, np.zeros(ds.sizes["ue"])], axis=1)
        if "cell_azimuth_deg" in ds.coords:
            az = np.asarray(ds["cell_azimuth_deg"].values, dtype=float)
        else:  # results saved before 0.1.0 (no boresight stored)
            # PT: resultados salvos antes da 0.1.0 (direção de apontamento não registrada)
            az = get_path(prov, "layout.cell_azimuth_deg")
            az = np.asarray(az, dtype=float) if az is not None else np.full(ds.sizes["cell"], np.nan)
        out["layout"] = layout_dict(cells, az, ues, serving)
    return out


class _warnings_off:
    def __enter__(self) -> None:
        import warnings

        self._cm = warnings.catch_warnings()
        self._cm.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *a: Any) -> None:
        self._cm.__exit__(*a)


def list_saved_results(root: str | Path) -> list[dict[str, Any]]:
    """Result folders under ``root`` (those with ``summary.json`` or ``results.nc``), newest first.

    PT-BR: Pastas de resultados sob ``root`` (as que têm ``summary.json`` ou ``results.nc``), das mais recentes
    às mais antigas.
    """
    root = Path(root)
    if not root.is_dir():
        return []
    found = []
    for p in root.rglob("*"):
        if p.is_dir() and ((p / "summary.json").is_file() or (p / "results.nc").is_file()):
            found.append(p)
    found.sort(key=lambda q: q.stat().st_mtime, reverse=True)
    out = []
    for p in found:
        name = p.name
        try:
            prov = json.loads((p / "provenance.json").read_text(encoding="utf-8"))
            name = prov.get("scenario", name)
        except (OSError, ValueError):
            prov = {}
        out.append(
            {
                "path": str(p.resolve()),
                "folder": p.name,
                "scenario": name,
                "created": prov.get("created_utc", ""),
                "scheduler": ((prov.get("components") or {}).get("mac.scheduler") or {}).get("ref", ""),
            }
        )
    return out


def provenance_overview(prov: Mapping[str, Any]) -> dict[str, Any]:
    """Compact provenance: scenario, lineage, versions, git, seeds and components (ref, version, status).

    PT-BR: Proveniência compacta: cenário, linhagem, versões, git, sementes e componentes (ref, versão, status).
    """
    comps = prov.get("components") or {}
    return {
        "scenario": prov.get("scenario"),
        "lineage": prov.get("lineage"),
        "created_utc": prov.get("created_utc"),
        "vektorran_version": prov.get("vektorran_version"),
        "interface_version": prov.get("interface_version"),
        "python": prov.get("python"),
        "numpy": prov.get("numpy"),
        "git": prov.get("git"),
        "seed": get_path(prov, "rng.seed", get_path(prov, "config.simulation.seed")),
        "components": [
            {
                "path": path,
                "ref": c.get("ref"),
                "version": c.get("version"),
                "status": c.get("status"),
                "parent": c.get("parent"),
            }
            for path, c in comps.items()
        ],
    }
