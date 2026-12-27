"""Results: per-slot recording into an ``xarray.Dataset`` plus provenance.

Dataset layout
--------------
* dims ``slot``, ``ue``, ``cell``; coords ``slot`` (index), ``t_s`` (along slot),
  ``ue``/``cell`` indices, static ``ue_x_m``/``ue_y_m``/``cell_x_m``/``cell_y_m``/``cell_azimuth_deg``
  (sector boresight, degrees).
* variables ``ue_<field>`` (slot, ue) and ``cell_<field>`` (slot, cell) for the
  configured fields of the :class:`~vektorran.core.interfaces.SlotReport`; with carrier aggregation the
  per-CC fields are (slot, ue, cc) / (slot, cell, cc) with coords ``cc``, ``cc_fc_ghz``, ``cc_bandwidth_mhz``,
  ``cc_n_rb`` (along cc) and ``ue_n_cc`` (configured serving cells, along ue).
* ``attrs["provenance"]`` (JSON string) and ``attrs["summary"]`` (JSON string).

Provenance = resolved config + inheritance chain, every component with its class,
version and status, the seeds/stream derivation, package/Python/NumPy versions and the
git commit (+ dirty flag) when the code runs from a git checkout.

PT-BR: Resultados: gravação por slot num ``xarray.Dataset`` mais proveniência.

Layout do conjunto de dados:

* dims ``slot``, ``ue``, ``cell``; coords ``slot`` (índice), ``t_s`` (ao longo de slot), índices ``ue``/``cell``,
  estáticos ``ue_x_m``/``ue_y_m``/``cell_x_m``/``cell_y_m``/``cell_azimuth_deg`` (apontamento do setor, graus).
* variáveis ``ue_<field>`` (slot, ue) e ``cell_<field>`` (slot, cell) para os campos configurados do
  :class:`~vektorran.core.interfaces.SlotReport`; com agregação de portadoras os campos por CC são (slot, ue, cc)
  / (slot, cell, cc) com as coords ``cc``, ``cc_fc_ghz``, ``cc_bandwidth_mhz``, ``cc_n_rb`` (ao longo de cc) e
  ``ue_n_cc`` (células servidoras configuradas, ao longo de ue).
* ``attrs["provenance"]`` (string JSON) e ``attrs["summary"]`` (string JSON).

Proveniência = config resolvida + cadeia de herança, todo componente com a sua classe, versão e status, as
sementes/derivação dos streams, as versões do pacote/Python/NumPy e o commit git (+ flag de sujo) quando o código
é executado a partir de um checkout git.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    import xarray as xr

    from vektorran.core.interfaces import SlotReport, SystemInfo


def package_version() -> str:
    try:
        from importlib.metadata import version

        return version("vektorran")
    except Exception:  # pragma: no cover
        from vektorran import __version__

        return __version__


def git_info(path: str | Path | None = None) -> dict[str, Any]:
    """``{"commit": sha | None, "dirty": bool | None}`` of the repo containing ``path``.

    PT-BR: ``{"commit": sha | None, "dirty": bool | None}`` do repositório que contém ``path``.
    """
    here = Path(path) if path else Path(__file__).resolve().parent
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, timeout=5)
        if sha.returncode != 0:
            return {"commit": None, "dirty": None}
        st = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=here,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return {"commit": sha.stdout.strip(), "dirty": bool(st.stdout.strip())}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def build_provenance(config: Any, components: dict[str, Any], rng_desc: dict[str, Any], info: Any) -> dict[str, Any]:
    comps = {}
    for path, inst in components.items():
        card = type(inst).card
        comps[path] = {
            "ref": f"{card.kind}/{card.name}" if card else type(inst).__name__,
            "class": card.class_path if card else f"{type(inst).__module__}:{type(inst).__qualname__}",
            "version": card.version if card else None,
            "status": card.status if card else None,
            "parent": card.parent if card else None,
            "params": inst.params.model_dump(mode="json"),
        }
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "vektorran_version": package_version(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "git": git_info(),
        "scenario": config.name,
        "lineage": list(config.lineage),
        "config": config.resolved(),
        "components": comps,
        "rng": rng_desc,
        "system": {k: getattr(info, k) for k in info.__dataclass_fields__} if info else {},
    }


class ResultsRecorder:
    """Observer collecting configured SlotReport fields every ``every`` slots.

    PT-BR: Observador que coleta os campos configurados do SlotReport a cada ``every`` slots.
    """

    def __init__(self, info: SystemInfo, ue_fields: list[str], cell_fields: list[str], every: int = 1):
        self.info = info
        self.ue_fields = list(ue_fields)
        self.cell_fields = list(cell_fields)
        self.every = int(every)
        self.slots: list[int] = []
        self.times: list[float] = []
        self._ue: dict[str, list[np.ndarray]] = {f: [] for f in self.ue_fields}
        self._cell: dict[str, list[np.ndarray]] = {f: [] for f in self.cell_fields}

    def on_slot(self, report: SlotReport) -> None:
        if report.slot % self.every:
            return
        self.slots.append(report.slot)
        self.times.append(report.t_s)
        for f in self.ue_fields:
            self._ue[f].append(np.array(report.ue[f], copy=True))
        for f in self.cell_fields:
            self._cell[f].append(np.array(report.cell[f], copy=True))

    def to_dataset(self, static: dict[str, Any] | None = None) -> xr.Dataset:
        import xarray as xr

        n_u, n_c = self.info.n_ues, self.info.n_cells
        data_vars: dict[str, Any] = {}
        n_cc = 0
        for f, rows in self._ue.items():
            arr = np.stack(rows) if rows else np.zeros((0, n_u))
            data_vars[f"ue_{f}"] = (_dims("ue", arr), _netcdf_safe(arr))
            n_cc = max(n_cc, int(arr.shape[-1]) if arr.ndim == 3 else 0)
        for f, rows in self._cell.items():
            arr = np.stack(rows) if rows else np.zeros((0, n_c))
            data_vars[f"cell_{f}"] = (_dims("cell", arr), _netcdf_safe(arr))
            n_cc = max(n_cc, int(arr.shape[-1]) if arr.ndim == 3 else 0)
        coords: dict[str, Any] = {
            "slot": np.asarray(self.slots, dtype=np.int64),
            "t_s": ("slot", np.asarray(self.times, dtype=float)),
            "ue": np.arange(n_u),
            "cell": np.arange(n_c),
        }
        if n_cc:  # carrier aggregation: per-CC fields [U,K] / [C,K] / PT: agregação de portadoras: campos por CC
            coords["cc"] = np.arange(n_cc)
        for k, v in (static or {}).items():
            coords[k] = v
        return xr.Dataset(data_vars=data_vars, coords=coords)


def _dims(axis: str, a: np.ndarray) -> tuple[str, ...]:
    """Dataset dims of a recorded field: ``(slot, axis)``, or ``(slot, axis, cc)`` for a per-CC ``[U,K]`` /
    ``[C,K]`` field (carrier aggregation, ``docs/specs/carrier_aggregation.md`` §6).

    PT-BR: Dims do conjunto de dados de um campo gravado: ``(slot, axis)``, ou ``(slot, axis, cc)`` para um campo por CC
    ``[U,K]`` / ``[C,K]`` (agregação de portadoras, ``docs/specs/carrier_aggregation.md`` §6).
    """
    return ("slot", axis, "cc") if a.ndim == 3 else ("slot", axis)


def _netcdf_safe(a: np.ndarray) -> np.ndarray:
    if a.dtype == bool:
        return a.astype(np.int8)
    if a.dtype == np.int64:
        return a.astype(np.float64) if np.abs(a).max(initial=0) >= 2**31 else a.astype(np.int32)
    return a


@dataclass
class Results:
    """Output of :meth:`Simulator.run`.

    PT-BR: Saída de :meth:`Simulator.run`.
    """

    summary: dict[str, float]
    provenance: dict[str, Any]
    dataset: xr.Dataset | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def save(self, out_dir: str | Path, formats: tuple[str, ...] = ("netcdf",)) -> dict[str, Path]:
        """Write ``summary.json``, ``provenance.json`` and the dataset (``netcdf`` →
        ``results.nc``; ``parquet`` → ``ue.parquet``/``cell.parquet``, needs pandas+pyarrow). With carrier
        aggregation the per-CC variables (slot, ue|cell, cc) go to ``ue_cc.parquet``/``cell_cc.parquet`` (long
        format, one row per slot, ue|cell and cc).

        PT-BR: Escreve ``summary.json``, ``provenance.json`` e o conjunto de dados (``netcdf`` → ``results.nc``;
        ``parquet`` → ``ue.parquet``/``cell.parquet``, precisa de pandas+pyarrow). Com agregação de portadoras as
        variáveis por CC (slot, ue|cell, cc) vão para ``ue_cc.parquet``/``cell_cc.parquet`` (formato longo, uma linha
        por slot, ue|cell e cc).
        """
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        written: dict[str, Path] = {}
        p = out / "summary.json"
        p.write_text(json.dumps(self.summary, indent=2, default=_json_default), encoding="utf-8")
        written["summary"] = p
        p = out / "provenance.json"
        p.write_text(json.dumps(self.provenance, indent=2, default=_json_default), encoding="utf-8")
        written["provenance"] = p
        if self.dataset is not None:
            ds = self.dataset.copy()
            ds.attrs["provenance"] = json.dumps(self.provenance, default=_json_default)
            ds.attrs["summary"] = json.dumps(self.summary, default=_json_default)
            if "netcdf" in formats:
                p = out / "results.nc"
                _to_netcdf(ds, p)
                written["netcdf"] = p
            if "parquet" in formats:
                for dim in ("ue", "cell"):
                    for dims, tag in ((("slot", dim), dim), (("slot", dim, "cc"), f"{dim}_cc")):
                        names = [v for v in ds.data_vars if ds[v].dims == dims]
                        if names:
                            df = ds[names].to_dataframe().reset_index()
                            p = out / f"{tag}.parquet"
                            df.to_parquet(p)
                            written[f"parquet_{tag}"] = p
        return written


def _to_netcdf(ds: xr.Dataset, path: Path) -> None:
    for engine in ("netcdf4", "h5netcdf", "scipy"):
        try:
            ds.to_netcdf(path, engine=engine)
            return
        except (ImportError, ValueError):
            continue
    raise RuntimeError("no NetCDF backend available (install scipy, netCDF4 or h5netcdf)")


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)
