"""Shared constants and small helpers of the GUI backend (JSON conversion, dotted paths, ECDF, workspace).

PT-BR: Constantes compartilhadas e pequenos auxiliares do backend da GUI (conversão para JSON, caminhos
pontuados, ECDF, área de trabalho).
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

from vektorran.core.config import (
    CarrierConfig,
    ChannelConfig,
    MacConfig,
    MimoConfig,
    PhyConfig,
    ResultsConfig,
    RrmConfig,
    SimulationConfig,
)

STATUS_ORDER = {"validated": 0, "tested": 1, "experimental": 2}

#: Component choices that may be absent from a scenario (``None``).
# PT: Escolhas de componente que podem estar ausentes de um cenário (``None``).
OPTIONAL_COMPONENTS = frozenset({"phy.precoder", "rrm.handover"})

#: Scalar (non-component) sections of a scenario shown in the editor: (dotted path, model).
# PT: Seções escalares (não componentes) de um cenário mostradas no editor: (caminho pontuado, modelo).
SCALAR_SECTIONS: tuple[tuple[str, type[BaseModel]], ...] = (
    ("simulation", SimulationConfig),
    ("carrier", CarrierConfig),
    ("channel", ChannelConfig),
    ("phy", PhyConfig),
    ("phy.mimo", MimoConfig),
    ("mac", MacConfig),
    ("rrm", RrmConfig),
    ("results", ResultsConfig),
)

#: Fields derived by the config validators: when the field they depend on is edited and they
#: are not, the child sets them to ``None`` so they are recomputed (key -> dependencies).
# PT: Campos derivados pelos validadores da config: quando o campo do qual dependem é editado e eles não, o filho os
# define como ``None`` para que sejam recalculados (chave -> dependências).
DERIVED_FIELDS: dict[str, tuple[str, ...]] = {
    "simulation.scs_khz": ("simulation.numerology",),
    "carrier.n_rb": ("carrier.bandwidth_mhz", "simulation.numerology", "simulation.scs_khz", "carrier.fc_ghz"),
}


# ============================================================================ helpers / auxiliares
def _jsonable(v: Any) -> Any:
    """Normalize a value for comparisons/YAML (tuples -> lists, numpy -> Python).

    PT-BR: Normaliza um valor para comparações/YAML (tuplas -> listas, numpy -> Python).
    """
    if isinstance(v, BaseModel):
        return v.model_dump(mode="json")
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, Mapping):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def _equal(a: Any, b: Any) -> bool:
    a, b = _jsonable(a), _jsonable(b)
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b or (a == b and type(a) is type(b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
            return True
        return float(a) == float(b)
    return bool(a == b)


def get_path(data: Mapping[str, Any], dotted: str, default: Any = None) -> Any:
    obj: Any = data
    for part in dotted.split("."):
        if not isinstance(obj, Mapping) or part not in obj:
            return default
        obj = obj[part]
    return obj


def ecdf(values: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    """Empirical CDF ``(x sorted, F(x))`` of the finite values.

    PT-BR: CDF empírica ``(x ordenado, F(x))`` dos valores finitos.
    """
    x = np.asarray(list(values) if not isinstance(values, np.ndarray) else values, dtype=float).ravel()
    x = np.sort(x[np.isfinite(x)])
    if x.size == 0:
        return x, x
    return x, np.arange(1, x.size + 1) / x.size


# ============================================================================ workspace
def default_workspace() -> Path:
    return Path.cwd() / "vektor_workspace"


def ensure_workspace(path: str | Path | None = None) -> Path:
    ws = Path(path) if path else default_workspace()
    for sub in ("scenarios", "components", "results", "compare"):
        (ws / sub).mkdir(parents=True, exist_ok=True)
    return ws.resolve()


def timestamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")
