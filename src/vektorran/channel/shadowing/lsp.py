"""Correlated large-scale parameters (TR 38.901 §7.5 step 4) and the ``lsp_coupled`` shadowing.

:class:`LspGenerator` produces, for a (site, state, floor) and UE positions, the vector of
correlated standard normals ``s̃ = L ξ(x)`` in the order ``[SF, K, DS, ASD, ASA, ZSD, ZSA]``
(``shadowing.md`` §5.2): ``ξ_k`` are independent N(0,1) spatial fields with the correlation
distance of LSP k (Tab. 7.5-6, exponential autocorrelation eq. 7.4-5, from
:class:`~vektorran.channel.shadowing.fields.CorrelatedFieldBank`) and ``L`` is the Cholesky
factor of the cross-correlation matrix (Tab. 7.5-6). Co-sited sectors share the vector (same
site key); floors are independent (Tab. 7.5-6 note 3). With ``spatial=False`` the ξ_k are
i.i.d. per (site, UE index) from a counter-based generator.

Coupling SF with DS/AS (mandatory with ``fading/stochastic_38901``): the shadowing component
``lsp_coupled`` publishes its generator with :func:`publish_generator` for the bound layout;
the fading component looks it up with :func:`find_generator` (same layout object, scenario and
carrier) so that SF and the small-scale LSPs come from the *same* correlated vector.
"""

from __future__ import annotations

import weakref
from typing import Any, Literal

import numpy as np
from pydantic import Field

from vektorran.channel.shadowing.fields import CorrelatedFieldBank, hash_normal
from vektorran.channel.shadowing.lognormal import _LogNormalBase
from vektorran.channel.shadowing.lsp_tables import LSP_ORDER, STATES, cholesky_factor
from vektorran.channel.shadowing.tables import DCOR_M
from vektorran.core.registry import register

_SALT_LSP = 301

__all__ = ["LspCoupledShadowing", "LspGenerator", "find_generator", "publish_generator"]


def lsp_dcor_m(scenario: str, state: str, lsp: str) -> float:
    """Correlation distance [m] of ``lsp`` (Tab. 7.5-6); K of NLOS/O2I (unused) -> 10 m."""
    tab = DCOR_M[scenario]
    st = state if state in tab else "NLOS"
    v = tab[st].get(lsp)
    return float(v) if v is not None else 10.0


class LspGenerator:
    """Correlated LSP normals per (site, state, floor) — see the module docstring.

    ``state`` is an index into ``("LOS", "NLOS", "O2I")``. ``bbox`` is the area covered by grid
    fields (method ``circulant``/``auto``); the default ``sos`` method needs no grid.
    """

    def __init__(
        self,
        scenario: str,
        seed: int,
        *,
        spatial: bool = True,
        bbox: tuple[float, float, float, float] = (-1000.0, -1000.0, 1000.0, 1000.0),
        method: Literal["sos", "circulant", "auto"] = "sos",
        n_sinusoids: int = 400,
        resolution_factor: float = 10.0,
        max_grid_points: int = 250_000,
    ):
        self.scenario = scenario
        self.seed = int(seed)
        self.spatial = bool(spatial)
        self.bank = (
            CorrelatedFieldBank(
                bbox,
                seed=self.seed,
                method=method,
                resolution_factor=resolution_factor,
                max_grid_points=max_grid_points,
                n_sinusoids=n_sinusoids,
            )
            if spatial
            else None
        )

    def normals(
        self, site: int, state: int, floor: int, xy: np.ndarray, ue_idx: np.ndarray | None = None
    ) -> np.ndarray:
        """[7, n] correlated N(0,1) (``LSP_ORDER``) at positions ``xy`` [n,≥2]."""
        xy = np.atleast_2d(np.asarray(xy, dtype=float))
        n = xy.shape[0]
        st = STATES[int(state)]
        xi = np.empty((7, n))
        for k, name in enumerate(LSP_ORDER):
            if self.bank is not None:
                key = ("LSP", name, int(site), int(state), int(floor))
                xi[k] = self.bank.normal(key, lsp_dcor_m(self.scenario, st, name), xy[:, :2])
            else:
                idx = np.arange(n) if ue_idx is None else np.asarray(ue_idx, dtype=np.int64)
                xi[k] = hash_normal(self.seed, _SALT_LSP, k, int(site) + 1, int(state), int(floor) + 1024, idx)
        return cholesky_factor(self.scenario, st) @ xi


# ----------------------------------------------------------------------------- sharing
_SHARED: dict[int, tuple[weakref.ref, dict[tuple[Any, ...], LspGenerator]]] = {}


def _purge() -> None:
    for k in [k for k, (ref, _) in _SHARED.items() if ref() is None]:
        del _SHARED[k]


def publish_generator(layout: Any, key: tuple[Any, ...], gen: LspGenerator) -> None:
    """Make ``gen`` the LSP generator of ``layout`` for ``key`` (e.g. ``(scenario,)``)."""
    if layout is None:
        return
    _purge()
    entry = _SHARED.get(id(layout))
    if entry is None or entry[0]() is not layout:
        entry = (weakref.ref(layout), {})
        _SHARED[id(layout)] = entry
    entry[1][key] = gen


def find_generator(layout: Any, key: tuple[Any, ...]) -> LspGenerator | None:
    """The generator published for ``layout`` and ``key`` (or ``None``)."""
    if layout is None:
        return None
    entry = _SHARED.get(id(layout))
    if entry is None or entry[0]() is not layout:
        return None
    return entry[1].get(key)


# ----------------------------------------------------------------------------- component
@register(
    "shadowing",
    "lsp_coupled",
    summary="Log-normal SF taken from the cross-correlated LSP vector [SF,K,DS,ASD,ASA,ZSD,ZSA] of TR 38.901 "
    "§7.5 step 4 (shared with fading/stochastic_38901).",
    description=(
        "sf = σ_SF·s̃_SF with s̃ = L ξ(x): ξ_k independent spatial N(0,1) fields per (site, LOS/NLOS/O2I state, "
        "floor) with the correlation distance of each LSP (Tab. 7.5-6), L the Cholesky factor of the Tab. 7.5-6 "
        "cross-correlation matrix. The generator is published for the bound layout so that "
        "fading/stochastic_38901 reads DS, angular spreads and K from the same vector (SF-DS/AS correlation). "
        "Co-sited sectors share the value; σ_SF as in shadowing/spatial."
    ),
    references=[
        "3GPP TR 38.901 V17.0.0 §7.5 step 4, Tab. 7.5-6 (cross-correlations, correlation distances)",
        "IST-WINNER II D1.1.2 v1.2 §3.3.1 (generation of correlated LSPs)",
        "3GPP TR 38.901 V17.0.0 Tab. 7.4.1-1 (σ_SF), §7.4.4 eq. 7.4-5",
    ],
    status="tested",
    version="1.0.0",
    author="VektorRAN contributors",
    examples=[{"scenario": "uma"}, {"scenario": "umi", "spatial": False}],
)
class LspCoupledShadowing(_LogNormalBase):
    """Shadow fading coupled with the small-scale LSPs (TR 38.901 §7.5 step 4)."""

    class Params(_LogNormalBase.Params):
        inter_site_corr: float = Field(
            0.0, ge=0.0, le=0.0, description="Not supported (LSPs of different sites are independent, §7.5)."
        )
        spatial: bool = Field(True, description="Spatially correlated fields (False: i.i.d. per site and UE).")
        method: Literal["sos", "circulant", "auto"] = Field(
            "sos", description="Field generator (sos: no grid; 7 fields per site/state/floor)."
        )
        n_sinusoids: int = Field(400, ge=50, le=5000, description="Sinusoids per field (method sos).")
        margin_m: float = Field(
            100.0, ge=0, description="Margin around the drop area (grid methods).", json_schema_extra={"unit": "m"}
        )

    def reset(self, info) -> None:  # type: ignore[no-untyped-def]
        super().reset(info)
        self.generator: LspGenerator | None = None

    def _bbox(self, pos: np.ndarray) -> tuple[float, float, float, float]:
        pts = [pos[:, :2]]
        lay = self.layout
        if lay is not None:
            pts += [np.asarray(lay.cell_pos_m, dtype=float)[:, :2], np.asarray(lay.ue_pos_m, dtype=float)[:, :2]]
        allp = np.concatenate(pts)
        m = self.params.margin_m
        lo, hi = allp.min(axis=0) - m, allp.max(axis=0) + m
        return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])

    def _gen(self, seed: int, pos: np.ndarray) -> LspGenerator:
        if getattr(self, "generator", None) is None:
            p = self.params
            self.generator = LspGenerator(
                self.scenario, seed, spatial=p.spatial, bbox=self._bbox(pos), method=p.method, n_sinusoids=p.n_sinusoids
            )
            publish_generator(self.layout, (self.scenario,), self.generator)
        assert self.generator is not None
        return self.generator

    def _z(self, seed: int, site: int | None, state: int, floor: int, pos: np.ndarray, idx: np.ndarray) -> np.ndarray:
        gen = self._gen(seed, pos)
        if site is None:  # pragma: no cover - inter_site_corr is fixed to 0
            return np.zeros(pos.shape[0])
        return gen.normals(int(site), state, floor, pos, idx)[0]
