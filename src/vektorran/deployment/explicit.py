"""Explicit positions given by the user (``deployment.md`` §1 (d)). Deterministic: the RNG is
not used. Cells sharing the same ``cell_site`` index are co-sited.

PT-BR: Posições explícitas dadas pelo usuário (``deployment.md`` §1 (d)). Determinístico: o RNG não é usado. Células
com o mesmo índice ``cell_site`` são co-localizadas.
"""

from __future__ import annotations

import numpy as np
from pydantic import Field, model_validator

from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import Layout
from vektorran.core.registry import register


@register(
    "deployment",
    "explicit",
    summary="Cells and UEs at user-given positions (no randomness).",
    summary_pt="Células e UEs em posições dadas pelo usuário (sem aleatoriedade).",
    references=["3GPP TR 38.901 V17.0.0 §7.1 (GCS conventions: bearing from +x, counter-clockwise)"],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"cell_pos_m": [[0, 0, 10]], "cell_azimuth_deg": [0], "ue_pos_m": [[50, 0, 1.5], [0, 80, 1.5]]}],
)
class Explicit(Component):
    """Explicit layout.

    PT-BR: Layout explícito.
    """

    class Params(ParamsModel):
        cell_pos_m: list[list[float]] = Field(
            default_factory=lambda: [[0.0, 0.0, 25.0]] * 3,
            description="[C][3] cell antenna positions (x, y, h_BS).",
            json_schema_extra={"unit": "m", "description_pt": "[C][3] posições das antenas das células (x, y, h_BS)."},
        )
        cell_azimuth_deg: list[float] = Field(
            default_factory=lambda: [30.0, 150.0, 270.0],
            description="[C] boresight bearings.",
            json_schema_extra={"unit": "deg", "description_pt": "[C] azimutes de apontamento (boresight)."},
        )
        cell_site: list[int] | None = Field(
            None,
            description="[C] site index (default: co-located cells share a site).",
            json_schema_extra={
                "description_pt": "[C] índice do site (padrão: células co-localizadas compartilham um site)."
            },
        )
        cell_downtilt_deg: list[float] | None = Field(
            None,
            description="[C] mechanical downtilt.",
            json_schema_extra={"unit": "deg", "description_pt": "[C] inclinação mecânica (downtilt)."},
        )
        ue_pos_m: list[list[float]] = Field(
            default_factory=lambda: [[100.0, 50.0, 1.5], [-80.0, 60.0, 1.5], [10.0, -120.0, 1.5]],
            description="[U][3] UE positions (x, y, h_UT).",
            json_schema_extra={"unit": "m", "description_pt": "[U][3] posições dos UEs (x, y, h_UT)."},
        )
        ue_indoor: list[bool] | None = Field(
            None,
            description="[U] indoor flags (default all outdoor).",
            json_schema_extra={"description_pt": "[U] indicadores indoor (padrão: todos outdoor)."},
        )
        ue_d2d_in_m: list[float] | None = Field(
            None,
            description="[U] indoor 2D distance.",
            json_schema_extra={"unit": "m", "description_pt": "[U] distância 2D indoor."},
        )
        wrap_offsets_m: list[list[float]] | None = Field(
            None,
            description="[K][2] wrap-around image offsets (x, y); the first should be [0, 0]. None = no wrap-around.",
            json_schema_extra={
                "unit": "m",
                "description_pt": (
                    "[K][2] deslocamentos das imagens de wrap-around (x, y); o primeiro deve ser [0, "
                    "0]. None = sem wrap-around."
                ),
            },
        )

        @model_validator(mode="after")
        def _check(self) -> Explicit.Params:
            c, u = len(self.cell_pos_m), len(self.ue_pos_m)
            if c == 0 or any(len(x) != 3 for x in self.cell_pos_m) or any(len(x) != 3 for x in self.ue_pos_m):
                raise ValueError("positions must be non-empty lists of [x, y, z]")
            for name, val, n in (
                ("cell_azimuth_deg", self.cell_azimuth_deg, c),
                ("cell_site", self.cell_site, c),
                ("cell_downtilt_deg", self.cell_downtilt_deg, c),
                ("ue_indoor", self.ue_indoor, u),
                ("ue_d2d_in_m", self.ue_d2d_in_m, u),
            ):
                if val is not None and len(val) != n:
                    raise ValueError(f"{name} must have {n} entries")
            w = self.wrap_offsets_m
            if w is not None and (len(w) == 0 or any(len(x) != 2 for x in w)):
                raise ValueError("wrap_offsets_m must be a non-empty list of [dx, dy]")
            return self

    params: Params

    def place(self, rng: np.random.Generator) -> Layout:
        p = self.params
        cell = np.asarray(p.cell_pos_m, dtype=float)
        ue = np.asarray(p.ue_pos_m, dtype=float).reshape(-1, 3)
        if p.cell_site is not None:
            site = np.asarray(p.cell_site, dtype=np.int32)
        else:
            _, inv = np.unique(np.round(cell[:, :2], 6), axis=0, return_inverse=True)
            site = inv.ravel().astype(np.int32)
        n_s = int(np.max(site)) + 1
        site_pos = np.zeros((n_s, 3))
        site_pos[site] = cell
        n_u = ue.shape[0]
        indoor = np.asarray(p.ue_indoor, dtype=bool) if p.ue_indoor is not None else np.zeros(n_u, dtype=bool)
        return Layout(
            cell_pos_m=cell,
            cell_azimuth_deg=np.asarray(p.cell_azimuth_deg, dtype=float),
            cell_site=site,
            ue_pos_m=ue,
            ue_indoor=indoor,
            cell_downtilt_deg=np.asarray(p.cell_downtilt_deg, dtype=float) if p.cell_downtilt_deg is not None else None,
            site_pos_m=site_pos,
            ue_in_car=np.zeros(n_u, dtype=bool),
            ue_floor=np.ones(n_u, dtype=np.int16),
            ue_d2d_in_m=np.asarray(p.ue_d2d_in_m, dtype=float) if p.ue_d2d_in_m is not None else np.zeros(n_u),
            ue_o2i_high_loss=np.zeros(n_u, dtype=bool),
            wrap_offsets_m=(
                np.asarray(p.wrap_offsets_m, dtype=float) if p.wrap_offsets_m is not None else np.zeros((1, 2))
            ),
        )
