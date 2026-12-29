"""Clustered delay line fading CDL-A..E (TR 38.901 V17.0.0 §7.7.1) with antenna field patterns,
delay scaling (§7.7.3, eq. 7.7-1), angle scaling/translation (§7.7.5.1, eq. 7.7-5), K-factor
scaling (§7.7.6) and per-ray Doppler.

Procedure (§7.7.1): ray angles = cluster angle + c_AS·α_m (eq. 7.7-0a, α_m of Tab. 7.5-3);
random coupling of the rays of a cluster (AOD↔AOA, ZOD↔ZOA, AOD↔ZOD; step 2); fixed XPR
κ = 10^{X/10} per model (eq. 7.7-0b); coefficients by §7.5 steps 10–11 with every cluster
treated as a "weaker" cluster (no sub-clusters). CDL-D/E add the specular LOS ray at cluster 1
(eq. 7.5-29 structure with polarization matrix diag(1, −1)).

System-level use: with ``angle_reference = "los"`` (default) the tabulated (optionally
scaled) angles are translated so that the power-weighted mean angle of each domain (Annex A,
eq. A-2) points to the link's LOS direction (AOD/ZOD from the cell, AOA/ZOA at the UE);
``"table"`` uses the tabulated angles as GCS angles (link-level convention). Random values
(coupling, phases) come from a counter-based generator keyed by the link, so a link always
gets the same realization.

PT-BR: Desvanecimento por clustered delay line CDL-A..E (TR 38.901 V17.0.0 §7.7.1) com padrões de campo de antena,
escalonamento de atraso (§7.7.3, eq. 7.7-1), escalonamento/translação de ângulos (§7.7.5.1, eq. 7.7-5),
escalonamento do fator K (§7.7.6) e Doppler por raio.

Procedimento (§7.7.1): ângulos dos raios = ângulo do cluster + c_AS·α_m (eq. 7.7-0a, α_m da Tab. 7.5-3);
acoplamento aleatório dos raios de um cluster (AOD↔AOA, ZOD↔ZOA, AOD↔ZOD; passo 2); XPR fixo κ = 10^{X/10} por
modelo (eq. 7.7-0b); coeficientes pelos passos 10–11 da §7.5 com todo cluster tratado como cluster "mais fraco"
(sem sub-clusters). CDL-D/E adicionam o raio LOS especular no cluster 1 (estrutura da eq. 7.5-29 com matriz de
polarização diag(1, −1)).

Uso em nível de sistema: com ``angle_reference = "los"`` (padrão) os ângulos tabelados (opcionalmente escalonados) são
transladados para que o ângulo médio ponderado pela potência de cada domínio (Anexo A, eq. A-2) aponte para a
direção LOS do enlace (AOD/ZOD a partir da célula, AOA/ZOA no UE); ``"table"`` usa os ângulos tabelados como
ângulos GCS (convenção em nível de enlace). Os valores aleatórios (acoplamento, fases) vêm de um gerador
baseado em contador indexado pelo enlace, então um enlace sempre recebe a mesma realização.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field

from vektorran.channel import scenario as _scn
from vektorran.channel.fading.cdl_data import (
    CdlModel,
    angular_spread_deg,
    cdl_model,
    fold_zenith,
    mean_angle_deg,
    wrap_deg,
)
from vektorran.channel.fading.ray_base import LinkGeometry, RayFadingBase, RayFadingParams
from vektorran.channel.fading.rays import RaySet
from vektorran.channel.shadowing.fields import hash_normal, hash_uniform
from vektorran.channel.shadowing.lsp_tables import lognormal_params
from vektorran.core.registry import register

M_RAYS = 20
_SALT_PERM, _SALT_PHASE, _SALT_DS = 501, 502, 503
_DOMAINS = ("aod", "aoa", "zod", "zoa")

_REFS = [
    "3GPP TR 38.901 V17.0.0 §7.7.1 (Tab. 7.7.1-1..5, eq. 7.7-0a/b), §7.7.3 (eq. 7.7-1), §7.7.5.1 (eq. 7.7-5), "
    "§7.7.6 (eq. 7.7.6-1/2), Annex A (eq. A-1, A-2)",
    "3GPP TR 38.901 V17.0.0 §7.5 steps 10-11 (eq. 7.5-22, 7.5-25, 7.5-29), Tab. 7.5-3 (ray offsets)",
    "3GPP TR 38.901 V17.0.0 §7.3 (element pattern Tab. 7.3-1, polarization model 2), §7.1 (LCS/GCS)",
]


@register(
    "fading",
    "cdl",
    summary="CDL-A..E (TR 38.901 §7.7.1) with cluster angles, ray coupling, XPR, antenna field patterns and "
    "per-ray Doppler; delay/angle/K scaling; SISO gain per RB (channel) and MIMO H (matrix, v1.2).",
    summary_pt=(
        "CDL-A..E (TR 38.901 §7.7.1) com ângulos de cluster, acoplamento de raios, XPR, "
        "padrões de campo das antenas e Doppler por raio; escalonamento de "
        "atraso/ângulo/K; ganho SISO por RB (channel) e H MIMO (matrix, v1.2)."
    ),
    description=(
        "Each detailed link (top_k_cells strongest cells per UE + serving) gets a CDL realization: tabulated "
        "cluster delays scaled by DS (fixed, scenario median or per-(site,UE) log-normal draw), ray angles "
        "cluster+c_AS·α_m optionally scaled to desired angular spreads (eq. 7.7-5) and translated to the link's "
        "LOS directions, random intra-cluster coupling and initial phases, fixed XPR. Coefficients include the "
        "BS element pattern (Tab. 7.3-1) divided by its LOS-direction gain (the engine applies the antenna "
        "gain). Doppler per ray r̂_rx·v/λ; channel() returns |H|² per RB of a vertical BS element and a "
        "vertical isotropic UE, matrix() the n_rx x n_tx channel in the PortLayout port order."
    ),
    references=_REFS,
    status="tested",
    version="1.0.0",
    author="VektorRAN contributors",
    examples=[
        {"cdl_model": "C", "ds_source": "fixed", "ds_desired_ns": 300, "speed_kmh": 30},
        {"cdl_model": "auto", "ds_source": "median", "scenario": "umi", "speed_kmh": 3, "top_k_cells": 2},
        {"cdl_model": "D", "k_desired_db": 6.0, "asa_desired_deg": 30.0, "angle_reference": "table"},
    ],
)
class CdlFading(RayFadingBase):
    """CDL-A..E fading with antenna patterns and Doppler.

    PT-BR: Desvanecimento CDL-A..E com padrões de antena e Doppler.
    """

    class Params(RayFadingParams):
        scenario: Literal["uma", "umi", "rma", "inh_office"] | None = Field(
            None,
            description="Scenario for the DS statistics (Tab. 7.5-6); None = SystemInfo.scenario (else uma).",
            json_schema_extra={
                "description_pt": (
                    "Cenário para as estatísticas de DS (Tab. 7.5-6); None = SystemInfo.scenario (senão uma)."
                )
            },
        )
        cdl_model: Literal["auto", "A", "B", "C", "D", "E"] = Field(
            "auto",
            description="CDL model; auto = profile_los for LOS links, profile_nlos otherwise.",
            json_schema_extra={
                "description_pt": "Modelo CDL; auto = profile_los para enlaces LOS, profile_nlos caso contrário."
            },
        )
        profile_nlos: Literal["A", "B", "C"] = Field(
            "A",
            description="Model for NLOS/O2I links (auto).",
            json_schema_extra={"description_pt": "Modelo para enlaces NLOS/O2I (auto)."},
        )
        profile_los: Literal["D", "E"] = Field(
            "D",
            description="Model for LOS links (auto).",
            json_schema_extra={"description_pt": "Modelo para enlaces LOS (auto)."},
        )
        ds_source: Literal["median", "lsp", "fixed"] = Field(
            "median",
            description="DS: scenario median 10^µlgDS, per-(site,UE) log-normal draw, or ds_desired_ns.",
            json_schema_extra={
                "description_pt": (
                    "DS: mediana do cenário 10^µlgDS, sorteio log-normal por (site,UE) ou ds_desired_ns."
                )
            },
        )
        ds_desired_ns: float = Field(
            100.0,
            gt=0,
            le=10000,
            description="DS for ds_source=fixed (Tab. 7.7.3-1).",
            json_schema_extra={"unit": "ns", "description_pt": "DS para ds_source=fixed (Tab. 7.7.3-1)."},
        )
        k_desired_db: float | None = Field(
            None,
            description="K-factor for CDL-D/E (None = model value, §7.7.6).",
            json_schema_extra={
                "unit": "dB",
                "description_pt": "Fator K para CDL-D/E (None = valor do modelo, §7.7.6).",
            },
        )
        asd_desired_deg: float | None = Field(
            None,
            gt=0,
            le=180,
            description="Desired ASD (eq. 7.7-5); None = table.",
            json_schema_extra={"unit": "deg", "description_pt": "ASD desejado (eq. 7.7-5); None = tabela."},
        )
        asa_desired_deg: float | None = Field(
            None,
            gt=0,
            le=180,
            description="Desired ASA (eq. 7.7-5); None = table.",
            json_schema_extra={"unit": "deg", "description_pt": "ASA desejado (eq. 7.7-5); None = tabela."},
        )
        zsd_desired_deg: float | None = Field(
            None,
            gt=0,
            le=90,
            description="Desired ZSD (eq. 7.7-5); None = table.",
            json_schema_extra={"unit": "deg", "description_pt": "ZSD desejado (eq. 7.7-5); None = tabela."},
        )
        zsa_desired_deg: float | None = Field(
            None,
            gt=0,
            le=90,
            description="Desired ZSA (eq. 7.7-5); None = table.",
            json_schema_extra={"unit": "deg", "description_pt": "ZSA desejado (eq. 7.7-5); None = tabela."},
        )
        angle_reference: Literal["los", "table"] = Field(
            "los",
            description="Translate the mean angles to the link LOS directions, or use the table angles.",
            json_schema_extra={
                "description_pt": (
                    "Translada os ângulos médios para as direções LOS do enlace, ou usa os ângulos da tabela."
                )
            },
        )

    params: Params

    def reset(self, info) -> None:
        super().reset(info)
        self._models: dict[str, CdlModel] = {}
        self._scaled: dict[str, dict[str, np.ndarray]] = {}

    @property
    def scenario(self) -> str:
        return _scn.resolve(self.params.scenario, self.info)

    # ------------------------------------------------------------------ models / modelos
    def _names(self) -> tuple[str, ...]:
        p = self.params
        return (p.cdl_model,) if p.cdl_model != "auto" else (p.profile_los, p.profile_nlos)

    def model(self, name: str) -> CdlModel:
        m = self._models.get(name)
        if m is None:
            m = cdl_model(name, self.params.k_desired_db if name in ("D", "E") else None)
            self._models[name] = m
        return m

    def scaled_offsets(self, name: str) -> dict[str, np.ndarray]:
        """Per domain: (ray angle − model mean) after the angle scaling of eq. 7.7-5 [N,20], and
        the model mean (key ``mean_<domain>``) — LOS ray (CDL-D/E) at index [n=0] cluster angle.

        PT-BR: Por domínio: (ângulo do raio − média do modelo) após o escalonamento de ângulos da eq. 7.7-5 [N,20], e a
        média do modelo (chave ``mean_<domain>``) — o raio LOS (CDL-D/E) fica no índice [n=0] com o ângulo do cluster.
        """
        out = self._scaled.get(name)
        if out is not None:
            return out
        m = self.model(name)
        p = self.params
        ang = m.ray_angles()
        pw = np.repeat(m.powers[:, None] / M_RAYS, M_RAYS, axis=1)
        desired = {"aod": p.asd_desired_deg, "aoa": p.asa_desired_deg, "zod": p.zsd_desired_deg,
                   "zoa": p.zsa_desired_deg}  # fmt: skip
        out = {}
        for d in _DOMAINS:
            los_a = np.array([getattr(m, d)[0]])
            a_all = np.concatenate([ang[d].ravel(), los_a])
            p_all = np.concatenate([pw.ravel(), [m.los_power]])
            mu = float(mean_angle_deg(a_all, p_all))
            as_m = float(angular_spread_deg(a_all, p_all))
            sc = 1.0 if (want := desired[d]) is None or as_m <= 0 else want / as_m
            out[d] = sc * wrap_deg(ang[d] - mu)
            out["los_" + d] = sc * wrap_deg(los_a - mu)
            out["mean_" + d] = np.array([mu])
            out["as_" + d] = np.array([as_m])
        self._scaled[name] = out
        return out

    def _n_clusters(self) -> int:
        return max(self.model(n).n_clusters for n in self._names())

    def _structure(self) -> tuple[np.ndarray, int]:
        n = self._n_clusters()
        starts = np.concatenate([[0], 1 + M_RAYS * np.arange(n)]).astype(np.intp)
        return starts, 1 + n * M_RAYS

    # ------------------------------------------------------------------ per link / por enlace
    def _link_model(self, geo: LinkGeometry) -> np.ndarray:
        names = self._names()
        if len(names) == 1:
            return np.zeros(geo.los.size, dtype=np.int64)
        return np.where(geo.los & ~geo.indoor, 0, 1).astype(np.int64)

    def _prop_state(self, geo: LinkGeometry) -> np.ndarray:
        st = np.where(geo.los, 0, 1)
        if self.scenario != "inh_office":
            st = np.where(geo.indoor, 2, st)
        return st

    def _ds_s(self, geo: LinkGeometry) -> np.ndarray:
        p = self.params
        if p.ds_source == "fixed":
            return np.full(geo.los.size, p.ds_desired_ns * 1e-9)
        info = self.info
        assert info is not None
        st = self._prop_state(geo)
        mu = np.empty(st.size)
        sg = np.empty(st.size)
        for s in np.unique(st):
            m, g = lognormal_params(self.scenario, ("LOS", "NLOS", "O2I")[int(s)], info.fc_ghz)["DS"]
            mu[st == s], sg[st == s] = m, g
        if p.ds_source == "median":
            return 10.0**mu
        z = hash_normal(self._hseed, _SALT_DS, geo.sites + 1, geo.ues)
        return 10.0 ** (mu + sg * z)

    def _signature(self, geo: LinkGeometry) -> np.ndarray:
        return self._link_model(geo) * 8 + self._prop_state(geo)

    def _rays(self, geo: LinkGeometry, t: float) -> RaySet:
        k = geo.los.size
        n_max = self._n_clusters()
        starts, n_r = self._structure()
        names = self._names()
        midx = self._link_model(geo)
        ds = self._ds_s(geo)
        key = (geo.cells.astype(np.int64) << 32) + geo.ues.astype(np.int64)
        ang = {d: np.zeros((k, n_r)) for d in _DOMAINS}
        power = np.zeros((k, n_r))
        tau = np.zeros((k, starts.size))
        inv_xpr = np.zeros((k, n_r))
        n_idx = np.arange(n_max, dtype=np.uint64)
        m_idx = np.arange(M_RAYS, dtype=np.uint64)
        # random coupling (step 2): AOA, ZOA, ZOD offsets permuted w.r.t. the natural AOD order
        # PT: acoplamento aleatório (passo 2): offsets de AOA, ZOA e ZOD permutados em relação à ordem natural de AOD
        perms = {}
        for j, d in enumerate(("aoa", "zoa", "zod")):
            u = hash_uniform(self._hseed, _SALT_PERM, j, key[:, None, None].astype(np.uint64), n_idx[None, :, None],
                             m_idx[None, None, :])  # fmt: skip
            perms[d] = np.argsort(u, axis=-1)
        targets = {"aod": geo.aod_los, "aoa": geo.aoa_los, "zod": geo.zod_los, "zoa": geo.zoa_los}
        for mi, name in enumerate(names):
            rows = np.flatnonzero(midx == mi)
            if rows.size == 0:
                continue
            m = self.model(name)
            n = m.n_clusters
            off = self.scaled_offsets(name)
            power[rows, 0] = m.los_power
            power[rows, 1 : 1 + n * M_RAYS] = np.repeat(m.powers / M_RAYS, M_RAYS)[None, :]
            inv_xpr[rows] = 10.0 ** (-m.xpr_db / 20.0)
            tau[rows, 0] = m.delays[0] * ds[rows]
            tau[rows, 1 : 1 + n] = m.delays[None, :] * ds[rows, None]
            for d in _DOMAINS:
                base = off[d]  # [n, 20]
                if d in perms:
                    pr = perms[d][rows][:, :n, :]
                    rel = np.take_along_axis(np.broadcast_to(base, (rows.size, n, M_RAYS)), pr, axis=2)
                else:
                    rel = np.broadcast_to(base, (rows.size, n, M_RAYS))
                ref = (
                    targets[d][rows]
                    if self.params.angle_reference == "los"
                    else np.full(rows.size, off["mean_" + d][0])
                )
                ang[d][rows, 1 : 1 + n * M_RAYS] = rel.reshape(rows.size, -1) + ref[:, None]
                ang[d][rows, 0] = off["los_" + d][0] + ref
        for d in ("zod", "zoa"):
            ang[d] = fold_zenith(ang[d])
        for d in ("aod", "aoa"):
            ang[d] = wrap_deg(ang[d])
        r_idx = np.arange(n_r, dtype=np.uint64)[None, :, None]
        q_idx = np.arange(4, dtype=np.uint64)[None, None, :]
        u = hash_uniform(self._hseed, _SALT_PHASE, key[:, None, None].astype(np.uint64), r_idx, q_idx)
        phases = (2.0 * u - 1.0) * np.pi
        los = np.zeros(n_r, dtype=bool)
        los[0] = True
        return RaySet(ang["zoa"], ang["aoa"], ang["zod"], ang["aod"], power, inv_xpr, phases, los, starts, tau)
