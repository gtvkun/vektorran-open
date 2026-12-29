"""TR 38.901 V17.0.0 §7.5 stochastic cluster channel (``fading/stochastic_38901``), steps 4–11,
with the spatially-consistent mobility update of §7.6.3.2 (procedure A).

Per (site, UE, state) pair — identical for co-sited sectors (§7.5 "the outcome of Steps 1-9
shall be identical ...") — the model draws:

* step 4: correlated LSPs (DS, ASD, ASA, ZSD, ZSA, K) from the shared
  :class:`~vektorran.channel.shadowing.lsp.LspGenerator` (the same vector as the SF of
  ``shadowing/lsp_coupled`` when that component is used), clipped to ASA/ASD ≤ 104°,
  ZSA/ZSD ≤ 52°;
* step 5: cluster delays τ_n = sort(−r_τ DS ln X_n − min) (eq. 7.5-1/2), LOS scaling by C_τ
  (eq. 7.5-3/4);
* step 6: powers P_n ∝ exp(−τ_n (r_τ−1)/(r_τ DS)) 10^{−Z_n/10} (eq. 7.5-5/6), LOS
  P_1,LOS = K_R/(K_R+1) and the angle powers of eq. 7.5-8; clusters 25 dB below the strongest
  (angle powers in LOS) are removed, without renormalization (option);
* step 7: AOA/AOD (wrapped Gaussian, eq. 7.5-9..13) and ZOA/ZOD (Laplacian, eq. 7.5-14..20)
  with C_φ/C_θ of Tab. 7.5-2/7.5-4 (N of the parameter table), LOS forcing (eq. 7.5-12/17),
  ZOD offset (Tab. 7.5-7..10), ray offsets c·α_m (Tab. 7.5-3) and (3/8)10^{µlgZSD} for ZOD;
* step 8: random coupling of rays inside each cluster, inside each sub-cluster for the two
  strongest clusters (Tab. 7.5-5);
* step 9: XPR per ray (eq. 7.5-21); step 10: four initial phases per ray;
* step 11 (:mod:`~vektorran.channel.fading.rays`): coefficients with the BS element field
  pattern, polarization, Doppler; the two strongest clusters split in three sub-clusters at
  τ_n + {0, 1.28, 2.56}·c_DS (eq. 7.5-26/27); LOS ray (eq. 7.5-29/30).

Random variables are counter-based (keyed by site, UE, state, cluster, ray), so a link always
gets the same realization whatever else is simulated. With ``spatial_consistency=True`` the
cluster random variables (delay draws, cluster shadowing, angle offsets and signs) are read
from spatially correlated fields with the correlation distances of Tab. 7.6.3.1-2
(§7.6.3.1); ray variables (coupling, XPR, phases) stay per link (CONFERIR, see
``docs/standards_check.md``).

Mobility (``procedure_a=True``): when a UE has moved ``update_distance_m`` since the last
update of a pair, the cluster delays, angles and powers evolve in ≤ 1 m steps following the
geometry of §7.6.3.2 procedure A: delays change by −r̂_rx·Δx/c, arrival angles rotate as
seen from the moving UE at path length c·τ̃_n, departure angles through the mirrored
displacement (random sign X_n per cluster, fixed in the drop), LOS cluster/ray follow the
exact LOS geometry, powers are recomputed from the new delays (step 6) with the drop's Z_n.
The ray Doppler phases stay continuous across updates.

PT-BR: Canal estocástico por clusters da TR 38.901 V17.0.0 §7.5 (``fading/stochastic_38901``), passos 4–11, com a
atualização de mobilidade espacialmente consistente da §7.6.3.2 (procedimento A).

Por par (sítio, UE, estado) — idêntico para setores co-localizados (§7.5: o resultado dos passos 1-9 deve ser
idêntico ...) — o modelo sorteia:

* passo 4: LSPs correlacionados (DS, ASD, ASA, ZSD, ZSA, K) do
  :class:`~vektorran.channel.shadowing.lsp.LspGenerator` compartilhado (o mesmo vetor do SF de
  ``shadowing/lsp_coupled`` quando esse componente é usado), limitados a ASA/ASD ≤ 104°, ZSA/ZSD ≤ 52°;
* passo 5: atrasos dos clusters τ_n = sort(−r_τ DS ln X_n − min) (eq. 7.5-1/2), escalonamento LOS por C_τ
  (eq. 7.5-3/4);
* passo 6: potências P_n ∝ exp(−τ_n (r_τ−1)/(r_τ DS)) 10^{−Z_n/10} (eq. 7.5-5/6), LOS P_1,LOS = K_R/(K_R+1) e
  as potências angulares da eq. 7.5-8; clusters 25 dB abaixo do mais forte (potências angulares em LOS) são
  removidos, sem renormalização (opção);
* passo 7: AOA/AOD (gaussiana enrolada, eq. 7.5-9..13) e ZOA/ZOD (laplaciana, eq. 7.5-14..20) com C_φ/C_θ das
  Tab. 7.5-2/7.5-4 (N da tabela de parâmetros), imposição LOS (eq. 7.5-12/17), offset de ZOD (Tab. 7.5-7..10),
  offsets de raio c·α_m (Tab. 7.5-3) e (3/8)10^{µlgZSD} para ZOD;
* passo 8: acoplamento aleatório dos raios dentro de cada cluster, e dentro de cada sub-cluster para os dois
  clusters mais fortes (Tab. 7.5-5);
* passo 9: XPR por raio (eq. 7.5-21); passo 10: quatro fases iniciais por raio;
* passo 11 (:mod:`~vektorran.channel.fading.rays`): coeficientes com o padrão de campo do elemento da BS,
  polarização, Doppler; os dois clusters mais fortes divididos em três sub-clusters em
  τ_n + {0, 1.28, 2.56}·c_DS (eq. 7.5-26/27); raio LOS (eq. 7.5-29/30).

As variáveis aleatórias são baseadas em contador (indexadas por sítio, UE, estado, cluster, raio), então um
enlace sempre recebe a mesma realização, independentemente do que mais é simulado. Com
``spatial_consistency=True`` as variáveis aleatórias de cluster (sorteios de atraso, sombreamento de cluster,
offsets e sinais de ângulo) são lidas de campos espacialmente correlacionados com as distâncias de correlação
da Tab. 7.6.3.1-2 (§7.6.3.1); as variáveis de raio (acoplamento, XPR, fases) continuam por enlace (CONFERIR,
ver ``docs/standards_check.md``).

Mobilidade (``procedure_a=True``): quando um UE se moveu ``update_distance_m`` desde a última atualização de um
par, os atrasos, ângulos e potências dos clusters evoluem em passos de ≤ 1 m seguindo a geometria do
procedimento A da §7.6.3.2: os atrasos mudam de −r̂_rx·Δx/c, os ângulos de chegada giram como vistos do UE em
movimento a um comprimento de percurso c·τ̃_n, os ângulos de partida pelo deslocamento espelhado (sinal
aleatório X_n por cluster, fixo na realização), o cluster/raio LOS segue a geometria LOS exata, e as potências são
recalculadas a partir dos novos atrasos (passo 6) com o Z_n da realização. As fases Doppler dos raios continuam
contínuas entre atualizações.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field

from vektorran.channel import scenario as _scn
from vektorran.channel.fading.cdl_data import fold_zenith, wrap_deg
from vektorran.channel.fading.cluster_tables import (
    RAY_OFFSETS,
    RAY_ORDER,
    RAY_SUBCLUSTER,
    SSP_DCOR_M,
    SUBCLUSTER_DELAY,
    c_phi,
    c_tau,
    c_theta,
    cluster_params,
)
from vektorran.channel.fading.ray_base import LinkGeometry, RayFadingBase, RayFadingParams
from vektorran.channel.fading.rays import SPEED_OF_LIGHT, RaySet
from vektorran.channel.shadowing.fields import CorrelatedFieldBank, hash_normal, hash_uniform
from vektorran.channel.shadowing.lsp import LspGenerator, find_generator
from vektorran.channel.shadowing.lsp_tables import k_factor_db, lognormal_params, zsd_params
from vektorran.core.registry import register

M_RAYS = 20
STATES = ("LOS", "NLOS", "O2I")
_SALT = {"X": 601, "Z": 602, "Y": 603, "S": 604, "perm": 605, "xpr": 606, "phase": 607, "mirror": 608, "lsp": 609}
_ALPHA_POS = RAY_OFFSETS[RAY_ORDER]  # offsets in canonical (sub-cluster contiguous) ray order
# PT: offsets na ordem canônica de raios (sub-clusters contíguos)
_ANG = ("aoa", "aod", "zoa", "zod")

_REFS = [
    "3GPP TR 38.901 V17.0.0 §7.5 steps 4-11 (eq. 7.5-1..7.5-30), Tab. 7.5-2..7.5-11",
    "3GPP TR 38.901 V17.0.0 §7.6.3.1 (Tab. 7.6.3.1-2), §7.6.3.2 procedure A (eq. 7.6-9..7.6-14)",
    "IST-WINNER II D1.1.2 v1.2 §3.3.1 (correlated LSP generation)",
    "3GPP TR 38.901 V17.0.0 §7.3 (Tab. 7.3-1 element pattern), §7.1 (LCS/GCS, eq. 7.1-11)",
]


class _Pairs:
    """Struct-of-arrays store of the small-scale parameters of (site, UE, state) pairs.

    PT-BR: Armazenamento struct-of-arrays dos parâmetros de pequena escala de pares (sítio, UE, estado).
    """

    def __init__(self) -> None:
        self.row: dict[int, int] = {}
        self.data: dict[str, np.ndarray] = {}
        self.n = 0

    def add(self, keys: np.ndarray, cols: dict[str, np.ndarray]) -> None:
        k = keys.size
        if k == 0:
            return
        if not self.data:
            cap = max(64, 2 * k)
            self.data = {n: np.zeros((cap, *v.shape[1:]), dtype=v.dtype) for n, v in cols.items()}
        cap = next(iter(self.data.values())).shape[0]
        if self.n + k > cap:
            new = max(2 * cap, self.n + k)
            for n, v in self.data.items():
                g = np.zeros((new, *v.shape[1:]), dtype=v.dtype)
                g[: self.n] = v[: self.n]
                self.data[n] = g
        for n, v in cols.items():
            self.data[n][self.n : self.n + k] = v
        for i, key in enumerate(keys.tolist()):
            self.row[key] = self.n + i
        self.n += k

    def rows(self, keys: np.ndarray) -> np.ndarray:
        return np.fromiter((self.row.get(k, -1) for k in keys.tolist()), dtype=np.int64, count=keys.size)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.data[name]


@register(
    "fading",
    "stochastic_38901",
    summary="TR 38.901 §7.5 cluster model (steps 4-11): correlated LSPs (coupled with lsp_coupled SF), "
    "clusters/rays, LOS K-factor, pruning, sub-clusters, XPR, antenna patterns, Doppler; procedure A mobility.",
    summary_pt=(
        "Modelo de clusters do TR 38.901 §7.5 (passos 4-11): LSPs correlacionados "
        "(acoplados ao SF de lsp_coupled), clusters/raios, fator K LOS, poda, "
        "subclusters, XPR, padrões de antena, Doppler; mobilidade pelo procedimento A."
    ),
    description=(
        "Full stochastic channel per (site, UE) for the top_k_cells strongest cells of each UE (serving always). "
        "LSPs from the shared correlated LSP generator (shadowing/lsp_coupled publishes it; otherwise an own one "
        "with the same tables). Steps 5-10 vectorized over pairs (co-sited sectors identical), step 11 per cell "
        "with the BS element pattern (divided by the LOS-direction gain: the engine applies the antenna gain). "
        "channel(): SISO |H|² per RB; matrix() (v1.2): n_rx x n_tx H in PortLayout order. Mobility by §7.6.3.2 "
        "procedure A (≤1 m steps), optional spatially consistent cluster variables (§7.6.3.1)."
    ),
    references=_REFS,
    status="tested",
    version="1.0.0",
    author="VektorRAN contributors",
    examples=[
        {"scenario": "uma", "top_k_cells": 4},
        {"scenario": "umi", "spatial_consistency": True, "speed_kmh": 30, "top_k_cells": 2},
        {"scenario": "inh_office", "polarization": False, "bs_element": "isotropic", "top_k_cells": 3},
    ],
)
class Stochastic38901Fading(RayFadingBase):
    """TR 38.901 §7.5 stochastic cluster channel.

    PT-BR: Canal estocástico por clusters da TR 38.901 §7.5.
    """

    class Params(RayFadingParams):
        scenario: Literal["uma", "umi", "rma", "inh_office"] | None = Field(
            None,
            description="TR 38.901 scenario; None = SystemInfo.scenario (else uma).",
            json_schema_extra={"description_pt": "Cenário do TR 38.901; None = SystemInfo.scenario (senão uma)."},
        )
        pruning_db: float = Field(-25.0, le=0, description="Remove clusters below max − |x| dB (step 6).",
                                  json_schema_extra={"unit": "dB",
                                      "description_pt": "Remove clusters abaixo de max − |x| dB (passo 6)."},
                                  )  # fmt: skip
        renormalize_after_pruning: bool = Field(
            False,
            description="Rescale the kept cluster powers to sum 1.",
            json_schema_extra={"description_pt": "Reescala as potências dos clusters mantidos para somarem 1."},
        )
        procedure_a: bool = Field(
            True,
            description="Spatially consistent mobility update (§7.6.3.2 procedure A).",
            json_schema_extra={
                "description_pt": "Atualização de mobilidade espacialmente consistente (§7.6.3.2, procedimento A)."
            },
        )
        update_distance_m: float = Field(
            1.0, gt=0, le=10, description="UE displacement that triggers a procedure-A update.",
            json_schema_extra={"unit": "m",
                           "description_pt": "Deslocamento do UE que dispara uma atualização do procedimento A."},
        )  # fmt: skip
        spatial_consistency: bool = Field(
            False,
            description="Cluster random variables from spatial fields (§7.6.3.1).",
            json_schema_extra={
                "description_pt": "Variáveis aleatórias dos clusters a partir de campos espaciais (§7.6.3.1)."
            },
        )
        ssp_sinusoids: int = Field(
            200,
            ge=50,
            le=2000,
            description="Sinusoids per cluster-variable field.",
            json_schema_extra={"description_pt": "Senoides por campo de variável de cluster."},
        )
        lsp_spatial: bool = Field(
            True,
            description="Spatially correlated LSPs when no lsp_coupled generator exists.",
            json_schema_extra={
                "description_pt": "LSPs espacialmente correlacionados quando não há gerador lsp_coupled."
            },
        )
        lsp_sinusoids: int = Field(
            400,
            ge=50,
            le=5000,
            description="Sinusoids per LSP field (own generator).",
            json_schema_extra={"description_pt": "Senoides por campo de LSP (gerador próprio)."},
        )
        table_version: Literal["v17", "2016"] = Field(
            "v17",
            description="Tab. 7.5-6 version: v17 (TR 38.901 V17.0.0) or 2016 (TR 38.900 V14.0.0, the parameter set "
            "of the 2016 calibration campaigns; UMa/UMi O2I and InH-Office). Must match shadowing/lsp_coupled. "
            "Calibration only.",
            json_schema_extra={
                "description_pt": (
                    "Versão da Tabela 7.5-6: v17 (TR 38.901 V17.0.0) ou 2016 (TR 38.900 V14.0.0, o "
                    "conjunto de parâmetros das campanhas de calibração de 2016; UMa/UMi O2I e "
                    "InH-Office). Deve coincidir com shadowing/lsp_coupled. Apenas para calibração."
                )
            },
        )
        los_zenith_scaling: bool = Field(
            True,
            description="Apply the LOS K-factor correction of C_θ (eq. 7.5-15) to ZOA/ZOD. False = C_θ^NLOS also "
            "for LOS links (not the standard; probe reproducing the 2016 calibration campaigns). Calibration only.",
            json_schema_extra={
                "description_pt": (
                    "Aplica a correção do fator K LOS de C_θ (eq. 7.5-15) a ZOA/ZOD. False = C_θ^NLOS "
                    "também para enlaces LOS (fora da norma; teste que reproduz as campanhas de "
                    "calibração de 2016). Apenas para calibração."
                )
            },
        )

    params: Params

    def reset(self, info) -> None:
        super().reset(info)
        self._pairs = _Pairs()
        self._gen: LspGenerator | None = None
        self._ssp_bank: CorrelatedFieldBank | None = None
        self._link_pair = np.zeros(0, dtype=np.int64)
        sc = self.scenario
        self._n_max = max(cluster_params(sc, s, info.fc_ghz, self.params.table_version).n_clusters for s in STATES)

    @property
    def scenario(self) -> str:
        return _scn.resolve(self.params.scenario, self.info)

    # ------------------------------------------------------------------ structure / estrutura
    def _structure(self) -> tuple[np.ndarray, int]:
        n = self._n_max
        starts = [0]
        pos = 1
        for _ in range(2):
            for cnt in (10, 6, 4):
                starts.append(pos)
                pos += cnt
        for _ in range(n - 2):
            starts.append(pos)
            pos += M_RAYS
        return np.asarray(starts, dtype=np.intp), 1 + n * M_RAYS

    # ------------------------------------------------------------------ pairs / pares
    def _prop_state(self, geo: LinkGeometry) -> np.ndarray:
        st = np.where(geo.los, 0, 1)
        if self.scenario != "inh_office":
            st = np.where(geo.indoor, 2, st)
        return st.astype(np.int64)

    def _pair_keys(self, geo: LinkGeometry) -> np.ndarray:
        n_u = int(self._shape[1]) if self._shape[1] else int(geo.ues.max()) + 1
        return (geo.sites.astype(np.int64) * n_u + geo.ues.astype(np.int64)) * 3 + self._prop_state(geo)

    def _signature(self, geo: LinkGeometry) -> np.ndarray:
        return self._prop_state(geo)

    def _generator(self, geo: LinkGeometry) -> LspGenerator:
        if self._gen is None:
            gen = find_generator(self.layout, (self.scenario,))
            if gen is None:
                lay = self.layout
                pts = [geo.ue_xy]
                if lay is not None:
                    pts.append(np.asarray(lay.cell_pos_m, dtype=float)[:, :2])
                allp = np.concatenate(pts)
                lo, hi = allp.min(axis=0) - 200.0, allp.max(axis=0) + 200.0
                seed = int(hash_uniform(self._hseed, _SALT["lsp"])[0] * 2**62)
                bbox = (lo[0], lo[1], hi[0], hi[1])
                gen = LspGenerator(
                    self.scenario,
                    seed,
                    spatial=self.params.lsp_spatial,
                    bbox=bbox,
                    n_sinusoids=self.params.lsp_sinusoids,
                    table_version=self.params.table_version,
                )
            elif getattr(gen, "table_version", "v17") != self.params.table_version:
                raise ValueError(
                    f"fading table_version {self.params.table_version!r} differs from the lsp_coupled generator's "
                    f"{gen.table_version!r}"
                )
            self._gen = gen
        return self._gen

    def _crv(self, var: str, sub: int, keys: np.ndarray, info: dict[str, np.ndarray], normal: bool) -> np.ndarray:
        """Cluster random variable [L, N_max] (U(0,1) or N(0,1)): hashed per pair, or spatially
        consistent fields per (site, state, floor, cluster) (§7.6.3.1).

        PT-BR: Variável aleatória de cluster [L, N_max] (U(0,1) ou N(0,1)): hash por par, ou campos espacialmente
        consistentes por (sítio, estado, andar, cluster) (§7.6.3.1).
        """
        n = self._n_max
        if not self.params.spatial_consistency:
            f = hash_normal if normal else hash_uniform
            return f(
                self._hseed, _SALT[var], sub, keys[:, None].astype(np.uint64), np.arange(n, dtype=np.uint64)[None, :]
            )
        if self._ssp_bank is None:
            seed = int(hash_uniform(self._hseed, _SALT[var] + 1000)[0] * 2**62)
            self._ssp_bank = CorrelatedFieldBank((-1.0, -1.0, 1.0, 1.0), seed=seed, method="sos",
                                                 n_sinusoids=self.params.ssp_sinusoids)  # fmt: skip
        out = np.empty((keys.size, n))
        grp = np.stack([info["site"], info["state"], info["floor"]], axis=1)
        ug, inv = np.unique(grp, axis=0, return_inverse=True)
        for gi, (s, e, fl) in enumerate(ug):
            m = inv.ravel() == gi
            dcor = SSP_DCOR_M[self.scenario][STATES[int(e)]]
            for c in range(n):
                key = ("SSP", var, sub, c, int(s), int(e), int(fl))
                out[m, c] = (self._ssp_bank.normal if normal else self._ssp_bank.uniform)(key, dcor, info["xy"][m])
        return out

    def _make_pairs(self, geo: LinkGeometry, keys: np.ndarray) -> None:
        """Steps 4-10 (cluster level) for new pairs (one representative link per pair).

        PT-BR: Passos 4-10 (nível de cluster) para pares novos (um enlace representativo por par).
        """
        info = self.info
        assert info is not None
        sc, fc = self.scenario, info.fc_ghz
        state = self._prop_state(geo)
        L, n_max = keys.size, self._n_max
        # ---- step 4: LSPs
        # PT: ---- passo 4: LSPs
        gen = self._generator(geo)
        s_lsp = np.zeros((7, L))
        grp = np.stack([geo.sites, state, geo.floor], axis=1)
        ug, inv = np.unique(grp, axis=0, return_inverse=True)
        inv = inv.ravel()
        for gi, (s, e, fl) in enumerate(ug):
            m = inv == gi
            s_lsp[:, m] = gen.normals(int(s), int(e), int(fl), geo.ue_xy[m], geo.ues[m])
        lsp = {n: np.zeros(L) for n in ("DS", "ASD", "ASA", "ZSA")}
        cp = {n: np.zeros(L) for n in ("r_tau", "xpr_mu", "xpr_sigma", "n_tab", "c_ds", "c_asd", "c_asa", "c_zsa",
                                        "zeta")}  # fmt: skip
        for e in np.unique(state):
            m = state == e
            ln = lognormal_params(sc, STATES[int(e)], fc, self.params.table_version)
            for j, n in zip((2, 3, 4, 6), ("DS", "ASD", "ASA", "ZSA"), strict=True):
                mu, sg = ln[n]
                lsp[n][m] = 10.0 ** (mu + sg * s_lsp[j, m])
            p = cluster_params(sc, STATES[int(e)], fc, self.params.table_version)
            for n, v in (("r_tau", p.r_tau), ("xpr_mu", p.xpr_mu_db), ("xpr_sigma", p.xpr_sigma_db),
                         ("n_tab", p.n_clusters), ("c_ds", p.c_ds_ns * 1e-9), ("c_asd", p.c_asd_deg),
                         ("c_asa", p.c_asa_deg), ("c_zsa", p.c_zsa_deg), ("zeta", p.zeta_db)):  # fmt: skip
                cp[n][m] = v
        mu_z, sg_z, off_zod = zsd_params(
            sc, geo.los, geo.d2d, geo.h_ut, geo.h_bs, fc, state == 2, version=self.params.table_version
        )
        zsd = 10.0 ** (mu_z + sg_z * s_lsp[5])
        is_los = state == 0
        mk, sk = k_factor_db(sc, fc, self.params.table_version)
        k_db = np.where(is_los, mk + sk * s_lsp[1], -np.inf)
        asd, asa = np.minimum(lsp["ASD"], 104.0), np.minimum(lsp["ASA"], 104.0)
        zsa, zsd = np.minimum(lsp["ZSA"], 52.0), np.minimum(zsd, 52.0)
        ds = lsp["DS"]
        kr = np.where(is_los, 10.0 ** (np.where(is_los, k_db, 0.0) / 10.0), 0.0)
        n_tab = cp["n_tab"].astype(np.int64)
        valid = np.arange(n_max)[None, :] < n_tab[:, None]
        cinfo = {"site": geo.sites, "state": state, "floor": geo.floor, "xy": geo.ue_xy}
        # ---- step 5: delays
        # PT: ---- passo 5: atrasos
        x = np.clip(self._crv("X", 0, keys, cinfo, False), 1e-12, 1.0)
        tau_p = np.where(valid, -cp["r_tau"][:, None] * ds[:, None] * np.log(x), np.inf)
        tau_p = tau_p - np.min(tau_p, axis=1, keepdims=True)
        order = np.argsort(tau_p, axis=1, kind="stable")
        tau = np.take_along_axis(tau_p, order, axis=1)
        tau = np.where(np.isfinite(tau), tau, 0.0)
        # ---- step 6: powers (unscaled delays)
        # PT: ---- passo 6: potências (atrasos não escalonados)
        z = self._crv("Z", 0, keys, cinfo, True) * cp["zeta"][:, None]
        z = np.take_along_axis(z, order, axis=1)
        rt = cp["r_tau"][:, None]
        pp = np.where(valid, np.exp(-tau * (rt - 1.0) / (rt * ds[:, None])) * 10.0 ** (-z / 10.0), 0.0)
        pn = pp / pp.sum(axis=1, keepdims=True)
        p_ang = np.where(is_los[:, None], pn / (kr[:, None] + 1.0), pn)
        p_ang[:, 0] += np.where(is_los, kr / (kr + 1.0), 0.0)
        keep = valid & (p_ang >= p_ang.max(axis=1, keepdims=True) * 10.0 ** (-abs(self.params.pruning_db) / 10.0))
        if self.params.renormalize_after_pruning:
            pn = np.where(keep, pn, 0.0)
            pn = pn / pn.sum(axis=1, keepdims=True)
        ratio = np.where(keep, p_ang / p_ang.max(axis=1, keepdims=True), 1.0)
        # LOS delay scaling (eq. 7.5-3/4), used only in the impulse response
        # PT: escalonamento de atraso LOS (eq. 7.5-3/4), usado apenas na resposta ao impulso
        ctau = np.where(is_los, c_tau(np.where(is_los, k_db, 0.0)), 1.0)
        tau_ir = tau / ctau[:, None]
        # ---- step 7: angles
        # PT: ---- passo 7: ângulos
        kk = np.where(is_los, k_db, 0.0)
        cphi = np.array([c_phi(int(n), bool(lo), float(k)) for n, lo, k in zip(n_tab, is_los, kk, strict=True)])
        # C_θ: LOS correction of eq. 7.5-15 unless the calibration probe disables it
        # PT: C_θ: correção LOS da eq. 7.5-15, salvo se a sonda de calibração a desativa
        los_th = is_los & self.params.los_zenith_scaling
        cth = np.array([c_theta(int(n), bool(lo), float(k)) for n, lo, k in zip(n_tab, los_th, kk, strict=True)])
        ln_r = np.log(np.clip(ratio, 1e-300, 1.0))
        spreads = {"aoa": asa, "aod": asd, "zoa": zsa, "zod": zsd}
        los_dir = {"aoa": geo.aoa_los, "aod": geo.aod_los, "zoa": geo.zoa_los, "zod": geo.zod_los}
        ang: dict[str, np.ndarray] = {}
        for j, d in enumerate(_ANG):
            s_ = spreads[d][:, None]
            if d in ("aoa", "aod"):
                prime = 2.0 * (s_ / 1.4) * np.sqrt(-ln_r) / cphi[:, None]
            else:
                prime = -s_ * ln_r / cth[:, None]
            sign = np.where(np.take_along_axis(self._crv("S", j, keys, cinfo, False), order, axis=1) < 0.5, -1.0, 1.0)
            y = np.take_along_axis(self._crv("Y", j, keys, cinfo, True), order, axis=1) * (s_ / 7.0)
            core = sign * prime + y
            if d == "zoa":
                ref = np.where(state == 2, 90.0, los_dir[d])
            elif d == "zod":
                ref = los_dir[d] + np.where(is_los, 0.0, off_zod)
            else:
                ref = los_dir[d]
            a = core + ref[:, None]
            a_los = core - core[:, :1] + los_dir[d][:, None]  # eq. 7.5-12 / 7.5-17
            ang[d] = np.where(is_los[:, None], a_los, a)
        # ---- cluster order in the ray layout: two strongest (by P_n) first, then by delay
        # PT: ---- ordem dos clusters no layout de raios: os dois mais fortes (por P_n) primeiro, depois por atraso
        pk = np.where(keep, pn, -1.0)
        top2 = np.argsort(-pk, axis=1, kind="stable")[:, :2]
        rest_mask = np.ones((L, n_max), dtype=bool)
        np.put_along_axis(rest_mask, top2, False, axis=1)
        rest = np.argsort(np.where(rest_mask, np.arange(n_max)[None, :], n_max + np.arange(n_max)[None, :]), axis=1)
        slot = np.concatenate([top2, rest[:, : n_max - 2]], axis=1)
        mirror = np.where(hash_uniform(self._hseed, _SALT["mirror"], keys[:, None].astype(np.uint64),
                                       np.arange(n_max, dtype=np.uint64)[None, :]) < 0.5, -1.0, 1.0)  # fmt: skip
        d3d0 = geo.d3d
        bs_xy = geo.ue_xy - geo.d2d[:, None] * np.column_stack([np.cos(np.radians(geo.aod_los)),
                                                                np.sin(np.radians(geo.aod_los))])  # fmt: skip
        cols = {
            "state": state, "kr": kr, "k_db": k_db, "ds": ds, "asd": asd, "asa": asa, "zsa": zsa, "zsd": zsd,
            "mu_zsd": mu_z, "r_tau": cp["r_tau"], "xpr_mu": cp["xpr_mu"], "xpr_sigma": cp["xpr_sigma"],
            "c_ds": cp["c_ds"], "c_asd": cp["c_asd"], "c_asa": cp["c_asa"], "c_zsa": cp["c_zsa"], "ctau": ctau,
            "keep": keep, "p": np.where(keep, pn, 0.0), "z": z, "tau_abs": tau_ir + (d3d0 / SPEED_OF_LIGHT)[:, None],
            "tau_ref": d3d0 / SPEED_OF_LIGHT, "slot": slot, "mirror": mirror,
            "aoa": ang["aoa"], "aod": ang["aod"], "zoa": ang["zoa"], "zod": ang["zod"],
            "bs_xy": bs_xy, "h_bs": geo.h_bs, "h_ut": geo.h_ut, "xy": geo.ue_xy.copy(), "d3d0": d3d0,
            "los_zod": geo.zod_los.copy(), "los_aod": geo.aod_los.copy(), "d3d": d3d0.copy(),
        }  # fmt: skip
        self._pairs.add(keys, cols)

    def _pair_rows(self, geo: LinkGeometry) -> np.ndarray:
        keys = self._pair_keys(geo)
        rows = self._pairs.rows(keys)
        miss = rows < 0
        if miss.any():
            uk, first = np.unique(keys[miss], return_index=True)
            sel = np.flatnonzero(miss)[first]
            self._make_pairs(geo.take(sel), uk)
            rows = self._pairs.rows(keys)
        return rows

    def _on_select(self, geo: LinkGeometry, new_rows: np.ndarray) -> None:
        self._link_pair = self._pair_rows(geo)

    # ------------------------------------------------------ rays (steps 8-11 inputs) / raios (entradas dos passos 8-11)
    def _rays(self, geo: LinkGeometry, t: float) -> RaySet:
        P = self._pairs
        pr = self._pair_rows(geo)
        keys = self._pair_keys(geo).astype(np.uint64)
        k, n = pr.size, self._n_max
        starts, n_r = self._structure()
        slot = P["slot"][pr]  # [K,N] cluster index at each slot / PT: [K,N] índice do cluster em cada posição
        g = lambda name: np.take_along_axis(P[name][pr], slot, axis=1)  # noqa: E731
        kr = P["kr"][pr]
        is_los = P["state"][pr] == 0
        # ---- step 8: coupling (permutation of ray positions inside (sub-)clusters)
        # PT: ---- passo 8: acoplamento (permutação das posições dos raios dentro dos (sub-)clusters)
        grp = np.where(np.arange(n)[:, None] < 2, RAY_SUBCLUSTER[None, :], 0)  # [N,20]
        cl = slot.astype(np.uint64)[:, :, None]
        qq = np.arange(M_RAYS, dtype=np.uint64)[None, None, :]
        perm = {}
        for j, d in enumerate(("aoa", "zoa", "zod")):
            u = hash_uniform(self._hseed, _SALT["perm"], j, keys[:, None, None], cl, qq)
            perm[d] = np.argsort(grp[None] * 2.0 + u, axis=2)
        alpha = _ALPHA_POS
        ray = {
            "aod": g("aod")[:, :, None] + P["c_asd"][pr][:, None, None] * alpha[None, None, :],
            "aoa": g("aoa")[:, :, None] + P["c_asa"][pr][:, None, None] * alpha[perm["aoa"]],
            "zoa": g("zoa")[:, :, None] + P["c_zsa"][pr][:, None, None] * alpha[perm["zoa"]],
            "zod": g("zod")[:, :, None] + (3.0 / 8.0) * (10.0 ** P["mu_zsd"][pr])[:, None, None] * alpha[perm["zod"]],
        }
        # LOS ray: current LOS geometry of the pair (procedure A keeps it exact)
        # PT: raio LOS: geometria LOS atual do par (o procedimento A a mantém exata)
        los_zod, los_aod = P["los_zod"][pr], P["los_aod"][pr]
        los_vals = {"aod": los_aod, "aoa": los_aod + 180.0, "zod": los_zod, "zoa": 180.0 - los_zod}
        out = {}
        for d in _ANG:
            a = np.empty((k, n_r))
            a[:, 0] = los_vals[d]
            a[:, 1:] = ray[d].reshape(k, -1)
            out[d] = fold_zenith(a) if d in ("zoa", "zod") else wrap_deg(a)
        # ---- powers
        # PT: ---- potências
        scale = np.where(is_los, 1.0 / (kr + 1.0), 1.0)
        power = np.empty((k, n_r))
        power[:, 0] = np.where(is_los, kr / (kr + 1.0), 0.0)
        power[:, 1:] = np.repeat(g("p") * scale[:, None] / M_RAYS, M_RAYS, axis=1)
        # ---- step 9: XPR, step 10: phases
        # PT: ---- passo 9: XPR, passo 10: fases
        xn = hash_normal(self._hseed, _SALT["xpr"], keys[:, None, None], cl, qq)
        x_db = P["xpr_mu"][pr][:, None, None] + P["xpr_sigma"][pr][:, None, None] * xn
        inv_xpr = np.empty((k, n_r))
        inv_xpr[:, 0] = 0.0
        inv_xpr[:, 1:] = (10.0 ** (-x_db / 20.0)).reshape(k, -1)
        u = hash_uniform(self._hseed, _SALT["phase"], keys[:, None, None, None], cl[..., None], qq[..., None],
                         np.arange(4, dtype=np.uint64)[None, None, None, :])  # fmt: skip
        phases = np.empty((k, n_r, 4))
        phases[:, 1:] = ((2.0 * u - 1.0) * np.pi).reshape(k, -1, 4)
        assert self.info is not None
        lam = SPEED_OF_LIGHT / self.info.fc_hz
        phases[:, 0, :] = (-2.0 * np.pi * P["d3d0"][pr] / lam)[:, None]  # eq. 7.5-29
        # ---- delays per path (eq. 7.5-26/27); relative to the pair's reference delay
        # PT: ---- atrasos por caminho (eq. 7.5-26/27); relativos ao atraso de referência do par
        tau_c = g("tau_abs") - P["tau_ref"][pr][:, None]
        cds = P["c_ds"][pr][:, None]
        tau = np.empty((k, starts.size))
        tau[:, 0] = (P["d3d"][pr] - P["d3d0"][pr]) / SPEED_OF_LIGHT
        tau[:, 1:4] = tau_c[:, :1] + cds * SUBCLUSTER_DELAY[None, :]
        tau[:, 4:7] = tau_c[:, 1:2] + cds * SUBCLUSTER_DELAY[None, :]
        tau[:, 7:] = tau_c[:, 2:]
        los = np.zeros(n_r, dtype=bool)
        los[0] = True
        return RaySet(out["zoa"], out["aoa"], out["zod"], out["aod"], power, inv_xpr, phases, los, starts, tau)

    # ------------------------------------------------------------------ procedure A / procedimento A
    def _evolve(self, geo: LinkGeometry, t: float) -> np.ndarray:
        if not self.params.procedure_a or self._link_pair.size != geo.ues.size:
            return np.zeros(0, dtype=np.intp)
        P = self._pairs
        pr_l = self._link_pair
        upr, first = np.unique(pr_l, return_index=True)
        xy_now = geo.ue_xy[first]
        disp = xy_now - P["xy"][upr]
        dist = np.hypot(disp[:, 0], disp[:, 1])
        mv = dist >= self.params.update_distance_m
        if not mv.any():
            return np.zeros(0, dtype=np.intp)
        rows = upr[mv]
        self._procedure_a(rows, disp[mv], dist[mv])
        return np.flatnonzero(np.isin(pr_l, rows))

    def _procedure_a(self, rows: np.ndarray, disp: np.ndarray, dist: np.ndarray) -> None:
        """Move pairs ``rows`` by ``disp`` [L,2] in ≤ 1 m steps (§7.6.3.2 procedure A).

        PT-BR: Move os pares ``rows`` por ``disp`` [L,2] em passos de ≤ 1 m (procedimento A da §7.6.3.2).
        """
        P = self._pairs
        n_sub = np.maximum(1, np.ceil(dist / 1.0)).astype(int)
        for s in range(int(n_sub.max())):
            act = n_sub > s
            r = rows[act]
            dlt = np.zeros((r.size, 3))
            dlt[:, :2] = disp[act] / n_sub[act][:, None]
            aoa, zoa = np.radians(P["aoa"][r]), np.radians(P["zoa"][r])
            aod, zod = np.radians(P["aod"][r]), np.radians(P["zod"][r])
            # unit vectors at the UE (arrival) and BS (departure) [L,N,3]
            # PT: vetores unitários no UE (chegada) e na BS (partida) [L,N,3]
            r_rx = np.stack([np.sin(zoa) * np.cos(aoa), np.sin(zoa) * np.sin(aoa), np.cos(zoa)], axis=-1)
            ph_rx = np.stack([-np.sin(aoa), np.cos(aoa), np.zeros_like(aoa)], axis=-1)
            th_rx = np.stack([np.cos(zoa) * np.cos(aoa), np.cos(zoa) * np.sin(aoa), -np.sin(zoa)], axis=-1)
            dl = dlt[:, None, :]
            radial = np.sum(r_rx * dl, axis=-1)
            tang_p = np.sum(ph_rx * dl, axis=-1)
            tang_t = np.sum(th_rx * dl, axis=-1)
            tau = P["tau_abs"][r]
            path = np.maximum(SPEED_OF_LIGHT * tau, 1.0)
            # delays (eq. 7.6-9): path shortens when moving towards the last scatterer
            # PT: atrasos (eq. 7.6-9): o percurso encurta ao se mover em direção ao último espalhador
            tau_new = tau - radial / SPEED_OF_LIGHT
            # arrival angles seen from the moving UE at distance c·τ̃ (eq. 7.6-11/12 geometry)
            # PT: ângulos de chegada vistos do UE em movimento à distância c·τ̃ (geometria da eq. 7.6-11/12)
            sz = np.maximum(np.abs(np.sin(zoa)), 1e-3)
            aoa_n = aoa - tang_p / (path * sz)
            zoa_n = zoa - tang_t / path
            # departure angles: mirrored displacement (random sign X_n per cluster, eq. 7.6-10b/c)
            # PT: ângulos de partida: deslocamento espelhado (sinal aleatório X_n por cluster, eq. 7.6-10b/c)
            szd = np.maximum(np.abs(np.sin(zod)), 1e-3)
            aod_n = aod + P["mirror"][r] * tang_p / (path * szd)
            zod_n = zod + tang_t / path
            # LOS pairs: exact LOS geometry for the new UE position, LOS cluster on the LOS path
            # PT: pares LOS: geometria LOS exata para a nova posição do UE, cluster LOS no percurso LOS
            xy = P["xy"][r] + dlt[:, :2]
            rel = xy - P["bs_xy"][r]
            d2d = np.hypot(rel[:, 0], rel[:, 1])
            dz = P["h_ut"][r] - P["h_bs"][r]
            d3d = np.hypot(d2d, dz)
            los_aod = np.degrees(np.arctan2(rel[:, 1], rel[:, 0]))
            los_zod = np.degrees(np.arccos(np.clip(dz / np.maximum(d3d, 1e-9), -1.0, 1.0)))
            is_los = P["state"][r] == 0
            P["aoa"][r] = np.degrees(aoa_n)
            P["zoa"][r] = np.degrees(zoa_n)
            P["aod"][r] = np.degrees(aod_n)
            P["zod"][r] = np.degrees(zod_n)
            P["tau_abs"][r] = tau_new
            if is_los.any():
                rl = r[is_los]
                P["tau_abs"][rl, 0] = d3d[is_los] / SPEED_OF_LIGHT
                P["aod"][rl, 0] = los_aod[is_los]
                P["aoa"][rl, 0] = los_aod[is_los] + 180.0
                P["zod"][rl, 0] = los_zod[is_los]
                P["zoa"][rl, 0] = 180.0 - los_zod[is_los]
            P["xy"][r] = xy
            P["d3d"][r] = d3d
            P["los_aod"][r] = los_aod
            P["los_zod"][r] = los_zod
        # powers from the updated delays (step 6, eq. 7.6-10a), drop's cluster shadowing Z_n
        # PT: potências a partir dos atrasos atualizados (passo 6, eq. 7.6-10a), sombreamento de cluster Z_n da
        # PT: realização
        tau = P["tau_abs"][rows]
        keep = P["keep"][rows]
        rel = (tau - np.min(np.where(keep, tau, np.inf), axis=1, keepdims=True)) * P["ctau"][rows][:, None]
        rel = np.maximum(rel, 0.0)
        rt = P["r_tau"][rows][:, None]
        pp = np.where(
            keep, np.exp(-rel * (rt - 1.0) / (rt * P["ds"][rows][:, None])) * 10.0 ** (-P["z"][rows] / 10.0), 0.0
        )
        tot = np.where(keep, pp, 0.0).sum(axis=1, keepdims=True)
        p_old = P["p"][rows]
        P["p"][rows] = pp / np.maximum(tot, 1e-300) * p_old.sum(axis=1, keepdims=True)

    # ------------------------------------------------------------------ introspection / introspecção
    def pair_parameters(self) -> dict[str, np.ndarray]:
        """Copy of the stored pair parameters (rows = generated pairs; tests/analysis).

        PT-BR: Cópia dos parâmetros armazenados dos pares (linhas = pares gerados; testes/análise).
        """
        n = self._pairs.n
        return {k: v[:n].copy() for k, v in self._pairs.data.items()}

    @staticmethod
    def realized_ds(tau_s: np.ndarray, power: np.ndarray) -> np.ndarray:
        """RMS delay spread of power-delay profiles [K,P] (rows).

        PT-BR: Espalhamento de atraso RMS de perfis potência-atraso [K,P] (linhas).
        """
        p = power / power.sum(axis=1, keepdims=True)
        m = (p * tau_s).sum(axis=1)
        return np.sqrt(np.maximum((p * tau_s**2).sum(axis=1) - m**2, 0.0))
