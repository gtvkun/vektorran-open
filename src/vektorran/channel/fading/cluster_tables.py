"""Small-scale (cluster) parameters of the TR 38.901 V17.0.0 stochastic model (§7.5).

* Per scenario/state: delay scaling r_τ, XPR (µ, σ) [dB], number of clusters N, rays per
  cluster M, cluster DS c_DS [ns], cluster ASD/ASA/ZSA [deg] and per-cluster shadowing ζ [dB]
  (Tab. 7.5-6 Parts 1/2, as in ``docs/specs/fading.md`` §3.2).
* Angle scaling factors C_φ^NLOS (Tab. 7.5-2) and C_θ^NLOS (Tab. 7.5-4).
* Ray offset angles α_m (Tab. 7.5-3) and the sub-cluster ray mapping (Tab. 7.5-5).
* Correlation distances for the spatial-consistency procedure (Tab. 7.6.3.1-2).

PT-BR: Parâmetros de pequena escala (clusters) do modelo estocástico da TR 38.901 V17.0.0 (§7.5).

* Por cenário/estado: escalonamento de atraso r_τ, XPR (µ, σ) [dB], número de clusters N, raios por cluster
  M, DS do cluster c_DS [ns], ASD/ASA/ZSA do cluster [graus] e sombreamento por cluster ζ [dB] (Tab. 7.5-6
  Partes 1/2, como em ``docs/specs/fading.md`` §3.2).
* Fatores de escalonamento de ângulo C_φ^NLOS (Tab. 7.5-2) e C_θ^NLOS (Tab. 7.5-4).
* Ângulos de offset dos raios α_m (Tab. 7.5-3) e o mapeamento de raios em sub-clusters (Tab. 7.5-5).
* Distâncias de correlação do procedimento de consistência espacial (Tab. 7.6.3.1-2).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np

#: c_DS used when the table gives N/A (§7.5 step 11).
# PT: c_DS usado quando a tabela dá N/A (§7.5 passo 11).
CDS_DEFAULT_NS = 3.91


@dataclass(frozen=True)
class ClusterParams:
    """Cluster parameters of one scenario/state.

    PT-BR: Parâmetros de cluster de um cenário/estado.
    """

    r_tau: float
    xpr_mu_db: float
    xpr_sigma_db: float
    n_clusters: int
    n_rays: int
    c_ds_ns: float
    c_asd_deg: float
    c_asa_deg: float
    c_zsa_deg: float
    zeta_db: float


def _uma_cds(fc_ghz: float) -> float:
    return max(0.25, 6.5622 - 3.4084 * math.log10(max(fc_ghz, 6.0)))


def cluster_params(scenario: str, state: str, fc_ghz: float, version: str = "v17") -> ClusterParams:
    """Tab. 7.5-6 cluster parameters (InH has no O2I column: falls back to NLOS).

    ``version="2016"`` (TR 38.900 V14.0.0) changes the UMa/UMi O2I cluster ASA/ZSA and the whole
    InH-Office column (r_τ, XPR, N, cluster ASD/ASA/ZSA).

    PT-BR: Parâmetros de cluster da Tab. 7.5-6 (InH não tem coluna O2I: recai em NLOS).

    ``version="2016"`` (TR 38.900 V14.0.0) muda ASA/ZSA de cluster do O2I de UMa/UMi e toda a coluna InH-Office
    (r_τ, XPR, N, ASD/ASA/ZSA de cluster).
    """
    if scenario == "umi":
        tab = {
            "LOS": ClusterParams(3.0, 9.0, 3.0, 12, 20, 5.0, 3.0, 17.0, 7.0, 3.0),
            "NLOS": ClusterParams(2.1, 8.0, 3.0, 19, 20, 11.0, 10.0, 22.0, 7.0, 3.0),
            "O2I": ClusterParams(2.2, 9.0, 5.0, 12, 20, 11.0, 5.0, 8.0, 3.0, 4.0),
        }
    elif scenario == "uma":
        cds = _uma_cds(fc_ghz)
        tab = {
            "LOS": ClusterParams(2.5, 8.0, 4.0, 12, 20, cds, 5.0, 11.0, 7.0, 3.0),
            "NLOS": ClusterParams(2.3, 7.0, 3.0, 20, 20, cds, 2.0, 15.0, 7.0, 3.0),
            "O2I": ClusterParams(2.2, 9.0, 5.0, 12, 20, 11.0, 5.0, 8.0, 3.0, 4.0),
        }
    elif scenario == "rma":
        tab = {
            "LOS": ClusterParams(3.8, 12.0, 4.0, 11, 20, CDS_DEFAULT_NS, 2.0, 3.0, 3.0, 3.0),
            "NLOS": ClusterParams(1.7, 7.0, 3.0, 10, 20, CDS_DEFAULT_NS, 2.0, 3.0, 3.0, 3.0),
            "O2I": ClusterParams(1.7, 7.0, 3.0, 10, 20, CDS_DEFAULT_NS, 2.0, 3.0, 3.0, 3.0),
        }
    elif scenario == "inh_office":
        tab = {
            "LOS": ClusterParams(3.6, 11.0, 4.0, 15, 20, CDS_DEFAULT_NS, 5.0, 8.0, 9.0, 6.0),
            "NLOS": ClusterParams(3.0, 10.0, 4.0, 19, 20, CDS_DEFAULT_NS, 5.0, 11.0, 9.0, 3.0),
        }
        tab["O2I"] = tab["NLOS"]
    else:
        raise ValueError(f"unknown scenario {scenario!r}")
    if version == "2016" and scenario in ("uma", "umi"):
        # TR 38.900 V14.0.0 (June 2016) O2I: cluster ASA 20°, cluster ZSA 6° (V17: 8°, 3°)
        # PT: TR 38.900 V14.0.0 (junho de 2016) O2I: ASA de cluster 20°, ZSA de cluster 6° (V17: 8°, 3°)
        tab["O2I"] = dataclasses.replace(tab["O2I"], c_asa_deg=20.0, c_zsa_deg=6.0)
    elif version == "2016" and scenario == "inh_office":
        # TR 38.900 V14.0.0 Tab. 7.5-6 Part-2 InH-Office: frequency-dependent cluster ASA/ZSA
        # PT: TR 38.900 V14.0.0 Tab. 7.5-6 Parte 2 InH-Office: ASA/ZSA de cluster dependentes da frequência
        L = math.log10(1.0 + max(fc_ghz, 6.0))
        tab = {
            "LOS": ClusterParams(2.15, 15.0, 3.0, 8, 20, CDS_DEFAULT_NS, 7.0, -6.2 * L + 16.72, -3.85 * L + 10.28, 6.0),
            "NLOS": ClusterParams(
                1.84, 12.0, 7.0, 10, 20, CDS_DEFAULT_NS, 3.0, -13.0 * L + 30.53, -3.72 * L + 10.25, 3.0
            ),
        }
        tab["O2I"] = tab["NLOS"]
    elif version not in ("v17", "2016"):
        raise ValueError(f"unknown table version {version!r}")
    return tab[state]


#: C_φ^NLOS by number of clusters (Tab. 7.5-2).
# PT: C_φ^NLOS por número de clusters (Tab. 7.5-2).
C_PHI_NLOS: dict[int, float] = {
    4: 0.779, 5: 0.860, 8: 1.018, 10: 1.090, 11: 1.123, 12: 1.146,
    14: 1.190, 15: 1.211, 16: 1.226, 19: 1.273, 20: 1.289, 25: 1.358,
}  # fmt: skip
#: C_θ^NLOS by number of clusters (Tab. 7.5-4).
# PT: C_θ^NLOS por número de clusters (Tab. 7.5-4).
C_THETA_NLOS: dict[int, float] = {
    8: 0.889, 10: 0.957, 11: 1.031, 12: 1.104, 15: 1.1088, 19: 1.184, 20: 1.178, 25: 1.282,
}  # fmt: skip


def c_phi(n_clusters: int, los: bool, k_db: float | np.ndarray = 0.0) -> float | np.ndarray:
    """C_φ of eq. 7.5-10 (``n_clusters`` = N of the parameter table, before pruning).

    PT-BR: C_φ da eq. 7.5-10 (``n_clusters`` = N da tabela de parâmetros, antes da poda).
    """
    c = C_PHI_NLOS[n_clusters]
    if not los:
        return c
    k = np.asarray(k_db, dtype=float)
    return c * (1.1035 - 0.028 * k - 0.002 * k**2 + 0.0001 * k**3)


def c_theta(n_clusters: int, los: bool, k_db: float | np.ndarray = 0.0) -> float | np.ndarray:
    """C_θ of eq. 7.5-15.

    PT-BR: C_θ da eq. 7.5-15.
    """
    c = C_THETA_NLOS[n_clusters]
    if not los:
        return c
    k = np.asarray(k_db, dtype=float)
    return c * (1.3086 + 0.0339 * k - 0.0077 * k**2 + 0.0002 * k**3)


def c_tau(k_db: float | np.ndarray) -> float | np.ndarray:
    """LOS delay scaling constant C_τ of eq. 7.5-3.

    PT-BR: Constante de escalonamento de atraso LOS C_τ da eq. 7.5-3.
    """
    k = np.asarray(k_db, dtype=float)
    return 0.7705 - 0.0433 * k + 0.0002 * k**2 + 0.000017 * k**3


#: Ray offset angles α_m for unit rms spread, m = 1..20 (Tab. 7.5-3; odd m = +, even m = −).
# PT: Ângulos de offset dos raios α_m para espalhamento rms unitário, m = 1..20 (Tab. 7.5-3; m ímpar = +, m par = −).
_ALPHA_ABS = (0.0447, 0.1413, 0.2492, 0.3715, 0.5129, 0.6797, 0.8844, 1.1481, 1.5195, 2.1551)
RAY_OFFSETS: np.ndarray = np.array([s * a for a in _ALPHA_ABS for s in (1.0, -1.0)])
RAY_OFFSETS.flags.writeable = False

#: Sub-cluster ray sets of Tab. 7.5-5 (1-based ray numbers), power fraction and delay offset in c_DS.
# PT: Conjuntos de raios dos sub-clusters da Tab. 7.5-5 (números de raio a partir de 1), fração de potência e offset
# de atraso em c_DS.
SUBCLUSTERS: tuple[tuple[tuple[int, ...], float, float], ...] = (
    ((1, 2, 3, 4, 5, 6, 7, 8, 19, 20), 10 / 20, 0.0),
    ((9, 10, 11, 12, 17, 18), 6 / 20, 1.28),
    ((13, 14, 15, 16), 4 / 20, 2.56),
)

#: Canonical ray order inside a cluster (0-based offset index) so that the rays of each
#: sub-cluster are contiguous: R1, R2, R3 of Tab. 7.5-5.
# PT: Ordem canônica dos raios dentro de um cluster (índice de offset a partir de 0) para que os raios de cada
# sub-cluster fiquem contíguos: R1, R2, R3 da Tab. 7.5-5.
RAY_ORDER: np.ndarray = np.array([m - 1 for rays, _, _ in SUBCLUSTERS for m in rays])
#: Sub-cluster index (0, 1, 2) of each ray position of :data:`RAY_ORDER`.
# PT: Índice de sub-cluster (0, 1, 2) de cada posição de raio de :data:`RAY_ORDER`.
RAY_SUBCLUSTER: np.ndarray = np.array([i for i, (rays, _, _) in enumerate(SUBCLUSTERS) for _ in rays])
#: Delay offsets of the sub-clusters in units of c_DS.
# PT: Offsets de atraso dos sub-clusters em unidades de c_DS.
SUBCLUSTER_DELAY: np.ndarray = np.array([d for _, _, d in SUBCLUSTERS])


#: Correlation distance [m] of the cluster/ray random variables for spatial consistency
#: (Tab. 7.6.3.1-2).
# PT: Distância de correlação [m] das variáveis aleatórias de cluster/raio para a consistência espacial
# (Tab. 7.6.3.1-2).
SSP_DCOR_M: dict[str, dict[str, float]] = {
    "rma": {"LOS": 50.0, "NLOS": 60.0, "O2I": 15.0},
    "umi": {"LOS": 12.0, "NLOS": 15.0, "O2I": 15.0},
    "uma": {"LOS": 40.0, "NLOS": 50.0, "O2I": 15.0},
    "inh_office": {"LOS": 10.0, "NLOS": 10.0, "O2I": 10.0},
}
