"""Clustered delay line models CDL-A..E of 3GPP TR 38.901 V17.0.0 §7.7.1 (Tab. 7.7.1-1..5).

Each row: (normalized delay, power [dB], AOD, AOA, ZOD, ZOA [deg]). CDL-D/E: the first cluster
is split in a specular LOS ray (power ``los_db``) and a Laplacian cluster at the same delay
and angles. Per-cluster parameters (c_ASD, c_ASA, c_ZSD, c_ZSA [deg], XPR [dB]) are listed
under each table. Delays are normalized (multiply by the desired DS, eq. 7.7-1); powers are
normalized here to a total of 1 (the tables do not sum to 0 dB).

Also: K-factor rescaling of CDL-D/E (§7.7.6, eq. 7.7.6-1/2) and the angular spread / mean of
Annex A (eqs. A-1, A-2) used by the angle scaling of §7.7.5.1 (eq. 7.7-5).

PT-BR: Modelos clustered delay line CDL-A..E da 3GPP TR 38.901 V17.0.0 §7.7.1 (Tab. 7.7.1-1..5).

Cada linha: (atraso normalizado, potência [dB], AOD, AOA, ZOD, ZOA [graus]). CDL-D/E: o primeiro cluster é
dividido em um raio LOS especular (potência ``los_db``) e um cluster laplaciano com o mesmo atraso e ângulos.
Os parâmetros por cluster (c_ASD, c_ASA, c_ZSD, c_ZSA [graus], XPR [dB]) são listados abaixo de cada tabela.
Os atrasos são normalizados (multiplicar pelo DS desejado, eq. 7.7-1); as potências são normalizadas aqui para
total 1 (as tabelas não somam 0 dB).

Também: reescalonamento do fator K de CDL-D/E (§7.7.6, eq. 7.7.6-1/2) e o espalhamento angular / média do
Anexo A (eqs. A-1, A-2) usados pelo escalonamento de ângulos da §7.7.5.1 (eq. 7.7-5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from vektorran.channel.fading.cluster_tables import RAY_OFFSETS

_CDL_A = [
    (0.0000, -13.4, -178.1, 51.3, 50.2, 125.4), (0.3819, 0.0, -4.2, -152.7, 93.2, 91.3),
    (0.4025, -2.2, -4.2, -152.7, 93.2, 91.3), (0.5868, -4.0, -4.2, -152.7, 93.2, 91.3),
    (0.4610, -6.0, 90.2, 76.6, 122.0, 94.0), (0.5375, -8.2, 90.2, 76.6, 122.0, 94.0),
    (0.6708, -9.9, 90.2, 76.6, 122.0, 94.0), (0.5750, -10.5, 121.5, -1.8, 150.2, 47.1),
    (0.7618, -7.5, -81.7, -41.9, 55.2, 56.0), (1.5375, -15.9, 158.4, 94.2, 26.4, 30.1),
    (1.8978, -6.6, -83.0, 51.9, 126.4, 58.8), (2.2242, -16.7, 134.8, -115.9, 171.6, 26.0),
    (2.1718, -12.4, -153.0, 26.6, 151.4, 49.2), (2.4942, -15.2, -172.0, 76.6, 157.2, 143.1),
    (2.5119, -10.8, -129.9, -7.0, 47.2, 117.4), (3.0582, -11.3, -136.0, -23.0, 40.4, 122.7),
    (4.0810, -12.7, 165.4, -47.2, 43.3, 123.2), (4.4579, -16.2, 148.4, 110.4, 161.8, 32.6),
    (4.5695, -18.3, 132.7, 144.5, 10.8, 27.2), (4.7966, -18.9, -118.6, 155.3, 16.7, 15.2),
    (5.0066, -16.6, -154.1, 102.0, 171.7, 146.0), (5.3043, -19.9, 126.5, -151.8, 22.7, 150.7),
    (9.6586, -29.7, -56.2, 55.2, 144.9, 156.1),
]  # fmt: skip
_CDL_B = [
    (0.0000, 0.0, 9.3, -173.3, 105.8, 78.9), (0.1072, -2.2, 9.3, -173.3, 105.8, 78.9),
    (0.2155, -4.0, 9.3, -173.3, 105.8, 78.9), (0.2095, -3.2, -34.1, 125.5, 115.3, 63.3),
    (0.2870, -9.8, -65.4, -88.0, 119.3, 59.9), (0.2986, -1.2, -11.4, 155.1, 103.2, 67.5),
    (0.3752, -3.4, -11.4, 155.1, 103.2, 67.5), (0.5055, -5.2, -11.4, 155.1, 103.2, 67.5),
    (0.3681, -7.6, -67.2, -89.8, 118.2, 82.6), (0.3697, -3.0, 52.5, 132.1, 102.0, 66.3),
    (0.5700, -8.9, -72.0, -83.6, 100.4, 61.6), (0.5283, -9.0, 74.3, 95.3, 98.3, 58.0),
    (1.1021, -4.8, -52.2, 103.7, 103.4, 78.2), (1.2756, -5.7, -50.5, -87.8, 102.5, 82.0),
    (1.5474, -7.5, 61.4, -92.5, 101.4, 62.4), (1.7842, -1.9, 30.6, -139.1, 103.0, 78.0),
    (2.0169, -7.6, -72.5, -90.6, 100.0, 60.9), (2.8294, -12.2, -90.6, 58.6, 115.2, 82.9),
    (3.0219, -9.8, -77.6, -79.0, 100.5, 60.8), (3.6187, -11.4, -82.6, 65.8, 119.6, 57.3),
    (4.1067, -14.9, -103.6, 52.7, 118.7, 59.9), (4.2790, -9.2, 75.6, 88.7, 117.8, 60.1),
    (4.7834, -11.3, -77.6, -60.4, 115.7, 62.3),
]  # fmt: skip
_CDL_C = [
    (0.0, -4.4, -46.6, -101.0, 97.2, 87.6), (0.2099, -1.2, -22.8, 120.0, 98.6, 72.1),
    (0.2219, -3.5, -22.8, 120.0, 98.6, 72.1), (0.2329, -5.2, -22.8, 120.0, 98.6, 72.1),
    (0.2176, -2.5, -40.7, -127.5, 100.6, 70.1), (0.6366, 0.0, 0.3, 170.4, 99.2, 75.3),
    (0.6448, -2.2, 0.3, 170.4, 99.2, 75.3), (0.6560, -3.9, 0.3, 170.4, 99.2, 75.3),
    (0.6584, -7.4, 73.1, 55.4, 105.2, 67.4), (0.7935, -7.1, -64.5, 66.5, 95.3, 63.8),
    (0.8213, -10.7, 80.2, -48.1, 106.1, 71.4), (0.9336, -11.1, -97.1, 46.9, 93.5, 60.5),
    (1.2285, -5.1, -55.3, 68.1, 103.7, 90.6), (1.3083, -6.8, -64.3, -68.7, 104.2, 60.1),
    (2.1704, -8.7, -78.5, 81.5, 93.0, 61.0), (2.7105, -13.2, 102.7, 30.7, 104.2, 100.7),
    (4.2589, -13.9, 99.2, -16.4, 94.9, 62.3), (4.6003, -13.9, 88.8, 3.8, 93.1, 66.7),
    (5.4902, -15.8, -101.9, -13.7, 92.2, 52.9), (5.6077, -17.1, 92.2, 9.7, 106.7, 61.8),
    (6.3065, -16.0, 93.3, 5.6, 93.0, 51.9), (6.6374, -15.7, 106.6, 0.7, 92.9, 61.7),
    (7.0427, -21.6, 119.5, -21.9, 105.2, 58.0), (8.6523, -22.8, -123.8, 33.6, 107.8, 57.0),
]  # fmt: skip
# CDL-D/E: row 1 = Laplacian part of cluster 1 (the specular LOS ray has the same delay/angles).
# PT: CDL-D/E: linha 1 = parte laplaciana do cluster 1 (o raio LOS especular tem o mesmo atraso/ângulos).
_CDL_D_LOS_DB = -0.2
_CDL_D = [
    (0.0, -13.5, 0.0, -180.0, 98.5, 81.5), (0.035, -18.8, 89.2, 89.2, 85.5, 86.9),
    (0.612, -21.0, 89.2, 89.2, 85.5, 86.9), (1.363, -22.8, 89.2, 89.2, 85.5, 86.9),
    (1.405, -17.9, 13.0, 163.0, 97.5, 79.4), (1.804, -20.1, 13.0, 163.0, 97.5, 79.4),
    (2.596, -21.9, 13.0, 163.0, 97.5, 79.4), (1.775, -22.9, 34.6, -137.0, 98.5, 78.2),
    (4.042, -27.8, -64.5, 74.5, 88.4, 73.6), (7.937, -23.6, -32.9, 127.7, 91.3, 78.3),
    (9.424, -24.8, 52.6, -119.6, 103.8, 87.0), (9.708, -30.0, -132.1, -9.1, 80.3, 70.6),
    (12.525, -27.7, 77.2, -83.8, 86.5, 72.9),
]  # fmt: skip
_CDL_E_LOS_DB = -0.03
_CDL_E = [
    (0.000, -22.03, 0.0, -180.0, 99.6, 80.4), (0.5133, -15.8, 57.5, 18.2, 104.2, 80.4),
    (0.5440, -18.1, 57.5, 18.2, 104.2, 80.4), (0.5630, -19.8, 57.5, 18.2, 104.2, 80.4),
    (0.5440, -22.9, -20.1, 101.8, 99.4, 80.8), (0.7112, -22.4, 16.2, 112.9, 100.8, 86.3),
    (1.9092, -18.6, 9.3, -155.5, 98.8, 82.7), (1.9293, -20.8, 9.3, -155.5, 98.8, 82.7),
    (1.9589, -22.6, 9.3, -155.5, 98.8, 82.7), (2.6426, -22.3, 19.0, -143.3, 100.8, 82.9),
    (3.7136, -25.6, 32.7, -94.7, 96.4, 88.0), (5.4524, -20.2, 0.5, 147.0, 98.9, 81.0),
    (12.0034, -29.8, 55.9, -36.2, 95.6, 88.6), (20.6419, -29.2, 57.6, -26.0, 104.6, 78.3),
]  # fmt: skip

#: Per-cluster parameters: (c_ASD, c_ASA, c_ZSD, c_ZSA [deg], XPR [dB]).
# PT: Parâmetros por cluster: (c_ASD, c_ASA, c_ZSD, c_ZSA [graus], XPR [dB]).
_PER_CLUSTER: dict[str, tuple[float, float, float, float, float]] = {
    "A": (5.0, 11.0, 3.0, 3.0, 10.0),
    "B": (10.0, 22.0, 3.0, 7.0, 8.0),
    "C": (2.0, 15.0, 3.0, 7.0, 7.0),
    "D": (5.0, 8.0, 3.0, 3.0, 11.0),
    "E": (5.0, 11.0, 3.0, 7.0, 8.0),
}
_TABLES = {"A": (_CDL_A, None), "B": (_CDL_B, None), "C": (_CDL_C, None), "D": (_CDL_D, _CDL_D_LOS_DB),
           "E": (_CDL_E, _CDL_E_LOS_DB)}  # fmt: skip
MODEL_NAMES = ("A", "B", "C", "D", "E")


@dataclass(frozen=True)
class CdlModel:
    """A normalized CDL: ``delays`` [N] (unit DS), ``powers`` [N] linear cluster powers,
    ``los_power`` (specular ray at cluster 1, 0 for A..C), total power 1; cluster angles
    ``aod, aoa, zod, zoa`` [N] (deg) and the per-cluster spreads/XPR.

    PT-BR: Um CDL normalizado: ``delays`` [N] (DS unitário), ``powers`` [N] potências lineares dos clusters,
    ``los_power`` (raio especular no cluster 1, 0 para A..C), potência total 1; ângulos dos clusters
    ``aod, aoa, zod, zoa`` [N] (graus) e os espalhamentos/XPR por cluster.
    """

    name: str
    delays: np.ndarray
    powers: np.ndarray
    los_power: float
    aod: np.ndarray
    aoa: np.ndarray
    zod: np.ndarray
    zoa: np.ndarray
    c_asd: float
    c_asa: float
    c_zsd: float
    c_zsa: float
    xpr_db: float

    @property
    def n_clusters(self) -> int:
        return int(self.delays.size)

    def k_factor_db(self) -> float:
        """K_model of eq. 7.7.6-2 (−inf for NLOS models).

        PT-BR: K_model da eq. 7.7.6-2 (−inf para modelos NLOS).
        """
        if self.los_power <= 0:
            return -math.inf
        return 10 * math.log10(self.los_power / float(self.powers.sum()))

    def rms_delay_spread(self) -> float:
        p = np.append(self.powers, self.los_power)
        d = np.append(self.delays, self.delays[0])
        p = p / p.sum()
        m = float(np.sum(p * d))
        return math.sqrt(max(float(np.sum(p * d * d)) - m * m, 0.0))

    def ray_angles(self) -> dict[str, np.ndarray]:
        """Ray angles [N, 20] (deg) without coupling: cluster angle + c·α_m (eq. 7.7-0a).

        PT-BR: Ângulos dos raios [N, 20] (graus) sem acoplamento: ângulo do cluster + c·α_m (eq. 7.7-0a).
        """
        a = RAY_OFFSETS[None, :]
        return {
            "aod": self.aod[:, None] + self.c_asd * a,
            "aoa": self.aoa[:, None] + self.c_asa * a,
            "zod": self.zod[:, None] + self.c_zsd * a,
            "zoa": self.zoa[:, None] + self.c_zsa * a,
        }


def raw_table(name: str) -> np.ndarray:
    """Published rows [N, 6] of CDL ``name`` (copy).

    PT-BR: Linhas publicadas [N, 6] do CDL ``name`` (cópia).
    """
    return np.asarray(_TABLES[name][0], dtype=float).copy()


def raw_table_total_db(name: str) -> float:
    rows, los_db = _TABLES[name]
    tot = float(np.sum(10 ** (np.asarray(rows)[:, 1] / 10)))
    if los_db is not None:
        tot += 10 ** (los_db / 10)
    return 10 * math.log10(tot)


def cdl_model(name: str, k_desired_db: float | None = None) -> CdlModel:
    """Normalized CDL model ``name``; ``k_desired_db`` rescales the Laplacian clusters of
    CDL-D/E (eq. 7.7.6-1) and re-normalizes the delays to unit RMS DS (§7.7.6).

    PT-BR: Modelo CDL normalizado ``name``; ``k_desired_db`` reescalona os clusters laplacianos de CDL-D/E
    (eq. 7.7.6-1) e renormaliza os atrasos para DS RMS unitário (§7.7.6).
    """
    if name not in MODEL_NAMES:
        raise ValueError(f"unknown CDL model {name!r}")
    rows, los_db = _TABLES[name]
    arr = np.asarray(rows, dtype=float)
    delays, p_db = arr[:, 0].copy(), arr[:, 1].copy()
    los_lin = 0.0 if los_db is None else 10 ** (los_db / 10)
    if k_desired_db is not None and los_db is not None:
        k_model = los_db - 10 * math.log10(float(np.sum(10 ** (p_db / 10))))
        p_db = p_db - k_desired_db + k_model
    p = 10 ** (p_db / 10)
    tot = p.sum() + los_lin
    c = _PER_CLUSTER[name]
    m = CdlModel(name, delays, p / tot, los_lin / tot, arr[:, 2].copy(), arr[:, 3].copy(), arr[:, 4].copy(),
                 arr[:, 5].copy(), *c)  # fmt: skip
    if k_desired_db is not None and los_db is not None:
        ds = m.rms_delay_spread()
        m = CdlModel(name, delays / ds, m.powers, m.los_power, m.aod, m.aoa, m.zod, m.zoa, *c)
    return m


# ----------------------------------------------------------------------------- Annex A / Anexo A
def angular_spread_deg(angles_deg: np.ndarray, powers: np.ndarray, axis: int | None = None) -> np.ndarray:
    """Circular angular spread of eq. A-1 in degrees: sqrt(−2 ln |Σ P e^{jφ} / Σ P|).

    PT-BR: Espalhamento angular circular da eq. A-1 em graus: sqrt(−2 ln |Σ P e^{jφ} / Σ P|).
    """
    a = np.radians(np.asarray(angles_deg, dtype=float))
    p = np.asarray(powers, dtype=float)
    r = np.abs(np.sum(p * np.exp(1j * a), axis=axis)) / np.sum(p, axis=axis)
    return np.degrees(np.sqrt(-2.0 * np.log(np.clip(r, 1e-300, 1.0))))


def mean_angle_deg(angles_deg: np.ndarray, powers: np.ndarray, axis: int | None = None) -> np.ndarray:
    """Power-weighted mean angle of eq. A-2 in degrees: arg(Σ P e^{jφ}).

    PT-BR: Ângulo médio ponderado pela potência da eq. A-2 em graus: arg(Σ P e^{jφ}).
    """
    a = np.radians(np.asarray(angles_deg, dtype=float))
    return np.degrees(np.angle(np.sum(np.asarray(powers, dtype=float) * np.exp(1j * a), axis=axis)))


def wrap_deg(a: np.ndarray) -> np.ndarray:
    """Wrap to [−180, 180).

    PT-BR: Reduz para [−180, 180).
    """
    return (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0


def scale_angles(
    angles_deg: np.ndarray, powers: np.ndarray, as_desired_deg: float | None, mean_desired_deg: float | None
) -> np.ndarray:
    """Translation and scaling of ray angles (§7.7.5.1, eq. 7.7-5) with AS/mean of Annex A.

    ``as_desired_deg=None`` keeps the spread, ``mean_desired_deg=None`` keeps the mean.

    PT-BR: Translação e escalonamento dos ângulos dos raios (§7.7.5.1, eq. 7.7-5) com espalhamento/média do Anexo A.

    ``as_desired_deg=None`` mantém o espalhamento, ``mean_desired_deg=None`` mantém a média.
    """
    mu = float(mean_angle_deg(angles_deg, powers))
    if as_desired_deg is None and mean_desired_deg is None:
        return np.asarray(angles_deg, dtype=float)
    as_m = float(angular_spread_deg(angles_deg, powers))
    scale = 1.0 if as_desired_deg is None or as_m <= 0 else as_desired_deg / as_m
    target = mu if mean_desired_deg is None else mean_desired_deg
    return scale * wrap_deg(np.asarray(angles_deg, dtype=float) - mu) + target


def fold_zenith(theta_deg: np.ndarray) -> np.ndarray:
    """Map zenith angles into [0, 180] (eq. 7.5-18 style reflection).

    PT-BR: Mapeia ângulos zenitais para [0, 180] (reflexão no estilo da eq. 7.5-18).
    """
    t = np.mod(np.asarray(theta_deg, dtype=float), 360.0)
    return np.where(t > 180.0, 360.0 - t, t)
