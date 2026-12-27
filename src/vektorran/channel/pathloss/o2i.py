"""Outdoor-to-indoor (O2I) penetration loss, TR 38.901 §7.4.3 (``pathloss_los.md`` §4.9–4.10).

Building (eq. 7.4-2/7.4-3, Tab. 7.4.3-1/7.4.3-2): ``PL_tw + PL_in + N(0, σ_P²)`` with
``PL_tw = PL_npi − 10log10 Σ p_i 10^(−L_i/10)``, ``PL_npi = 5 dB``, ``PL_in = 0.5·d2D-in``:

* low loss: 30 % standard glass + 70 % concrete, σ_P = 4.4 dB;
* high loss: 70 % IRR glass + 30 % concrete, σ_P = 6.5 dB.

TR 36.873 compatibility (Tab. 7.4.3-3, < 6 GHz): ``PL_tw = 20 dB``, σ_P = 0.
Car (eq. 7.4-4, §7.4.3.2): ``N(μ, σ_P²)``, μ = 9 dB (20 dB for metallized windows), σ_P = 5 dB.
The loss is UT-specific (one value per UE, added to all its links).

PT-BR: Perda de penetração outdoor-to-indoor (O2I), TR 38.901 §7.4.3 (``pathloss_los.md`` §4.9–4.10).

Prédio (eq. 7.4-2/7.4-3, Tab. 7.4.3-1/7.4.3-2): ``PL_tw + PL_in + N(0, σ_P²)`` com
``PL_tw = PL_npi − 10log10 Σ p_i 10^(−L_i/10)``, ``PL_npi = 5 dB``, ``PL_in = 0.5·d2D-in``:

* baixa perda: 30 % vidro comum + 70 % concreto, σ_P = 4.4 dB;
* alta perda: 70 % vidro IRR + 30 % concreto, σ_P = 6.5 dB.

Compatibilidade com a TR 36.873 (Tab. 7.4.3-3, < 6 GHz): ``PL_tw = 20 dB``, σ_P = 0. Carro (eq. 7.4-4,
§7.4.3.2): ``N(μ, σ_P²)``, μ = 9 dB (20 dB para janelas metalizadas), σ_P = 5 dB. A perda é específica do UT
(um valor por UE, somado a todos os seus enlaces).
"""

from __future__ import annotations

import numpy as np

Array = np.ndarray

PL_NPI_DB = 5.0
SIGMA_LOW_DB = 4.4
SIGMA_HIGH_DB = 6.5
PL_TW_TR36873_DB = 20.0
PL_IN_DB_PER_M = 0.5


def loss_glass_db(f_ghz: Array | float) -> Array:
    """Standard multi-pane glass, Tab. 7.4.3-1.

    PT-BR: Vidro comum de múltiplas camadas, Tab. 7.4.3-1.
    """
    return 2.0 + 0.2 * np.asarray(f_ghz, dtype=float)


def loss_irr_glass_db(f_ghz: Array | float) -> Array:
    """Infrared-reflective (metal-coated) glass, Tab. 7.4.3-1.

    PT-BR: Vidro reflexivo a infravermelho (com revestimento metálico), Tab. 7.4.3-1.
    """
    return 23.0 + 0.3 * np.asarray(f_ghz, dtype=float)


def loss_concrete_db(f_ghz: Array | float) -> Array:
    """Concrete, Tab. 7.4.3-1.

    PT-BR: Concreto, Tab. 7.4.3-1.
    """
    return 5.0 + 4.0 * np.asarray(f_ghz, dtype=float)


def loss_wood_db(f_ghz: Array | float) -> Array:
    """Wood, Tab. 7.4.3-1.

    PT-BR: Madeira, Tab. 7.4.3-1.
    """
    return 4.85 + 0.12 * np.asarray(f_ghz, dtype=float)


def _mix_db(fractions: tuple[float, float], losses: tuple[Array, Array]) -> Array:
    lin = fractions[0] * 10.0 ** (-losses[0] / 10.0) + fractions[1] * 10.0 ** (-losses[1] / 10.0)
    return PL_NPI_DB - 10.0 * np.log10(lin)


def pl_tw_low_db(f_ghz: Array | float) -> Array:
    """Low-loss building penetration through the external wall (Tab. 7.4.3-2).

    PT-BR: Penetração de baixa perda em prédio pela parede externa (Tab. 7.4.3-2).
    """
    return _mix_db((0.3, 0.7), (loss_glass_db(f_ghz), loss_concrete_db(f_ghz)))


def pl_tw_high_db(f_ghz: Array | float) -> Array:
    """High-loss building penetration through the external wall (Tab. 7.4.3-2).

    PT-BR: Penetração de alta perda em prédio pela parede externa (Tab. 7.4.3-2).
    """
    return _mix_db((0.7, 0.3), (loss_irr_glass_db(f_ghz), loss_concrete_db(f_ghz)))


def o2i_loss_db(
    fc_ghz: float,
    d2d_in_m: Array | None,
    o2i_high_loss: Array | None,
    in_car: Array | None,
    indoor: Array | None,
    rng: np.random.Generator | None,
    *,
    model: str = "38901",
    car_mu_db: float = 9.0,
    car_sigma_db: float = 5.0,
    allow_high_loss: bool = True,
    z: Array | None = None,
) -> Array:
    """[U] O2I loss (dB) per UE: building loss for ``indoor``, car loss for ``in_car``, else 0. With a per-link
    ``d2d_in_m`` [C,U] (deployment option ``o2i_draw: link``) the result is [C,U]; the building type and the
    N(0,1) term stay per UE.

    With ``rng`` one N(0,1) is drawn for every UE (common random numbers); without ``rng`` the
    deterministic mean is returned; ``z`` [U] (N(0,1) per UE, e.g. from a hash RNG) takes
    precedence over ``rng``. ``allow_high_loss=False`` (RMa, §7.4.3.1) forces low loss.

    PT-BR: [U] perda O2I (dB) por UE: perda de prédio para ``indoor``, perda de carro para ``in_car``, senão 0. Com
    um ``d2d_in_m`` por enlace [C,U] (opção de implantação ``o2i_draw: link``) o resultado é [C,U]; o tipo de prédio
    e o termo N(0,1) continuam por UE.

    Com ``rng`` um N(0,1) é sorteado para cada UE (números aleatórios comuns); sem ``rng`` é retornada a média
    determinística; ``z`` [U] (N(0,1) por UE, p.ex. de um RNG por hash) tem precedência sobre ``rng``.
    ``allow_high_loss=False`` (RMa, §7.4.3.1) força baixa perda.
    """
    arrays = [a for a in (d2d_in_m, o2i_high_loss, in_car, indoor) if a is not None]
    if not arrays:
        return np.zeros(0)
    n = int(np.shape(arrays[0])[-1])  # d2d_in_m may be [C,U] (per link) / PT: d2d_in_m pode ser [C,U] (por enlace)
    ind = np.zeros(n, bool) if indoor is None else np.asarray(indoor, dtype=bool)
    car = np.zeros(n, bool) if in_car is None else np.asarray(in_car, dtype=bool) & ~ind
    d_in = np.zeros(n) if d2d_in_m is None else np.asarray(d2d_in_m, dtype=float)
    high = np.zeros(n, bool) if (o2i_high_loss is None or not allow_high_loss) else np.asarray(o2i_high_loss, bool)
    if model == "tr36873":
        mean_b = PL_TW_TR36873_DB + PL_IN_DB_PER_M * d_in
        sig_b = np.zeros(n)
    else:
        mean_b = np.where(high, pl_tw_high_db(fc_ghz), pl_tw_low_db(fc_ghz)) + PL_IN_DB_PER_M * d_in
        sig_b = np.where(high, SIGMA_HIGH_DB, SIGMA_LOW_DB)
    if z is None:
        z = rng.standard_normal(n) if rng is not None else np.zeros(n)
    z = np.asarray(z, dtype=float)
    return np.where(ind, mean_b + sig_b * z, np.where(car, car_mu_db + car_sigma_db * z, 0.0))
