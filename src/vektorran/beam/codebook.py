"""Beam grids, beam gains, L1-RSRP quantization and dynamic blockage (``docs/specs/beam_management.md`` §2–§4).

* :func:`beam_grid` — a uniform grid of beam directions (LCS zenith/azimuth), beam ``b = i_zen·n_az + i_az``;
* :func:`beam_weights` — matched (conjugate) weights ``w_b = a*(θ_b, φ_b)/√E`` on the elements of the first
  polarization of a TR 38.901 panel (the ``fixed_beam`` weighting of :class:`~vektorran.antenna.tr38901.Tr38901Panel`
  for every beam of the grid), so ``max |Σ_e w_e a_e|² = E`` at the beam direction;
* :func:`bs_beam_gains_db` / :func:`ue_beam_gains_db` — element pattern + array factor of every beam towards the
  geometric (LOS) direction of every link, TR 38.901 §7.3 / §7.1.3;
* :func:`quantize_l1_rsrp` — 7-bit absolute (−140…−44 dBm, 1 dB) + 4-bit differential (2 dB) reporting of
  TS 38.214 §5.2.1.4.3;
* :class:`MarkovBlockage` — two-state (unblocked/blocked) continuous-time Markov chain per link.

PT-BR: Grades de feixes, ganhos de feixe, quantização do L1-RSRP e bloqueio dinâmico
(``docs/specs/beam_management.md`` §2–§4).

* :func:`beam_grid` — uma grade uniforme de direções de feixe (zênite/azimute no LCS), feixe
  ``b = i_zen·n_az + i_az``;
* :func:`beam_weights` — pesos casados (conjugados) ``w_b = a*(θ_b, φ_b)/√E`` nos elementos da primeira polarização
  de um painel TR 38.901 (a ponderação ``fixed_beam`` de :class:`~vektorran.antenna.tr38901.Tr38901Panel` para todo
  feixe da grade), então ``max |Σ_e w_e a_e|² = E`` na direção do feixe;
* :func:`bs_beam_gains_db` / :func:`ue_beam_gains_db` — padrão do elemento + fator de arranjo de todo feixe na
  direção geométrica (LOS) de todo enlace, TR 38.901 §7.3 / §7.1.3;
* :func:`quantize_l1_rsrp` — relatório absoluto de 7 bits (−140…−44 dBm, 1 dB) + diferencial de 4 bits (2 dB) da
  TS 38.214 §5.2.1.4.3;
* :class:`MarkovBlockage` — cadeia de Markov de tempo contínuo de dois estados (desbloqueado/bloqueado) por enlace.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vektorran.antenna.tr38901 import steering_lcs

Array = np.ndarray

#: L1-RSRP reporting range and steps (TS 38.214 V17 §5.2.1.4.3).
# PT: Faixa e passos do relatório de L1-RSRP (TS 38.214 V17 §5.2.1.4.3).
L1_RSRP_MIN_DBM = -140.0
L1_RSRP_MAX_DBM = -44.0
L1_RSRP_DIFF_STEP_DB = 2.0
L1_RSRP_DIFF_LEVELS = 16


def _axis(n: int, lo: float, hi: float) -> Array:
    """[n] uniform angles from ``lo`` to ``hi`` (deg); a single angle is the middle of the range.

    PT-BR: [n] ângulos uniformes de ``lo`` a ``hi`` (graus); um único ângulo é o meio da faixa.
    """
    return np.array([0.5 * (lo + hi)]) if n == 1 else np.linspace(lo, hi, n)


def beam_grid(
    n_az: int, n_zen: int, az_min: float, az_max: float, zen_min: float, zen_max: float
) -> tuple[Array, Array]:
    """``(theta_deg, phi_deg)`` [n_az·n_zen] LCS beam directions; beam ``b = i_zen·n_az + i_az``. A single beam
    on an axis points at the middle of its range.

    PT-BR: ``(theta_deg, phi_deg)`` [n_az·n_zen] direções de feixe no LCS; feixe ``b = i_zen·n_az + i_az``. Um único
    feixe num eixo aponta para o meio da sua faixa.
    """
    zen, az = np.meshgrid(_axis(n_zen, zen_min, zen_max), _axis(n_az, az_min, az_max), indexing="ij")
    return zen.ravel(), az.ravel()


def beam_weights(panel: Any, theta_lcs_deg: Array, phi_lcs_deg: Array) -> tuple[Array, Array]:
    """``(W [E', NB], sel [E])``: matched weights of every beam on the elements of the first polarization
    (``sel``), ``‖w_b‖ = 1``.

    PT-BR: ``(W [E', NB], sel [E])``: pesos casados de todo feixe nos elementos da primeira polarização (``sel``),
    ``‖w_b‖ = 1``.
    """
    sel = np.asarray(panel.element_pol) == 0
    a = steering_lcs(
        np.asarray(theta_lcs_deg, dtype=float), np.asarray(phi_lcs_deg, dtype=float), panel.element_pos[sel]
    )
    return (np.conj(a) / np.sqrt(sel.sum())).T, sel


def _gains_db(panel: Any, th_p: Array, ph_p: Array, w: Array, sel: Array) -> Array:
    """[..., NB] element gain + array factor (dB) for LCS directions ``(th_p, ph_p)``.

    PT-BR: [..., NB] ganho do elemento + fator de arranjo (dB) para as direções no LCS ``(th_p, ph_p)``.
    """
    a = steering_lcs(th_p, ph_p, panel.element_pos[sel])  # [..., E'] / PT: [..., E']
    af = np.abs(a @ w) ** 2  # [..., NB] / PT: [..., NB]
    return np.asarray(panel.element_gain_db(th_p, ph_p))[..., None] + 10.0 * np.log10(np.maximum(af, 1e-30))


def bs_beam_gains_db(
    panel: Any, theta_deg: Array, phi_deg: Array, orientation_deg: Array, w: Array, sel: Array
) -> Array:
    """[C, n, NB] gain (dBi) of every BS beam towards the GCS directions ``(theta_deg, phi_deg)`` [C, n] of the
    links (orientation [C, 3] rows (α, β, γ), the panel's ``extra_downtilt_deg`` included).

    PT-BR: [C, n, NB] ganho (dBi) de todo feixe da BS nas direções GCS ``(theta_deg, phi_deg)`` [C, n] dos enlaces
    (orientação [C, 3] linhas (α, β, γ), incluído o ``extra_downtilt_deg`` do painel).
    """
    th_p, ph_p, _ = panel._lcs(np.asarray(theta_deg, dtype=float), np.asarray(phi_deg, dtype=float), orientation_deg)
    return _gains_db(panel, th_p, ph_p, w, sel)


def ue_beam_gains_db(
    panel: Any, theta_deg: Array, phi_deg: Array, ue_orientation_deg: Array, w: Array, sel: Array
) -> Array:
    """[C, n, NB_ue] gain (dBi) of every UE beam towards the BSs: the arrival direction of link (c, u) is the
    reverse of its departure direction ``(180° − θ, φ + 180°)``; UE orientation [n, 3].

    PT-BR: [C, n, NB_ue] ganho (dBi) de todo feixe do UE na direção das BSs: a direção de chegada do enlace (c, u) é o
    inverso da sua direção de partida ``(180° − θ, φ + 180°)``; orientação do UE [n, 3].
    """
    th_a = (180.0 - np.asarray(theta_deg, dtype=float)).T  # [n, C] / PT: [n, C]
    ph_a = (np.asarray(phi_deg, dtype=float) + 180.0).T
    th_p, ph_p, _ = panel._lcs(th_a, ph_a, ue_orientation_deg)
    return np.transpose(_gains_db(panel, th_p, ph_p, w, sel), (1, 0, 2))


def quantize_l1_rsrp(rsrp_dbm: Array) -> Array:
    """Reported L1-RSRP values [..., N] of beams sorted by decreasing RSRP (TS 38.214 §5.2.1.4.3, mapping of
    TS 38.133 §10.1.6.1). The strongest is reported with 7 bits and a 1 dB step: the value is the lower edge of its
    1 dB interval ``[k, k+1)``, saturated to −140 dBm (``< −140``) and −44 dBm (``≥ −44``). The others are a 4-bit
    differential with a 2 dB step relative to the **largest measured** value: ``Δ = r_max − r`` in ``[2d, 2d+2)``
    → level ``d`` (0…15, level 15 = ``Δ ≥ 30 dB``), reported as ``top − 2d``. The exact edge intervals of the
    tables are to be confirmed (``beam_management.md`` §3.2).

    PT-BR: Valores de L1-RSRP reportados [..., N] de feixes ordenados por RSRP decrescente (TS 38.214 §5.2.1.4.3,
    mapeamento da TS 38.133 §10.1.6.1). O mais forte é reportado com 7 bits e passo de 1 dB: o valor é a borda
    inferior do seu intervalo de 1 dB ``[k, k+1)``, saturado em −140 dBm (``< −140``) e −44 dBm (``≥ −44``). Os
    demais são um diferencial de 4 bits com passo de 2 dB em relação ao **maior valor medido**:
    ``Δ = r_max − r`` em ``[2d, 2d+2)`` → nível ``d`` (0…15, nível 15 = ``Δ ≥ 30 dB``), reportado como
    ``top − 2d``. Os intervalos exatos das bordas das tabelas estão a confirmar (``beam_management.md`` §3.2).
    """
    r = np.asarray(rsrp_dbm, dtype=float)
    r_max = r[..., :1]
    top = np.clip(np.floor(r_max), L1_RSRP_MIN_DBM, L1_RSRP_MAX_DBM)
    with np.errstate(invalid="ignore"):
        delta = np.where(np.isfinite(r_max), r_max - r[..., 1:], np.inf)
    d = np.clip(np.floor(delta / L1_RSRP_DIFF_STEP_DB), 0, L1_RSRP_DIFF_LEVELS - 1)
    return np.concatenate([top, top - L1_RSRP_DIFF_STEP_DB * d], axis=-1)


class MarkovBlockage:
    """Two-state Markov blockage of every (cell, UE) link: an unblocked link becomes blocked with rate
    ``1/mean_unblocked_s`` and recovers with rate ``1/mean_blocked_s``; started in the stationary distribution
    ``P(blocked) = T_b / (T_b + T_u)``. Links outside ``mask`` are never blocked.

    PT-BR: Bloqueio de Markov de dois estados de todo enlace (célula, UE): um enlace desbloqueado fica bloqueado com
    taxa ``1/mean_unblocked_s`` e se recupera com taxa ``1/mean_blocked_s``; começa na distribuição estacionária
    ``P(bloqueado) = T_b / (T_b + T_u)``. Enlaces fora de ``mask`` nunca são bloqueados.
    """

    def __init__(self, shape: tuple[int, int], mean_blocked_s: float, mean_unblocked_s: float, loss_db: float):
        self.mean_blocked_s = float(mean_blocked_s)
        self.mean_unblocked_s = float(mean_unblocked_s)
        self.loss_db = float(loss_db)
        self.state = np.zeros(shape, dtype=bool)
        self._started = False

    @property
    def p_blocked(self) -> float:
        return self.mean_blocked_s / (self.mean_blocked_s + self.mean_unblocked_s)

    def step(self, dt_s: float, rng: np.random.Generator, mask: Array) -> bool:
        """Advance by ``dt_s``; returns True when some link changed state.

        PT-BR: Avança ``dt_s``; retorna True quando algum enlace mudou de estado.
        """
        u = rng.random(self.state.shape)
        if not self._started:
            self._started = True
            new = (u < self.p_blocked) & mask
        else:
            p_on = -np.expm1(-dt_s / self.mean_unblocked_s)
            p_off = -np.expm1(-dt_s / self.mean_blocked_s)
            new = np.where(self.state, u >= p_off, u < p_on) & mask
        changed = not np.array_equal(new, self.state)
        self.state = new
        return changed

    def factor_lin(self) -> Array:
        """[C, U] linear power factor of the blockage (1 or 10^(−loss/10)).

        PT-BR: [C, U] fator de potência linear do bloqueio (1 ou 10^(−perda/10)).
        """
        return np.where(self.state, 10.0 ** (-self.loss_db / 10.0), 1.0)
