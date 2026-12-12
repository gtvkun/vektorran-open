"""Ray-based channel coefficients shared by ``fading/cdl`` and ``fading/stochastic_38901``.

Implements TR 38.901 V17.0.0 §7.5 step 11 for a batch of K links, each described by R_r rays
(angles, powers, XPR, initial phases) grouped into P delay paths:

    H_{u,s}(f_b, t) = Σ_p e^{−j2π f_b τ_p} Σ_{r∈p} c_{r,u,s} e^{jψ_r(t)}                 (F-14/F-18)

    c_{r,u,s} = sqrt(P_r) [F_rx,u,θ F_rx,u,φ](θ_ZOA, φ_AOA) · Pol_r · [F_tx,s,θ F_tx,s,φ]ᵀ(θ_ZOD, φ_AOD)
                · e^{j2π r̂_rx·d_rx,u/λ0} e^{j2π r̂_tx·d_tx,s/λ0}                          (eq. 7.5-22/28)

    Pol_r = [[e^{jΦθθ}, κ^{-1/2} e^{jΦθφ}], [κ^{-1/2} e^{jΦφθ}, e^{jΦφφ}]]   (NLOS rays)
    Pol_r = e^{jΦ_LOS} [[1, 0], [0, −1]]                                           (LOS ray, eq. 7.5-29)

    ψ_r(t) = ψ_r(t0) + 2π ν_r (t − t0),   ν_r = r̂_rx,rᵀ v̄ / λ0                    (eq. 7.5-25)

The time-invariant part ``c`` is computed once per segment; per slot only the Doppler phasors
are rotated (one complex multiply per ray) and summed per path; the frequency response is a
batched product with the per-link kernel ``E[k,p,b] = e^{−j2π f_b τ_{k,p}}``. ψ is tracked
exactly (float64) so a segment change (new angles, procedure A) keeps the phase continuous.

Antenna arrays: :class:`ElementArray` (one element, TR 38.901 Tab. 7.3-1 pattern or isotropic,
slant ζ) is the fast SISO path; :class:`PanelArray` wraps an
:class:`~vektorran.antenna.tr38901.Tr38901Panel` (field patterns in the GCS and element
positions, eq. 7.1-11/A-11).

PT-BR: Coeficientes de canal baseados em raios compartilhados por ``fading/cdl`` e ``fading/stochastic_38901``.

Implementa o passo 11 da TR 38.901 V17.0.0 §7.5 para um lote de K enlaces, cada um descrito por R_r raios
(ângulos, potências, XPR, fases iniciais) agrupados em P caminhos de atraso: ver as fórmulas acima
(F-14/F-18, eq. 7.5-22/28, 7.5-29, 7.5-25).

A parte invariante no tempo ``c`` é calculada uma vez por segmento; a cada slot só os fasores Doppler são
girados (uma multiplicação complexa por raio) e somados por caminho; a resposta em frequência é um produto em
lote com o kernel por enlace ``E[k,p,b] = e^{−j2π f_b τ_{k,p}}``. ψ é acompanhado exatamente (float64), então
uma mudança de segmento (novos ângulos, procedimento A) mantém a fase contínua.

Arranjos de antena: :class:`ElementArray` (um elemento, padrão da TR 38.901 Tab. 7.3-1 ou isotrópico, slant ζ)
é o caminho SISO rápido; :class:`PanelArray` encapsula um :class:`~vektorran.antenna.tr38901.Tr38901Panel`
(padrões de campo no GCS e posições dos elementos, eq. 7.1-11/A-11).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from vektorran.antenna.tr38901 import direction_vector, element_pattern_db, gcs_to_lcs

SPEED_OF_LIGHT = 299_792_458.0
_TWO_PI = 2.0 * math.pi


# ============================================================================ antennas / antenas
class ArrayModel(Protocol):
    """Antenna array as seen by the ray engine (GCS, per-link orientation).

    PT-BR: Arranjo de antenas visto pelo motor de raios (GCS, orientação por enlace).
    """

    n_elements: int

    def field(self, theta: np.ndarray, phi: np.ndarray, orient: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(F_θ, F_φ) [K,R_r,E] (√linear) for GCS directions [K,R_r] and orientation [K,3].

        PT-BR: (F_θ, F_φ) [K,R_r,E] (√linear) para direções GCS [K,R_r] e orientação [K,3].
        """
        ...

    def phase(self, theta: np.ndarray, phi: np.ndarray, orient: np.ndarray) -> np.ndarray | None:
        """Array phase e^{j2π r̂·d_e} [K,R_r,E] (None = all elements at the origin).

        PT-BR: Fase do arranjo e^{j2π r̂·d_e} [K,R_r,E] (None = todos os elementos na origem).
        """
        ...

    def ref_gain_lin(self, theta: np.ndarray, phi: np.ndarray, orient: np.ndarray) -> np.ndarray:
        """Element power gain (linear) used for the ``los`` normalization, [K] directions.

        PT-BR: Ganho de potência do elemento (linear) usado na normalização ``los``, [K] direções.
        """
        ...


class ElementArray:
    """Single element at the origin: TR 38.901 element pattern (Tab. 7.3-1) or isotropic,
    linear polarization with slant ``slant_deg`` (polarization model 2, eq. 7.3-4/5).

    PT-BR: Elemento único na origem: padrão de elemento da TR 38.901 (Tab. 7.3-1) ou isotrópico, polarização linear com
    slant ``slant_deg`` (modelo de polarização 2, eq. 7.3-4/5).
    """

    n_elements = 1

    def __init__(
        self,
        pattern: str = "isotropic",
        slant_deg: float = 0.0,
        theta_3db_deg: float = 65.0,
        phi_3db_deg: float = 65.0,
        sla_v_db: float = 30.0,
        a_max_db: float = 30.0,
        g_max_dbi: float = 8.0,
        extra_downtilt_deg: float = 0.0,
    ):
        self.pattern = pattern
        self.slant = math.radians(slant_deg)
        self.kw = dict(theta_3db_deg=theta_3db_deg, phi_3db_deg=phi_3db_deg, sla_v_db=sla_v_db, a_max_db=a_max_db,
                       g_max_dbi=g_max_dbi)  # fmt: skip
        self.extra_downtilt_deg = extra_downtilt_deg

    def _lcs(self, theta: np.ndarray, phi: np.ndarray, orient: np.ndarray) -> tuple[np.ndarray, ...]:
        o = np.asarray(orient, dtype=float)
        lead = (slice(None),) + (None,) * (np.ndim(theta) - 1)
        return gcs_to_lcs(theta, phi, o[:, 0][lead], (o[:, 1] + self.extra_downtilt_deg)[lead], o[:, 2][lead])

    def _gain_lin(self, th_p: np.ndarray, ph_p: np.ndarray) -> np.ndarray:
        if self.pattern == "isotropic":
            return np.ones(np.shape(th_p))
        return 10.0 ** (element_pattern_db(th_p, ph_p, **self.kw) / 10.0)  # type: ignore[arg-type]

    def field(self, theta: np.ndarray, phi: np.ndarray, orient: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        th_p, ph_p, psi = self._lcs(theta, phi, orient)
        amp = np.sqrt(self._gain_lin(th_p, ph_p))
        fl_t, fl_p = amp * math.cos(self.slant), amp * math.sin(self.slant)
        c, s = np.cos(np.radians(psi)), np.sin(np.radians(psi))
        return (c * fl_t - s * fl_p)[..., None], (s * fl_t + c * fl_p)[..., None]

    def phase(self, theta: np.ndarray, phi: np.ndarray, orient: np.ndarray) -> np.ndarray | None:
        return None

    def ref_gain_lin(self, theta: np.ndarray, phi: np.ndarray, orient: np.ndarray) -> np.ndarray:
        th_p, ph_p, _ = self._lcs(theta, phi, orient)
        return self._gain_lin(th_p, ph_p)


class PanelArray:
    """Adapter for :class:`~vektorran.antenna.tr38901.Tr38901Panel` (or any object with
    ``field_gcs``, ``steering``, ``element_gain_db``/``_lcs`` and ``n_elements``).

    PT-BR: Adaptador para :class:`~vektorran.antenna.tr38901.Tr38901Panel` (ou qualquer objeto com ``field_gcs``,
    ``steering``, ``element_gain_db``/``_lcs`` e ``n_elements``).
    """

    def __init__(self, panel: Any):
        self.panel = panel
        self.n_elements = int(panel.n_elements)

    def field(self, theta: np.ndarray, phi: np.ndarray, orient: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.panel.field_gcs(theta, phi, orient)

    def phase(self, theta: np.ndarray, phi: np.ndarray, orient: np.ndarray) -> np.ndarray | None:
        if not np.any(self.panel.element_pos):
            return None
        return self.panel.steering(theta, phi, orient)

    def ref_gain_lin(self, theta: np.ndarray, phi: np.ndarray, orient: np.ndarray) -> np.ndarray:
        th_p, ph_p, _ = self.panel._lcs(theta, phi, orient)
        return 10.0 ** (np.asarray(self.panel.element_gain_db(th_p, ph_p)) / 10.0)


# ============================================================================ rays / raios
@dataclass
class RaySet:
    """Time-invariant ray description of K links (angles in degrees, GCS).

    ``power`` [K,R_r] ray powers (sum ≤ 1 per link), ``inv_xpr`` [K,R_r] = κ^{-1/2},
    ``phases`` [K,R_r,4] initial phases (θθ, θφ, φθ, φφ); ``los`` [R_r] bool marks the specular
    LOS ray slot (its phase is ``phases[...,0]``); ``path_starts`` [P] first ray of each delay
    path (rays of a path are contiguous); ``tau_s`` [K,P] path delays.

    PT-BR: Descrição invariante no tempo dos raios de K enlaces (ângulos em graus, GCS).

    ``power`` [K,R_r] potências dos raios (soma ≤ 1 por enlace), ``inv_xpr`` [K,R_r] = κ^{-1/2}, ``phases``
    [K,R_r,4] fases iniciais (θθ, θφ, φθ, φφ); ``los`` [R_r] bool marca a posição do raio LOS especular (sua fase é
    ``phases[...,0]``); ``path_starts`` [P] primeiro raio de cada caminho de atraso (os raios de um caminho são
    contíguos); ``tau_s`` [K,P] atrasos dos caminhos.
    """

    zoa: np.ndarray
    aoa: np.ndarray
    zod: np.ndarray
    aod: np.ndarray
    power: np.ndarray
    inv_xpr: np.ndarray
    phases: np.ndarray
    los: np.ndarray
    path_starts: np.ndarray
    tau_s: np.ndarray

    @property
    def n_links(self) -> int:
        return int(self.power.shape[0])

    @property
    def n_rays(self) -> int:
        return int(self.power.shape[1])


def polarization_matrix(rs: RaySet) -> np.ndarray:
    """Pol [K,R_r,2,2] complex64 (eq. 7.5-22 / 7.5-29).

    PT-BR: Pol [K,R_r,2,2] complex64 (eq. 7.5-22 / 7.5-29).
    """
    e = np.exp(1j * rs.phases)
    x = rs.inv_xpr
    pol = np.empty((*rs.power.shape, 2, 2), dtype=np.complex128)
    pol[..., 0, 0] = e[..., 0]
    pol[..., 0, 1] = x * e[..., 1]
    pol[..., 1, 0] = x * e[..., 2]
    pol[..., 1, 1] = e[..., 3]
    if np.any(rs.los):
        lp = e[:, rs.los, 0]
        pol[:, rs.los, 0, 0] = lp
        pol[:, rs.los, 0, 1] = 0.0
        pol[:, rs.los, 1, 0] = 0.0
        pol[:, rs.los, 1, 1] = -lp
    return pol


def ray_coefficients(
    rs: RaySet,
    tx: ArrayModel,
    rx: ArrayModel,
    tx_orient: np.ndarray,
    rx_orient: np.ndarray,
    tx_ref: np.ndarray | None = None,
    rx_ref: np.ndarray | None = None,
) -> np.ndarray:
    """c [K,R_r,R,T] complex64 (time-invariant part of eq. 7.5-22/28/29).

    ``tx_ref``/``rx_ref`` [K]: power gains the coefficients are divided by (normalization).

    PT-BR: c [K,R_r,R,T] complex64 (parte invariante no tempo da eq. 7.5-22/28/29).

    ``tx_ref``/``rx_ref`` [K]: ganhos de potência pelos quais os coeficientes são divididos (normalização).
    """
    pol = polarization_matrix(rs)
    ft_t, ft_p = tx.field(rs.zod, rs.aod, tx_orient)  # [K,Rr,T]
    fr_t, fr_p = rx.field(rs.zoa, rs.aoa, rx_orient)  # [K,Rr,R]
    # Pol · F_tx -> [K,Rr,2,T]
    g_t = pol[..., 0, 0, None] * ft_t + pol[..., 0, 1, None] * ft_p
    g_p = pol[..., 1, 0, None] * ft_t + pol[..., 1, 1, None] * ft_p
    a_tx = tx.phase(rs.zod, rs.aod, tx_orient)
    if a_tx is not None:
        g_t = g_t * a_tx
        g_p = g_p * a_tx
    a_rx = rx.phase(rs.zoa, rs.aoa, rx_orient)
    if a_rx is not None:
        fr_t = fr_t * a_rx
        fr_p = fr_p * a_rx
    c = fr_t[..., :, None] * g_t[..., None, :] + fr_p[..., :, None] * g_p[..., None, :]
    amp = np.sqrt(rs.power)
    if tx_ref is not None:
        amp = amp / np.sqrt(np.asarray(tx_ref, dtype=float))[:, None]
    if rx_ref is not None:
        amp = amp / np.sqrt(np.asarray(rx_ref, dtype=float))[:, None]
    return (c * amp[..., None, None]).astype(np.complex64)


def doppler_hz(rs: RaySet, vel_mps: np.ndarray, fc_hz: float) -> np.ndarray:
    """ν [K,R_r] = r̂_rx·v̄/λ0 (eq. 7.5-25); ``vel_mps`` [K,3].

    PT-BR: ν [K,R_r] = r̂_rx·v̄/λ0 (eq. 7.5-25); ``vel_mps`` [K,3].
    """
    r = direction_vector(rs.zoa, rs.aoa)  # [K,Rr,3]
    return np.einsum("krj,kj->kr", r, np.asarray(vel_mps, dtype=float)) * (fc_hz / SPEED_OF_LIGHT)


def freq_kernel(tau_s: np.ndarray, f_hz: np.ndarray) -> np.ndarray:
    """E [K,P,F] = e^{−j2π f τ} complex64.

    PT-BR: E [K,P,F] = e^{−j2π f τ} complex64.
    """
    ph = (-_TWO_PI * np.asarray(tau_s, dtype=float))[..., None] * np.asarray(f_hz, dtype=float)
    return np.exp(1j * ph).astype(np.complex64)


def rb_frequencies(n_rb: int, scs_hz: float, per_rb: int = 1) -> np.ndarray:
    """Frequencies relative to f_c [B·S]: RB centres 12·SCS·(b − (B−1)/2), with ``per_rb`` > 1
    points spread uniformly inside each RB.

    PT-BR: Frequências relativas a f_c [B·S]: centros dos RBs 12·SCS·(b − (B−1)/2), com ``per_rb`` > 1 pontos
    distribuídos uniformemente dentro de cada RB.
    """
    rb = 12.0 * scs_hz
    f_b = rb * (np.arange(n_rb) - (n_rb - 1) / 2.0)
    off = scs_hz * ((np.arange(per_rb) + 0.5) * 12.0 / per_rb - 6.0) if per_rb > 1 else np.zeros(1)
    return (f_b[:, None] + off[None, :]).ravel()


# ============================================================================ evolution / evolução
class RayState:
    """Per-link time evolution of the ray phasors (rows = links).

    Holds ``coef`` [K,R_r,Q] (Q = R·T), Doppler ``nu`` [K,R_r], phase ``psi0`` [K,R_r] at
    ``t0`` [K] and the frequency kernel ``E`` [K,P,F]. :meth:`advance` rotates the current
    phasors; :meth:`response` returns H [K,Q,F].

    PT-BR: Evolução temporal por enlace dos fasores dos raios (linhas = enlaces).

    Guarda ``coef`` [K,R_r,Q] (Q = R·T), o Doppler ``nu`` [K,R_r], a fase ``psi0`` [K,R_r] em ``t0`` [K] e o kernel
    de frequência ``E`` [K,P,F]. :meth:`advance` gira os fasores atuais; :meth:`response` devolve H [K,Q,F].
    """

    def __init__(self, path_starts: np.ndarray, n_q: int, n_f: int):
        self.path_starts = np.asarray(path_starts, dtype=np.intp)
        self.n_q, self.n_f = int(n_q), int(n_f)
        self.keys = np.zeros(0, dtype=np.int64)
        self.coef = np.zeros((0, 0, self.n_q), dtype=np.complex64)
        self.nu = np.zeros((0, 0))
        self.psi0 = np.zeros((0, 0))
        self.t0 = np.zeros(0)
        self.E = np.zeros((0, self.path_starts.size, self.n_f), dtype=np.complex64)
        self.S: np.ndarray | None = None  # current coef·e^{jψ(t)} / PT: coef atual·e^{jψ(t)}
        self.t: float | None = None
        self._rot: np.ndarray | None = None
        self._rot_dt: float | None = None
        self._steps = 0

    @property
    def size(self) -> int:
        return int(self.keys.size)

    def psi(self, t: float, rows: np.ndarray | slice = slice(None)) -> np.ndarray:
        return self.psi0[rows] + _TWO_PI * self.nu[rows] * (t - self.t0[rows])[:, None]

    def set_rows(
        self, keys: np.ndarray, coef: np.ndarray, nu: np.ndarray, psi0: np.ndarray, t0: np.ndarray, E: np.ndarray
    ) -> None:
        """Replace the whole state (rows sorted by ``keys``).

        PT-BR: Substitui o estado inteiro (linhas ordenadas por ``keys``).
        """
        self.keys, self.coef, self.nu, self.psi0, self.t0, self.E = keys, coef, nu, psi0, t0, E
        self.S = None
        self._rot = None

    def update_rows(self, rows: np.ndarray, coef: np.ndarray, nu: np.ndarray, t: float, E: np.ndarray) -> None:
        """New segment for ``rows`` at time ``t`` with continuous ψ.

        PT-BR: Novo segmento para ``rows`` no instante ``t`` com ψ contínuo.
        """
        if rows.size == 0:
            return
        psi_now = self.psi(t, rows)
        self.psi0[rows] = psi_now
        self.t0[rows] = t
        self.nu[rows] = nu
        self.coef[rows] = coef
        self.E[rows] = E
        if self.S is not None and self.t is not None:
            self.S[rows] = coef * np.exp(1j * (psi_now + _TWO_PI * nu * (self.t - t)))[..., None].astype(np.complex64)
        self._rot = None

    def _exact(self, t: float) -> np.ndarray:
        return (self.coef * np.exp(1j * self.psi(t))[..., None]).astype(np.complex64)

    def advance(self, t: float, resync_every: int = 2000) -> None:
        if self.size == 0:
            self.t = t
            return
        if self.S is None or self.t is None:
            self.S = self._exact(t)
        elif t != self.t:
            dt = t - self.t
            self._steps += 1
            if self._steps % resync_every == 0 or dt < 0:
                self.S = self._exact(t)
            else:
                if self._rot is None or self._rot_dt is None or not math.isclose(dt, self._rot_dt, rel_tol=1e-9):
                    self._rot = np.exp(1j * _TWO_PI * self.nu * dt).astype(np.complex64)[..., None]
                    self._rot_dt = dt
                self.S *= self._rot
        self.t = t

    def is_static(self) -> bool:
        return bool(self.size == 0 or not np.any(self.nu))

    def path_amplitudes(self) -> np.ndarray:
        """a [K,P,Q]: sum of the current ray phasors of each path.

        PT-BR: a [K,P,Q]: soma dos fasores atuais dos raios de cada caminho.
        """
        assert self.S is not None
        return np.add.reduceat(self.S, self.path_starts, axis=1)

    def response(self) -> np.ndarray:
        """H [K,Q,F] complex64.

        PT-BR: H [K,Q,F] complex64.
        """
        a = self.path_amplitudes()  # [K,P,Q]
        return np.matmul(a.transpose(0, 2, 1), self.E)
