"""Packet arrival generators (``traffic_qos.md`` §4), one random stream per UE.

A *source* owns a subset of UEs and, for each, a private ``numpy.random.Generator``. Arrival
times are continuous (seconds). ``generate(t_end)`` returns every not-yet-emitted arrival with
time ``< t_end`` (it may also return some later ones); arrivals of one UE depend only on that
UE's stream and on the generation horizons, which are a fixed time grid — so the arrival
process is identical across schedulers (common random numbers).

Models
------
* :class:`CbrSource` — constant bit rate with optional uniform jitter.
* :class:`Ftp3Source` — 3GPP FTP traffic model 3: fixed-size files, Poisson arrivals
  (TR 36.872 Annex A.2.1.3 / TR 36.889 Annex A).
* :class:`VoipSource` — two-state on–off Markov model evaluated per 20 ms voice frame
  (ITU-R M.2135-1 VoIP model; TR 36.814 Annex A): talk-spurt packets every frame, SID
  packets every ``sid_period`` while silent.
* :class:`NgmnVideoSource` — NGMN video streaming: frames every 100 ms, 8 slices per frame,
  truncated-Pareto slice sizes and inter-slice intervals (NGMN Evaluation Methodology 2008).
* :class:`XrSource` — 3GPP TR 38.838 §5.1 DL XR/CG video: one packet per frame at ``fps``,
  truncated-Gaussian size (mean R/(8·fps), std 10.5 %, range [50 %, 150 %]) and truncated-Gaussian
  arrival jitter (std 2 ms, range ±4 ms).

PT-BR: Geradores de chegada de pacotes (``traffic_qos.md`` §4), um stream aleatório por UE.

Uma *fonte* possui um subconjunto de UEs e, para cada um, um ``numpy.random.Generator`` privado. Os instantes de
chegada são contínuos (segundos). ``generate(t_end)`` retorna toda chegada ainda não emitida com instante
``< t_end`` (pode também retornar algumas posteriores); as chegadas de um UE dependem apenas do stream desse UE e
dos horizontes de geração, que são uma grade de tempo fixa — então o processo de chegadas é idêntico entre
escalonadores (números aleatórios comuns).

Modelos:

* :class:`CbrSource` — taxa de bits constante com jitter uniforme opcional.
* :class:`Ftp3Source` — modelo de tráfego FTP 3 da 3GPP: arquivos de tamanho fixo, chegadas de Poisson
  (TR 36.872 Anexo A.2.1.3 / TR 36.889 Anexo A).
* :class:`VoipSource` — modelo de Markov on–off de dois estados avaliado por quadro de voz de 20 ms (modelo VoIP
  da ITU-R M.2135-1; TR 36.814 Anexo A): pacotes de surto de fala a cada quadro, pacotes SID a cada
  ``sid_period`` durante o silêncio.
* :class:`NgmnVideoSource` — streaming de vídeo NGMN: quadros a cada 100 ms, 8 fatias por quadro, tamanhos de
  fatia e intervalos entre fatias Pareto truncados (NGMN Evaluation Methodology 2008).
* :class:`XrSource` — vídeo DL XR/CG da 3GPP TR 38.838 §5.1: um pacote por quadro a ``fps``, tamanho gaussiano
  truncado (média R/(8·fps), desvio 10.5 %, faixa [50 %, 150 %]) e jitter de chegada gaussiano truncado
  (desvio 2 ms, faixa ±4 ms).
"""

from __future__ import annotations

import numpy as np

Events = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]  # ue, t_s, size_bytes, tag


def _empty() -> Events:
    return np.zeros(0, np.int64), np.zeros(0), np.zeros(0), np.zeros(0, np.int64)


def _concat(parts: list[Events]) -> Events:
    if not parts:
        return _empty()
    ue, t, size, kind = (np.concatenate([p[i] for p in parts]) for i in range(4))
    return ue, t, size, kind


def truncated_pareto(rng: np.random.Generator, n: int, k: float, alpha: float, x_max: float) -> np.ndarray:
    """Pareto(k, α) samples saturated at ``x_max`` (``x = k / U^{1/α}``, ``U ∈ (0, 1]``).

    PT-BR: Amostras Pareto(k, α) saturadas em ``x_max`` (``x = k / U^{1/α}``, ``U ∈ (0, 1]``).
    """
    u = 1.0 - rng.random(n)
    return np.minimum(k / u ** (1.0 / alpha), x_max)


def truncated_pareto_mean(k: float, alpha: float, x_max: float) -> float:
    """Mean of :func:`truncated_pareto`: αk/(α−1) − k^α·x_max^{1−α}/(α−1) (α ≠ 1).

    PT-BR: Média de :func:`truncated_pareto`: αk/(α−1) − k^α·x_max^{1−α}/(α−1) (α ≠ 1).
    """
    return alpha * k / (alpha - 1.0) - k**alpha * x_max ** (1.0 - alpha) / (alpha - 1.0)


def truncated_normal(rng: np.random.Generator, n: int, mean: float, std: float, lo: float, hi: float) -> np.ndarray:
    """Gaussian samples restricted to [lo, hi] by re-sampling the ones outside.

    PT-BR: Amostras gaussianas restritas a [lo, hi] por reamostragem das que caem fora.
    """
    x = rng.normal(mean, std, n) if std > 0 else np.full(n, mean)
    bad = (x < lo) | (x > hi)
    while bad.any():
        x[bad] = rng.normal(mean, std, int(bad.sum()))
        bad = (x < lo) | (x > hi)
    return x


class Source:
    """Base class: ``ue`` [K] global UE indices, ``rngs`` one generator per UE.

    PT-BR: Classe base: ``ue`` [K] índices globais de UE, ``rngs`` um gerador por UE.
    """

    #: arrivals may precede their nominal instant by at most this much (jitter) [s]
    # PT: as chegadas podem anteceder o seu instante nominal em no máximo isto (jitter) [s]
    early_s: float = 0.0

    def __init__(self, ue: np.ndarray, rngs: list[np.random.Generator]):
        self.ue = np.asarray(ue, dtype=np.int64)
        self.rngs = rngs
        if len(rngs) != self.ue.size:
            raise ValueError("one generator per UE is required")

    def generate(self, t_end: float) -> Events:
        raise NotImplementedError

    def mean_rate_bps(self) -> float:
        raise NotImplementedError


class PeriodicSource(Source):
    """Helper for frame-based sources: frame k of UE i is nominally at ``phase_i + k·period``.

    PT-BR: Auxiliar para fontes baseadas em quadros: o quadro k do UE i fica nominalmente em ``phase_i + k·period``.
    """

    def __init__(self, ue: np.ndarray, rngs: list[np.random.Generator], period_s: float, random_phase: bool):
        super().__init__(ue, rngs)
        self.period_s = float(period_s)
        self.phase_s = np.array([g.uniform(0.0, period_s) if random_phase else 0.0 for g in rngs])
        self.next_k = np.zeros(self.ue.size, dtype=np.int64)

    def _frames(self, i: int, t_end: float) -> np.ndarray:
        """Indices of the frames of UE ``i`` whose nominal time is < ``t_end + early_s``.

        PT-BR: Índices dos quadros do UE ``i`` cujo instante nominal é < ``t_end + early_s``.
        """
        last = int(np.ceil((t_end + self.early_s - self.phase_s[i]) / self.period_s - 1e-12))
        k0 = int(self.next_k[i])
        if last <= k0:
            return np.zeros(0, np.int64)
        self.next_k[i] = last
        return np.arange(k0, last, dtype=np.int64)


class CbrSource(PeriodicSource):
    """``size_bytes`` every ``period_s`` (+ U[−j, j] jitter).

    PT-BR: ``size_bytes`` a cada ``period_s`` (+ jitter U[−j, j]).
    """

    def __init__(self, ue, rngs, size_bytes: float, period_s: float, jitter_s: float = 0.0, random_phase=True):
        super().__init__(ue, rngs, period_s, random_phase)
        self.size_bytes = float(size_bytes)
        self.jitter_s = float(jitter_s)
        self.early_s = self.jitter_s

    def generate(self, t_end: float) -> Events:
        parts = []
        for i, g in enumerate(self.rngs):
            k = self._frames(i, t_end)
            if k.size == 0:
                continue
            t = self.phase_s[i] + k * self.period_s
            if self.jitter_s > 0:
                t = np.maximum(t + g.uniform(-self.jitter_s, self.jitter_s, k.size), 0.0)
            parts.append((np.full(k.size, self.ue[i]), t, np.full(k.size, self.size_bytes), k))
        return _concat(parts)

    def mean_rate_bps(self) -> float:
        return 8.0 * self.size_bytes / self.period_s


class Ftp3Source(Source):
    """Files of ``file_size_bytes`` arriving as a Poisson process of rate ``lambda_per_s``.

    PT-BR: Arquivos de ``file_size_bytes`` chegando como um processo de Poisson de taxa ``lambda_per_s``.
    """

    def __init__(self, ue, rngs, file_size_bytes: float, lambda_per_s: float):
        super().__init__(ue, rngs)
        self.file_size_bytes = float(file_size_bytes)
        self.lam = float(lambda_per_s)
        self.next_t = np.array([g.exponential(1.0 / self.lam) for g in rngs])
        self.count = np.zeros(self.ue.size, dtype=np.int64)

    def generate(self, t_end: float) -> Events:
        parts = []
        for i, g in enumerate(self.rngs):
            ts = []
            t = self.next_t[i]
            while t < t_end:
                ts.append(t)
                t += g.exponential(1.0 / self.lam)
            self.next_t[i] = t
            if ts:
                n = len(ts)
                tag = np.arange(self.count[i], self.count[i] + n)
                self.count[i] += n
                parts.append((np.full(n, self.ue[i]), np.asarray(ts), np.full(n, self.file_size_bytes), tag))
        return _concat(parts)

    def mean_rate_bps(self) -> float:
        return 8.0 * self.file_size_bytes * self.lam


class VoipSource(PeriodicSource):
    """Two-state (talk/silence) Markov chain updated once per voice frame.

    PT-BR: Cadeia de Markov de dois estados (fala/silêncio) atualizada uma vez por quadro de voz.
    """

    def __init__(
        self,
        ue,
        rngs,
        frame_s: float = 0.02,
        p_switch: float = 0.01,
        payload_on_bytes: float = 40.0,
        sid_period_s: float = 0.16,
        payload_sid_bytes: float = 15.0,
        random_phase: bool = True,
    ):
        super().__init__(ue, rngs, frame_s, random_phase)
        self.p = float(p_switch)
        self.on_bytes = float(payload_on_bytes)
        self.sid_bytes = float(payload_sid_bytes)
        self.sid_every = max(1, round(sid_period_s / frame_s))
        # stationary start: P(on) = 1/2 for a symmetric chain
        # PT: início estacionário: P(on) = 1/2 para uma cadeia simétrica
        self.on = np.array([g.random() < 0.5 for g in rngs], dtype=bool)
        self.off_run = np.zeros(self.ue.size, dtype=np.int64)
        self.on_frames = np.zeros(self.ue.size, dtype=np.int64)  # diagnostics / PT: diagnóstico
        self.n_frames = np.zeros(self.ue.size, dtype=np.int64)

    def generate(self, t_end: float) -> Events:
        parts = []
        for i, g in enumerate(self.rngs):
            k = self._frames(i, t_end)
            if k.size == 0:
                continue
            sw = g.random(k.size) < self.p
            on, run = bool(self.on[i]), int(self.off_run[i])
            size = np.zeros(k.size)
            n_on = 0
            for j in range(k.size):
                if sw[j]:
                    on = not on
                    run = 0
                if on:
                    size[j] = self.on_bytes
                    n_on += 1
                else:
                    if run % self.sid_every == 0:
                        size[j] = self.sid_bytes
                    run += 1
            self.on[i], self.off_run[i] = on, run
            self.on_frames[i] += n_on
            self.n_frames[i] += k.size
            keep = size > 0
            t = self.phase_s[i] + k[keep] * self.period_s
            parts.append((np.full(int(keep.sum()), self.ue[i]), t, size[keep], k[keep]))
        return _concat(parts)

    def mean_rate_bps(self) -> float:
        # symmetric chain → 50 % activity
        # PT: cadeia simétrica → 50 % de atividade
        return 0.5 * 8.0 * self.on_bytes / self.period_s + 0.5 * 8.0 * self.sid_bytes / (self.sid_every * self.period_s)


class NgmnVideoSource(PeriodicSource):
    """NGMN video streaming: ``slices_per_frame`` truncated-Pareto slices per frame.

    PT-BR: Streaming de vídeo NGMN: ``slices_per_frame`` fatias Pareto truncadas por quadro.
    """

    def __init__(
        self,
        ue,
        rngs,
        frame_s: float = 0.1,
        slices_per_frame: int = 8,
        size_k_bytes: float = 40.0,
        size_alpha: float = 1.2,
        size_max_bytes: float = 250.0,
        gap_k_s: float = 0.0025,
        gap_alpha: float = 1.2,
        gap_max_s: float = 0.0125,
        random_phase: bool = True,
    ):
        super().__init__(ue, rngs, frame_s, random_phase)
        self.n = int(slices_per_frame)
        self.size = (size_k_bytes, size_alpha, size_max_bytes)
        self.gap = (gap_k_s, gap_alpha, gap_max_s)

    def generate(self, t_end: float) -> Events:
        parts = []
        n = self.n
        for i, g in enumerate(self.rngs):
            k = self._frames(i, t_end)
            if k.size == 0:
                continue
            nf = k.size
            sizes = truncated_pareto(g, nf * n, *self.size).reshape(nf, n)
            gaps = truncated_pareto(g, nf * (n - 1), *self.gap).reshape(nf, n - 1)
            offs = np.concatenate([np.zeros((nf, 1)), np.cumsum(gaps, axis=1)], axis=1)
            t = (self.phase_s[i] + k[:, None] * self.period_s + offs).ravel()
            parts.append((np.full(nf * n, self.ue[i]), t, sizes.ravel(), np.repeat(k, n)))
        return _concat(parts)

    def mean_rate_bps(self) -> float:
        return 8.0 * self.n * truncated_pareto_mean(*self.size) / self.period_s


class XrSource(PeriodicSource):
    """TR 38.838 XR / cloud-gaming DL video: one (large) packet per frame with jitter.

    PT-BR: Vídeo DL XR / cloud gaming da TR 38.838: um pacote (grande) por quadro, com jitter.
    """

    def __init__(
        self,
        ue,
        rngs,
        rate_bps: float = 30e6,
        fps: float = 60.0,
        size_std_frac: float = 0.105,
        size_range: tuple[float, float] = (0.5, 1.5),
        jitter_std_s: float = 0.002,
        jitter_max_s: float = 0.004,
        random_phase: bool = True,
    ):
        super().__init__(ue, rngs, 1.0 / fps, random_phase)
        self.mean_bytes = rate_bps / (8.0 * fps)
        self.size_std = size_std_frac * self.mean_bytes
        self.size_lo, self.size_hi = size_range[0] * self.mean_bytes, size_range[1] * self.mean_bytes
        self.j_std, self.j_max = float(jitter_std_s), float(jitter_max_s)
        self.early_s = self.j_max
        self.rate_bps = float(rate_bps)

    def generate(self, t_end: float) -> Events:
        parts = []
        for i, g in enumerate(self.rngs):
            k = self._frames(i, t_end)
            if k.size == 0:
                continue
            size = truncated_normal(g, k.size, self.mean_bytes, self.size_std, self.size_lo, self.size_hi)
            jit = truncated_normal(g, k.size, 0.0, self.j_std, -self.j_max, self.j_max)
            t = np.maximum(self.phase_s[i] + k * self.period_s + jit, 0.0)
            parts.append((np.full(k.size, self.ue[i]), t, size, k))
        return _concat(parts)

    def mean_rate_bps(self) -> float:
        return 8.0 * self.mean_bytes / self.period_s
