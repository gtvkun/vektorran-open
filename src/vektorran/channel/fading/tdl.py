"""Tapped-delay-line fading (TR 38.901 §7.7.2–7.7.3, §7.7.6) — the fast default model.

Per link (cell c, UE u) a TDL-A..E profile, scaled to a delay spread DS (eq. 7.7-1),
whose Rayleigh taps evolve with a Zheng–Xiao sum-of-sinusoids Doppler process
(:mod:`vektorran.channel.fading.sos`). Output: SISO power gain per RB

    gain[c,u,b] = |H_b(t)|²,  H_b(t) = Σ_l a_l(t) e^{-j2π f_b τ_l},
    f_b = 12·SCS·(b − (B−1)/2)  (relative to f_c)

normalized so that E[gain] = 1 (tables normalized to Σ P_l = 1). Antenna gain, pathloss
and shadowing are *not* included (``includes_antenna_gain = False``).

Complexity control (``fading.md`` §2): only the ``top_k_cells`` strongest cells of each UE
(by received power ``links.rx_rb_mw``; the serving cell ``links.serving_cell`` is always
included, interfaces v1.1) get a detailed channel; the other links keep their mean gain 1.
The selection is refreshed when the large-scale state changes (``links.version``); links that
stay selected keep their state (continuous processes). With ``output="auto"`` and fewer
detailed links than [C,U], the result is the sparse :class:`FadingOutput` (``cells``, ``ues``,
``gain[K,B]``), which the engine consumes without a dense [C,U,B] array.
Per slot the cost is one complex multiply per sinusoid (phasor rotation) plus one complex
GEMM ``a[K,L] @ E[L,B]`` per (profile, DS) group.

PT-BR: Desvanecimento tapped-delay-line (TR 38.901 §7.7.2–7.7.3, §7.7.6) — o modelo padrão rápido.

Por enlace (célula c, UE u), um perfil TDL-A..E escalado para um espalhamento de atraso DS (eq. 7.7-1), cujos
taps de Rayleigh evoluem com um processo Doppler de soma de senoides de Zheng–Xiao
(:mod:`vektorran.channel.fading.sos`). Saída: ganho de potência SISO por RB (fórmulas acima), normalizado para
que E[gain] = 1 (tabelas normalizadas para Σ P_l = 1). Ganho de antena, perda de percurso e sombreamento *não*
estão incluídos (``includes_antenna_gain = False``).

Controle de complexidade (``fading.md`` §2): apenas as ``top_k_cells`` células mais fortes de cada UE (por potência
recebida ``links.rx_rb_mw``; a célula servidora ``links.serving_cell`` é sempre incluída, interfaces v1.1)
recebem um canal detalhado; os demais enlaces mantêm ganho médio 1. A seleção é atualizada quando o estado de
larga escala muda (``links.version``); enlaces que continuam selecionados mantêm o estado (processos
contínuos). Com ``output="auto"`` e menos enlaces detalhados que [C,U], o resultado é o :class:`FadingOutput`
esparso (``cells``, ``ues``, ``gain[K,B]``), que o motor consome sem um array denso [C,U,B]. Por slot o custo é
uma multiplicação complexa por senoide (rotação de fasor) mais um GEMM complexo ``a[K,L] @ E[L,B]`` por grupo
(perfil, DS).
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import Field

from vektorran.channel import scenario as _scn
from vektorran.channel.fading._hold import same_serving, serving_copy
from vektorran.channel.fading.sos import (
    exact_phasors,
    los_phase,
    rotation,
    tap_amplitudes,
    zx_directions,
    zx_phases,
)
from vektorran.channel.fading.tdl_data import TdlProfile, ds_lognormal_params, tdl_profile
from vektorran.channel.shadowing.fields import hash_normal
from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import FadingOutput
from vektorran.core.registry import register

SPEED_OF_LIGHT = 299_792_458.0
_STATES = ("LOS", "NLOS", "O2I")
_SALT_DS = 201

_REFS = [
    "3GPP TR 38.901 V17.0.0 §7.7.2 (Tab. 7.7.2-1..5), §7.7.3 (eq. 7.7-1, Tab. 7.7.3-1), §7.7.6 (eq. 7.7.6-1/2)",
    "3GPP TR 38.901 V17.0.0 Tab. 7.5-6 (µ_lgDS, σ_lgDS)",
    "Y. R. Zheng, C. Xiao, 'Simulation models with correct statistical properties for Rayleigh fading "
    "channels', IEEE Trans. Commun. 51(6), 2003",
    "W. C. Jakes, Microwave Mobile Communications, Wiley, 1974",
]


class _Bank:
    """State of the detailed links of one TDL profile (rows sorted by link id).

    PT-BR: Estado dos enlaces detalhados de um perfil TDL (linhas ordenadas pelo id do enlace).
    """

    def __init__(self, prof: TdlProfile, n_sin: int):
        self.prof = prof
        self.n_sin = n_sin
        self.n_taps = prof.n_taps
        self.keys = np.zeros(0, dtype=np.int64)
        self.D = np.zeros((0, self.n_taps, 2, n_sin), dtype=np.float32)
        self.Z = np.zeros((0, self.n_taps, 2, n_sin), dtype=np.complex64)
        self.R: np.ndarray | None = None
        self.R_fd: np.ndarray | None = None  # Doppler for which R is valid / PT: Doppler para o qual R é válido
        self.fd = np.zeros(0)
        self.zl = np.zeros(0, dtype=np.complex128)  # LOS phasor / PT: fasor LOS
        self.cells = np.zeros(0, dtype=np.int64)
        self.ues = np.zeros(0, dtype=np.int64)
        self.ds_code = np.zeros(0, dtype=np.int64)
        self.order = np.zeros(0, dtype=np.int64)
        self.groups: list[tuple[int, int, int]] = []  # (start, stop, ds_code) in `order`
        # PT: (início, fim, ds_code) em `order`

    @property
    def size(self) -> int:
        return int(self.keys.size)

    def rebuild(
        self,
        seed: int,
        keys: np.ndarray,
        cells: np.ndarray,
        ues: np.ndarray,
        ds_code: np.ndarray,
        fd: np.ndarray,
        t: float,
        dt: float,
        los_ratio: float,
    ) -> None:
        srt = np.argsort(keys, kind="stable")
        keys, cells, ues, ds_code, fd = keys[srt], cells[srt], ues[srt], ds_code[srt], fd[srt]
        if np.array_equal(keys, self.keys) and np.array_equal(ds_code, self.ds_code):
            return  # same detailed links: keep the state untouched
            # PT: mesmos enlaces detalhados: mantém o estado intacto
        pos = np.searchsorted(self.keys, keys)
        pos_c = np.minimum(pos, max(self.size - 1, 0))
        found = (pos < self.size) & (self.keys[pos_c] == keys) if self.size else np.zeros(keys.size, dtype=bool)
        new = ~found
        shape = (keys.size, self.n_taps, 2, self.n_sin)
        D = np.empty(shape, dtype=np.float32)
        Z = np.empty(shape, dtype=np.complex64)
        zl = np.empty(keys.size, dtype=np.complex128)
        R = None
        r_fd = None
        if self.R is not None and self.R_fd is not None and dt > 0:
            R = np.empty(shape, dtype=np.complex64)
            r_fd = np.full(keys.size, np.nan)  # NaN: R of new rows is computed by `advance`
            # PT: NaN: o R das linhas novas é calculado por `advance`
        if found.any():
            src = pos[found]
            D[found], Z[found], zl[found] = self.D[src], self.Z[src], self.zl[src]
            if R is not None and r_fd is not None and self.R is not None and self.R_fd is not None:
                R[found] = self.R[src]
                r_fd[found] = self.R_fd[src]
        if new.any():
            lid = keys[new].astype(np.uint64)
            D[new] = zx_directions(seed, lid, self.n_taps, self.n_sin)
            Z[new] = exact_phasors(D[new], zx_phases(seed, lid, self.n_taps, self.n_sin), fd[new], t)
            zl[new] = np.exp(1j * (2 * np.pi * los_ratio * fd[new] * t + los_phase(seed, lid)))
        self.keys, self.cells, self.ues, self.ds_code = keys, cells, ues, ds_code
        self.D, self.Z, self.zl, self.R, self.R_fd = D, Z, zl, R, r_fd
        self.fd = fd
        self.order = np.argsort(ds_code, kind="stable")
        sc = ds_code[self.order]
        cuts = np.flatnonzero(np.diff(sc)) + 1
        starts = np.r_[0, cuts].astype(int)
        stops = np.r_[cuts, sc.size].astype(int)
        self.groups = [(int(a), int(b), int(sc[a])) for a, b in zip(starts, stops, strict=True)] if sc.size else []

    def advance(self, fd: np.ndarray, dt: float, dt_changed: bool, step: bool, los_ratio: float) -> None:
        """Rotate the phasors by ``dt`` (if ``step``) with the Doppler ``fd`` [K] of each row.

        The rotation ``R`` is computed lazily (static links never need it) and refreshed only
        for rows whose Doppler changed.

        PT-BR: Gira os fasores por ``dt`` (se ``step``) com o Doppler ``fd`` [K] de cada linha.

        A rotação ``R`` é calculada sob demanda (enlaces estáticos nunca precisam dela) e atualizada apenas nas linhas
        cujo Doppler mudou.
        """
        if self.size == 0:
            return
        self.fd = fd
        if not (step and np.any(fd != 0.0)):
            return
        if self.R is None or dt_changed or self.R_fd is None:
            self.R = rotation(self.D, fd, dt)
        else:
            changed = fd != self.R_fd
            if changed.any():
                self.R[changed] = rotation(self.D[changed], fd[changed], dt)
        self.R_fd = fd
        self.Z *= self.R
        if self.prof.los_power > 0:
            self.zl *= np.exp(1j * 2 * np.pi * los_ratio * fd * dt)

    def renormalize(self) -> None:
        if self.size:
            self.Z /= np.abs(self.Z)
            self.zl /= np.abs(self.zl)

    def amplitudes(self) -> np.ndarray:
        a = tap_amplitudes(self.Z, self.prof.powers)
        if self.prof.los_power > 0:
            a[:, 0] += (math.sqrt(self.prof.los_power) * self.zl).astype(np.complex64)
        return a


@register(
    "fading",
    "tdl",
    summary="TDL-A..E (TR 38.901 §7.7.2) with DS scaling, per-RB SISO gain [C,U,B] and Zheng–Xiao Doppler; "
    "detailed channel only for the top-k cells of each UE.",
    summary_pt=(
        "TDL-A..E (TR 38.901 §7.7.2) com reescala do DS, ganho SISO por RB [C,U,B] e "
        "Doppler de Zheng–Xiao; canal detalhado apenas para as top-k células de cada UE."
    ),
    description=(
        "Fast default small-scale model. Profiles: auto (LOS -> profile_los, NLOS/O2I -> profile_nlos) or a fixed "
        "TDL-A..E / flat. Delays scaled by DS (eq. 7.7-1): fixed ds_desired_ns, the scenario median 10^µlgDS "
        "(Tab. 7.5-6) per LOS/NLOS/O2I state, or a per-(site, UE) log-normal draw (lsp). Optional K-factor "
        "scaling of TDL-D/E (§7.7.6). Rayleigh taps follow Zheng–Xiao sum-of-sinusoids (exact J0 ensemble "
        "autocorrelation), evolving continuously between slots; Doppler f_D = v·f_c/c from the UE speed "
        "(or speed_kmh). Links outside the top_k_cells strongest cells of a UE get gain 1."
    ),
    references=_REFS,
    status="tested",
    version="1.0.0",
    author="VektorRAN contributors",
    examples=[
        {"tdl_profile": "C", "ds_source": "fixed", "ds_desired_ns": 300, "speed_kmh": 30},
        {"ds_source": "lsp", "scenario": "umi", "speed_kmh": 3, "top_k_cells": 2},
        {"tdl_profile": "flat", "speed_kmh": 3},
        {"tdl_profile": "D", "k_desired_db": 6.0, "speed_kmh": 60, "subcarriers_per_rb_eval": 3},
    ],
)
class TdlFading(Component):
    """Tapped-delay-line fading with sum-of-sinusoids Doppler (SISO gain per RB).

    PT-BR: Desvanecimento tapped-delay-line com Doppler por soma de senoides (ganho SISO por RB).
    """

    class Params(ParamsModel):
        scenario: Literal["uma", "umi", "rma", "inh_office"] | None = Field(
            None,
            description="Scenario for the DS statistics (Tab. 7.5-6); None = SystemInfo.scenario (else uma).",
            json_schema_extra={
                "description_pt": (
                    "Cenário para as estatísticas de DS (Tabela 7.5-6); None = SystemInfo.scenario (senão uma)."
                )
            },
        )
        tdl_profile: Literal["auto", "A", "B", "C", "D", "E", "flat"] = Field(
            "auto",
            description="TDL profile; auto = profile_los for LOS links, profile_nlos otherwise.",
            json_schema_extra={
                "description_pt": "Perfil TDL; auto = profile_los para enlaces LOS, profile_nlos caso contrário."
            },
        )
        profile_nlos: Literal["A", "B", "C"] = Field(
            "A",
            description="Profile for NLOS/O2I links (auto).",
            json_schema_extra={"description_pt": "Perfil para enlaces NLOS/O2I (auto)."},
        )
        profile_los: Literal["D", "E"] = Field(
            "D",
            description="Profile for LOS links (auto).",
            json_schema_extra={"description_pt": "Perfil para enlaces LOS (auto)."},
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
            json_schema_extra={"unit": "ns", "description_pt": "DS para ds_source=fixed (Tabela 7.7.3-1)."},
        )
        ds_quant_dex: float = Field(
            0.02,
            gt=0,
            le=0.2,
            description="log10 quantization of per-link DS (lsp) to share frequency kernels.",
            json_schema_extra={
                "description_pt": (
                    "Quantização em log10 do DS por enlace (lsp) para compartilhar núcleos de frequência."
                )
            },
        )
        k_desired_db: float | None = Field(
            None,
            description="K-factor for TDL-D/E (None = model value, §7.7.6).",
            json_schema_extra={
                "unit": "dB",
                "description_pt": "Fator K para TDL-D/E (None = valor do modelo, §7.7.6).",
            },
        )
        n_sinusoids: int = Field(
            16,
            ge=4,
            le=256,
            description="Sinusoids per tap and quadrature (Zheng–Xiao N).",
            json_schema_extra={"description_pt": "Senoides por tap e por quadratura (N de Zheng–Xiao)."},
        )
        subcarriers_per_rb_eval: int = Field(
            1,
            ge=1,
            le=12,
            description="Frequency points averaged per RB.",
            json_schema_extra={"description_pt": "Pontos de frequência usados na média por RB."},
        )
        top_k_cells: int | None = Field(
            10,
            ge=1,
            description="Detailed links per UE (strongest cells); None = all.",
            json_schema_extra={"description_pt": "Enlaces detalhados por UE (células mais fortes); None = todos."},
        )
        speed_kmh: float | None = Field(
            None,
            ge=0,
            description="Doppler speed override for every UE (None = UE velocity).",
            json_schema_extra={
                "unit": "km/h",
                "description_pt": "Velocidade Doppler imposta a todos os UEs (None = velocidade do UE).",
            },
        )
        los_doppler_ratio: float = Field(
            0.7,
            description="f_S / f_D of the LOS tap (§7.7.2).",
            json_schema_extra={"description_pt": "f_S / f_D do tap LOS (§7.7.2)."},
        )
        renormalize_every: int = Field(
            1000,
            ge=1,
            description="Slots between phasor re-normalizations.",
            json_schema_extra={"description_pt": "Slots entre renormalizações dos fasores."},
        )
        update_period_slots: int = Field(
            1,
            ge=1,
            le=1000,
            description="Opt-in speed/accuracy trade-off: re-evaluate the fading every N slots and hold it in "
            "between (block fading; link re-selection also waits for the next update). 1 = every slot (exact).",
            json_schema_extra={
                "description_pt": (
                    "Compromisso opcional velocidade/precisão: reavalia o desvanecimento a cada N "
                    "slots e o mantém entre avaliações (desvanecimento em blocos; a reseleção de "
                    "enlaces também aguarda a próxima atualização). 1 = todo slot (exato)."
                )
            },
        )
        output: Literal["auto", "dense", "sparse"] = Field(
            "auto",
            description="FadingOutput form: sparse [K,B] for the detailed links (auto: when K < C·U).",
            json_schema_extra={
                "description_pt": (
                    "Forma do FadingOutput: [K,B] esparso para os enlaces detalhados (auto: quando K < C·U)."
                )
            },
        )

    params: Params

    # ------------------------------------------------------------------ lifecycle / ciclo de vida
    def reset(self, info) -> None:
        super().reset(info)
        self._seed: int | None = None
        self._banks: dict[str, _Bank] = {}
        self._profiles: dict[str, TdlProfile] = {}
        self._kernels: dict[tuple[str, int], np.ndarray] = {}
        self._version: Any = object()
        self._held_serv: np.ndarray | None = None
        self._t: float | None = None
        self._dt = 0.0
        self._steps = 0
        self._cache: FadingOutput | None = None
        self._sel_shape: tuple[int, int] = (0, 0)

    @property
    def scenario(self) -> str:
        return _scn.resolve(self.params.scenario, self.info)

    # ------------------------------------------------------------------ helpers / auxiliares
    def _profile(self, name: str) -> TdlProfile:
        prof = self._profiles.get(name)
        if prof is None:
            prof = tdl_profile(name, self.params.k_desired_db if name in ("D", "E") else None)
            self._profiles[name] = prof
        return prof

    def _link_profiles(self, los: np.ndarray, state: np.ndarray) -> list[tuple[str, np.ndarray]]:
        p = self.params
        if p.tdl_profile != "auto":
            return [(p.tdl_profile, np.ones(los.shape, dtype=bool))]
        is_los = state == 0
        return [(p.profile_los, is_los), (p.profile_nlos, ~is_los)]

    def _ds_codes(self, state: np.ndarray, cells: np.ndarray, ues: np.ndarray) -> np.ndarray:
        """Integer DS code per link (interpreted by :meth:`_ds_of_code`).

        PT-BR: Código inteiro de DS por enlace (interpretado por :meth:`_ds_of_code`).
        """
        p = self.params
        if p.ds_source == "fixed":
            return np.zeros(state.shape, dtype=np.int64)
        if p.ds_source == "median":
            return state.astype(np.int64)
        lay = self.layout
        n_c = int(cells.max()) + 1 if cells.size else 0
        site = np.asarray(lay.channel_site())[cells] if lay is not None and len(lay.cell_site) >= n_c else cells
        z = hash_normal(self._hseed, _SALT_DS, np.asarray(site, dtype=np.int64) + 1, ues)
        lg = np.empty(state.shape)
        assert self.info is not None
        for s in np.unique(state):
            mu, sg = ds_lognormal_params(self.scenario, _STATES[int(s)], self.info.fc_ghz)
            m = state == s
            lg[m] = mu + sg * z[m]
        return np.round(lg / p.ds_quant_dex).astype(np.int64)

    def _ds_of_code(self, code: int) -> float:
        p = self.params
        if p.ds_source == "fixed":
            return p.ds_desired_ns * 1e-9
        if p.ds_source == "median":
            assert self.info is not None
            mu, _ = ds_lognormal_params(self.scenario, _STATES[code], self.info.fc_ghz)
            return 10.0**mu
        return 10.0 ** (code * p.ds_quant_dex)

    def _kernel(self, name: str, code: int) -> np.ndarray:
        """E [L, B·S] = exp(-j2π f τ_l) for profile ``name`` and DS code.

        PT-BR: E [L, B·S] = exp(-j2π f τ_l) para o perfil ``name`` e o código de DS.
        """
        key = (name, code)
        e = self._kernels.get(key)
        if e is None:
            info = self.info
            assert info is not None
            n_b, s = info.n_rb, self.params.subcarriers_per_rb_eval
            rb = 12.0 * info.scs_hz
            f_b = rb * (np.arange(n_b) - (n_b - 1) / 2.0)
            off = info.scs_hz * ((np.arange(s) + 0.5) * 12.0 / s - 6.0)
            f = (f_b[:, None] + off[None, :]).ravel()
            tau = self._profile(name).delays * self._ds_of_code(code)
            e = np.exp(-2j * np.pi * tau[:, None] * f[None, :]).astype(np.complex64)
            self._kernels[key] = e
        return e

    def _doppler(self, links: Any, n_u: int) -> np.ndarray:
        info = self.info
        assert info is not None
        if self.params.speed_kmh is not None:
            v = np.full(n_u, self.params.speed_kmh / 3.6)
        elif getattr(links, "ue_vel_mps", None) is not None:
            v = np.linalg.norm(np.asarray(links.ue_vel_mps, dtype=float), axis=1)
        else:
            v = np.zeros(n_u)
        return v * info.fc_hz / SPEED_OF_LIGHT

    def _select(self, links: Any, fd_u: np.ndarray, t: float) -> None:
        rx = np.asarray(links.rx_rb_mw, dtype=float)
        n_c, n_u = rx.shape
        k = n_c if self.params.top_k_cells is None else min(self.params.top_k_cells, n_c)
        if k < n_c:
            serv = getattr(links, "serving_cell", None)
            if serv is not None and np.shape(serv) == (n_u,):
                sv = np.asarray(serv, dtype=np.int64)
                ok = sv >= 0
                rx = rx.copy()
                rx[sv[ok], np.flatnonzero(ok)] = np.inf  # the serving link is always detailed
                # PT: o enlace servidor é sempre detalhado
            top = np.argpartition(-rx, k - 1, axis=0)[:k]  # [k, U]
        else:
            top = np.broadcast_to(np.arange(n_c)[:, None], (n_c, n_u))
        cells = top.ravel().astype(np.int64)
        ues = np.tile(np.arange(n_u, dtype=np.int64), k)
        los = np.asarray(links.los, dtype=bool)[cells, ues]
        state = np.where(los, 0, 1)
        lay = self.layout
        if self.scenario != "inh_office" and lay is not None and len(lay.ue_indoor) == n_u:
            state = np.where(np.asarray(lay.ue_indoor, dtype=bool)[ues], 2, state)
        codes = self._ds_codes(state, cells, ues)
        link_id = cells * n_u + ues
        seen = set()
        for name, m in self._link_profiles(los, state):
            seen.add(name)
            bank = self._banks.get(name)
            if bank is None:
                bank = self._banks[name] = _Bank(self._profile(name), self.params.n_sinusoids)
            bank.rebuild(
                self._hseed,
                link_id[m],
                cells[m],
                ues[m],
                codes[m],
                fd_u[ues[m]],
                t,
                self._dt,
                self.params.los_doppler_ratio,
            )
        for name in list(self._banks):
            if name not in seen:
                del self._banks[name]
        self._sel_shape = (n_c, n_u)

    @property
    def _hseed(self) -> int:
        """Per-run hash seed, drawn from ``rng`` on the first channel call.

        PT-BR: Semente de hash da execução, sorteada do ``rng`` na primeira chamada de canal.
        """
        seed = self._seed
        assert seed is not None, "hash seed not drawn yet"
        return seed

    # ------------------------------------------------------------------ channel / canal
    def channel(self, links: Any, t_s: float, rng: np.random.Generator) -> FadingOutput:
        info = self.info
        assert info is not None, "reset(info) must be called first"
        if self._seed is None:
            self._seed = int(rng.integers(0, 2**63 - 1))
        t = float(t_s)
        n_c, n_u = np.shape(links.rx_rb_mw)
        period = self.params.update_period_slots
        if (
            period > 1
            and self._cache is not None
            and self._t is not None
            and self._sel_shape == (n_c, n_u)
            and getattr(links, "version", None) == self._version
            and same_serving(links, self._held_serv)
        ):
            # opt-in block fading: keep the last output until N slots have passed since the last update, but only
            # while the large scale and the serving cells are unchanged (a handover must re-select at once, so
            # that the new serving link is detailed)
            # PT: desvanecimento em bloco opcional: mantém a última saída até passarem N slots desde a última
            # PT: atualização, mas apenas enquanto a larga escala e as células servidoras não mudam (um handover
            # PT: precisa re-selecionar na hora, para que o novo enlace servidor seja detalhado)
            if t - self._t < (period - 0.5) * info.slot_duration_s:
                return self._cache
        if period > 1:
            self._held_serv = serving_copy(links)
        fd_u = self._doppler(links, n_u)
        dirty = False
        # 1. advance the kept processes to t
        # PT: 1. avança os processos mantidos até t
        if self._t is not None and self._banks:
            dt = t - self._t
            step = dt != 0.0
            dt_changed = step and not math.isclose(dt, self._dt, rel_tol=1e-7, abs_tol=1e-15)
            if dt_changed:
                self._dt = dt
            for bank in self._banks.values():
                fd_rows = fd_u[bank.ues]
                if (step and np.any(fd_rows != 0.0)) or np.any(fd_rows != bank.fd):
                    dirty = True
                bank.advance(fd_rows, self._dt, dt_changed, step, self.params.los_doppler_ratio)
            self._steps += 1
            if self._steps % self.params.renormalize_every == 0:
                for bank in self._banks.values():
                    bank.renormalize()
        self._t = t
        # 2. (re)select the detailed links when the large scale changed
        # PT: 2. (re)seleciona os enlaces detalhados quando a larga escala mudou
        version = getattr(links, "version", None)
        if version != self._version or self._sel_shape != (n_c, n_u) or not self._banks:
            self._select(links, fd_u, t)
            self._version = version
            dirty = True
        if not dirty and self._cache is not None:
            return self._cache
        # 3. frequency response of the detailed links
        # PT: 3. resposta em frequência dos enlaces detalhados
        flat = self.params.tdl_profile == "flat"
        n_b = 1 if flat else info.n_rb
        s = 1 if flat else self.params.subcarriers_per_rb_eval
        parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for name, bank in self._banks.items():
            if bank.size == 0:
                continue
            a = bank.amplitudes()
            if flat:
                g = (np.abs(a.sum(axis=1)) ** 2)[:, None].astype(np.float32)
                parts.append((bank.cells, bank.ues, g))
                continue
            a = a[bank.order]
            g = np.empty((bank.size, n_b), dtype=np.float32)
            for start, stop, code in bank.groups:
                h = a[start:stop] @ self._kernel(name, code)
                p = np.abs(h)
                np.square(p, out=p)
                g[start:stop] = p if s == 1 else p.reshape(stop - start, n_b, s).mean(axis=2)
            parts.append((bank.cells[bank.order], bank.ues[bank.order], g))
        n_k = sum(c.size for c, _, _ in parts)
        mode = self.params.output
        sparse = mode == "sparse" or (mode == "auto" and n_k < n_c * n_u)
        if sparse:
            cells = np.concatenate([c for c, _, _ in parts]) if parts else np.zeros(0, np.int64)
            ues = np.concatenate([u for _, u, _ in parts]) if parts else np.zeros(0, np.int64)
            gain = np.concatenate([g for _, _, g in parts]) if parts else np.zeros((0, n_b), np.float32)
            for arr in (cells, ues, gain):
                arr.flags.writeable = False
            fo = FadingOutput(gain=gain, cells=cells, ues=ues, includes_antenna_gain=False, normalized=True)
        else:
            out = np.ones((n_c, n_u, n_b), dtype=np.float32)
            for c, u, g in parts:
                out[c, u] = g
            out.flags.writeable = False
            fo = FadingOutput(gain=out, includes_antenna_gain=False, normalized=True)
        self._cache = fo
        return fo

    # ------------------------------------------------------------------ introspection / introspecção
    def n_detailed_links(self) -> int:
        return sum(b.size for b in self._banks.values())


# The SISO CDL stub was replaced by the full CDL model (``vektorran.channel.fading.cdl``);
# the old name is kept as an alias (entry point ``cdl = vektorran.channel.fading.tdl:CdlSisoStub``).
# PT: O stub CDL SISO foi substituído pelo modelo CDL completo (``vektorran.channel.fading.cdl``); o nome antigo é
# mantido como alias (entry point ``cdl = vektorran.channel.fading.tdl:CdlSisoStub``).
from vektorran.channel.fading.cdl import CdlFading as CdlSisoStub  # noqa: E402

__all__ = ["CdlSisoStub", "TdlFading"]
