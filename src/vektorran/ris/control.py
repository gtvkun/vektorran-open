"""Kind ``ris_control``: phase-configuration policies of the RIS panels (``docs/specs/ris.md`` §4).

``configure(slot, view, rng)`` returns one phase array per panel — ``[N_p]`` (a single configuration that every
UE sees) or ``[U, N_p]`` (one configuration per UE: the panel is assumed to be re-configured for each UE it serves,
ideal time sharing) — or ``None`` to keep the current phases. The engine calls it at reset and at the start of
every slot; returning ``None`` when nothing changed keeps the cost at zero.

* ``random`` — i.i.d. uniform phases (a non-configured / diffuse surface, ``|AF|² ≈ N`` on average);
* ``aligned`` — coherent per-UE alignment for the UEs of the controller cell, ``θ_n = −arg(a_{ctrl,n} b_{u,n})``
  (``|AF|² = N²``, the upper bound of ``ris.md`` §3.2); the other UEs see a fixed random configuration;
* ``codebook`` — 2-D DFT beams (oversampling ``O``): ``best`` = per-UE best beam (beam training) or ``sweep`` =
  one beam for all, swept over time;
* ``external`` — the phases are set from outside (a DRL agent, ``set_phases`` / ``set_beam``, applied at the next
  slot), the hook of the RL action ``ris_phase``.

PT-BR: Kind ``ris_control``: políticas de configuração de fase dos painéis RIS (``docs/specs/ris.md`` §4).

``configure(slot, view, rng)`` retorna um array de fases por painel — ``[N_p]`` (uma única configuração que todo
UE vê) ou ``[U, N_p]`` (uma configuração por UE: supõe-se que o painel é reconfigurado para cada UE que atende,
compartilhamento de tempo ideal) — ou ``None`` para manter as fases atuais. O motor o chama no reset e no início
de todo slot; retornar ``None`` quando nada mudou mantém o custo zero.

* ``random`` — fases uniformes i.i.d. (uma superfície não configurada / difusa, ``|AF|² ≈ N`` em média);
* ``aligned`` — alinhamento coerente por UE para os UEs da célula controladora, ``θ_n = −arg(a_{ctrl,n} b_{u,n})``
  (``|AF|² = N²``, o limite superior de ``ris.md`` §3.2); os demais UEs veem uma configuração aleatória fixa;
* ``codebook`` — feixes DFT 2-D (sobreamostragem ``O``): ``best`` = melhor feixe por UE (treinamento de feixe) ou
  ``sweep`` = um feixe para todos, varrido no tempo;
* ``external`` — as fases são definidas de fora (um agente de DRL, ``set_phases`` / ``set_beam``, aplicadas no
  próximo slot), o gancho da ação de RL ``ris_phase``.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import SystemInfo
from vektorran.core.registry import register
from vektorran.ris.geometry import PanelGeometry, RisView

Array = np.ndarray

_TANG = (
    "W. Tang et al., 'Wireless communications with reconfigurable intelligent surface: path loss modeling and "
    "experimental measurement', IEEE Trans. Wireless Commun. 20(1), 2021"
)
_WU = (
    "Q. Wu, R. Zhang, 'Intelligent reflecting surface enhanced wireless network via joint active and passive "
    "beamforming', IEEE Trans. Wireless Commun. 18(11), 2019"
)
_ETSI = "ETSI GR RIS-001 V1.1.1 (2023), use cases; ETSI GR RIS-002 V1.1.1 (2023), technological challenges"


class RisControlBase(Component):
    """Common base: a fixed random fallback configuration per panel (for the UEs a per-UE policy does not
    target) drawn once from the ``ris`` stream.

    PT-BR: Base comum: uma configuração aleatória fixa de reserva por painel (para os UEs que uma política por UE
    não atende) sorteada uma vez do stream ``ris``.
    """

    class Params(ParamsModel):
        pass

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        self._fallback: list[Array] | None = None
        self._version: int | None = None

    def fallback(self, view: RisView, rng: np.random.Generator) -> list[Array]:
        if self._fallback is None or len(self._fallback) != view.n_panels:
            self._fallback = [rng.uniform(0.0, 2.0 * np.pi, pn.n_elements) for pn in view.panels]
        return self._fallback

    def configure(self, slot: int, view: RisView, rng: np.random.Generator) -> list[Array] | None:
        raise NotImplementedError


@register(
    "ris_control",
    "random",
    summary="I.i.d. uniform phases per panel (non-configured / diffuse surface); optionally re-drawn.",
    summary_pt=("Fases uniformes i.i.d. por painel (superfície não configurada / difusa); opcionalmente ressorteadas."),
    references=["docs/specs/ris.md §4", _TANG],
    status="tested",
    author="VektorRAN contributors",
    interface_version="1.8",
    examples=[{"redraw_slots": 5}],
)
class RandomRis(RisControlBase):
    """Random phases: ``θ_n ~ U[0, 2π)``, one configuration per panel.

    PT-BR: Fases aleatórias: ``θ_n ~ U[0, 2π)``, uma configuração por painel.
    """

    class Params(RisControlBase.Params):
        redraw_slots: int = Field(
            0,
            ge=0,
            description="Re-draw the phases every n slots (0 = never).",
            json_schema_extra={"description_pt": "Ressorteia as fases a cada n slots (0 = nunca)."},
        )

    params: Params

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        self._phases: list[Array] | None = None

    def configure(self, slot: int, view: RisView, rng: np.random.Generator) -> list[Array] | None:
        n = self.params.redraw_slots
        if self._phases is not None and not (n and slot > 0 and slot % n == 0):
            return None
        self._phases = [rng.uniform(0.0, 2.0 * np.pi, pn.n_elements) for pn in view.panels]
        return [p.copy() for p in self._phases]


@register(
    "ris_control",
    "aligned",
    summary="Coherent per-UE phase alignment θ = −arg(a·b) for the controller cell's UEs (|AF|² = N²).",
    summary_pt=("Alinhamento coerente de fase por UE θ = −arg(a·b) para os UEs da célula controladora (|AF|² = N²)."),
    description=(
        "Upper bound with ideal CSI and ideal time sharing: whenever a UE of the controller cell is served, the "
        "panel is configured for it. UEs of other cells see a fixed random configuration (others: random) or the "
        "all-zero one (others: zero)."
    ),
    references=["docs/specs/ris.md §4.2", _WU, _TANG],
    status="tested",
    author="VektorRAN contributors",
    interface_version="1.8",
    examples=[{"others": "zero"}],
)
class AlignedRis(RisControlBase):
    """Per-UE coherent alignment (``ris.md`` §4.2).

    PT-BR: Alinhamento coerente por UE (``ris.md`` §4.2).
    """

    class Params(RisControlBase.Params):
        others: Literal["random", "zero"] = Field(
            "random",
            description="Configuration seen by non-target UEs.",
            json_schema_extra={"description_pt": "Configuração vista pelos UEs não alvo."},
        )

    params: Params

    def configure(self, slot: int, view: RisView, rng: np.random.Generator) -> list[Array] | None:
        if self._version is not None and view.version == self._version:
            return None
        self._version = view.version
        base = self.fallback(view, rng) if self.params.others == "random" else None
        out = []
        for p, pn in enumerate(view.panels):
            ph = np.zeros((view.n_ues, pn.n_elements))
            if base is not None:
                ph[:] = base[p][None, :]
            t = np.flatnonzero(view.targets(p))
            if t.size:
                ph[t] = -np.angle(view.cascade(p, t))
            out.append(ph)
        return out


def dft_beam_phases(panel: PanelGeometry, index: int, oversampling: int = 1) -> Array:
    """Phases [N] of the 2-D DFT beam ``index = m_h·M_v + m_v`` (``M = O·N`` per axis):
    ``θ = −2π (m_h i_h / M_h + m_v i_v / M_v)`` (element order of ``ris.geometry``).

    PT-BR: Fases [N] do feixe DFT 2-D ``index = m_h·M_v + m_v`` (``M = O·N`` por eixo):
    ``θ = −2π (m_h i_h / M_h + m_v i_v / M_v)`` (ordem dos elementos de ``ris.geometry``).
    """
    mh_n, mv_n = oversampling * panel.n_h, oversampling * panel.n_v
    idx = int(index) % (mh_n * mv_n)
    mh, mv = divmod(idx, mv_n)
    ih, iv = np.meshgrid(np.arange(panel.n_h), np.arange(panel.n_v), indexing="ij")
    return np.mod(-2.0 * np.pi * (mh * ih / mh_n + mv * iv / mv_n), 2.0 * np.pi).reshape(-1)


def n_beams(panel: PanelGeometry, oversampling: int = 1) -> int:
    """Size ``O² N_h N_v`` of the DFT codebook of a panel.

    PT-BR: Tamanho ``O² N_h N_v`` do livro-código DFT de um painel.
    """
    return int(oversampling**2 * panel.n_h * panel.n_v)


def best_beams(view: RisView, p: int, ues: Array, oversampling: int = 1) -> Array:
    """Index of the DFT beam that maximizes ``|AF|`` of the controller-cell path for each UE (one oversampled
    2-D FFT per UE: ``AF(m) = Σ_n a_n b_n e^{−j2π(m_h i_h/M_h + m_v i_v/M_v)}``).

    PT-BR: Índice do feixe DFT que maximiza ``|AF|`` do caminho da célula controladora para cada UE (uma FFT 2-D
    sobreamostrada por UE: ``AF(m) = Σ_n a_n b_n e^{−j2π(m_h i_h/M_h + m_v i_v/M_v)}``).
    """
    pn = view.panels[p]
    x = view.cascade(p, ues).reshape(-1, pn.n_h, pn.n_v)
    big = np.fft.fft2(x, s=(oversampling * pn.n_h, oversampling * pn.n_v), axes=(1, 2))
    return np.argmax(np.abs(big).reshape(x.shape[0], -1), axis=1)


@register(
    "ris_control",
    "codebook",
    summary="2-D DFT beam codebook: per-UE best beam (beam training) or a beam swept over time.",
    summary_pt=(
        "Codebook de feixes DFT 2-D: melhor feixe por UE (treinamento de feixes) ou um feixe varrido ao longo do tempo."
    ),
    description=(
        "Codebook of O²·N_h·N_v DFT beams θ = −2π(m_h i_h/M_h + m_v i_v/M_v). mode 'best': each UE of the "
        "controller cell gets the beam with the largest |AF| (exhaustive beam training, ideal time sharing); "
        "'sweep': every UE sees beam floor(slot/dwell_slots) mod O²N (beam sweeping)."
    ),
    references=["docs/specs/ris.md §4.3", _ETSI, _TANG],
    status="tested",
    author="VektorRAN contributors",
    interface_version="1.8",
    examples=[{"mode": "sweep", "dwell_slots": 2}, {"oversampling": 2}],
)
class CodebookRis(RisControlBase):
    """DFT codebook / beam sweeping (``ris.md`` §4.3).

    PT-BR: Livro-código DFT / varredura de feixe (``ris.md`` §4.3).
    """

    class Params(RisControlBase.Params):
        mode: Literal["best", "sweep"] = Field(
            "best",
            description="Per-UE best beam or time sweep.",
            json_schema_extra={"description_pt": "Melhor feixe por UE ou varredura temporal."},
        )
        oversampling: int = Field(
            1,
            ge=1,
            le=4,
            description="DFT oversampling O per axis.",
            json_schema_extra={"description_pt": "Sobreamostragem DFT O por eixo."},
        )
        dwell_slots: int = Field(
            1,
            ge=1,
            description="Slots per beam in sweep mode.",
            json_schema_extra={"description_pt": "Slots por feixe no modo de varredura."},
        )
        others: Literal["random", "zero"] = Field(
            "random",
            description="Configuration of non-target UEs (best).",
            json_schema_extra={"description_pt": "Configuração dos UEs não alvo (best)."},
        )

    params: Params

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        self._beam: int | None = None

    def configure(self, slot: int, view: RisView, rng: np.random.Generator) -> list[Array] | None:
        o = self.params.oversampling
        if self.params.mode == "sweep":
            beam = slot // self.params.dwell_slots
            if self._beam is not None and beam == self._beam and view.version == self._version:
                return None
            self._beam, self._version = beam, view.version
            return [dft_beam_phases(pn, beam, o) for pn in view.panels]
        if self._version is not None and view.version == self._version:
            return None
        self._version = view.version
        base = self.fallback(view, rng) if self.params.others == "random" else None
        out = []
        for p, pn in enumerate(view.panels):
            ph = np.zeros((view.n_ues, pn.n_elements))
            if base is not None:
                ph[:] = base[p][None, :]
            t = np.flatnonzero(view.targets(p))
            if t.size:
                beams = best_beams(view, p, t, o)
                uniq, inv = np.unique(beams, return_inverse=True)
                book = np.stack([dft_beam_phases(pn, int(b), o) for b in uniq])
                ph[t] = book[inv.reshape(-1)]
            out.append(ph)
        return out


@register(
    "ris_control",
    "external",
    summary="Phases set from outside (DRL agent): set_phases(panel, θ) / set_beam(panel, index), next slot.",
    summary_pt=(
        "Fases definidas externamente (agente DRL): set_phases(panel, θ) / set_beam(panel, index), no próximo slot."
    ),
    description=(
        "The hook for agent-controlled surfaces. The configuration is one phase vector per panel (seen by every "
        "UE); a new one takes effect at the start of the next slot (one-slot control latency). initial: the "
        "configuration before the first command (zero or random)."
    ),
    references=["docs/specs/ris.md §4.4", "docs/specs/rl.md", _ETSI],
    status="tested",
    author="VektorRAN contributors",
    interface_version="1.8",
    examples=[{"initial": "random"}],
)
class ExternalRis(RisControlBase):
    """Externally controlled phases (``ris.md`` §4.4).

    PT-BR: Fases controladas externamente (``ris.md`` §4.4).
    """

    class Params(RisControlBase.Params):
        initial: Literal["zero", "random"] = Field(
            "zero",
            description="Phases before the first command.",
            json_schema_extra={"description_pt": "Fases antes do primeiro comando."},
        )
        oversampling: int = Field(
            1,
            ge=1,
            le=4,
            description="DFT oversampling of set_beam.",
            json_schema_extra={"description_pt": "Sobreamostragem DFT de set_beam."},
        )

    params: Params

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        self._phases: list[Array] | None = None
        self._panels: list[PanelGeometry] = []
        self._pending = False

    @property
    def n_panels(self) -> int:
        return len(self._panels)

    def n_elements(self, panel: int) -> int:
        return self._panels[panel].n_elements

    def n_beams(self, panel: int) -> int:
        return n_beams(self._panels[panel], self.params.oversampling)

    def phases(self, panel: int) -> Array:
        """Current (last commanded) phases [N] of ``panel``.

        PT-BR: Fases atuais (último comando) [N] do ``panel``.
        """
        assert self._phases is not None, "configure() has not run yet"
        return self._phases[panel].copy()

    def set_phases(self, panel: int, theta: Any) -> None:
        """Command phases ``theta`` [N_p] (radians) for ``panel``; applied at the next slot.

        PT-BR: Comanda as fases ``theta`` [N_p] (radianos) do ``panel``; aplicadas no próximo slot.
        """
        assert self._phases is not None, "configure() has not run yet"
        th = np.asarray(theta, dtype=float).reshape(-1)
        if th.size != self._panels[panel].n_elements:
            raise ValueError(f"panel {panel}: {th.size} phases given, {self._panels[panel].n_elements} expected")
        if not np.all(np.isfinite(th)):
            raise ValueError("RIS phases must be finite")
        th = np.mod(th, 2.0 * np.pi)
        if not np.array_equal(th, self._phases[panel]):
            self._phases[panel] = th
            self._pending = True

    def set_beam(self, panel: int, index: int) -> None:
        """Command the DFT beam ``index`` (``ris.control.dft_beam_phases``) for ``panel``.

        PT-BR: Comanda o feixe DFT ``index`` (``ris.control.dft_beam_phases``) para o ``panel``.
        """
        self.set_phases(panel, dft_beam_phases(self._panels[panel], index, self.params.oversampling))

    def configure(self, slot: int, view: RisView, rng: np.random.Generator) -> list[Array] | None:
        if self._phases is None:
            self._panels = list(view.panels)
            if self.params.initial == "random":
                self._phases = [rng.uniform(0.0, 2.0 * np.pi, pn.n_elements) for pn in view.panels]
            else:
                self._phases = [np.zeros(pn.n_elements) for pn in view.panels]
            return [p.copy() for p in self._phases]
        if not self._pending:
            return None
        self._pending = False
        return [p.copy() for p in self._phases]
