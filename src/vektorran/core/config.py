"""Typed, inheritable scenario configuration.

A scenario is a YAML file validated by :class:`ScenarioConfig`. Sections that choose a
component use ``{name: <registered name>, params: {...}}`` (or the shorthand
``<name>``); ``params`` are validated against the component's ``Params`` model, and the
resolved config contains every parameter with its default.

Inheritance (``extends``)
-------------------------
``extends: minimal`` (or a list, merged left to right) loads the base scenario first —
looked up as a file path relative to the current file, in the search paths, then in the
built-in catalog ``vektorran/catalog/<name>.yaml`` — and deep-merges the child on top:

* mappings are merged key by key, everything else (scalars, lists) is replaced;
* a component section whose ``name`` changes is replaced *entirely* (the parameters of
  the old component are not inherited);
* ``plugins`` paths are resolved relative to the file that declares them;
* ``description`` and ``description_pt`` always come from the same layer: a layer that sets
  ``description`` but not ``description_pt`` drops the inherited ``description_pt``;
* the chain is recorded in ``ScenarioConfig.lineage`` (base first).

Plugins and trust
-----------------
Validating a :class:`ScenarioConfig` never imports or runs code. :func:`load_scenario` imports
``plugins:`` entries *before* validation according to ``allow_plugins``: by default only module
names and ``.py`` files inside the folder of the scenario file that lists them (``True`` trusts
everything, ``False`` nothing). A scenario file is code: load files from strangers with
``allow_plugins=False``.

PT-BR: Configuração de cenário tipada e herdável.

Um cenário é um arquivo YAML validado por :class:`ScenarioConfig`. As seções que escolhem um componente usam
``{name: <nome registrado>, params: {...}}`` (ou a forma curta ``<name>``); os ``params`` são validados contra o
modelo ``Params`` do componente, e a config resolvida contém todo parâmetro com o seu valor padrão.

Herança (``extends``): ``extends: minimal`` (ou uma lista, mesclada da esquerda para a direita) carrega primeiro
o cenário base — procurado como caminho relativo ao arquivo atual, nos caminhos de busca e depois no catálogo
embutido ``vektorran/catalog/<name>.yaml`` — e mescla profundamente o filho por cima:

* mapeamentos são mesclados chave a chave, todo o resto (escalares, listas) é substituído;
* uma seção de componente cujo ``name`` muda é substituída *inteiramente* (os parâmetros do componente antigo
  não são herdados);
* caminhos de ``plugins`` são resolvidos em relação ao arquivo que os declara;
* ``description`` e ``description_pt`` vêm sempre da mesma camada: uma camada que define ``description`` mas não
  ``description_pt`` descarta o ``description_pt`` herdado;
* a cadeia é registrada em ``ScenarioConfig.lineage`` (base primeiro).

Plugins e confiança: validar um :class:`ScenarioConfig` nunca importa nem executa código. :func:`load_scenario`
importa as entradas de ``plugins:`` *antes* da validação conforme ``allow_plugins``: por padrão apenas nomes de módulo e
arquivos ``.py`` dentro da pasta do arquivo de cenário que os lista (``True`` confia em tudo, ``False`` em nada).
Um arquivo de cenário é código: carregue arquivos de terceiros com ``allow_plugins=False``.
"""

from __future__ import annotations

import copy
import math
import warnings
from collections.abc import Iterable, Mapping
from importlib import resources
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from vektorran.core import registry

# ============================================================================ NR numerology
#: Maximum transmission bandwidth configuration N_RB (TS 38.101-1 Table 5.3.2-1, FR1).
# PT: numerologia NR — configuração de largura de banda máxima de transmissão N_RB (TS 38.101-1 Tabela 5.3.2-1, FR1).
_NRB_FR1: dict[int, dict[float, int]] = {
    15: {5: 25, 10: 52, 15: 79, 20: 106, 25: 133, 30: 160, 35: 188, 40: 216, 45: 242, 50: 270},
    30: {
        5: 11,
        10: 24,
        15: 38,
        20: 51,
        25: 65,
        30: 78,
        35: 92,
        40: 106,
        45: 119,
        50: 133,
        60: 162,
        70: 189,
        80: 217,
        90: 245,
        100: 273,
    },
    60: {
        10: 11,
        15: 18,
        20: 24,
        25: 31,
        30: 38,
        35: 44,
        40: 51,
        45: 58,
        50: 65,
        60: 79,
        70: 93,
        80: 107,
        90: 121,
        100: 135,
    },
}
#: TS 38.101-2 Table 5.3.2-1 (FR2).
# PT: TS 38.101-2 Tabela 5.3.2-1 (FR2).
_NRB_FR2: dict[int, dict[float, int]] = {
    60: {50: 66, 100: 132, 200: 264},
    120: {50: 32, 100: 66, 200: 132, 400: 264},
}


def tabulated_n_rb(bandwidth_mhz: float, scs_khz: float, fc_ghz: float) -> int | None:
    """N_RB of TS 38.101-1/-2 Table 5.3.2-1 for a channel bandwidth/SCS (FR by ``fc_ghz`` > 7.125 GHz), or
    ``None`` when the combination is not in the table.

    PT-BR: N_RB da Tabela 5.3.2-1 da TS 38.101-1/-2 para uma largura de banda de canal/SCS (FR por ``fc_ghz`` >
    7,125 GHz), ou ``None`` quando a combinação não está na tabela.
    """
    table = _NRB_FR2 if fc_ghz > 7.125 else _NRB_FR1
    n = table.get(int(scs_khz), {}).get(float(bandwidth_mhz))
    if n is None:
        n = table.get(int(scs_khz), {}).get(int(bandwidth_mhz))
    return None if n is None else int(n)


def max_n_rb(bandwidth_mhz: float, scs_khz: float, fc_ghz: float) -> int:
    """N_RB for a channel bandwidth/SCS (3GPP tables); falls back to a 90 % occupancy
    estimate when the combination is not tabulated.

    PT-BR: N_RB para uma largura de banda de canal/SCS (tabelas da 3GPP); recai numa estimativa de 90 % de ocupação
    quando a combinação não está tabelada.
    """
    n = tabulated_n_rb(bandwidth_mhz, scs_khz, fc_ghz)
    if n is not None:
        return n
    return max(1, math.floor(0.9 * bandwidth_mhz * 1e6 / (12 * scs_khz * 1e3)))


# ============================================================================ sections / seções
class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=False)


class ComponentSpec(_Section):
    """Choice of a component: registered ``name`` + its ``params``.

    PT-BR: Escolha de um componente: ``name`` registrado + seus ``params``.
    """

    name: str
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _shorthand(cls, v: Any) -> Any:
        if isinstance(v, str):
            return {"name": v}
        return v


def _spec(name: str, **params: Any) -> Any:
    return Field(default_factory=lambda: ComponentSpec(name=name, params=dict(params)))


class SimulationConfig(_Section):
    n_slots: int = Field(1000, ge=1, description="Default number of slots of a run.")
    numerology: int | None = Field(None, ge=0, le=6, description="NR numerology mu (TS 38.211 §4.2).")
    scs_khz: float | None = Field(None, description="Subcarrier spacing 15*2^mu kHz.")
    seed: int = Field(0, ge=0, description="Master seed (see vektorran.core.rng).")
    ls_update_distance_m: float = Field(
        1.0,
        gt=0,
        description="Refresh the large scale of a UE after it moved this far (TR 38.901 §7.6.3.2; mobility.md).",
    )

    @model_validator(mode="wrap")
    @classmethod
    def _derived_fields(cls, data: Any, handler: Any) -> SimulationConfig:
        """Accept the derived ``slot_duration_s`` written by :meth:`ScenarioConfig.resolved` (so a
        resolved config / provenance reloads); it must match the numerology.

        PT-BR: Aceita o ``slot_duration_s`` derivado escrito por :meth:`ScenarioConfig.resolved` (para que uma config
        resolvida / proveniência possa ser recarregada); ele deve ser coerente com a numerologia.
        """
        given = None
        if isinstance(data, Mapping) and "slot_duration_s" in data:
            data = dict(data)
            given = data.pop("slot_duration_s")
        out = handler(data)
        if given is not None and not math.isclose(float(given), out.slot_duration_s, rel_tol=1e-9):
            raise ValueError(
                f"simulation.slot_duration_s={given} is derived from the numerology (mu={out.numerology} -> "
                f"{out.slot_duration_s}); remove it or set simulation.numerology instead"
            )
        return out

    @model_validator(mode="after")
    def _numerology(self) -> SimulationConfig:
        if self.numerology is None and self.scs_khz is None:
            self.numerology = 0
        if self.numerology is None:
            scs = self.scs_khz
            assert scs is not None  # both None was handled above / PT: os dois None foram tratados acima
            mu = math.log2(float(scs) / 15.0)
            if not mu.is_integer() or not 0 <= mu <= 6:
                raise ValueError(f"scs_khz={self.scs_khz} is not 15*2^mu")
            self.numerology = int(mu)
        expected = 15.0 * 2**self.numerology
        if self.scs_khz is None:
            self.scs_khz = expected
        elif not math.isclose(self.scs_khz, expected):
            raise ValueError(f"scs_khz={self.scs_khz} inconsistent with numerology={self.numerology}")
        return self

    @property
    def slot_duration_s(self) -> float:
        """1 ms / 2^mu (14-symbol slot, TS 38.211 §4.3.2).

        PT-BR: 1 ms / 2^mu (slot de 14 símbolos, TS 38.211 §4.3.2).
        """
        return 1e-3 / 2 ** int(self.numerology or 0)


class CarrierConfig(_Section):
    fc_ghz: float = Field(3.5, gt=0, description="Carrier frequency [GHz].")
    bandwidth_mhz: float = Field(20.0, gt=0, description="Channel bandwidth [MHz].")
    n_rb: int | None = Field(None, ge=1, description="RBs; derived from bandwidth/SCS if omitted.")
    bs_tx_power_dbm: float = Field(46.0, description="Total BS (sector) transmit power [dBm].")
    ue_noise_figure_db: float = Field(9.0, ge=0, description="UE noise figure [dB].")
    n_tx: int = Field(1, ge=1, description="BS transmit antenna ports.")
    n_rx: int = Field(1, ge=1, description="UE receive antennas.")


class ChannelConfig(_Section):
    scenario: str | None = Field(
        None,
        description=(
            "TR 38.901 propagation scenario (uma, umi, rma, inh_office) exposed as SystemInfo.scenario; "
            "None = inferred from the deployment name (uma/umi/rma/inh_office/imt2020_*)."
        ),
    )
    los: ComponentSpec = _spec("always_los")
    pathloss: ComponentSpec = _spec("free_space")
    shadowing: ComponentSpec = _spec("none")
    fading: ComponentSpec = _spec("flat")


def is_mimo(mode: str, n_tx: int, n_rx: int, max_layers: int) -> bool:
    """Whether the engine runs the MIMO path (``phy.mimo.mode``: ``mimo``, ``siso`` or ``auto`` =
    ``max_layers > 1`` or more than one antenna). Lives here so that a SISO run never imports the
    MIMO physics (:mod:`vektorran.phy.mimo_path` re-exports it).

    PT-BR: Se o motor executa o caminho MIMO (``phy.mimo.mode``: ``mimo``, ``siso`` ou ``auto`` = ``max_layers > 1`` ou
    mais de uma antena). Fica aqui para que uma execução SISO nunca importe a física MIMO
    (:mod:`vektorran.phy.mimo_path` o reexporta).
    """
    if mode == "mimo":
        return True
    if mode == "siso":
        return False
    return max_layers > 1 or n_tx > 1 or n_rx > 1


class MimoConfig(_Section):
    """MIMO path of the engine (interfaces v1.2, ``docs/INTERFACES.md`` "Changes in v1.2").

    PT-BR: Caminho MIMO do motor (interfaces v1.2, ``docs/INTERFACES.md`` "Changes in v1.2").
    """

    mode: Literal["auto", "siso", "mimo"] = Field(
        "auto", description="auto: MIMO path when phy.max_layers > 1 or carrier.n_tx/n_rx > 1."
    )
    receiver: Literal["mmse", "zf", "mrc"] = Field("mmse", description="UE receiver (link_abstraction.md §3.2).")
    n1: int | None = Field(
        None, ge=1, description="Horizontal ports per polarization (None: TS 38.214 Tab. 5.2.2.2.1-2)."
    )
    n2: int | None = Field(None, ge=1, description="Vertical ports per polarization (None: Tab. 5.2.2.2.1-2).")
    o1: int | None = Field(None, ge=1, description="Horizontal DFT oversampling (None: 4).")
    o2: int | None = Field(None, ge=1, description="Vertical DFT oversampling (None: 4, or 1 if N2 = 1).")
    n_pol: Literal[1, 2] = Field(
        2,
        description=(
            "BS port polarizations: 2 = cross-polarized Type I layout (n_tx = 2·N1·N2); 1 = single-polarized "
            "N1 x N2 array (n_tx = N1·N2, n1/n2 required; no Type I codebook, use e.g. precoder dft_grid)."
        ),
    )
    mu_precoder: ComponentSpec = _spec("rzf")
    top_k_cells: int = Field(8, ge=1, description="Fallback: detailed MIMO links per UE when fading output is dense.")
    matrix_top_k: int | None = Field(
        None,
        ge=1,
        description=(
            "Links per UE with a full channel matrix (strongest + serving); the other detailed links of the "
            "fading output interfere as spatially white with their per-RB SISO gain. None = every detailed link."
        ),
    )
    tx_corr: float = Field(
        0.7, ge=0, lt=1, description="Fallback: exponential correlation of adjacent co-pol BS ports."
    )
    rx_corr: float = Field(0.3, ge=0, lt=1, description="Fallback: exponential correlation of adjacent UE antennas.")
    coherence_rb: int = Field(8, ge=1, description="Fallback: RB spacing of independent spatial signatures.")
    update_slots: int = Field(1, ge=1, description="Fallback: slots between AR(1) updates of the spatial signature.")


class PhyConfig(_Section):
    csi: ComponentSpec = _spec("ideal")
    link_abstraction: ComponentSpec = _spec("shannon")
    link_adaptation: ComponentSpec = _spec("shannon")
    harq: ComponentSpec = _spec("none")
    precoder: ComponentSpec | None = None
    csi_interference: Literal["previous_slot", "full_load"] = Field(
        "previous_slot", description="Interference seen by the CSI measurement of a slot."
    )
    max_layers: int = Field(1, ge=1, le=8, description="Maximum spatial layers per UE.")
    n_re_per_rb: int = Field(
        132, ge=1, le=168, description="N'_RE per PRB for PDSCH (TS 38.214 §5.1.3.2; 12*12-12 DMRS)."
    )
    mimo: MimoConfig = Field(default_factory=MimoConfig)


class MacConfig(_Section):
    scheduler: ComponentSpec = _spec("proportional_fair")
    tc_slots: float = Field(100.0, ge=1, description="EWMA time constant of avg_tput_bps (slots).")
    average_on: Literal["scheduled", "delivered"] = Field(
        "scheduled", description="EWMA input: TBS transmitted or payload delivered (schedulers.md §2.6)."
    )
    avg_init_bits_per_slot: float = Field(1.0, gt=0, description="Initial EWMA value (bits per slot).")


class RrmConfig(_Section):
    association: ComponentSpec = _spec("max_rx_power")
    handover: ComponentSpec | None = None
    cell_bias_db: float = Field(0.0, description="CRE bias added to the RSRP of every cell (dB).")
    harq_on_ho: Literal["drop", "lose", "keep"] = Field(
        "drop",
        description=(
            "HARQ processes of a UE whose serving cell changes: 'drop' (flushed, payload back to the queue, "
            "PDCP-like), 'lose' (flushed, payload lost), 'keep' (unchanged) — rrm.md §7."
        ),
    )


class UplinkConfig(_Section):
    """Uplink (PUSCH) section (interfaces v1.4, ``docs/specs/uplink.md``). Only read when
    ``link`` is ``ul`` or ``both`` (or a TDD ``duplex`` is wanted in a DL run). Component
    sections left at ``None`` reuse the downlink choice: with ``link: ul`` the *same* instance
    (``mac.scheduler``, ``traffic``, ``phy.harq``, ``phy.link_adaptation``,
    ``phy.link_abstraction``), with ``link: both`` a separate instance with the same spec.

    PT-BR: Seção do enlace de subida (UL, PUSCH; interfaces v1.4, ``docs/specs/uplink.md``). É lida apenas quando
    ``link`` é ``ul`` ou ``both`` (ou quando se quer um ``duplex`` TDD numa execução DL). Seções de componente deixadas
    em ``None`` reusam a escolha do enlace de descida (DL): com ``link: ul`` a *mesma* instância (``mac.scheduler``,
    ``traffic``, ``phy.harq``, ``phy.link_adaptation``, ``phy.link_abstraction``), com ``link: both`` uma instância
    separada com a mesma especificação.
    """

    duplex: ComponentSpec = _spec("fdd")
    power_control: ComponentSpec = _spec("fractional")
    bsr: ComponentSpec = _spec("periodic")
    csi: ComponentSpec = _spec("ideal", delay_slots=2, period_slots=1)
    link_adaptation: ComponentSpec | None = None
    link_abstraction: ComponentSpec | None = None
    harq: ComponentSpec | None = None
    scheduler: ComponentSpec | None = None
    traffic: ComponentSpec | None = None
    gnb_noise_figure_db: float = Field(5.0, ge=0, description="gNB receiver noise figure [dB] (ITU-R M.2412).")
    ue_antenna_gain_db: float = Field(0.0, description="UE antenna gain [dBi] (ITU-R M.2412: 0 dBi).")
    bandwidth_mhz: float | None = Field(
        None, gt=0, description="FDD UL carrier bandwidth with link: both (None = the DL carrier bandwidth)."
    )
    phr_aware: bool = Field(
        True,
        description="Cap the buffer seen by the UL scheduler at the bits of the PRBs a UE can fill at full PSD.",
    )
    mcs_backoff: bool = Field(
        True, description="Recompute the MCS of new UL TBs whose PSD is reduced by the P_CMAX cap."
    )

    @model_validator(mode="before")
    @classmethod
    def _default_names(cls, data: Any) -> Any:
        """A component section given only as ``{params: ...}`` (e.g. a dotted override) keeps the
        default component name.

        PT-BR: Uma seção de componente dada apenas como ``{params: ...}`` (p.ex. uma substituição pontuada) mantém o
        nome do componente padrão.
        """
        if isinstance(data, Mapping):
            data = dict(data)
            for key in ("duplex", "power_control", "bsr", "csi"):
                v = data.get(key)
                if isinstance(v, Mapping) and "name" not in v:
                    default = cls.model_fields[key].get_default(call_default_factory=True)
                    data[key] = {"name": default.name, "params": {**default.params, **dict(v.get("params") or {})}}
        return data


# ---------------------------------------------------------------- BEGIN RIS (v1.8, docs/specs/ris.md)
# PT: ---------------------------------------------------------- INÍCIO RIS (v1.8, docs/specs/ris.md)
class RisPanelConfig(_Section):
    """One reconfigurable intelligent surface (RIS) panel: N_h × N_v reflecting elements on a plane
    (``docs/specs/ris.md`` §2).

    PT-BR: Um painel de superfície inteligente reconfigurável (RIS): N_h × N_v elementos refletores num plano
    (``docs/specs/ris.md`` §2).
    """

    position_m: list[float] = Field(
        ..., min_length=3, max_length=3, description="Centre of the panel [x, y, z] (m, GCS)."
    )
    azimuth_deg: float = Field(0.0, description="GCS azimuth of the panel normal (deg, from +x, counter-clockwise).")
    tilt_deg: float = Field(0.0, ge=-90, le=90, description="Downward tilt of the normal (deg, 0 = horizontal).")
    n_h: int = Field(16, ge=1, le=512, description="Elements along the horizontal panel axis.")
    n_v: int = Field(16, ge=1, le=512, description="Elements along the vertical panel axis.")
    spacing_h_wl: float = Field(0.5, gt=0, le=2.0, description="Horizontal element spacing d_x (wavelengths).")
    spacing_v_wl: float = Field(0.5, gt=0, le=2.0, description="Vertical element spacing d_y (wavelengths).")
    cell: int | None = Field(
        None, ge=0, description="Controller cell (None = the cell with the strongest BS→RIS link)."
    )


class RisAutoPlacement(_Section):
    """One RIS panel per listed cell, placed relative to the cell boresight (``docs/specs/ris.md`` §2.2).

    PT-BR: Um painel RIS por célula listada, posicionado em relação à direção de apontamento da célula
    (``docs/specs/ris.md`` §2.2).
    """

    cells: list[int] | Literal["all"] = Field("all", description="Cells that get a panel ('all' = every cell).")
    distance_m: float = Field(150.0, gt=0, description="Horizontal BS→RIS distance (m).")
    angle_deg: float = Field(40.0, description="Panel direction seen from the BS, relative to the boresight (deg).")
    height_m: float = Field(10.0, gt=0, description="Height of the panel centre (m).")
    face_distance_m: float = Field(
        300.0,
        ge=0,
        description="The normal bisects the directions to the BS and to the boresight point at this distance (m).",
    )
    n_h: int = Field(16, ge=1, le=512, description="Elements along the horizontal panel axis.")
    n_v: int = Field(16, ge=1, le=512, description="Elements along the vertical panel axis.")
    spacing_h_wl: float = Field(0.5, gt=0, le=2.0, description="Horizontal element spacing (wavelengths).")
    spacing_v_wl: float = Field(0.5, gt=0, le=2.0, description="Vertical element spacing (wavelengths).")


class RisConfig(_Section):
    """RIS section (interfaces v1.8, ``docs/specs/ris.md``): panels, phase-control policy (kind
    ``ris_control``) and the cascaded-path model. ``None`` (default) = no RIS: the engine runs the
    unchanged (bit-exact) path.

    PT-BR: Seção RIS (interfaces v1.8, ``docs/specs/ris.md``): painéis, política de controle de fase (kind
    ``ris_control``) e o modelo do caminho em cascata. ``None`` (padrão) = sem RIS: o motor executa o caminho
    inalterado (idêntico bit a bit).
    """

    panels: list[RisPanelConfig] = Field(default_factory=list, description="Explicit panels.")
    auto: RisAutoPlacement | None = Field(None, description="Panels generated per cell (added after `panels`).")
    control: ComponentSpec = _spec("aligned")
    reflection_amplitude: float = Field(1.0, gt=0, le=1.0, description="Element reflection amplitude A (Γ = A e^{jθ}).")
    element_pattern_q: float = Field(1.0, ge=0, description="Element power pattern F(θ) = cos^q θ (front half-space).")
    element_gain_db: float | None = Field(
        None, description="Element gain G (dBi); None = 4π d_x d_y / λ² (physical-optics aperture)."
    )
    phase_bits: int | None = Field(None, ge=1, le=8, description="Phase quantization (bits); None = continuous.")
    hop_excess: Literal["none", "umi_los"] = Field(
        "none", description="Extra loss of each hop over free space: none, or TR 38.901 UMi-LOS minus FSPL."
    )
    indoor_loss_db: float | None = Field(
        None, ge=0, description="Penetration loss of the RIS→UE hop for indoor UEs (dB); None = no RIS path indoors."
    )
    small_scale: Literal["rician", "shared"] = Field(
        "rician", description="RIS path small scale: Rician with K (rician_k_db), or the direct link's fading."
    )
    rician_k_db: float | None = Field(None, description="Rician K of the RIS path (dB); None = K→∞ (deterministic).")

    @model_validator(mode="after")
    def _some_panel(self) -> RisConfig:
        if not self.panels and self.auto is None:
            raise ValueError("ris: give at least one panel (ris.panels) or ris.auto")
        return self


# ---------------------------------------------------------------- END RIS
# PT: ---------------------------------------------------------- FIM RIS


# ---------------------------------------------------------------- BEGIN BEAM MANAGEMENT (docs/specs/beam_management.md)
# PT: ---------------------------------------------------------- INÍCIO GESTÃO DE FEIXES (docs/specs/beam_management.md)
#: Maximum number of candidate SS/PBCH blocks in a half frame above 6 GHz (TS 38.213 V17 §4.1: L_max = 64).
# PT: Número máximo de blocos SS/PBCH candidatos num meio quadro acima de 6 GHz (TS 38.213 V17 §4.1: L_max = 64).
SSB_L_MAX_FR2 = 64
#: beamFailureRecoveryTimer values (TS 38.331 BeamFailureRecoveryConfig, ms).
# PT: Valores do beamFailureRecoveryTimer (TS 38.331 BeamFailureRecoveryConfig, ms).
BFR_TIMER_MS = (10.0, 20.0, 40.0, 60.0, 80.0, 100.0, 150.0, 200.0)


class BeamCodebookConfig(_Section):
    """Grid of fixed analog beams of every BS panel, in the panel LCS (``beam_management.md`` §2.1).

    PT-BR: Grade de feixes analógicos fixos de todo painel de BS, no LCS do painel (``beam_management.md`` §2.1).
    """

    n_az: int = Field(8, ge=1, le=64, description="Beams along the LCS azimuth.")
    n_zen: int = Field(4, ge=1, le=64, description="Beams along the LCS zenith.")
    az_min_deg: float = Field(-60.0, ge=-180, le=180, description="First LCS azimuth of the grid (deg).")
    az_max_deg: float = Field(60.0, ge=-180, le=180, description="Last LCS azimuth of the grid (deg).")
    zen_min_deg: float = Field(95.0, ge=0, le=180, description="First LCS zenith of the grid (deg, 90 = horizon).")
    zen_max_deg: float = Field(125.0, ge=0, le=180, description="Last LCS zenith of the grid (deg).")

    @model_validator(mode="after")
    def _ranges(self) -> BeamCodebookConfig:
        if self.az_max_deg < self.az_min_deg or self.zen_max_deg < self.zen_min_deg:
            raise ValueError("beam_management.codebook: max angle below min angle")
        return self

    @property
    def n_beams(self) -> int:
        return self.n_az * self.n_zen


class UeBeamConfig(_Section):
    """Optional UE-side analog beams: a uniform panel of isotropic elements with a beam grid (``§2.2``).

    PT-BR: Feixes analógicos opcionais do lado do UE: um painel uniforme de elementos isotrópicos com uma grade de
    feixes (``§2.2``).
    """

    m: int = Field(1, ge=1, le=16, description="Element rows of the UE panel.")
    n: int = Field(4, ge=1, le=16, description="Element columns of the UE panel.")
    d_h: float = Field(0.5, gt=0, le=4, description="Horizontal element spacing (wavelengths).")
    d_v: float = Field(0.5, gt=0, le=4, description="Vertical element spacing (wavelengths).")
    n_az: int = Field(4, ge=1, le=64, description="UE beams along the LCS azimuth.")
    n_zen: int = Field(1, ge=1, le=64, description="UE beams along the LCS zenith.")
    az_min_deg: float = Field(-60.0, ge=-180, le=180, description="First LCS azimuth of the UE grid (deg).")
    az_max_deg: float = Field(60.0, ge=-180, le=180, description="Last LCS azimuth of the UE grid (deg).")
    zen_min_deg: float = Field(90.0, ge=0, le=180, description="First LCS zenith of the UE grid (deg).")
    zen_max_deg: float = Field(90.0, ge=0, le=180, description="Last LCS zenith of the UE grid (deg).")
    element: Literal["isotropic", "tr38901"] = Field(
        "isotropic",
        description=(
            "UE element pattern: isotropic (a planar array then has a mirror back lobe) or the TR 38.901 "
            "Tab. 7.3-1 pattern (30 dB front-to-back)."
        ),
    )
    orientation: Literal["random", "fixed", "motion"] = Field(
        "random",
        description=(
            "UE bearing: uniform in [0, 360) (TR 38.901 Tab. 7.8-1), 0 deg for every UE, or the direction of "
            "motion (updated at every large-scale refresh; random while static)."
        ),
    )


class BeamReportConfig(_Section):
    """L1-RSRP beam reporting (TS 38.214 §5.2.1.4, ``beam_management.md`` §3.2).

    PT-BR: Relatório de feixe por L1-RSRP (TS 38.214 §5.2.1.4, ``beam_management.md`` §3.2).
    """

    period_slots: int = Field(40, ge=1, description="Periodic report periodicity (slots).")
    delay_slots: int = Field(4, ge=0, description="Measurement-to-use delay at the gNB (slots).")
    n_reported: int = Field(1, ge=1, le=4, description="nrofReportedRS: best beams per report (1..4).")
    quantize: bool = Field(True, description="7-bit absolute + 4-bit differential L1-RSRP (TS 38.214 §5.2.1.4.3).")
    meas_error_db: float = Field(0.0, ge=0, description="Std of a Gaussian L1-RSRP measurement error (dB).")


class BeamFailureConfig(_Section):
    """Beam failure detection and recovery (TS 38.213 §6, TS 38.321 §5.17, ``beam_management.md`` §5).

    PT-BR: Detecção e recuperação de falha de feixe (TS 38.213 §6, TS 38.321 §5.17, ``beam_management.md`` §5).
    """

    enabled: bool = Field(True, description="Run beam failure detection / recovery.")
    rs_period_ms: float | None = Field(
        None, gt=0, description="Period of the BFD reference signal (None = the SSB periodicity)."
    )
    q_out_db: float = Field(
        -8.0, description="Q_out,LR as a wideband SINR of the serving beam (dB; ~10 % hypothetical PDCCH BLER)."
    )
    max_count: int = Field(3, ge=1, le=10, description="beamFailureInstanceMaxCount (TS 38.331: n1..n10).")
    detection_timer: int = Field(
        4, ge=1, le=10, description="beamFailureDetectionTimer in BFD indication periods (TS 38.331: pbfd1..pbfd10)."
    )
    candidate_rsrp_dbm: float = Field(
        -110.0, description="rsrp-ThresholdSSB: minimum L1-RSRP of a candidate beam (dBm)."
    )
    recovery_delay_ms: float = Field(
        10.0, ge=0, description="Candidate beam → recovered link (RACH + gNB response) delay (ms)."
    )
    recovery_timer_ms: float = Field(
        100.0,
        description=(
            "beamFailureRecoveryTimer (TS 38.331: 10, 20, 40, 60, 80, 100, 150, 200 ms): at expiry without a "
            "candidate the UE declares radio link failure and re-establishes on the best SSB."
        ),
    )

    @model_validator(mode="after")
    def _timer(self) -> BeamFailureConfig:
        if self.recovery_timer_ms not in BFR_TIMER_MS:
            raise ValueError(
                "beam_management.failure.recovery_timer_ms must be one of 10, 20, 40, 60, 80, 100, 150, 200 "
                "(TS 38.331 beamFailureRecoveryTimer)"
            )
        return self


class BeamBlockageConfig(_Section):
    """Simplified dynamic blockage: a two-state Markov chain per BS–UE link (``beam_management.md`` §4).

    PT-BR: Bloqueio dinâmico simplificado: uma cadeia de Markov de dois estados por enlace BS–UE
    (``beam_management.md`` §4).
    """

    mean_blocked_ms: float = Field(200.0, gt=0, description="Mean duration of a blockage event (ms).")
    mean_unblocked_ms: float = Field(2000.0, gt=0, description="Mean time between blockage events (ms).")
    loss_db: float = Field(20.0, ge=0, description="Attenuation of a blocked link (dB).")
    links: Literal["all", "los"] = Field("los", description="Links that can be blocked: all, or only LOS links.")


class BeamManagementConfig(_Section):
    """Analog beamforming and beam management (FR2, ``docs/specs/beam_management.md``). ``None`` (default) =
    no beam management: the engine runs the unchanged (bit-exact) path.

    PT-BR: Conformação de feixe analógica e gerenciamento de feixes (FR2, ``docs/specs/beam_management.md``). ``None``
    (padrão) = sem gerenciamento de feixes: o motor executa o caminho inalterado (idêntico bit a bit).
    """

    codebook: BeamCodebookConfig = Field(default_factory=BeamCodebookConfig)
    ue_beams: UeBeamConfig | None = Field(None, description="UE-side beams (None = isotropic UE antenna).")
    n_rf_chains: int = Field(1, ge=1, le=8, description="Simultaneous beams per cell and slot (RF chains).")
    scheduler: ComponentSpec = _spec("round_robin")
    ssb_period_ms: float = Field(
        20.0, description="SSB burst periodicity (TS 38.331 ssb-periodicityServingCell: 5, 10, 20, 40, 80, 160 ms)."
    )
    ssb_scs_khz: Literal[15, 30, 120, 240] | None = Field(
        None,
        description=(
            "SSB subcarrier spacing (TS 38.213 §4.1: 15/30 kHz in FR1, 120/240 kHz in FR2; None = 30 / 120). "
            "Checked against the carrier; the SSB burst itself is instantaneous."
        ),
    )
    p2_period_slots: int | None = Field(
        None, ge=1, description="CSI-RS beam refinement (P2/P3) around the serving beam every n slots (None = off)."
    )
    p3: bool = Field(
        True, description="UE receive-beam refinement (P3) at the P2/P3 occasions (P1 always selects the UE beam)."
    )
    report: BeamReportConfig = Field(default_factory=BeamReportConfig)
    failure: BeamFailureConfig = Field(default_factory=BeamFailureConfig)
    blockage: BeamBlockageConfig | None = Field(None, description="Dynamic blockage (None = off).")
    enforce_ssb_l_max: bool = Field(
        True,
        description=(
            "Limit the codebook to the L_max SSBs of the carrier (TS 38.213 §4.1: 4 / 8 in FR1). False = an "
            "idealized beam search over a larger grid (up to 64 beams) at any frequency, e.g. to compare with "
            "simulators that scan a beam grid without SSB constraints."
        ),
    )

    @model_validator(mode="after")
    def _check(self) -> BeamManagementConfig:
        if self.ssb_period_ms not in (5.0, 10.0, 20.0, 40.0, 80.0, 160.0):
            raise ValueError("beam_management.ssb_period_ms must be one of 5, 10, 20, 40, 80, 160 (TS 38.331)")
        if self.codebook.n_beams > SSB_L_MAX_FR2:
            raise ValueError(
                f"beam_management.codebook: {self.codebook.n_beams} beams > L_max = {SSB_L_MAX_FR2} SSBs "
                "(TS 38.213 §4.1)"
            )
        if self.n_rf_chains > self.codebook.n_beams:
            raise ValueError("beam_management.n_rf_chains exceeds the number of beams")
        return self


# ---------------------------------------------------------------- END BEAM MANAGEMENT
# PT: ---------------------------------------------------------- FIM GESTÃO DE FEIXES
# ---------------------------------------------------------------- BEGIN SLICING (docs/specs/slicing.md)
# PT: ---------------------------------------------------------- INÍCIO FATIAMENTO (docs/specs/slicing.md)
#: Standardized SST values (TS 23.501 §5.15.2.2, Table 5.15.2.2-1) of the slice types; ``mMTC`` is an alias of
#: ``MIoT`` (SST 3); ``HMTC`` (SST 5) is the Rel-17 value (to be confirmed).
# PT: Valores de SST padronizados (TS 23.501 §5.15.2.2, Tabela 5.15.2.2-1) dos tipos de fatia; ``mMTC`` é apelido
# PT: de ``MIoT`` (SST 3); ``HMTC`` (SST 5) é o valor da Rel-17 (a confirmar).
SLICE_SST: dict[str, int] = {"eMBB": 1, "URLLC": 2, "MIoT": 3, "mMTC": 3, "V2X": 4, "HMTC": 5}

#: Allowed slice names (they become KPI keys ``slice_<name>_...``).
# PT: Nomes de fatia permitidos (se tornam chaves de KPI ``slice_<nome>_...``).
SLICE_NAME_PATTERN = r"^[A-Za-z0-9_-]+$"


class SliceConfig(_Section):
    """One RAN slice (``docs/specs/slicing.md`` §2): identity (S-NSSAI-like), UE mapping, per-slice
    scheduler, RRM policy ratios (TS 28.541 ``RRMPolicyRatio``, as fractions) and SLA targets.

    UE mapping, highest precedence first: ``ues`` (global UE indices), ``groups`` (traffic groups of a
    ``mix`` traffic model, by name or index), ``five_qi``; UEs matched by no slice go to ``slicing.default_slice``
    (default: the first slice without a mapping, else the first slice). A key given as an empty list
    (``ues: []``) is an explicit mapping that matches no UE (an empty slice), not "no mapping".

    PT-BR: Uma fatia da RAN (``docs/specs/slicing.md`` §2): identidade (tipo S-NSSAI), mapeamento de UEs,
    escalonador por fatia, razões da política de RRM (``RRMPolicyRatio`` da TS 28.541, como frações) e metas de
    SLA.

    Mapeamento de UEs, maior precedência primeiro: ``ues`` (índices globais de UE), ``groups`` (grupos de tráfego
    de um modelo de tráfego ``mix``, por nome ou índice), ``five_qi``; UEs sem fatia vão para ``slicing.default_slice``
    (padrão: a primeira fatia sem mapeamento, senão a primeira). Uma chave dada como lista vazia (``ues: []``) é um
    mapeamento explícito que não corresponde a nenhum UE (uma fatia vazia), não "sem mapeamento".
    """

    name: str = Field(..., min_length=1, pattern=SLICE_NAME_PATTERN, description="Slice name (unique, [A-Za-z0-9_-]).")
    type: Literal["eMBB", "URLLC", "MIoT", "mMTC", "V2X", "HMTC", "custom"] = Field(
        "eMBB", description="Slice/service type (TS 23.501 §5.15.2.2; mMTC = MIoT)."
    )
    sst: int | None = Field(
        None, ge=0, le=255, description="SST of the S-NSSAI (None = standardized value of type; required for custom)."
    )
    sd: str | None = Field(
        None,
        pattern=r"^[0-9A-Fa-f]{6}$",
        description="Slice differentiator (24 bits, hex; None = assigned when two slices share an SST).",
    )
    ues: list[int] | None = Field(None, description="Global UE indices of the slice ([] = no UE).")
    groups: list[str | int] | None = Field(None, description="Traffic groups (name or index) of the slice.")
    five_qi: list[int] | None = Field(None, description="5QIs mapped to the slice.")
    scheduler: ComponentSpec | None = Field(None, description="Intra-slice scheduler (None = mac.scheduler).")
    share: float | None = Field(
        None, ge=0, le=1, description="Fixed PRB share (allocators static/external; None = equal split of the rest)."
    )
    min_ratio: float = Field(0.0, ge=0, le=1, description="rRMPolicyMinRatio (prioritized + dedicated) as a fraction.")
    max_ratio: float = Field(1.0, ge=0, le=1, description="rRMPolicyMaxRatio as a fraction.")
    dedicated_ratio: float = Field(0.0, ge=0, le=1, description="rRMPolicyDedicatedRatio as a fraction.")
    priority: int = Field(0, description="Higher first when unused PRBs are shared and under overload.")
    weight: float = Field(1.0, gt=0, description="Weight of the slice when PRBs are shared (equal priority, reward).")
    thpt_per_ue_bps: float | None = Field(
        None, ge=0, description="SLA: guaranteed DL throughput per active UE.", json_schema_extra={"unit": "bit/s"}
    )
    thpt_per_slice_bps: float | None = Field(
        None,
        ge=0,
        description="SLA: guaranteed DL throughput of the slice per cell.",
        json_schema_extra={"unit": "bit/s"},
    )
    max_delay_ms: float | None = Field(
        None, gt=0, description="SLA: RAN delay budget (HOL delay).", json_schema_extra={"unit": "ms"}
    )

    @model_validator(mode="after")
    def _ratios(self) -> SliceConfig:
        if not self.dedicated_ratio <= self.min_ratio <= self.max_ratio:
            raise ValueError(
                f"slice {self.name!r}: need dedicated_ratio <= min_ratio <= max_ratio "
                f"(TS 28.541 RRMPolicyRatio), got {self.dedicated_ratio}, {self.min_ratio}, {self.max_ratio}"
            )
        if self.share is not None and not self.min_ratio - 1e-9 <= self.share <= self.max_ratio + 1e-9:
            raise ValueError(
                f"slice {self.name!r}: share {self.share} outside [min_ratio, max_ratio] = "
                f"[{self.min_ratio}, {self.max_ratio}]"
            )
        std = SLICE_SST.get(self.type)
        if self.sst is None:
            if std is None:
                raise ValueError(f"slice {self.name!r}: type custom needs an explicit sst (0-255)")
            self.sst = std
        elif std is not None and self.sst != std:
            raise ValueError(
                f"slice {self.name!r}: sst {self.sst} does not match type {self.type} (SST {std}, TS 23.501 "
                "Table 5.15.2.2-1); use type: custom for another SST"
            )
        if self.ues is not None and any(u < 0 for u in self.ues):
            raise ValueError(f"slice {self.name!r}: UE indices must be >= 0")
        if self.ues is not None and len(set(self.ues)) != len(self.ues):
            raise ValueError(f"slice {self.name!r}: repeated UE indices in ues")
        if self.five_qi is not None and any(not 0 <= q <= 255 for q in self.five_qi):
            raise ValueError(f"slice {self.name!r}: 5QI values must be in 0-255 (TS 23.501 §5.7.2.1)")
        if self.groups is not None and any(isinstance(g, int) and g < 0 for g in self.groups):
            raise ValueError(f"slice {self.name!r}: group indices must be >= 0")
        return self

    def has_mapping(self) -> bool:
        """True if the slice lists UEs, groups or 5QIs (an empty list counts: an explicitly empty slice).

        PT-BR: True se a fatia lista UEs, grupos ou 5QIs (uma lista vazia conta: uma fatia explicitamente vazia).
        """
        return any(x is not None for x in (self.ues, self.groups, self.five_qi))


class SlicingConfig(_Section):
    """RAN slicing section (``docs/specs/slicing.md``): the slices, the inter-slice PRB allocator (kind
    ``slice_allocator``) and its decision period. ``None`` (default) = no slicing: the configured scheduler
    runs unchanged (bit-exact). When set, the engine wraps the scheduler into ``scheduler/sliced``: one
    instance of the intra-slice scheduler per slice inside the PRB budget of the slice.

    Checks: unique names, a known ``default_slice``, ``Σ min_ratio``, ``Σ dedicated_ratio`` and ``Σ share`` ≤ 1,
    no UE index in two slices, unique S-NSSAIs (slices that share an SST without an ``sd`` get ``sd`` = their
    position, ``"000001"``, ``"000002"``, ...), and the ``initial`` shares of ``slice_allocator/external``
    (one finite value ≥ 0 per slice).

    PT-BR: Seção de fatiamento da RAN (``docs/specs/slicing.md``): as fatias, o alocador de PRBs entre fatias
    (kind ``slice_allocator``) e o seu período de decisão. ``None`` (padrão) = sem fatiamento: o escalonador
    configurado é executado inalterado (idêntico bit a bit). Quando definida, o motor envolve o escalonador em
    ``scheduler/sliced``: uma instância do escalonador intra-fatia por fatia dentro do orçamento de PRBs da fatia.

    Verificações: nomes únicos, ``default_slice`` conhecida, ``Σ min_ratio``, ``Σ dedicated_ratio`` e ``Σ share`` ≤ 1,
    nenhum índice de UE em duas fatias, S-NSSAIs únicos (fatias que compartilham um SST sem ``sd`` recebem ``sd`` = a
    sua posição, ``"000001"``, ``"000002"``, ...) e as frações ``initial`` do ``slice_allocator/external`` (um valor
    finito ≥ 0 por fatia).
    """

    slices: list[SliceConfig] = Field(..., min_length=1, description="The slices (order = PRB order of the regions).")
    allocator: ComponentSpec = _spec("static")
    period_slots: int = Field(1, ge=1, description="Slots between two allocator decisions.")
    default_slice: str | None = Field(
        None, description="Slice of the unmapped UEs (None = the first slice without a mapping, else the first)."
    )

    @model_validator(mode="after")
    def _check(self) -> SlicingConfig:
        names = [s.name for s in self.slices]
        if len(set(names)) != len(names):
            raise ValueError(f"slicing: slice names must be unique, got {names}")
        if self.default_slice is not None and self.default_slice not in names:
            raise ValueError(f"slicing.default_slice {self.default_slice!r} is not a slice ({names})")
        for key in ("min_ratio", "dedicated_ratio", "share"):
            tot = sum(float(getattr(s, key) or 0.0) for s in self.slices)
            if tot > 1.0 + 1e-9:
                raise ValueError(f"slicing: the {key} of the slices sum to {tot:g} > 1 (TS 28.541 RRMPolicyRatio)")
        owner: dict[int, str] = {}
        for s in self.slices:
            for u in s.ues or ():
                if u in owner:
                    raise ValueError(f"slicing: UE {u} is listed in slices {owner[u]!r} and {s.name!r}")
                owner[u] = s.name
        by_sst: dict[int, int] = {}
        for s in self.slices:
            by_sst[int(s.sst or 0)] = by_sst.get(int(s.sst or 0), 0) + 1
        for i, s in enumerate(self.slices):
            if s.sd is None and by_sst[int(s.sst or 0)] > 1:
                s.sd = f"{i + 1:06X}"
        ids = [(int(s.sst or 0), (s.sd or "").upper()) for s in self.slices]
        dup = sorted({f"{a}-{b}" if b else str(a) for a, b in ids if ids.count((a, b)) > 1})
        if dup:
            raise ValueError(f"slicing: duplicate S-NSSAI {dup} (TS 23.501 §5.15.2.1); give the slices distinct sd")
        if self.allocator.name == "external":
            init = self.allocator.params.get("initial")
            if init is not None:
                if len(init) != len(self.slices):
                    raise ValueError(
                        f"slicing.allocator external: initial needs {len(self.slices)} shares, got {len(init)}"
                    )
                if any(not math.isfinite(float(x)) or float(x) < 0 for x in init):
                    raise ValueError("slicing.allocator external: initial shares must be finite and >= 0")
        return self


# ---------------------------------------------------------------- END SLICING
# PT: ---------------------------------------------------------- FIM FATIAMENTO


# ---------------------------------------------------------------- BEGIN O-RAN (docs/specs/oran.md)
# PT: ---------------------------------------------------------- INÍCIO O-RAN (docs/specs/oran.md)
class OranConfig(_Section):
    """O-RAN-style near-RT RIC section (``docs/specs/oran.md``): the xApps (kind ``xapp``) run by the in-process
    RIC, the control delay, the policy for invalid controls, the E2 node scope (one node for the RAN or one per
    gNB), the policy for conflicting controls (with a claim lifetime) and the size of the conflict log. ``None``
    (default) = no RIC: the engine runs unchanged and ``vektorran.oran`` is not imported.

    PT-BR: Seção do RIC near-RT no estilo O-RAN (``docs/specs/oran.md``): os xApps (kind ``xapp``) executados pelo
    RIC interno ao processo, o atraso de controle, a política para controles inválidos, o escopo dos nós E2 (um nó
    para a RAN ou um por gNB), a política para controles conflitantes (com um tempo de vida das reivindicações) e o
    tamanho do log de conflitos. ``None`` (padrão) = sem RIC: o motor executa sem alterações e ``vektorran.oran``
    não é importado.
    """

    enabled: bool = Field(True, description="Run the RIC (false keeps the section but switches it off).")
    xapps: list[ComponentSpec] = Field(default_factory=list, description="xApps run by the RIC (kind xapp).")
    control_delay_slots: int = Field(
        0, ge=0, description="Slots between the end of a report window and the first slot a control acts on, minus 1."
    )
    near_rt_bounds: bool = Field(True, description="Require control periods within the near-RT range 10 ms to 1 s.")
    on_invalid: Literal["raise", "drop"] = Field(
        "raise",
        description=(
            "Control invalid at submission: raise ControlError, or drop it and log it in ric.rejected "
            "(a failure when it is applied is always dropped and logged)."
        ),
    )
    node_scope: Literal["ran", "per_gnb"] = Field(
        "ran",
        description=(
            "E2 nodes: one for the whole RAN (default), or one per gNB (site), with reports and controls "
            "limited to the cells of the nodes an xApp subscribes to (xApp parameter nodes)."
        ),
    )
    conflict: Literal["last_wins", "reject", "priority"] = Field(
        "last_wins",
        description=(
            "Two xApps controlling the same target: the later control wins (default), it is rejected, or the "
            "xApp with the higher priority parameter wins (ties are rejected). Every conflict is logged in "
            "ric.conflicts."
        ),
    )
    claim_ttl_slots: int | None = Field(
        None,
        ge=1,
        description=(
            "A claimed target lapses when its xApp has not re-asserted it for more than this many slots "
            "(default: that xApp's shortest report period)."
        ),
    )
    max_log: int = Field(
        10_000, ge=0, description="Conflict and UE-release records kept in the RIC log (the counters stay exact)."
    )


# ---------------------------------------------------------------- END O-RAN
# PT: ---------------------------------------------------------- FIM O-RAN


# ------------------------------------------------- BEGIN CA (docs/specs/carrier_aggregation.md)
# PT: -------------------------------------------- INÍCIO CA (docs/specs/carrier_aggregation.md)
#: Per-CC component choices that default to the PCell's (``phy.*``, ``mac.scheduler``, ``channel.fading``).
# PT: Escolhas de componente por CC cujo padrão é a da PCell (``phy.*``, ``mac.scheduler``, ``channel.fading``).
CC_COMPONENT_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("fading", "channel.fading", "fading"),
    ("csi", "phy.csi", "csi"),
    ("link_abstraction", "phy.link_abstraction", "link_abstraction"),
    ("link_adaptation", "phy.link_adaptation", "link_adaptation"),
    ("harq", "phy.harq", "harq"),
    ("scheduler", "mac.scheduler", "scheduler"),
)


class ComponentCarrierConfig(_Section):
    """One secondary component carrier (SCell) of the ``carriers:`` section
    (``docs/specs/carrier_aggregation.md`` §3). It is co-located with the PCell (same sites, sectors and
    antennas, TS 36.300 Annex J scenarios 1/2); pathloss uses ``fc_ghz``. Component sections left at
    ``None`` take the PCell's choice (a *new* instance with the same spec).

    PT-BR: Uma portadora componente secundária (SCell) da seção ``carriers:``
    (``docs/specs/carrier_aggregation.md`` §3). Ela é co-localizada com a PCell (mesmos sítios, setores e antenas,
    cenários 1/2 do Anexo J da TS 36.300); a perda de percurso usa ``fc_ghz``. Seções de componente deixadas em
    ``None`` usam a escolha da PCell (uma instância *nova* com a mesma especificação).
    """

    name: str | None = Field(None, description="Label of the CC (default: scell<k>).")
    fc_ghz: float = Field(..., gt=0, description="Carrier frequency of the CC [GHz].")
    bandwidth_mhz: float = Field(20.0, gt=0, description="Channel bandwidth of the CC [MHz].")
    n_rb: int | None = Field(None, ge=1, description="RBs; derived from bandwidth/SCS (TS 38.101-1/-2) if omitted.")
    numerology: int | None = Field(
        None, ge=0, le=6, description="Numerology of the CC; must equal simulation.numerology (None = the same)."
    )
    bs_tx_power_dbm: float | None = Field(
        None,
        ge=-30.0,
        le=80.0,
        description="Total BS power on this CC [dBm] (power_split: per_cc only); None = carrier's.",
    )
    ue_noise_figure_db: float | None = Field(
        None, ge=0, description="UE noise figure on this CC [dB]; None = carrier's."
    )
    fading: ComponentSpec | None = None
    csi: ComponentSpec | None = None
    link_abstraction: ComponentSpec | None = None
    link_adaptation: ComponentSpec | None = None
    harq: ComponentSpec | None = None
    scheduler: ComponentSpec | None = None


class CarrierAggregationConfig(_Section):
    """Carrier aggregation section (``docs/specs/carrier_aggregation.md``). The base ``carrier:`` /
    ``phy:`` / ``mac:`` sections are the PCell (CC 0); ``secondary`` lists the SCells. ``None`` (default)
    = single carrier: the engine runs the unchanged (bit-exact) path.

    PT-BR: Seção de agregação de portadoras (``docs/specs/carrier_aggregation.md``). As seções base ``carrier:`` /
    ``phy:`` / ``mac:`` são a PCell (CC 0); ``secondary`` lista as SCells. ``None`` (padrão) = portadora única: o
    motor executa o caminho inalterado (idêntico bit a bit).
    """

    secondary: list[ComponentCarrierConfig] = Field(
        ..., min_length=1, max_length=15, description="SCells (CC 1..K-1); at most 16 serving cells in all."
    )
    policy: Literal["independent", "cross_cc_pf"] = Field(
        "independent",
        description=(
            "Cross-CC scheduling: independent (per-CC EWMA in ctx.avg_tput_bps) or cross_cc_pf (every CC sees the "
            "EWMA of the throughput aggregated over all CCs; Wang et al., IEEE TWC 2010)."
        ),
    )
    max_ccs_per_ue: int | None = Field(
        None, ge=1, le=16, description="UE capability: serving cells per CA-capable UE (None = every CC)."
    )
    capable_fraction: float = Field(
        1.0, ge=0.0, le=1.0, description="Fraction of CA-capable UEs; the others use the PCell only."
    )
    power_split: Literal["per_cc", "shared"] = Field(
        "per_cc",
        description=(
            "BS power over the CCs: per_cc (every CC has the full carrier power or its own bs_tx_power_dbm, "
            "separate power amplifiers) or shared (one budget: P_k = P_cell·BW_k/ΣBW, PCell included)."
        ),
    )


# ---------------------------------------------------------------- END CA
# PT: ---------------------------------------------------------- FIM CA


DEFAULT_UE_FIELDS = ["served_bits", "n_rb", "sinr_eff_db", "wideband_sinr_db", "serving_cell"]
DEFAULT_CELL_FIELDS = ["rb_used", "served_bits"]


class ResultsConfig(_Section):
    record: bool = Field(True, description="Record per-slot arrays into an xarray Dataset.")
    every: int = Field(1, ge=1, description="Record one slot out of `every`.")
    ue_fields: list[str] = Field(default_factory=lambda: list(DEFAULT_UE_FIELDS))
    cell_fields: list[str] = Field(default_factory=lambda: list(DEFAULT_CELL_FIELDS))


#: (dotted path, kind) of every component choice in a scenario.
# PT: (caminho pontuado, kind) de toda escolha de componente num cenário.
COMPONENT_FIELDS: tuple[tuple[str, str], ...] = (
    ("deployment", "deployment"),
    ("mobility", "mobility"),
    ("channel.los", "los"),
    ("channel.pathloss", "pathloss"),
    ("channel.shadowing", "shadowing"),
    ("channel.fading", "fading"),
    ("antenna", "antenna"),
    ("phy.csi", "csi"),
    ("phy.link_abstraction", "link_abstraction"),
    ("phy.link_adaptation", "link_adaptation"),
    ("phy.harq", "harq"),
    ("phy.precoder", "precoder"),
    ("phy.mimo.mu_precoder", "precoder"),
    ("mac.scheduler", "scheduler"),
    ("traffic", "traffic"),
    ("rrm.association", "association"),
    ("rrm.handover", "handover"),
    # v1.4 uplink (only when ScenarioConfig.uplink is set)
    # PT: v1.4 UL (apenas quando ScenarioConfig.uplink está definido)
    ("uplink.duplex", "duplex"),
    ("uplink.power_control", "ul_power_control"),
    ("uplink.bsr", "bsr"),
    ("uplink.csi", "csi"),
    ("uplink.link_adaptation", "link_adaptation"),
    ("uplink.link_abstraction", "link_abstraction"),
    ("uplink.harq", "harq"),
    ("uplink.scheduler", "scheduler"),
    ("uplink.traffic", "traffic"),
    # v1.8 RIS (only when ScenarioConfig.ris is set) / PT: v1.8 RIS (só quando ScenarioConfig.ris está definido)
    ("ris.control", "ris_control"),
    # beam management (only when ScenarioConfig.beam_management is set)
    # PT: gerenciamento de feixes (apenas quando ScenarioConfig.beam_management está definido)
    ("beam_management.scheduler", "beam_scheduler"),
    # RAN slicing (only when ScenarioConfig.slicing is set)
    # PT: fatiamento da RAN (apenas quando ScenarioConfig.slicing está definido)
    ("slicing.allocator", "slice_allocator"),
)


class ScenarioConfig(_Section):
    """Root of a scenario (see module docstring).

    PT-BR: Raiz de um cenário (ver a docstring do módulo).
    """

    name: str = "unnamed"
    description: str = ""
    description_pt: str = Field("", description="Brazilian Portuguese version of ``description`` (shown by the GUI).")
    extends: str | list[str] | None = None
    lineage: list[str] = Field(default_factory=list, description="Inheritance chain, base first.")
    plugins: list[str] = Field(
        default_factory=list,
        description=(
            "Modules/.py files with extra components. Validation never imports them: load_scenario does, "
            "according to its allow_plugins policy (docs/mcp.md, section 'Plugins in scenario files')."
        ),
    )
    simulation: SimulationConfig = Field(default_factory=SimulationConfig)
    carrier: CarrierConfig = Field(default_factory=CarrierConfig)
    deployment: ComponentSpec = _spec("hex_simple")
    mobility: ComponentSpec = _spec("static")
    channel: ChannelConfig = Field(default_factory=ChannelConfig)
    antenna: ComponentSpec = _spec("omni")
    phy: PhyConfig = Field(default_factory=PhyConfig)
    mac: MacConfig = Field(default_factory=MacConfig)
    traffic: ComponentSpec = _spec("full_buffer")
    rrm: RrmConfig = Field(default_factory=RrmConfig)
    metrics: list[ComponentSpec] = Field(
        default_factory=lambda: [ComponentSpec(name=n) for n in ("throughput", "sinr", "jain")]
    )
    results: ResultsConfig = Field(default_factory=ResultsConfig)
    link: Literal["dl", "ul", "both"] = Field(
        "dl", description="v1.4: simulated link(s): dl (PDSCH, default), ul (PUSCH) or both (docs/specs/uplink.md)."
    )
    uplink: UplinkConfig | None = Field(
        None, description="v1.4: uplink section; filled with defaults when link is ul or both."
    )
    # BEGIN RIS (v1.8) / PT: INÍCIO RIS (v1.8)
    ris: RisConfig | None = Field(None, description="v1.8: reconfigurable intelligent surfaces (docs/specs/ris.md).")
    # END RIS / PT: FIM RIS
    # BEGIN BEAM MANAGEMENT / PT: INÍCIO GESTÃO DE FEIXES
    # omitted from every dump while unset, so configs without the section serialize as before
    # PT: omitida de todo dump enquanto não definida, para que configs sem a seção serializem como antes
    beam_management: BeamManagementConfig | None = Field(
        None,
        description="Analog beamforming and beam management, FR2 (docs/specs/beam_management.md).",
        exclude_if=lambda v: v is None,
    )
    # END BEAM MANAGEMENT / PT: FIM GESTÃO DE FEIXES
    # BEGIN SLICING / PT: INÍCIO FATIAMENTO
    slicing: SlicingConfig | None = Field(None, description="RAN slicing (docs/specs/slicing.md).")
    # END SLICING / PT: FIM FATIAMENTO
    # BEGIN CA / PT: INÍCIO CA
    carriers: CarrierAggregationConfig | None = Field(
        None, description="Carrier aggregation: secondary CCs and cross-CC policy (docs/specs/carrier_aggregation.md)."
    )
    # END CA / PT: FIM CA
    # BEGIN O-RAN / PT: INÍCIO O-RAN
    oran: OranConfig | None = Field(
        None,
        description="O-RAN-style near-RT RIC with xApps (docs/specs/oran.md).",
        exclude_if=lambda v: v is None,
    )
    # END O-RAN / PT: FIM O-RAN
    rl: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "v1.3: defaults of the RL environment (vektorran.rl, docs/specs/rl.md): action, observation, reward, "
            "agent_cells, decision_period, episode_slots, warmup_slots, u_max, default_scheduler. "
            "Ignored by the engine."
        ),
    )

    @model_validator(mode="after")
    def _resolve(self) -> ScenarioConfig:
        if self.link != "dl" and self.uplink is None:
            self.uplink = UplinkConfig()
        if self.carrier.n_rb is None:
            self.carrier.n_rb = max_n_rb(
                self.carrier.bandwidth_mhz, float(self.simulation.scs_khz or 15), self.carrier.fc_ghz
            )
        for path, kind in COMPONENT_FIELDS:
            spec = self.get_path(path)
            if spec is not None:
                _validate_spec(spec, kind, path)
        for i, spec in enumerate(self.metrics):
            _validate_spec(spec, "metric", f"metrics[{i}]")
        if self.slicing is not None:  # intra-slice schedulers / PT: escalonadores intra-fatia
            if self.link == "ul":
                raise ValueError("slicing: only the downlink is sliced (link: dl or both)")
            if self.link == "both":
                warnings.warn("slicing: with link: both only the downlink is sliced", UserWarning, stacklevel=2)
            if self.mac.scheduler.name == "sliced":
                raise ValueError("slicing: give the slices either in the slicing: section or as mac.scheduler: sliced")
            if self.carriers is not None:  # not combined yet / PT: ainda não combinados
                raise ValueError("slicing: not supported together with carrier aggregation (carriers:)")
            for i, sl in enumerate(self.slicing.slices):
                if sl.scheduler is not None:
                    _validate_spec(sl.scheduler, "scheduler", f"slicing.slices[{i}].scheduler")
                    _check_slice_scheduler(sl.scheduler.name, f"slicing.slices[{i}].scheduler")
                else:
                    _check_slice_scheduler(self.mac.scheduler.name, f"mac.scheduler (scheduler of slice {sl.name!r})")
        if self.carriers is not None and self.mac.scheduler.name == "sliced":  # slicing x CA / PT: fatiamento x CA
            raise ValueError("mac.scheduler: sliced is not supported together with carrier aggregation (carriers:)")
        if self.beam_management is not None:  # not combined yet / PT: ainda não combinados
            if self.carriers is not None:
                raise ValueError("beam_management: not supported together with carrier aggregation (carriers:)")
            if self.slicing is not None or self.mac.scheduler.name == "sliced":
                raise ValueError("beam_management: not supported together with RAN slicing (slicing: / sliced)")
        if self.carriers is not None:  # CA: per-CC choices and numerology / PT: CA: escolhas por CC e numerologia
            self._resolve_carriers(self.carriers)
        if self.oran is not None:  # O-RAN xApps / PT: xApps O-RAN
            for i, spec in enumerate(self.oran.xapps):
                _validate_spec(spec, "xapp", f"oran.xapps[{i}]")
        if self.channel.scenario is not None:
            from vektorran.core import scenarios as scn

            if scn.canonical(self.channel.scenario) is None:
                raise ValueError(f"channel.scenario {self.channel.scenario!r} unknown; known: {sorted(scn.ALIASES)}")
        return self

    def _resolve_carriers(self, ca: CarrierAggregationConfig) -> None:
        """Validate the SCells (``docs/specs/carrier_aggregation.md`` §3): same numerology as the PCell (one slot
        grid); unique names; no two CCs (PCell included) whose channels ``[fc − BW/2, fc + BW/2]`` overlap
        (adjacent is allowed); ``n_rb`` derived from or at most the N_RB of TS 38.101-1/-2 Table 5.3.2-1 (a
        bandwidth/SCS outside that table warns and is bounded by ``⌊BW/(12·SCS)⌋``); ``bs_tx_power_dbm`` only with
        ``power_split: per_cc``; a warning when ``max_ccs_per_ue`` leaves SCells unused; valid component specs.

        PT-BR: Valida as SCells (``docs/specs/carrier_aggregation.md`` §3): mesma numerologia da PCell (uma grade de
        slots); nomes únicos; nenhuma dupla de CCs (PCell incluída) cujos canais ``[fc − BW/2, fc + BW/2]`` se
        sobreponham (adjacentes são permitidos); ``n_rb`` derivado do, ou no máximo o, N_RB da Tabela 5.3.2-1 da
        TS 38.101-1/-2 (uma banda/SCS fora da tabela gera aviso e é limitada por ``⌊BW/(12·SCS)⌋``);
        ``bs_tx_power_dbm`` apenas com ``power_split: per_cc``; um aviso quando ``max_ccs_per_ue`` deixa SCells sem uso;
        especificações de componente válidas.
        """
        mu = int(self.simulation.numerology or 0)
        scs = float(self.simulation.scs_khz or 15)
        names: set[str] = set()
        bands = [("PCell", self.carrier.fc_ghz, self.carrier.bandwidth_mhz)]
        for i, cc in enumerate(ca.secondary):
            where = f"carriers.secondary[{i}]"
            if cc.numerology is not None and cc.numerology != mu:
                raise ValueError(
                    f"{where}.numerology={cc.numerology} != simulation.numerology={mu}: "
                    "component carriers with different numerologies are not supported (one slot grid)"
                )
            name = cc.name or f"scell{i + 1}"
            if name in names:
                raise ValueError(f"{where}.name={name!r}: duplicate component-carrier name")
            names.add(name)
            bands.append((where, cc.fc_ghz, cc.bandwidth_mhz))
            n_tab = tabulated_n_rb(cc.bandwidth_mhz, scs, cc.fc_ghz)
            if n_tab is None:
                warnings.warn(
                    f"{where}: bandwidth {cc.bandwidth_mhz} MHz with SCS {scs:g} kHz is not a channel bandwidth of "
                    "TS 38.101-1/-2 Table 5.3.2-1; n_rb is estimated",
                    UserWarning,
                    stacklevel=2,
                )
            n_max = n_tab if n_tab is not None else max(1, math.floor(cc.bandwidth_mhz * 1e3 / (12 * scs)))
            if cc.n_rb is None:
                cc.n_rb = max_n_rb(cc.bandwidth_mhz, scs, cc.fc_ghz)
            elif cc.n_rb > n_max:
                raise ValueError(
                    f"{where}.n_rb={cc.n_rb} exceeds N_RB={n_max} of {cc.bandwidth_mhz} MHz at SCS {scs:g} kHz "
                    "(TS 38.101-1/-2 Table 5.3.2-1)"
                )
            if ca.power_split == "shared" and cc.bs_tx_power_dbm is not None:
                raise ValueError(f"{where}.bs_tx_power_dbm is set but carriers.power_split is 'shared'")
            for field_name, _, kind in CC_COMPONENT_FIELDS:
                spec = getattr(cc, field_name)
                if spec is not None:
                    _validate_spec(spec, kind, f"{where}.{field_name}")
        for a in range(len(bands)):
            for b in range(a + 1, len(bands)):
                (na, fa, wa), (nb, fb, wb) = bands[a], bands[b]
                if abs(fa - fb) * 1e3 < (wa + wb) / 2.0 - 1e-9:  # MHz; adjacent channels touch / PT: adjacentes
                    raise ValueError(
                        f"carriers: the channels of {na} ({fa} GHz, {wa} MHz) and {nb} ({fb} GHz, {wb} MHz) overlap"
                    )
        n_cc = 1 + len(ca.secondary)
        if ca.max_ccs_per_ue is not None and ca.max_ccs_per_ue < n_cc:
            warnings.warn(
                f"carriers.max_ccs_per_ue={ca.max_ccs_per_ue} < {n_cc} CCs: SCells {ca.max_ccs_per_ue}..{n_cc - 1} "
                "serve no UE but are still simulated",
                UserWarning,
                stacklevel=2,
            )

    # ------------------------------------------------------------------ helpers / auxiliares
    def get_path(self, dotted: str) -> Any:
        obj: Any = self
        for part in dotted.split("."):
            if obj is None:  # optional section not set (e.g. ``uplink``)
                # PT: seção opcional não definida (p.ex. ``uplink``)
                return None
            obj = getattr(obj, part)
        return obj

    def components(self) -> list[tuple[str, str, ComponentSpec]]:
        """``(path, kind, spec)`` of every configured component (metrics included).

        PT-BR: ``(path, kind, spec)`` de todo componente configurado (métricas incluídas).
        """
        out = []
        for path, kind in COMPONENT_FIELDS:
            spec = self.get_path(path)
            if spec is not None:
                out.append((path, kind, spec))
        out += [(f"metrics[{i}]", "metric", s) for i, s in enumerate(self.metrics)]
        return out

    @property
    def slot_duration_s(self) -> float:
        return self.simulation.slot_duration_s

    @property
    def propagation_scenario(self) -> str | None:
        """``channel.scenario`` (canonical), else inferred from the deployment name, else None.

        PT-BR: ``channel.scenario`` (canônico), senão inferido do nome da implantação, senão None.
        """
        from vektorran.core import scenarios as scn

        if self.channel.scenario:
            return scn.canonical(self.channel.scenario) or self.channel.scenario
        return scn.canonical(self.deployment.name)

    def resolved(self) -> dict[str, Any]:
        """Fully resolved config as plain JSON-compatible data.

        PT-BR: Config totalmente resolvida como dados simples compatíveis com JSON.
        """
        d = self.model_dump(mode="json")
        d["simulation"]["slot_duration_s"] = self.slot_duration_s
        if d.get("link") == "dl" and d.get("uplink") is None:  # v1.4 keys only when used
            # PT: chaves da v1.4 apenas quando usadas
            d.pop("link", None)
            d.pop("uplink", None)
        if d.get("ris") is None:  # v1.8 key only when used / PT: chave da v1.8 só quando usada
            d.pop("ris", None)
        if d.get("beam_management") is None:  # key only when used / PT: chave só quando usada
            d.pop("beam_management", None)
        if d.get("slicing") is None:  # slicing key only when used / PT: chave de fatiamento só quando usada
            d.pop("slicing", None)
        if d.get("carriers") is None:  # CA key only when used / PT: chave de CA só quando usada
            d.pop("carriers", None)
        return d

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.resolved(), sort_keys=False, allow_unicode=True)

    def with_overrides(self, overrides: Mapping[str, Any]) -> ScenarioConfig:
        """Copy with dotted overrides applied, e.g. ``{"mac.scheduler": "round_robin"}``.

        PT-BR: Cópia com substituições pontuadas aplicadas, p.ex. ``{"mac.scheduler": "round_robin"}``.
        """
        raw = self.model_dump(mode="json")
        raw = apply_overrides(raw, overrides)
        return ScenarioConfig.model_validate(raw)


def _check_slice_scheduler(name: str, where: str) -> None:
    """An intra-slice scheduler must be a metric scheduler that keeps the standard ``allocate`` pipeline.

    PT-BR: Um escalonador intra-fatia deve ser um escalonador por métrica que mantém o pipeline ``allocate`` padrão.
    """
    from vektorran.mac.base import MetricScheduler

    cls = registry.get("scheduler", name)
    if not issubclass(cls, MetricScheduler) or cls.allocate is not MetricScheduler.allocate:
        raise ValueError(
            f"{where}: {name!r} cannot schedule inside a slice (needs a metric scheduler that does not override "
            "allocate; mu_sus, onnx and sliced are not allowed)"
        )


def _validate_spec(spec: ComponentSpec, kind: str, where: str) -> None:
    try:
        cls = registry.get(kind, spec.name)
    except registry.UnknownComponentError as exc:
        raise ValueError(f"{where}: {exc}") from None
    try:
        p = cls.Params.model_validate(spec.params)
    except Exception as exc:
        raise ValueError(f"{where} ({kind}/{spec.name}) invalid params: {exc}") from None
    spec.name = cls.name  # aliases (e.g. "pf") -> canonical name
    spec.params = p.model_dump(mode="json")


def params_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON Schema of a ``Params`` model without the ``description_pt`` of each property.

    Card outputs (MCP ``show_component``, ``vektor show --json``) already carry the Portuguese text
    once, in the ``params`` table (:meth:`ComponentCard.param_rows`); repeating it in the schema
    only doubles the payload.

    PT-BR: JSON Schema de um modelo ``Params`` sem o ``description_pt`` de cada propriedade.

    As saídas de fichas (``show_component`` do MCP, ``vektor show --json``) já trazem o texto em português uma
    vez, na tabela ``params`` (:meth:`ComponentCard.param_rows`); repeti-lo no schema apenas duplica o volume.
    """

    def strip(node: Any) -> Any:
        if isinstance(node, dict):
            out = {k: strip(v) for k, v in node.items()}
            props = out.get("properties")
            if isinstance(props, dict):
                out["properties"] = {
                    k: {kk: vv for kk, vv in v.items() if kk != "description_pt"} if isinstance(v, dict) else v
                    for k, v in props.items()
                }
            return out
        if isinstance(node, list):
            return [strip(v) for v in node]
        return node

    schema: dict[str, Any] = strip(model.model_json_schema())
    return schema


# ============================================================================ loading / carregamento
def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Merge ``override`` into ``base`` (see module docstring for the rules).

    PT-BR: Mescla ``override`` em ``base`` (ver a docstring do módulo para as regras).
    """
    out = copy.deepcopy(dict(base))
    for k, v in override.items():
        b = out.get(k)
        if isinstance(b, Mapping) and isinstance(v, Mapping):
            if "name" in b and "name" in v and b["name"] != v["name"]:
                out[k] = copy.deepcopy(dict(v))
            else:
                out[k] = deep_merge(b, v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def merge_layer(base: Mapping[str, Any], layer: Mapping[str, Any]) -> dict[str, Any]:
    """:func:`deep_merge` of one ``extends`` layer, keeping ``description``/``description_pt`` paired.

    If ``layer`` sets ``description`` but not ``description_pt``, the inherited ``description_pt``
    is dropped, so a child with its own English text never shows the parent's Portuguese text.

    PT-BR: :func:`deep_merge` de uma camada de ``extends``, mantendo ``description``/``description_pt`` pareados.

    Se ``layer`` define ``description`` mas não ``description_pt``, o ``description_pt`` herdado é descartado, de
    modo que um filho com texto próprio em inglês nunca exibe o texto em português do pai.
    """
    out = deep_merge(base, layer)
    if "description" in layer and "description_pt" not in layer:
        out.pop("description_pt", None)
    return out


def apply_overrides(raw: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Apply ``{"a.b.c": value}`` overrides (component name changes drop old params).

    Shorter paths are applied first, so ``{"mac.scheduler.params": {...}, "mac.scheduler": "pf"}``
    selects ``pf`` *and* sets its params regardless of the key order. A string given for a
    component section (``{"name": ..., "params": ...}``, or a key that other overrides extend) is
    the shorthand for ``{"name": value}``.

    PT-BR: Aplica substituições ``{"a.b.c": value}`` (mudanças de nome de componente descartam os params antigos).

    Caminhos mais curtos são aplicados primeiro, então ``{"mac.scheduler.params": {...}, "mac.scheduler": "pf"}``
    seleciona ``pf`` *e* define os seus params independentemente da ordem das chaves. Uma string dada para uma
    seção de componente (``{"name": ..., "params": ...}``, ou uma chave que outras substituições estendem) é a forma
    curta de ``{"name": value}``.
    """
    out = copy.deepcopy(dict(raw))
    for dotted, value in sorted(overrides.items(), key=lambda kv: kv[0].count(".")):
        parts = dotted.split(".")
        if isinstance(value, str):
            node: Any = out
            for part in parts:
                node = node.get(part) if isinstance(node, Mapping) else None
            deeper = any(k.startswith(dotted + ".") for k in overrides)
            if deeper or (isinstance(node, Mapping) and "name" in node):
                value = {"name": value}
        nested: Any = value
        for p in reversed(parts):
            nested = {p: nested}
        out = merge_layer(out, nested)
    return out


def catalog_dir() -> Path:
    return Path(str(resources.files("vektorran") / "catalog"))


def list_scenarios() -> list[str]:
    """Names of the built-in catalog scenarios.

    PT-BR: Nomes dos cenários do catálogo embutido.
    """
    return sorted(p.stem for p in catalog_dir().glob("*.yaml"))


def find_scenario(
    ref: str | Path,
    base_dir: Path | None = None,
    search_paths: Iterable[str | Path] = (),
    skip: Path | None = None,
) -> Path:
    """Resolve a scenario reference (path or catalog name) to a file.

    * An explicit path (absolute, with a ``.yaml``/``.yml`` suffix or a directory part, e.g.
      ``./minimal.yaml``) is looked up relative to ``base_dir``, then the current directory.
    * A bare name (``minimal``) is looked up in ``base_dir`` (the declaring file, for
      ``extends``), the search paths, then the built-in catalog. The current directory is
      tried *last*, so a stray ``minimal.yaml`` in the CWD never shadows the catalog; use
      ``./minimal.yaml`` to pick it explicitly.

    ``skip`` (the file that declares ``extends``) is never returned, so ``my/minimal.yaml`` can
    extend the catalog ``minimal``.

    PT-BR: Resolve uma referência de cenário (caminho ou nome do catálogo) para um arquivo.

    * Um caminho explícito (absoluto, com sufixo ``.yaml``/``.yml`` ou com parte de diretório, p.ex.
      ``./minimal.yaml``) é procurado relativo a ``base_dir`` e depois ao diretório atual.
    * Um nome simples (``minimal``) é procurado em ``base_dir`` (o arquivo que declara, para ``extends``), nos
      caminhos de busca e depois no catálogo embutido. O diretório atual é tentado *por último*, então um
      ``minimal.yaml`` perdido no CWD nunca esconde o catálogo; use ``./minimal.yaml`` para escolhê-lo
      explicitamente.

    ``skip`` (o arquivo que declara ``extends``) nunca é retornado, então ``my/minimal.yaml`` pode estender o
    ``minimal`` do catálogo.
    """
    ref_s = str(ref)
    p = Path(ref_s)
    explicit = p.is_absolute() or p.suffix in (".yaml", ".yml") or len(p.parts) > 1 or ref_s.startswith(".")
    names = [p] if p.suffix in (".yaml", ".yml") else [p.with_suffix(".yaml"), p.with_suffix(".yml"), p]
    if p.is_absolute():
        dirs: list[Path] = [Path()]
    else:
        dirs = [base_dir] if base_dir is not None else []
        if explicit:
            dirs.append(Path.cwd())
        dirs += [Path(s) for s in search_paths] + [catalog_dir()]
        if not explicit:
            dirs.append(catalog_dir() / "bench")  # benchmark scenarios (catalog/bench/*.yaml)
            # PT: cenários de benchmark (catalog/bench/*.yaml)
            dirs.append(Path.cwd())
    candidates = [d / n for d in dirs for n in names]
    for c in candidates:
        if c.is_file() and (skip is None or c.resolve() != skip):
            return c.resolve()
    raise FileNotFoundError(f"scenario {ref_s!r} not found (catalog: {', '.join(list_scenarios())})")


def _ref_label(path: Path) -> str:
    try:
        if path.parent.resolve() == catalog_dir().resolve():
            return f"catalog:{path.stem}"
    except OSError:  # pragma: no cover
        pass
    return str(path)


def load_raw(
    ref: str | Path,
    base_dir: Path | None = None,
    search_paths: Iterable[str | Path] = (),
    _stack: tuple[Path, ...] = (),
    _origins: dict[str, Path] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Load a scenario file with its ``extends`` chain merged; returns ``(raw, lineage)``.

    Nothing is imported here: ``plugins`` entries are only resolved (relative to the file that
    declares them). ``_origins`` (internal) receives ``{entry: declaring file}``.

    PT-BR: Carrega um arquivo de cenário com a sua cadeia ``extends`` mesclada; retorna ``(raw, lineage)``.

    Nada é importado aqui: as entradas de ``plugins`` apenas são resolvidas (em relação ao arquivo que as declara).
    ``_origins`` (interno) recebe ``{entrada: arquivo que a declara}``.
    """
    search_paths = list(search_paths)
    path = find_scenario(ref, base_dir, search_paths, skip=_stack[-1] if _stack else None)
    if path in _stack:
        chain = " -> ".join(str(s) for s in (*_stack, path))
        raise ValueError(f"cyclic 'extends': {chain}")
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    if data.get("plugins"):
        data["plugins"] = [_resolve_plugin(str(s), path.parent) for s in data["plugins"]]
        if _origins is not None:
            for entry in data["plugins"]:
                _origins.setdefault(entry, path)
    parents = data.pop("extends", None)
    merged: dict[str, Any] = {}
    lineage: list[str] = []
    for parent in [parents] if isinstance(parents, str) else (parents or []):
        praw, plin = load_raw(parent, path.parent, search_paths, (*_stack, path), _origins)
        merged = merge_layer(merged, praw)
        lineage += [x for x in plin if x not in lineage]
    plugins = list(merged.get("plugins", []))
    plugins += [p for p in data.get("plugins", []) if p not in plugins]
    merged = merge_layer(merged, data)
    if plugins:
        merged["plugins"] = plugins
    merged.pop("lineage", None)
    lineage.append(_ref_label(path))
    if parents is not None:
        merged["extends"] = parents
    else:
        merged.pop("extends", None)
    return merged, lineage


def _resolve_plugin(entry: str, base: Path) -> str:
    if _is_file_plugin(entry):
        p = Path(entry)
        return str((p if p.is_absolute() else base / p).resolve())
    return entry


def _is_file_plugin(entry: str) -> bool:
    return entry.endswith(".py") or "/" in entry or "\\" in entry


# ============================================================================ plugin trust / confiança em plugins
#: ``allow_plugins`` values of :func:`load_scenario`: ``True`` (import every entry), ``False``
#: (import nothing), ``"local"``/``None`` (default: only entries declared by a scenario *file*
#: that are module names or ``.py`` files inside that file's folder).
# PT: valores de ``allow_plugins`` de :func:`load_scenario`: ``True`` (importa toda entrada), ``False`` (não importa
# PT: nada), ``"local"``/``None`` (padrão: apenas entradas declaradas por um *arquivo* de cenário que sejam nomes de
# PT: módulo ou arquivos ``.py`` dentro da pasta desse arquivo).
PluginPolicy = bool | Literal["local"] | None


class PluginNotLoadedError(ValueError):
    """Validation failed and the scenario lists plugins that the trust policy did not import.

    PT-BR: A validação falhou e o cenário lista plugins que a política de confiança não importou.
    """

    def __init__(self, message: str, skipped: list[str]):
        super().__init__(message)
        self.skipped = skipped


def is_local_plugin(entry: str, declared_in: str | Path | None) -> bool:
    """Whether the ``"local"`` policy trusts ``entry`` (already resolved) declared by ``declared_in``.

    Trusted: a dotted module name (code already installed in the environment) or a ``.py`` file
    inside the folder of the scenario file that declares it (subfolders included). Entries of a
    dict/mapping (no declaring file) and files outside that folder (``../x.py``, absolute paths
    elsewhere) are not trusted.

    PT-BR: Se a política ``"local"`` confia em ``entry`` (já resolvida) declarada por ``declared_in``.

    Confiáveis: um nome de módulo pontuado (código já instalado no ambiente) ou um arquivo ``.py`` dentro da pasta
    do arquivo de cenário que o declara (subpastas incluídas). Entradas de um dict/mapeamento (sem arquivo que as
    declare) e arquivos fora dessa pasta (``../x.py``, caminhos absolutos em outro lugar) não são confiáveis.
    """
    if declared_in is None:
        return False
    if not _is_file_plugin(entry):
        return True
    folder = Path(declared_in).resolve().parent
    try:
        return Path(entry).resolve().is_relative_to(folder)
    except (OSError, ValueError):  # pragma: no cover - unusual paths
        # PT: caminhos incomuns
        return False


#: Environment variable that turns the default policy into ``True`` (set by ``vektor ... --allow-plugins``;
#: inherited by worker processes).
# PT: variável de ambiente que transforma a política padrão em ``True`` (definida por
# PT: ``vektor ... --allow-plugins``; herdada pelos processos de trabalho).
ALLOW_PLUGINS_ENV = "VEKTORRAN_ALLOW_PLUGINS"


def default_plugin_policy() -> bool | Literal["local"]:
    """Policy used when ``allow_plugins=None``: ``True`` if ``$VEKTORRAN_ALLOW_PLUGINS`` is 1/true/yes,
    else ``"local"``.

    PT-BR: Política usada quando ``allow_plugins=None``: ``True`` se ``$VEKTORRAN_ALLOW_PLUGINS`` for 1/true/yes,
    senão ``"local"``.
    """
    import os

    flag = os.environ.get(ALLOW_PLUGINS_ENV, "").strip().lower()
    return True if flag in ("1", "true", "yes", "on") else "local"


def import_plugins(entries: Iterable[str]) -> None:
    """Import plugin modules/files (registering their components). This executes their code.

    PT-BR: Importa módulos/arquivos de plugin (registrando os seus componentes). Isto executa o código deles.
    """
    for entry in entries:
        registry.import_path(entry)


def _select_plugins(entries: list[str], origins: Mapping[str, Path], policy: PluginPolicy) -> tuple[list, list]:
    """Split ``entries`` into ``(to_import, skipped)`` under ``policy``.

    PT-BR: Divide ``entries`` em ``(a_importar, ignorados)`` sob ``policy``.
    """
    if policy is None:
        policy = default_plugin_policy()
    if policy is True:
        return list(entries), []
    if policy is False:
        return [], list(entries)
    if policy not in (None, "local"):
        raise ValueError(f"allow_plugins must be True, False or 'local', got {policy!r}")
    ok = [e for e in entries if is_local_plugin(e, origins.get(e))]
    return ok, [e for e in entries if e not in ok]


def _already_loaded(entry: str) -> bool:
    import sys

    if _is_file_plugin(entry):
        return any(
            (f := getattr(m, "__file__", None)) and Path(f).resolve() == Path(entry).resolve()
            for k, m in list(sys.modules.items())
            if k.startswith("vektorran_plugin_")
        )
    return entry in sys.modules


def load_scenario(
    ref: str | Path | Mapping[str, Any] | ScenarioConfig,
    overrides: Mapping[str, Any] | None = None,
    search_paths: Iterable[str | Path] = (),
    *,
    allow_plugins: PluginPolicy = None,
) -> ScenarioConfig:
    """Load and validate a scenario from a file path, catalog name, dict or config.

    Plugins (trust model: docs/mcp.md, section "Plugins in scenario files"): validation itself never imports
    code. Before validating, this function imports the ``plugins:`` entries allowed by ``allow_plugins``:

    * ``None`` (default): ``"local"``, or ``True`` when ``$VEKTORRAN_ALLOW_PLUGINS=1`` (CLI ``--allow-plugins``).
    * ``"local"``: entries declared by a scenario *file* that are module names or ``.py`` files inside
      that file's folder — the layout of ``vektor new`` and of the tutorials. Entries that come only
      from a dict, and files outside the folder, are skipped.
    * ``True``: every entry (use for files you trust; CLI ``--allow-plugins``).
    * ``False``: nothing (untrusted input, e.g. the MCP server).

    Skipped plugins that were already imported in this process (e.g. with ``--plugin``) still
    work. If validation fails while some plugins were skipped, :class:`PluginNotLoadedError`
    (a ``ValueError``) explains how to opt in.

    PT-BR: Carrega e valida um cenário a partir de um caminho de arquivo, nome do catálogo, dict ou config.

    Plugins (modelo de confiança: docs/mcp.pt.md, seção "Plugins em arquivos de cenário"): a validação em si nunca
    importa código. Antes de validar, esta função importa as entradas de ``plugins:`` permitidas por ``allow_plugins``:

    * ``None`` (padrão): ``"local"``, ou ``True`` quando ``$VEKTORRAN_ALLOW_PLUGINS=1`` (``--allow-plugins`` na CLI).
    * ``"local"``: entradas declaradas por um *arquivo* de cenário que sejam nomes de módulo ou arquivos ``.py``
      dentro da pasta desse arquivo — o layout do ``vektor new`` e dos tutoriais. Entradas que vêm apenas de um dict,
      e arquivos fora da pasta, são ignorados.
    * ``True``: toda entrada (use para arquivos confiáveis; ``--allow-plugins`` na CLI).
    * ``False``: nada (entrada não confiável, p.ex. o servidor MCP).

    Plugins ignorados que já foram importados neste processo (p.ex. com ``--plugin``) continuam funcionando. Se
    a validação falhar com plugins ignorados, :class:`PluginNotLoadedError` (um ``ValueError``) explica como
    habilitá-los.
    """
    if isinstance(ref, ScenarioConfig):
        return ref.with_overrides(overrides) if overrides else ref
    origins: dict[str, Path] = {}
    if isinstance(ref, Mapping):
        raw = dict(ref)
        given = raw.get("lineage")
        lineage: list[str] = []
        if given:  # a resolved config (provenance, --show-config): already merged, keep its lineage
            # PT: uma config resolvida (proveniência, --show-config): já mesclada, mantém a sua linhagem
            lineage = [str(x) for x in given]
        elif raw.get("extends"):
            base_raw: dict[str, Any] = {}
            ext = raw["extends"]
            for parent in [ext] if isinstance(ext, str) else ext:
                praw, plin = load_raw(parent, None, search_paths, (), origins)
                base_raw = merge_layer(base_raw, praw)
                lineage += plin
            plugins = list(base_raw.get("plugins", []))
            plugins += [str(p) for p in raw.get("plugins") or [] if str(p) not in plugins]
            raw = merge_layer(base_raw, raw)
            if plugins:
                raw["plugins"] = plugins
        if not given:
            lineage.append("<dict>")
    else:
        raw, lineage = load_raw(ref, None, search_paths, (), origins)
    if overrides:
        raw = apply_overrides(raw, overrides)
    raw["lineage"] = lineage
    entries = [str(p) for p in raw.get("plugins") or []]
    to_import, skipped = _select_plugins(entries, origins, allow_plugins)
    import_plugins(to_import)
    try:
        return ScenarioConfig.model_validate(raw)
    except ValueError as exc:
        missing = [e for e in skipped if not _already_loaded(e)]
        if not missing:
            raise
        hint = (
            f"{exc}\nnote: these plugins were not imported (trust policy allow_plugins={allow_plugins!r}): "
            f"{missing}. Plugins load automatically only from .py files next to (or below) the scenario file "
            "that lists them; to trust others, pass allow_plugins=True (Python) or --allow-plugins (CLI), or "
            "import the file explicitly (CLI: --plugin <file>)."
        )
        raise PluginNotLoadedError(hint, missing) from exc
