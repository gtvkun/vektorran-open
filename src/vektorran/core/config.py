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
* the chain is recorded in ``ScenarioConfig.lineage`` (base first).

PT-BR: Configuração de cenário tipada e herdável.

Um cenário é um arquivo YAML validado por :class:`ScenarioConfig`. As seções que escolhem um componente usam
``{name: <nome registrado>, params: {...}}`` (ou a forma curta ``<name>``); os ``params`` são validados contra o
modelo ``Params`` do componente, e a config resolvida contém todo parâmetro com o seu default.

Herança (``extends``): ``extends: minimal`` (ou uma lista, mesclada da esquerda para a direita) carrega primeiro
o cenário base — procurado como caminho relativo ao arquivo atual, nos caminhos de busca e depois no catálogo
embutido ``vektorran/catalog/<name>.yaml`` — e mescla profundamente o filho por cima:

* mapeamentos são mesclados chave a chave, todo o resto (escalares, listas) é substituído;
* uma seção de componente cujo ``name`` muda é substituída *inteiramente* (os parâmetros do componente antigo
  não são herdados);
* caminhos de ``plugins`` são resolvidos em relação ao arquivo que os declara;
* a cadeia é registrada em ``ScenarioConfig.lineage`` (base primeiro).
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Mapping
from importlib import resources
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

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


def max_n_rb(bandwidth_mhz: float, scs_khz: float, fc_ghz: float) -> int:
    """N_RB for a channel bandwidth/SCS (3GPP tables); falls back to a 90 % occupancy
    estimate when the combination is not tabulated.

    PT-BR: N_RB para uma largura de banda de canal/SCS (tabelas da 3GPP); recai numa estimativa de 90 % de ocupação
    quando a combinação não está tabelada.
    """
    table = _NRB_FR2 if fc_ghz > 7.125 else _NRB_FR1
    n = table.get(int(scs_khz), {}).get(float(bandwidth_mhz))
    if n is None:
        n = table.get(int(scs_khz), {}).get(int(bandwidth_mhz))  # type: ignore[call-overload]
    if n is not None:
        return int(n)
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
        resolvida / proveniência possa ser recarregada); ele deve bater com a numerologia.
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
            mu = math.log2(float(self.scs_khz) / 15.0)  # type: ignore[arg-type]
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
)


class ScenarioConfig(_Section):
    """Root of a scenario (see module docstring).

    PT-BR: Raiz de um cenário (ver a docstring do módulo).
    """

    name: str = "unnamed"
    description: str = ""
    extends: str | list[str] | None = None
    lineage: list[str] = Field(default_factory=list, description="Inheritance chain, base first.")
    plugins: list[str] = Field(default_factory=list, description="Modules/.py files imported before validation.")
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
    rl: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "v1.3: defaults of the RL environment (vektorran.rl, docs/specs/rl.md): action, observation, reward, "
            "agent_cells, decision_period, episode_slots, warmup_slots, u_max, default_scheduler. "
            "Ignored by the engine."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _import_plugins(cls, data: Any, info: ValidationInfo) -> Any:
        if isinstance(data, Mapping):
            for p in data.get("plugins") or []:
                registry.import_path(p)
        return data

    @model_validator(mode="after")
    def _resolve(self) -> ScenarioConfig:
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
        if self.channel.scenario is not None:
            from vektorran.channel import scenario as scn

            if scn.canonical(self.channel.scenario) is None:
                raise ValueError(f"channel.scenario {self.channel.scenario!r} unknown; known: {sorted(scn.ALIASES)}")
        return self

    # ------------------------------------------------------------------ helpers / auxiliares
    def get_path(self, dotted: str) -> Any:
        obj: Any = self
        for part in dotted.split("."):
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
        from vektorran.channel import scenario as scn

        if self.channel.scenario:
            return scn.canonical(self.channel.scenario) or self.channel.scenario
        return scn.canonical(self.deployment.name)

    def resolved(self) -> dict[str, Any]:
        """Fully resolved config as plain JSON-compatible data.

        PT-BR: Config totalmente resolvida como dados simples compatíveis com JSON.
        """
        d = self.model_dump(mode="json")
        d["simulation"]["slot_duration_s"] = self.slot_duration_s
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


def _validate_spec(spec: ComponentSpec, kind: str, where: str) -> None:
    try:
        cls = registry.get(kind, spec.name)
    except registry.UnknownComponentError as exc:
        raise ValueError(f"{where}: {exc}") from None
    try:
        p = cls.Params.model_validate(spec.params)
    except Exception as exc:
        raise ValueError(f"{where} ({kind}/{spec.name}) invalid params: {exc}") from None
    spec.name = cls.name  # type: ignore[attr-defined]  # aliases (e.g. "pf") -> canonical name
    spec.params = p.model_dump(mode="json")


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
        out = deep_merge(out, nested)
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

    ``skip`` (o arquivo que declara ``extends``) nunca é devolvido, então ``my/minimal.yaml`` pode estender o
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
) -> tuple[dict[str, Any], list[str]]:
    """Load a scenario file with its ``extends`` chain merged; returns ``(raw, lineage)``.

    PT-BR: Carrega um arquivo de cenário com a sua cadeia ``extends`` mesclada; devolve ``(raw, lineage)``.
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
        data["plugins"] = [_resolve_plugin(s, path.parent) for s in data["plugins"]]
    parents = data.pop("extends", None)
    merged: dict[str, Any] = {}
    lineage: list[str] = []
    for parent in [parents] if isinstance(parents, str) else (parents or []):
        praw, plin = load_raw(parent, path.parent, search_paths, (*_stack, path))
        merged = deep_merge(merged, praw)
        lineage += [x for x in plin if x not in lineage]
    plugins = list(merged.get("plugins", []))
    plugins += [p for p in data.get("plugins", []) if p not in plugins]
    merged = deep_merge(merged, data)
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
    if entry.endswith(".py") or "/" in entry or "\\" in entry:
        p = Path(entry)
        return str((p if p.is_absolute() else base / p).resolve())
    return entry


def load_scenario(
    ref: str | Path | Mapping[str, Any] | ScenarioConfig,
    overrides: Mapping[str, Any] | None = None,
    search_paths: Iterable[str | Path] = (),
) -> ScenarioConfig:
    """Load and validate a scenario from a file path, catalog name, dict or config.

    PT-BR: Carrega e valida um cenário a partir de um caminho de arquivo, nome do catálogo, dict ou config.
    """
    if isinstance(ref, ScenarioConfig):
        return ref.with_overrides(overrides) if overrides else ref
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
                praw, plin = load_raw(parent, None, search_paths)
                base_raw = deep_merge(base_raw, praw)
                lineage += plin
            raw = deep_merge(base_raw, raw)
        if not given:
            lineage.append("<dict>")
    else:
        raw, lineage = load_raw(ref, None, search_paths)
    if overrides:
        raw = apply_overrides(raw, overrides)
    raw["lineage"] = lineage
    return ScenarioConfig.model_validate(raw)
