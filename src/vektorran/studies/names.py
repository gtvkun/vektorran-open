"""Name resolution helpers: aliases, "did you mean" suggestions and override-path checks.

Used by the CLI, the study API and the MCP server so that every front-end reports unknown
scenario / component / parameter names the same way.

PT-BR: Utilitários de resolução de nomes: aliases, sugestões "did you mean" e verificação de caminhos de substituição.

Usados pela CLI, pela API de estudos e pelo servidor MCP para que todo front-end reporte nomes desconhecidos de
cenário / componente / parâmetro da mesma forma.
"""

from __future__ import annotations

import difflib
from collections.abc import Iterable, Mapping
from typing import Any

from vektorran.core import registry
from vektorran.core.config import COMPONENT_FIELDS
from vektorran.core.interfaces import KINDS


def aliases(kind: str) -> dict[str, str]:
    """``{alias: canonical name}`` of ``kind`` (declared on the component cards, ``card.aliases``).

    PT-BR: ``{alias: nome canônico}`` de ``kind`` (declarados nas fichas dos componentes, ``card.aliases``).
    """
    return registry.aliases(kind)[kind]


_PATH_KIND = dict(COMPONENT_FIELDS)


class StudyError(ValueError):
    """Invalid study input. ``code`` follows the MCP error codes (``invalid_input``,
    ``not_found``, ``budget_exceeded``).

    PT-BR: Entrada de estudo inválida. ``code`` segue os códigos de erro do MCP (``invalid_input``, ``not_found``,
    ``budget_exceeded``).
    """

    def __init__(self, message: str, code: str = "invalid_input", details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.details = details or {}


def did_you_mean(name: str, choices: Iterable[str], n: int = 3) -> str:
    """`` Did you mean: a, b?`` (empty string if nothing is close).

    PT-BR: `` Did you mean: a, b?`` (string vazia se nada for parecido).
    """
    choices = list(choices)
    m = difflib.get_close_matches(name, choices, n=n, cutoff=0.5)
    if not m:
        low = name.lower()
        m = [c for c in choices if low and (low in c.lower() or c.lower() in low)][:n]
    return f" Did you mean: {', '.join(m)}?" if m else ""


def check_kind(kind: str) -> str:
    if kind in KINDS:
        return kind
    raise StudyError(f"unknown component kind {kind!r}.{did_you_mean(kind, KINDS)}", "not_found")


def resolve_component(kind: str, name: str) -> str:
    """Canonical registered name for ``name`` (aliases resolved); raises :class:`StudyError`.

    PT-BR: Nome registrado canônico para ``name`` (aliases resolvidos); levanta :class:`StudyError`.
    """
    check_kind(kind)
    registry.load_plugins()
    known = [c.name for c in registry.catalog(kind)]
    if name in known:
        return name
    canon = registry.canonical_name(kind, name)
    if canon in known:
        return canon
    choices = known + list(aliases(kind))
    raise StudyError(f"no {kind} named {name!r}.{did_you_mean(name, choices)}", "not_found", {"available": known})


def find_component(name: str, kind: str | None = None) -> list[tuple[str, str]]:
    """``[(kind, name)]`` matching ``name`` (in one kind or across all kinds).

    PT-BR: ``[(kind, name)]`` que correspondem a ``name`` (num kind ou em todos).
    """
    registry.load_plugins()
    kinds = [check_kind(kind)] if kind else list(KINDS)
    out = []
    for k in kinds:
        try:
            out.append((k, resolve_component(k, name)))
        except StudyError:
            continue
    return out


def resolve_scenario(ref: str, search_paths: Iterable[Any] = ()) -> str:
    """Return ``ref`` if it resolves to a scenario file, else raise with suggestions.

    PT-BR: Retorna ``ref`` se ele resolver para um arquivo de cenário, senão levanta erro com sugestões.
    """
    from vektorran.core.config import find_scenario, list_scenarios

    try:
        find_scenario(ref, None, list(search_paths))
        return ref
    except FileNotFoundError:
        from pathlib import Path

        names = list_scenarios()
        for sp in search_paths:
            names += [p.stem for p in Path(sp).glob("*.yaml")]
        raise StudyError(
            f"scenario {ref!r} not found.{did_you_mean(str(ref), names)} (see `vektor scenarios`)",
            "not_found",
            {"available": sorted(set(names))},
        ) from None


def _component_path(dotted: str) -> tuple[str, str] | None:
    """(component path, kind) if ``dotted`` selects a component (``mac.scheduler`` or
    ``mac.scheduler.name``).

    PT-BR: (caminho do componente, kind) se ``dotted`` seleciona um componente (``mac.scheduler`` ou
    ``mac.scheduler.name``).
    """
    if dotted in _PATH_KIND:
        return dotted, _PATH_KIND[dotted]
    if dotted.endswith(".name") and dotted[:-5] in _PATH_KIND:
        return dotted[:-5], _PATH_KIND[dotted[:-5]]
    return None


def normalize_overrides(overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    """Resolve component aliases in override values and check component names exist.

    PT-BR: Resolve aliases de componente nos valores de substituição e verifica se os nomes de componentes existem.
    """
    out: dict[str, Any] = {}
    for k, v in (overrides or {}).items():
        cp = _component_path(k)
        if cp is not None:
            kind = cp[1]
            if isinstance(v, str):
                v = resolve_component(kind, v)
            elif isinstance(v, Mapping) and isinstance(v.get("name"), str):
                v = {**v, "name": resolve_component(kind, v["name"])}
        out[k] = v
    return out


def _optional_sections() -> set[str]:
    """Root keys of :class:`~vektorran.core.config.ScenarioConfig` that ``resolved()`` omits when unset.

    PT-BR: Chaves raiz de :class:`~vektorran.core.config.ScenarioConfig` que ``resolved()`` omite quando não definidas.
    """
    from vektorran.core.config import ScenarioConfig

    return {k for k, f in ScenarioConfig.model_fields.items() if f.default is None}


def check_override_paths(resolved: Mapping[str, Any], overrides: Mapping[str, Any]) -> None:
    """Raise :class:`StudyError` (with suggestions) for override keys that do not exist in the
    resolved scenario. Component params are checked against the component's ``Params`` (of the
    component selected by the same overrides, if it changes).

    PT-BR: Levanta :class:`StudyError` (com sugestões) para chaves de substituição que não existem no cenário resolvido.
    Os params de componente são verificados contra os ``Params`` do componente (do componente selecionado pelas mesmas
    substituições, se ele mudar).
    """
    chosen: dict[str, str | None] = {}
    for k, v in overrides.items():
        cp = _component_path(k)
        if cp is not None:
            chosen[cp[0]] = v if isinstance(v, str) else (v.get("name") if isinstance(v, Mapping) else None)
    for dotted in overrides:
        parts = dotted.split(".")
        node: Any = resolved
        for i, part in enumerate(parts):
            prefix = ".".join(parts[:i])
            if prefix in _PATH_KIND and part == "params":
                kind = _PATH_KIND[prefix]
                name = chosen.get(prefix) or (node.get("name") if isinstance(node, Mapping) else None)
                if name and i + 1 < len(parts):
                    fields = list(registry.get(kind, name).Params.model_fields)
                    p = parts[i + 1]
                    if p not in fields:
                        raise StudyError(
                            f"{kind}/{name} has no parameter {p!r} (in {dotted!r}).{did_you_mean(p, fields)}",
                            "invalid_input",
                            {"parameters": fields},
                        )
                break
            if not isinstance(node, Mapping):
                break  # lists / None sections cannot be checked further
                # PT: listas / seções None não podem ser verificadas além disso
            if part not in node:
                if prefix in _PATH_KIND or (prefix and node.get("name") is not None and "params" in node):
                    break
                if i == 0 and part in _optional_sections():  # unset optional section (e.g. slicing)
                    # PT: seção opcional não definida (p.ex. slicing)
                    break
                raise StudyError(
                    f"unknown config key {dotted!r}: no {part!r} under {prefix or 'the scenario root'}."
                    f"{did_you_mean(part, [str(x) for x in node])}",
                    "invalid_input",
                    {"keys": sorted(map(str, node))},
                )
            node = node[part]
