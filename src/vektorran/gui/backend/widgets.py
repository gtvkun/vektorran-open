"""Widget specs: :class:`WidgetSpec` from the pydantic ``Params`` / config-section models, and
parameter validation.

PT-BR: Especificações de widgets: :class:`WidgetSpec` a partir dos modelos pydantic ``Params`` / de seção da
config, e validação de parâmetros.
"""

from __future__ import annotations

import typing
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

import yaml
from pydantic import BaseModel, ValidationError

from vektorran.core import registry
from vektorran.gui.backend.common import SCALAR_SECTIONS, _jsonable
from vektorran.gui.i18n import t as _t


# ============================================================================ widget specs / especificações de widgets
@dataclass
class WidgetSpec:
    """How to edit one field: ``widget`` in ``float | int | bool | select | text | yaml``.

    PT-BR: Como editar um campo: ``widget`` em ``float | int | bool | select | text | yaml``.
    """

    name: str
    widget: str
    default: Any = None
    label: str = ""
    description: str = ""
    description_pt: str = ""  # Brazilian Portuguese tooltip (``json_schema_extra["description_pt"]``)
    # PT: dica de contexto em português do Brasil (``json_schema_extra["description_pt"]``)
    unit: str = ""
    start: float | None = None
    end: float | None = None
    start_exclusive: bool = False
    end_exclusive: bool = False
    options: list[Any] = field(default_factory=list)
    nullable: bool = False
    required: bool = False

    @property
    def range_text(self) -> str:
        parts = []
        if self.start is not None:
            parts.append(f"{'>' if self.start_exclusive else '>='}{self.start:g}")
        if self.end is not None:
            parts.append(f"{'<' if self.end_exclusive else '<='}{self.end:g}")
        if self.options:
            parts.append("in " + "|".join(map(str, self.options)))
        return " ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["range"] = self.range_text
        return d

    def parse(self, raw: Any, lang: str | None = None) -> Any:
        """Convert a widget value (text for ``text``/``yaml``/nullable fields) to the field value
        (``lang``: language of the error message).

        PT-BR: Converte o valor de um widget (texto, para campos ``text``/``yaml``/anuláveis) no valor do campo
        (``lang``: idioma da mensagem de erro).
        """
        if self.widget in ("yaml", "text") or (self.nullable and isinstance(raw, str)):
            if isinstance(raw, str):
                s = raw.strip()
                if s == "" or s.lower() in ("none", "null", "~"):
                    return None if (self.nullable or self.widget == "yaml") else ""
                if self.widget == "text" and not self.nullable:
                    return raw
                try:
                    return yaml.safe_load(s)
                except yaml.YAMLError as exc:
                    raise ValueError(_t("be.invalid_yaml", lang, name=self.name, error=exc)) from None
            return raw
        if self.widget == "int" and raw is not None:
            return int(raw)
        if self.widget == "float" and raw is not None:
            return float(raw)
        return raw

    def format(self, value: Any) -> Any:
        """Value -> widget value (inverse of :meth:`parse`).

        PT-BR: Valor -> valor do widget (inversa de :meth:`parse`).
        """
        if self.widget == "yaml" or (self.nullable and self.widget not in ("select", "bool")):
            if value is None:
                return ""
            if self.widget == "text":
                return str(value)
            return yaml.safe_dump(_jsonable(value), default_flow_style=True, sort_keys=False).strip()
        return value


def _is_model_type(tp: Any) -> bool:
    if isinstance(tp, type) and issubclass(tp, BaseModel):
        return True
    return any(_is_model_type(a) for a in typing.get_args(tp))


def widget_specs(model: type[BaseModel], skip_models: bool = False) -> list[WidgetSpec]:
    """One :class:`WidgetSpec` per field of a pydantic model (component ``Params`` or a
    config section). ``skip_models`` drops fields whose type is itself a model (nested
    sections, component specs).

    PT-BR: Um :class:`WidgetSpec` por campo de um modelo pydantic (``Params`` de componente ou uma seção da config).
    ``skip_models`` descarta campos cujo tipo também é um modelo (seções aninhadas, specs de componente).
    """
    schema = model.model_json_schema()
    defs = schema.get("$defs", {})
    props = schema.get("properties", {})
    out = []
    for name, fld in model.model_fields.items():
        if skip_models and _is_model_type(fld.annotation):
            continue
        prop = dict(props.get(name, {}))
        nullable = False
        if "anyOf" in prop:
            variants = [v for v in prop["anyOf"] if v.get("type") != "null"]
            nullable = len(variants) < len(prop["anyOf"])
            if len(variants) == 1:
                merged = {k: v for k, v in prop.items() if k != "anyOf"}
                merged.update(variants[0])
                prop = merged
            else:
                prop = {k: v for k, v in prop.items() if k != "anyOf"} | {"type": "mixed"}
        if "$ref" in prop:
            ref = defs.get(prop["$ref"].split("/")[-1], {})
            prop = {**ref, **{k: v for k, v in prop.items() if k != "$ref"}}
        if "allOf" in prop and len(prop["allOf"]) == 1 and "$ref" in prop["allOf"][0]:
            ref = defs.get(prop["allOf"][0]["$ref"].split("/")[-1], {})
            prop = {**ref, **{k: v for k, v in prop.items() if k != "allOf"}}
        typ = prop.get("type")
        if "enum" in prop or "const" in prop:
            widget = "select"
            options = list(prop.get("enum", [prop.get("const")]))
            if nullable:
                options = [None, *options]
        elif typ == "boolean" and not nullable:
            widget, options = "bool", []
        elif typ == "integer":
            widget, options = "int", []
        elif typ == "number":
            widget, options = "float", []
        elif typ == "string":
            widget, options = "text", []
        else:
            widget, options = "yaml", []
        extra = fld.json_schema_extra if isinstance(fld.json_schema_extra, dict) else {}
        required = fld.is_required()
        default = None if required else _jsonable(fld.get_default(call_default_factory=True))
        spec = WidgetSpec(
            name=name,
            widget=widget,
            default=default,
            label=prop.get("title", name),
            description=fld.description or "",
            description_pt=str(extra.get("description_pt") or ""),
            unit=str(extra.get("unit", prop.get("unit", "")) or ""),
            options=options,
            nullable=nullable,
            required=required,
        )
        if "minimum" in prop:
            spec.start = float(prop["minimum"])
        if "exclusiveMinimum" in prop:
            spec.start, spec.start_exclusive = float(prop["exclusiveMinimum"]), True
        if "maximum" in prop:
            spec.end = float(prop["maximum"])
        if "exclusiveMaximum" in prop:
            spec.end, spec.end_exclusive = float(prop["exclusiveMaximum"]), True
        out.append(spec)
    return out


def component_widget_specs(kind: str, name: str) -> list[WidgetSpec]:
    return widget_specs(registry.get(kind, name).Params)


def section_widget_specs(path: str) -> list[WidgetSpec]:
    model = dict(SCALAR_SECTIONS)[path]
    return widget_specs(model, skip_models=True)


def validate_params(kind: str, name: str, params: Mapping[str, Any]) -> list[str]:
    """Errors (``"field: message"``) of ``params`` for a component (empty = valid).

    PT-BR: Erros (``"field: message"``) de ``params`` para um componente (vazio = válido).
    """
    try:
        registry.get(kind, name).Params.model_validate(dict(params))
    except ValidationError as exc:
        return [_fmt_err(e) for e in exc.errors()]
    return []


def _fmt_err(e: Mapping[str, Any]) -> str:
    loc = ".".join(str(x) for x in e.get("loc", ()) if x != "__root__")
    msg = str(e.get("msg", ""))
    return f"{loc}: {msg}" if loc else msg
