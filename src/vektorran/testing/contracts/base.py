"""Contract machinery: :class:`ContractResult`, :class:`ContractEnv`, :func:`contract`,
:func:`run_contracts`, :func:`assert_contracts` and the shared :func:`scheduler_fixture`.

PT-BR: Maquinário dos contratos: :class:`ContractResult`, :class:`ContractEnv`, :func:`contract`,
:func:`run_contracts`, :func:`assert_contracts` e a :func:`scheduler_fixture` compartilhada.
"""

from __future__ import annotations

import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from vektorran.core import registry
from vektorran.core.component import Component
from vektorran.testing.fixtures import (
    make_info,
    make_layout,
)

if TYPE_CHECKING:  # pragma: no cover
    from vektorran.mac.base import MetricScheduler


Severity = Literal["required", "recommended"]


@dataclass
class ContractResult:
    kind: str
    name: str
    check: str
    passed: bool
    severity: Severity
    message: str = ""
    params: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        mark = "PASS" if self.passed else ("FAIL" if self.severity == "required" else "WARN")
        p = f" params={self.params}" if self.params else ""
        msg = f" - {self.message}" if self.message and not self.passed else ""
        return f"[{mark}] {self.kind}/{self.name}::{self.check}{p}{msg}"


class ContractEnv:
    """Builds fresh instances of the component under test (reset to ``info``).

    PT-BR: Constrói instâncias novas do componente sob teste (reiniciadas para ``info``).
    """

    def __init__(self, cls: type[Component], params: dict[str, Any] | None = None):
        self.cls = cls
        self.params = dict(params or {})
        self.info = make_info()

    def make(self, info: Any = None) -> Any:
        info = info or self.info
        inst = self.cls(self.params)
        inst.bind(make_layout(info, np.random.default_rng(12345)))
        inst.reset(info)
        return inst

    @staticmethod
    def rng(seed: int = 0) -> np.random.Generator:
        return np.random.default_rng(seed)


Check = Callable[[ContractEnv], None]
_CONTRACTS: dict[str, list[tuple[str, Severity, Check]]] = {}


def contract(kind: str, severity: Severity = "required") -> Callable[[Check], Check]:
    """Register a contract check for ``kind`` (``"*"`` = every kind).

    PT-BR: Registra uma verificação de contrato para ``kind`` (``"*"`` = todo kind).
    """

    def deco(fn: Check) -> Check:
        _CONTRACTS.setdefault(kind, []).append((fn.__name__, severity, fn))
        return fn

    return deco


def contracts_for(kind: str) -> list[tuple[str, Severity, Check]]:
    return list(_CONTRACTS.get("*", [])) + list(_CONTRACTS.get(kind, []))


def run_contracts(
    kind: str, component: str | type[Component], params: dict[str, Any] | None = None
) -> list[ContractResult]:
    """Run all contracts of ``kind`` on a registered name or a class.

    PT-BR: Executa todos os contratos de ``kind`` sobre um nome registrado ou uma classe.
    """
    cls = registry.get(kind, component) if isinstance(component, str) else component
    name = getattr(cls, "name", "") or cls.__name__
    card = getattr(cls, "card", None)
    if params is not None:
        param_sets = [params]
    else:
        param_sets = [{}, *(dict(e) for e in (card.examples if card else []))]
    results: list[ContractResult] = []
    for ps in param_sets:
        env = ContractEnv(cls, ps)
        for check_name, sev, fn in contracts_for(kind):
            try:
                fn(env)
                results.append(ContractResult(kind, name, check_name, True, sev, params=ps))
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"
                if not isinstance(exc, AssertionError):
                    msg += "\n" + traceback.format_exc(limit=3)
                results.append(ContractResult(kind, name, check_name, False, sev, msg, ps))
    return results


def assert_contracts(
    kind: str, component: str | type[Component], params: dict[str, Any] | None = None
) -> list[ContractResult]:
    """Run contracts and raise ``AssertionError`` listing every *required* failure.

    PT-BR: Executa os contratos e levanta ``AssertionError`` listando toda falha *obrigatória*.
    """
    res = run_contracts(kind, component, params)
    failed = [r for r in res if not r.passed and r.severity == "required"]
    if failed:
        raise AssertionError("contract violations:\n" + "\n".join(str(r) for r in failed))
    return res


def _close(a: Any, b: Any) -> bool:
    return bool(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True))


def scheduler_fixture(name: str, params: dict[str, Any] | None = None) -> MetricScheduler:
    """Catalog scheduler used as a test fixture (a :class:`~vektorran.mac.base.MetricScheduler`).

    PT-BR: Escalonador do catálogo usado como fixture de teste (um :class:`~vektorran.mac.base.MetricScheduler`).
    """
    return cast("MetricScheduler", registry.create("scheduler", name, params))
