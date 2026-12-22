"""Testing utilities: contract tests per component kind and synthetic fixtures.

PT-BR: Utilitários de teste: testes de contrato por kind de componente e fixtures sintéticas.
"""

from vektorran.testing.contracts import (
    ContractEnv,
    ContractResult,
    assert_contracts,
    contract,
    contracts_for,
    run_contracts,
)
from vektorran.testing.fixtures import fake_report, make_context, make_info, make_links

__all__ = [
    "ContractEnv",
    "ContractResult",
    "assert_contracts",
    "contract",
    "contracts_for",
    "fake_report",
    "make_context",
    "make_info",
    "make_links",
    "run_contracts",
]
