"""Contracts of the kind ``xapp`` (``docs/specs/oran.md`` §4).

The xApp runs against a synthetic E2 node (:func:`vektorran.oran.synthetic_node`: sliced with the ``external``
allocator, PF schedulers, A3 CIO control) and synthetic KPM reports, without a simulator.

PT-BR: Contratos do kind ``xapp`` (``docs/specs/oran.md`` §4).

O xApp é executado contra um nó E2 sintético (:func:`vektorran.oran.synthetic_node`: com fatiamento e alocador
``external``, escalonadores PF, controle de CIO do A3) e relatórios KPM sintéticos, sem simulador.
"""

from __future__ import annotations

from typing import Any

from vektorran.testing.contracts.base import ContractEnv, contract


def _run(env: ContractEnv, seed: int, n_reports: int = 5) -> tuple[list[Any], list[list[dict[str, Any]]]]:
    """Start a fresh xApp on the synthetic node and feed it ``n_reports`` reports; returns the subscriptions and
    the validated controls of every period (as dicts).

    PT-BR: Inicia um xApp novo no nó sintético e lhe entrega ``n_reports`` relatórios; devolve as assinaturas e os
    controles validados de cada período (como dicts).
    """
    from vektorran.oran import KpmSubscription, synthetic_node, synthetic_report
    from vektorran.oran.model import as_controls

    info = env.info
    node = synthetic_node(n_cells=info.n_cells, n_ues=info.n_ues, n_rb=info.n_rb, slot_duration_s=info.slot_duration_s)
    x = env.make()
    x.rng = env.rng(seed)
    subs = list(x.start(node))
    assert subs, "start() returned no subscription"
    for s in subs:
        assert isinstance(s, KpmSubscription), f"start() must return KpmSubscription objects, got {type(s).__name__}"
    rng = env.rng(seed + 1)
    out = []
    for k in range(n_reports):
        for s in subs:
            x.on_indication(synthetic_report(node, s, rng, slot_end=(k + 1) * s.period_slots - 1))
        ctl = [c.check(node).to_dict() for c in as_controls(x.control())]  # ControlError = contract failure
        out.append(ctl)
    return subs, out


@contract("xapp")
def xapp_controls_valid(env: ContractEnv) -> None:
    """``start`` returns KPM subscriptions and every control returned after a report passes ``RcControl.check``
    on the node.

    PT-BR: ``start`` devolve assinaturas KPM e todo controle devolvido após um relatório passa em
    ``RcControl.check`` no nó.
    """
    _run(env, seed=0)


@contract("xapp")
def xapp_deterministic(env: ContractEnv) -> None:
    """Same reports and same stream → same controls.

    PT-BR: Mesmos relatórios e mesmo stream → mesmos controles.
    """
    a = _run(env, seed=3)[1]
    b = _run(env, seed=3)[1]
    assert a == b, "non-deterministic controls"


@contract("xapp", severity="recommended")
def xapp_period_near_rt(env: ContractEnv) -> None:
    """The report periods lie in the near-RT range (10 ms to 1 s) at the slot duration of the fixture.

    PT-BR: Os períodos de relatório ficam na faixa near-RT (10 ms a 1 s) na duração de slot da fixture.
    """
    from vektorran.oran import NEAR_RT_RANGE_S

    lo, hi = NEAR_RT_RANGE_S
    for s in _run(env, seed=0, n_reports=1)[0]:
        p = s.period_slots * env.info.slot_duration_s
        assert lo - 1e-12 <= p <= hi + 1e-12, f"report period {p * 1e3:g} ms outside the near-RT range"
