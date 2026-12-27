"""Contract tests: invariants every component of a kind must satisfy.

A *contract* is a function ``check(env) -> None`` that raises ``AssertionError`` on
violation. ``env`` is a :class:`ContractEnv` that builds fresh, reset instances of the
component under test. Contracts are registered per kind with :func:`contract`;
``severity="required"`` failures fail :func:`assert_contracts`, ``"recommended"`` ones
are reported only.

Usage::

    from vektorran.testing import assert_contracts, run_contracts
    assert_contracts("scheduler", "proportional_fair")      # raises on failure
    for r in run_contracts("pathloss", MyPathloss): print(r)

Every parameter set in ``card.examples`` is tested in addition to the defaults.

PT-BR: Testes de contrato: invariantes que todo componente de um kind deve satisfazer.

Um *contrato* é uma função ``check(env) -> None`` que levanta ``AssertionError`` em caso de violação. ``env`` é
um :class:`ContractEnv` que constrói instâncias novas e reiniciadas do componente sob teste. Os contratos são
registrados por kind com :func:`contract`; falhas com ``severity="required"`` fazem :func:`assert_contracts`
falhar, as ``"recommended"`` são apenas reportadas.

Uso: ver o exemplo acima. Todo conjunto de parâmetros em ``card.examples`` é testado além dos valores padrão.
"""

from __future__ import annotations

from vektorran.testing.contracts.base import (
    Check,
    ContractEnv,
    ContractResult,
    Severity,
    assert_contracts,
    contract,
    contracts_for,
    run_contracts,
    scheduler_fixture,
)

# BEGIN BEAM MANAGEMENT / PT: INÍCIO GESTÃO DE FEIXES
from vektorran.testing.contracts.beam import (
    beam_scheduler_deterministic,
    beam_scheduler_idle_without_demand,
    beam_scheduler_no_starvation,
    beam_scheduler_serves_demand,
    beam_scheduler_shapes,
)

# END BEAM MANAGEMENT / PT: FIM GESTÃO DE FEIXES
from vektorran.testing.contracts.link import (
    bler_range_monotonic_and_decode,
    effective_sinr_bounds,
    harq_process_flow,
    la_outputs,
    scheduler_buffer_aware,
    scheduler_deterministic,
    scheduler_idle_without_data,
    scheduler_only_eligible_ues,
    scheduler_owner_served_by_cell,
    scheduler_retx_served_first,
    scheduler_shapes,
    scheduler_work_conserving,
)

# BEGIN O-RAN / PT: INÍCIO O-RAN
from vektorran.testing.contracts.oran import xapp_controls_valid, xapp_deterministic, xapp_period_near_rt

# END O-RAN / PT: FIM O-RAN
from vektorran.testing.contracts.radio import (
    antenna_shape_and_boresight,
    card_and_params,
    csi_report_shapes_deterministic,
    deployment_deterministic,
    deployment_shapes,
    fading_matrix_shapes,
    fading_shape_nonnegative_deterministic,
    fading_unit_mean_power,
    los_nonincreasing_with_distance,
    los_probability_range,
    mobility_shapes_deterministic,
    pathloss_increases_with_frequency,
    pathloss_monotonic_in_distance,
    pathloss_nlos_not_below_los,
    pathloss_shape_finite_positive,
    precoder_unit_columns,
    shadowing_shape_deterministic,
)

# BEGIN RIS (v1.8) / PT: INÍCIO RIS (v1.8)
from vektorran.testing.contracts.ris import (
    ris_control_deterministic,
    ris_control_idle_when_unchanged,
    ris_control_shapes_finite,
)

# END RIS / PT: FIM RIS
# BEGIN SLICING / PT: INÍCIO FATIAMENTO
from vektorran.testing.contracts.slicing import slice_budget_deterministic, slice_budget_valid

# END SLICING / PT: FIM FATIAMENTO
from vektorran.testing.contracts.system import (
    action_materializes,
    association_picks_dominant_cell,
    association_valid,
    bsr_known_buffer,
    csi_predictor_constant_and_fresh,
    csi_predictor_forget_and_scalar_target,
    csi_predictor_shapes_deterministic,
    duplex_flags_consistent,
    handover_state,
    metric_summary,
    observation_in_space,
    reward_is_finite,
    traffic_queue_invariants,
    ul_power_capped_monotone,
)

__all__ = [
    "Check",
    "ContractEnv",
    "ContractResult",
    "Severity",
    "action_materializes",
    "antenna_shape_and_boresight",
    "assert_contracts",
    "association_picks_dominant_cell",
    "association_valid",
    "beam_scheduler_deterministic",
    "beam_scheduler_idle_without_demand",
    "beam_scheduler_no_starvation",
    "beam_scheduler_serves_demand",
    "beam_scheduler_shapes",
    "bler_range_monotonic_and_decode",
    "bsr_known_buffer",
    "card_and_params",
    "contract",
    "contracts_for",
    "csi_predictor_constant_and_fresh",
    "csi_predictor_forget_and_scalar_target",
    "csi_predictor_shapes_deterministic",
    "csi_report_shapes_deterministic",
    "deployment_deterministic",
    "deployment_shapes",
    "duplex_flags_consistent",
    "effective_sinr_bounds",
    "fading_matrix_shapes",
    "fading_shape_nonnegative_deterministic",
    "fading_unit_mean_power",
    "handover_state",
    "harq_process_flow",
    "la_outputs",
    "los_nonincreasing_with_distance",
    "los_probability_range",
    "metric_summary",
    "mobility_shapes_deterministic",
    "observation_in_space",
    "pathloss_increases_with_frequency",
    "pathloss_monotonic_in_distance",
    "pathloss_nlos_not_below_los",
    "pathloss_shape_finite_positive",
    "precoder_unit_columns",
    "reward_is_finite",
    "ris_control_deterministic",
    "ris_control_idle_when_unchanged",
    "ris_control_shapes_finite",
    "run_contracts",
    "scheduler_buffer_aware",
    "scheduler_deterministic",
    "scheduler_fixture",
    "scheduler_idle_without_data",
    "scheduler_only_eligible_ues",
    "scheduler_owner_served_by_cell",
    "scheduler_retx_served_first",
    "scheduler_shapes",
    "scheduler_work_conserving",
    "shadowing_shape_deterministic",
    "slice_budget_deterministic",
    "slice_budget_valid",
    "traffic_queue_invariants",
    "ul_power_capped_monotone",
    "xapp_controls_valid",
    "xapp_deterministic",
    "xapp_period_near_rt",
]
