"""GUI backend: everything the graphical interface does, without any GUI toolkit.

The Panel app (:mod:`vektorran.gui.app`) is a thin layer over these functions, so they
are unit-tested directly and can also be used from notebooks or other front ends.

Sections
--------
* **Catalog** — :func:`list_components`, :func:`component_detail`, :func:`list_scenarios`,
  :func:`scenario_tree`.
* **Widget specs** — :func:`widget_specs` turns a pydantic ``Params`` (or config section)
  model into a list of :class:`WidgetSpec` (type, default, bounds, unit, options).
* **Scenario drafts** — :func:`editor_state` (values of a base scenario),
  :func:`make_child` (minimal ``extends`` child from edited values), :func:`validate_child`,
  :func:`child_yaml`, :func:`save_scenario`.
* **New component** — :func:`create_component` (wraps ``vektor new``'s scaffold),
  :func:`test_component` (contract tests + smoke run), :func:`run_pytest`.
* **Runs** — :class:`RunJob` (background thread, progress, cancel, live snapshot, layout).
* **Compare** — :func:`compare_schedulers` (same scenario and seed = common random numbers),
  :func:`compare_to_csv`.
* **Results** — :func:`load_results`, :func:`results_curves`, :func:`list_saved_results`.
* **O-RAN** — :func:`oran_overrides` (enable the near-RT RIC of a run with chosen xApps, node scope and conflict
  policy), :func:`e2_nodes`, :func:`ric_log` and :func:`ric_rows` (RIC log of a finished run).
* :class:`Task` — generic cancellable background task with progress.

PT-BR: Backend da GUI: tudo o que a interface gráfica faz, sem nenhum toolkit gráfico.

A aplicação Panel (:mod:`vektorran.gui.app`) é uma camada fina sobre estas funções; por isso, elas são testadas
diretamente e também podem ser usadas em notebooks ou em outras interfaces (front-ends).

Seções:

* **Catálogo** — :func:`list_components`, :func:`component_detail`, :func:`list_scenarios`,
  :func:`scenario_tree`.
* **Especificações de widgets** — :func:`widget_specs` transforma um modelo pydantic ``Params`` (ou de uma seção
  da configuração) em uma lista de :class:`WidgetSpec` (tipo, valor padrão, limites, unidade, opções).
* **Rascunhos de cenário** — :func:`editor_state` (valores de um cenário base), :func:`make_child` (filho
  ``extends`` mínimo a partir dos valores editados), :func:`validate_child`, :func:`child_yaml`,
  :func:`save_scenario`.
* **Novo componente** — :func:`create_component` (encapsula o gerador de esqueleto do ``vektor new``),
  :func:`test_component` (testes de contrato + execução rápida de verificação, smoke), :func:`run_pytest`.
* **Execuções** — :class:`RunJob` (thread em segundo plano, progresso, cancelamento, estado ao vivo,
  posicionamento).
* **Comparação** — :func:`compare_schedulers` (mesmo cenário e mesma semente = números aleatórios comuns),
  :func:`compare_to_csv`.
* **Resultados** — :func:`load_results`, :func:`results_curves`, :func:`list_saved_results`.
* **O-RAN** — :func:`oran_overrides` (habilita o RIC near-RT de uma execução com os xApps, o escopo de nós e a
  política de conflito escolhidos), :func:`e2_nodes`, :func:`ric_log` e :func:`ric_rows` (log do RIC de uma
  execução concluída).
* :class:`Task` — tarefa genérica cancelável em segundo plano com progresso.
"""

from __future__ import annotations

# The app uses ``be.registry``.
# PT: O app usa ``be.registry``.
from vektorran.core import registry as registry
from vektorran.gui.backend.catalog import (
    card_dict,
    catalog_counts,
    component_lineage,
    component_names,
    component_source_file,
    kinds_with_components,
    list_components,
    list_scenarios,
    plugin_file_for,
    scenario_tree,
)
from vektorran.gui.backend.common import (
    DERIVED_FIELDS,
    OPTIONAL_COMPONENTS,
    SCALAR_SECTIONS,
    STATUS_ORDER,
    default_workspace,
    ecdf,
    ensure_workspace,
    get_path,
    timestamp,
)
from vektorran.gui.backend.compare import CompareResult, compare_schedulers, compare_to_csv
from vektorran.gui.backend.components import create_component, import_component_file, run_pytest, test_component
from vektorran.gui.backend.drafts import (
    base_config,
    child_yaml,
    editor_state,
    load_scenario_file,
    make_child,
    resolve_ref,
    save_scenario,
    validate_child,
)
from vektorran.gui.backend.oran import (
    CONFLICT_POLICIES,
    NODE_SCOPES,
    RIC_COLUMNS,
    RIC_MAX_ROWS,
    control_text,
    e2_nodes,
    oran_overrides,
    ric_log,
    ric_rows,
    xapp_names,
)
from vektorran.gui.backend.results import list_saved_results, load_results, provenance_overview, results_curves
from vektorran.gui.backend.tasks import Cancelled, RunJob, Task, layout_dict
from vektorran.gui.backend.widgets import (
    WidgetSpec,
    component_widget_specs,
    section_widget_specs,
    validate_params,
    widget_specs,
)

__all__ = [
    "CONFLICT_POLICIES",
    "DERIVED_FIELDS",
    "NODE_SCOPES",
    "OPTIONAL_COMPONENTS",
    "RIC_COLUMNS",
    "RIC_MAX_ROWS",
    "SCALAR_SECTIONS",
    "STATUS_ORDER",
    "Cancelled",
    "CompareResult",
    "RunJob",
    "Task",
    "WidgetSpec",
    "base_config",
    "card_dict",
    "catalog_counts",
    "child_yaml",
    "compare_schedulers",
    "compare_to_csv",
    "component_lineage",
    "component_names",
    "component_source_file",
    "component_widget_specs",
    "control_text",
    "create_component",
    "default_workspace",
    "e2_nodes",
    "ecdf",
    "editor_state",
    "ensure_workspace",
    "get_path",
    "import_component_file",
    "kinds_with_components",
    "layout_dict",
    "list_components",
    "list_saved_results",
    "list_scenarios",
    "load_results",
    "load_scenario_file",
    "make_child",
    "oran_overrides",
    "plugin_file_for",
    "provenance_overview",
    "resolve_ref",
    "results_curves",
    "ric_log",
    "ric_rows",
    "run_pytest",
    "save_scenario",
    "scenario_tree",
    "section_widget_specs",
    "test_component",
    "timestamp",
    "validate_child",
    "validate_params",
    "widget_specs",
    "xapp_names",
]
