"""Reusable study API (multi-seed runs, comparisons, sweeps) behind ``vektor`` and the MCP server.

from vektorran.studies import compare
res = compare("minimal", ["pf", "rr"], seeds=5, slots=200, workers=4)
print(res.to_markdown(["mean_ue_tput_mbps", "jain_index"]))
ds = res.dataset()          # xarray, dims (variant, seed)

PT-BR: API de estudos reutilizável (execuções com várias sementes, comparações, varreduras) por trás do ``vektor`` e do
servidor MCP. Exemplo de uso acima.
"""

from vektorran.studies.names import (
    StudyError,
    aliases,
    did_you_mean,
    find_component,
    resolve_component,
    resolve_scenario,
)
from vektorran.studies.runner import (
    StudyResult,
    Variant,
    compare,
    execute_job,
    make_jobs,
    parse_grid,
    parse_sets,
    prepare_config,
    run_jobs,
    run_many,
    run_study,
    sweep,
    variants_from_grid,
    variants_from_schedulers,
)
from vektorran.studies.stats import fmt_ci, mean_ci

__all__ = [
    "StudyError",
    "StudyResult",
    "Variant",
    "aliases",
    "compare",
    "did_you_mean",
    "execute_job",
    "find_component",
    "fmt_ci",
    "make_jobs",
    "mean_ci",
    "parse_grid",
    "parse_sets",
    "prepare_config",
    "resolve_component",
    "resolve_scenario",
    "run_jobs",
    "run_many",
    "run_study",
    "sweep",
    "variants_from_grid",
    "variants_from_schedulers",
]
