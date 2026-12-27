"""``vektor new drl-scheduler <name>``: a standalone project to develop your own DRL scheduler.

The project (templates in ``cli/templates/drl_scheduler``) works right after generation:
``pytest tests`` runs the contract tests and ``python train.py --quick`` trains a tiny agent
end to end. See the generated ``README.md``.

PT-BR: ``vektor new drl-scheduler <nome>``: um projeto independente para desenvolver o seu
próprio escalonador DRL. O projeto (modelos em ``cli/templates/drl_scheduler``) funciona logo
após a geração: ``pytest tests`` executa os testes de contrato e ``python train.py --quick`` treina
um agente pequeno de ponta a ponta. Veja o ``README.md`` gerado.
"""

from __future__ import annotations

import re
from importlib import resources
from pathlib import Path

__all__ = ["DRL_BENCHES", "generate_drl_project"]

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")

#: Single-agent benchmark scenarios a project can extend.
#: PT-BR: Cenários de benchmark de agente único que um projeto pode estender.
DRL_BENCHES = (
    "bench_fullbuffer_7_v2",
    "bench_qos_mixed_v2",
    "bench_mobility_v2",
    "bench_fullbuffer_7",
    "bench_qos_mixed",
    "bench_mobility",
)

_FILES = (
    "env.yaml",
    "observation.py",
    "reward.py",
    "action.py",
    "agent.py",
    "train.py",
    "evaluate.py",
    "export_onnx.py",
    "tests/test_contracts.py",
    "README.md",
    "README.pt-BR.md",
)

_GITIGNORE = "runs/\neval/\n*.onnx\n*.onnx.json\n__pycache__/\n.pytest_cache/\n"


def _camel(name: str) -> str:
    return "".join(p.capitalize() for p in name.split("_"))


def generate_drl_project(
    name: str,
    directory: str | Path = ".",
    bench: str = "bench_fullbuffer_7_v2",
    author: str = "",
    force: bool = False,
) -> Path:
    """Write the project folder ``directory/name`` and return its path.

    PT-BR: Escreve a pasta do projeto ``directory/name`` e retorna o seu caminho.
    """
    if not _NAME_RE.match(name):
        raise ValueError(f"invalid name {name!r}: use lowercase letters, digits and _ (start with a letter)")
    if bench not in DRL_BENCHES:
        raise ValueError(f"bench must be one of {', '.join(DRL_BENCHES)} (single-agent benchmarks)")
    root = Path(directory) / name
    if root.exists() and any(root.iterdir()) and not force:
        raise FileExistsError(f"{root} exists and is not empty (use --force to overwrite)")
    subs = {"{{name}}": name, "{{Name}}": _camel(name), "{{bench}}": bench, "{{author}}": author or "you"}
    tmpl = resources.files("vektorran.cli") / "templates" / "drl_scheduler"
    for rel in _FILES:
        text = (tmpl / f"{rel}.tmpl").read_text(encoding="utf-8")
        for k, v in subs.items():
            text = text.replace(k, v)
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text, encoding="utf-8")
    (root / ".gitignore").write_text(_GITIGNORE, encoding="utf-8")
    return root
