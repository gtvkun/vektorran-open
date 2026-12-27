"""Deterministic offline LLM backend for tests, CI and tutorials (no network, no key).

:class:`MockClient` answers from the task marker of the prompt (``TASK: scheduler_metric`` /
``TASK: reward_term``): first the canned programs in order, then *mutations* of the first program found in
the prompt (every float literal multiplied by a factor drawn from a seeded generator). With the same seed
and the same prompts it always returns the same text. ``programs=`` replaces the canned list (e.g. a
hostile candidate in the sandbox tests).

PT-BR: Backend de LLM offline e determinístico para testes, CI e tutoriais (sem rede, sem chave).

:class:`MockClient` responde a partir do marcador de tarefa do prompt (``TASK: scheduler_metric`` /
``TASK: reward_term``): primeiro os programas prontos em ordem, depois *mutações* do primeiro programa encontrado
no prompt (todo literal float multiplicado por um fator sorteado de um gerador com semente). Com a mesma semente e
os mesmos prompts retorna sempre o mesmo texto. ``programs=`` substitui a lista pronta (p.ex. um candidato hostil
nos testes do sandbox).
"""

from __future__ import annotations

import io
import re
import tokenize
from collections.abc import Mapping, Sequence

import numpy as np

from vektorran.llm.client import LLMResponse

__all__ = ["CANNED_REWARDS", "CANNED_SCHEDULERS", "MockClient"]

CANNED_SCHEDULERS: tuple[str, ...] = (
    '''import numpy as np


def metric(v):
    """Generalized PF: favour the rate a bit more than the average (alpha=1.0, beta=0.8)."""
    return v.rate_rb_bps / (v.avg_tput_bps[:, None] + 1.0) ** 0.8
''',
    '''import numpy as np


def metric(v):
    """PF with a fairness push: stronger penalty on the average throughput (beta=1.5)."""
    return v.rate_rb_bps / (v.avg_tput_bps[:, None] + 1.0) ** 1.5
''',
    '''import numpy as np


def metric(v):
    """PF boosted by the head-of-line delay relative to the delay budget."""
    pf = v.rate_rb_bps / (v.avg_tput_bps[:, None] + 1.0)
    urgency = 1.0 + 2.0 * np.clip(v.hol_delay_s / np.maximum(v.pdb_s, 1e-3), 0.0, 4.0)
    return pf * urgency[:, None]
''',
)

CANNED_REWARDS: tuple[str, ...] = (
    '''import numpy as np
from vektorran.rl.extend import CellRewardTerm


class Reward(CellRewardTerm):
    """Cell throughput as a fraction of the slot capacity."""

    def value(self, s):
        return float(np.sum(s.served_bits) / max(s.capacity_bits, 1.0))
''',
    '''import numpy as np
from vektorran.rl.extend import CellRewardTerm


class Reward(CellRewardTerm):
    """Proportional-fair utility increment plus a small throughput term."""

    def value(self, s):
        if s.n == 0:
            return 0.0
        du = np.log(s.avg_tput_after_bps + 1000.0) - np.log(s.avg_tput_before_bps + 1000.0)
        thr = np.sum(s.served_bits) / max(s.capacity_bits, 1.0)
        return float(50.0 * np.sum(du) + 0.5 * thr)
''',
)

_TASKS = {"scheduler_metric": CANNED_SCHEDULERS, "reward_term": CANNED_REWARDS}
_FLOAT = re.compile(r"(?<![\w.])(\d+\.\d+)(?![\w.])")


def _first_program(prompt: str) -> str | None:
    """Source of the first program inside the ``<data>`` section of a prompt (``None`` if empty).

    PT-BR: Código do primeiro programa dentro da seção ``<data>`` de um prompt (``None`` se vazia).
    """
    m = re.search(r"<data>\n(.*?)\n</data>", prompt, re.DOTALL)
    if not m or m.group(1).startswith("(none"):
        return None
    body = m.group(1)
    chunks = re.split(r"\n(?=# metric_v\d+:)", body)
    best = chunks[-1]  # parents are sorted worst to best / PT: pais ordenados do pior ao melhor
    lines = [ln for ln in best.splitlines() if not ln.startswith("# metric_v")]
    src = "\n".join(lines).split("\n\nReward reflection")[0]
    return src.strip() + "\n" if src.strip() else None


class MockClient:
    """Offline, deterministic :class:`~vektorran.llm.client.LLMClient` (see module docstring).

    PT-BR: :class:`~vektorran.llm.client.LLMClient` offline e determinístico (ver a docstring do módulo).
    """

    def __init__(self, seed: int = 0, programs: Sequence[str] | Mapping[str, Sequence[str]] | None = None):
        self.seed = int(seed)
        self.name = "mock:offline"
        self.calls = 0
        self._served: dict[str, int] = {}
        if programs is None:
            self._programs = {k: list(v) for k, v in _TASKS.items()}
        elif isinstance(programs, Mapping):
            self._programs = {k: list(programs.get(k, ())) for k in _TASKS}
        else:
            self._programs = {k: list(programs) for k in _TASKS}

    def _task(self, prompt: str) -> str:
        m = re.match(r"\s*TASK:\s*(\w+)", prompt)
        return m.group(1) if m and m.group(1) in _TASKS else "scheduler_metric"

    def _mutate(self, src: str) -> str:
        rng = np.random.default_rng([self.seed, self.calls])

        def repl(m: re.Match[str]) -> str:
            x = float(m.group(1))
            return f"{x * float(rng.uniform(0.6, 1.4)):.4g}" if x != 0.0 else m.group(1)

        # only numeric literals of the code (not those inside strings/docstrings) are perturbed
        # PT: apenas literais numéricos do código (não os de dentro de strings/docstrings) são perturbados
        try:
            toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
        except (tokenize.TokenError, SyntaxError):
            return _FLOAT.sub(repl, src)
        out = []
        for t in toks:
            if t.type == tokenize.NUMBER and _FLOAT.fullmatch(t.string):
                t = t._replace(string=_FLOAT.sub(repl, t.string))
            out.append(t)
        return tokenize.untokenize(out)

    def complete(self, system: str, prompt: str, *, max_tokens: int = 8000) -> LLMResponse:
        task = self._task(prompt)
        self.calls += 1
        i = self._served.get(task, 0)
        self._served[task] = i + 1
        canned = self._programs.get(task, [])
        if i < len(canned):
            code = canned[i]
        else:
            parent = _first_program(prompt)
            code = self._mutate(parent) if parent else (canned[0] if canned else "")
        text = f"Proposal {self.calls} (mock, offline).\n\n```python\n{code.rstrip()}\n```\n"
        return LLMResponse(
            text=text,
            input_tokens=(len(system) + len(prompt)) // 4,
            output_tokens=min(len(text) // 4, int(max_tokens)),
            model="mock",
        )
