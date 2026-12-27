"""LLM-assisted design loops (``docs/specs/llm_design.md``; CLI ``vektor llm``).

* :mod:`vektorran.llm.evolve` — FunSearch-style evolution of scheduling metrics (``evolve-scheduler``).
* :mod:`vektorran.llm.reward` — Eureka-style reward design for DRL schedulers (``design-reward``).
* :mod:`vektorran.llm.client` — provider abstraction (``anthropic``, OpenAI-compatible, offline ``mock``)
  and budgets.
* :mod:`vektorran.llm.program` — the API that evolved programs use (the only submodule generated code may
  import).
* :mod:`vektorran.llm.db` — SQLite database of programs, scores and lineage (resume, export).

Generated code is never imported in the calling process: it only runs in
:func:`vektorran.mcp.sandbox.run_sandboxed` (threat model: ``docs/mcp.md#threat-model``). Importing this
package is cheap (no SDK, no simulator); submodules load what they need.

PT-BR: Laços de projeto assistidos por LLM (``docs/specs/llm_design.md``; CLI ``vektor llm``).

* :mod:`vektorran.llm.evolve` — evolução de métricas de escalonamento no estilo FunSearch (``evolve-scheduler``).
* :mod:`vektorran.llm.reward` — projeto de recompensa no estilo Eureka para escalonadores DRL (``design-reward``).
* :mod:`vektorran.llm.client` — abstração de provedores (``anthropic``, compatível com OpenAI, ``mock`` offline) e
  orçamentos.
* :mod:`vektorran.llm.program` — a API que os programas evoluídos usam (o único submódulo que código gerado pode
  importar).
* :mod:`vektorran.llm.db` — banco SQLite de programas, notas e linhagem (retomada, exportação).

Código gerado nunca é importado no processo chamador: ele é executado apenas em
:func:`vektorran.mcp.sandbox.run_sandboxed` (modelo de ameaça: ``docs/mcp.md#threat-model``). Importar este pacote é
barato (sem SDK, sem simulador); os submódulos carregam o que precisam.
"""
