"""Translations of the GUI: English (default) and Brazilian Portuguese.

:func:`t` looks a key up in the catalogue of a language (``en`` or ``pt``; ``pt-BR`` / ``pt_BR`` are aliases) and
formats it with ``str.format``. A key missing from the Portuguese catalogue falls back to English, and an unknown key
is returned as is. The language of a GUI session comes from, in this order: the URL query ``?lang=``, the ``lang``
argument of ``build_app`` / ``serve`` (``vektor gui --lang``), the ``VEKTOR_LANG`` environment variable and finally
English. Only user-visible text is translated: config keys, component names, YAML content and identifiers stay as
they are. This module has no dependencies (it never imports Panel).

PT-BR: Traduções da GUI: inglês (padrão) e português do Brasil.

A função :func:`t` busca uma chave no catálogo de um idioma (``en`` ou ``pt``; ``pt-BR`` e ``pt_BR`` são aceitos
como sinônimos) e a formata com ``str.format``. Quando a chave não existe no catálogo em português, usa-se o texto
em inglês; uma chave desconhecida é devolvida sem alteração. O idioma de uma sessão da GUI é definido, nesta ordem
de prioridade, pela query de URL ``?lang=``, pelo argumento ``lang`` de ``build_app`` / ``serve``
(``vektor gui --lang``), pela variável de ambiente ``VEKTOR_LANG`` e, na ausência de todos, pelo inglês. Traduz-se
apenas o texto exibido ao usuário: chaves de configuração, nomes de componentes, conteúdo YAML e identificadores
permanecem inalterados. Este módulo não tem dependências (nunca importa o Panel).
"""

from __future__ import annotations

import os
import string
from typing import Any

DEFAULT_LANG = "en"
LANGS = ("en", "pt")
#: Label of each language in the header selector. PT: rótulo de cada idioma no seletor do cabeçalho.
LANG_LABELS = {"en": "EN", "pt": "PT-BR"}
ENV_VAR = "VEKTOR_LANG"

_ALIASES = {
    "en": "en",
    "en-us": "en",
    "en-gb": "en",
    "english": "en",
    "pt": "pt",
    "pt-br": "pt",
    "ptbr": "pt",
    "portuguese": "pt",
    "portugues": "pt",
    "português": "pt",
}


def normalize_lang(code: Any) -> str | None:
    """Canonical language code (``"en"`` / ``"pt"``) of ``code``, or ``None`` if it is empty or unknown.

    Accepts ``bytes`` (as found in ``pn.state.session_args``), any case, and ``_`` or ``-`` separators
    (``pt_BR``, ``pt-BR``, ``en_US`` ...).

    PT-BR: Código canônico de idioma (``"en"`` / ``"pt"``) correspondente a ``code``, ou ``None`` se ``code`` for
    vazio ou desconhecido. Aceita ``bytes`` (formato de ``pn.state.session_args``), qualquer combinação de
    maiúsculas e minúsculas e os separadores ``_`` ou ``-`` (``pt_BR``, ``pt-BR``, ``en_US`` ...).
    """
    if code is None:
        return None
    if isinstance(code, bytes | bytearray):
        code = code.decode("utf-8", "replace")
    s = str(code).strip().lower().replace("_", "-")
    if not s:
        return None
    if s in _ALIASES:
        return _ALIASES[s]
    # "pt-PT.UTF-8" -> "pt", "en-AU" -> "en"
    # PT: "pt-PT.UTF-8" -> "pt", "en-AU" -> "en"
    base = s.split(".")[0].split("-")[0]
    return base if base in LANGS else None


def resolve_lang(*candidates: Any) -> str:
    """First valid language among ``candidates``, else ``$VEKTOR_LANG``, else English.

    PT-BR: Primeiro idioma válido entre ``candidates``; na falta dele, ``$VEKTOR_LANG``; por fim, o inglês.
    """
    for c in (*candidates, os.environ.get(ENV_VAR)):
        code = normalize_lang(c)
        if code is not None:
            return code
    return DEFAULT_LANG


def default_lang() -> str:
    """Process-wide default language (``$VEKTOR_LANG`` or English).

    PT-BR: Idioma padrão do processo (``$VEKTOR_LANG`` ou, na ausência dela, o inglês).
    """
    return resolve_lang()


def t(key: str, lang: str | None = None, **fmt: Any) -> str:
    """Text of ``key`` in ``lang`` (default :func:`default_lang`), formatted with ``fmt``.

    A key missing in Portuguese falls back to English; an unknown key is returned unchanged.

    PT-BR: Texto de ``key`` no idioma ``lang`` (padrão: :func:`default_lang`), formatado com ``fmt``.
    Uma chave ausente em português recai no texto em inglês; uma chave desconhecida é devolvida sem alteração.
    """
    code = normalize_lang(lang) or default_lang()
    text = CATALOGUES[code].get(key)
    if text is None:
        text = EN.get(key, key)
    return text.format(**fmt) if fmt else text


def localized(en: str, pt: str | None, lang: str | None = None) -> str:
    """``pt`` when ``lang`` resolves to Portuguese and ``pt`` is non-empty, else ``en``.

    Used for texts that live in component cards and scenario files (``summary_pt``, ``description_pt``).

    PT-BR: Devolve ``pt`` quando ``lang`` resolve para português e ``pt`` não está vazio; caso contrário, ``en``.
    Usado nos textos que vêm das fichas de componentes e dos arquivos de cenário (``summary_pt``,
    ``description_pt``).
    """
    code = normalize_lang(lang) or default_lang()
    return pt if code == "pt" and pt else en


def placeholders(text: str) -> set[tuple[str, str]]:
    """``{(field, format_spec)}`` of a catalogue text (used by the parity tests).

    PT-BR: Conjunto ``{(campo, format_spec)}`` de um texto do catálogo (usado nos testes de paridade).
    """
    return {(f, spec or "") for _lit, f, spec, _conv in string.Formatter().parse(text) if f is not None}


# ============================================================================ English / inglês
EN: dict[str, str] = {
    # header and tabs
    # PT: cabeçalho e abas
    "app.subtitle": "open 5G/6G system-level simulator",
    "app.workspace": "Workspace: `{path}` (scenarios, components, results)",
    "app.language": "Language:",
    "app.workspace_chip": "Workspace",
    "app.workspace_title": "Workspace: {path} (scenarios, components, results)",
    "empty.run": "Run a simulation to see plots",
    "empty.run_hint": "Pick a scenario above and press Run.",
    "empty.compare": "Compare schedulers to see the results",
    "empty.compare_hint": "The table and the CDFs appear here when the comparison ends.",
    "empty.results": "Load a saved result to see it here",
    "empty.results_hint": "Pick one from the list or enter the path of a results folder.",
    "tab.catalog": "Catalog",
    "tab.editor": "Scenario editor",
    "tab.new": "New component",
    "tab.run": "Run",
    "tab.compare": "Compare",
    "tab.results": "Results",
    "tab.training": "Training monitor",
    # shared
    # PT: textos compartilhados
    "common.none": "(none)",
    "common.empty_none": "empty = None",
    "common.workspace_suffix": "(workspace)",
    "common.scenario": "Scenario",
    "common.cancel": "Cancel",
    "common.seed_empty": "Seed (empty = scenario)",
    "common.lineage": "lineage: {lineage}",
    "common.ue_tput_cdf": "UE throughput CDF",
    "common.sinr_cdf": "SINR CDF",
    "common.effective": "effective",
    "common.saved_path": "Saved `{path}`",
    "common.saved": "Saved.",
    "status.validated": "validated",
    "status.tested": "tested",
    "status.experimental": "experimental",
    "origin.catalog": "catalog",
    "origin.workspace": "workspace",
    "state.idle": "idle",
    "state.building": "building",
    "state.running": "running",
    "state.done": "done",
    "state.cancelled": "cancelled",
    "state.error": "error",
    # table column headers (``table.<column>``)
    # PT: cabeçalhos de colunas de tabelas (``table.<coluna>``)
    "table.metric": "metric",
    "table.value": "value",
    "table.check": "check",
    "table.status": "status",
    "table.severity": "severity",
    "table.message": "message",
    "table.params": "params",
    "table.path": "path",
    "table.ref": "component",
    "table.version": "version",
    "table.parent": "parent",
    # component card
    # PT: ficha de componente
    "card.th_param": "param",
    "card.th_type": "type",
    "card.th_default": "default",
    "card.th_unit": "unit",
    "card.th_range": "range",
    "card.th_description": "description",
    "card.no_params": "no parameters",
    "card.no_refs": "none",
    "card.installed": "installed",
    "card.not_installed": "not installed",
    "card.needs_extra": "needs extra [{extra}] ({status})",
    "card.author": "author: {author}",
    "card.params_and_refs": "parameters ({n}) and references",
    "card.references": "References",
    "card.class_path": "Class path:",
    # layout plot
    # PT: gráfico de posicionamento
    "layout.title": "Layout (cells, UEs, serving links)",
    "layout.ue": "UE",
    "layout.cell": "cell",
    "layout.serving": "serving",
    # catalog tab
    # PT: aba de catálogo
    "cat.kind": "Kind",
    "cat.all": "(all)",
    "cat.status": "Status",
    "cat.search": "Search",
    "cat.search_ph": "name, summary, reference, parameter ...",
    "cat.component": "Component",
    "cat.derive": "Derive new component from it",
    "cat.use_scenario": "Use as base in the editor",
    "cat.inheritance": "#### Inheritance (`extends`)",
    "cat.components": "Components",
    "cat.scenarios": "Scenarios",
    "cat.count": "**{n}** component(s)",
    "cat.scn_details": "deployment {deployment} &middot; scheduler {scheduler} &middot; traffic {traffic}",
    # editor tab
    # PT: aba do editor
    "ed.base": "Base scenario (extends)",
    "ed.name": "New scenario name",
    "ed.description": "Description",
    "ed.preview": "Validate + preview",
    "ed.save": "Save as new scenario",
    "ed.save_run": "Save and open in Run",
    "ed.help": "Pick components per kind and edit parameters; only the values that differ from the base are "
    "written to the new YAML (`extends: <base>`).",
    "ed.cannot_load": "cannot load base: {error}",
    "ed.base_lineage": "Base lineage: {lineage}",
    "ed.defaults": "(defaults)",
    "ed.invalid_input": "**Invalid input**",
    "ed.validation_errors": "**Validation errors**",
    "ed.valid": "Valid: {name} ({lineage}), {n_rb} RBs, scheduler {scheduler}",
    # new-component tab
    # PT: aba de novo componente
    "new.base": "Base component (--from)",
    "new.name": "New name (lower_snake_case)",
    "new.folder": "Folder",
    "new.create": "Create (vektor new)",
    "new.save": "Save edits",
    "new.test": "Run contract tests + smoke run",
    "new.pytest": "Run generated pytest",
    "new.help": "Derive a new component from an existing one: the scaffold of `vektor new` writes the module "
    "(class deriving from the base + card), a contract test and an example scenario. Edit the code here "
    "or in your editor, then run the contract tests.",
    "new.created": "Created `{path}`",
    "new.create_first": "Create a component first.",
    "new.counts": "{passed} passed, {failed} failed, {warnings} warnings",
    "new.smoke": "Smoke run: {message}",
    "new.registered": "The component is registered in this session: it appears in the catalog and the editor. "
    "Compare it with its base in the Compare tab (scenario `{path}`).",
    "new.pytest_passed": "pytest passed",
    "new.pytest_failed": "pytest failed",
    # run tab
    # PT: aba de execução
    "run.slots": "Slots (empty = scenario)",
    "run.sched_override": "Scheduler override",
    "run.scenario_default": "(scenario)",
    "run.save": "Save results to workspace",
    "run.run": "Run",
    "run.cell_tput": "Mean cell throughput per slot",
    "run.per_slot": "per slot",
    "run.moving_avg": "moving avg",
    "run.bler": "BLER (NACK ratio of scheduled UEs)",
    "run.wideband_geometry": "wideband (geometry)",
    "run.status": "**{state}** — slot {slot}/{n_slots}",
    "run.finished": "**{state}** in {wall:.1f} s",
    "run.saved_to": "Saved to `{path}`",
    "run.save_failed": "save failed: {error}",
    # O-RAN-style RIC of a run (docs/specs/oran.md §12)
    # PT: RIC no estilo O-RAN de uma execução (docs/specs/oran.md §12)
    "oran.title": "O-RAN near-RT RIC (xApps)",
    "oran.enable": "Run the RIC with these xApps (replaces the scenario's oran: xApps)",
    "oran.node_scope": "E2 nodes",
    "oran.scope.ran": "one node for the RAN",
    "oran.scope.per_gnb": "one node per gNB",
    "oran.conflict": "Conflicts between xApps",
    "oran.conflict.last_wins": "last control wins",
    "oran.conflict.reject": "reject the later control",
    "oran.conflict.priority": "higher priority wins",
    "oran.delay": "Control delay [slots]",
    "oran.on_invalid": "Invalid controls",
    "oran.invalid.drop": "drop and log",
    "oran.invalid.raise": "stop the run",
    "oran.xapp": "xApp",
    "oran.add": "Add xApp",
    "oran.remove": "Remove",
    "oran.nodes": "Show E2 nodes",
    "oran.nodes_list": "**{n} E2 node(s)** — {rows}",
    "oran.no_xapps": "Add at least one xApp, or untick the RIC option.",
    "oran.invalid_setup": "Invalid O-RAN setup: {error}",
    "oran.hint": "With one node per gNB, the parameter `nodes` of an xApp (an id or a list of ids) limits it to "
    "those gNBs; `priority` ranks the xApps when conflicts are resolved by priority.",
    "oran.log": "RIC log",
    "oran.counts": "{reports} reports · {applied} applied · {rejected} rejected · {conflicts} conflicts "
    "(E2 nodes: {scope}; conflicts: {policy})",
    "oran.truncated": "Each list shows at most {n} rows (its first and last ones); the counts are exact.",
    "oran.event.applied": "applied",
    "oran.event.rejected": "rejected",
    "oran.event.conflict": "conflict",
    "oran.detail.conflict": "{resolution} ({policy}) against {holders}: {targets}",
    "oran.detail.conflict_rejected": "conflict with {holders} on {targets} ({policy})",
    "oran.detail.invalid": "invalid control: {error}",
    "table.event": "event",
    "table.report_slot": "report slot",
    "table.apply_slot": "apply slot",
    "table.xapp": "xApp",
    "table.control": "control",
    "table.detail": "detail",
    # compare tab
    # PT: aba de comparação
    "cmp.schedulers": "Schedulers",
    "cmp.compare": "Compare",
    "cmp.sinr_cdf": "Mean effective SINR CDF",
    "cmp.download": "Download CSV",
    "cmp.help": "Same scenario and seed for every scheduler (common random numbers).",
    "cmp.pick_one": "Pick at least one scheduler.",
    "cmp.header": "Scenario **{scenario}**, seed {seed}, {n_slots} slots",
    # results tab
    # PT: aba de resultados
    "res.saved": "Saved results (workspace)",
    "res.path": "... or a folder / results.nc path",
    "res.load": "Load",
    "res.refresh": "Refresh list",
    "res.wideband": "wideband",
    "res.cell_tput": "Mean cell throughput per recorded slot",
    "res.prov_overview": "Provenance (overview)",
    "res.prov_full": "Provenance (full)",
    # plots
    # PT: gráficos
    "plot.slot": "slot",
    # training monitor
    # PT: monitor de treinamento
    "rl.folder": "Runs folder",
    "rl.run": "Run",
    "rl.live": "Live refresh ({seconds:.0f} s)",
    "rl.scan": "Scan",
    "rl.val_title": "Validation return (benchmark reward)",
    "rl.training_step": "training step",
    "rl.episode_return": "episode return",
    "rl.policy": "policy",
    "rl.diff_title": "Policy − PF on validation seeds",
    "rl.delta_return": "Δ return",
    "rl.ep_title": "Training episodes (training reward)",
    "rl.progress_cols": "Progress columns",
    "rl.stats_title": "Algorithm statistics (progress.csv)",
    "rl.row": "row",
    "rl.value": "value",
    "rl.model": "Model",
    "rl.val_seeds": "Validation seeds",
    "rl.evaluate": "Evaluate vs PF",
    "rl.seed": "Seed",
    "rl.inspect": "Inspect decisions",
    "rl.slot": "Slot",
    "rl.heat_title": "Allocation: owner UE slot per RB (white = empty)",
    "rl.scores_title": "Per-UE scores at the selected slot",
    "rl.ue_slot": "UE slot",
    "rl.action": "action a",
    "rl.pf_metric": "PF metric (norm.)",
    "rl.rb_share": "RB share",
    "rl.help": "Learning curves of DRL training runs (`train.py` of a `vektor new drl-scheduler` project). "
    "Validation uses the benchmark reward on validation seeds; the PF line is the reference.",
    "rl.vs_pf_header": "### Current policy vs PF (validation seeds)",
    "rl.inspection_header": "### Decision inspection",
    "rl.no_runs": "no runs under `{root}` (folders with val_curve.csv / progress.csv / monitor.csv)",
    "rl.last_val": "; last validation at step {step}: return {ret:.3f}; best {best:.3f} at step {best_step}",
    "rl.info": "**{name}**: algo `{algo}`, bench `{bench}`{last}",
    "rl.select_model": "select a model",
    "rl.evaluating": "evaluating ...",
    "rl.running": "running ...",
    "rl.error": "error: {error}",
    "rl.inspect_msg": "{n} slots on seed {seed} ({bench}); mean reward {reward:.3f}. Colors = UE slot of the agent "
    "cell; the bar chart shows the agent's action, the PF metric (normalized to max 1) and the share of RBs each UE "
    "got at the selected slot.",
    # backend messages
    # PT: mensagens do backend
    "be.cmp_progress": "{name}: slot {slot}/{n_slots}",
    "be.cmp_done": "done",
    "be.skipped_extra": "skipped: needs extra [{extra}] ({missing})",
    "be.smoke_ok": "{n} slots OK: {summary}",
    "be.timeout": "timeout after {seconds} s",
    "be.not_exist": "{path} does not exist",
    "be.no_results": "no results (results.nc / summary.json / provenance.json) in {path}",
    "be.required": "{path} is required",
    "be.invalid_yaml": "{name}: invalid YAML: {error}",
}

# ============================================================================ Português (Brasil)
PT: dict[str, str] = {
    # header and tabs
    # PT: cabeçalho e abas
    "app.subtitle": "simulador 5G/6G de código aberto em nível de sistema",
    "app.workspace": "Área de trabalho: `{path}` (cenários, componentes e resultados)",
    "app.language": "Idioma:",
    "app.workspace_chip": "Área de trabalho",
    "app.workspace_title": "Área de trabalho: {path} (cenários, componentes e resultados)",
    "empty.run": "Execute uma simulação para ver os gráficos",
    "empty.run_hint": "Escolha um cenário acima e clique em Executar.",
    "empty.compare": "Compare os escalonadores para ver os resultados",
    "empty.compare_hint": "A tabela e as CDFs aparecem aqui ao final da comparação.",
    "empty.results": "Carregue um resultado salvo para visualizá-lo aqui",
    "empty.results_hint": "Escolha um item da lista ou informe o caminho de uma pasta de resultados.",
    "tab.catalog": "Catálogo",
    "tab.editor": "Editor de cenários",
    "tab.new": "Novo componente",
    "tab.run": "Execução",
    "tab.compare": "Comparação",
    "tab.results": "Resultados",
    "tab.training": "Monitor de treinamento",
    # shared
    # PT: textos compartilhados
    "common.none": "(nenhum)",
    "common.empty_none": "vazio = None",
    "common.workspace_suffix": "(área de trabalho)",
    "common.scenario": "Cenário",
    "common.cancel": "Cancelar",
    "common.seed_empty": "Semente (vazio = a do cenário)",
    "common.lineage": "linhagem: {lineage}",
    "common.ue_tput_cdf": "CDF da vazão por UE",
    "common.sinr_cdf": "CDF da SINR",
    "common.effective": "efetiva",
    "common.saved_path": "Salvo em `{path}`",
    "common.saved": "Alterações salvas.",
    "status.validated": "validado",
    "status.tested": "testado",
    "status.experimental": "experimental",
    "origin.catalog": "catálogo",
    "origin.workspace": "área de trabalho",
    "state.idle": "ocioso",
    "state.building": "preparando",
    "state.running": "em execução",
    "state.done": "concluído",
    "state.cancelled": "cancelado",
    "state.error": "erro",
    # table column headers (``table.<column>``)
    # PT: cabeçalhos de colunas de tabelas (``table.<coluna>``)
    "table.metric": "métrica",
    "table.value": "valor",
    "table.check": "verificação",
    "table.status": "status",
    "table.severity": "severidade",
    "table.message": "mensagem",
    "table.params": "parâmetros",
    "table.path": "caminho",
    "table.ref": "componente",
    "table.version": "versão",
    "table.parent": "componente pai",
    # component card
    # PT: ficha de componente
    "card.th_param": "parâmetro",
    "card.th_type": "tipo",
    "card.th_default": "padrão",
    "card.th_unit": "unidade",
    "card.th_range": "faixa",
    "card.th_description": "descrição",
    "card.no_params": "sem parâmetros",
    "card.no_refs": "nenhuma",
    "card.installed": "instalado",
    "card.not_installed": "não instalado",
    "card.needs_extra": "requer o extra [{extra}] ({status})",
    "card.author": "autor: {author}",
    "card.params_and_refs": "parâmetros ({n}) e referências",
    "card.references": "Referências",
    "card.class_path": "Caminho da classe:",
    # layout plot
    # PT: gráfico de posicionamento
    "layout.title": "Posicionamento (células, UEs e enlaces com a célula servidora)",
    "layout.ue": "UE",
    "layout.cell": "célula",
    "layout.serving": "célula servidora",
    # catalog tab
    # PT: aba de catálogo
    "cat.kind": "Tipo",
    "cat.all": "(todos)",
    "cat.status": "Status",
    "cat.search": "Buscar",
    "cat.search_ph": "nome, resumo, referência, parâmetro ...",
    "cat.component": "Componente",
    "cat.derive": "Derivar um novo componente a partir deste",
    "cat.use_scenario": "Usar como base no editor",
    "cat.inheritance": "#### Herança (`extends`)",
    "cat.components": "Componentes",
    "cat.scenarios": "Cenários",
    "cat.count": "**{n}** componente(s)",
    "cat.scn_details": "implantação {deployment} &middot; escalonador {scheduler} &middot; tráfego {traffic}",
    # editor tab
    # PT: aba do editor
    "ed.base": "Cenário base (extends)",
    "ed.name": "Nome do novo cenário",
    "ed.description": "Descrição",
    "ed.preview": "Validar e pré-visualizar",
    "ed.save": "Salvar como novo cenário",
    "ed.save_run": "Salvar e abrir na aba Execução",
    "ed.help": "Escolha os componentes de cada tipo e ajuste os parâmetros. Apenas os valores que diferem da base "
    "são gravados no novo YAML (`extends: <base>`).",
    "ed.cannot_load": "não foi possível carregar o cenário base: {error}",
    "ed.base_lineage": "Linhagem da base: {lineage}",
    "ed.defaults": "(valores padrão)",
    "ed.invalid_input": "**Entrada inválida**",
    "ed.validation_errors": "**Erros de validação**",
    "ed.valid": "Cenário válido: {name} ({lineage}), {n_rb} RBs, escalonador {scheduler}",
    # new-component tab
    # PT: aba de novo componente
    "new.base": "Componente base (--from)",
    "new.name": "Novo nome (lower_snake_case)",
    "new.folder": "Pasta",
    "new.create": "Criar (vektor new)",
    "new.save": "Salvar alterações",
    "new.test": "Executar testes de contrato + execução rápida (smoke)",
    "new.pytest": "Executar o pytest gerado",
    "new.help": "Crie um novo componente derivado de um existente: o gerador do `vektor new` escreve o módulo "
    "(classe derivada da base, com a respectiva ficha), um teste de contrato e um cenário de exemplo. Edite o "
    "código aqui ou no seu editor e, em seguida, execute os testes de contrato.",
    "new.created": "Criado em `{path}`",
    "new.create_first": "Crie um componente antes.",
    "new.counts": "{passed} aprovados, {failed} reprovados, {warnings} avisos",
    "new.smoke": "Execução rápida (smoke): {message}",
    "new.registered": "O componente foi registrado nesta sessão e já aparece no catálogo e no editor. "
    "Compare-o com a sua base na aba Comparação (cenário `{path}`).",
    "new.pytest_passed": "pytest: todos os testes passaram",
    "new.pytest_failed": "pytest: há testes com falha",
    # run tab
    # PT: aba de execução
    "run.slots": "Slots (vazio = os do cenário)",
    "run.sched_override": "Substituir o escalonador",
    "run.scenario_default": "(o do cenário)",
    "run.save": "Salvar os resultados na área de trabalho",
    "run.run": "Executar",
    "run.cell_tput": "Vazão média por célula em cada slot",
    "run.per_slot": "por slot",
    "run.moving_avg": "média móvel",
    "run.bler": "BLER (fração de NACKs dos UEs escalonados)",
    "run.wideband_geometry": "banda larga (geometria)",
    "run.status": "**{state}** — slot {slot}/{n_slots}",
    "run.finished": "**{state}** em {wall:.1f} s",
    "run.saved_to": "Salvo em `{path}`",
    "run.save_failed": "falha ao salvar: {error}",
    "oran.title": "RIC near-RT O-RAN (xApps)",
    "oran.enable": "Executar o RIC com estes xApps (substitui os xApps da seção oran: do cenário)",
    "oran.node_scope": "Nós E2",
    "oran.scope.ran": "um nó para a RAN",
    "oran.scope.per_gnb": "um nó por gNB",
    "oran.conflict": "Conflitos entre xApps",
    "oran.conflict.last_wins": "vale o último controle",
    "oran.conflict.reject": "rejeitar o controle posterior",
    "oran.conflict.priority": "vence a maior prioridade",
    "oran.delay": "Atraso de controle [slots]",
    "oran.on_invalid": "Controles inválidos",
    "oran.invalid.drop": "descartar e registrar",
    "oran.invalid.raise": "interromper a execução",
    "oran.xapp": "xApp",
    "oran.add": "Adicionar xApp",
    "oran.remove": "Remover",
    "oran.nodes": "Mostrar os nós E2",
    "oran.nodes_list": "**{n} nó(s) E2** — {rows}",
    "oran.no_xapps": "Adicione ao menos um xApp ou desmarque a opção do RIC.",
    "oran.invalid_setup": "Configuração O-RAN inválida: {error}",
    "oran.hint": "Com um nó por gNB, o parâmetro `nodes` de um xApp (um id ou uma lista de ids) o restringe a esses "
    "gNBs; `priority` ordena os xApps quando os conflitos são resolvidos por prioridade.",
    "oran.log": "Registro (log) do RIC",
    "oran.counts": "{reports} relatórios · {applied} aplicados · {rejected} rejeitados · {conflicts} conflitos "
    "(nós E2: {scope}; conflitos: {policy})",
    "oran.truncated": "Cada lista exibe no máximo {n} linhas (as primeiras e as últimas); as contagens são exatas.",
    "oran.event.applied": "aplicado",
    "oran.event.rejected": "rejeitado",
    "oran.event.conflict": "conflito",
    "oran.detail.conflict": "{resolution} ({policy}) contra {holders}: {targets}",
    "oran.detail.conflict_rejected": "conflito com {holders} em {targets} ({policy})",
    "oran.detail.invalid": "controle inválido: {error}",
    "table.event": "evento",
    "table.report_slot": "slot do relatório",
    "table.apply_slot": "slot de aplicação",
    "table.xapp": "xApp",
    "table.control": "controle",
    "table.detail": "detalhe",
    # compare tab
    # PT: aba de comparação
    "cmp.schedulers": "Escalonadores",
    "cmp.compare": "Comparar",
    "cmp.sinr_cdf": "CDF da SINR efetiva média",
    "cmp.download": "Baixar CSV",
    "cmp.help": "Mesmo cenário e mesma semente para todos os escalonadores (números aleatórios comuns).",
    "cmp.pick_one": "Escolha ao menos um escalonador.",
    "cmp.header": "Cenário **{scenario}**, semente {seed}, {n_slots} slots",
    # results tab
    # PT: aba de resultados
    "res.saved": "Resultados salvos (área de trabalho)",
    "res.path": "... ou uma pasta / caminho de um results.nc",
    "res.load": "Carregar",
    "res.refresh": "Atualizar lista",
    "res.wideband": "banda larga",
    "res.cell_tput": "Vazão média por célula em cada slot registrado",
    "res.prov_overview": "Proveniência (resumo)",
    "res.prov_full": "Proveniência (completa)",
    # plots
    # PT: gráficos
    "plot.slot": "slot",
    # training monitor
    # PT: monitor de treinamento
    "rl.folder": "Pasta das execuções",
    "rl.run": "Execução",
    "rl.live": "Atualização automática ({seconds:.0f} s)",
    "rl.scan": "Procurar",
    "rl.val_title": "Retorno na validação (recompensa da avaliação comparativa)",
    "rl.training_step": "passo de treinamento",
    "rl.episode_return": "retorno do episódio",
    "rl.policy": "política",
    "rl.diff_title": "Política − PF nas sementes de validação",
    "rl.delta_return": "Δ retorno",
    "rl.ep_title": "Episódios de treinamento (recompensa de treinamento)",
    "rl.progress_cols": "Colunas de progresso",
    "rl.stats_title": "Estatísticas do algoritmo (progress.csv)",
    "rl.row": "linha",
    "rl.value": "valor",
    "rl.model": "Modelo",
    "rl.val_seeds": "Sementes de validação",
    "rl.evaluate": "Comparar com o PF",
    "rl.seed": "Semente",
    "rl.inspect": "Inspecionar decisões",
    "rl.slot": "Slot",
    "rl.heat_title": "Alocação: posição do UE que ocupa cada RB (branco = livre)",
    "rl.scores_title": "Pontuações por UE no slot selecionado",
    "rl.ue_slot": "posição do UE",
    "rl.action": "ação a",
    "rl.pf_metric": "métrica PF (normalizada)",
    "rl.rb_share": "fração de RBs",
    "rl.help": "Curvas de aprendizado das execuções de treinamento DRL (`train.py` de um projeto "
    "`vektor new drl-scheduler`). A validação usa a recompensa do benchmark nas sementes de validação; a curva do "
    "PF serve de referência.",
    "rl.vs_pf_header": "### Política atual versus PF (sementes de validação)",
    "rl.inspection_header": "### Inspeção de decisões",
    "rl.no_runs": "nenhuma execução encontrada em `{root}` (pastas com val_curve.csv / progress.csv / monitor.csv)",
    "rl.last_val": "; última validação no passo {step}: retorno {ret:.3f}; melhor {best:.3f} no passo {best_step}",
    "rl.info": "**{name}**: algoritmo `{algo}`, benchmark `{bench}`{last}",
    "rl.select_model": "selecione um modelo",
    "rl.evaluating": "avaliando ...",
    "rl.running": "em execução ...",
    "rl.error": "erro: {error}",
    "rl.inspect_msg": "{n} slots com a semente {seed} ({bench}); recompensa média {reward:.3f}. As cores indicam a "
    "posição do UE na célula do agente; o gráfico de barras mostra, no slot selecionado, a ação do agente, a métrica "
    "PF (normalizada pelo máximo) e a fração de RBs alocada a cada UE.",
    # backend messages
    # PT: mensagens do backend
    "be.cmp_progress": "{name}: slot {slot}/{n_slots}",
    "be.cmp_done": "concluído",
    "be.skipped_extra": "ignorado: requer o extra [{extra}] ({missing})",
    "be.smoke_ok": "{n} slots OK: {summary}",
    "be.timeout": "tempo esgotado após {seconds} s",
    "be.not_exist": "{path} não existe",
    "be.no_results": "nenhum resultado (results.nc / summary.json / provenance.json) em {path}",
    "be.required": "{path} é obrigatório",
    "be.invalid_yaml": "{name}: YAML inválido: {error}",
}

CATALOGUES: dict[str, dict[str, str]] = {"en": EN, "pt": PT}

__all__ = [
    "CATALOGUES",
    "DEFAULT_LANG",
    "EN",
    "ENV_VAR",
    "LANGS",
    "LANG_LABELS",
    "PT",
    "default_lang",
    "normalize_lang",
    "placeholders",
    "resolve_lang",
    "t",
]
