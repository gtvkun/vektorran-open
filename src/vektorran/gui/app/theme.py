"""Light theme of the Panel app: design tokens, page CSS and :class:`VektorDesign` (per-widget stylesheets).

Panel renders every component in its own shadow DOM, so a page-level selector never reaches the inside of a widget.
CSS custom properties do cross the shadow boundary, so the tokens live in :data:`GLOBAL_CSS` (``:root``, passed to
``pn.extension(global_css=...)``) and every widget type gets its own stylesheet through the ``modifiers`` of
:class:`VektorDesign`, which ``build_app`` sets as the session design (``pn.extension(design=...)``). There is
no dark theme on purpose.

PT-BR: Tema claro da aplicação Panel: tokens de design, CSS da página e :class:`VektorDesign` (folhas de estilo por
widget).

O Panel renderiza cada componente no seu próprio shadow DOM; por isso, um seletor no nível da página nunca alcança o
interior de um widget. Já as propriedades CSS personalizadas atravessam essa fronteira: os tokens ficam em
:data:`GLOBAL_CSS` (``:root``, passado a ``pn.extension(global_css=...)``) e cada tipo de widget recebe a sua folha de
estilos pelos ``modifiers`` de :class:`VektorDesign`, que ``build_app`` define como o design da sessão
(``pn.extension(design=...)``). Não há tema escuro, de propósito.
"""

from __future__ import annotations

import panel as pn
from panel.layout.base import ListPanel
from panel.theme import Native
from panel.theme.base import Inherit

#: Design tokens (CSS custom properties). PT: tokens de design (propriedades CSS personalizadas).
TOKENS = {
    "--vk-primary": "#1F5FBF",
    "--vk-primary-hover": "#174A96",
    "--vk-accent": "#0E8A7E",
    "--vk-text": "#1B2430",
    "--vk-muted": "#5B6675",
    "--vk-border": "#E3E8EF",
    "--vk-surface": "#FFFFFF",
    "--vk-bg": "#F6F8FA",
    "--vk-zebra": "#FAFBFC",
    "--vk-ok-fg": "#1A7F37",
    "--vk-ok-bg": "#DAFBE1",
    "--vk-info-fg": "#0969DA",
    "--vk-info-bg": "#DDF4FF",
    "--vk-warn-fg": "#9A6700",
    "--vk-warn-bg": "#FFF8C5",
    "--vk-err-fg": "#CF222E",
    "--vk-err-bg": "#FFEBE9",
    "--vk-font": 'Inter, "Segoe UI", system-ui, -apple-system, sans-serif',
    "--vk-mono": '"JetBrains Mono", Consolas, "Courier New", monospace',
    "--vk-fs-xs": "12px",
    "--vk-fs-sm": "13px",
    "--vk-fs-md": "14px",
    "--vk-fs-lg": "16px",
    "--vk-fs-xl": "20px",
    "--vk-radius": "6px",
    "--vk-radius-card": "10px",
    "--vk-shadow": "0 1px 2px rgba(16,24,40,.06)",
    "--vk-shadow-hover": "0 2px 6px rgba(16,24,40,.08)",
    # Panel / Bokeh hooks: they read these before their own defaults
    # PT: ganchos do Panel / Bokeh: são lidos antes dos padrões próprios
    "--design-primary-color": "#1F5FBF",
    "--design-primary-text-color": "#FFFFFF",
    "--design-background-color": "#FFFFFF",
    "--design-background-text-color": "#1B2430",
    "--design-surface-color": "#F6F8FA",
    "--design-surface-text-color": "#1B2430",
    "--bokeh-font-size": "14px",
    "--bokeh-base-font": 'Inter, "Segoe UI", system-ui, -apple-system, sans-serif',
}

#: Status -> (text colour, soft background). PT: status -> (cor do texto, fundo suave).
STATUS_STYLE = {
    "validated": ("#1A7F37", "#DAFBE1"),
    "tested": ("#0969DA", "#DDF4FF"),
    "experimental": ("#9A6700", "#FFF8C5"),
    "error": ("#CF222E", "#FFEBE9"),
}

GLOBAL_CSS = (
    ":root {" + "".join(f"{k}:{v};" for k, v in TOKENS.items()) + "}\n"
    "html, body {background:var(--vk-bg); color:var(--vk-text); font-family:var(--vk-font);"
    " font-size:var(--vk-fs-md); margin:0;}\n"
)

# ---------------------------------------------------------------------------- per-widget stylesheets
# PT: folhas de estilo por widget
FONT_CSS = ":host {font-family:var(--vk-font); color:var(--vk-text);}\n"

BUTTON_CSS = """
.bk-btn {height:36px; padding:0 16px; font-size:var(--vk-fs-md); font-weight:500; border-radius:var(--vk-radius);
  font-family:var(--vk-font); box-shadow:none; transition:background-color .12s, border-color .12s, color .12s;}
.bk-btn:active {transform:none;}
.bk-btn:focus-visible {outline:2px solid var(--vk-primary); outline-offset:1px;}
:host(.solid) .bk-btn.bk-btn-primary {background:var(--vk-primary); border:1px solid var(--vk-primary); color:#fff;}
:host(.solid) .bk-btn.bk-btn-primary:hover:not([disabled]) {background:var(--vk-primary-hover);
  border-color:var(--vk-primary-hover);}
.bk-btn.bk-btn-default, .bk-btn.bk-btn-light, :host(.solid) .bk-btn.bk-btn-default, :host(.outline) .bk-btn-default {
  background:var(--vk-surface); border:1px solid #CBD3DD; color:var(--vk-text);}
.bk-btn.bk-btn-default:hover:not([disabled]), .bk-btn.bk-btn-light:hover:not([disabled]) {
  border-color:var(--vk-primary); color:var(--vk-primary); background:#F3F7FD;}
:host(.outline) .bk-btn.bk-btn-primary {background:var(--vk-surface); border:1px solid var(--vk-primary);
  color:var(--vk-primary);}
:host(.outline) .bk-btn.bk-btn-primary:hover:not([disabled]) {background:#F3F7FD;}
.bk-btn.bk-btn-danger, :host(.solid) .bk-btn.bk-btn-danger, :host(.outline) .bk-btn.bk-btn-danger {
  background:var(--vk-surface);
  border:1px solid var(--vk-err-fg); color:var(--vk-err-fg);}
.bk-btn.bk-btn-danger:hover:not([disabled]) {background:var(--vk-err-bg);}
.bk-btn.bk-btn-success, :host(.solid) .bk-btn.bk-btn-success, :host(.outline) .bk-btn.bk-btn-success {
  background:var(--vk-surface);
  border:1px solid var(--vk-ok-fg); color:var(--vk-ok-fg);}
.bk-btn[disabled], :host(.solid) .bk-btn.bk-btn-danger[disabled], :host(.solid) .bk-btn.bk-btn-primary[disabled] {
  background:#F1F3F6 !important; border:1px solid var(--vk-border) !important; color:#8C959F !important;
  cursor:not-allowed; opacity:1;}
"""

#: Status filter as coloured chips (validated, tested, experimental, in that order).
# PT: filtro de status como chips coloridos (validated, tested, experimental, nesta ordem).
CHIPS_CSS = """
.bk-btn-group {gap:8px; flex-wrap:wrap;}
.bk-btn-group > .bk-btn, :host(.solid) .bk-btn-group > .bk-btn.bk-btn-default {height:30px; padding:0 12px 0 10px;
  border-radius:999px !important; font-size:var(--vk-fs-sm); font-weight:500; border:1px solid var(--vk-border);
  background:var(--vk-surface); color:var(--vk-muted); box-shadow:none !important; flex:0 0 auto;}
.bk-btn-group > .bk-btn::before {content:""; display:inline-block; width:8px; height:8px; border-radius:50%;
  margin-right:6px; border:1.5px solid currentColor; vertical-align:0;}
.bk-btn-group > .bk-btn.bk-active::before {background:currentColor;}
.bk-btn-group > .bk-btn:hover {border-color:#CBD3DD;}
.bk-btn-group > .bk-btn:nth-child(1).bk-active {background:var(--vk-ok-bg) !important; color:var(--vk-ok-fg) !important;
  border-color:var(--vk-ok-fg) !important;}
.bk-btn-group > .bk-btn:nth-child(2).bk-active {background:var(--vk-info-bg) !important;
  color:var(--vk-info-fg) !important; border-color:var(--vk-info-fg) !important;}
.bk-btn-group > .bk-btn:nth-child(3).bk-active {background:var(--vk-warn-bg) !important;
  color:var(--vk-warn-fg) !important; border-color:var(--vk-warn-fg) !important;}
.bk-btn-group > .bk-btn:not(.bk-active) {text-decoration:line-through; text-decoration-color:#B6BFCA;}
"""

INPUT_CSS = """
:host {font-family:var(--vk-font);}
label, .bk-input-group > label {font-size:var(--vk-fs-xs); font-weight:500; color:var(--vk-muted); margin-bottom:4px;}
input.bk-input, select.bk-input, .bk-input-group > .bk-input:not(textarea), .bk-input-container {
  min-height:34px; font-size:var(--vk-fs-md);}
input.bk-input, select.bk-input, textarea.bk-input, .choices__inner {border:1px solid #CBD3DD;
  border-radius:var(--vk-radius); background:var(--vk-surface); color:var(--vk-text); font-family:var(--vk-font);}
input.bk-input:focus, select.bk-input:focus, textarea.bk-input:focus {border-color:var(--vk-primary);
  box-shadow:0 0 0 3px rgba(31,95,191,.15); outline:none;}
.bk-input-group.bk-checkbox, :host .bk-input-group label {color:var(--vk-text);}
input[type=checkbox] {accent-color:var(--vk-primary);}
"""

CHECKBOX_CSS = """
label {font-size:var(--vk-fs-md) !important; font-weight:400 !important; color:var(--vk-text) !important;
  display:flex; align-items:center; gap:6px;}
input[type=checkbox] {accent-color:var(--vk-primary); width:16px; height:16px;}
"""

TABS_CSS = """
:host {font-family:var(--vk-font);}
.bk-header {border-bottom:1px solid var(--vk-border) !important; gap:4px;}
.bk-header .bk-tab {font-size:var(--vk-fs-md); font-weight:500; color:var(--vk-muted); padding:10px 14px 9px 14px;
  border:none !important; border-bottom:2px solid transparent !important; background:transparent !important;
  border-radius:0 !important; margin-bottom:-1px;}
.bk-header .bk-tab:hover {color:var(--vk-text);}
.bk-header .bk-tab:focus {outline:none;}
.bk-header .bk-tab:focus-visible {outline:2px solid rgba(31,95,191,.35); outline-offset:-2px;}
.bk-header .bk-tab.bk-active {color:var(--vk-primary); border-bottom:2px solid var(--vk-primary) !important;
  background:transparent !important;}
"""

TABULATOR_CSS = """
:host {font-family:var(--vk-font);}
.tabulator {border:1px solid var(--vk-border); border-radius:var(--vk-radius-card); background:var(--vk-surface);
  font-size:var(--vk-fs-sm); overflow:hidden;}
.tabulator .tabulator-header {background:var(--vk-bg); border-bottom:1px solid var(--vk-border); color:var(--vk-text);}
.tabulator .tabulator-header .tabulator-col {background:var(--vk-bg); border-right:none !important;}
.tabulator .tabulator-header .tabulator-col .tabulator-col-content {padding:8px 10px;}
.tabulator .tabulator-header .tabulator-col .tabulator-col-title {font-size:var(--vk-fs-xs); font-weight:600;}
.tabulator .tabulator-tableholder .tabulator-table {background:var(--vk-surface);}
.tabulator-row {background:var(--vk-surface); border-bottom:1px solid #EEF1F5; min-height:30px;}
.tabulator-row.tabulator-row-even {background:var(--vk-zebra);}
.tabulator-row .tabulator-cell {border-right:none !important; padding:6px 10px;}
.tabulator-row.tabulator-selectable:hover {background:#F1F5FB;}
.tabulator .tabulator-footer {background:var(--vk-surface); border-top:1px solid var(--vk-border);
  font-size:var(--vk-fs-xs);}
.tabulator .tabulator-footer .tabulator-page {border-radius:var(--vk-radius); border:1px solid var(--vk-border);}
.tabulator .tabulator-footer .tabulator-page.active {color:var(--vk-primary); border-color:var(--vk-primary);}
"""

#: Extra stylesheet of the RIC log table. PT: folha de estilos extra da tabela do log do RIC.
RIC_TABLE_CSS = """
.tabulator {background:var(--vk-bg); font-family:var(--vk-mono); font-size:var(--vk-fs-xs);}
.tabulator .tabulator-tableholder .tabulator-table, .tabulator-row, .tabulator-row.tabulator-row-even {
  background:var(--vk-bg);}
.tabulator-row {min-height:24px;}
.tabulator-row .tabulator-cell {padding:3px 8px;}
.tabulator .tabulator-header .tabulator-col .tabulator-col-title {font-family:var(--vk-font);}
"""

CARD_CSS = """
:host {font-family:var(--vk-font);}
:host(.card) {border:1px solid var(--vk-border); border-radius:var(--vk-radius-card); background:var(--vk-surface);
  box-shadow:var(--vk-shadow);}
.card-header {background:var(--vk-surface) !important; border-radius:var(--vk-radius-card); padding:8px 12px;}
.card-title, .card-title * {font-size:var(--vk-fs-md) !important; font-weight:600 !important; color:var(--vk-text);
  text-align:left;}
.card-button {color:var(--vk-muted); font-size:var(--vk-fs-sm);}
:host(.card) {outline:none;}
/* accordion sections (scenario editor): compact rows that read as collapsible */
/* PT: seções do acordeão (editor de cenários): linhas compactas, claramente recolhíveis */
:host(.accordion) {outline:none !important; border:1px solid var(--vk-border); border-radius:var(--vk-radius);
  box-shadow:none !important; margin:0 0 6px 0; background:var(--vk-surface);}
:host(.accordion:hover) {box-shadow:var(--vk-shadow-hover) !important;}
.accordion-header {outline:none !important; background:var(--vk-surface) !important; min-height:36px;
  padding:0 12px; border-radius:var(--vk-radius);}
.accordion-header:hover {background:#F3F7FD !important;}
"""

#: Title of a ``pn.Card`` (an HTML pane with the ``card-title`` class inside the card header).
# PT: título de um ``pn.Card`` (um painel HTML com a classe ``card-title`` dentro do cabeçalho do cartão).
CARD_TITLE_CSS = """
:host(.card-title) {font-family:var(--vk-font);}
:host(.card-title) h1, :host(.card-title) h2, :host(.card-title) h3, :host(.card-title) h4 {font-size:var(--vk-fs-md);
  font-weight:600; color:var(--vk-text); text-align:left; margin:6px 0;}
"""

ALERT_CSS = """
:host {font-family:var(--vk-font);}
.alert {border-radius:var(--vk-radius); font-size:var(--vk-fs-sm); padding:10px 14px; border-width:1px 1px 1px 4px;
  border-style:solid;}
.alert-success {background:var(--vk-ok-bg); color:#0F5323; border-color:var(--vk-ok-fg);}
.alert-info, .alert-primary {background:var(--vk-info-bg); color:#0A3E80; border-color:var(--vk-info-fg);}
.alert-warning {background:var(--vk-warn-bg); color:#6B4700; border-color:var(--vk-warn-fg);}
.alert-danger {background:var(--vk-err-bg); color:#8C1520; border-color:var(--vk-err-fg);}
.alert pre, .alert code {font-family:var(--vk-mono); font-size:var(--vk-fs-xs); white-space:pre-wrap !important;
  word-break:break-all; max-width:100%; box-sizing:border-box;}
.alert .codehilite, .alert pre {max-width:100%; overflow:auto; background:rgba(255,255,255,.6) !important;
  border:none !important; margin:4px 0;}
"""

MARKDOWN_CSS = """
:host {font-family:var(--vk-font); color:var(--vk-text); font-size:var(--vk-fs-md);}
h1, h2, h3, h4 {font-weight:600; color:var(--vk-text);}
h3 {font-size:var(--vk-fs-lg);}
h4 {font-size:15px; margin:8px 0 4px 0;}
p {line-height:1.5;}
code {font-family:var(--vk-mono); font-size:var(--vk-fs-xs); background:var(--vk-bg); border:1px solid var(--vk-border);
  border-radius:4px; padding:1px 4px;}
pre {font-family:var(--vk-mono); font-size:var(--vk-fs-xs); background:var(--vk-bg); border:1px solid var(--vk-border);
  border-radius:var(--vk-radius); padding:10px;}
"""

PROGRESS_CSS = """
progress {height:6px; border-radius:999px; border:none; background:var(--vk-border);}
progress::-webkit-progress-bar {background:var(--vk-border); border-radius:999px;}
progress::-webkit-progress-value {background:var(--vk-primary); border-radius:999px;}
progress::-moz-progress-bar {background:var(--vk-primary); border-radius:999px;}
"""


class VektorDesign(Native):
    """Native design plus the VektorRAN light stylesheets (the session design set by ``build_app``).

    PT-BR: Design nativo acrescido das folhas de estilo claras do VektorRAN (o design da sessão, definido por
    ``build_app``).
    """

    modifiers = {
        pn.widgets.Widget: {"stylesheets": [Inherit, INPUT_CSS]},
        pn.widgets.Checkbox: {"stylesheets": [Inherit, CHECKBOX_CSS]},
        pn.widgets.Button: {"stylesheets": [Inherit, BUTTON_CSS]},
        pn.widgets.FileDownload: {"stylesheets": [Inherit, BUTTON_CSS]},
        pn.widgets.CheckButtonGroup: {"stylesheets": [Inherit, BUTTON_CSS, CHIPS_CSS]},
        pn.widgets.Tabulator: {"stylesheets": [Inherit, TABULATOR_CSS], "theme": "simple"},
        pn.Tabs: {"stylesheets": [Inherit, TABS_CSS]},
        pn.Card: {"stylesheets": [Inherit, CARD_CSS]},
        pn.pane.Alert: {"stylesheets": [Inherit, ALERT_CSS]},
        pn.pane.Markdown: {"stylesheets": [Inherit, MARKDOWN_CSS]},
        pn.pane.HTML: {"stylesheets": [Inherit, CARD_TITLE_CSS]},
        pn.indicators.Progress: {"stylesheets": [Inherit, PROGRESS_CSS], "bar_color": "primary"},
        ListPanel: {"stylesheets": [Inherit, FONT_CSS]},
    }


__all__ = ["GLOBAL_CSS", "RIC_TABLE_CSS", "STATUS_STYLE", "TOKENS", "VektorDesign"]
