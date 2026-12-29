# Guia: distribuir componentes no seu próprio pacote (entry points)

Você pode distribuir escalonadores, modelos de canal ou de tráfego sem mexer no repositório do
VektorRAN. Publique-os como um pacote Python normal que declara **entry points** no grupo
`vektorran.<kind>`. O registro os lê dos metadados dos pacotes instalados e os importa quando
precisa deles (veja *Quando os plugins são importados* abaixo). Os componentes passam a aparecer
no `vektor catalog`, podem ser usados em qualquer cenário e são cobertos pelos testes de contrato
do `vektor test`.

Um exemplo completo e instalável está em
[`examples/plugin_package/`](https://github.com/gtvkun/vektorran-open/tree/main/examples/plugin_package):

```text
examples/plugin_package/
  pyproject.toml
  README.md
  src/vektorran_demo_plugin/
    __init__.py
    scheduler.py      # scheduler/pf_min_rate (herda de proportional_fair)
    pathloss.py       # pathloss/close_in   (Component do zero)
  tests/
    test_demo_plugin.py
```

## 1. Declare os entry points

```toml
[project]
name = "vektorran-demo-plugin"
dependencies = ["vektorran>=0.1.0"]

[project.entry-points."vektorran.scheduler"]
pf_min_rate = "vektorran_demo_plugin.scheduler:PfMinRate"

[project.entry-points."vektorran.pathloss"]
close_in = "vektorran_demo_plugin.pathloss:CloseIn"
```

O valor é `module:Class` ou só `module`. Importar o módulo executa seus decoradores
`@register`. Se uma classe não estiver decorada, ela é registrada com o nome do entry point. Os
próprios componentes embutidos do VektorRAN não são entry points: os decoradores `@register` deles
são indexados em `vektorran/core/_builtin_index.py` (gerado pelo `scripts/gen_cards.py`).

Um plugin que falha ao ser importado gera um aviso e é ignorado. Ele nunca quebra o simulador.

## 2. Escreva os componentes

São componentes comuns (veja [adicionar um componente](add-component.pt.md)):

```python
@register("scheduler", "pf_min_rate",
          summary="PF with a boost (up to 1 + k) for UEs whose average rate is below min_rate_bps.",
          references=["A. Jalali, R. Padovani, R. Pankaj, ... IEEE VTC2000-Spring"],
          author="vektorran-demo-plugin", examples=[{}, {"k": 0.0}, {"min_rate_bps": 2e6, "k": 10.0}])
class PfMinRate(ProportionalFair):
    class Params(ProportionalFair.Params):
        min_rate_bps: float = Field(1e6, gt=0, description="Target minimum average rate R_min.",
                                    json_schema_extra={"unit": "bit/s"})
        k: float = Field(4.0, ge=0, description="Maximum extra weight for a UE at zero average rate.")

    def metric(self, ctx):
        p = self.params
        deficit = np.clip((p.min_rate_bps - ctx.avg_tput_bps) / p.min_rate_bps, 0.0, 1.0)
        return super().metric(ctx) * (1.0 + p.k * deficit)[:, None]
```

Acrescente `summary_pt=` e `json_schema_extra={"description_pt": ...}` para textos em português na GUI
(opcional; veja [adicionar um componente](add-component.pt.md#regras-de-heranca-das-fichas)).

Escolha nomes distintos. Um plugin não pode reutilizar o nome ou o alias de um componente
existente do mesmo tipo; os nomes e aliases embutidos ficam reservados mesmo antes de o módulo deles
ser carregado.

### Versão de interface e capabilities

Dois campos opcionais da ficha deixam explícito o que um plugin espera do motor:

```python
@register("pathloss", "close_in", interface_version="1.7",
          capabilities=["compute.ue_idx", "compute.cell_site"], ...)
class CloseIn(Component):
    def compute(self, d2d_m, d3d_m, h_bs_m, h_ut_m, fc_ghz, los, *, ue_idx=None, cell_site=None, **kwargs): ...
```

* `interface_version`: a versão mínima de interface de que o componente precisa. Uma versão principal
  (major) diferente é recusada no registro (`InterfaceVersionError`); uma versão secundária (minor)
  mais nova gera apenas um aviso.
* `capabilities`: as palavras-chave opcionais (`"method.keyword"`) que o motor deve passar. Sem o campo,
  o motor inspeciona a assinatura do método, e um método com `**kwargs` recebe todas as palavras-chave
  opcionais. Com ele, o motor passa exatamente as listadas, e uma palavra-chave listada que o método não
  aceita causa erro no registro. A lista das palavras-chave opcionais está em
  [Interfaces, Mudanças na v1.7](../INTERFACES.pt.md#mudancas-na-v17).

## 3. Instale, descubra, teste

```bash
pip install ./examples/plugin_package          # ou -e para desenvolvimento
vektor catalog scheduler                       # ... pf_min_rate  experimental ...
vektor show scheduler pf_min_rate
vektor test scheduler pf_min_rate              # 36 passed, 0 failed
vektor test pathloss close_in
pytest examples/plugin_package/tests
vektor compare --scenario minimal_dense --schedulers proportional_fair,pf_min_rate --slots 300
```

Os testes do próprio plugin usam os auxiliares de teste públicos:

```python
from vektorran import catalog
from vektorran.testing import assert_contracts

def test_components_are_discovered_through_entry_points():
    names = {(c.kind, c.name) for c in catalog()}
    assert ("scheduler", "pf_min_rate") in names

def test_contracts():
    assert_contracts("scheduler", "pf_min_rate")
    assert_contracts("pathloss", "close_in")
```

O VektorRAN também instala um plugin do pytest com a fixture `vektor_component`. Ela é
parametrizada sobre todos os componentes registrados, inclusive os seus:

```python
def test_all_contracts(vektor_component):
    assert_contracts(*vektor_component)
```

O `tests/test_examples.py` constrói e instala este pacote de exemplo em uma pasta temporária e
executa os seus testes. É assim que a CI verifica se o mecanismo funciona.

## Quando os plugins são importados

O registro carrega os módulos sob demanda; por isso, `import vektorran` e `vektor --help` continuam rápidos:

| chamada | o que é importado |
|---|---|
| `get` / `create` / um cenário que cita um embutido | só o módulo desse embutido |
| um nome que não é embutido | os entry points daquele kind; se ainda for desconhecido, todos os entry points |
| `catalog()`, `vektor catalog`, `aliases()`, `load_plugins()` | todo módulo embutido e todo entry point |

Um plugin que falha ao ser importado gera um aviso quando é necessário pela primeira vez, não no
`import vektorran`. Para testes, `vektorran.core.registry.Registry()` cria um registro isolado com as
mesmas regras de busca.

## Alternativas a um pacote

| necessidade | use |
|---|---|
| um arquivo ao lado de um cenário | `plugins: [./my_model.py]` no YAML (caminho relativo ao YAML) |
| um módulo no `PYTHONPATH` | `plugins: [my_package.my_module]` |
| um arquivo fora da pasta do cenário | `plugins: [../shared/model.py]` mais `--allow-plugins` (ou `--plugin`) |
| só a CLI | `vektor run ... --plugin my_model.py` (pode repetir) |
| Python | `vektorran.core.registry.import_path("my_model.py")` |

Os resultados registram o caminho da classe e a versão de cada componente em
`provenance.json`, então execuções que usam plugins continuam rastreáveis.

## Modelo de confiança: quando o código de um plugin é executado

Um plugin é código Python, e importá-lo o executa com as suas permissões. Por isso o VektorRAN
nunca importa plugins como efeito colateral de *validar* um cenário; ele só os importa quando um
cenário é *carregado* (`load_scenario`, `vektor run/compare/sweep`, as ferramentas de RL, a GUI),
sob uma política explícita:

| política | o que é importado | como escolher |
|---|---|---|
| `"local"` (padrão) | entradas de `plugins:` declaradas por um **arquivo** de cenário que sejam nomes de módulo, ou arquivos `.py` dentro da pasta desse arquivo (subpastas incluídas) | nada a fazer — cobre o `vektor new`, o `vektor new drl-scheduler` e os tutoriais |
| `True` | toda entrada de `plugins:` | `load_scenario(..., allow_plugins=True)`, `--allow-plugins` na CLI, ou `VEKTORRAN_ALLOW_PLUGINS=1` |
| `False` | nada | `load_scenario(..., allow_plugins=False)`; o servidor MCP sempre usa isto |

No padrão, uma entrada de `plugins:` que vem só de um dict (por exemplo, uma configuração montada por um
programa ou recebida pela rede) e um arquivo fora da pasta do cenário (`../x.py`, um caminho
absoluto em outro lugar) **não** são importados. Se, nesse caso, o cenário não passar na validação, o erro
(`PluginNotLoadedError`) lista os plugins ignorados e como habilitá-los. Componentes carregados
explicitamente com `--plugin` / `import_path` ou instalados por entry points estão sempre
disponíveis.

Trate uma pasta de cenário que contém arquivos `.py` como um script: leia-a antes de executá-la, ou
carregue-a com `allow_plugins=False`. Pacotes de entry point são executados quando o registro precisa deles
pela primeira vez (um nome que não é embutido, ou o catálogo completo), como qualquer pacote
instalado. Para código escrito por um LLM, veja o sandbox do
[servidor MCP](../mcp.pt.md) (*Modelo de ameaça*).
