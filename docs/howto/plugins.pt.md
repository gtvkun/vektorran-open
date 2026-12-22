# Guia: distribuir componentes no seu próprio pacote (entry points)

Você pode distribuir escalonadores, modelos de canal ou de tráfego sem mexer no repositório do
VektorRAN. Publique-os como um pacote Python normal que declara **entry points** no grupo
`vektorran.<kind>`. Quando o registro é carregado, ele importa todos os entry points. Os
componentes passam a aparecer no `vektor catalog`, podem ser usados em qualquer cenário e são
cobertos pelos testes de contrato do `vektor test`.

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
dependencies = ["vektorran>=0.1.0.dev0"]

[project.entry-points."vektorran.scheduler"]
pf_min_rate = "vektorran_demo_plugin.scheduler:PfMinRate"

[project.entry-points."vektorran.pathloss"]
close_in = "vektorran_demo_plugin.pathloss:CloseIn"
```

O valor é `module:Class` ou só `module`. Importar o módulo executa seus decoradores
`@register`. Se uma classe não estiver decorada, ela é registrada com o nome do entry point. Os
próprios componentes embutidos do VektorRAN são declarados da mesma forma no seu
`pyproject.toml`.

Um plugin que falha ao ser importado gera um aviso e é ignorado. Ele nunca quebra o simulador.

## 2. Escreva os componentes

São componentes comuns (veja [adicionar um componente](add-component.md)):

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

Escolha nomes distintos. Um plugin não pode reutilizar o nome de um componente existente do
mesmo tipo.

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
roda os seus testes. É a verificação da CI de que o mecanismo funciona.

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

## Modelo de confiança: quando o código de um plugin roda

Um plugin é código Python, e importá-lo o executa com as suas permissões. Por isso o VektorRAN
nunca importa plugins como efeito colateral de *validar* um cenário; ele só os importa quando um
cenário é *carregado* (`load_scenario`, `vektor run/compare/sweep`, as ferramentas de RL, a GUI),
sob uma política explícita:

| política | o que é importado | como escolher |
|---|---|---|
| `"local"` (padrão) | entradas de `plugins:` declaradas por um **arquivo** de cenário que sejam nomes de módulo, ou arquivos `.py` dentro da pasta desse arquivo (subpastas incluídas) | nada a fazer — cobre o `vektor new`, o `vektor new drl-scheduler` e os tutoriais |
| `True` | toda entrada de `plugins:` | `load_scenario(..., allow_plugins=True)`, `--allow-plugins` na CLI, ou `VEKTORRAN_ALLOW_PLUGINS=1` |
| `False` | nada | `load_scenario(..., allow_plugins=False)`; o servidor MCP sempre usa isto |

No padrão, uma entrada de `plugins:` que vem só de um dict (por exemplo uma config montada por um
programa ou recebida pela rede) e um arquivo fora da pasta do cenário (`../x.py`, um caminho
absoluto em outro lugar) **não** são importados. Se o cenário então não validar, o erro
(`PluginNotLoadedError`) lista os plugins ignorados e como habilitá-los. Componentes carregados
explicitamente com `--plugin` / `import_path` ou instalados por entry points estão sempre
disponíveis.

Trate uma pasta de cenário que contém arquivos `.py` como um script: leia-a antes de rodá-la, ou
carregue-a com `allow_plugins=False`. Pacotes de entry point rodam quando o registro carrega, como
qualquer pacote instalado. Para código escrito por um LLM, veja o sandbox do
[servidor MCP](../mcp.md) (*Modelo de ameaça*).
