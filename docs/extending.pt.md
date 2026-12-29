# Estendendo o VektorRAN

## Componentes, tipos e fichas

Todo modelo é um **componente**: uma classe que

1. é subclasse de `vektorran.core.component.Component`;
2. implementa o Protocol do seu **tipo** (kind) (`vektorran.core.interfaces`, veja
   [INTERFACES.md](INTERFACES.pt.md), que fixa os formatos de arrays `[C,U,B]` e as unidades);
3. declara seus parâmetros em um modelo pydantic aninhado `Params`;
4. é registrada com `@register(kind, name, summary=..., references=[...], ...)`, que anexa uma
   **ficha** (`ComponentCard`: nome, tipo, resumo, parâmetros, referências, status, versão,
   autor, exemplos).

```python
import numpy as np
from pydantic import Field
from vektorran.core.component import Component, ParamsModel
from vektorran.core.registry import register

@register("pathloss", "my_log_distance",
          summary="Log-distance pathloss",
          references=["T. S. Rappaport, Wireless Communications, 2nd ed., eq. (4.68)"])
class LogDistance(Component):
    class Params(ParamsModel):
        exponent: float = Field(3.5, gt=0, description="Pathloss exponent")
        pl0_db: float = Field(40.0, description="PL at 1 m", json_schema_extra={"unit": "dB"})

    def compute(self, d2d_m, d3d_m, h_bs_m, h_ut_m, fc_ghz, los, **kwargs):
        return self.params.pl0_db + 10 * self.params.exponent * np.log10(np.maximum(d3d_m, 1.0))
```

Tipos: `deployment, mobility, los, pathloss, shadowing, fading, antenna, precoder, csi,
link_abstraction, link_adaptation, harq, scheduler, traffic, association, handover,
metric` (+ `reward, observation, action` para o extra de RL).

## Herança

* **Código**: derive de uma classe de componente existente e sobrescreva só o que muda
  (`class Params(Base.Params)` acrescenta parâmetros).
* **Ficha**: quando uma classe registrada herda de outra classe registrada, os campos não
  informados são copiados da ficha do pai (`summary`, `references`, `author`,
  `description`); `status` recomeça em `experimental`, `version` em `0.1.0`, e a ficha
  registra o `parent`. Os textos em português (`summary_pt=`, `json_schema_extra={"description_pt": ...}`
  nos parâmetros) acompanham o seu texto em inglês: um filho que informa o próprio `summary` não herda o
  `summary_pt` do pai.
* **Cenários**: `extends: <nome ou caminho>` mescla profundamente o YAML filho sobre a base;
  mudar o `name` de um componente descarta os parâmetros antigos; a cadeia é guardada em
  `lineage` e na proveniência dos resultados. `description_pt` vem da mesma camada que `description`: um
  filho que define a própria `description` não herda o `description_pt` do pai.

## Escalonadores

A maioria dos escalonadores precisa apenas de uma métrica de prioridade:

```python
from vektorran.mac.base import MetricScheduler

@register("scheduler", "max_ci", summary="Max C/I", references=["..."])
class MaxCI(MetricScheduler):
    def metric(self, ctx):                 # -> [U, B], o maior vence
        return ctx.rate_rb_bps
```

A classe base atende primeiro as retransmissões HARQ pendentes, depois executa o argmax
vetorizado por célula e por RB sobre os UEs elegíveis (com dados, processo HARQ livre e sem
interrupção por handover), descarta os RBs que excedem o buffer de cada UE (`buffer_aware`) e preenche
MCS/TBS pela adaptação de enlace configurada. A vazão média `ctx.avg_tput_bps` é mantida pelo
arcabouço (`mac.tc_slots`). Use `post_allocate(ctx, alloc)` e `observe(report)` para manter
estado adicional. As assinaturas exatas de cada tipo estão em [INTERFACES.md](INTERFACES.pt.md).

## `vektor new`

```bash
vektor new scheduler --from proportional_fair --name my_sched --dir .
```

cria

```
my_sched/
  my_sched.py        # class MySched(ProportionalFair) + @register(..., ficha)
  test_my_sched.py   # testes de contrato + execução de fumaça do exemplo
  example.yaml       # extends: minimal, plugins: [./my_sched.py], usa my_sched
```

Depois, `pytest my_sched/`, `vektor run my_sched/example.yaml`,
`vektor compare --scenario my_sched/example.yaml --schedulers proportional_fair,my_sched`.

## Testes de contrato

`vektorran.testing.contracts` reúne invariantes por tipo (por exemplo, escalonador: no máximo
um dono por RB e célula, RBs só para UEs daquela célula com dados, determinístico para uma
semente; perda de percurso: formato correto, positiva, não decrescente com a distância).
Execute-os com `vektor test <kind> <name>` ou no pytest:

```python
from vektorran.testing import assert_contracts

def test_contracts(vektor_component):      # parametrizado sobre todos os componentes registrados
    assert_contracts(*vektor_component)
```

Passar em todos os contratos *obrigatórios* (mais testes unitários) qualifica um componente
para o status `tested`; `validated` exige concordância documentada com resultados de
referência.

## Plugins (pacotes externos)

Declare entry points no grupo `vektorran.<kind>`:

```toml
[project.entry-points."vektorran.scheduler"]
my_sched = "my_package.sched:MySched"
```

ou liste módulos/arquivos em um cenário: `plugins: [my_package.sched, ./local_model.py]`.

## Páginas do catálogo de componentes

`python scripts/gen_cards.py` grava, a partir das fichas, uma página Markdown por componente em
`docs/catalog/`, em inglês (`*.md`) e em português (`*.pt.md`).
