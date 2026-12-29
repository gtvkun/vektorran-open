# Guia: adicionar um componente de qualquer tipo

Todo modelo do VektorRAN é um componente de um *tipo* (kind). O procedimento para adicionar
um componente é o mesmo para todos os tipos:

1. `vektor new <kind> --from <item mais próximo do catálogo> --name <meu_nome> --dir <pasta>`;
2. implemente o(s) método(s) do tipo. Os esboços gerados chamam `super()`, então o componente
   funciona antes de você mudar qualquer coisa;
3. declare os parâmetros no modelo aninhado `Params` (padrão, limites, descrição, unidade);
4. preencha a ficha (`summary`, `references`, `author`, `examples`);
5. `pytest <pasta>` e `vektor test <kind> <meu_nome> --plugin <pasta>/<meu_nome>.py`;
6. selecione-o a partir de um cenário (`plugins: [./meu_nome.py]` mais a chave de cenário
   abaixo) ou distribua-o em um pacote ([plugins](plugins.pt.md)).

Os formatos de arrays e as unidades de cada método são fixados em [Interfaces](../INTERFACES.pt.md):
`C` células, `U` UEs, `B` RBs, dB / dBm / bit / s.

## Tabela de modelos

| tipo | métodos a implementar | boa base para `--from` | chave no cenário | destaques do contrato |
|---|---|---|---|---|
| `deployment` | `place` | `hex_38901`, `ppp`, `explicit` | `deployment` | formatos, posições dentro da área, indicadores de usuário interno (indoor) |
| `mobility` | `init_velocity`, `update` | `linear`, `random_walk` | `mobility` | posições finitas, velocidade respeitada, determinístico |
| `los` | `p_los` | `tr38901` | `channel.los` | 0 ≤ p ≤ 1, formato `[C,U]` |
| `pathloss` | `compute` | `tr38901`, `free_space` | `channel.pathloss` | formato, positiva, não decrescente com a distância |
| `shadowing` | `sample` | `spatial`, `iid` | `channel.shadowing` | média zero, σ, correlação espacial |
| `fading` | `channel` | `tdl`, `block`, `flat` | `channel.fading` | potência média unitária, formato (denso `[C,U,B]` ou esparso) |
| `antenna` | `gain_db` | `tr38901_panel`, `sector_simple` | `antenna` | ganho máximo, simetria, finito |
| `precoder` | `weights` | `zf`, `rzf`, `type1` | `phy.precoder` (SU), `phy.mimo.mu_precoder` (MU) | normalização de potência |
| `csi` | `measure`, `available` | `cqi`, `mimo`, `ideal` | `phy.csi` | atraso/período do relatório, faixa de CQI |
| `link_abstraction` | `effective_sinr`, `bler`, `decode` | `miesm`, `eesm`, `shannon` | `phy.link_abstraction` | BLER monótona na SINR, em [0, 1] |
| `link_adaptation` | `rb_estimates`, `select`, `sinr_estimate_db`, `tbs`, `modcod`, `update`, `decide` | `olla`, `shannon` | `phy.link_adaptation` | MCS dentro da tabela, TBS consistente |
| `harq` | `free_process`, `pending_retx`, `register_tx`, `combine`, `feedback` | `nr`, `none` | `phy.harq` | contabilidade dos processos, atraso K1, max_tx |
| `scheduler` | `allocate`, ou só `metric(ctx) -> [U,B]` sobre `MetricScheduler` | `proportional_fair`, `mlwdf`, `score` | `mac.scheduler` | ≤ 1 dono por RB, só UEs elegíveis da célula, determinístico |
| `traffic` | `arrive`, `buffer_bits`, `hol_delay_s`, `deadline_remaining_s`, `qos`, `pull`, `delivered`, `lost`, `requeue`, `stats` | `ftp3`, `cbr`, `mix` | `traffic` | conservação de bits (chegados = entregues + descartados + na fila) |
| `association` | `associate` | `max_rsrp`, `max_rx_power` | `rrm.association` | uma célula servidora por UE |
| `handover` | `start`, `step` | `a3` | `rrm.handover` | temporização dos eventos, sem HO para a célula servidora |
| `metric` | `on_slot`, `summary` | `throughput`, `jain` | `metrics: [..., my_metric]` | as chaves do resumo são floats |
| `observation`, `action`, `reward` | veja `docs/specs/rl.md` | extra de RL | argumentos do ambiente de RL | espaços, máscaras, recompensas finitas |

Execute `vektor catalog <kind>` para listar os itens existentes e `vektor show <kind> <name>` para
ver uma ficha.

## Exemplo: um modelo de perda de percurso do zero

Nem todo componente precisa de um pai. Um modelo de perda de percurso é um `Component` com
`compute`:

```python
import numpy as np
from pydantic import Field
from vektorran.core.component import Component, ParamsModel
from vektorran.core.registry import register


@register("pathloss", "log_distance",
          summary="Log-distance pathloss PL0 + 10 n log10(d)",
          summary_pt="Perda de percurso log-distância PL0 + 10 n log10(d)",
          references=["T. S. Rappaport, Wireless Communications, 2nd ed., eq. (4.68)"],
          examples=[{}, {"exponent": 2.0}])
class LogDistance(Component):
    class Params(ParamsModel):
        exponent: float = Field(3.5, gt=0, description="Pathloss exponent",
                                json_schema_extra={"description_pt": "Expoente de perda de percurso"})
        pl0_db: float = Field(40.0, description="PL at 1 m", json_schema_extra={"unit": "dB"})

    def compute(self, d2d_m, d3d_m, h_bs_m, h_ut_m, fc_ghz, los, **kwargs):
        return self.params.pl0_db + 10 * self.params.exponent * np.log10(np.maximum(d3d_m, 1.0))
```

```yaml
extends: minimal
plugins: [./log_distance.py]
channel:
  pathloss: {name: log_distance, params: {exponent: 3.0}}
```

Como `compute` recebe `**kwargs`, o motor passa a ele todas as palavras-chave opcionais de perda de percurso
(`ue_idx`, `cell_site`). Para receber só algumas, ou para que um erro de digitação seja detectado no registro,
declare-as na ficha: `capabilities=["compute.ue_idx"]`. Acrescente `interface_version="1.7"` se o
componente depender de um recurso dessa versão (veja [plugins](plugins.pt.md#versao-de-interface-e-capabilities)).

## Regras de herança das fichas

Quando uma classe registrada herda de outra classe registrada, os campos da ficha que você não
informa (`summary`, `references`, `author`, `description`) são copiados do pai. `status`
recomeça em `experimental`, `version` recomeça em `0.1.0`, e a ficha registra o `parent`. O
`vektor show` exibe a linhagem. `aliases` e `capabilities` não são herdados; `interface_version` é.

Os textos em português são opcionais: `summary_pt=` na ficha, `json_schema_extra={"description_pt": ...}`
em um parâmetro e `description_pt:` no YAML de um cenário são exibidos pela GUI (e pelas páginas geradas do
catálogo) quando o idioma é pt-BR; o inglês é a alternativa padrão. Eles acompanham o seu texto em inglês: uma
ficha filha que informa o próprio `summary` não herda o `summary_pt` do pai, e um cenário que define a própria
`description` não herda o `description_pt` do pai.

## Níveis de status

| status | significado |
|---|---|
| `experimental` | novo, ou não coberto por todos os contratos obrigatórios |
| `tested` | passa em todos os testes de contrato *obrigatórios* e nos seus próprios testes unitários |
| `validated` | a concordância com uma referência publicada está documentada (calibração, figura de artigo) e foi revisada por uma pessoa |

## Contribuindo para o núcleo

Mova o módulo para o subpacote certo em `src/vektorran/`. O decorador `@register` é a única
declaração que você escreve: execute `python scripts/gen_cards.py`, que atualiza o índice dos embutidos
`src/vektorran/core/_builtin_index.py` (usado pelo carregamento sob demanda do registro) e regenera as páginas do
catálogo (`tests/test_registry.py::test_builtin_index_is_current` falha enquanto o script não for executado). Acrescente
testes unitários com valores de referência da fonte citada. Veja o `CONTRIBUTING.md` e a sua **regra de clean-room**.
