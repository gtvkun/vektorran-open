# Tutorial 17 — xApps no estilo O-RAN num RIC near-RT

Este tutorial coloca um controlador inteligente da RAN de tempo quase real (RIC near-RT) sobre o simulador. Você
vai executar um xApp embutido a partir do YAML, escrever o seu próprio xApp em poucas linhas, verificar a
temporização dos seus controles e transformar um agente de aprendizado por reforço profundo (DRL) num xApp por
meio de um wrapper do Gymnasium. O modelo está descrito na [especificação O-RAN](../specs/oran.pt.md). Ele é
**inspirado na E2**: reproduz o laço observar–decidir–agir de um xApp, e não os protocolos da O-RAN.

Tempo: cerca de 1,5 min para `rule_xapp.py` (3 execuções de 2000 slots) e 1 min para `drl_xapp.py`.

## 1. O laço

```
 simulador (nó E2)                       RIC near-RT (no mesmo processo)
 ─────────────────                       ───────────────────────────────
 slots kP … (k+1)P−1  ── relatório KPM ──►  xApp.on_indication(report)
                                            xApp.control() → [RcControl, ...]
 slot (k+1)P + d      ◄── controle RC ────  validado, na fila por d slots
```

A cada `P` slots, o RIC entrega a cada xApp um relatório de medidas de desempenho (KPM) por célula, por fatia e
por equipamento de usuário (UE): uso de blocos de recursos físicos (PRBs), vazão, buffer, atraso de cabeça de
fila (HOL), CQI, SINR, BLER e UEs ativos. O xApp responde com controles no estilo RC: frações de PRBs das fatias,
pesos das fatias, parâmetros do escalonador, pesos por UE ou offsets de transferência (handover). Um controle atua
`d` slots depois do slot que sucede o relatório (`control_delay_slots`).

## 2. Um xApp embutido a partir do YAML

O cenário de catálogo `oran_slicing` estende o `drl_slicing`. Esse cenário tem duas fatias: eMBB (sobrecarga de
FTP3) e URLLC (pacotes de 200 bytes a cada 2 ms, orçamento de atraso de 5 ms). As frações das fatias são definidas
pelo alocador `external`. O `oran_slicing` acrescenta uma seção:

```yaml
oran:
  control_delay_slots: 2
  xapps:
    - name: slice_delay_balancer
      params: {period_ms: 20.0, step: 0.05, target: 0.8}
```

A cada 20 ms (40 slots com SCS de 30 kHz), o `slice_delay_balancer` lê o relatório das fatias. Em cada célula, ele
transfere 5 % da fração de PRBs para uma fatia cujo atraso HOL máximo passa de 80 % do seu orçamento. Execute-o
como qualquer cenário:

```bash
vektor run oran_slicing --slots 2000
```

Sem a seção `oran:`, nada muda: `Simulator.ric` vale `None` e o pacote `vektorran.oran` nem chega a ser importado.

## 3. O seu próprio xApp

Um xApp é uma subclasse de `XApp`. O método `start` recebe a descrição estática do nó (`E2NodeInfo`: células,
fatias, orçamentos de atraso, controles aceitos), `on_report` recebe cada `KpmReport` e `control` devolve os
controles. O xApp abaixo está em `examples/17_oran/rule_xapp.py`:

```python
from vektorran.oran import NearRtRic, SliceQuotaControl, XApp

class UrllcGuard(XApp):
    def start(self, node):
        subs = super().start(node)                  # uma assinatura a partir de period_ms / levels
        self.u = node.slice_names.index("urllc")
        self.budget = node.slice_delay_budget_s[self.u]
        self.share = np.full(node.n_cells, 0.5)
        return subs

    def on_report(self, report):
        hol = report.mean("slice")["hol_delay_max_s"][:, self.u]   # [C]
        self.share = np.clip(self.share + np.where(hol > 0.5 * self.budget, 0.1, -0.05), 0.2, 0.7)

    def control(self):
        return [SliceQuotaControl((1.0 - s, s), cell=c) for c, s in enumerate(self.share)]

sim = Simulator("drl_slicing", seed=1)
ric = NearRtRic.attach(sim, [UrllcGuard({"period_ms": 20.0})], control_delay_slots=2)
sim.run(2000)
```

`report.slice["hol_delay_max_s"]` tem forma `[G, C, S]`, com uma linha por período de granularidade.
`report.mean("slice")` calcula a média dessas linhas. Os controles são verificados contra o nó antes de entrarem na
fila. Um número errado de frações, uma fração negativa ou uma célula inexistente levanta `ControlError` (ou é
registrado em `ric.rejected` com `on_invalid="drop"`).

## 4. Resultados

```bash
python examples/17_oran/rule_xapp.py
```

| execução | violação do SLA do URLLC | HOL do URLLC [ms] | eMBB [Mbit/s] | controles aplicados |
|---|---|---|---|---|
| referência (frações iguais) | 0.184 | 12.15 | 268.0 | 0 |
| xApp próprio (UrllcGuard, 20 ms) | 0.212 | 14.07 | 269.1 | 1029 |
| xApp embutido (YAML do oran_slicing) | 0.194 | 14.39 | 266.8 | 114 |

(21 células, 84 UEs, 2000 slots = 1 s, semente 1.)

Nenhum dos dois xApps melhora o URLLC neste caso, e é justamente por isso que convém avaliar um xApp em simulação
antes de implantá-lo. Para ver de onde vem o atraso, o script também acopla um xApp passivo, `UeAudit`, que lê o
relatório KPM por UE a cada 20 ms e não envia controles (a tabela acima não muda). Para a referência, ele
imprime:

```
URLLC UEs: 21, median wideband SINR 2.5 dB; over budget in some window:
| UE | windows over budget | mean HOL [ms] | SINR [dB] | BLER |
|---|---|---|---|---|
| 74 | 0.96 | 77.60 | -9.4 | 0.408 |
| 6 | 0.44 | 23.06 | -9.9 | 0.510 |
| 37 | 0.14 | 2.38 | -2.7 | 0.134 |
| 7 | 0.10 | 1.84 | 0.6 | 0.107 |
| 55 | 0.08 | 1.66 | 0.1 | 0.113 |
```

Dois dos 21 UEs URLLC, ambos com SINR de banda larga (wideband) próxima de −10 dB e BLER de 0,4–0,5, ultrapassam o
orçamento de 5 ms na maioria das janelas; os demais, em no máximo 14 % delas. Com o `UrllcGuard`, os mesmos dois UEs
continuam no topo (UE 74: 0,96 das janelas; UE 6: 0,62), ou seja, uma fração maior para o URLLC não chega até eles.
A nossa hipótese, que esses números sustentam mas não comprovam, é que o gargalo desses UEs é o enlace, e não a
fração da fatia: com essa BLER, a maior parte dos seus blocos de transporte precisa de retransmissões HARQ. Por que
os xApps pioram um pouco a fatia não foi medido aqui. Uma explicação possível é que as mudanças frequentes de fração
(1029 controles no caso do `UrllcGuard`) alteram quais PRBs cada fatia recebe; para testá-la, seria preciso uma
execução com as frações fixas nos valores médios do xApp. Um xApp para este caso atuaria diretamente sobre esses dois
UEs, por exemplo com pesos por UE (`UeWeightControl`) ou offsets de transferência
(`HandoverOffsetControl`). Com `--quick` (3 células, 400 slots), o script termina em cerca de 15 s.

## 5. Temporização e registros

Todo controle aplicado é registrado:

```python
>>> ric.applied[0]
ControlRecord(report_slot=39, apply_slot=42, xapp='0:UrllcGuard', control=SliceQuotaControl(shares=(0.55, 0.45), cell=0), reason='')
```

O relatório cobre os slots 0 a 39. O controle entra na fila `Simulator.events` e é aplicado no início do slot
`39 + 1 + 2 = 42`, antes da decisão de escalonamento desse slot. Os períodos devem ficar entre 10 ms e 1 s
(`near_rt_bounds`); `period_slots` define o período diretamente em slots. O RIC não sorteia números aleatórios, e
cada xApp recebe o seu próprio stream `self.rng`; assim, uma execução é reproduzível com a semente.

Para usar o seu xApp a partir do YAML, registre-o:

```python
from vektorran.core.registry import register

@register("xapp", "urllc_guard", summary="Raise the URLLC share where its HOL delay is high.")
class UrllcGuard(XApp): ...
```

Depois, liste-o em `oran.xapps` (e em `plugins:`, se ele estiver num módulo seu). Os xApps registrados são
verificados pelos contratos do kind `xapp` (`vektor test xapp urllc_guard --plugin my_xapps.py`).

## 6. Um agente de DRL como xApp

`vektorran.oran.env.XAppEnv` é um ambiente do Gymnasium em que cada passo corresponde a um período de controle:

```python
from vektorran.oran.env import XAppEnv

env = XAppEnv("drl_slicing", cell=0, period_ms=20, control_delay_slots=2, episode_reports=20)
obs, _ = env.reset(seed=1)              # obs: Box(0, 1, (S·7,)) a partir do relatório KPM da célula 0
obs, r, term, trunc, info = env.step(env.action_space.sample())   # ação: frações das fatias softmax(2a)
```

A recompensa padrão tem três termos: a fração das fatias ativas que cumpriram o seu orçamento de atraso, menos o
quanto os orçamentos foram ultrapassados (`max(0, hol_max / orçamento − 1)`, em média sobre as fatias com orçamento,
de modo que uma violação por pouco e uma de 10× se distinguem), mais 0,5 × a parcela da demanda da célula que foi
atendida (bits entregues sobre bits entregues mais bits ainda em fila); use `reward_fn=` para definir a sua. `examples/17_oran/drl_xapp.py` é um esqueleto: ele compara políticas
fixas e, com `--train`, treina um agente DDPG do Stable-Baselines3:

```bash
python examples/17_oran/drl_xapp.py                    # 3 células, 3 episódios de 20 períodos por política
python examples/17_oran/drl_xapp.py --train --train-steps 2000
```

| política | retorno médio por episódio | períodos |
|---|---|---|
| aleatória | 19.633 | 20 |
| frações iguais | 20.953 | 20 |
| URLLC primeiro | 18.584 | 20 |

Com estas sementes, as frações fixas que priorizam o URLLC pontuam abaixo das frações iguais: o orçamento de atraso
do URLLC é ultrapassado com mais frequência (termo de atraso), como ocorreu com o `UrllcGuard` na seção 4. O episódio
`k` após `reset(seed=b)` usa a semente de simulador `SeedSequence([b, k])`, de modo que os episódios de sementes
base diferentes nunca se repetem entre si.

Substitua `policy` pelo seu agente. Lembre-se de que cada passo custa `P` slots simulados: com `P = 40`, um treino
de 10⁴ passos simula 4·10⁵ slots.

## 7. Vários xApps: um nó E2 por gNB e conflitos

Por padrão, a RAN é um único nó E2. Com `node_scope: per_gnb`, cada gNB (site) passa a ser um nó, e o parâmetro
`nodes` de um xApp escolhe os gNBs que ele observa e controla. Aqui, dois balanceadores compartilham o gNB 2
(células 6–8):

```yaml
extends: oran_slicing
oran:
  node_scope: per_gnb
  conflict: reject           # last_wins (padrão) | reject | priority
  xapps:
    - name: slice_delay_balancer
      params: {period_ms: 20, nodes: [0, 1, 2]}
    - name: slice_delay_balancer
      params: {period_ms: 20, nodes: [2, 3, 4, 5, 6]}
```

Cada balanceador enxerga apenas as suas células: as demais linhas dos seus relatórios valem NaN, e um UE conta para
o nó da sua célula servidora; assim, após um handover, ele passa para outro nó. Um controle dirigido a uma célula de
outro nó é rejeitado. No gNB 2, os dois balanceadores definem a mesma cota. Em 2000 slots, o segundo esbarra 32
vezes na reivindicação do primeiro e, com `reject`, esses 32 controles são descartados:

```python
>>> sim.ric.conflicts[0]
ConflictRecord(report_slot=39, apply_slot=42, xapp='1:slice_delay_balancer', holders=('0:slice_delay_balancer',),
               targets=('slice_quota/cell7',), control=SliceQuotaControl(shares=(0.45, 0.55), cell=7),
               resolution='rejected', policy='reject', n_targets=1)
```

Com `last_wins`, a mesma sobreposição gera 51 conflitos, todos aplicados (o segundo balanceador sempre sobrepõe o
primeiro). Com `priority`, vence o xApp com o maior parâmetro `priority` (com a `priority: 0` padrão em
todos, equivale a `reject`). Uma reivindicação caduca quando o seu xApp não reenvia esse controle dentro do seu
período de relatório (`oran.claim_ttl_slots` altera isso). `sim.ric.log()` devolve as contagens e as
linhas em dados simples. As ferramentas MCP `list_xapps`, `describe_e2_nodes` e `run_oran` fazem o mesmo a partir de
um cliente LLM. Na GUI, a aba Execução tem um cartão "RIC near-RT O-RAN (xApps)" que executa xApps e exibe o log do
RIC ao fim da execução ([especificação §12](../specs/oran.pt.md#12-ferramentas-mcp-e-gui)).

## 8. Próximos passos

- A [especificação O-RAN](../specs/oran.pt.md) lista todas as medidas, todos os controles e a sua validação, além
  das limitações: sem transporte nem variação de atraso na E2, um único escalonador compartilhado pelos nós por gNB
  e tratamento de conflitos feito apenas por alvo.
- O [tutorial 16](16-slicing.pt.md) explica as fatias, os alocadores e as razões da política de RRM sobre as quais o
  `SliceQuotaControl` atua.
- O [tutorial 10](10-drl-from-scratch.pt.md) mostra como construir um escalonador DRL que decide a cada slot. Um
  xApp opera numa escala de tempo mais lenta e pode ser combinado com ele.
