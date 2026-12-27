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
antes de implantá-lo. O atraso do URLLC neste cenário é dominado por dois ou três UEs de borda de célula, com SINR
wideband próxima de −10 dB. Os pacotes desses UEs precisam de muitas retransmissões HARQ, e mais PRBs para a fatia
não resolvem o problema: o gargalo é o enlace, e não a fração. Ainda assim, os xApps movimentam muitos PRBs (1029
controles no caso do `UrllcGuard`), o que altera quais PRBs cada fatia recebe num canal seletivo em frequência. Um
xApp útil para este caso atuaria sobre outra alavanca, por exemplo pesos por UE (`UeWeightControl`) ou offsets de
handover (`HandoverOffsetControl`). Com `--quick` (3 células, 400 slots), o script termina em cerca de 15 s.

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

A recompensa é a fração das fatias ativas que cumpriram o seu orçamento de atraso mais 0,5 × a vazão normalizada da
célula; use `reward_fn=` para definir a sua. `examples/17_oran/drl_xapp.py` é um esqueleto: ele compara políticas
fixas e, com `--train`, treina um agente DDPG do Stable-Baselines3:

```bash
python examples/17_oran/drl_xapp.py                    # 3 células, 3 episódios de 20 períodos por política
python examples/17_oran/drl_xapp.py --train --train-steps 2000
```

| política | retorno médio por episódio | períodos |
|---|---|---|
| aleatória | 21.186 | 20 |
| frações iguais | 22.641 | 20 |
| URLLC primeiro | 23.022 | 20 |

Substitua `policy` pelo seu agente. Lembre-se de que cada passo custa `P` slots simulados: com `P = 40`, um treino
de 10⁴ passos simula 4·10⁵ slots.

## 7. Próximos passos

- A [especificação O-RAN](../specs/oran.pt.md) lista todas as medidas, todos os controles e a sua validação, além
  das limitações: um único nó E2, sem transporte nem variação de atraso na E2 e sem mitigação de conflitos entre
  xApps.
- O [tutorial 16](16-slicing.pt.md) explica as fatias, os alocadores e as razões da política de RRM sobre as quais o
  `SliceQuotaControl` atua.
- O [tutorial 10](10-drl-from-scratch.pt.md) mostra como construir um escalonador DRL que decide a cada slot. Um
  xApp opera numa escala de tempo mais lenta e pode ser combinado com ele.
