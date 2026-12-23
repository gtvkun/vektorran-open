# Tutorial 10 — Criar seu escalonador DRL do zero

Este tutorial constrói um escalonador DDPG passo a passo. Você gera um projeto, escreve a sua
própria observação, recompensa e ação, confere tudo com testes de contrato, treina com
checkpoints e um monitor ao vivo, avalia contra todas as referências de um protocolo de
benchmark e exporta o ator para ONNX. O VektorRAN fornece o simulador, o ambiente, as classes
base e o protocolo de avaliação. O escalonador é seu.

```bash
pip install "vektorran[rl,onnx,gui]" matplotlib tensorboard
```

O [Tutorial 8](08-rl.md) explica as peças usadas abaixo (ambiente, modos de ação, avaliação).

## 1. Gerar o projeto

```bash
vektor new drl-scheduler my_ddpg            # --bench bench_qos_mixed_v2 / bench_mobility_v2 ...
cd my_ddpg
```

| arquivo | papel |
|---|---|
| `env.yaml` | ambiente de treino: `extends: bench_fullbuffer_7_v2` e seleciona os seus componentes |
| `observation.py` | `MyDdpgObservation(PerUeObservation)`: atributos por UE |
| `reward.py` | `MyDdpgReward(CellRewardTerm)`: um termo de recompensa |
| `action.py` | `MyDdpgAction(PfModulationAction)`: saída do agente → métrica de escalonamento |
| `agent.py` | DDPG/TD3/SAC/PPO do SB3 com hiperparâmetros; `TorchDDPG`, um modelo em PyTorch puro |
| `train.py` | treino, validação contra o PF, checkpoints, logs, retomada |
| `evaluate.py` | avaliação no protocolo do benchmark (ICs de 95 % pareados contra todas as referências) |
| `export_onnx.py` | exportação para ONNX |
| `tests/test_contracts.py` | testes de contrato e verificações de sanidade do ambiente |
| `README.md`, `README.pt-BR.md` | o fluxo de trabalho |

O projeto funciona logo de cara. Rode os testes e depois a execução rápida de 1–2 min:

```bash
pytest tests              # 7 testes: contratos, ação neutra = PF, ações importam, sem NaN
python train.py --quick   # 400 passos, episódios curtos: confere o pipeline inteiro
```

`env.yaml` é um cenário normal do VektorRAN. O benchmark fornece:

* a rede: 21 células, 6 UEs por célula, full buffer;
* o episódio: 300 slots depois de 100 de aquecimento;
* a recompensa: Σ vazão + 1,0·Σ Jain;
* as sementes.

O campo `plugins:` importa os seus três arquivos, e a seção `rl:` os seleciona pelo nome:

```yaml
extends: bench_fullbuffer_7_v2
name: my_ddpg
plugins: [observation.py, reward.py, action.py]
rl:
  observation:
    name: my_ddpg_obs
    params:
      base_columns: [valid, cqi_wb, rate_wb, avg_tput, harq_free, rate_rel, tput_rel, pf_rel, cell_load]
  action:
    name: my_ddpg_action
    params: {kappa: 0.5}
  reward:
    my_ddpg_reward: 0.0     # os termos do benchmark são herdados; peso 0 = só registrado
```

## 2. Olhar o ambiente

Antes de escrever código, veja o que o agente enxerga e como a recompensa se comporta:

```bash
vektor rl inspect env.yaml --episode-slots 50
```

```text
50 steps; observation shape (120,)

feature               min     mean      max      std   zeros
valid                   0    0.833        1    0.373    0.17
cqi_wb                  0    0.511        1    0.361    0.17
...
pf_rel                  0    0.683        1    0.327    0.17
cell_load               0    0.694    0.833    0.311    0.17
starvation              0   0.0599     0.68    0.101    0.38

reward term                 mean       std       min       max
w·throughput              0.4001    0.1767   0.03444    0.7426
w·jain                    0.7192   0.01054    0.6968    0.7386
reward                     1.119    0.1743    0.7384     1.463

no problems found

action sensitivity: 100 % of random actions change the allocation (72 % of RBs on average)

return per term (one episode, weighted):
policy                  return   pf_utility   throughput         jain my_ddpg_rewa
proportional_fair       57.209        0.000       19.903       37.305        0.000
random                  55.964        0.000       20.004       35.960        0.000
```

O inspetor aponta:

* valores NaN/inf e observações fora do espaço;
* atributos constantes ou sempre zero;
* termos de recompensa que dominam ou nunca mudam;
* recompensas longe da ordem de 1.

Ele também confere se as ações mudam a alocação. Quando não mudam, o agente não consegue
aprender nada. Com `--policy runs/ddpg_s0/best_model.zip` ele inspeciona um agente treinado, e
`--dump passos.csv` grava as linhas por passo. As mesmas funções existem em Python
(`vektorran.rl.debug`: `inspect_env`, `action_sensitivity`, `reward_decomposition`).

## 3. Escrever a observação

`PerUeObservation` produz uma matriz `[U_max, F]`, achatada por padrão para políticas MLP. As
primeiras colunas são atributos embutidos escolhidos em `base_columns`. As suas colunas vêm
depois: dê nomes a elas em `FEATURES` e calcule-as em `ue_features`. A classe base completa até
`U_max`, troca NaN por 0, recorta para [0, 1] e zera as linhas de preenchimento.

O exemplo gerado acrescenta um contador de inanição: slots desde o último atendimento de cada
UE. Aqui acrescentamos um segundo atributo, a fração da capacidade do slot que cada UE recebeu
no slot anterior:

```python
class MyDdpgObservation(PerUeObservation):
    FEATURES = ("starvation", "last_share")

    def reset(self, info):
        super().reset(info)
        self.idle = np.zeros(info.n_ues)
        self.share = np.zeros(info.n_ues)
        self._last_slot = -1

    def ue_features(self, ctx, last_report, view):
        if last_report is not None and ctx.slot != self._last_slot:
            bits = np.asarray(last_report.ue["served_bits"], dtype=float)
            self.idle = np.where(bits > 0, 0.0, self.idle + 1.0)
            self.share = bits / max(bits[view.members].sum(), 1.0)
            self._last_slot = ctx.slot
        return np.stack([view.gather(np.minimum(self.idle / 50, 1)), view.gather(self.share)], axis=1)
```

Use só o que o gNB sabe no momento da decisão:

* o `SlotContext`: `ctx.rate_rb_bps`, `ctx.avg_tput_bps`, `ctx.csi`, `ctx.buffer_bits`,
  `ctx.hol_delay_s`, `ctx.qos`, ...;
* os relatórios dos slots passados.

`view.members` são os índices globais dos UEs da célula agente. `view.gather(x)` devolve
`x[ue]` para cada uma das `U_max` posições de UE.

## 4. Escrever o termo de recompensa

`CellRewardTerm.value` recebe um `CellSlot` com:

* os UEs da célula e os bits servidos no slot;
* a vazão EWMA antes e depois do slot;
* os atrasos de cabeça de fila;
* a capacidade do slot e a sua duração.

Devolva um float finito da ordem de 1. Normalize com constantes ou `s.capacity_bits`, nunca com
estatísticas do episódio. O termo gerado é a fração de UEs acima de uma meta de vazão:

```python
class MyDdpgReward(CellRewardTerm):
    class Params(CellRewardTerm.Params):
        target_mbps: float = Field(1.0, gt=0)

    def value(self, s):
        return float(np.mean(s.avg_tput_after_bps >= self.params.target_mbps * 1e6)) if s.n else 0.0
```

Dê a ele um peso em `env.yaml` (`my_ddpg_reward: 0.3`) para treinar com ele. Recompensa de
treino e recompensa de avaliação são separadas. A avaliação sempre pontua com a recompensa do
benchmark, então um termo de modelagem pode ajudar o aprendizado sem mudar o que é medido.

## 5. Escrever a ação

`PfModulationAction` dá ao agente uma ação contínua `a ∈ [−1, 1]^U_max`, um valor por posição
de UE. O seu `modulate(a, pf, ctx, view)` transforma a ação na métrica de escalonamento
(`[n, B]`, maior vence em cada RB). O pipeline da MAC cuida das retransmissões HARQ, da
elegibilidade, do corte por buffer e da adaptação de enlace. Mantenha **`a = 0` igual ao PF**:

```python
class MyDdpgAction(PfModulationAction):
    class Params(PfModulationAction.Params):
        kappa: float = Field(0.5, gt=0)

    def modulate(self, a, pf, ctx, view):
        return pf * np.exp(self.params.kappa * a)[:, None]
```

O ator não treinado começa em zero (`vektorran.rl.sb3.pf_residual_init`). O agente começa,
portanto, como um escalonador PF, e toda melhoria é medida a partir do PF. `κ` limita o quanto
ele pode se afastar: `a = ±1` multiplica a prioridade PF de um UE por `e^{±κ}`.

A ação gerada também tem um `mask(ctx, view)`: True nas posições de UE cujo valor pode mudar a
alocação (um UE real com dados, processo HARQ livre e sem retransmissão pendente). Ela nunca muda
a alocação por si; o ambiente a coloca em `info["action_mask"]`, e o DDPG de `agent.py` (seção 9)
a usa para que o crítico não aprenda com entradas que não fazem nada.

Depois de cada edição, rode `pytest tests`. Os testes conferem que:

* a observação fica dentro do seu espaço;
* a recompensa é finita e da ordem de 1;
* no ambiente real, a ação neutra reproduz uma simulação PF slot a slot;
* ações aleatórias mudam a alocação.

As mesmas verificações valem para qualquer componente: `vektorran.testing.rl.assert_rl_contracts`.

## 6. Treinar o DDPG

```bash
python train.py --algo ddpg --steps 100000 --seed 0
```

Os hiperparâmetros ficam em `agent.py` (`HYPERPARAMS`):

* ator e crítico 256-256;
* taxa de aprendizado 3·10⁻⁴, γ = 0,9, lote 256;
* buffer de 100 000, com 1000 passos aleatórios no início;
* ruído de exploração gaussiano σ = 0,3.

A cada `--eval-every` passos (padrão 10 000), `train.py` avalia a política determinística e o
PF nas sementes de validação do benchmark, com a recompensa do benchmark. Ele guarda
`best_model.zip` e grava um checkpoint (modelo, buffer de replay, contador de passos). Numa CPU
de notebook um passo leva 15–100 ms, então 10⁵ passos levam algumas horas. Se a execução for
interrompida, rode o mesmo comando de novo: ele retoma do checkpoint. Um `--steps` maior
continua uma execução terminada, e `--fresh` recomeça do zero.

Cada reset custa cerca de 2 s (o simulador é reconstruído e aquecido). O ambiente de validação
guarda um snapshot do estado após o aquecimento de cada semente de validação (`reset_cache`),
então toda avaliação depois da primeira os restaura em dezenas de ms, com exatamente o mesmo
episódio. `--seed-pool N` faz o mesmo no treino: percorre só `N` sementes de treino (cerca de
50 MB de memória por semente, então `--seed-pool 32` precisa de cerca de 1,5 GB). O agente vê
então só `N` realizações de canal: use para iterações rápidas e confirme com todas as sementes.

Acompanhe o treino ao vivo:

```bash
vektor gui                    # aba "Training monitor", pasta: my_ddpg/runs
tensorboard --logdir runs     # estatísticas do SB3
```

A aba **Training monitor** lê as pastas de execução e se atualiza a cada 5 s. Ela mostra:

* o retorno de validação da política ao lado do PF, e a diferença entre eles;
* os retornos dos episódios de treino;
* as estatísticas do algoritmo (perdas do ator e do crítico);
* *Evaluate vs PF*: uma comparação pareada nas sementes de validação;
* *Inspect decisions*: repete um modelo numa semente escolhida e desenha o mapa de calor da
  alocação (UE dono de cada RB por slot) e as pontuações por UE de um slot (ação do agente,
  métrica PF, fração de RBs).

Rode várias sementes de treino (`--seed 1`, `--seed 2`): uma única execução de DRL não é um
resultado.

## 7. Avaliar contra o benchmark

```bash
python evaluate.py runs/ddpg_s0/best_model.zip
# o mesmo com a CLI:
vektor rl evaluate runs/ddpg_s0/best_model.zip --bench bench_fullbuffer_7_v2 --env-config env.yaml
```

A avaliação roda a sua política e todas as referências do protocolo nas 20 sementes de
avaliação, mais as regras PF generalizadas GPF β = 2 e β = 5. Todas as políticas veem os
mesmos canais e chegadas, então as diferenças são pareadas. Os resultados das referências ficam
em cache, e só a primeira avaliação paga por eles. O relatório vai para `eval/ddpg_s0/`:

* `report.md`: média [IC de 95 %] de cada métrica por política, e a diferença pareada do seu
  agente para cada referência (**negrito** quando o IC exclui 0);
* `paired.csv`, `summary.csv`, `per_seed.csv`;
* `paired.png`: as diferenças pareadas da métrica principal.

`vektor rl evaluate` também aceita um ator ONNX ou uma política Python (`arquivo.py:nome`, um
objeto com `predict(obs)` ou uma função `obs -> ação`), e `--seeds val`, `--seeds eval:5` ou
`--extra gpf_b3`.

Como ler: em `bench_fullbuffer_7_v2`, o GPF β = 5 fica +19,3 [+8,8, +30,2] acima do PF (veja a
[página do benchmark](../benchmark_drl.md#benchmark-v2)). Um agente que não supera o GPF β = 5
não aprendeu mais que um expoente fixo melhor. Relate a diferença pareada para o PF e para a
melhor referência, com ICs, sobre várias sementes de treino.

## 8. Exportar para ONNX

```bash
python export_onnx.py runs/ddpg_s0/best_model.zip   # -> best_model.onnx + .onnx.json
vektor rl evaluate runs/ddpg_s0/best_model.onnx --bench bench_fullbuffer_7_v2 --env-config env.yaml
```

A exportação é conferida contra o PyTorch em observações aleatórias. O ator ONNX roda no
escalonador `onnx` só com o ONNX Runtime, dentro de qualquer simulação. Os seus plugins precisam
estar importados para a observação e a ação:

```python
from vektorran import Simulator
from vektorran.core.registry import import_path

for f in ("observation.py", "action.py"):
    import_path(f)
sim = Simulator("bench_fullbuffer_7_v2", seed=1, overrides={
    "mac.scheduler": {"name": "onnx", "params": {"model_path": "runs/ddpg_s0/best_model.onnx", "cells": [0]}}})
res = sim.run(500)
print(sim.scheduler.inference_stats())   # tempo de inferência por slot vs o orçamento do TTI
```

## 9. Seu próprio algoritmo

`agent.py` também contém `TorchDDPG`, um DDPG completo em PyTorch puro (cerca de 150 linhas).
Ele dirige o laço Gymnasium cru: `env.reset(seed)`, `env.step(ação)`, o buffer de replay, as
atualizações do crítico e do ator e a atualização suave das redes alvo. Ele tem a mesma
interface pequena dos agentes SB3 (`learn`, `predict`, `save`, `load_agent`). Treino,
checkpoints, monitor, avaliação e exportação funcionam sem mudanças:

```bash
python train.py --algo custom --quick
python evaluate.py runs/custom_s0_quick/best_model.pt --quick
```

Duas coisas que ele faz e um DDPG mínimo não faz:

* **Normalização de observação** (`obs_norm=True` em `HYPERPARAMS["custom"]`): média e
  variância correntes por elemento (`vektorran.rl.wrappers.RunningMeanStd`), atualizadas durante
  o `learn`, com as posições de UE de preenchimento fora das estatísticas. Elas são salvas no
  arquivo `.pt` e incluídas em `export_module()`, então o modelo ONNX aplica a mesma
  transformação. Para agentes SB3 use `vektorran.rl.wrappers.RunningObsNorm` (o `save()` dele
  grava o `obs_norm.npz` que o `load_policy` lê) ou o `VecNormalize` do SB3.
* **Máscara de ação**: as entradas mascaradas (`info["action_mask"]`, senão o preenchimento de
  `info["ue_ids"]`) viram a ação neutra `a = 0` antes do passo, são guardadas assim no buffer de
  replay (com a máscara) e trocadas de novo na perda do ator.

Copie-o para começar variantes de TD3, críticos distribucionais, redes de grafo ou de conjunto,
RL com restrições etc. `vektorran.rl.policies` tem atores por UE equivariantes a permutações
para o SB3 (`SetTD3Policy`, `SetSACPolicy`).

## 10. Lista de depuração

| sintoma | o que conferir |
|---|---|
| retorno idêntico ao PF | `vektor rl inspect`: sensibilidade da ação; o ator ainda está em zero (poucos passos, taxa de aprendizado)? |
| retorno cai abaixo do PF cedo e fica lá | κ grande demais; ruído de exploração grande demais; escala da recompensa (inspect: médias por termo) |
| NaN nas perdas | inspect: NaN/inf na observação, recompensa sem limite |
| validação ruidosa | mais sementes de validação (`--n-val`), menos avaliações |
| bom na validação, ruim na avaliação | checkpoint escolhido com poucas sementes; compare `best_model` e `final_model` |
| o agente só aprende o termo de modelagem | o peso dele em `env.yaml`; `reward_decomposition` por termo vs PF |

## Veja também

* [Tutorial 8](08-rl.md): ambiente, modos de ação, avaliação, datasets offline.
* [Benchmark de escalonadores DRL](../benchmark_drl.md): protocolo v2 e resultados das referências.
* API: `vektorran.rl.extend` (classes base), `vektorran.testing.rl` (verificações de contrato),
  `vektorran.rl.debug`, `vektorran.rl.harness`, `vektorran.rl.monitor`.
