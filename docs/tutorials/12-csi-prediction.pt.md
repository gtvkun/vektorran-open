# 12. Predição de CSI: AR, Kalman e preditores aprendidos

No `3gpp_uma` o gNB usa relatórios de CSI com 4–8,5 ms de idade (período de 10 slots, atraso n_CSI_ref = 4 ms). A partir
de cerca de 30 km/h o relatório já não descreve o desvanecimento no instante de uso e, sem OLLA, a BLER da primeira
transmissão sobe muito acima do alvo de 10 %. Este tutorial encaixa um **preditor de CSI** entre o relatório e o seu uso.
Ele cobre quatro passos: gerar um conjunto de dados, treinar um GRU / Transformer, medir o erro de predição contra o horizonte e
medir o efeito em nível de sistema sobre BLER e vazão, com OLLA ligado e desligado. Fundamentos e equações estão na
[spec](../specs/csi_prediction.pt.md).

Script: `examples/12_csi_prediction.py` (`--quick` leva ~2 min). Os números abaixo vêm do estudo completo
(21 setores, 84 UEs, 2000 slots, 2 processos, cerca de 40 min no total).

## 1. Ligar a predição em um cenário

O preditor é um componente do novo kind `csi_predictor`. Ele é usado pelo modelo de CSI `csi/predictive`, que envolve
o modelo de CSI do cenário:

```yaml
phy:
  csi:
    name: predictive
    params:
      base: {name: cqi, params: {period_slots: 10}}   # o modelo de CSI original
      predictor: {name: ar, params: {order: 4}}        # none | last_value | linear | ar | wiener | kalman | nn
      track_truth: true                                # NMSE / acerto de CQI online (sim.csi.stats())
```

O cenário de catálogo `3gpp_uma_mobility_pred` faz exatamente isso sobre o `3gpp_uma_mobility`. Com
`predictor: none` (o padrão) a execução é idêntica bit a bit ao modelo de CSI puro.

```bash
vektor run 3gpp_uma_mobility_pred --slots 2000
vektor run 3gpp_uma_mobility_pred --set phy.csi.params.predictor.name=kalman
```

## 2. Conjunto de dados de CSI envelhecida / recente

```bash
vektor csi dataset --scenario 3gpp_uma --speeds 3,30,60,120 --seeds 1,2 --slots 2000 --workers 2 \
    --set deployment.params.n_rings=1 --set deployment.params.ue_per_cell=4 --out csi_dataset
```

Cada execução (velocidade, semente) grava um `.npz` com os relatórios como entregues ao gNB e, para cada slot, o relatório
*recente* que o UE enviaria se medisse naquele slot. A velocidade define o Doppler do desvanecimento TDL (só o
envelhecimento do desvanecimento rápido). Arquivos existentes são pulados, então basta executar de novo um comando
interrompido.

## 3. Treinar um preditor aprendido (opcional, precisa de `pip install 'vektorran[ml]'`)

```bash
vektor csi train csi_dataset --model gru --epochs 30 --threads 2 --out models/gru          # ~4 min com 2 threads
vektor csi train csi_dataset --model transformer --epochs 30 --threads 2 --out models/tfm  # ~10 min
vektor csi train csi_dataset --model ar --column cqi_wb --out models/ar                   # ajuste AR agregado
```

A semente 1 é usada no treinamento e a semente 2 na validação. O GRU chegou a um MSE de validação 2,5 dB abaixo do último
valor (Transformer: 2,4 dB), na média de todos os horizontes 0–28 slots e velocidades. Saídas: `.onnx` (ONNX Runtime),
metadados `.json` e, para o GRU, um `.npz` que é executado em NumPy puro. O GRU treinado aqui é distribuído com o pacote,
então `predictor: {name: nn}` funciona sem PyTorch.

## 4. Erro de predição contra horizonte e velocidade

```bash
vektor csi dataset --scenario 3gpp_uma --speeds 3,30,60,120 --seeds 3 --slots 2000 --workers 2 \
    --set deployment.params.n_rings=1 --set deployment.params.ue_per_cell=4 --out csi_test
vektor csi evaluate --dataset csi_test -p none -p linear -p ar -p wiener -p kalman \
    -p gru=models/gru.npz -p transformer=models/tfm.onnx --horizons 0:24
```

O conjunto de teste é um conjunto de dados separado com a semente 3 (realizações de desvanecimento não vistas no treinamento). A
tabela mostra o CQI de banda larga (wideband): NMSE = Σ(x̂−x)²/Σ(x−x̄_u)², em que 1 = tão bom quanto o CQI médio do UE e ≈ 2 = uma amostra
antiga descorrelacionada. "acerto" é P(CQI previsto = CQI recente) e "super" é P(CQI previsto > CQI recente). O
horizonte é de 12 slots (6 ms), uma idade típica no uso.

| v [km/h] | none NMSE / acerto / super | linear | AR(4) LS | Wiener | Kalman | GRU | Transformer |
|---:|---|---:|---:|---:|---:|---:|---:|
| 3 | 0,27 / 63 % / 18 % | 0,44 | **0,23** / 61 % / 19 % | 0,26 | 0,30 | 0,24 | 0,30 |
| 30 | 1,74 / 28 % / 36 % | 6,5 | 1,07 / 30 % / 36 % | 1,05 | **1,01** | 1,03 | 1,03 |
| 60 | 1,88 / 27 % / 37 % | 7,0 | 1,10 | 1,08 | **1,04** | 1,05 | 1,05 |
| 120 | 2,02 / 26 % / 38 % | 7,3 | 1,11 | 1,09 | **1,06** | 1,08 | 1,08 |

Interpretação:

- A **3 km/h** o relatório ainda é informativo (NMSE 0,27). O AR ganha um pouco (0,23), e o filtro de Kalman (AR(1)) e o
  Transformer perdem um pouco.
- A partir de **30 km/h** o CQI medido 4–8,5 ms antes é descorrelacionado do desvanecimento no instante de uso
  (NMSE ≈ 2). Todo preditor razoável fica em NMSE ≈ 1,0–1,1. Isso é **encolhimento para a média do UE**: nenhum
  preditor consegue seguir um desvanecimento que já descorrelacionou, e o GRU e o Transformer aprendem o mesmo que o
  Wiener / Kalman. O RMSE cai de 1,9 para 1,4 passos de CQI e a taxa de CQI exato sobe de 27 % para 30 %. A taxa de
  superestimação quase não muda (36–38 %), porque a previsão é arredondada de volta para um CQI inteiro.
- A **extrapolação linear** amplifica o ruído e não deve ser usada.

Para coeficientes de canal (`vektor csi evaluate --jakes`: processo Rayleigh de Clarke/Jakes, relatórios a cada 5 slots,
SNR de 20 dB) a predição consegue seguir a fase do desvanecimento enquanto o horizonte é curto em relação ao tempo de
coerência:

| v [km/h] | horizonte | none | AR(4) LS | Wiener | Kalman |
|---:|---:|---:|---:|---:|---:|
| 3 | 10 slots | −12,5 dB | **−14,8 dB** | −12,8 dB | −10,3 dB |
| 30 | 5 slots | +0,1 dB | **−6,8 dB** | −5,7 dB | −1,1 dB |
| 30 | 10 slots | +4,1 dB | **−1,1 dB** | −1,0 dB | +0,7 dB |
| 60 | 5 slots | +4,1 dB | +0,2 dB | 0,0 dB | 0,0 dB |
| 120 | 5 slots | +2,2 dB | +0,4 dB | +0,2 dB | 0,0 dB |

A 60–120 km/h, um relatório a cada 2,5 ms amostra o desvanecimento abaixo da sua taxa de Nyquist (2·f_D = 390–780 Hz), e
nada supera 0 dB (prever zero). Ali são necessários pilotos mais densos, não um preditor melhor.

## 5. Efeito em nível de sistema: BLER e vazão

```bash
vektor csi evaluate --system --scenario 3gpp_uma --speeds 3,30,60,120 --seeds 3 --slots 2000 --workers 2 \
    -p none -p ar -p kalman -p gru=nn --olla on,off \
    --set deployment.params.n_rings=1 --set deployment.params.ue_per_cell=4 --out csi_eval
```

A grade cobre 84 UEs, buffer cheio, PF, relatórios de CQI, MIESM, HARQ NR (IR) e alvo de BLER de 10 %, com a semente 3 e
uma execução por célula da tabela. A tabela dá a BLER da primeira transmissão e a vazão média por UE [Mbit/s]:

| v [km/h] | OLLA | none | AR(4) | Kalman | GRU |
|---:|:---:|---|---|---|---|
| 3 | ligado | 0,100 / 8,22 | 0,101 / 8,18 | 0,101 / 8,01 | 0,101 / 8,19 |
| 3 | desligado | 0,102 / 8,34 | 0,093 / 8,22 | 0,105 / 8,06 | 0,096 / 8,25 |
| 30 | ligado | 0,127 / 4,93 | 0,119 / 4,78 | 0,117 / 4,84 | 0,118 / 4,76 |
| 30 | desligado | **0,522** / 5,82 | 0,400 / 5,52 | 0,378 / 5,50 | 0,378 / 5,47 |
| 60 | ligado | 0,131 / 4,68 | 0,121 / 4,61 | 0,120 / 4,61 | 0,120 / 4,57 |
| 60 | desligado | **0,583** / 5,62 | 0,463 / 5,28 | 0,444 / 5,25 | 0,442 / 5,27 |
| 120 | ligado | 0,130 / 4,67 | 0,122 / 4,61 | 0,120 / 4,60 | 0,121 / 4,54 |
| 120 | desligado | **0,578** / 5,62 | 0,454 / 5,30 | 0,438 / 5,26 | 0,436 / 5,25 |

Interpretação dos resultados:

- A predição **reduz a BLER**. Sem OLLA, a BLER a 30–120 km/h cai de 0,52–0,58 para 0,38–0,46. Com OLLA ela cai de
  0,13 para 0,12, perto do alvo.
- Ela **não aumenta a vazão** neste cenário. A vazão média por UE fica 0,5–6 % menor com predição, e o 5º percentil
  também cai. Encolher todo CQI para a média do UE remove os "picos" desatualizados que o PF usa para escolher UEs. Com buffer
  cheio e HARQ com redundância incremental, a maioria das primeiras transmissões que falham é recuperada, então um
  MCS otimista é pouco punido. Note também que, sem predição, OLLA desligado dá mais vazão que OLLA ligado (5,8 vs
  4,9 Mbit/s) com BLER de 52 %. O próprio alvo de 10 % não é ótimo em vazão com CSI envelhecida.
- Kalman e GRU são os melhores a 30–120 km/h. A 3 km/h nada ajuda muito.

Em resumo, com CQI de 4–8,5 ms a ≥ 30 km/h, a previsão no domínio do CQI só consegue encolher para a média. Isso
corrige a BLER, mas não a vazão. Ganhos reais precisam de CSI mais recente ou mais densa (`period_slots` menor, predição
de canal com base no SRS, tabela de coeficientes do §4), de um alvo de BLER ajustado à CSI envelhecida ou de um
escalonador que use o relatório e a previsão. A última opção é uma boa tarefa para um escalonador DRL (próxima seção).

## 6. Usar em um escalonador DRL

A observação `ue_features_csi` acrescenta três colunas ao `ue_features`: o CQI envelhecido, o Δ previsto − reportado e
o horizonte de predição. Com qualquer outro modelo de CSI elas ficam neutras.

```yaml
rl:
  observation: {name: ue_features_csi, params: {relative: true}}
```

## 7. Escrever o seu próprio preditor

```bash
vektor new csi_predictor --from ar --name my_pred
pytest my_pred          # testes de contrato (vektorran.testing)
```

Herde de `CsiPredictorBase` e sobrescreva `_forecast(ue, t_target)`. A classe base guarda o histórico por UE e oferece
`window()`, `last()`, `horizon_steps()`, `autocov()` e `lagged_normal_eq()`. Verifique a classe com
`assert_contracts("csi_predictor", MeuPreditor)` e compare-a com os preditores embutidos no mesmo conjunto de teste:

```python
from vektorran.phy.prediction.dataset import load_csi_dataset
from vektorran.phy.prediction.evaluation import offline_nmse

rows = offline_nmse(load_csi_dataset("csi_test"), {"ar": "ar", "meu": MeuPreditor}, horizons=[8, 12, 16])
```

Em um cenário, carregue-o com `plugins: [./my_pred.py]` e escolha `predictor: {name: my_pred}`.
