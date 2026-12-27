# Especificação: predição de CSI / canal no instante de uso

> Kinds: `csi_predictor` (novo), `csi` (`csi/predictive`). Módulos: `phy/prediction/`, `phy/csi_predict.py`,
> `cli/csi_tools.py`, `rl/csi_pred_obs.py`.
> Dependências: `csi_harq_la.md` (relatórios de CSI, OLLA), `link_abstraction.md` (CQI pela BLER-alvo), `fading.md`
> (Doppler), `rl.md` (observações).
> Clean-room: TS 38.214, TR 38.843 e a literatura citada.

## 1. Problema: envelhecimento da CSI

O gNB adapta o MCS com base em um relatório de CSI medido *anteriormente*. Com CSI periódica, o relatório de um UE é medido a cada `P` slots
e pode ser usado `d` slots depois (n_CSI_ref = 4·2^μ slots = 4 ms para relatórios periódicos / semipersistentes com um
recurso, TS 38.214 §5.2.2.5). Assim, quando o gNB o usa no slot `t`, a sua idade é

    idade(t) = t − t_med ∈ [d, d + P − 1]   (slots)

No cenário `3gpp_uma` (μ = 1, `P` = 10 slots, `d` = 8 slots) os relatórios têm 4,0–8,5 ms de idade. O desvanecimento
em pequena escala perde a correlação ao longo do tempo de coerência T_c ≈ 0,423 / f_D (modelo de Clarke, f_D = v·f_c / c):

| v [km/h] | f_D em 3,5 GHz [Hz] | T_c [ms] | idade / T_c (4–8,5 ms) |
|---:|---:|---:|---:|
| 3 | 9,7 | 43,5 | 0,09–0,20 |
| 30 | 97 | 4,35 | 0,9–2,0 |
| 60 | 195 | 2,17 | 1,8–3,9 |
| 120 | 389 | 1,09 | 3,7–7,8 |

A partir de ~30 km/h, o relatório informa pouco sobre o desvanecimento no instante de uso. Um relatório obtido em um pico de
desvanecimento leva a um MCS alto demais para o canal real, e a BLER da primeira transmissão fica bem acima do alvo.
O OLLA (Nakamura et al. 2002) corrige parcialmente esse efeito somando um deslocamento (offset) negativo. Esse deslocamento, porém, é um único viés por
UE: reduz a vazão de todas as transmissões e não acompanha o desvanecimento. A *predição de CSI* estima a CSI no instante
de uso a partir do histórico de relatórios. Ela acrescenta um novo bloco plugável entre o relatório e o seu uso.

## 2. Escopo

- Relatórios de CSI de DL de qualquer modelo `csi` (`ideal`, `cqi`, `mimo`): SINR efetiva de banda larga
  (`sinr_eff_db`), CQI de banda larga e de sub-banda, SINR por RB. RI e PMI passam sem alteração.
- Preditores online (aprendem com os relatórios entregues até o momento, sem oráculo) e preditores treinados offline (redes
  neurais treinadas com conjuntos de dados do simulador).
- A predição de coeficientes de canal é suportada pelos preditores (atributos complexos). O caminho SISO do motor
  expõe apenas ganhos de potência. Por isso, a predição no domínio dos coeficientes é avaliada offline com processos de
  Clarke/Jakes (§7.2) e ainda não está integrada ao caminho MIMO (§10).

## 3. Onde se encaixa: `csi/predictive`

```
csi.measure(t)  →  modelo de CSI base (fila, atraso)  →  report (envelhecido)  ─┐
                                                                               ├→ csi_predictor.update(reports novos)
                                                                               └→ csi_predictor.predict(ue, t + k)  →  LA / escalonador
```

`csi/predictive` é um componente `csi` que encapsula um modelo de CSI base (`base: {name, params}`, padrão `cqi`) e um
preditor (`predictor: {name, params}`, padrão `none`). A cada slot ele:

1. chama `base.available(t)`; os relatórios cujo slot de medição `t − idade` é novo são passados a `predictor.update`
   como uma linha de atributos (features) por UE (os campos presentes no relatório, na ordem `sinr_eff_db`, `cqi_wb`, `cqi_sb[S]`,
   `sinr_rb_db[B]`; o parâmetro `fields` escolhe um subconjunto);
2. faz a predição para todo UE válido em `t + extra_horizon_slots` (padrão 0: o PDSCH é enviado no slot da decisão);
3. grava a predição nos mesmos campos. Os CQIs são arredondados e limitados a 0..15, e as SINRs por RB
   retornam à escala linear. A adaptação de enlace e o escalonador recebem um `CsiReport` comum.

O `PredictedCsiReport` retornado também contém o relatório original `reported` e `horizon_slots` [U].

**Padrão.** `predictor: none` retorna intacto o objeto de relatório do modelo base. Um cenário que não usa
`csi/predictive`, ou que o usa com `none`, é **idêntico bit a bit** ao modelo base (teste de regressão). Handover:
`invalidate(ue)` é repassado ao modelo base e chama `predictor.forget(ue)`.

**Diagnóstico.** Com `track_truth: true`, o componente calcula, a cada slot, o relatório *atual* que o UE enviaria se
medisse naquele instante. Ele usa o próprio mapeamento do modelo base (`CqiCsi.report_values`: CQI pela BLER-alvo, codificação
diferencial de sub-banda). Em seguida, acumula as estatísticas de erro do §7.1 para o relatório envelhecido e para a predição
(`stats()`). `record: true` armazena os relatórios entregues e o valor verdadeiro por slot (conjuntos de dados, §6). Ambos exigem o
caminho de medição SISO (SINR por RB de cada UE a cada slot).

## 4. Kind `csi_predictor`

```python
class CsiPredictor(Protocol):                 # core/interfaces/protocols.py
    def update(self, ue: Int[K], t_meas: Int[K], x: Float|Complex[K, F]) -> None
    def predict(self, ue: Int[K], t_target: Int[K] | int) -> Float|Complex[K, F]
    def forget(self, ue: Int[K]) -> None
```

- `update` é chamado na ordem de entrega, possivelmente para um subconjunto dos UEs. `x` é real (dB, CQI) ou complexo
  (coeficientes de canal).
- `predict` deve ser causal: usa apenas o que foi passado a `update`. UEs sem histórico retornam 0. O chamador só solicita
  UEs com relatório válido.
- `forget` descarta o histórico (handover, reinício da sequência de relatórios).

`CsiPredictorBase` (`vektorran.phy.prediction`) implementa a interface com um buffer circular por UE dos últimos
`history` relatórios e funções auxiliares: `window`, `last`, `horizon_steps` (horizonte em períodos de relatório,
fracionário), `autocov` (autocovariâncias enviesadas, por UE ou agregadas) e `lagged_normal_eq` (equações normais de
mínimos quadrados). Um preditor do usuário precisa apenas sobrescrever `_forecast(ue, t_target)`. Consulte o tutorial 12 e
`vektor new csi_predictor --from ar`.

**Contratos** (`vektorran.testing`, `assert_contracts("csi_predictor", cls)`): formas da saída, valores finitos e
determinismo com entregas parciais (obrigatório); `forget` e alvos escalares (obrigatório); a predição de uma sequência constante
deve ser a própria constante, e a predição no horizonte 0 deve ficar próxima do último relatório (recomendado).

## 5. Métodos

Notação: x(n) é o n-ésimo relatório de um UE (coluna de atributo f omitida). Os relatórios são espaçados de Δ slots (período
P). h é o horizonte, em slots, a partir do último relatório; η = h / Δ, em passos de relatório. z = x − x̄, em que x̄ é a média
da janela de histórico (atributos reais). Coeficientes complexos não têm a média removida (`demean: auto`).

### 5.1 Referências clássicas (baselines) (`phy/prediction/classical.py`)

| nome | previsão | notas |
|---|---|---|
| `none` | x̂ = x(n) | retenção de ordem zero, *sem predição*; o preditor é contornado (idêntico bit a bit) |
| `last_value` | x̂ = x(n) | igual ao anterior, mas passando pelo pipeline (referência "sample-and-hold" da TR 38.843) |
| `linear` | x(n) + d·η·(x(n) − x(n−1)) | extrapolação de primeira ordem, η limitado a `max_steps` |
| `ar` | AR(p) iterado: ẑ(n+1) = Σ_k a_k z(n+1−k) | `method: ls` (método da covariância, padrão) ou `yw` (Yule–Walker) |
| `wiener` | LMMSE direto de h passos: a_h = R⁻¹ [r(h) … r(h+p−1)]ᵀ | Wiener (1949); Kay (1993) §12 |
| `kalman` | m̂ + ρ^h ẑ | nível local + AR(1), passo de tempo = 1 slot |

- **AR(p), mínimos quadrados** (Brockwell & Davis 1991 §8.7; Duel-Hallen 2007): a = (Σ φᴴφ + λI)⁻¹ Σ φᴴ z(n+1) com
  φ = [z(n), …, z(n−p+1)] sobre a janela de histórico (agregado sobre as colunas de atributos do UE). λ é uma carga
  diagonal (`ridge` · traço / p). Horizontes fracionários interpolam linearmente entre passos inteiros. Yule–Walker
  (`method: yw`) usa as autocovariâncias enviesadas. Esse método é estável por construção, mas enviesado em direção a zero em
  janelas curtas de dados que variam lentamente; por isso, LS é o padrão.
- **Wiener**: as mesmas autocovariâncias, resolvidas diretamente para cada horizonte (sem propagação de erro pela
  recursão).
- **Agregação**: `pooling: ue` (padrão) faz o ajuste por UE quando já existem `min_fit` (2p+4) relatórios e, antes disso, usa
  o ajuste agregado dos outros UEs. `pooling: all` usa um único ajuste para todos os UEs, o que é adequado para estatísticas
  estacionárias, por exemplo, a mesma velocidade para todos os UEs.
- **Kalman** (Kalman 1960; Harvey 1989): estado [m, z], m(t+τ) = m(t) + w_m (var q·τ), z(t+τ) = ρ^τ z(t) + w_z (var
  σ_z²(1−ρ^{2τ})), relatório x = m + z + v (var r). O passo τ é o espaçamento real em slots; assim, o filtro aceita
  qualquer período, deslocamentos defasados e relatórios ausentes. Quando não são fornecidos, ρ e σ_z² são estimados online a
  partir da autocovariância de atraso (lag) 1 dos relatórios (ρ_slot = ρ_report^{1/Δ}). Um AR(1) não representa a autocorrelação
  oscilante de Clarke J₀(2πf_D τ). Preditores de Kalman para coeficientes usam modelos de estado AR de ordem maior
  (Baddour & Beaulieu 2005; Kim et al. 2021); este preditor visa o domínio dB / CQI.

### 5.2 Preditores aprendidos (`phy/prediction/learned.py`, `training.py`)

Modelos de sequência univariados aplicados a cada par (UE, coluna de atributo). A entrada são os últimos `window` (L = 8)
relatórios, como L tokens de 4 valores: [(x_k − x_n)/s, (t_k − t_n)/T, h/T, (x̄ − x_n)/s]. Aqui s é o desvio-padrão dos
alvos de treinamento (x_true − x_n), T = P, e x̄ é a média dos `history` (32) relatórios. A saída é (x̂ − x_n)/s, uma correção
sobre o último relatório. Assim, a rede não precisa conhecer o nível absoluto de SINR e tem acesso à mesma média de janela longa que os
preditores AR/Wiener.

| arquitetura | camadas | exportação |
|---|---|---|
| `gru` | GRU(4→H) + cabeça linear no último estado (Cho et al. 2014) | ONNX + `.npz` NumPy |
| `lstm` | LSTM(4→H) + cabeça linear | ONNX |
| `transformer` | embedding linear + posições aprendidas + encoder (2 cabeças, `layers` camadas) + cabeça no último token (Vaswani et al. 2017; Jiang et al. 2022) | ONNX |

`csi_predictor/nn` executa um GRU `.npz` em NumPy puro (sem PyTorch e sem ONNX Runtime) ou qualquer modelo `.onnx` com o
ONNX Runtime (extra `onnx`). Com `model: null` ele usa o GRU distribuído no pacote (`gru_cqi_uma.npz`, treinado no
conjunto de dados de CQI do tutorial 12, 3–120 km/h). O treinamento requer o PyTorch (extra `ml`, `pip install 'vektorran[ml]'`).
Sem ele, `vektor csi train` falha com uma mensagem clara e `--model ar` continua funcionando.

### 5.3 Domínio da predição

| domínio | atributos | usado por | nota |
|---|---|---|---|
| CQI (base `cqi` padrão) | `cqi_wb`, `cqi_sb[S]` | LA (CQI → SINR) | quantizado; é o que um gNB realmente tem |
| SINR efetiva de banda larga | `sinr_eff_db` (`mode: ideal_sinr`) | LA | modo de pesquisa não quantizado |
| SINR por RB [dB] | `sinr_rb_db[B]` (`ideal`, `perfect`) | LA, escalonadores seletivos em frequência | |
| coeficientes de canal | complexo [K,F] | offline (§7.2) | caminho MIMO: trabalho futuro |

Prever a *potência* (dB) é mais fácil que prever os *coeficientes*. Para horizontes acima de cerca de um tempo de coerência, o melhor
preditor linear no domínio dB tende à média por UE (encolhimento), o que já remove o viés otimista de um relatório obtido
em um pico de desvanecimento. A predição de coeficientes consegue acompanhar a fase do desvanecimento (ganhos de predição
em uma fração do comprimento de onda, Duel-Hallen 2007), mas exige pilotos densos (SRS / CSI-RS a cada poucos
slots).

## 6. Conjuntos de dados e treinamento

`vektor csi dataset --scenario X --speeds 3,30,60,120 --seeds 1,2 --slots 2000 --out DIR [--set k=v] [--workers N]`
executa uma simulação por par (velocidade, semente). O modelo de CSI base do cenário é encapsulado em `csi/predictive` com
`record: true`. A velocidade define o Doppler do modelo de desvanecimento (`channel.fading.params.speed_kmh`).
`--speed-mode mobility` faz os UEs se moverem, o que acrescenta variações de larga escala. Cada execução grava um
`.npz` `vektorran-csi-v1` (escrito de forma atômica; arquivos existentes são ignorados, de modo que o comando pode ser retomado). Ele
contém os relatórios entregues (`ev_slot`, `ev_ue`, `ev_t_meas`, `ev_x[E,F]`), o relatório atual de cada UE a cada slot
(`truth[T,U,F]`, `truth_valid`, `truth_slot`) e metadados JSON (atributos, atraso, período, μ, f_c, velocidade,
semente).

`vektor csi train DIR --model gru|lstm|transformer|ar [--window 8] [--epochs 30] [--threads 2] --out CAMINHO` monta
os pares (histórico envelhecido → relatório atual). Os relatórios são reproduzidos na ordem de entrega. Após cada
entrega, a janela dos UEs que entregaram relatório é pareada com o valor verdadeiro h slots depois da medição, com h ~ U{0..d+2P}. Os
pares ficam em cache em `CAMINHO.pairs.npz`. O conjunto de validação é formado pelas execuções da maior semente (realizações de
desvanecimento não vistas). O treinamento usa Adam, MSE sobre a correção normalizada e seleção da melhor época de validação. Um
ponto de verificação (checkpoint) é gravado a cada época em `CAMINHO.ckpt.pt`, a partir do qual o treinamento pode ser retomado. O comando grava `CAMINHO.onnx` + `CAMINHO.json`
(+ `CAMINHO.npz` para o GRU). `--model ar` ajusta coeficientes AR agregados e grava
`{"name": "ar", "params": {"coeffs": [...]}}`.

## 7. Métricas e avaliação

### 7.1 Exatidão da predição

- **NMSE (domínio dB / CQI)**: NMSE = Σ(x̂ − x)² / Σ(x − x̄_u)², em que x é o relatório atual no instante de uso e x̄_u é a
  média de x por UE. NMSE = 1 significa "tão bom quanto conhecer a média do UE"; uma amostra antiga e descorrelacionada
  resulta em NMSE ≈ 2. Usa-se essa normalização porque Σx² depende da origem arbitrária de uma escala em dB ou CQI.
- **NMSE (coeficientes)**: NMSE = Σ|ĥ − h|² / Σ|h|² (KPI intermediário da TR 38.843 para predição de CSI; Jiang &
  Schotten 2020; Kim et al. 2021). O SGCS (similaridade de cosseno generalizada ao quadrado dos autovetores), o outro
  KPI da TR 38.843, requer o caminho MIMO (§10).
- **RMSE** (unidades de dB ou CQI) e **viés** (média de x̂ − x: positivo = otimista).
- **Acerto de CQI**: P(round(x̂_wb) = CQI_wb) e a taxa de superestimação P(round(x̂_wb) > CQI_wb). É a superestimação
  que leva a BLER acima do alvo.

`vektor csi evaluate --dataset DIR -p rótulo=nome ... --horizons 0:24` reporta essas métricas em função do horizonte h
(slots após a medição) para cada velocidade. Os preditores são reproduzidos pela mesma API usada no simulador; assim,
preditores do usuário são avaliados da mesma forma. `--jakes` fornece o NMSE dos coeficientes em função do horizonte. A entrada é um
processo de Clarke/Jakes (soma de senoides, Zheng & Xiao 2002) observado a cada 5 slots com SNR de 20 dB.

### 7.2 Efeito em nível de sistema

`vektor csi evaluate --system --scenario X --speeds 3,30,60,120 -p none=none -p ar=ar -p gru=nn --olla on,off`
executa a grade (velocidade × preditor × OLLA ativado/desativado × semente) com `track_truth` e reporta a BLER da primeira
transmissão (`initial_bler`), a vazão média / 5º percentil por UE e as estatísticas de exatidão online. Uma linha JSON
é gravada por execução concluída (`system.jsonl`); assim, uma grade interrompida pode ser retomada. São usados no máximo
`--workers` processos.

A TR 38.843 adota a mesma estrutura: KPIs intermediários (NMSE/SGCS) comparados a uma referência sample-and-hold e a preditores
não baseados em IA/ML, seguidos da vazão em nível de sistema.

## 8. Gancho (hook) de RL

`observation/ue_features_csi` (em `rl/csi_pred_obs.py`) = `ue_features` + `cqi_reported` (CQI de banda larga envelhecido /
15), `cqi_pred_delta` (clip((previsto − reportado)/8 + 0,5, 0, 1)) e `pred_horizon` (clip(h/ref, 0, 2)/2). Sem
`csi/predictive`, as colunas extras são neutras (Δ = 0,5, horizonte = idade do relatório); assim, a mesma política funciona com
qualquer modelo de CSI. Um escalonador de DRL pode, assim, aprender o quanto confiar no relatório e na predição, por exemplo
para preferir UEs cujo CQI previsto está subindo.

## 9. Testes (`tests/test_csi_prediction.py`)

- Contratos de todo `csi_predictor` e de `csi/predictive`. Eles também são executados pela fixture genérica
  `vektor_component`.
- AR(2) com coeficientes conhecidos: LS e Yule–Walker os recuperam (agregado ±0,04, média dos ajustes por UE ±0,05).
  A previsão AR de um passo é igual à média condicional a·x(n) e os horizontes fracionários são interpolados.
- Kalman no seu próprio modelo de estado: a variância do erro de predição de um passo é igual à variância de inovação
  do filtro (±6 %), com viés zero, e o filtro supera o último valor.
- O AR-LS supera o último valor em ≥ 3 dB em coeficientes de Jakes a 30 km/h.
- Padrão idêntico bit a bit: `csi/predictive` + `none` produz o mesmo resumo e o mesmo estado do modelo base.
  `last_value` pelo pipeline também produz o mesmo resumo. A CSI padrão do motor não mudou.
- A 120 km/h, o relatório envelhecido tem NMSE > 1,5 e o AR o reduz em ≥ 0,3 (`track_truth`).
- Lento (`-m slow`): conjunto de dados (2 velocidades × 2 sementes) → geração retomável → treinamento de GRU (2 épocas; saídas
  NumPy e ONNX concordam até 1e-4; retomada do treinamento) → NMSE offline → grade em nível de sistema (retomável).

## 10. Limitações / trabalho futuro

- A predição de coeficientes de canal não está integrada ao caminho MIMO. Isso exigiria o canal branqueado `h_white`
  de cada UE a cada slot, o pré-codificador / PMI recalculado a partir do canal previsto e do SGCS.
- Os preditores são causais, mas não são informados do atraso escalonamento→PDSCH, a menos que
  `extra_horizon_slots` seja definido.
- O preditor aprendido é univariado: sem estrutura entre sub-bandas ou entre UEs e sem entrada de velocidade. Modelos
  multivariados e de grafo são extensões naturais.
- `track_truth` usa a medição de CSI do slot (interferência do slot anterior), não a SINR da transmissão real.

## 11. Referências

As referências são as mesmas da versão em inglês (`csi_prediction.md` §11): 3GPP TS 38.214 V17 §5.2.1.4, §5.2.2.1,
§5.2.2.5; 3GPP TR 38.843 V18.0.0 §5.1, §6.2; Clarke (1968); Zheng & Xiao (2002); Wiener (1949); Kalman (1960);
Brockwell & Davis (1991); Harvey (1989); Kay (1993); Duel-Hallen, Hu & Hallen (2000); Duel-Hallen (2007); Baddour &
Beaulieu (2005); Jiang & Schotten (2020); Kim et al. (2021); Jiang, Cui, Ng & Dai (2022); Cho et al. (2014); Vaswani
et al. (2017); Nakamura, Awad & Vadgama (2002).
