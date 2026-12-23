# Spec: predição de CSI / canal no instante de uso

> Kinds: `csi_predictor` (novo), `csi` (`csi/predictive`). Módulos: `phy/prediction/`, `phy/csi_predict.py`,
> `cli/csi_tools.py`, `rl/csi_pred_obs.py`.
> Dependências: `csi_harq_la.md` (reports de CSI, OLLA), `link_abstraction.md` (CQI pelo BLER-alvo), `fading.md`
> (Doppler), `rl.md` (observações).
> Clean-room: TS 38.214, TR 38.843 e a literatura citada.

## 1. Problema: envelhecimento da CSI

O gNB adapta o MCS a um report de CSI medido *antes*. Com CSI periódica, o report de um UE é medido a cada `P` slots
e pode ser usado `d` slots depois (n_CSI_ref = 4·2^μ slots = 4 ms para reports periódicos / semi-persistentes com um
recurso, TS 38.214 §5.2.2.5). Assim, quando o gNB o usa no slot `t`, a sua idade é

    idade(t) = t − t_med ∈ [d, d + P − 1]   (slots)

No cenário `3gpp_uma` (μ = 1, `P` = 10 slots, `d` = 8 slots) os reports têm 4,0–8,5 ms de idade. O desvanecimento
rápido descorrelaciona ao longo do tempo de coerência T_c ≈ 0,423 / f_D (modelo de Clarke, f_D = v·f_c / c):

| v [km/h] | f_D em 3,5 GHz [Hz] | T_c [ms] | idade / T_c (4–8,5 ms) |
|---:|---:|---:|---:|
| 3 | 9,7 | 43,5 | 0,09–0,20 |
| 30 | 97 | 4,35 | 0,9–2,0 |
| 60 | 195 | 2,17 | 1,8–3,9 |
| 120 | 389 | 1,09 | 3,7–7,8 |

A partir de ~30 km/h o report diz pouco sobre o desvanecimento no instante de uso. Um report tirado num pico de
desvanecimento leva a um MCS alto demais para o canal real, e a BLER da primeira transmissão sobe bem acima do alvo.
O OLLA (Nakamura et al. 2002) corrige isso em parte somando um offset negativo. O offset, porém, é um único viés por
UE: reduz a vazão de toda transmissão e não acompanha o desvanecimento. A *predição de CSI* estima a CSI no instante
de uso a partir do histórico de reports. Ela acrescenta um novo bloco plugável entre o report e o seu uso.

## 2. Escopo

- Reports de CSI de downlink de qualquer modelo `csi` (`ideal`, `cqi`, `mimo`): SINR efetiva wideband
  (`sinr_eff_db`), CQI wideband e de sub-banda, SINR por RB. RI e PMI passam sem alteração.
- Preditores online (aprendem com os reports entregues até agora, sem oráculo) e preditores treinados offline (redes
  neurais treinadas com datasets do simulador).
- A predição de coeficientes de canal é suportada pelos preditores (features complexas). O caminho SISO do motor só
  expõe ganhos de potência. Por isso, a predição no domínio dos coeficientes é avaliada offline com processos de
  Clarke/Jakes (§7.2) e ainda não está ligada ao caminho MIMO (§10).

## 3. Onde se encaixa: `csi/predictive`

```
csi.measure(t)  →  modelo de CSI base (fila, atraso)  →  report (envelhecido)  ─┐
                                                                               ├→ csi_predictor.update(reports novos)
                                                                               └→ csi_predictor.predict(ue, t + k)  →  LA / escalonador
```

`csi/predictive` é um componente `csi` que envolve um modelo de CSI base (`base: {name, params}`, default `cqi`) e um
preditor (`predictor: {name, params}`, default `none`). A cada slot ele:

1. chama `base.available(t)`; os reports cujo slot de medição `t − idade` é novo são passados a `predictor.update`
   como uma linha de features por UE (os campos presentes no report, na ordem `sinr_eff_db`, `cqi_wb`, `cqi_sb[S]`,
   `sinr_rb_db[B]`; o parâmetro `fields` escolhe um subconjunto);
2. prevê para todo UE válido em `t + extra_horizon_slots` (default 0: o PDSCH é enviado no slot da decisão);
3. escreve a previsão de volta nos mesmos campos. Os CQIs são arredondados e limitados a 0..15 e as SINRs por RB
   voltam ao linear. A adaptação de enlace e o escalonador veem um `CsiReport` comum.

O `PredictedCsiReport` devolvido também carrega o report original `reported` e `horizon_slots` [U].

**Default.** `predictor: none` devolve o objeto de report do modelo base intacto. Um cenário que não usa
`csi/predictive`, ou o usa com `none`, é **idêntico bit a bit** ao modelo base (teste de regressão). Handover:
`invalidate(ue)` é repassado ao modelo base e chama `predictor.forget(ue)`.

**Diagnóstico.** Com `track_truth: true` o componente calcula, a cada slot, o report *fresco* que o UE enviaria se
medisse agora. Ele usa o próprio mapeamento do modelo base (`CqiCsi.report_values`: CQI pelo BLER-alvo, codificação
diferencial de sub-banda). Depois acumula as estatísticas de erro do §7.1 para o report envelhecido e para a previsão
(`stats()`). `record: true` guarda os reports entregues e a verdade por slot (datasets, §6). Ambos precisam do
caminho de medição SISO (SINR por RB de todo UE a cada slot).

## 4. Kind `csi_predictor`

```python
class CsiPredictor(Protocol):                 # core/interfaces/protocols.py
    def update(self, ue: Int[K], t_meas: Int[K], x: Float|Complex[K, F]) -> None
    def predict(self, ue: Int[K], t_target: Int[K] | int) -> Float|Complex[K, F]
    def forget(self, ue: Int[K]) -> None
```

- `update` é chamado na ordem de entrega, possivelmente para um subconjunto dos UEs. `x` é real (dB, CQI) ou complexo
  (coeficientes de canal).
- `predict` deve ser causal: usa só o que foi passado a `update`. UEs sem histórico devolvem 0. Quem chama só pede
  UEs com report válido.
- `forget` descarta o histórico (handover, reinício da cadeia de reports).

`CsiPredictorBase` (`vektorran.phy.prediction`) implementa a interface com um buffer circular por UE dos últimos
`history` reports e funções auxiliares: `window`, `last`, `horizon_steps` (horizonte em períodos de report,
fracionário), `autocov` (autocovariâncias enviesadas, por UE ou agregadas) e `lagged_normal_eq` (equações normais de
mínimos quadrados). Um preditor do usuário só sobrescreve `_forecast(ue, t_target)`. Veja o tutorial 12 e
`vektor new csi_predictor --from ar`.

**Contratos** (`vektorran.testing`, `assert_contracts("csi_predictor", cls)`): formas da saída, valores finitos e
determinismo com entregas parciais (obrigatório); `forget` e alvos escalares (obrigatório); uma sequência constante é
prevista como a constante e a previsão no horizonte 0 fica próxima do último report (recomendado).

## 5. Métodos

Notação: x(n) é o n-ésimo report de um UE (coluna de feature f omitida). Os reports são espaçados de Δ slots (período
P). h é o horizonte a partir do último report em slots, η = h / Δ em passos de report. z = x − x̄, onde x̄ é a média
da janela de histórico (features reais). Coeficientes complexos não têm a média removida (`demean: auto`).

### 5.1 Baselines clássicos (`phy/prediction/classical.py`)

| nome | previsão | notas |
|---|---|---|
| `none` | x̂ = x(n) | retenção de ordem zero, *sem predição*; contornado (idêntico bit a bit) |
| `last_value` | x̂ = x(n) | o mesmo, passando pelo pipeline (baseline "sample-and-hold" da TR 38.843) |
| `linear` | x(n) + d·η·(x(n) − x(n−1)) | extrapolação de primeira ordem, η limitado a `max_steps` |
| `ar` | AR(p) iterado: ẑ(n+1) = Σ_k a_k z(n+1−k) | `method: ls` (método da covariância, default) ou `yw` (Yule–Walker) |
| `wiener` | LMMSE direto de h passos: a_h = R⁻¹ [r(h) … r(h+p−1)]ᵀ | Wiener (1949); Kay (1993) §12 |
| `kalman` | m̂ + ρ^h ẑ | nível local + AR(1), passo de tempo = 1 slot |

- **AR(p), mínimos quadrados** (Brockwell & Davis 1991 §8.7; Duel-Hallen 2007): a = (Σ φᴴφ + λI)⁻¹ Σ φᴴ z(n+1) com
  φ = [z(n), …, z(n−p+1)] sobre a janela de histórico (agregado sobre as colunas de feature do UE). λ é uma carga
  diagonal (`ridge` · traço / p). Horizontes fracionários interpolam linearmente entre passos inteiros. Yule–Walker
  (`method: yw`) usa as autocovariâncias enviesadas. É estável por construção, mas enviesado em direção a zero em
  janelas curtas de dados que variam devagar, por isso LS é o default.
- **Wiener**: as mesmas autocovariâncias, resolvidas diretamente para cada horizonte (sem propagação de erro pela
  recursão).
- **Agregação**: `pooling: ue` (default) ajusta por UE quando já existem `min_fit` (2p+4) reports e, antes disso, usa
  o ajuste agregado dos outros UEs. `pooling: all` usa um único ajuste para todos os UEs. Isso serve para estatísticas
  estacionárias, por exemplo a mesma velocidade para todos os UEs.
- **Kalman** (Kalman 1960; Harvey 1989): estado [m, z], m(t+τ) = m(t) + w_m (var q·τ), z(t+τ) = ρ^τ z(t) + w_z (var
  σ_z²(1−ρ^{2τ})), report x = m + z + v (var r). O passo τ é o espaçamento real em slots, então o filtro aceita
  qualquer período, offsets escalonados e reports faltantes. Quando não são dados, ρ e σ_z² são estimados online a
  partir da autocovariância de lag 1 dos reports (ρ_slot = ρ_report^{1/Δ}). Um AR(1) não representa a autocorrelação
  oscilante de Clarke J₀(2πf_D τ). Preditores de Kalman para coeficientes usam modelos de estado AR de ordem maior
  (Baddour & Beaulieu 2005; Kim et al. 2021); este visa o domínio dB / CQI.

### 5.2 Preditores aprendidos (`phy/prediction/learned.py`, `training.py`)

Modelos de sequência univariados aplicados a cada (UE, coluna de feature). A entrada são os últimos `window` (L = 8)
reports como L tokens de 4 valores: [(x_k − x_n)/s, (t_k − t_n)/T, h/T, (x̄ − x_n)/s]. Aqui s é o desvio-padrão dos
alvos de treino (x_true − x_n), T = P, e x̄ é a média dos `history` (32) reports. A saída é (x̂ − x_n)/s, uma correção
ao último report. Assim a rede não precisa conhecer o nível absoluto de SINR e vê a mesma média de janela longa que os
preditores AR/Wiener.

| arquitetura | camadas | exportação |
|---|---|---|
| `gru` | GRU(4→H) + cabeça linear no último estado (Cho et al. 2014) | ONNX + `.npz` NumPy |
| `lstm` | LSTM(4→H) + cabeça linear | ONNX |
| `transformer` | embedding linear + posições aprendidas + encoder (2 cabeças, `layers` camadas) + cabeça no último token (Vaswani et al. 2017; Jiang et al. 2022) | ONNX |

`csi_predictor/nn` roda um GRU `.npz` em NumPy puro (sem PyTorch e sem ONNX Runtime) ou qualquer modelo `.onnx` com o
ONNX Runtime (extra `onnx`). Com `model: null` ele usa o GRU distribuído no pacote (`gru_cqi_uma.npz`, treinado no
dataset de CQI do tutorial 12, 3–120 km/h). O treino precisa do PyTorch (extra `ml`, `pip install 'vektorran[ml]'`).
Sem ele, `vektor csi train` falha com uma mensagem clara e `--model ar` continua funcionando.

### 5.3 Domínio da predição

| domínio | features | usado por | nota |
|---|---|---|---|
| CQI (base `cqi` default) | `cqi_wb`, `cqi_sb[S]` | LA (CQI → SINR) | quantizado; é o que um gNB realmente tem |
| SINR efetiva wideband | `sinr_eff_db` (`mode: ideal_sinr`) | LA | modo de pesquisa não quantizado |
| SINR por RB [dB] | `sinr_rb_db[B]` (`ideal`, `perfect`) | LA, escalonadores seletivos em frequência | |
| coeficientes de canal | complexo [K,F] | offline (§7.2) | caminho MIMO: trabalho futuro |

Prever a *potência* (dB) é mais fácil que prever os *coeficientes*. Além de cerca de um tempo de coerência, o melhor
preditor linear no domínio dB tende à média por UE (encolhimento), o que já remove o viés otimista de um report tirado
num pico de desvanecimento. A predição de coeficientes consegue seguir a fase do desvanecimento (ganhos de predição
numa fração do comprimento de onda, Duel-Hallen 2007), mas precisa de pilotos densos (SRS / CSI-RS a cada poucos
slots).

## 6. Datasets e treino

`vektor csi dataset --scenario X --speeds 3,30,60,120 --seeds 1,2 --slots 2000 --out DIR [--set k=v] [--workers N]`
roda uma simulação por (velocidade, semente). O modelo de CSI base do cenário é envolvido em `csi/predictive` com
`record: true`. A velocidade define o Doppler do modelo de desvanecimento (`channel.fading.params.speed_kmh`).
`--speed-mode mobility` faz os UEs se moverem, o que acrescenta variações de larga escala. Cada execução grava um
`.npz` `vektorran-csi-v1` (escrito atomicamente; arquivos existentes são pulados, então o comando é retomável). Ele
contém os reports entregues (`ev_slot`, `ev_ue`, `ev_t_meas`, `ev_x[E,F]`), o report fresco de todo UE a cada slot
(`truth[T,U,F]`, `truth_valid`, `truth_slot`) e metadados JSON (features, atraso, período, μ, f_c, velocidade,
semente).

`vektor csi train DIR --model gru|lstm|transformer|ar [--window 8] [--epochs 30] [--threads 2] --out CAMINHO` monta
os pares (histórico envelhecido → report fresco). Os reports são reproduzidos na ordem de entrega. Depois de cada
entrega, a janela dos UEs que entregaram é pareada com a verdade h slots depois da medição, com h ~ U{0..d+2P}. Os
pares ficam em cache em `CAMINHO.pairs.npz`. A divisão de validação são as execuções da maior semente (realizações de
desvanecimento não vistas). O treino usa Adam, MSE sobre a correção normalizada e a melhor época de validação. Um
checkpoint é gravado a cada época em `CAMINHO.ckpt.pt` e retomado. O comando grava `CAMINHO.onnx` + `CAMINHO.json`
(+ `CAMINHO.npz` para o GRU). `--model ar` ajusta coeficientes AR agregados e grava
`{"name": "ar", "params": {"coeffs": [...]}}`.

## 7. Métricas e avaliação

### 7.1 Exatidão da predição

- **NMSE (domínio dB / CQI)**: NMSE = Σ(x̂ − x)² / Σ(x − x̄_u)², onde x é o report fresco no instante de uso e x̄_u a
  média de x por UE. NMSE = 1 significa "tão bom quanto conhecer a média do UE"; uma amostra antiga descorrelacionada
  dá NMSE ≈ 2. Usa-se essa normalização porque Σx² depende do offset arbitrário de uma escala em dB ou CQI.
- **NMSE (coeficientes)**: NMSE = Σ|ĥ − h|² / Σ|h|² (KPI intermediário da TR 38.843 para predição de CSI; Jiang &
  Schotten 2020; Kim et al. 2021). O SGCS (similaridade cosseno generalizada ao quadrado dos autovetores), o outro
  KPI da TR 38.843, precisa do caminho MIMO (§10).
- **RMSE** (unidades de dB ou CQI) e **viés** (média de x̂ − x: positivo = otimista).
- **Acerto de CQI**: P(round(x̂_wb) = CQI_wb) e a taxa de superestimação P(round(x̂_wb) > CQI_wb). A superestimação é
  o que leva a BLER acima do alvo.

`vektor csi evaluate --dataset DIR -p rótulo=nome ... --horizons 0:24` reporta essas métricas contra o horizonte h
(slots depois da medição) para cada velocidade. Os preditores são reproduzidos pela mesma API usada no simulador, então
preditores do usuário são avaliados do mesmo jeito. `--jakes` dá o NMSE de coeficientes vs horizonte. A entrada é um
processo de Clarke/Jakes (soma de senoides, Zheng & Xiao 2002) observado a cada 5 slots com SNR de 20 dB.

### 7.2 Efeito em nível de sistema

`vektor csi evaluate --system --scenario X --speeds 3,30,60,120 -p none=none -p ar=ar -p gru=nn --olla on,off`
roda a grade (velocidade × preditor × OLLA ligado/desligado × semente) com `track_truth` e reporta a BLER da primeira
transmissão (`initial_bler`), a vazão média / 5º percentil por UE e as estatísticas de exatidão online. Uma linha JSON
é gravada por execução terminada (`system.jsonl`), então uma grade interrompida é retomada. São usados no máximo
`--workers` processos.

A TR 38.843 usa a mesma estrutura: KPIs intermediários (NMSE/SGCS) contra um baseline sample-and-hold e preditores
não-IA/ML, seguidos da vazão em nível de sistema.

## 8. Hook de RL

`observation/ue_features_csi` (em `rl/csi_pred_obs.py`) = `ue_features` + `cqi_reported` (CQI wideband envelhecido /
15), `cqi_pred_delta` (clip((previsto − reportado)/8 + 0,5, 0, 1)) e `pred_horizon` (clip(h/ref, 0, 2)/2). Sem
`csi/predictive` as colunas extras são neutras (Δ = 0,5, horizonte = idade do report), então a mesma política roda com
qualquer modelo de CSI. Um escalonador DRL pode assim aprender quanto confiar no report e na previsão, por exemplo
para preferir UEs cujo CQI previsto está subindo.

## 9. Testes (`tests/test_csi_prediction.py`)

- Contratos de todo `csi_predictor` e de `csi/predictive`. Eles também rodam pela fixture genérica
  `vektor_component`.
- AR(2) com coeficientes conhecidos: LS e Yule–Walker os recuperam (agregado ±0,04, média dos ajustes por UE ±0,05).
  A previsão AR de um passo é igual à média condicional a·x(n) e horizontes fracionários interpolam.
- Kalman no seu próprio modelo de estado: a variância do erro de predição de um passo é igual à variância de inovação
  do filtro (±6 %), com viés zero, e ele supera o último valor.
- O AR-LS supera o último valor em ≥ 3 dB em coeficientes de Jakes a 30 km/h.
- Default idêntico bit a bit: `csi/predictive` + `none` dá o mesmo resumo e o mesmo estado do modelo base.
  `last_value` pelo pipeline também dá o mesmo resumo. A CSI default do motor não mudou.
- A 120 km/h o report envelhecido tem NMSE > 1,5 e o AR o reduz em ≥ 0,3 (`track_truth`).
- Lento (`-m slow`): dataset (2 velocidades × 2 sementes) → geração retomável → treino de GRU (2 épocas; saídas
  NumPy e ONNX concordam até 1e-4; retomada do treino) → NMSE offline → grade em nível de sistema (retomável).

## 10. Limitações / trabalho futuro

- A predição de coeficientes de canal não está ligada ao caminho MIMO. Isso precisaria do canal branqueado `h_white`
  de todo UE a cada slot, do precoder / PMI recalculado a partir do canal previsto e do SGCS.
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
