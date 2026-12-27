# Especificação: CSI (CQI/PMI/RI), HARQ e adaptação de enlace com OLLA

> Kinds: `csi`, `harq`, `link_adaptation`. Módulos: `phy/csi/`, `phy/harq/`, `phy/la/`.
> Dependências: `phy_tables.md` (tabelas, TBS), `link_abstraction.md` (ESM, BLER, CQI pela BLER-alvo).
> Clean-room: TS 38.214, TS 38.331, TS 38.321 e literatura citada.
> Escopo v1: **enlace de descida, DL (PDSCH)**, 1 TB por UE, ν ≤ 4. Enlace de subida (UL): mesma estrutura, especificação futura.

## 1. Propósito
- `csi`: produzir, por UE, relatórios de CQI (de banda larga e por sub-banda), PMI e RI, com
  periodicidade, deslocamento (offset) e atraso de entrega; manter a "última CSI disponível no gNB".
- `harq`: gerenciar os processos HARQ por UE (novo TB / retransmissão), RV, combinação (Chase ou IR),
  atraso de ACK/NACK, número máximo de transmissões, descarte.
- `link_adaptation`: escolher o MCS (e confirmar ν) a partir da CSI disponível, com a correção da OLLA.

## 2. Ordem no slot (de ARCHITECTURE.md)
Passo 5 (CSI disponível) → 6 (escalonador usa `ctx.csi` e `ctx.harq`; LA escolhe MCS) →
7–8 (SINR, BLER, sorteio ACK/NACK) → 9 (`harq.feedback`, `la.update` OLLA). A
medição de CSI do slot é feita no passo 7 (com a interferência real do slot) e enfileirada
para entrega futura.

## 3. CSI

### 3.1 Interface
```python
class CsiModel(Protocol):                      # kind "csi"
    def measure(self, t: int, sinr_meas: SinrMeasurement) -> None      # passo 7, se t é instante de medida do UE
    def available(self, t: int) -> CsiReport                          # passo 5
@dataclass
class CsiReport:              # tudo [U] ou [U, S] (S sub-bandas), estado no gNB
    cqi_wb: Int[U]            # 0..15
    cqi_sb: Int[U, S]         # 0..15 (já reconstruído a partir do diferencial)
    ri: Int[U]                # 1..4
    pmi: Int[U] | Int[U,S]    # índice de codebook (do kind precoder), −1 se sem PMI
    sinr_eff_db: Float[U]     # opcional, só no modo "ideal_sinr" (não-3GPP, p/ pesquisa)
    age_slots: Int[U]         # t − t_medida
    valid: Bool[U]            # False até o 1º relatório chegar
```
`SinrMeasurement` contém, por UE e por RB, a SINR pós-receptor hipotética para cada rank
ν ∈ {1..RI_max} e PMI candidato (calculada pelo módulo `sinr` com a interferência do slot).

### 3.2 Parâmetros

| Parâmetro | Valor padrão | Faixa | Unidade | Fonte |
|---|---|---|---|---|
| `period_slots` | 10 | {4,5,8,10,16,20,40,80,160,320} | slots | TS 38.331 `CSI-ReportPeriodicityAndOffset` |
| `offset_mode` | `"random"` | `random`, `zero` | – | deslocamento por UE ∈ [0, period) sorteado no reset (fluxo `csi/offset`) |
| `delay_slots` | 4·2^μ (= 4 ms) | 0..256 | slots | atraso medição→uso no gNB. **Corrigido** (era 4 slots): para CSI periódica/semipersistente, o recurso de referência fica pelo menos n_CSI_ref = 4·2^μ_DL slots antes do slot do relatório (5·2^μ_DL com vários recursos), TS 38.214 V17.5.0 §5.2.2.5. Os tempos mínimos de processamento Z/Z′ (§5.4, Tab. 5.4-1/-2; μ = 1: Z′ = 11 a 69 símbolos, até 5 slots) cabem nesse intervalo |
| `mode` | `"3gpp"` | `3gpp`, `ideal_sinr`, `perfect` | – | `perfect` = sem atraso, medição no próprio slot (limite superior) |
| `subband_size_prb` | conforme Tab. §3.4 | 4, 8, 16, 32 | PRB | TS 38.214 Tab. 5.2.1.4-2 |
| `report_subband` | true | bool | – | |
| `subband_differential` | true | bool | – | TS 38.214 Tab. 5.2.2.1-1 |
| `interference` | `"measured"` | `measured`, `full_load` | – | ver §3.5 |
| `ri_max` | min(R, T, `phy.max_layers`, 4) | 1..4 | – | |
| `pmi_enabled` | T > 1 | bool | – | |
| `bler_target` | 0.1 (tab. 1/2), 1e−5 (tab. 3) | (0, 0.5] | – | TS 38.214 §5.2.2.1 |
| `cqi_error_std_db` | 0 | 0..3 | dB | ruído gaussiano opcional sobre γ_eff antes da quantização (estudos de robustez) |

### 3.3 Instantes de medição e entrega
O UE u mede no slot t se `(t − offset_u) mod period == 0`. O relatório medido em t fica
disponível no gNB a partir de `t + delay_slots` (inclusive). Se chegarem vários relatórios, vale
o mais recente. Antes do primeiro: `valid=False`, e o escalonador trata o UE com CQI_wb = 1
(configurável por `cqi_before_first_report`, padrão 1), o que evita um UE "invisível".

**TDD** (hook `set_duplex(duplex, link="dl")` de `csi/cqi`, `csi/mimo` (herdado), `csi/ideal` e
`csi/predictive` (repassado à base), ver [uplink](uplink.pt.md) §8.1): um CSI-RS requer símbolos de DL; portanto,
nenhum UE mede em um slot sem DL, e uma ocasião que coincide com um desses slots é medida no próximo slot DL. Como o relatório é enviado no PUCCH,
ele se torna utilizável a partir do primeiro slot UL ≥ `t + delay_slots`. Com `link="ul"` (SRS, medido pelo gNB) ou
FDD, os instantes acima não mudam.

### 3.4 Sub-bandas (TS 38.214 §5.2.1.4, Tab. 5.2.1.4-2)

| PRBs no BWP | Tamanhos de sub-banda possíveis (PRB) | Padrão do simulador |
|---|---|---|
| < 24 | N/A (só banda larga) | – |
| 24 – 72 | 4, 8 | 4 |
| 73 – 144 | 8, 16 | 8 |
| 145 – 275 | 16, 32 | 16 |

S = ⌈N_RB / subband_size⌉ (a última pode ser menor). Tabela conferida com o TS 38.214 V17.5.0 Tab. 5.2.1.4-2.

### 3.5 Cálculo do CQI
1. SINR por RB/camada para o posto (rank) ν e o PMI candidatos: γ_{u,b,l}(ν, pmi), com o receptor do cenário,
   W = pré-codificador do codebook com índice pmi e interferência:
   - `measured`: das alocações reais do slot de medição (efeito "flashlight": a interferência no
     slot de uso pode ser diferente, o que é um fenômeno realista);
   - `full_load`: todas as células interferentes ativas em todos os RBs (conservador).
2. **CQI de banda larga**: ESM sobre todos os RBs × ν camadas e algoritmo de `link_abstraction.md` §7
   (maior CQI com BLER ≤ alvo), N_RE de referência = N'_RE·N_RB.
3. **CQI da sub-banda s**: idem, restrito aos RBs de s, N_RE de referência = N'_RE·|s|.
4. Diferencial (TS 38.214 Tab. 5.2.2.1-1, 2 bits): deslocamento offset_s = CQI_s − CQI_wb quantizado:

   | valor reportado | offset |
   |---|---|
   | 0 | 0 |
   | 1 | 1 |
   | 2 | ≥ 2 |
   | 3 | ≤ −1 |

   Reconstrução no gNB (decisão de modelagem; a norma define apenas o relatório): ≥2 → +2; ≤−1 → −1;
   resultado truncado em [0, 15]. Tabela conferida com o TS 38.214 V17.5.0 Tab. 5.2.2.1-1.
5. Modo `ideal_sinr`: reporta também `sinr_eff_db` (não quantizado) — útil para aprendizado por reforço profundo (DRL) e para
   isolar o efeito da quantização.

### 3.6 RI e PMI
- Codebook e índices de PMI vêm do kind `precoder` (Type I single-panel, TS 38.214 §5.2.2.2.1;
  especificado na especificação de antenas). Aqui, apenas a regra de seleção.
- Para cada ν ≤ `ri_max`: PMI*(ν) = argmax_pmi Σ_{b,l} log2(1 + γ_{b,l}(ν, pmi)) (banda larga,
  capacidade de Shannon; desempate pelo menor índice).
- RI = argmax_ν [ ν · eff(CQI_wb(ν, PMI*(ν))) ] em que eff = eficiência da tabela de CQI e CQI_wb(ν)
  é calculado com todas as ν camadas no mesmo TB (1 codeword). Empate → menor ν.
- PMI por sub-banda (opcional `pmi_subband=true`): argmax por sub-banda com ν = RI fixo.
- Complexidade: limitar os candidatos com `pmi_candidates_max` (padrão: todos os do codebook).

### 3.7 Testes (CSI)
- C1: period=5, delay=2, offset=0: medições em t=0,5,10; `available(1).valid=False`;
  `available(2)` reflete t=0; `available(6)` ainda t=0; `available(7)` reflete t=5.
- C2: `perfect`: `available(t)` = medição no slot t com o canal de t.
- C3: SINR plana igual em todos os RBs → todos `cqi_sb == cqi_wb`, diferencial 0.
- C4: diferencial: CQI_wb=8, CQI_sb verdadeiros [8, 9, 12, 5] → reportados [0,1,2,3] →
  reconstruídos [8, 9, 10, 7].
- C5: RI: canal H = diag(10, 0.01) (SNR alta em apenas uma camada) → RI = 1; H = I com SNR 25 dB → RI = 2.
- C6: o atraso aumenta o erro de CQI com mobilidade: com TDL a 60 km/h, a correlação entre o CQI
  reportado e o CQI ideal diminui com `delay_slots` (teste estatístico, semente fixa).

## 4. HARQ

### 4.1 Interface
```python
class Harq(Protocol):                                # kind "harq"
    def pending_retx(self, t: int) -> RetxList        # passo 6: TBs aguardando retransmissão (prontos em t)
    def free_process(self, t: int) -> Bool[U]        # UE pode receber TB novo?
    def register_tx(self, t, ue, proc, tbs, mcs, rbs, layers, is_new) -> None
    def combine(self, ue, proc, sinr_layer_rb) -> EffectiveState   # usado pelo passo 8
    def feedback(self, t: int, ack: Bool[U_tx]) -> HarqEvents      # passo 9
```
Estado por UE e processo (arrays `[U, P]`): `active`, `tbs_bits`, `mcs`, `qm`, `n_tx`,
`rv_idx`, `t_last_tx`, `ack_due_slot`, `combine_state` (Chase: `sinr_acc[U,P,B,L]` ou
`sinr_eff_acc[U,P]`; IR: `mi_bits_acc[U,P]`, `coded_bits_acc[U,P]`), `bytes_payload`
(vínculo com os pacotes da fila — ver `traffic_qos.md`).

### 4.2 Parâmetros

| Parâmetro | Valor padrão | Faixa | Unidade | Fonte |
|---|---|---|---|---|
| `n_processes` | 16 | {2,4,6,8,10,12,16} (32 Rel-17) | – | TS 38.331 `nrofHARQ-ProcessesForPDSCH` (8 se ausente) |
| `k1_slots` | 2 | 0..15 | slots | PDSCH→HARQ-ACK, TS 38.213 §9.2.3 `dl-DataToUL-ACK`. Valor de engenharia, conferido: N1 da capacidade 1 (TS 38.214 V17.5.0 Tab. 5.3-1) é 8/10/17/20 símbolos (μ = 0..3, `pos0`) ou até 13/13/20/24, sempre < 2 slots; logo, K1 = 2 é viável |
| `gnb_proc_slots` | 1 | 0..8 | slots | ACK recebido → retransmissão possível (UL: PUSCH decodificado → DCI de nova concessão) |
| `k2_slots` | None | 0..32 | slots | Só UL: DCI de nova concessão → PUSCH de retransmissão; None = j(μ) = 1, 1, 2, 3 para μ = 0..3 (TS 38.214 §6.1.2.1, Tab. 6.1.2.1.1-4) |
| `max_tx` | 4 | 1..8 | transmissões | não normativo (configuração de rede); prática comum = 4 |
| `rv_sequence` | [0, 2, 3, 1] | permutação de {0..3} | – | sequência usual (TS 38.214 Tab. 5.1.2.1-2) |
| `combining` | `"ir"` | `ir`, `chase`, `none` | – | |
| `retx_mode` | `"adaptive"` | `adaptive`, `non_adaptive` | – | |
| `retx_priority` | true | bool | – | retransmissões antes de dados novos |
| `on_max_tx_failure` | `"drop"` | `drop`, `requeue` | – | `requeue` emula RLC AM (os pacotes voltam ao início da fila) |
| `feedback_error_prob` | 0 | [0, 0.01] | – | ACK→NACK / NACK→ACK (opcional) |

RTT HARQ mínimo = `k1_slots + gnb_proc_slots` (padrão: 3 slots) + 1 (o próprio slot de transmissão).

### 4.3 Comportamento
1. **Novo TB**: requer processo livre; `n_tx=1`, `rv=rv_sequence[0]`; registra `tbs`, `mcs`, RBs,
   ν e os bytes/pacotes retirados da fila.
2. **ACK/NACK**: sorteado no passo 8 (`decode`), entregue ao gNB em `t + k1_slots`
   (o processo fica ocupado até lá). Em `t + k1 + gnb_proc` o TB com NACK entra em
   `pending_retx`.
3. **ACK**: processo liberado; os bytes são contados como entregues em `t_ack` (para atraso: o pacote
   foi entregue no slot da transmissão bem-sucedida `t_tx`; a métrica de atraso usa `t_tx + 1`
   — fim do slot — e registra também `t_ack` separadamente).
4. **NACK** com `n_tx < max_tx`: retransmissão com `rv = rv_sequence[n_tx mod 4]`.
5. **NACK** com `n_tx == max_tx`: falha residual. `drop` → pacotes contados como perdidos
   (`loss_reason="harq"`); `requeue` → os bytes voltam ao início da fila com o instante de chegada original.
6. Retransmissões:
   - `non_adaptive`: mesmos RBs, MCS e ν da 1ª transmissão (como no UL do LTE). Se algum RB já estiver
     ocupado neste slot (por decisão do escalonador), a retransmissão é adiada para o próximo slot.
   - `adaptive` (padrão do NR): o escalonador escolhe os RBs; o TBS é **mantido**; a modulação pode
     mudar (os índices de MCS reservados 29–31/28–31 indicam apenas Qm, TS 38.214 §5.1.3.1). Regra: o número
     de RBs n' deve satisfazer `TBS + CRC ≤ 0.95·N'_RE·n'·Qm'·ν'` (taxa efetiva ≤ 0,95; o limite
     de 0,95 da TS 38.214 §5.1.3.1 vale para a 1ª transmissão e é usado aqui como regra de
     elegibilidade). Conferido: a TS 38.214 V17.5.0 §5.1.3.1 só permite ao UE dispensar a decodificação de uma
     transmissão **inicial** com taxa efetiva > 0,95; para retransmissões não há limite normativo, e a regra é uma escolha de
     modelagem. Padrão: mesmo Qm, n' = n_orig.
   - Retransmissões são "obrigatórias": o `MetricScheduler` reserva RBs para elas antes das
     métricas (ver `schedulers.md` §2).
7. **Temporização que leva em conta o TDD** (`set_duplex(duplex, link)`, ativado pelo caminho de UL; tabelas em
   [uplink](uplink.pt.md) §8.1). `link="dl"` (PDSCH): o ACK/NACK chega ao gNB no PUCCH do primeiro slot UL
   ≥ `t + k1_slots` (TS 38.213 §9.2.3), e o processo é liberado `gnb_proc_slots` depois. `link="ul"` (PUSCH, sem K1):
   eventos de HARQ no slot t do PUSCH; retransmissão no primeiro slot UL ≥ d + K2, em que d é o primeiro slot DL
   ≥ `t + gnb_proc_slots` (TS 38.214 §6.1.2.1). Cada atraso adota o slot válido mais próximo (escolha simplificada dos
   K1/K2 sinalizados). FDD ou sem duplex: itens 2–3 inalterados. `HarqEvents.acked_tx_slot` é o slot guardado da
   transmissão bem-sucedida.

### 4.4 Combinação de soft bits

**Chase combining** (Chase 1985): todas as transmissões contêm o mesmo conjunto de bits codificados;
com MRC dos LLRs, as SINRs por recurso se somam:
- Se os RBs e ν forem idênticos (non-adaptive): γ_acc,i = Σ_k γ_i^{(k)} por RE i, e o ESM/BLER é aplicado a γ_acc.
- Se tiverem mudado (adaptive): γ_eff,acc = Σ_k γ_eff^{(k)} (linear) — aproximação documentada.

**Redundância incremental (IR)** por acumulação de informação mútua (Frenger et al. 2001; abordagem usual
de abstração em avaliações; também Sayana et al. 802.16m EMD §HARQ abstraction):
- Por transmissão k: G_k = N_RE^{(k)}·Qm^{(k)}·ν^{(k)} bits codificados e Ī_k = MI média por bit
  (MIESM: média de I_{Qm}(γ_i) nos REs).
- RVs distintos transmitem partes distintas do buffer circular (simplificação: sem sobreposição
  até cobrir N_cb; os bits repetidos além de N_cb são combinados por Chase, o que é ignorado na v1).
- MI acumulada: M_acc = Σ_k G_k·Ī_k [bits].
- Mapeamento para BLER (compatível com as tabelas): SINR equivalente da 1ª transmissão
  `γ_eq = I_{Qm1}^{-1}( min(M_acc / G_1, 1 − 1e−9) )` e BLER = BLER_AWGN(γ_eq; modcod da 1ª tx,
  N_RE da 1ª tx). (Equivalente a "a primeira transmissão com toda a informação acumulada".)
- Com `bler_mode="analytic"`: BLER = Q((M_acc − k + ½log2 N_tot)/sqrt(Σ_k N_k V_k)) diretamente.
- Para EESM (sem MI): IR recai em Chase, com um aviso.

`none`: cada transmissão decodificada isoladamente.

### 4.5 Testes (HARQ)
- H1: k1=2, gnb_proc=1, TB em t=0 com NACK: processo ocupado em t=0..2; retx elegível em t=3;
  RV da retx = 2; terceira tx RV=3; quarta RV=1.
- H2: max_tx=4, sempre NACK: após 4 tx o TB é descartado, `loss_reason="harq"`, processo livre.
- H3: n_processes=2, sempre ocupados (ACK pendente) → `free_process` False → UE inelegível
  para dados novos naquele slot.
- H4 (Chase): γ = 1 (0 dB) nas duas transmissões, mesmos RBs → γ_acc = 2 (3,01 dB).
- H5 (IR): QPSK, mesmos G, γ = 0 dB nas duas tx → Ī = 0.4859 cada; M_acc/G_1 = 0.9718 →
  γ_eq = 7,79 dB (±0,05 dB). (IR > Chase: 7,79 dB vs 3,01 dB.)
- H6: `requeue`: os bytes de um TB com falha voltam ao início da fila com o `arrival_slot` original.
- H7: taxa de entrega residual ≈ BLER1·BLER2·BLER3·BLER4 com BLERs fixos sintéticos (Monte
  Carlo 10⁵, tolerância estatística).
- H8 (TDD): DDDSU, K1 = 2, gnb_proc = 1: PDSCH nos slots 0/1/2/3 → ACK no slot 4/4/4/9, retx a partir de 5/5/5/10;
  PUSCH no slot 4 com K2 = 1/2/4/5 → PUSCH de retx no slot 9/9/9/14; PUSCH em FDD: retx em t + 1 + j(μ);
  `acked_tx_slot` = slot da tx; o `reset` restaura a temporização do FDD.

## 5. Adaptação de enlace (MCS) e OLLA

### 5.1 Interface
```python
class LinkAdaptation(Protocol):                     # kind "link_adaptation"
    def select(self, csi: CsiReport, rbs: Bool[U,B], layers: Int[U]) -> Int[U]   # MCS por UE
    def sinr_estimate_db(self, csi: CsiReport, rbs) -> Float[U]                  # γ_est + Δ_OLLA
    def update(self, ue: Int[K], ack: Bool[K], first_tx: Bool[K]) -> None         # OLLA
    offset_db: Float[U]                                                          # estado
```

### 5.2 Estimativa de SINR a partir da CSI
- Modo `3gpp`: γ_est(u) = γ_th(CQI) — SNR para a BLER-alvo do CQI reportado (tabela γ_th do
  curveset, `link_abstraction.md` §7). Com CQI por sub-banda: γ_est por sub-banda e, para a
  alocação efetiva, ESM das sub-bandas alocadas (ponderado pelo nº de RBs).
- Modo `ideal_sinr`: γ_est = `sinr_eff_db` reportado.
- CQI = 0 → UE inelegível para dados novos (exceto se `cqi0_policy="lowest_mcs"`).

### 5.3 OLLA (Outer Loop Link Adaptation)
Referências: Nakamura, Awad & Vadgama (WPMC 2002); Pedersen et al. (VTC 2007-Fall).

    γ_adj(u) = γ_est(u) + Δ_u
    ACK (1ª transmissão):  Δ_u ← min(Δ_u + s_up,   Δ_max)
    NACK (1ª transmissão): Δ_u ← max(Δ_u − s_down, −Δ_max)
    s_up = s_down · BLER_T / (1 − BLER_T)

Justificativa: no equilíbrio E[ΔΔ] = 0 ⇒ (1−p)·s_up = p·s_down ⇒ p = BLER_T.
Somente a realimentação da 1ª transmissão atualiza Δ (Pedersen 2007), o que evita viés causado por retransmissões.

**Anti-windup** (`anti_windup`, padrão true): a LA armazena a última MCS escolhida por `decide` para
cada UE (`last_mcs`). Se ela for a MCS máxima da tabela, um ACK **não** aumenta Δ (um Δ maior não
resulta em MCS mais alta e apenas atrasa a reação ao próximo desvanecimento); se for a MCS 0, um NACK **não**
diminui Δ. Sem esse mecanismo, UEs com SINR alta (por exemplo, em `3gpp_rma`) levam Δ até +Δ_max (deriva medida na média
de Δ: ≈ +0,28 dB entre os slots 150 e 300 em `3gpp_rma` com 1 anel; com anti-windup < 0,1 dB).

| Parâmetro | Valor padrão | Faixa | Unidade |
|---|---|---|---|
| `olla_enabled` | true | bool | – |
| `bler_target` | 0.1 | (0, 0.5) | – |
| `s_down_db` | 0.5 | 0.01..2 | dB |
| `s_up_db` | derivado | – | dB |
| `offset_max_db` | 10 | 0..20 | dB |
| `offset_init_db` | 0 | ±Δ_max | dB |
| `anti_windup` | true | bool | – |
| `reset_on_handover` | true | bool | – |

### 5.4 Escolha de MCS
MCS(u) = max{ m válido : BLER(γ_adj(u), modcod(m), n_re(u)) ≤ BLER_T } (ou, na forma rápida: γ_adj ≥ γ_th(m)),
em que n_re(u) = N'_RE·|RBs alocados|; se nenhum for válido → MCS 0. Restrição TS 38.214 §5.1.3.1:
se a taxa efetiva da 1ª transmissão for > 0,95, o UE pode não decodificar → recusar o MCS com
`(TBS + CRC)/(N_RE·Qm·ν) > 0.95` (descer um MCS).
Chamada após a escolha dos RBs pelo escalonador (o `MetricScheduler` usa uma MCS **provisória**
por RB = MCS sobre γ_adj da sub-banda para a métrica, e a MCS final por UE depois da alocação).

### 5.5 Testes (LA/OLLA)
- L1: s_down=0.5, BLER_T=0.1 → s_up = 0.055556 dB.
- L2: Δ=0, sequência [NACK, ACK] → −0.5, −0.444444.
- L3: 9 ACK + 1 NACK a partir de 0 → Δ = 0.0 (±1e−9).
- L4: clamp: 200 ACK seguidos → Δ = 10 (Δ_max) (sem MCS registrada ou abaixo da máxima).
- L4b (anti-windup): na MCS máxima, 50 ACK → Δ inalterado; na MCS 0, 50 NACK → Δ inalterado.
- L5 (convergência): canal AWGN, γ_est com viés de +3 dB (otimista), BLER por curva `threshold`
  suavizada; após 5000 slots a BLER média de 1ª transmissão nos últimos 2000 ∈ [0.08, 0.12] e Δ ≈ −3 dB (±0.5).
- L6: retransmissões não alteram Δ.
- L7: γ_adj entre γ_th(MCS 10) e γ_th(MCS 11) → MCS 10.

## 6. Referências
- 3GPP TS 38.214, §5.1.2.1 (Tab. 5.1.2.1-2), §5.1.3.1, §5.2.1.4 (Tab. 5.2.1.4-2), §5.2.2.1
  (Tab. 5.2.2.1-1), §5.2.2.2.1, §5.2.2.5, §5.3, §5.4.
- 3GPP TS 38.213, §9.2.3 (HARQ-ACK timing, K1).
- 3GPP TS 38.321, §5.3.2 (HARQ entity DL).
- 3GPP TS 38.331, IEs `CSI-ReportConfig`, `CSI-ReportPeriodicityAndOffset`, `PDSCH-ServingCellConfig`
  (`nrofHARQ-ProcessesForPDSCH`), `PUCCH-Config` (`dl-DataToUL-ACK`).
- D. Chase, "Code combining — a maximum-likelihood decoding approach for combining an arbitrary number
  of noisy packets", IEEE Trans. Commun. 33(5), 1985.
- P. Frenger, S. Parkvall, E. Dahlman, "Performance comparison of HARQ with Chase combining and
  incremental redundancy for HSDPA", IEEE VTC 2001-Fall.
- M. Nakamura, Y. Awad, S. Vadgama, "Adaptive control of link adaptation for high speed downlink packet
  access (HSDPA) in W-CDMA", Proc. WPMC 2002.
- K. I. Pedersen, G. Monghal, I. Z. Kovács, T. E. Kolding, A. Pokhariyal, F. Frederiksen, P. Mogensen,
  "Frequency domain scheduling for OFDMA with limited and noisy channel feedback", IEEE VTC 2007-Fall.
- IEEE 802.16m-08/004r5 EMD (abstração de HARQ por MI).
