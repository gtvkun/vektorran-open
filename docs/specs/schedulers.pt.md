# Especificação: escalonadores (`mac/`) — arcabouço `MetricScheduler`, regras clássicas, MU-MIMO, NOMA e otimização

> Kind: `scheduler`. Módulos: `mac/base.py` (`MetricScheduler`, `SlotContext`, `Allocation`),
> `mac/rules/*.py`, `mac/mumimo.py`, `mac/noma.py`, `mac/optim/` (extra `[optim]`).
> Dependências: `phy_tables.md` (bits/RB, TBS), `csi_harq_la.md` (CSI, HARQ, LA),
> `traffic_qos.md` (filas, HOL, 5QI), `rl.md` (ações que reaproveitam este arcabouço).
> Escopo da v1: enlace de descida (DL), escalonamento independente por célula (sem coordenação), granularidade
> de RB lógico (`rbg_size`).

## 1. Interface

```python
class Scheduler(Protocol):                                # kind "scheduler"
    def reset(self, n_cells: int, n_ues: int, n_rb: int, rng: Generator) -> None
    def allocate(self, ctx: SlotContext) -> Allocation
    def on_slot_end(self, report: SlotReport) -> None    # atualiza médias (R̄), contadores

@dataclass(frozen=True)
class SlotContext:                       # somente leitura; arrays NumPy
    t: int; slot_s: float
    serving: Int[U]                      # célula servidora
    cell_ues: list[Int[...]]             # UEs por célula (índices)
    eligible_base: Bool[U]               # anexado, não em interrupção de HO
    csi: CsiReport                       # do passo 5 (cqi_wb[U], cqi_sb[U,S], ri[U], pmi, age)
    sinr_est_db: Float[U,B]              # γ_adj por RB (sub-banda expandida + OLLA), do LA
    mcs_rb: Int[U,B]                     # MCS provisória por RB (max MCS c/ γ_th ≤ γ_adj)
    rate_rb: Float[U,B]                  # bits/RB/slot = bits_per_rb_table[mcs_rb, ri−1]
    avg_tput: Float[U]                   # R̄_u [bit/slot] (mantido pelo framework, §2.6)
    buffer_bytes: Int[U]                 # bytes na fila (inf para full buffer)
    hol_delay_s: Float[U]                # atraso do pacote na cabeça (0 se vazio)
    qos: QosArrays                       # 5qi[U], priority[U], pdb_s[U], per[U], gbr_bps[U], is_gbr[U], is_rt[U]
    harq_free: Bool[U]; retx: RetxList   # do kind harq
    la: LinkAdaptation                   # para MCS final
    rng: Generator                       # stream "sched/<cell>" (desempate)
    extra: dict                          # ex.: ações RL (scores [U,B])

@dataclass
class Allocation:
    rb_owner: Int[C,B]          # UE dono (−1 = livre); com MU-MIMO: rb_users[C,B,K] e rb_owner = 1º
    rb_users: Int[C,B,K] | None
    mcs: Int[U]                 # −1 = não escalonado
    layers: Int[U]
    tbs_bits: Int[U]
    harq_proc: Int[U]; is_retx: Bool[U]
    power_frac: Float[C,B,K] | None    # NOMA/MU (default None = igual)
    precoder: Complex[...] | None      # MU-MIMO ZF (opcional)
    debug: dict                        # métrica usada etc. (opcional, para GUI)
```

Unidades: `rate_rb`, `avg_tput` em **bits por slot** (converter a bit/s dividindo por `slot_s`);
atrasos em **segundos** dentro do escalonador (convertidos de slots pela numerologia).

## 2. `MetricScheduler` — arcabouço

A subclasse implementa apenas:

```python
def metric(self, ctx: SlotContext) -> Float[U, B]      # maior = melhor; −inf = proibido
```
e opcionalmente `on_slot_end`, `params` (pydantic). A base faz o resto, por célula c:

### 2.1 Elegibilidade (`eligible[U]`)
O UE u é elegível para **dados novos** em c se:
1. `serving[u] == c` e `eligible_base[u]` (não em interrupção de handover);
2. `buffer_bytes[u] > 0` (ou tráfego de buffer cheio (full buffer));
3. `harq_free[u]` (há processo HARQ livre);
4. `csi.cqi_wb[u] > 0` ou `cqi0_policy == "lowest_mcs"`;
5. limite `max_ues_per_slot` (padrão None; emula o limite do PDCCH): se excedido, mantêm-se
   os K UEs de maior `max_b metric[u,b]`.

### 2.2 Retransmissões HARQ (antes das métricas, se `retx_priority`)
Ordem: a mais antiga primeiro (`t_first_tx`), desempate aleatório. Para cada retransmissão do UE u:
- `non_adaptive`: reserva exatamente os RBs originais; se algum estiver ocupado, adia a retransmissão.
- `adaptive`: reserva os n_orig RBs livres com maior `rate_rb[u,b]` (mantém TBS e Qm).
Se faltarem RBs livres, a retransmissão aguarda (sem preempção). Os RBs reservados saem do conjunto livre.
Um UE com retransmissão neste slot não recebe dados novos no mesmo slot (1 TB por UE por slot, v1).

### 2.3 Métrica e alocação por RB
`M = metric(ctx)`; `M[~eligible, :] = −inf`; `M[:, b_ocupado] = −inf`; NaN é erro de contrato.

Modo `rb_order` (parâmetro):
- `"greedy_global"` (padrão): repetir — escolher (u*, b*) = argmax M sobre os pares livres; atribuir;
  aplicar a regra de buffer (§2.4) e a de cota; até não haver par com M > −inf.
- `"per_rb"`: para b = 0..B−1 (ordem crescente, ou permutação aleatória se `rb_shuffle=true`):
  dono = argmax_u M[u,b].
- `metric_update`: `"per_slot"` (padrão; M calculada uma única vez) ou `"per_assignment"`
  (recalcula M após cada atribuição — permite PF "intra-slot" que atualiza R̄ virtual).

**Desempate**: entre empates exatos (|M_i − M_max| ≤ 1e−12·|M_max|), escolher uniformemente
com `ctx.rng` (`rng.integers`). Nunca usar a ordem dos índices como desempate implícito (introduz viés).
O número de chamadas ao gerador aleatório depende das decisões — por isso, o fluxo do escalonador é
**separado** dos fluxos de canal/tráfego (números aleatórios comuns, ARCHITECTURE §5).

### 2.4 Escalonamento ciente do buffer (`buffer_aware=true`, padrão)
Após cada atribuição ao UE u: `est_bits_u = Σ_{b∈S_u} rate_rb[u,b]`. Se
`est_bits_u ≥ 8·buffer_bytes[u]·(1 + overhead_frac)` (padrão `overhead_frac=0`), u é removido
(M[u,:] = −inf). Na montagem final (§2.5), se o TBS real exceder a necessidade, os RBs excedentes
de menor `rate_rb` são liberados enquanto TBS(S_u \ {b}) ≥ 8·buffer (passo "trim", opcional
`trim=true`); os RBs liberados voltam ao laço para outros UEs (uma passada extra).

### 2.5 MCS, camadas e montagem
- `layers[u] = min(csi.ri[u], max_layers)`.
- `mcs[u] = la.select(csi, S_u, layers)` sobre o conjunto final S_u (ESM das sub-bandas).
- `tbs_bits[u] = tbs(|S_u|·rbg_width, mcs, layers)` (para RBG de largura variável, somar n_PRB).
- Se `tbs_bits[u] == 0` → desfaz a alocação de u.
- `Allocation` preenchida; `debug["metric"] = M` se `debug=true`.

### 2.6 Estado comum mantido pela base
- Vazão média EWMA (Jalali, Padovani & Pankaj 2000):
  `R̄_u(t+1) = (1 − 1/t_c)·R̄_u(t) + (1/t_c)·r_u(t)`, r_u(t) = bits servidos no slot
  (`average_on="scheduled"`: TBS transmitido, padrão; `"delivered"`: TBS com ACK, contabilizado no slot do ACK).
  Atualizado para **todos** os UEs da célula, inclusive os não servidos (r=0).
  `t_c` em slots: `tc_slots` (padrão 100) ou `tc_ms` convertido pela numerologia.
  `R̄_u(0) = avg_init` (padrão 1.0 bit/slot; igual para todos — não altera a ordem relativa inicial
  além do primeiro r).
- Janela retangular alternativa (`average="window"`, comprimento `tc_slots`).
- `t_last_served[U]`, `served_bits_total[U]`, `gbr_credit[U]` (para regras GBR).
- No handover: o R̄ do UE é mantido (padrão) ou reiniciado (`reset_avg_on_ho`).

### 2.7 Parâmetros comuns

| Parâmetro | Valor padrão | Faixa | Unidade |
|---|---|---|---|
| `rb_order` | greedy_global | greedy_global, per_rb | – |
| `metric_update` | per_slot | per_slot, per_assignment | – |
| `buffer_aware` | true | bool | – |
| `trim` | true | bool | – |
| `max_ues_per_slot` | None | 1..U | UEs |
| `tc_slots` | 100 | 1..10⁵ | slots |
| `average_on` | scheduled | scheduled, delivered | – |
| `avg_init` | 1.0 | >0 | bit/slot |
| `retx_priority` | true | bool | – |
| `eps` | 1e−9 | – | evita divisão por zero em R̄ |

## 3. Regras (métricas `M[u,b]`)

Notação: r_{u,b} = `rate_rb[u,b]`, R̄_u = `avg_tput[u]`, W_u = `hol_delay_s[u]`,
Q_u = `buffer_bytes[u]`, τ_u = PDB do 5QI [s], δ_u = PER do 5QI, d̄_u = r̄ médio esperado
(média EWMA de `mean_b r_{u,b}`, mantida pela base como `avg_rate_rb[U]`).

| Regra (`name`) | Métrica M[u,b] | Parâmetros (padrão) | Referência |
|---|---|---|---|
| `rr` Round Robin | t − t_last_served(u) (independe de b) + cota ⌈B/K⌉ RBs por UE (K = nº elegíveis, ≤ max_ues) | `quota="equal"` | Clássico (ex. Capozzi et al. 2013 §IV) |
| `max_ci` Max C/I (Max rate) | r_{u,b} | – | Knopp & Humblet 1995 |
| `pf` Proportional Fair | r_{u,b} / R̄_u | `tc_slots`=100 | Jalali et al. 2000; Kelly 1997 |
| `gpf` PF generalizado | r_{u,b}^α / R̄_u^β | α=1, β=1 | Wengerter, Ohlhorst, von Elbwart 2005 |
| `alpha_fair` | r_{u,b} · R̄_u^{−α} (gradiente da utilidade α-justa) | α=1 (α=0 Max rate; 1 PF; →∞ max-min) | Mo & Walrand 2000; Stolyar 2005 |
| `bet` Blind Equal Throughput | 1 / R̄_u | – | Capozzi et al. 2013 §IV-B |
| `mlwdf` M-LWDF | a_u · W_u · r_{u,b} / R̄_u, a_u = −ln(δ_u)/τ_u (RT); NRT: r/R̄ | δ, τ do 5QI | Andrews et al. 2001 |
| `exp_pf` EXP/PF | RT: exp((a_u W_u − χ)/(1 + √χ)) · r_{u,b}/R̄_u, χ = (1/N_rt)Σ_{j∈RT} a_j W_j; NRT: (w(t)/M(t))·r/R̄ (ver nota) | a_u como M-LWDF | Rhee, Holtzman & Kim, IEEE VTC 2003-Spring (autoria conferida) |
| `exp_rule` EXP rule | b_u · exp( a_u W_u / (c + ((1/N)Σ_j a_j W_j)^η) ) · r_{u,b} | b_u=1/d̄_u (d̄_u = taxa média suportada), a_u ∈ [5/τ_u, 10/τ_u] (padrão 6/τ_u), c=1, η=½; τ_u = meta de atraso de percentil 99 | Shakkottai & Stolyar 2002; constantes **corrigidas** (sem fator 0,99): Sadiq, Madan & Sampath 2009 §4.2.2; Piro et al. 2011 Tab. III |
| `log_rule` LOG rule | b_u · ln(c + a_u W_u) · r_{u,b} | b_u=1/d̄_u, c=1.1, a_u=5/τ_u | Sadiq, Baek & de Veciana 2011 (regra); constantes **corrigidas** (sem fator 0,99): Sadiq, Madan & Sampath 2009 eq. (14); Piro et al. 2011 Tab. III. O artigo original (ToN 2011, Tab. II) usa fila em pacotes: a_n = 10, c = 10 (LOG); a_n = 0,05, c = 1, η = ½ (EXP) |
| `fls` FLS (2 camadas) | ver §4 | T_frame=10 ms | Piro et al. 2011 |
| `score` (externo) | `ctx.extra["scores"][u,b]` | – | interface de RL (`rl.md`) |
| `weighted` | Σ_k w_k·f_k(u,b) de atributos normalizados | w (vetor) | interface de RL/LLM |

Notas:
- Nas regras com Q/W, os trabalhos originais de Sadiq et al. usam o **tamanho da fila**; a variante padrão
  aqui usa o **atraso do pacote na cabeça da fila (HOL delay)** (forma comum em LTE, Capozzi et al. 2013). Parâmetro
  `delay_signal ∈ {"hol", "queue"}`; com "queue" substituir W_u por Q_u e a_u por a_u/d̄_u.
- EXP/PF NRT: na forma original o peso dos NRT é `w(t)/M(t)` com w(t) controlado por
  limiar de atraso; a v1 usa simplesmente r/R̄ para NRT e documenta isso (desvio intencional, mantido).
- Regras que dependem de RT/NRT usam `qos.is_rt[u]` (GBR ou delay-critical GBR → RT).
- O PF com t_c → ∞ e R̄ comum degenera em Max C/I; BET = PF com r constante.
- Prioridade por 5QI (opcional, todos): `M ← M · priority_weight(5QI)` onde
  `priority_weight = (100 − priority_level)/100` (decisão de modelagem, não normativa) — desativado por padrão.

### 3.1 Exemplo calculado à mão, caso comum (1 célula, 2 UEs, 2 RBs, buffer infinito, `rb_order="per_rb"`, sem retransmissão)

r = [[100, 50], [80, 80]] (UE0, UE1 × RB0, RB1) bits/slot; R̄ = [100, 20].

| Regra | M | Dono RB0, RB1 |
|---|---|---|
| max_ci | [[100,50],[80,80]] | UE0, UE1 |
| pf | [[1,0.5],[4,4]] | UE1, UE1 |
| gpf α=1, β=0 | = max_ci | UE0, UE1 |
| alpha_fair α=2 | [[0.01,0.005],[0.2,0.2]] | UE1, UE1 |
| bet | [[0.01,0.01],[0.05,0.05]] | UE1, UE1 |
| rr (t_last = [5, 3], t=10) | [[5,5],[7,7]], cota 1 RB | UE1 (RB0), UE0 (RB1)¹ |

¹ com `greedy_global`: o UE1 tem maior prioridade e fica com o RB0 (empate entre RB0/RB1 → sorteio; com
`rb_order="per_rb"`, RB0); cota esgotada → o UE0 recebe o RB1.

EWMA após o slot com PF (UE1 recebeu 160 bits, UE0 0), t_c=100:
R̄ = [0.99·100, 0.99·20 + 1.6] = [99.0, 21.4].

### 3.2 Exemplo calculado à mão: M-LWDF / EXP / LOG
UE0: RT, τ=0.1 s, δ=0.01, W=0.05 s; UE1: RT, τ=0.3 s, δ=10⁻⁶, W=0.01 s. r iguais a 100, R̄ iguais a 100.
- a0 = −ln(0.01)/0.1 = 46.0517; a1 = −ln(1e−6)/0.3 = 46.0517 (coincidência proposital).
- M-LWDF: M0 = 46.05·0.05·1 = 2.3026; M1 = 0.4605 → UE0.
- LOG rule (b=1/100, c=1.1, a0=5/0.1=50, a1=5/0.3=16.667):
  M0 = 0.01·ln(1.1+2.5)·100 = 1.2809; M1 = 0.01·ln(1.1+0.16667)·100 = 0.2364 → UE0.
- EXP rule (η=½, c=1, N=2, a = 6/τ: a0=60, a1=20): χ̄ = (3.0+0.2)/2 = 1.6, den = 1 + √1.6 = 2.2649;
  M0 = 0.01·exp(3.0/2.2649)·100 = 3.7605; M1 = exp(0.08830) = 1.0923 → UE0.

### 3.3 Testes de contrato (todas as regras, `testing/scheduler_contract.py`)
1. **Unicidade**: cada (c,b) tem ≤ 1 dono (≤ K com MU-MIMO/NOMA).
2. **Elegibilidade**: dono ∈ `cell_ues[c]`, elegível ou com retransmissão.
3. **Buffer**: um UE com `buffer_bytes=0` e sem retransmissão não recebe RB (modo sem buffer cheio).
4. **HARQ**: os RBs de retransmissão não adaptativa são respeitados; um UE sem processo livre não recebe dados novos.
5. **Determinismo**: mesma semente ⇒ mesma `Allocation` (bit a bit).
6. **Equivariância**: permutar os índices dos UEs (sem empates) permuta a alocação.
7. **Conservação de trabalho (work-conserving)**: se há UE elegível com dados e o `buffer_aware` não o excluiu, nenhum RB fica livre.
8. **Forma/tipos**: `metric` retorna `float64[U,B]` sem NaN; `mcs ∈ [−1, 31]`, índices reservados nunca em TB novo.
9. **Tempo**: `allocate` com U=100, B=273, C=21 em < `budget_ms` (padrão 20 ms em CPU de referência; registrado, sem provocar falha na CI).
10. **Desempate justo**: M constante ⇒ frequência de seleção por UE ≈ uniforme (qui-quadrado, p > 0,01, 10⁴ slots).

## 4. FLS — Frame Level Scheduler (escalonador em duas camadas)

Referência: G. Piro, L. A. Grieco, G. Boggia, R. Fortuna, P. Camarda, "Two-level downlink scheduling
for real-time multimedia services in LTE networks", IEEE Trans. Multimedia 13(5), 2011.

- **Camada superior** (a cada quadro de `T_f` = 10 ms = 10·2^μ slots): para cada fluxo RT i,
  calcula a cota de dados do quadro u_i(k) [bytes] por um filtro linear discreto sobre a
  ocupação/chegadas da fila: `u_i(k) = Σ_{n=0}^{N_i} h_i(n) · q_i(k − n)`, N_i = ⌊τ_i/T_f⌋.
  Conferido no artigo (eqs. (4)–(8) e (11)): resposta ao impulso da fila h_s(k) = Σ_{n=0}^{M_i} c_i(n)δ(k−n), com
  c_i(0) = 0 e c_i(n) = 1 − (n−1)/M_i (n = 1..M_i); atraso ≤ (M_i+1)·T_f, logo M_i = τ_i/T_f − 1; lei de controle
  u_i(k) = q_i(k) + Σ_{n=2}^{M_i}[q_i(k−n+1) − q_i(k−n+2) − u_i(k−n+1)]·c_i(n). Cada chegada é drenada em parcelas
  iguais de 1/M_i nos M_i quadros seguintes (equivale a `fls_coeffs` = [0, 1/M_i, …, 1/M_i] sobre as chegadas).
  Padrão do simulador (variante documentada **"fls-deadline"**, decisão própria):
  cada byte que chegou no quadro k−j (j = 0..N_i−1) e ainda está na fila é distribuído
  uniformemente pelos quadros restantes até o prazo:
  `u_i(k) = Σ_{j=0}^{N_i−1} B_i(k−j) / (N_i − j)` (B_i(k−j) = bytes remanescentes chegados no quadro k−j);
  bytes com j ≥ N_i entram integralmente. Parâmetro `fls_coeffs` permite fornecer h_i(n).
- **Camada inferior** (a cada slot): os RBs são alocados primeiro aos fluxos RT com cota restante > 0,
  pela métrica PF r/R̄ (greedy_global), consumindo a cota com `rate_rb`; a cota é decrementada pelos
  bits efetivamente alocados. RBs restantes → todos os UEs (RT com cota zerada e NRT), por PF.
- Teste F1: RT com τ=40 ms (N=4), chegada de 4000 bytes no quadro 0 e nada depois →
  cotas 1000, 1000, 1000, 1000 nos quadros 0..3 (se servido integralmente a cada quadro).
- Teste F2: sem RT ⇒ FLS ≡ PF.

## 5. MU-MIMO — SUS + ZF (`mumimo_sus`)

Referência: T. Yoo, A. Goldsmith, "On the optimality of multiantenna broadcast scheduling using
zero-forcing beamforming", IEEE JSAC 24(3), 2006.

Por RB (ou RBG) e célula, com T antenas de transmissão, UEs com R=1 (ou canal efetivo h_u = u_rx^H H_u,
1 camada/UE) — canal **estimado** `h_u` (da CSI: baseada em PMI ou canal atrasado, `csi_source`):
```
T_1 = elegíveis; S = ∅; i = 1
enquanto |S| < min(T, K_max) e T_i ≠ ∅:
    para k ∈ T_i:  g_k = h_k − Σ_{j∈S} (h_k g_j^H / ‖g_j‖²) g_j        # projeção ortogonal (Gram–Schmidt)
    π = argmax_{k∈T_i} w_k ‖g_k‖²            # w_k = 1/R̄_k (PF) ou 1 (soma-taxa); desempate rng
    S ← S ∪ {π}
    T_{i+1} = {k ∈ T_i \ {π} : |h_k g_π^H| / (‖h_k‖‖g_π‖) < ε}
    i ← i+1
W = H_S^H (H_S H_S^H)^{-1}; colunas normalizadas; potência P_b/|S| por UE
```
- Aceitar o grupo S apenas se Σ_{k∈S} w_k r_k(S) > max_k w_k r_k(single) (comparação com SU; r_k(S) com
  SINR ZF estimada `p/|S| · 1/[(H_S H_S^H)^{-1}]_{kk} / N`) — `compare_su=true`.
- Parâmetros: `epsilon` = 0.4 (faixa 0–1), `K_max` = T, `csi_source="pmi"|"delayed_channel"|"perfect"`.
  ε não tem valor padronizado: Yoo & Goldsmith (2006) o introduzem como parâmetro livre de projeto (o α deles), e o
  melhor valor depende do número de antenas, de usuários e da SNR (p.ex. M. Wang, T. Samarasinghe, J. S. Evans,
  "Optimizing user selection schemes in vector broadcast channels", arXiv:1412.0883: taxa soma plana para
  α ≈ 0,6–0,8 com ZF, 2 antenas, 10 usuários). O padrão adota o valor do código, 0,4 (esta especificação dizia 0,3;
  alinhado), e é um parâmetro ajustável. Estudo de sensibilidade (`python validation/sus_epsilon_study.py`;
  `3gpp_uma_mimo`, feixes PMI Type I 4T2R, um anel de sites, 10 UEs/célula, base PF, 3 sementes × 200 slots;
  `validation/results/sus_epsilon/sus_epsilon.csv`):

  | ε | SU | 0,1 | 0,2 | 0,3 | **0,4** | 0,5 | 0,6 | 0,8 |
  |---|---|---|---|---|---|---|---|---|
  | RBs com ≥ 2 UEs | 0 % | 6,8 % | 6,8 % | 7,9 % | 8,7 % | 9,8 % | 10,0 % | 11,6 % |
  | vazão de célula vs SU | — | −1,9 % | −1,9 % | −2,3 % | −2,35 % | −2,6 % | −2,8 % | −3,8 % |
  | vazão do UE no percentil 5 vs SU | — | −3,2 % | −3,2 % | −0,7 % | −0,3 % | −3,5 % | −7,3 % | −8,6 % |

  Dispersão entre sementes (desvio-padrão nas 3 sementes, as mesmas em todas as colunas): vazão de célula
  ≈ 1,5–1,7 Mbit/s (≈ 2,6 % de ≈ 61 Mbit/s), percentil 5 0,11–0,24 Mbit/s (≈ 10–20 %); portanto, a tendência da vazão de
  célula é consistente entre sementes, mas as diferenças do percentil 5 estão dentro do ruído entre sementes. Com o
  livro-código Type I de 4 portas, os feixes PMI são quantizados (0,1 e 0,2 dão resultados idênticos), e nenhum ε supera o
  SU-MIMO neste cenário de buffer cheio; 0,4 mantém o percentil 5 a menos de 1 % do SU, com −2,35 % de vazão de célula; um ε
  maior forma mais pares e perde mais. Com mais portas ou CSI específica para MU, o ótimo muda: execute o script novamente para a
  configuração em uso.
- Saída: `rb_users[C,B,K]`, `precoder` por RB; SINR real calculada no passo 7 com o canal **atual**
  (a interferência residual devida à CSI imperfeita surge naturalmente).
- Testes: M1 canais ortogonais h1=[1,0], h2=[0,1], ε=0.3 → S={1,2}; M2 h2 = h1 (paralelos) → |S|=1;
  M3 ZF com CSI perfeito ⇒ interferência intra-célula ≈ 0 (< 1e−10 relativo).

## 6. PF-NOMA (`pf_noma`, pares por RB)

Referências: Y. Saito, Y. Kishiyama, A. Benjebbour, T. Nakamura, A. Li, K. Higuchi, "Non-orthogonal
multiple access (NOMA) for cellular future radio access", IEEE VTC 2013-Spring; A. Benjebbour,
Y. Saito, Y. Kishiyama, A. Li, A. Harada, T. Nakamura, "Concept and practical considerations of NOMA",
ISPACS 2013.

Por RB b, candidatos = UEs isolados e pares {i, j} (limite `max_pair_candidates`: os N melhores pelo PF de usuário único).
Ordenação SIC por ganho normalizado ĝ_k = γ̂_k (SINR estimada sem NOMA): ĝ_i ≥ ĝ_j (i forte).
Potência (fração do RB): FTPA `P_k = P·ĝ_k^{−α_F} / Σ_{l∈S} ĝ_l^{−α_F}` (α_F padrão 0.4, ajustável) ou conjunto fixo `power_split ∈ {(0.2,0.8), (0.3,0.7)}` (busca exaustiva).

α_F não tem valor padronizado: nenhuma especificação do 3GPP define o FTPA, e os artigos de FTPA citados acima
apresentam α_F como parâmetro de eficiência × justiça (α_F = 0: potência igual; α_F maior: mais potência para o UE
fraco). Não foi possível verificar em fonte aberta qual valor esses artigos usaram; por isso, o padrão se apoia neste estudo
de sensibilidade (`python validation/noma_ftpa_study.py`; `validation/results/noma_ftpa/noma_ftpa.csv`): geometria de
SINR de banda larga de 5 realizações do `3gpp_uma`, pareamento do mais forte com o mais fraco por célula (1349 pares), SIC
perfeito, taxa de Shannon limitada a 7,41 b/s/Hz, em comparação com OMA com metade do recurso por UE:

| α_F | 0 | 0,2 | 0,3 | **0,4** | 0,5 | 0,6 | 0,8 | 1,0 |
|---|---|---|---|---|---|---|---|---|
| taxa soma do par vs OMA | +49 % | +37 % | +28 % | +18 % | +8 % | −2 % | −20 % | −33 % |
| taxa do UE fraco vs OMA | −29 % | −7 % | +3 % | +12 % | +20 % | +27 % | +37 % | +46 % |
| UEs fracos abaixo da sua taxa OMA | 100 % | 39 % | 30 % | 25 % | 21 % | 18 % | 14 % | 11 % |

A base OMA mantém a SINR da banda toda (visão limitada por interferência); para UEs limitados por ruído, que ganhariam
3 dB de SNR em metade da banda, os ganhos de NOMA são estimativas otimistas (limites superiores). Apenas 0,3 ≤ α_F ≤ 0,5 proporciona ganho sobre o OMA tanto na taxa soma do par quanto para o UE fraco; 0,4 é o centro dessa faixa
(+18 % de taxa soma, +12 % para o UE fraco). O PF-NOMA em si ainda não está implementado: este é um estudo de
orçamento de enlace, a ser refeito com o escalonador quando ele existir.
SINRs pós-SIC estimadas:

    γ_i = P_i·ĝ_i                              (forte, após cancelar j; SIC perfeito)
    γ_j = P_j·ĝ_j / (P_i·ĝ_j + 1)              (fraco, trata i como ruído)

(ĝ normalizado por ruído+interferência; os P somam 1.) SIC imperfeito: `sic_residual` = ξ ∈ [0, 0.1]:
γ_i = P_i ĝ_i / (ξ P_j ĝ_i + 1).
Métrica de conjunto: Q(S) = Σ_{k∈S} r_k(γ_k)/R̄_k; escolher S* = argmax Q (usuário único ou par).
r_k(γ) = bits/RB do MCS máximo suportado por γ.
O módulo `sinr` (passo 7) recebe `power_frac` e a ordem SIC e calcula a SINR real (com
cancelamento apenas se o UE forte decodificar o fraco: condição γ_{i→j} ≥ γ_th(mcs_j); caso contrário,
interferência integral).
Testes: N1 ĝ_i = 100 (20 dB), ĝ_j = 1 (0 dB), split (0.2, 0.8): γ_i = 20, γ_j = 0.8/(0.2+1) = 0.6667.
N2 com ĝ iguais, o PF escolhe o usuário único (Q do par menor) — verificar com r de Shannon.

## 7. Escalonadores por otimização (extra `[optim]`, referência de limite superior)

Objetivo: fornecer **limites superiores / referências ótimas** para escalonadores heurísticos e DRL,
não para uso em tempo real. Implementados com CVXPY (Diamond & Boyd 2016) e resolvedores (solvers) abertos:
HiGHS (MILP/LP, MIT), SCIP (MILP/MINLP, Apache-2.0 desde a v8.0.3, 04/11/2022 — conferido em scipopt.org), Clarabel (cone, Apache-2.0).
(Conferido nas notas de versão do CVXPY: CLARABEL desde a 1.3 (padrão desde a 1.5), interface nativa HIGHS desde a
1.6, SCIP via PySCIPOpt. **Corrigido**: o extra `[optim]` deve exigir `cvxpy>=1.6`.)

### 7.1 OPT-1: MILP por slot com MCS única por UE (`optim_milp_slot`)
Conjuntos: U_c (UEs elegíveis), B_c (RBs livres após retx), M (MCS válidas).
Dados: β_m = bits/RB da MCS m (`bits_per_rb_table`); factibilidade f_{u,b,m} = 1[γ_adj,u,b ≥ γ_th(m)]
(regra conservadora: a MCS do UE deve ser suportada em **todos** os seus RBs — aproximação "min-ESM");
peso w_u (PF: 1/R̄_u; taxa soma: 1); buffer D_u = 8·Q_u bits.
Variáveis: x_{u,b}, y_{u,m}, z_{u,b,m} ∈ {0,1}.

    max   Σ_u w_u Σ_b Σ_m β_m · z_{u,b,m}
    s.a.  Σ_u x_{u,b} ≤ 1                         ∀b           (ortogonalidade)
          Σ_m y_{u,m} ≤ 1                          ∀u           (uma MCS por UE)
          z_{u,b,m} ≤ x_{u,b},  z_{u,b,m} ≤ y_{u,m}, z_{u,b,m} ≥ x_{u,b} + y_{u,m} − 1
          z_{u,b,m} ≤ f_{u,b,m}
          x_{u,b} ≤ Σ_m z_{u,b,m}                 (RB atribuído precisa de MCS feasível)
          Σ_{b,m} β_m z_{u,b,m} ≤ D_u + β_max     ∀u           (buffer; folga de 1 RB)
          Σ_b x_{u,b} ≥ n_min,u (opcional GBR)     
Tamanho: |U|·|B|·|M| binárias (10·52·29 ≈ 15 k) — viável com HiGHS em segundos; para 273 RBs usar RBG.
Limite superior: a relaxação LP (x,y,z ∈ [0,1]) fornece uma cota superior do MILP; o MILP ótimo é uma cota
superior de qualquer heurística **com o mesmo objetivo por slot e a mesma informação**.
Parâmetros: `time_limit_s`=10, `mip_gap`=1e−4, `solver`="HIGHS", `weights`="pf".

### 7.2 OPT-2: utilidade de longo prazo com oráculo (`optim_oracle_horizon`)
Com o canal dos H slots futuros conhecido (oráculo — apenas para limite superior), maximizar a
utilidade α-justa da vazão média:

    max  Σ_u U_α( (1/H) Σ_{t,b} r_{u,b,t} x_{u,b,t} ),     U_1 = log, U_α = x^{1−α}/(1−α)
    s.a. Σ_u x_{u,b,t} ≤ 1,   0 ≤ x ≤ 1   (relaxação contínua = time-sharing)

Côncavo ⇒ cone exponencial (α=1) ou de potência (α≠1); resolvedor Clarabel/SCS. A relaxação fornece uma
**cota superior** da utilidade atingível com aqueles canais (r com MCS por RB, ignorando a
restrição de MCS única e o HARQ). H padrão 200 slots; |U|·|B|·H variáveis (cuidado com memória).
Teste O1: 2 UEs, 1 RB, r constantes [2,1], H=1, α=1 → x* = [0.5, 0.5] (log(r_1x)+log(r_2(1−x))
max em x=½); utilidade = ln 1 + ln 0.5.

### 7.3 OPT-3: QoS (`optim_qos_slot`)
OPT-1 com restrições de atraso: para UEs RT com W_u ≥ θ·τ_u (θ=0.5) exigir
Σ β z ≥ min(D_u, bits do pacote HOL). Infactível → relaxar por meio de uma variável de folga penalizada.

Testes de otimização:
- O2: OPT-1 com |M|=1, w=1, sem buffer ⇒ igual a Max C/I.
- O3: valor ótimo do MILP ≥ valor (mesmo objetivo) de PF/Max C/I nas mesmas entradas (100 instâncias).
- O4: LP ≥ MILP.
- O5: sem `[optim]` instalado → a importação gera `MissingExtraError("optim")` com mensagem clara.

## 8. Referências
- R. Jalali, R. Padovani, R. Pankaj, "Data throughput of CDMA-HDR a high efficiency-high data rate
  personal communication wireless system", IEEE VTC 2000-Spring.
- F. Kelly, "Charging and rate control for elastic traffic", Eur. Trans. Telecommun. 8(1), 1997.
- R. Knopp, P. Humblet, "Information capacity and power control in single-cell multiuser
  communications", IEEE ICC 1995.
- J. Mo, J. Walrand, "Fair end-to-end window-based congestion control", IEEE/ACM ToN 8(5), 2000.
- A. L. Stolyar, "On the asymptotic optimality of the gradient scheduling algorithm for multiuser
  throughput allocation", Operations Research 53(1), 2005.
- C. Wengerter, J. Ohlhorst, A. G. E. von Elbwart, "Fairness and throughput analysis for generalized
  proportional fair frequency scheduling in OFDMA", IEEE VTC 2005-Spring.
- M. Andrews, K. Kumaran, K. Ramanan, A. Stolyar, P. Whiting, R. Vijayakumar, "Providing quality of
  service over a shared wireless link", IEEE Commun. Mag. 39(2), 2001.
- J.-H. Rhee, J. M. Holtzman, D. K. Kim, "Scheduling of real/non-real time services: adaptive EXP/PF
  algorithm", IEEE VTC 2003-Spring, doi:10.1109/VETECS.2003.1207583 (conferido).
- B. Sadiq, R. Madan, A. Sampath, "Downlink scheduling for multiclass traffic in LTE", EURASIP J. Wireless Commun.
  Netw., 2009, art. 510617, doi:10.1155/2009/510617 (constantes EXP/LOG por meta de atraso).
- S. Shakkottai, A. L. Stolyar, "Scheduling for multiple flows sharing a time-varying channel: the
  exponential rule", AMS Translations Series 2, vol. 207, 2002.
- B. Sadiq, S. J. Baek, G. de Veciana, "Delay-optimal opportunistic scheduling and approximations: the
  Log rule", IEEE/ACM ToN 19(2), 2011 (versão INFOCOM 2009).
- F. Capozzi, G. Piro, L. A. Grieco, G. Boggia, P. Camarda, "Downlink packet scheduling in LTE cellular
  networks: key design issues and a survey", IEEE Commun. Surveys & Tutorials 15(2), 2013.
- G. Piro et al., IEEE Trans. Multimedia 13(5), 2011 (FLS).
- T. Yoo, A. Goldsmith, IEEE JSAC 24(3), 2006 (SUS/ZFBF).
- Y. Saito et al., IEEE VTC 2013-Spring; A. Benjebbour et al., ISPACS 2013 (NOMA).
- S. Diamond, S. Boyd, "CVXPY: A Python-embedded modeling language for convex optimization", JMLR 17, 2016.
- Q. Huangfu, J. A. J. Hall, "Parallelizing the dual revised simplex method", Math. Prog. Comp. 10, 2018 (HiGHS).
- P. J. Goulart, Y. Chen, "Clarabel: an interior-point solver for conic programs with quadratic
  objectives", arXiv:2405.12762, 2024.
