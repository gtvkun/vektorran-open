# Especificação: SINR por RB, abstração de enlace (EESM/MIESM) e curvas de BLER

> Módulos: `phy/sinr.py` (passo 7 do slot), `phy/link_abstraction/` (kind `link_abstraction`,
> passo 8), `phy/bler/` (tabelas de BLER + gerador `tools/gen_bler.py`, extra `[bler]`).
> Clean-room: redigida a partir das normas e da literatura citadas. Nenhuma tabela de BLER de terceiros
> é usada; todas as curvas são geradas pelo próprio projeto (§6).
> Dependências: `phy_tables.md` (MCS, TBS, N_RE), `csi_harq_la.md` (CQI, HARQ).

## 1. Propósito

1. Calcular, a cada slot, a SINR **pós-receptor por RB e por camada** de cada UE escalonado,
   com interferência **apenas** dos RBs efetivamente alocados nas células vizinhas
   (e dos UEs coescalonados por MU-MIMO/NOMA na própria célula).
2. Comprimir o vetor de SINRs de um bloco de transporte (transport block) em uma SINR efetiva AWGN equivalente
   (EESM ou MIESM).
3. Mapear SINR efetiva → BLER pela curva AWGN da modulação/taxa (modcod) e do tamanho de bloco.
4. Fornecer o mesmo mecanismo ao relatório de CSI (CQI pela BLER-alvo).

## 2. Convenções e formas

- `C` células, `U` UEs, `B` RBs lógicos, `R` antenas rx, `T` antenas tx, `L` camadas (≤ min(R,T)).
- Grandezas lineares em `float64` internamente; interfaces públicas em dB quando o nome terminar em `_db`.
- `serving[U]` (int, célula servidora), `rb_owner[C,B]` (int UE ou −1), para MU-MIMO
  `rb_users[C,B,K_mu]` (−1 = vazio), `layers[U]`, `mcs[U]`.
- Potência por RB: `p_rb[C,B]` [W]. Padrão: `P_tx / N_RB` em cada RB **alocado** e 0 nos não
  alocados (modo `interference: "allocated"`). Modo `"full_load"`: todas as células transmitem em
  todos os RBs (pior caso, útil para comparação com a literatura que supõe 100% de carga).
- Ruído térmico por RB: `N_rb = k_B·T_0·(12·Δf)·F` → em dBm:
  `N_rb_dBm = −174 + 10·log10(12·Δf[Hz]) + NF_dB` (k_B·T_0 = −174 dBm/Hz a 290 K;
  NF padrão de 9 dB para o UE — conferido: é o valor da calibração da TR 38.901 V17.0.0 Tab. 7.8-1. Para IMT-2020
  (M.2412-0 Tab. 5) usar 7 dB em 0,7/4 GHz e 10 dB em 30/70 GHz; NF da BS 5 dB (≤ 6 GHz) / 7 dB (30/70 GHz)).

## 3. SINR por RB (passo 7)

### 3.1 Modelo de sinal (por RB `b`, UE `u`, servidora `s = serving[u]`)

    y = sqrt(p_{s,b}/ν_u)·H_{s,u,b}·W_u·x_u                         (sinal desejado)
      + Σ_{v∈MU(s,b), v≠u} sqrt(p_{s,b}/ν_v)·H_{s,u,b}·W_v·x_v        (intra-célula: MU-MIMO)
      + Σ_{c≠s, o=rb_owner[c,b]≥0} sqrt(p_{c,b}/ν_o)·H_{c,u,b}·W_o·x_o (inter-célula, real)
      + n,    n ~ CN(0, N_rb·I_R)

- `H_{c,u,b} ∈ C^{R×T}`: canal do kind `fading`, já incluindo o ganho de grande escala
  `sqrt(10^{(−PL−SF+G_tx+G_rx)/10})` (convenção: `fading` entrega H normalizado com
  E[‖H‖_F²]=R·T e o módulo `sinr` multiplica pelo ganho de grande escala `g_lin[C,U]`).
- `W_u ∈ C^{T×ν_u}`, colunas com norma 1/… normalizadas de modo que ‖W_u‖_F² = ν_u
  (potência dividida igualmente entre as camadas: fator `1/ν_u` explícito acima). Obtido do kind
  `precoder` (`weights(H, csi)`), com o **PMI reportado** (CSI atrasada), e não com o canal atual.
  É isso que gera a perda por CSI desatualizada.
- Divisão de potência de NOMA: ver `schedulers.md` §PF-NOMA (fatores `a_k` substituem `1/ν`).

Defina por RB:

    A_u = sqrt(p_{s,b}/ν_u)·H_{s,u,b}·W_u                 ∈ C^{R×ν_u}   (coluna l = a_l)
    K_u = Σ_{interferentes j} (p_j/ν_j)·H_{c_j,u,b} W_j W_j^H H_{c_j,u,b}^H + N_rb·I_R   ∈ C^{R×R}

### 3.2 Receptores (SINR pós-detecção por camada l)

| Receptor | `receiver` | Fórmula | Referência |
|---|---|---|---|
| LMMSE (padrão) | `"mmse"` | γ_l = a_l^H (A_{−l}A_{−l}^H + K_u)^{−1} a_l  ≡  1/[(I_ν + A^H K_u^{−1} A)^{−1}]_{ll} − 1 | Tse & Viswanath (2005) §8.3.3; Kay (1993) |
| Zero-forcing | `"zf"` | G = (A^H A)^{−1} A^H; γ_l = 1 / [G K_u G^H]_{ll} | Paulraj et al. (2003) §7 |
| MRC (ν=1) | `"mrc"` | γ = (a^H a)² / (a^H K_u a) | Tse & Viswanath (2005) §3.3 |
| SISO simplificado | `"siso"` | γ = p_{s,b} g_{s,u} |h_{s,u,b}|² / (Σ_{c≠s} p_{c,b} g_{c,u} |h_{c,u,b}|² + N_rb) | — |

Notas:
- A forma `1/[(I + A^H K^{-1} A)^{-1}]_{ll} − 1` é a recomendada (uma inversão R×R + uma ν×ν por
  RB) por ser numericamente estável; implementar com `np.linalg.solve` em lote `[U_s, B, R, R]`.
- ZF exige ν ≤ R e A de posto cheio; se `cond(A^H A) > 1e8` → γ_l = 0 para aquela camada
  (aviso `warning` registrado e contado na métrica `zf_ill_conditioned`).
- MRC só é válido com ν=1; com ν>1, a configuração é rejeitada.
- Modo `"siso"`: aceita `H[C,U,1,1,B]` ou ganho por RB `G[C,U,B]` (modos simplificados do `fading`).
- A interferência intracelular de MU-MIMO entra em `K_u` (para MMSE/ZF/MRC). NOMA: o SIC é tratado no
  escalonador PF-NOMA (o módulo `sinr` recebe `sic_cancel[U,B]` = conjunto cancelado; ver `schedulers.md`).

### 3.3 Algoritmo (vetorizado)

```
para cada RB b (ou em lote [B]):
  ativos = {(c, o) : rb_owner[c,b] = o ≥ 0}  (+ co-escalonados MU)
  para cada UE escalonado u em b:
     A_u = sqrt(p/ν) H[s,u,:,:,b] @ W_u
     K_u = N_rb I + Σ_{(c,o)≠(s,u)} (p_c/ν_o) H[c,u,:,:,b] W_o W_o^H H[c,u,:,:,b]^H
```
Complexidade: O(U_sched·B·C_int·R²T). Otimizações obrigatórias:
- calcular apenas para os pares (u,b) alocados (`mask[U,B]`);
- `max_interferers` (padrão ∞; opcionalmente, os K mais fortes por ganho de grande escala — documentar o viés);
- quando `T=R=1`, usar o caminho escalar, sem álgebra matricial.

Saída: `sinr_layer[U,B,L_max]` (linear, NaN onde não alocado/camada inexistente) e
`sinr_rb_db[U,B]` = média aritmética linear das camadas (apenas para métricas/gráficos).
Também calcula `sinr_wideband_nominal[U]`, usado na associação e em gráficos.

### 3.4 Casos de teste (SINR)

| # | Configuração | Esperado |
|---|---|---|
| S1 | SISO, p_s=1, g_s=1, |h|²=1, N=0.1, sem interferência | γ = 10 (10 dB) |
| S2 | S1 + interferente p=1, g=0.5, |h|²=1 alocado no RB | γ = 1/(0.5+0.1) = 1.6667 |
| S3 | S2, mas com o interferente **não alocado** no RB (rb_owner=−1) | γ = 10 |
| S4 | R=2, T=1, ν=1, H=[1, 1]^T, p=1, N=1, sem interf.; MRC e MMSE | γ = ‖h‖²/N = 2 (ambos) |
| S5 | R=2, T=2, ν=2, H=I, W=I, p=2 (1 por camada), N=0.5; MMSE e ZF | γ_l = 2 por camada (sem interferência entre camadas) |
| S6 | R=2, T=2, ν=2, H=[[1,0.5],[0.5,1]], W=I, p=2, N=0.1; ZF | G=(H^H H)^{-1}H^H; γ_l = 1/(0.1·[(H^H H)^{-1}]_{ll}) = 4.5 |
| S7 | S6 com MMSE | γ_l = 1/[(I + H^H H/0.1)^{-1}]_{ll} − 1 = 82.25/13.5 − 1 = 5.0926 (≥ ZF) |
| S8 | Propriedade: γ_MMSE ≥ γ_ZF e γ_MMSE ≥ γ_MRC (ν=1) para canais aleatórios (1000 sorteios, semente 0) | sempre verdadeiro (tolerância 1e−9 relativa) |
| S9 | Ruído: μ=1, NF=9 dB | N_rb_dBm = −174 + 10·log10(360e3) + 9 = −109.44 dBm |

(S6: H^H H = [[1.25,1],[1,1.25]], inversa = [[1.25,−1],[−1,1.25]]/0.5625 → diag 2.2222;
γ = 1/(0.1·2.2222) = 4.5. S7: I + 10·H^H H = [[13.5,10],[10,13.5]], det 82.25.)

## 4. Mapeamento de SINR efetiva (ESM)

Entrada por TB do UE u: conjunto Ω_u = {(b,l)} de RBs alocados × camadas, γ_i (linear),
modcod (Qm, R). Todos os REs de um RB são tratados com a mesma SINR (granularidade de RB).
Se o TB for mapeado em ν camadas, todas as camadas entram no mesmo conjunto (um TB por UE, até
4 camadas — TS 38.212 §7.3; >4 camadas = 2 TBs, **a v1 modela 1 TB por UE e limita ν≤4** ou
trata 2 TBs como um só, de forma documentada).

### 4.1 EESM (Exponential Effective SINR Mapping)

    γ_eff = −β · ln( (1/N) Σ_{i=1}^{N} exp(−γ_i / β) )

Referências: Ericsson, "System-level evaluation of OFDM — further considerations", 3GPP
TSG-RAN WG1 #35, R1-031303, 2003; Brueninghaus et al., PIMRC 2005.

- β > 0 depende do modcod; γ_eff ≤ média aritmética; → min(γ_i) quando β→0; → média quando β→∞.
- Implementar com a forma estável log-sum-exp: `γ_eff = −β·(logsumexp(−γ/β) − ln N)`.
- **β por modcod: calibrado pelo próprio projeto** (§4.4); não há valor normativo. Arquivo
  `data/esm/eesm_beta_<curveset>.json`.

### 4.2 MIESM (Mutual Information ESM) — padrão

    I_eff = (1/N) Σ_i I_m(γ_i / α_1)
    γ_eff = α_2 · I_m^{−1}(I_eff)

com `I_m(γ)` = informação mútua **BICM por bit codificado** (∈[0,1]) da constelação de ordem m
com mapeamento Gray, e α_1 = α_2 = 1 por padrão (fatores de calibração opcionais por modcod).
Referências: Brueninghaus et al. (2005); IEEE 802.16m Evaluation Methodology Document
(IEEE 802.16m-08/004r5, 2009), §"PHY abstraction"; Caire, Taricco & Biglieri (1998) para BICM.

**Definição exata (normativa no simulador)**: para a constelação X (|X| = 2^m, energia média 1),
rótulo b_k(x), ruído CN(0, 1/γ):

    I_m(γ) = 1 − (1/m) Σ_{k=1}^{m} E_{x,n}[ log2( Σ_{x'∈X} e^{−γ|y−x'|²} / Σ_{x'∈X: b_k(x')=b_k(x)} e^{−γ|y−x'|²} ) ],
    y = x + n

Calculada **deterministicamente** por quadratura de Gauss–Hermite 2-D (n_GH = 40 pontos por
dimensão, nós escalados por `sqrt(1/γ)`) para cada ponto da constelação, em uma grade
γ_dB ∈ [−20, 40] com passo de 0,05 dB; tabela pré-calculada `data/esm/bicm_mi.npz`
(gerada por `tools/gen_bicm_mi.py`, sem dependências extras). Constelações: QPSK, 16/64/256QAM
quadradas com rótulo Gray separável em I/Q (equivalente em MI ao mapeamento de TS 38.211 §5.1,
pois a MI média por bit é invariante à ordem dos bits — conferido: as fórmulas da TS 38.211 V17.4.0 §5.1.3–5.1.5
(ex. 16QAM: parte real ∝ (1−2b0)(2−(1−2b2))) seguem o código Gray binário refletido em cada eixo, bits pares em I e ímpares em Q).

Valores de referência (calculados com a definição acima; tolerância de teste ±0,002):

| γ [dB] | −5 | 0 | 5 | 10 | 15 | 20 | 25 |
|---|---|---|---|---|---|---|---|
| QPSK | 0.1977 | 0.4859 | 0.8592 | 0.9967 | 1.0000 | 1.0000 | 1.0000 |
| 16QAM | 0.0843 | 0.2248 | 0.4829 | 0.7909 | 0.9821 | 1.0000 | 1.0000 |
| 64QAM | 0.0533 | 0.1406 | 0.3004 | 0.5281 | 0.7797 | 0.9669 | 0.9999 |
| 256QAM | 0.0394 | 0.1036 | 0.2195 | 0.3789 | 0.5715 | 0.7805 | 0.9521 |

(validados também por Monte Carlo independente com 2·10⁵ amostras: diferença < 0,002.)

**Aproximação em forma fechada (alternativa, não padrão)** — função J de ten Brink com ajuste de
Brännström et al. (2005):

    J(x) = a1 x³ + b1 x² + c1 x,                     0 ≤ x < 1.6363
         = 1 − exp(a2 x³ + b2 x² + c2 x + d2),        1.6363 ≤ x < 10
         = 1,                                         x ≥ 10
    a1=−0.04210661, b1=0.209252, c1=−0.00640081, a2=0.00181492, b2=−0.142675, c2=−0.0822054, d2=0.0549608

    QPSK:  I(γ) = J(2√γ)                                     (exata a menos do ajuste de J)
    16QAM: I(γ) = ½J(0.8√γ) + ¼J(2.17√γ) + ¼J(0.965√γ)
    64QAM: I(γ) = ⅓J(1.47√γ) + ⅓J(0.529√γ) + ⅓J(0.366√γ)

(**corrigido**: coeficientes de J e de 16/64QAM conforme IEEE 802.16m-08/004r5 (EMD, 2009-01-15) §4.3.2, eq. (52)
e Tab. 29. Os coeficientes da versão anterior desta especificação não eram os do EMD, e os erros citados a seguir foram medidos
com eles; a verificação deve ser refeita com os do EMD). Verificação feita neste projeto: QPSK
coincide com a definição exata (erro < 2·10⁻⁴); 16QAM/64QAM têm erro de até ≈0,03/0,05 em
γ ≤ 0 dB (ex. 16QAM 0 dB: 0.194 vs 0.225; 64QAM 10 dB: 0.487 vs 0.528). **Decisão**: usar a
tabela exata por padrão; a aproximação existe apenas para comparação com a literatura.

Inversão I_m^{−1}: interpolação linear de γ_dB em função de I na tabela (I é estritamente
crescente na grade até a saturação; truncar I_eff em [I_m(−20 dB), I_m(40 dB) − 1e−9]).

### 4.3 Escolha entre ESMs e parâmetros

| Parâmetro (`link_abstraction`) | Valor padrão | Valores | Unidade |
|---|---|---|---|
| `esm` | `"miesm"` | `miesm`, `eesm`, `mean`, `min` | – |
| `beta_file` | conjunto do curveset | caminho | – |
| `alpha1`, `alpha2` | 1.0 | (0, 5] | – |
| `curveset` | `"vektor-awgn-ldpc-v1"` | nome do conjunto de BLER | – |
| `bler_mode` | `"table"` | `table`, `analytic`, `threshold` | – |
| `implementation_gap_db` (analytic) | 1.0 (validado com pontos de referência LDPC do NR simulados com o Sionna, §6.5) | 0..3 | dB |

`mean` (média aritmética linear) e `min` são referências (baselines) para estudos de ablação.

### 4.4 Calibração de β (EESM) e α (MIESM)

Procedimento reprodutível (`tools/calibrate_esm.py`), para cada modcod m:
1. Gerar N_ch = 500 realizações de um canal seletivo em frequência (TDL-C 300 ns, 3 km/h, TR 38.901
   §7.7.2, usando o próprio kind `fading`) sobre n_PRB = 16 RBs; para cada realização e SNR média
   em uma grade de 1 dB, obter γ_i por RB.
2. BLER_k "verdadeira": (a) com `[bler]`, simulação de enlace do TB com o Sionna sobre os γ_i (LLRs por RB
   com a SINR de cada RB) — referência; (b) sem `[bler]`, usa-se o MIESM exato como referência
   (calibração EESM→MIESM).
3. β* = argmin_β Σ_k [ log10 BLER_AWGN(γ_eff,k(β)) − log10 BLER_k ]², somente pontos com
   10⁻³ ≤ BLER_k ≤ 0,9 (busca em grade log β ∈ [0.1, 200] + refinamento por seção áurea).
4. Salvar β* e o RMSE em dB (ΔSNR equivalente) por modcod no JSON.

Testes ESM:
- E1: γ = [1, 10] (linear), β = 1 → γ_eff = 1.69302; β = 5 → 3.70085.
- E2: γ constante (todos iguais) → γ_eff = γ para EESM (qualquer β) e MIESM (tolerância 1e−6 rel).
- E3: MIESM QPSK, γ = [1, 10] → I_eff = (0.4859 + 0.9967)/2 = 0.7413 → γ_eff ≈ 2.125 (3.27 dB) (±0.02 dB).
- E4: monotonicidade: o aumento de qualquer γ_i não diminui γ_eff.
- E5: min(γ) ≤ γ_eff ≤ mean(γ) para EESM e MIESM.

## 5. BLER vs SINR efetiva

### 5.1 Interface do kind `link_abstraction`

```python
class LinkAbstraction(Protocol):
    def effective_sinr(self, sinr_layer: Float[U,B,L], mask: Bool[U,B,L],
                       modcod: Int[U]) -> Float[U]            # dB; NaN se UE sem alocação
    def bler(self, sinr_eff_db: Float[U], modcod: Int[U], n_re: Int[U],
             harq_state: HarqCombineState | None = None) -> Float[U]   # ∈[0,1]
    def decode(self, p: Float[U], rng: Generator) -> Bool[U]  # ACK = rng.random() >= p
```
`modcod` = índice no conjunto unificado de modcods (§5.3). `n_re` = N_RE do TB (para escolher a
curva do tamanho de bloco). `rng` = fluxo dedicado `"link/decode"` (números aleatórios comuns:
o sorteio de decodificação do UE u no slot t é independente das decisões do escalonador —
implementa-se sorteando sempre `U_max` uniformes por slot e usando o de índice u).

### 5.2 Modos de BLER

1. `table` (padrão): curvas AWGN pré-geradas (§6) BLER(γ_dB; modcod, tamanho de bloco).
   Interpolação **linear em γ_dB de log10(BLER)**; fora da grade: γ abaixo → 1.0;
   acima → 0.0 (abaixo de 1e−5, considera-se 0). Tamanho de bloco: usa-se a curva do tamanho de
   referência **mais próximo em log(N_RE), desde que ≤** ao real (conservador); se `size_interp=true`,
   interpolar linearmente em log(N_RE) entre os dois vizinhos.
2. `analytic`: aproximação normal de bloco finito (§6.4).
3. `threshold`: BLER = 0 se γ_eff ≥ γ_th(modcod); caso contrário, 1, com γ_th obtido da curva de 10%.
   (Útil para validação e para RL rápido.)

### 5.3 Conjunto unificado de modcods

Os pares (Qm, R×1024) das 3 tabelas de CQI e das 3 tabelas de MCS são unidos, sem duplicatas, e ordenados por
eficiência; cada um recebe um `modcod_id`. As tabelas de MCS/CQI mapeiam índice → `modcod_id`.
As curvas são geradas por modcod (o que evita duplicatas e permite a escolha de CQI usando
exatamente a mesma família de curvas, §7).

## 6. Geração das curvas próprias de BLER em AWGN

### 6.1 Método de referência — Sionna (extra `[bler]`)

Referência: Hoydis et al., "Sionna: An Open-Source Library for Next-Generation Physical Layer
Research", arXiv:2203.11854 (2022); o Sionna é Apache-2.0 (seu uso como dependência é permitido).

Cadeia por (modcod, tamanho de referência):
1. Alocação de referência: n_PRB ∈ `ref_prbs` = {1, 2, 4, 8, 16, 32, 64, 128, 273}
   (padrão), N'_RE = 132 (valores padrão de `phy_tables.md` §7.2), ν = 1 → N_RE, TBS (TS 38.214
   §5.1.3.2), G = N_RE·Qm bits codificados.
2. Transmissor: `TBEncoder` do Sionna (módulo `sionna.nr` em 0.x / `sionna.phy.nr` em 1.x —
   conferido na documentação do Sionna 1.x, `sionna.phy.nr.TBEncoder` (em 0.x, `sionna.nr.TBEncoder`; o código
   exige `target_coderate` ≤ 948/1024): parâmetros `target_tb_size=TBS`,
   `num_coded_bits=G`, `target_coderate=R`, `num_bits_per_symbol=Qm`, `num_layers=1`) —
   inclui CRC do TB, segmentação, CRC de CB, LDPC 5G (BG conforme TS 38.212 §7.2.2), rate
   matching (RV0) e scrambling.
3. Mapeamento QAM Gray (`Mapper("qam", Qm)`), canal AWGN complexo com `no = 1/γ`.
4. Demapeador APP exato (`Demapper("app", ...)`) — não max-log (padrão; `maxlog` como opção
   documentada).
5. `TBDecoder` com LDPC BP (`num_bp_iter = 20`, decodificador padrão do Sionna); erro de bloco =
   falha do CRC do TB **ou** bits ≠ (usar a comparação de bits, que é a referência verdadeira).
6. Monte Carlo por ponto de SNR: interromper com ≥ `min_errors = 200` erros de bloco **ou**
   `max_blocks = 2·10⁵`; lotes de 1000 blocos em GPU/CPU.
7. Grade de SNR adaptativa: começa em γ_start = γ_shannon_bicm(R·Qm) − 1 dB, com passo de 0,2 dB,
   até BLER < 10⁻⁴ ou até uma contagem com 0 erros em `max_blocks`; e, no sentido decrescente, até BLER > 0,99.
8. Semente: `SeedSequence(curveset_seed).spawn` por (modcod, tamanho); registrar versões de
   Python, TensorFlow/PyTorch, Sionna, GPU.

Saída bruta: `errors[S]`, `trials[S]` por curva. O intervalo de confiança de Wilson de 95% é armazenado.

Custo (medido, §6.5): com o Sionna 2.2.1 em CPU a cadeia inteira custa 8,2–11,3 µs por bit codificado (mediana 8,9;
4 threads, CPU de notebook de 8 threads sem outras cargas, 20 iterações BP; `timing.csv`); com os parâmetros acima
(BLER até 10⁻⁴, `min_errors = 200`, `max_blocks = 2·10⁵`) o conjunto completo — os 34 modcods com R ≥ 1/5 que o
codificador do Sionna aceita × 9 tamanhos — é ≈ 6,7·10⁴ CPU-horas (≈ 1,4·10⁴ com `cb_approx`): exige GPU ou
uma grade reduzida.
Tamanhos grandes (273 PRB, C > 1): pode-se simular um único bloco de código (code block) e usar
BLER_TB ≈ 1 − (1 − BLER_CB)^C (aproximação documentada, `cb_approx=true`) — no AWGN, os CBs são
independentes; portanto, a aproximação é exata em AWGN, exceto pela diferença de K' entre CBs.

### 6.2 Pós-processamento
- Monotonização: impor BLER não crescente em γ (regressão isotônica sobre log10 BLER com pesos
  = trials).
- Ajuste suave opcional (armazenado separadamente): BLER(γ_dB) = ½·erfc((γ_dB − μ)/(√2·σ)) (dois
  parâmetros por curva, mínimos quadrados ponderados em log-BLER). Usado para extrapolação e em RL
  (por ser derivável).
- Validação: a curva de 10% deve ficar entre o limite BICM de Shannon para bloco finito (§6.4 com
  Δ=0) e 3 dB acima dele. Violação → erro na geração.

### 6.3 Formato de arquivo (`data/bler/<curveset>/`)

```
curveset.json      # metadados
curves.npz         # arrays
```
`curveset.json`:
```json
{
  "name": "vektor-awgn-ldpc-v1",
  "format_version": 1,
  "license": "CC-BY-4.0",
  "generator": "tools/gen_bler.py",
  "generator_git_hash": "...",
  "method": "sionna-ldpc5g-awgn" ,
  "versions": {"python": "...", "sionna": "...", "tensorflow": "..."},
  "seed": 20260101,
  "params": {"n_symb_sh": 12, "n_dmrs_prb": 12, "x_overhead": 0, "demapper": "app",
             "bp_iterations": 20, "min_errors": 200, "max_blocks": 200000, "cb_approx": true},
  "modcods": [{"id": 0, "qm": 2, "r1024": 30.0, "efficiency": 0.0586}, ...],
  "ref_n_prb": [1, 2, 4, 8, 16, 32, 64, 128, 273],
  "created_utc": "..."
}
```
`curves.npz`: `snr_db[S]` (grade comum; preenchimento com NaN não é permitido → grade comum de −10..35 dB com passo de
0,2 dB; pontos não simulados = NaN em `bler`), `bler[M,K,S]`, `errors[M,K,S]` (int64),
`trials[M,K,S]` (int64), `n_re[M,K]`, `tbs[M,K]`, `fit_mu_db[M,K]`, `fit_sigma_db[M,K]`.
Licença dos dados: **CC-BY-4.0** (dados gerados pelo projeto; código Apache-2.0). Alternativa
aceitável: Apache-2.0 também para os dados — a decisão final cabe ao mantenedor (ver relatório).
O carregador verifica `format_version`, checksum SHA-256 de `curves.npz` (campo `sha256`) e
registra o nome do curveset na procedência dos resultados.

Um curveset `analytic-v1` (gerado sem o Sionna pelo método do §6.4, no mesmo formato,
`method: "normal-approx-bicm"`) é distribuído com o pacote para que o núcleo funcione sem extras.

### 6.4 Alternativa analítica (sem Sionna): aproximação normal de bloco finito para BICM

Com base em Polyanskiy, Poor & Verdú, "Channel coding rate in the finite blocklength regime",
IEEE Trans. IT 56(5), 2010 (Eq. normal approximation), aplicada à densidade de informação BICM
(Martinez et al., "Bit-interleaved coded modulation revisited: a mismatched decoding
perspective", IEEE Trans. IT 55(6), 2009).

Para N_s = N_RE·ν símbolos, k = TBS + L_CRC bits de informação:

    BLER(γ) ≈ Q( (N_s · C_m(γ') − k + ½·log2 N_s) / sqrt(N_s · V_m(γ')) ),   γ'_dB = γ_dB − Δ

- C_m(γ) = m · I_m(γ) (bits/símbolo, BICM), V_m(γ) = Var[ Σ_k i_k(x;y) ] — variância da
  densidade de informação BICM por símbolo, i_k = 1 − log2(Σ_{x'} e^{…}/Σ_{x':b_k=b_k(x)} e^{…});
  calculada na mesma quadratura de Gauss–Hermite que I_m e tabelada (`bicm_mi.npz` contém `C` e `V`).
- Δ = `implementation_gap_db`: perda do LDPC 5G prático + demapeador; padrão de 1,0 dB, validado no §6.5
  (Δ ajustado de 0,72–1,22 dB, média de 0,96 dB; uma tabela Δ(Qm) só reduz o erro máximo de 0,26 para 0,23 dB; por isso, o Δ fixo
  foi mantido; um Δ por modcod não foi avaliado, pois a grade tem 1–3 tamanhos por modcod).
- Erro medido em relação ao LDPC do NR (§6.5): SNR de BLER 10 % dentro de ±0,28 dB (média −0,04 dB) com Δ = 1 dB; em BLER 1 %
  dentro de ±0,30 dB, mas esse número é uma extrapolação probit para os 18 de 28 casos sem ponto em BLER ≤ 1 %
  (±0,23 dB nos outros 10). A queda abrupta (cascata) da curva analítica é **mais íngreme** que a da real: o SNR(10 %) − SNR(50 %) da referência
  é 1,03–1,70× o analítico (média 1,20; 1,03–1,39 com 1 PRB, 1,08–1,42 com 4 PRB, 1,03–1,70 com 16 PRB, só 4 casos),
  para blocos curtos e longos; o efeito na faixa de BLER de 1 %–50 % é ≤ 0,3 dB; por isso, nenhuma correção de inclinação
  é aplicada.

Casos de teste (Δ = 0, valores calculados com a definição acima, tolerância ±0,05 dB):

| # | Mod | N_s | k | γ@BLER=10% |
|---|---|---|---|---|
| B1 | QPSK | 1560 | 384 | −6,88 dB |
| B2 | 16QAM | 8112 | 15696 | 5,10 dB |
| B3 | 64QAM | 8112 | 45059 | 18,53 dB |

Propriedades: B1 com γ±0,2 dB → BLER 0,227 / 0,035 (tolerância ±0,01); BLER monotonicamente
decrescente em γ; aumentar N_s com k/N_s fixo torna a curva mais íngreme.

### 6.5 Validação com pontos de referência LDPC do NR simulados com o Sionna

Dados de referência: `scripts/gen_reference_bler_sionna.py` (Sionna 2.2.1, PyTorch em CPU; TBEncoder/TBDecoder de
`sionna.phy.nr`, base graphs LDPC da TS 38.212, rate matching RV0, scrambling, QAM Gray, AWGN, demapeador APP exato,
20 iterações BP) em uma grade reduzida: 12 modcods das tabelas MCS 1–3 × n_PRB ∈ {1, 4} (+ 16 para quatro deles),
28 casos, 155 pontos de SNR, grade de 0,25 dB em torno de BLER 10 %, ≥ 60 erros de bloco ou 2000 blocos por ponto
(133 369 blocos, ≈ 2,5 h de tempo de relógio por ponto, somadas sobre três processos paralelos em uma CPU compartilhada de notebook de 8 threads). Taxas de código < 1/5 ficam fora da referência — as taxas QPSK 30…193/1024 da tabela 3 e também os
índices 0–2 da tabela MCS 1 (R = 120, 157, 193/1024): o codificador LDPC do Sionna 2.2.1 as rejeita (sem repetição); a
menor taxa validada é 251/1024, e Δ = 1 dB é uma extrapolação abaixo dela. A cadeia do Sionna confirma k = TBS e
n = N_RE·Qm em todos os casos; o base graph, o número de code blocks e o K' por caso estão no `meta.json`
(`case_structure`: os dois base graphs da TS 38.212 §7.2.2 aparecem, BG1 e BG2; dois code blocks só com 16 PRB para 64QAM 719 e 256QAM 841). O k analítico considera
apenas o CRC do TB, não os CRCs de 24 bits dos CBs desses dois casos com vários CBs (≈ 0,02 dB). Os dados estão armazenados em
`validation/results/link_abstraction_sionna/` (`bler_points.csv`, `bler_points_ci.csv` com o intervalo de Wilson de
95 % de cada ponto, `meta.json` com versões, semente e divisão em shards, `timing.csv`; dados CC-BY-4.0). Ajuste e
comparação: `python validation/link_abstraction_check.py` (curva probit por caso por máxima verossimilhança binomial,
intervalos bootstrap de 95 % de Δ e da SNR@1 % com 200 reamostragens → `link_abstraction_fit.csv`); verificado por
`tests/test_standards_studies.py`. Os intervalos bootstrap de Δ são de ±0,01–0,04 dB, os da SNR@1 % têm 0,04–0,15 dB de
largura: a dispersão da tabela decorre das diferenças entre casos, e não do ruído de Monte Carlo.

| Qm | R×1024 | n_PRB | TBS | SNR@10 % ref [dB] | Δ ajustado [dB] | erro com Δ = 1 dB [dB] | largura ref / analítica [dB] |
|---|---|---|---|---|---|---|---|
| 2 | 251 | 1 | 64 | -0,75 | +1,22 | +0,21 | 1,09 / 1,06 |
| 2 | 251 | 4 | 256 | -2,14 | +1,02 | +0,02 | 0,62 / 0,57 |
| 2 | 449 | 1 | 112 | +1,73 | +1,08 | +0,08 | 0,93 / 0,84 |
| 2 | 449 | 4 | 456 | +0,79 | +0,94 | -0,06 | 0,49 / 0,44 |
| 2 | 449 | 16 | 1864 | +0,54 | +0,89 | -0,11 | 0,23 / 0,22 |
| 2 | 602 | 1 | 152 | +3,48 | +0,96 | -0,04 | 0,85 / 0,75 |
| 2 | 602 | 4 | 640 | +2,85 | +0,78 | -0,22 | 0,44 / 0,38 |
| 4 | 378 | 1 | 192 | +5,07 | +0,98 | -0,02 | 0,83 / 0,73 |
| 4 | 378 | 4 | 808 | +4,68 | +0,94 | -0,06 | 0,43 / 0,37 |
| 4 | 616 | 1 | 320 | +8,97 | +1,00 | +0,00 | 0,71 / 0,61 |
| 4 | 616 | 4 | 1288 | +8,37 | +0,93 | -0,07 | 0,37 / 0,31 |
| 4 | 616 | 16 | 5120 | +8,01 | +0,83 | -0,17 | 0,16 / 0,16 |
| 4 | 658 | 1 | 336 | +9,43 | +0,98 | -0,02 | 0,66 / 0,60 |
| 4 | 658 | 4 | 1352 | +8,82 | +0,90 | -0,10 | 0,34 / 0,30 |
| 6 | 466 | 1 | 368 | +10,66 | +1,00 | -0,00 | 0,69 / 0,62 |
| 6 | 466 | 4 | 1480 | +10,14 | +0,98 | -0,02 | 0,35 / 0,31 |
| 6 | 719 | 1 | 552 | +15,12 | +0,95 | -0,05 | 0,62 / 0,54 |
| 6 | 719 | 4 | 2216 | +14,62 | +0,90 | -0,10 | 0,33 / 0,27 |
| 6 | 719 | 16 | 8968 | +14,79 | +1,09 | +0,09 | 0,23 / 0,14 |
| 6 | 873 | 1 | 672 | +18,20 | +0,82 | -0,18 | 0,65 / 0,53 |
| 6 | 873 | 4 | 2728 | +17,84 | +0,72 | -0,28 | 0,33 / 0,27 |
| 8 | 682,5 | 1 | 704 | +19,04 | +0,98 | -0,02 | 0,64 / 0,53 |
| 8 | 682,5 | 4 | 2792 | +18,60 | +1,15 | +0,15 | 0,35 / 0,27 |
| 8 | 841 | 1 | 888 | +23,26 | +0,90 | -0,10 | 0,62 / 0,50 |
| 8 | 841 | 4 | 3496 | +22,36 | +0,84 | -0,16 | 0,31 / 0,25 |
| 8 | 841 | 16 | 13832 | +22,15 | +1,03 | +0,03 | 0,18 / 0,13 |
| 8 | 948 | 1 | 984 | +26,29 | +1,09 | +0,09 | 0,75 / 0,54 |
| 8 | 948 | 4 | 3904 | +25,27 | +0,89 | -0,11 | 0,38 / 0,27 |

Resumo: Δ médio de 0,96 dB (0,72–1,22); por modulação 0,98 / 0,94 / 0,92 / 0,98 dB (QPSK/16/64/256QAM). Com o
Δ = 1 dB padrão, a SNR de BLER 10 % fica dentro de ±0,28 dB (média −0,04 dB); a SNR de BLER 1 % fica dentro de
±0,30 dB, uma extrapolação probit para os 18 casos sem ponto em BLER ≤ 1 % (±0,23 dB nos outros 10). O melhor Δ único
(0,96 dB) resulta em ±0,26 dB, e um Δ por Qm, em ±0,23 dB; ou seja, o resíduo é uma dispersão entre casos (rate matching, efeitos de
bloco curto), e não uma tendência por modulação. **Decisão**: o padrão fica em 1 dB; sem tabela Δ(Qm). "Largura" é
SNR(10 %) − SNR(50 %): a cascata real é 1,03–1,70× mais larga que a analítica (média 1,20, ver §6.4). Os valores padrão e
os resultados de referência (golden) não mudam.

Custo (item 33): `python scripts/gen_reference_bler_sionna.py --bench --threads 4` na mesma máquina, sem outras cargas, resulta em
8,2–11,3 µs por bit codificado (mediana 8,9, `timing.csv`). `python validation/link_abstraction_check.py` converte a
mediana no custo de um curveset completo (`full_curveset_cost_h`, presets `--cost-preset spec reduced`):
≈ 6,7·10⁴ CPU-horas com os parâmetros do §6.1 (≈ 1,4·10⁴ com `cb_approx`), ≈ 520 CPU-horas (≈ 110 com `cb_approx`) com
os parâmetros reduzidos desta seção (60 erros / 2000 blocos, 12 pontos por curva). Um curveset Sionna completo exige,
portanto, GPU; o curveset embutido `analytic-v1` com Δ = 1 dB é o padrão validado.

## 7. Escolha do CQI pela BLER-alvo

TS 38.214 §5.2.2.1: o UE reporta o **maior** CQI tal que um PDSCH ocupando o *CSI reference
resource* (§5.2.2.5) com o modcod do CQI teria BLER de TB ≤ 0,1 (tabelas 1/2) ou ≤ 10⁻⁵ (tabela 3).

Algoritmo (vetorizado em `[U]` ou `[U, n_subbands]`):
```
para q = 15..1 (decrescente):
    m = modcod_of_cqi[table][q]
    γ_eff = ESM(γ_i sobre os RBs do CSI reference resource (wideband ou sub-banda), m)
    se BLER(γ_eff, m, n_re_ref) ≤ bler_target: CQI = q; parar
se nenhum: CQI = 0
```
- `n_re_ref`: N_RE do CSI reference resource = N'_RE(valores padrão) × n_PRB da banda/sub-banda
  (a TS 38.214 §5.2.2.5 supõe 2 símbolos de controle, sem CSI-RS etc. — adotam-se os valores padrão do
  cenário). Conferido (TS 38.214 V17.5.0 §5.2.2.5): 2 primeiros símbolos de controle, 12 símbolos de PDSCH+DM-RS,
  sem SSB/PBCH, sem CSI-RS (NZP/ZP), RV 0, DM-RS front-loaded = `maxLength`; no tempo, n_CSI_ref ≥ 4·2^μ_DL slots
  antes do relatório (CSI periódica/semipersistente com um recurso).
- `bler_target` padrão de 0,1 (tabela 1/2), 1e−5 (tabela 3); configurável.
- Com MIESM, γ_eff depende de m (função I_m), por isso o laço é por CQI.
- Atalho para RL/alta velocidade: tabela γ_th(q) (SNR de BLER-alvo de cada CQI para o tamanho
  de referência) e CQI = max{q: γ_eff,q ≥ γ_th(q)}.

Testes:
- Q1: com BLER modo `threshold` e γ_th(q) crescente, γ_eff entre γ_th(7) e γ_th(8) → CQI 7.
- Q2: γ_eff abaixo de γ_th(1) → CQI 0.
- Q3: BLER real no AWGN, escolhendo o modcod do CQI reportado → BLER ≤ alvo (Monte Carlo com
  modo `table`, 10⁴ slots, tolerância estatística).
- Q4: CQI monotônico não decrescente com a SNR em AWGN.

## 8. Referências
- 3GPP TS 38.211 §5.1 (modulação); TS 38.212 §5.2.2, §7.2; TS 38.214 §5.1.3, §5.2.2.1, §5.2.2.5.
- 3GPP TR 38.901 V17, §7.7.2 (TDL) — calibração.
- Ericsson, R1-031303, "System-level evaluation of OFDM — further considerations", 3GPP RAN1#35, 2003 (EESM).
- K. Brueninghaus, D. Astély, T. Sälzer, S. Visuri, A. Alexiou, S. Karger, G.-A. Seraji, "Link performance
  models for system level simulations of broadband radio access systems", IEEE PIMRC 2005.
- IEEE 802.16m-08/004r5, "IEEE 802.16m Evaluation Methodology Document (EMD)", 2009.
- S. ten Brink, "Convergence behavior of iteratively decoded parallel concatenated codes", IEEE Trans.
  Commun. 49(10), 2001; F. Brännström, L. K. Rasmussen, A. J. Grant, "Convergence analysis and optimal
  scheduling for multiple concatenated codes", IEEE Trans. IT 51(9), 2005 (aproximação de J).
- G. Caire, G. Taricco, E. Biglieri, "Bit-interleaved coded modulation", IEEE Trans. IT 44(3), 1998.
- A. Martinez, A. Guillén i Fàbregas, G. Caire, F. Willems, "Bit-interleaved coded modulation revisited:
  a mismatched decoding perspective", IEEE Trans. IT 55(6), 2009.
- Y. Polyanskiy, H. V. Poor, S. Verdú, "Channel coding rate in the finite blocklength regime", IEEE Trans.
  IT 56(5), 2010.
- J. Hoydis et al., "Sionna: An open-source library for next-generation physical layer research",
  arXiv:2203.11854, 2022.
- D. Tse, P. Viswanath, *Fundamentals of Wireless Communication*, Cambridge, 2005 (§3.3, §8.3).
- A. Paulraj, R. Nabar, D. Gore, *Introduction to Space-Time Wireless Communications*, Cambridge, 2003.
