# Especificação — `fading` (TDL/CDL, modelo estocástico por clusters TR 38.901 §7.5, Doppler, modos simplificados)

Status: especificação para implementação (clean-room). Fonte primária: 3GPP TR 38.901 v17.0.0 (ETSI TR 138 901
V17.0.0), §7.1, §7.5 (passos 1–12, eq. 7.5-1 a 7.5-30, Tab. 7.5-2 a 7.5-11), §7.6.3, §7.6.6, §7.7 (Tab. 7.7.1-1 a
7.7.3-2, eq. 7.7-1, 7.7.6-1/2), Anexo A. Literatura para a geração de processos de Rayleigh (Jakes 1974; Zheng & Xiao
2003; Rappaport 2002).

## 1. Propósito

Gerar o canal de pequena escala por enlace (célula c, UE u), por RB b e por slot t, em quatro modos:

| Modo (`name`) | Saída | Uso |
|---|---|---|
| `stochastic_38901` | `H[C,U,R,T,B]` complexo (inclui os diagramas de antena) | MIMO/conformação de feixe realista, calibração completa |
| `cdl` | `H[C,U,R,T,B]` (CDL-A..E escalado) | nível de enlace (link-level) / estudos controlados |
| `tdl` | `g[C,U,B]` ganho de potência por RB (SISO) ou `H[C,U,R,T,B]` com correlação i.i.d./Kronecker | **padrão rápido** para escalonadores |
| `block` | `g[C,U,B]` Rayleigh/Rice em blocos tempo-frequência | máxima velocidade, DRL em grande escala |
| `none` | `g = 1` | apenas grande escala |

A perda de percurso, o SF e a O2I **não** são aplicados aqui (o passo 12 cabe ao motor). Em `stochastic_38901`/`cdl`, os ganhos de antena
estão incluídos em H (metadado `includes_antenna_gain=True`); nos modos `tdl`/`block`, não (`False`), e o motor aplica o
ganho de antena da grande escala.

## 2. Interface

`kind = "fading"`. Assinatura (ARCHITECTURE.md):
```
channel(links, t, rng) -> H[C,U,R,T,B]   (ou g[C,U,B] nos modos simplificados)
```
Detalhamento:
```
reset(dep: DeploymentResult, ls: LargeScaleState, antennas: AntennaSet, carrier: Carrier, rng) -> None
    # gera parâmetros de pequena escala por enlace (passos 1–10) — uma vez por drop/segmento
channel(links: LinkSet, t: float, rng) -> FadingOutput
    # avalia coeficientes no instante t (passo 11) nas frequências centrais dos RBs
```
- `links`: máscara/índices dos enlaces a avaliar (ex.: apenas as células "fortes" por UE, `top_k_cells`), com `los[C,U]`,
  ângulos LOS (de `deployment.geometry`), velocidades `ue_vel[U,3]`.
- `carrier`: fc [Hz], lista de frequências centrais de RB relativas a fc `f_b[B]` [Hz] (SCS·12·(b − (B−1)/2)).
- `t` em s. `FadingOutput.H` (complex64) ou `.gain` (float32) + metadados (`includes_antenna_gain`, `normalized=True`).
- Convenção de DL (BS = tx, UE = rx); no UL, trocam-se os papéis de chegada/partida (§7.5).
- Memória: H[C,U,R,T,B] pode ser enorme; a implementação DEVE suportar `top_k_cells` (padrão: 9 interferentes mais
  fortes + servidora) e avaliar em blocos de UEs.

## 3. Parâmetros

### 3.1 Parâmetros do componente

| Parâmetro | Valor padrão | Faixa | Unidade | Fonte |
|---|---|---|---|---|
| `mode` | `tdl` | ver §1 | — | — |
| `tdl_profile` | `auto` (A p/ NLOS, D p/ LOS) | `A`..`E`, `auto` | — | Tab. 7.7.2-1..5 |
| `ds_source` | `lsp` | `lsp`, `fixed` | — | §7.7.3 |
| `ds_desired` | 100 | 10–1000 | ns | Tab. 7.7.3-1 |
| `k_desired_db` | `lsp` ou valor | — | dB | §7.7.6 |
| `n_sinusoids` | 32 | 8–256 | — | Zheng & Xiao 2003 |
| `subcarriers_per_rb_eval` | 1 | 1–12 | — | média do ganho no RB |
| `block_time` | `auto` (T_c) | — | s | §6.4 |
| `block_rbs` | `auto` (B_c) | — | RBs | §6.4 |
| `pruning_db` | −25 | — | dB | §7.5 passo 6 |
| `renormalize_after_pruning` | false | bool | — | §7.5 passo 6 ("scaling factors need not be changed") |
| `polarization` | true | bool | — | §7.5 passo 9/11 |
| `spatial_consistency` | false | bool | — | §7.6.3 |
| `top_k_cells` | 10 | ≥1 | — | complexidade |
| `cluster_ds_default` | 3.91 | — | ns | §7.5 passo 11 (c_DS N/A) |

### 3.2 Parâmetros de LSP e clusters (Tab. 7.5-6 Parte 1 e 2; Tab. 7.5-7 a 7.5-10)

Notação: lgX = log10(X); DS em s; ângulos em graus; fc em GHz. Regras de frequência: **UMa** e **InH**: se fc < 6 GHz,
usa-se fc = 6 nos parâmetros dependentes de frequência (Tab. 7.5-6 notas 6; Tab. 7.5-7..10 nota 4); **UMi**: se
fc < 2 GHz, usa-se fc = 2 (nota 7). "L(f)" abrevia log10(1+fc); "l(f)" abrevia log10(fc).

**UMi-Street Canyon**

| Parâmetro | LOS | NLOS | O2I |
|---|---|---|---|
| µlgDS | −0.24 L(f) − 7.14 | −0.24 L(f) − 6.83 | −6.62 |
| σlgDS | 0.38 | 0.16 L(f) + 0.28 | 0.32 |
| µlgASD | −0.05 L(f) + 1.21 | −0.23 L(f) + 1.53 | 1.25 |
| σlgASD | 0.41 | 0.11 L(f) + 0.33 | 0.42 |
| µlgASA | −0.08 L(f) + 1.73 | −0.08 L(f) + 1.81 | 1.76 |
| σlgASA | 0.014 L(f) + 0.28 | 0.05 L(f) + 0.3 | 0.16 |
| µlgZSA | −0.1 L(f) + 0.73 | −0.04 L(f) + 0.92 | 1.01 |
| σlgZSA | −0.04 L(f) + 0.34 | −0.07 L(f) + 0.41 | 0.43 |
| µlgZSD (Tab. 7.5-8) | max[−0.21, −14.8 d2D/1000 + 0.01\|h_UT − h_BS\| + 0.83] | max[−0.5, −3.1 d2D/1000 + 0.01 max(h_UT − h_BS, 0) + 0.2] | conforme LOS/NLOS do trecho externo |
| σlgZSD | 0.35 | 0.35 | idem |
| µ_offset,ZOD [°] | 0 | −10^{−1.5 log10(max(10, d2D)) + 3.3} | idem |
| σ_SF [dB] | Tab. 7.4.1-1 (4) | Tab. 7.4.1-1 (7.82) | 7 |
| µ_K, σ_K [dB] | 9, 5 | — | — |
| r_τ | 3 | 2.1 | 2.2 |
| µ_XPR, σ_XPR [dB] | 9, 3 | 8.0, 3 | 9, 5 |
| N clusters, M raios | 12, 20 | 19, 20 | 12, 20 |
| c_DS [ns] | 5 | 11 | 11 |
| c_ASD, c_ASA, c_ZSA [°] | 3, 17, 7 | 10, 22, 7 | 5, 8, 3 |
| ζ (sombreamento por cluster) [dB] | 3 | 3 | 4 |

**UMa**

| Parâmetro | LOS | NLOS | O2I |
|---|---|---|---|
| µlgDS | −6.955 − 0.0963 l(f) | −6.28 − 0.204 l(f) | −6.62 |
| σlgDS | 0.66 | 0.39 | 0.32 |
| µlgASD | 1.06 + 0.1114 l(f) | 1.5 − 0.1144 l(f) | 1.25 |
| σlgASD | 0.28 | 0.28 | 0.42 |
| µlgASA | 1.81 | 2.08 − 0.27 l(f) | 1.76 |
| σlgASA | 0.20 | 0.11 | 0.16 |
| µlgZSA | 0.95 | −0.3236 l(f) + 1.512 | 1.01 |
| σlgZSA | 0.16 | 0.16 | 0.43 |
| µlgZSD (Tab. 7.5-7) | max[−0.5, −2.1 d2D/1000 − 0.01(h_UT − 1.5) + 0.75] | max[−0.5, −2.1 d2D/1000 − 0.01(h_UT − 1.5) + 0.9] | conforme trecho externo |
| σlgZSD | 0.40 | 0.49 | idem |
| µ_offset,ZOD [°] | 0 | e(f) − 10^{a(f) log10(max(b(f), d2D)) + c(f) − 0.07(h_UT − 1.5)} | idem |
| σ_SF [dB] | 4 | 6 | 7 |
| µ_K, σ_K [dB] | 9, 3.5 | — | — |
| r_τ | 2.5 | 2.3 | 2.2 |
| µ_XPR, σ_XPR [dB] | 8, 4 | 7, 3 | 9, 5 |
| N, M | 12, 20 | 20, 20 | 12, 20 |
| c_DS [ns] | max(0.25, 6.5622 − 3.4084 l(f)) | max(0.25, 6.5622 − 3.4084 l(f)) | 11 |
| c_ASD, c_ASA, c_ZSA [°] | 5, 11, 7 | 2, 15, 7 | 5, 8, 3 |
| ζ [dB] | 3 | 3 | 4 |

com a(f) = 0.208 l(f) − 0.782; b(f) = 25; c(f) = −0.13 l(f) + 2.03; e(f) = 7.66 l(f) − 5.96 (Tab. 7.5-7, nota).

**RMa** (até 7 GHz)

| Parâmetro | LOS | NLOS | O2I |
|---|---|---|---|
| µlgDS, σlgDS | −7.49, 0.55 | −7.43, 0.48 | −7.47, 0.24 |
| µlgASD, σlgASD | 0.90, 0.38 | 0.95, 0.45 | 0.67, 0.18 |
| µlgASA, σlgASA | 1.52, 0.24 | 1.52, 0.13 | 1.66, 0.21 |
| µlgZSA, σlgZSA | 0.47, 0.40 | 0.58, 0.37 | 0.93, 0.22 |
| µlgZSD (Tab. 7.5-9) | max[−1, −0.17 d2D/1000 − 0.01(h_UT − 1.5) + 0.22] | max[−1, −0.19 d2D/1000 − 0.01(h_UT − 1.5) + 0.28] | igual NLOS |
| σlgZSD | 0.34 | 0.30 | 0.30 |
| µ_offset,ZOD | 0 | arctan((35 − 3.5)/d2D) − arctan((35 − 1.5)/d2D) | idem NLOS |
| σ_SF [dB] | 4/6 (Tab. 7.4.1-1) | 8 | 8 |
| µ_K, σ_K | 7, 4 | — | — |
| r_τ | 3.8 | 1.7 | 1.7 |
| µ_XPR, σ_XPR | 12, 4 | 7, 3 | 7, 3 |
| N, M | 11, 20 | 10, 20 | 10, 20 |
| c_DS | N/A (→ 3.91 ns) | N/A | N/A |
| c_ASD, c_ASA, c_ZSA | 2, 3, 3 | 2, 3, 3 | 2, 3, 3 |
| ζ | 3 | 3 | 3 |

(offset ZOD do RMa, Tab. 7.5-9: a tabela não explicita a unidade. Como φ_offset,ZOD soma-se a ângulos em graus na
eq. (7.5-19), o arctan (em radianos) é convertido para graus — conferido com a TR 38.901 V17.0.0.)

**InH-Office**

| Parâmetro | LOS | NLOS |
|---|---|---|
| µlgDS | −0.01 L(f) − 7.692 | −0.28 L(f) − 7.173 |
| σlgDS | 0.18 | 0.10 L(f) + 0.055 |
| µlgASD, σlgASD | 1.60, 0.18 | 1.62, 0.25 |
| µlgASA | −0.19 L(f) + 1.781 | −0.11 L(f) + 1.863 |
| σlgASA | 0.12 L(f) + 0.119 | 0.12 L(f) + 0.059 |
| µlgZSA | −0.26 L(f) + 1.44 | −0.15 L(f) + 1.387 |
| σlgZSA | −0.04 L(f) + 0.264 | −0.09 L(f) + 0.746 |
| µlgZSD, σlgZSD (Tab. 7.5-10) | −1.43 L(f) + 2.228, 0.13 L(f) + 0.30 | 1.08, 0.36 |
| µ_offset,ZOD | 0 | 0 |
| σ_SF | 3 | 8.03 |
| µ_K, σ_K | 7, 4 | — |
| r_τ | 3.6 | 3 |
| µ_XPR, σ_XPR | 11, 4 | 10, 4 |
| N, M | 15, 20 | 19, 20 |
| c_DS | N/A (→ 3.91 ns) | N/A |
| c_ASD, c_ASA, c_ZSA | 5, 8, 9 | 5, 11, 9 |
| ζ | 6 | 3 |

**Correlações cruzadas** (Tab. 7.5-6; "—" = N/A):

| Par | UMi LOS | UMi NLOS | UMi O2I | UMa LOS | UMa NLOS | UMa O2I | RMa LOS | RMa NLOS | RMa O2I | InH LOS | InH NLOS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ASD vs DS | 0.5 | 0 | 0.4 | 0.4 | 0.4 | 0.4 | 0 | −0.4 | 0 | 0.6 | 0.4 |
| ASA vs DS | 0.8 | 0.4 | 0.4 | 0.8 | 0.6 | 0.4 | 0 | 0 | 0 | 0.8 | 0 |
| ASA vs SF | −0.4 | −0.4 | 0 | −0.5 | 0 | 0 | 0 | 0 | 0 | −0.5 | −0.4 |
| ASD vs SF | −0.5 | 0 | 0.2 | −0.5 | −0.6 | 0.2 | 0 | 0.6 | 0 | −0.4 | 0 |
| DS vs SF | −0.4 | −0.7 | −0.5 | −0.4 | −0.4 | −0.5 | −0.5 | −0.5 | 0 | −0.8 | −0.5 |
| ASD vs ASA | 0.4 | 0 | 0 | 0 | 0.4 | 0 | 0 | 0 | −0.7 | 0.4 | 0 |
| ASD vs K | −0.2 | — | — | 0 | — | — | 0 | — | — | 0 | — |
| ASA vs K | −0.3 | — | — | −0.2 | — | — | 0 | — | — | 0 | — |
| DS vs K | −0.7 | — | — | −0.4 | — | — | 0 | — | — | −0.5 | — |
| SF vs K | 0.5 | — | — | 0 | — | — | 0 | — | — | 0.5 | — |
| ZSD vs SF | 0 | 0 | 0 | 0 | 0 | 0 | 0.01 | −0.04 | 0 | 0.2 | 0 |
| ZSA vs SF | 0 | 0 | 0 | −0.8 | −0.4 | 0 | −0.17 | −0.25 | 0 | 0.3 | 0 |
| ZSD vs K | 0 | — | — | 0 | — | — | 0 | — | — | 0 | — |
| ZSA vs K | 0 | — | — | 0 | — | — | −0.02 | — | — | 0.1 | — |
| ZSD vs DS | 0 | −0.5 | −0.6 | −0.2 | −0.5 | −0.6 | −0.05 | −0.10 | 0 | 0.1 | −0.27 |
| ZSA vs DS | 0.2 | 0 | −0.2 | 0 | 0 | −0.2 | 0.27 | −0.40 | 0 | 0.2 | −0.06 |
| ZSD vs ASD | 0.5 | 0.5 | −0.2 | 0.5 | 0.5 | −0.2 | 0.73 | 0.42 | 0.66 | 0.5 | 0.35 |
| ZSA vs ASD | 0.3 | 0.5 | 0 | 0 | −0.1 | 0 | −0.14 | −0.27 | 0.47 | 0 | 0.23 |
| ZSD vs ASA | 0 | 0 | 0 | −0.3 | 0 | 0 | −0.20 | −0.18 | −0.55 | 0 | −0.08 |
| ZSA vs ASA | 0 | 0.2 | 0.5 | 0.4 | 0 | 0.5 | 0.24 | 0.26 | −0.22 | 0.5 | 0.43 |
| ZSD vs ZSA | 0 | 0 | 0.5 | 0 | 0 | 0.5 | −0.07 | −0.27 | 0 | 0 | 0.42 |

Distâncias de correlação: ver `shadowing.md` §3.2. Teste de integridade obrigatório: a transcrição desta tabela para
o código deve reproduzir os menores autovalores listados em `shadowing.md` §5.2 (±1e-3).

### 3.3 Tabelas auxiliares

Tab. 7.5-2 (C_φ^NLOS para AOA/AOD) por número de clusters N:

| N | 4 | 5 | 8 | 10 | 11 | 12 | 14 | 15 | 16 | 19 | 20 | 25 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C_φ^NLOS | 0.779 | 0.860 | 1.018 | 1.090 | 1.123 | 1.146 | 1.190 | 1.211 | 1.226 | 1.273 | 1.289 | 1.358 |

Tab. 7.5-4 (C_θ^NLOS para ZOA/ZOD):

| N | 8 | 10 | 11 | 12 | 15 | 19 | 20 | 25 |
|---|---|---|---|---|---|---|---|---|
| C_θ^NLOS | 0.889 | 0.957 | 1.031 | 1.104 | 1.1088 | 1.184 | 1.178 | 1.282 |

Tab. 7.5-3 (deslocamentos angulares dos raios α_m, espalhamento normalizado em 1): m = 1,2: ±0.0447; 3,4: ±0.1413; 5,6: ±0.2492;
7,8: ±0.3715; 9,10: ±0.5129; 11,12: ±0.6797; 13,14: ±0.8844; 15,16: ±1.1481; 17,18: ±1.5195; 19,20: ±2.1551
(ímpar = +, par = −).

Tab. 7.5-5 (subclusters dos 2 clusters mais fortes): R1 = {1,2,3,4,5,6,7,8,19,20}, potência 10/20, offset 0;
R2 = {9,10,11,12,17,18}, 6/20, 1.28 c_DS; R3 = {13,14,15,16}, 4/20, 2.56 c_DS.

## 4. Convenções geométricas (TR 38.901 §7.1)

- GCS: θ zênite (0° = +z), φ azimute a partir de +x. Vetor unitário (eq. 7.5-23/24):
  $\hat r(\theta,\phi) = [\sin\theta\cos\phi,\ \sin\theta\sin\phi,\ \cos\theta]^T$.
- LCS → GCS (orientação: α azimute, β inclinação para baixo, γ inclinação lateral), eq. 7.1-7/7.1-8 (ângulos) e 7.1-11/7.1-15 (rotação de
  polarização): ver `antenna.md` §4.2 — o `fading` recebe os diagramas já em GCS por meio de `AntennaSet.field_gcs(θ, φ)`.
- Ângulos LOS (passo 1c): para BS em x_c^eff e UE em x_u, $\mathbf d = \mathbf x_u - \mathbf x_c$;
  φ_LOS,AOD = atan2(d_y, d_x); θ_LOS,ZOD = arccos(d_z/‖d‖); φ_LOS,AOA = φ_LOS,AOD + 180°;
  θ_LOS,ZOA = 180° − θ_LOS,ZOD.

## 5. Modelo estocástico baseado em clusters (`stochastic_38901`) — §7.5

Executado por enlace (sítio, UE) nos passos 1–10 (idênticos para setores colocalizados — §7.5 "The outcome of
Steps 1-9 shall be identical for all the links from co-sited sectors to a UT"); o passo 11 é executado por célula (os diagramas de antena e a
orientação diferem por setor).

**Passo 1** — cenário, posições, ângulos LOS, diagramas/arranjos e orientações, velocidade do UE, fc e banda (§4).
Wrap-around: cada cópia de sítio é um sítio separado (nota do passo 1).

**Passo 2** — estado LOS/NLOS (`pathloss_los.md`) e interno/externo (deployment).

**Passo 3** — perda de percurso (`pathloss_los.md`).

**Passo 4** — LSPs correlacionados (DS, ASD, ASA, ZSD, ZSA, K, SF) via `shadowing.md` §5.2 (eq. S-3), ordem
[SF, K, DS, ASD, ASA, ZSD, ZSA], decomposição de Cholesky da matriz de correlação cruzada; limitação (clipping) ASA, ASD ≤ 104°, ZSA, ZSD ≤ 52°.

**Passo 5** — atrasos de cluster (eq. 7.5-1 a 7.5-4):
$$\tau'_n = -r_\tau\,DS\,\ln X_n,\quad X_n\sim\mathcal U(0,1),\ n=1..N \tag{F-1}$$
$$\tau_n = \mathrm{sort}(\tau'_n - \min_n \tau'_n) \tag{F-2}$$
LOS: $C_\tau = 0.7705 - 0.0433K + 0.0002K^2 + 0.000017K^3$ (K em dB) e $\tau_n^\text{LOS} = \tau_n / C_\tau$ (F-3);
$\tau_n^\text{LOS}$ é usado na resposta ao impulso, **não** na geração de potências.

**Passo 6** — potências (eq. 7.5-5 a 7.5-8):
$$P'_n = \exp\!\left(-\tau_n\frac{r_\tau - 1}{r_\tau DS}\right)10^{-Z_n/10},\quad Z_n\sim\mathcal N(0,\zeta^2) \tag{F-4}$$
$$P_n = P'_n / \textstyle\sum_{n'} P'_{n'} \tag{F-5}$$
(F-4 usa τ_n não escalado.) LOS: $P_{1,\text{LOS}} = K_R/(K_R+1)$ e, **apenas para geração de ângulos** (eq. 7.5-9 e
7.5-14), $P_n^\text{ang} = \frac{1}{K_R+1}P_n + \delta(n-1)P_{1,\text{LOS}}$ (F-6). Em (7.5-22) usa-se P_n de (F-5).
Cada raio recebe P_n/M. Removem-se os clusters com $P_n < 10^{-25/10}\max P_n$ (comparação com $P^\text{ang}$ em LOS —
decisão: usar as potências de (F-6) em LOS, pois o critério é "compared to the maximum cluster power"); não se renormaliza.

**Passo 7** — ângulos.

AOA (eq. 7.5-9 a 7.5-13), PAS gaussiano envolvido (wrapped Gaussian):
$$\phi'_{n,\text{AOA}} = \frac{2(ASA/1.4)\sqrt{-\ln(P_n/\max P_n)}}{C_\phi} \tag{F-7}$$
$C_\phi = C_\phi^\text{NLOS}$ (Tab. 7.5-2, com N **da tabela de parâmetros**, antes da poda — conferido: o §7.5 passo 6
estabelece que os fatores de escala não mudam após a eliminação de clusters)
em NLOS; em LOS $C_\phi = C_\phi^\text{NLOS}(1.1035 - 0.028K - 0.002K^2 + 0.0001K^3)$.
$$\phi_{n,\text{AOA}} = X_n\phi'_{n,\text{AOA}} + Y_n + \phi_\text{LOS,AOA},\quad X_n\sim\mathcal U\{-1,1\},\ Y_n\sim\mathcal N(0,(ASA/7)^2) \tag{F-8}$$
LOS: $\phi_{n,\text{AOA}} = (X_n\phi'_{n} + Y_n) - (X_1\phi'_{1} + Y_1 - \phi_\text{LOS,AOA})$ (F-9) — força o cluster 1 a ficar na
direção LOS. Raios: $\phi_{n,m,\text{AOA}} = \phi_{n,\text{AOA}} + c_\text{ASA}\alpha_m$ (F-10).
AOD: idêntico, com ASD, c_ASD e φ_LOS,AOD.

ZOA (eq. 7.5-14 a 7.5-18), PAS laplaciano:
$$\theta'_{n,\text{ZOA}} = -\frac{ZSA\,\ln(P_n/\max P_n)}{C_\theta} \tag{F-11}$$
$C_\theta = C_\theta^\text{NLOS}$ (Tab. 7.5-4) em NLOS; em LOS $C_\theta^\text{NLOS}(1.3086 + 0.0339K - 0.0077K^2 + 0.0002K^3)$.
$$\theta_{n,\text{ZOA}} = X_n\theta'_{n} + Y_n + \bar\theta_\text{ZOA},\quad Y_n\sim\mathcal N(0,(ZSA/7)^2),\ \bar\theta_\text{ZOA} = 90°\ \text{(O2I)},\ \theta_\text{LOS,ZOA}\ \text{(senão)} \tag{F-12}$$
LOS: forma (F-9) análoga com θ_LOS,ZOA (eq. 7.5-17). Raios: $\theta_{n,m,\text{ZOA}} = \theta_{n,\text{ZOA}} + c_\text{ZSA}\alpha_m$;
se, após a redução a [0, 360°], θ ∈ [180°, 360°], usa-se 360° − θ (eq. 7.5-18).

ZOD (eq. 7.5-19/20): $\theta_{n,\text{ZOD}} = X_n\theta'_{n,\text{ZOD}} + Y_n + \theta_\text{LOS,ZOD} + \mu_\text{offset,ZOD}$,
$Y_n\sim\mathcal N(0,(ZSD/7)^2)$, θ'_ZOD por (F-11) com ZSD;
raios $\theta_{n,m,\text{ZOD}} = \theta_{n,\text{ZOD}} + \frac38 10^{\mu_\text{lgZSD}}\alpha_m$ (F-13). LOS: forma (7.5-17) (sem offset).

**Passo 8** — acoplamento aleatório: para cada cluster (e subcluster, nos 2 mais fortes), permutações aleatórias
independentes que associam AOD↔AOA, ZOD↔ZOA e AOD↔ZOD entre os M raios.
Implementação: para cada (n), índices `perm_AOA, perm_ZOA, perm_ZOD` (permutações de 0..M−1, dentro de cada R_i para
n ∈ {1,2}) aplicados aos deslocamentos α_m de cada domínio; AOD usa a ordem natural.

**Passo 9** — XPR por raio (eq. 7.5-21): $\kappa_{n,m} = 10^{X_{n,m}/10}$, $X_{n,m}\sim\mathcal N(\mu_\text{XPR},\sigma_\text{XPR}^2)$.

**Passo 10** — fases iniciais $\Phi^{\theta\theta}_{n,m}, \Phi^{\theta\phi}_{n,m}, \Phi^{\phi\theta}_{n,m}, \Phi^{\phi\phi}_{n,m}\sim\mathcal U(-\pi,\pi)$.

**Passo 11** — coeficientes. Para os N−2 clusters mais fracos (n = 3..N), eq. 7.5-22:
$$H^\text{NLOS}_{u,s,n}(t) = \sqrt{\frac{P_n}{M}}\sum_{m=1}^{M}
\begin{bmatrix}F_{rx,u,\theta}\\F_{rx,u,\phi}\end{bmatrix}^T\!\!(\theta_{n,m,\text{ZOA}},\phi_{n,m,\text{AOA}})
\begin{bmatrix}e^{j\Phi^{\theta\theta}_{n,m}} & \sqrt{\kappa_{n,m}^{-1}}e^{j\Phi^{\theta\phi}_{n,m}}\\ \sqrt{\kappa_{n,m}^{-1}}e^{j\Phi^{\phi\theta}_{n,m}} & e^{j\Phi^{\phi\phi}_{n,m}}\end{bmatrix}
\begin{bmatrix}F_{tx,s,\theta}\\F_{tx,s,\phi}\end{bmatrix}\!(\theta_{n,m,\text{ZOD}},\phi_{n,m,\text{AOD}})
\, e^{j2\pi\frac{\hat r_{rx,n,m}^T\mathbf d_{rx,u}}{\lambda_0}} e^{j2\pi\frac{\hat r_{tx,n,m}^T\mathbf d_{tx,s}}{\lambda_0}} e^{j2\pi\frac{\hat r_{rx,n,m}^T\bar{\mathbf v}}{\lambda_0}t} \tag{F-14}$$
com Doppler (eq. 7.5-25) $\nu_{n,m} = \hat r_{rx,n,m}^T\bar{\mathbf v}/\lambda_0$, $\bar{\mathbf v} = v[\sin\theta_v\cos\phi_v, \sin\theta_v\sin\phi_v, \cos\theta_v]^T$
(movimento horizontal: θ_v = 90°). Sem polarização: a matriz 2×2 é substituída pelo escalar $e^{j\Phi_{n,m}}$, e usa-se apenas F_θ.

Para os 2 clusters mais fortes (n = 1, 2): 3 subclusters com atrasos (eq. 7.5-26)
$\tau_{n,1} = \tau_n$, $\tau_{n,2} = \tau_n + 1.28c_\text{DS}$, $\tau_{n,3} = \tau_n + 2.56c_\text{DS}$, e
$H_{u,s,n,m}$ = termo do somatório de (F-14) para o raio m (eq. 7.5-28). Resposta ao impulso (eq. 7.5-27):
$$H^\text{NLOS}_{u,s}(\tau,t) = \sum_{n=1}^{2}\sum_{i=1}^{3}\sum_{m\in R_i}H_{u,s,n,m}(t)\,\delta(\tau-\tau_{n,i}) + \sum_{n=3}^{N}H_{u,s,n}(t)\,\delta(\tau-\tau_n) \tag{F-15}$$
"Mais fortes" = maiores P_n (F-5). Atrasos em LOS: usa-se τ_n^LOS (F-3).

LOS (eq. 7.5-29/30):
$$H^\text{LOS}_{u,s,1}(t) = \begin{bmatrix}F_{rx,u,\theta}\\F_{rx,u,\phi}\end{bmatrix}^T\!\!(\theta_\text{LOS,ZOA},\phi_\text{LOS,AOA})\begin{bmatrix}1&0\\0&-1\end{bmatrix}\begin{bmatrix}F_{tx,s,\theta}\\F_{tx,s,\phi}\end{bmatrix}\!(\theta_\text{LOS,ZOD},\phi_\text{LOS,AOD})\,e^{-j2\pi\frac{d_\text{3D}}{\lambda_0}}e^{j2\pi\frac{\hat r_{rx,\text{LOS}}^T\mathbf d_{rx,u}}{\lambda_0}}e^{j2\pi\frac{\hat r_{tx,\text{LOS}}^T\mathbf d_{tx,s}}{\lambda_0}}e^{j2\pi\frac{\hat r_{rx,\text{LOS}}^T\bar{\mathbf v}}{\lambda_0}t} \tag{F-16}$$
$$H^\text{LOS}_{u,s}(\tau,t) = \sqrt{\frac{1}{K_R+1}}H^\text{NLOS}_{u,s}(\tau,t) + \sqrt{\frac{K_R}{K_R+1}}H^\text{LOS}_{u,s,1}(t)\,\delta(\tau-\tau_1) \tag{F-17}$$

Resposta em frequência no RB b (frequência relativa f_b):
$$H_{u,s}(f_b,t) = \sum_{\text{caminhos } p} h_p(t)\,e^{-j2\pi f_b\tau_p} \tag{F-18}$$
(com `subcarriers_per_rb_eval > 1`, o ganho do RB é a média de |H|² nas subportadoras avaliadas).

**Passo 12** — aplicação da perda de percurso, do SF (e da O2I), feita pelo motor: $\sqrt{10^{-(PL+L_{O2I}-SF)/10}}\,H$.

Atualização temporal (§5.1): com parâmetros fixos no segmento, apenas o termo Doppler de (F-14) evolui com t
(válido para Doppler invariante no tempo; §7.6.6 eq. 7.6-31 generaliza com $\int \hat r(\tilde t)^T\bar v(\tilde t)d\tilde t$).
Quando a mobilidade sinaliza `moved_since_ls ≥ 1 m` com `spatial_consistency=True`, aplicar o procedimento A
(§7.6.3.2, eq. 7.6-9/10: atualização de atrasos e ângulos de cluster) — fase 2 do projeto; até lá, inicia-se um novo segmento
(novo sorteio) a cada `segment_length` metros.

Vetorização recomendada: arrays [L, N, M] para ângulos/fases (L = enlaces ativos), diagramas avaliados em lote
e contração `einsum('lnm,lnmr,lnmt,lnmb->lrtb')` por blocos de L. Pré-calcular os termos espaciais (independentes de t)
uma vez por segmento; a cada slot, multiplicar apenas $e^{j2\pi\nu_{n,m}t}$.

## 6. Modos simplificados

### 6.1 CDL (`cdl`, §7.7.1)
Parâmetros tabelados (Tab. 7.7.1-1 a 7.7.1-5): CDL-A (23 clusters), CDL-B (23), CDL-C (24) NLOS; CDL-D (13 + LOS
especular) e CDL-E (14 + LOS) LOS. **Os atrasos normalizados e as potências coincidem com os de TDL-A..E** (§6.2), com uma
divergência na própria norma: atraso do cluster 14 do CDL-E = 20.6419 vs. tap 14 do TDL-E = 20.6519 (usar o valor de
cada tabela). Os ângulos de cluster (AOD, AOA, ZOD, ZOA por cluster) devem ser transcritos da TR 38.901 v17.0.0
Tab. 7.7.1-1..5 (documento público e gratuito) para `channel/fading/data/cdl.py`, com teste de checksum (soma dos
ângulos por coluna registrada no teste após a transcrição e conferida por um segundo revisor).
Parâmetros por cluster:

| Modelo | c_ASD [°] | c_ASA [°] | c_ZSD [°] | c_ZSA [°] | XPR [dB] |
|---|---|---|---|---|---|
| CDL-A | 5 | 11 | 3 | 3 | 10 |
| CDL-B | 10 | 22 | 3 | 7 | 8 |
| CDL-C | 2 | 15 | 3 | 7 | 7 |
| CDL-D | 5 | 8 | 3 | 3 | 11 |
| CDL-E | 5 | 11 | 3 | 7 | 8 |

Procedimento (§7.7.1): (1) ângulos de raio $\phi_{n,m} = \phi_n + c_{ASA}\alpha_m$ (eq. 7.7-0a) etc.; (2) acoplamento
aleatório como no passo 8; (3) XPR fixo $\kappa = 10^{X/10}$ (eq. 7.7-0b); (4) passos 10–11 do §5, tratando **todos os
clusters como "fracos"** (sem subclusters). Mudança de escala dos atrasos (eq. 7.7-1): $\tau_{n,\text{scaled}} = \tau_{n,\text{model}}\cdot DS_\text{desired}$.
Mudança de escala angular (eq. 7.7-5, §7.7.5.1): $\phi_\text{scaled} = \frac{AS_\text{desired}}{AS_\text{model}}(\phi_\text{model} - \mu_{\phi,\text{model}}) + \mu_{\phi,\text{desired}}$
com AS e média pelo Anexo A (eq. A-1, A-2).

### 6.2 TDL (`tdl`, §7.7.2) — padrão

Tabelas (atraso normalizado, potência [dB]); todos os taps são Rayleigh, exceto o LOS:

TDL-A (23 taps): (0.0000, −13.4), (0.3819, 0), (0.4025, −2.2), (0.5868, −4), (0.4610, −6), (0.5375, −8.2),
(0.6708, −9.9), (0.5750, −10.5), (0.7618, −7.5), (1.5375, −15.9), (1.8978, −6.6), (2.2242, −16.7), (2.1718, −12.4),
(2.4942, −15.2), (2.5119, −10.8), (3.0582, −11.3), (4.0810, −12.7), (4.4579, −16.2), (4.5695, −18.3),
(4.7966, −18.9), (5.0066, −16.6), (5.3043, −19.9), (9.6586, −29.7).

TDL-B (23 taps): (0.0000, 0), (0.1072, −2.2), (0.2155, −4), (0.2095, −3.2), (0.2870, −9.8), (0.2986, −1.2),
(0.3752, −3.4), (0.5055, −5.2), (0.3681, −7.6), (0.3697, −3), (0.5700, −8.9), (0.5283, −9), (1.1021, −4.8),
(1.2756, −5.7), (1.5474, −7.5), (1.7842, −1.9), (2.0169, −7.6), (2.8294, −12.2), (3.0219, −9.8), (3.6187, −11.4),
(4.1067, −14.9), (4.2790, −9.2), (4.7834, −11.3).

TDL-C (24 taps): (0, −4.4), (0.2099, −1.2), (0.2219, −3.5), (0.2329, −5.2), (0.2176, −2.5), (0.6366, 0),
(0.6448, −2.2), (0.6560, −3.9), (0.6584, −7.4), (0.7935, −7.1), (0.8213, −10.7), (0.9336, −11.1), (1.2285, −5.1),
(1.3083, −6.8), (2.1704, −8.7), (2.7105, −13.2), (4.2589, −13.9), (4.6003, −13.9), (5.4902, −15.8), (5.6077, −17.1),
(6.3065, −16), (6.6374, −15.7), (7.0427, −21.6), (8.6523, −22.8).

TDL-D (13 taps; tap 1 = LOS + Rayleigh no mesmo atraso): tap 1: LOS (0, −0.2) e Rayleigh (0, −13.5); (0.035, −18.8),
(0.612, −21), (1.363, −22.8), (1.405, −17.9), (1.804, −20.1), (2.596, −21.9), (1.775, −22.9), (4.042, −27.8),
(7.937, −23.6), (9.424, −24.8), (9.708, −30.0), (12.525, −27.7). Nota da norma: K do tap 1 = 13.3 dB.

TDL-E (14 taps): tap 1: LOS (0, −0.03) e Rayleigh (0, −22.03); (0.5133, −15.8), (0.5440, −18.1), (0.5630, −19.8),
(0.5440, −22.9), (0.7112, −22.4), (1.9092, −18.6), (1.9293, −20.8), (1.9589, −22.6), (2.6426, −22.3),
(3.7136, −25.6), (5.4524, −20.2), (12.0034, −29.8), (20.6519, −29.2). K do tap 1 = 22 dB.

Mudança de escala: $\tau_l = \tau_{l,\text{model}}\,DS$ (eq. 7.7-1), DS = LSP do enlace (`ds_source=lsp`, de §5 passo 4 ou
mediana 10^{µlgDS}) ou `ds_desired` (Tab. 7.7.3-1: 10, 30, 100, 300, 1000 ns).

K-factor (§7.7.6, eq. 7.7.6-1/2): $K_\text{model} = P_{1,\text{LOS}} - 10\log_{10}\sum_{n} 10^{P_{n,\text{model}}/10}$ (soma
sobre os taps Rayleigh); $P_{n,\text{scaled}} = P_{n,\text{model}} - K_\text{desired} + K_\text{model}$; em seguida, recalcula-se o DS
rms e dividem-se os atrasos por ele (DS normalizado = 1). Valores: K_model(TDL-D) = 8.985 dB; K_model(TDL-E) = 9.271 dB.

Normalização de potência: as tabelas **não** somam 0 dB (TDL-A: +5.40 dB; B: +8.51; C: +7.69; D: +0.32; E: +0.46);
normaliza-se $\sum_l \bar P_l = 1$ (linear) antes do uso.

Geração temporal de cada tap Rayleigh (espectro de Jakes, §7.7.2): soma de senoides de Zheng & Xiao (2003), independente
por tap:
(componentes I/Q independentes; normalização escolhida para E|a_l|² = P̄_l)
$$a_l(t) = \sqrt{\frac{\bar P_l}{N_s}}\sum_{k=1}^{N_s}\Big[\cos(2\pi f_D t\cos\alpha_k + \varphi_k) + j\cos(2\pi f_D t\sin\alpha_k + \psi_k)\Big],\quad \alpha_k = \frac{2\pi k - \pi + \vartheta}{4N_s} \tag{F-19}$$
com ϑ, φ_k, ψ_k ~ U[−π, π) i.i.d. por tap e por enlace; f_D = v/λ0. Propriedades: E|a_l|² = P̄_l; autocorrelação →
P̄_l J0(2π f_D τ) quando N_s → ∞ (ensemble).
Tap LOS (TDL-D/E): $a_\text{LOS}(t) = \sqrt{\bar P_\text{LOS}}\,e^{j(2\pi f_S t + \varphi_0)}$, f_S = 0.7 f_D (§7.7.2).
Resposta por RB: $H_b(t) = \sum_l a_l(t)e^{-j2\pi f_b\tau_l}$; saída `gain[c,u,b] = |H_b(t)|²`.
MIMO (§7.7.5.2): (i) i.i.d. por par de antenas (correlação zero), ou (ii) Kronecker $\mathbf H_l = \mathbf R_{rx}^{1/2}\mathbf G_l\mathbf R_{tx}^{1/2}$
com matrizes de correlação exponenciais de parâmetro α (BS), β (UE) ∈ {0, 0.7, 0.9, 0.99} (método TS 36.101/104
Anexo B). Forma conferida (TS 36.101 V17.8.0 Anexo B.2.3 e B.2.3A): copolar $[\mathbf R]_{ij} = \alpha^{((i-j)/(N-1))^2}$
(**não** $\alpha^{|i-j|}$); polarização dupla $\mathbf R_\text{spat} = \mathbf P(\mathbf R_\text{BS}\otimes\boldsymbol\Gamma\otimes\mathbf R_\text{UE})\mathbf P^T$,
$\boldsymbol\Gamma = \begin{bmatrix}1&0&-\gamma&0\\0&1&0&\gamma\\-\gamma&0&1&0\\0&\gamma&0&1\end{bmatrix}$, P = permutação de
B.2.3A.1. Valores de referência (Tab. B.2.3A.3-1): média A α = 0,3, β = 0,6, γ = 0,2; alta α = 0,9, β = 0,9, γ = 0,3.
A TR 38.901 §7.7.5.2 sugere α, β ∈ {0, 0.7, 0.9, 0.99}. O modelo $\rho^{|i-j|}$ (Loyka) pode ser mantido como opção,
mas não deve ser chamado de "método TS 36.101".

### 6.3 Flat Rayleigh/Rice
Um único tap (DS = 0): $g = |a(t)|^2$ com (F-19); Rice com K: $a = \sqrt{K/(K+1)}e^{j(2\pi f_S t+\varphi_0)} + \sqrt{1/(K+1)}\,a_\text{Ray}(t)$.

### 6.4 Desvanecimento em blocos (`block`)
Ganho constante em blocos de `block_time` × `block_rbs`, independente entre blocos:
$g \sim \text{Exp}(1)$ (Rayleigh) ou Rice-K (|·|² de uma gaussiana complexa não centrada, média 1).
Valores padrão (`auto`): tempo de coerência $T_c = 0.423/f_D$ (Rappaport 2002, eq. 5.40.c); banda de coerência
$B_c \approx 1/(5\,DS)$ (correlação 0.5; Rappaport 2002, eq. 5.39); `block_rbs = max(1, round(B_c / (12·SCS)))`,
`block_time = max(slot, T_c)`. Ex.: 3 km/h @ 3.5 GHz → f_D = 9.72 Hz → T_c = 43.5 ms; DS = 100 ns → B_c = 2 MHz →
SCS 30 kHz (RB = 360 kHz): 6 RBs.

## 7. Requisitos e casos de teste

| # | Teste | Esperado |
|---|---|---|
| T1 | normalização TDL | após normalização, Σ P̄_l = 1 (1e-12); DS rms das tabelas normalizadas: A 1.0001, B 1.0000, C 1.0000, D 0.9937, E 1.0002 (tol 1e-3) |
| T2 | K-factor TDL | K_model(D) = 8.985 dB, K_model(E) = 9.271 dB (±0.005); tap1 LOS vs Rayleigh = 13.3 / 22.0 dB; reescalar D para K = 9 dB → potência do tap Rayleigh 1 = −13.515 dB e DS antes de renormalizar = 0.9922 |
| T3 | potência média (todos os modos) | E[\|H\|²] (média sobre RBs, enlaces e 200 realizações, antenas isotrópicas verticais, sem perda de percurso) = 1 ± 0.03 (stochastic: ligeiramente < 1 se poda ≥ −25 dB; com `renormalize_after_pruning` = 1 ± 0.01) |
| T4 | distribuição de \|H_b\|² (TDL NLOS) | teste KS em relação a Exp(1): p > 0.01 (10⁴ amostras independentes) |
| T5 | correlação temporal (Jakes) | flat Rayleigh, f_D = 10 Hz, N_s = 32, média sobre 2000 realizações: ρ(1 ms) = 0.9990, ρ(10 ms) = 0.9037, ρ(24 ms) = 0.5074 (= J0(2π f_D τ)); tolerância ±0.03; f_D = 100 Hz, τ = 1 ms → 0.9037 |
| T6 | correlação em frequência (TDL, DS = 100 ns) | ρ(Δf) = \|Σ P̄_l e^{−j2πΔf τ_l}\| ; teste empírico vs. analítico ±0.03 em Δf ∈ {0.36, 1, 2, 5} MHz |
| T7 | CDF de DS (stochastic, UMa NLOS 6 GHz, 2000 enlaces) | DS rms realizado (F-15 com potências P_n/M por raio, atrasos de subcluster) — mediana = 10^{µlgDS} = 363.9 ns ± 10 %; mediana de log10(DS_realizado/DS_LSP) ∈ [−0.05, 0.05] |
| T8 | CDF de AS (Anexo A, eq. A-1) | ASA/ASD/ZSA/ZSD realizados vs. LSP (elemento isotrópico, 1500 enlaces): mediana da razão ∈ [0.8, 1.2] em UMa NLOS (ZSD: [0.8, 1.25]); UMi NLOS: ASA/ASD/ZSD ∈ [0.8, 1.25], **ZSA ∈ [1.2, 1.5]**; UMa LOS: ASD/ZSA/ZSD ∈ [0.8, 1.2], **ASA ∈ [0.4, 0.6]** (ver nota T8 abaixo) |
| T9 | mudança de escala LOS dos atrasos | K = 9 dB → C_τ = 0.40939; C_φ fator LOS = 0.7624 (×1.146 = 0.87371 para N = 12); C_θ fator LOS = 1.1358 (×1.104 = 1.25392) |
| T10 | cluster LOS na direção LOS | em LOS, φ_{1,AOA} = φ_LOS,AOA e θ_{1,ZOA} = θ_LOS,ZOA exatamente (antes dos offsets de raio) |
| T11 | ZOA em [0°, 180°] | todos os θ_{n,m} ∈ [0, 180°] após (7.5-18) |
| T12 | co-sítio | parâmetros dos passos 1–9 idênticos para os 3 setores de um sítio |
| T13 | Doppler | componente LOS com v = 30 km/h, fc = 3.5 GHz, movimento radial afastando-se da BS: fase avança −2π·97.22·t (sinal conforme r̂_rx·v) — checar pela FFT do H(t): pico em −97.22 Hz ± 1 Hz |
| T14 | reciprocidade de forma | H[c,u,:,:,b] para R = T = 1 isotrópico em NLOS tem fase uniforme (teste de Rayleigh, p > 0.01) |
| T15 | desvanecimento em blocos | correlação entre RBs do mesmo bloco = 1; entre blocos \|ρ\| < 0.02; média 1 ± 0.01 |
| T16 | poda (pruning) | nenhum cluster mantido com P_n < −25 dB do máximo |
| T17 | reprodutibilidade | mesma semente → H idêntico bit a bit (complex64) |

**Nota T8 (limites medidos, `tests/test_fading_cdl_stochastic.py::test_realized_angular_spreads_t8`).**
Medianas medidas da razão realizado/LSP (Anexo A, eq. A-1, com C_φ/C_θ de Tab. 7.5-2/7.5-4):

| Cenário | ASA | ASD | ZSA | ZSD |
|---|---|---|---|---|
| UMa NLOS | 1.08 | 1.04 | 1.07 | 1.14 |
| UMi NLOS | 1.17 | 1.17 | **1.36** | 1.09 |
| UMa LOS | **0.51** | 0.94 | 1.00 | 0.99 |
| UMi LOS (informativo) | 0.65 | 0.87 | 1.06 | 0.95 |

Os dois desvios em relação ao intervalo original [0.8, 1.2] são propriedades do próprio modelo do §7.5, e não erros
de implementação:
* **UMi NLOS, ZSA ≈ 1.36×:** o espalhamento intra-cluster c_ZSA = 7° (Tab. 7.5-6) é da mesma ordem de grandeza do
  ZSA sorteado pelo LSP (mediana 10^µlgZSA ≈ 8° em UMi NLOS); os 20 raios de cada cluster com deslocamentos
  ±c_ZSA·α_m (Tab. 7.5-3) somam-se ao espalhamento entre clusters, e o ZSA realizado fica sistematicamente
  acima do alvo. Em UMa (c_ZSA = 7°, ZSA ≈ 18°) o efeito é pequeno (1.07).
* **LOS, ASA ≈ 0.5× (UMa) / 0.65× (UMi):** com K ≈ 9 dB o raio LOS concentra ≈ 89 % da potência; o AS
  circular (eq. A-1) é dominado por ele, e um ASA-alvo de ~60° é inalcançável mesmo com o fator de escala
  C_φ(K) da eq. 7.5-10 (que corrige apenas a dispersão dos clusters NLOS). ASD/ZSA/ZSD têm alvos menores e
  ficam em [0.8, 1.2].

## 8. Referências
1. 3GPP TR 38.901 v17.0.0 (ETSI TR 138 901 V17.0.0, 2022-04): §7.1; §7.5 passos 1–12, eq. 7.5-1 a 7.5-30,
   Tab. 7.5-1 a 7.5-11; §7.6.2.2; §7.6.3 (Tab. 7.6.3.1-2, eq. 7.6-9/10); §7.6.6 (eq. 7.6-31); §7.7.1 (Tab. 7.7.1-1..5,
   eq. 7.7-0a/b); §7.7.2 (Tab. 7.7.2-1..5); §7.7.3 (eq. 7.7-1, Tab. 7.7.3-1/2); §7.7.5 (eq. 7.7-5); §7.7.6
   (eq. 7.7.6-1/2); Anexo A (eq. A-1, A-2).
2. IST-WINNER II D1.1.2 v1.2 (2008), §3.3.1.
3. W. C. Jakes, *Microwave Mobile Communications*, Wiley, 1974.
4. Y. R. Zheng, C. Xiao, "Simulation models with correct statistical properties for Rayleigh fading channels",
   *IEEE Trans. Commun.*, 51(6), 2003.
5. T. S. Rappaport, *Wireless Communications: Principles and Practice*, 2ª ed., Prentice Hall, 2002, §5.4.
6. 3GPP TS 36.101 V17.8.0 (ETSI TS 136 101 V17.8.0, 2023-01), Anexo B.2.3 e B.2.3A (matrizes de correlação MIMO,
   inclusive polarização cruzada) — conferido.
