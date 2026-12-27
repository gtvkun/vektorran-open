# Especificação — `shadowing` (sombreamento log-normal com correlação espacial) e gerador de LSPs

Status: especificação para implementação (clean-room). Fontes: 3GPP TR 38.901 v17.0.0 §7.4.1 (Tab. 7.4.1-1),
§7.4.4 (eq. 7.4-5), §7.5 passo 4, Tab. 7.5-6 (correlação espacial e cruzada dos LSPs), §7.6.3 (consistência espacial,
Tab. 7.6.3.1-2); literatura de geração de campos gaussianos (Dietrich & Newsam 1997; Wood & Chan 1994).

## 1. Propósito

1. Gerar o sombreamento SF [dB] por enlace (sítio, UE), gaussiano de média zero, com desvio-padrão σ_SF por cenário/estado,
   com autocorrelação espacial exponencial (eq. 7.4-5) e independência entre sítios.
2. Fornecer o **gerador comum de campos gaussianos espacialmente correlacionados** (`CorrelatedFieldBank`), usado também
   pelos: LSPs do modelo estocástico (`fading.md` §5 passo 4), estado LOS e variáveis O2I espacialmente consistentes
   (§7.6.3.3), e variáveis de cluster/raio (§7.6.3.1).
3. Manter a consistência temporal sob mobilidade: o SF de um UE que se move é lido do mesmo campo.

## 2. Interface

`kind = "shadowing"`. Assinatura (ARCHITECTURE.md):
```
sample(positions, los, rng) -> sf_db[C,U]
```
Detalhamento:
```
reset(dep: DeploymentResult, scenario, rng) -> None          # cria campos (lazy) por (sítio, estado, andar)
sample(positions[U,3], los[C,U], rng, *, indoor[U], floor[U], cell_site[C]) -> sf_db[C,U]
sigma_db(los[C,U], indoor[U], d2d[C,U]) -> sigma[C,U]
```
- `sf_db` positivo = mais potência recebida (Tab. 7.5-6 nota 2). O motor aplica `PL_total = PL + O2I − SF`.
- Enlaces de setores colocalizados recebem o **mesmo** SF (§7.5 passo 4).
- `rng`: fluxo `shadowing` (SeedSequence), consumido apenas em `reset` (os campos são gerados uma vez por realização;
  `sample` é determinístico, dada a posição).

Classes: `none` (SF = 0), `iid` (sem correlação espacial), `spatial` (padrão; campo por imersão circulante (circulant embedding)),
`cholesky` (exato nas posições, U pequeno), `lsp_coupled` (SF extraído do vetor de LSPs gerado com correlação cruzada —
obrigatório quando `fading=stochastic_38901`, para que SF e DS/AS tenham a correlação da Tab. 7.5-6).

Utilitário público em `channel/shadowing/fields.py`:
```
class CorrelatedFieldBank:
    def __init__(self, area_bbox, rng, method="circulant", resolution_factor=10)
    def normal(key: tuple, dcor: float, xy[N,2]) -> z[N]     # N(0,1), autocorr exp(-d/dcor); key identifica o campo
    def uniform(key, dcor, xy) -> u[N]                        # = Φ(normal(...)), U(0,1) marginal
```
`key` = (finalidade, sítio, estado, andar, índice) — campos com chaves diferentes são independentes; mesma chave → mesmo
campo (cache). Os campos são criados sob demanda e derivam a semente de `hash(key)` via `SeedSequence.spawn` determinístico
(independente da ordem de chamada).

## 3. Parâmetros

### 3.1 Desvio-padrão σ_SF [dB] (Tab. 7.4.1-1; O2I: Tab. 7.5-6)

| Cenário | LOS | NLOS | O2I (Tab. 7.5-6) | Opcional NLOS |
|---|---|---|---|---|
| UMa | 4 | 6 | 7 | 7.8 |
| UMi-Street Canyon | 4 | 7.82 | 7 | 8.2 |
| RMa | 4 (d2D ≤ d_BP), 6 (d2D > d_BP) | 8 | 8 | — |
| InH-Office | 3 | 8.03 | — | 8.29 |
| TR 36.873 O2I (< 6 GHz, Tab. 7.4.3-3) | — | — | 7 | — |

Para UE O2I: usar o σ da coluna O2I (o estado LOS/NLOS do trecho externo afeta a perda de percurso, não o σ) — decisão alinhada
à Tab. 7.5-6, onde O2I é uma coluna própria de LSPs. A perda σ_P de penetração (`pathloss_los.md` §4.9) é separada.

### 3.2 Distâncias de correlação [m] dos LSPs (Tab. 7.5-6, "Correlation distance in the horizontal plane")

| Cenário / estado | DS | ASD | ASA | SF | K | ZSA | ZSD |
|---|---|---|---|---|---|---|---|
| UMi LOS | 7 | 8 | 8 | 10 | 15 | 12 | 12 |
| UMi NLOS | 10 | 10 | 9 | 13 | — | 10 | 10 |
| UMi O2I | 10 | 11 | 17 | 7 | — | 25 | 25 |
| UMa LOS | 30 | 18 | 15 | 37 | 12 | 15 | 15 |
| UMa NLOS | 40 | 50 | 50 | 50 | — | 50 | 50 |
| UMa O2I | 10 | 11 | 17 | 7 | — | 25 | 25 |
| RMa LOS | 50 | 25 | 35 | 37 | 40 | 15 | 15 |
| RMa NLOS | 36 | 30 | 40 | 120 | — | 50 | 50 |
| RMa O2I | 36 | 30 | 40 | 120 | — | 50 | 50 |
| InH LOS | 8 | 7 | 5 | 10 | 4 | 4 | 4 |
| InH NLOS | 5 | 3 | 3 | 6 | — | 4 | 4 |

### 3.3 Distâncias de correlação para consistência espacial [m] (Tab. 7.6.3.1-2)

| Variável | RMa LOS/NLOS/O2I | UMi LOS/NLOS/O2I | UMa LOS/NLOS/O2I | Indoor |
|---|---|---|---|---|
| Variáveis aleatórias de cluster e raio | 50 / 60 / 15 | 12 / 15 / 15 | 40 / 50 / 15 | 10 |
| Estado LOS/NLOS | 60 | 50 | 50 | 10 |
| Estado indoor/outdoor | 50 | 50 | 50 | N/A |

§7.6.3.3: d2D-in espacialmente consistente = mínimo de duas uniformes U(0,25) consistentes com d_cor = 25 m;
σ_P (desvio da penetração) consistente com d_cor = 10 m; tipo de prédio (low/high loss) com uma uniforme consistente de
d_cor = 50 m, comparada a P1 (probabilidade de low-loss).

### 3.4 Parâmetros do componente

| Parâmetro | Valor padrão | Faixa | Unidade | Nota |
|---|---|---|---|---|
| `method` | `circulant` | `circulant`, `cholesky`, `sos`, `iid` | — | §4 |
| `resolution_factor` | 10 | 4–50 | — | Δ = d_cor / resolution_factor |
| `max_grid_points` | 4·10⁶ | — | pontos | acima disso aumenta Δ e emite aviso |
| `padding_factor` | ≥ 3·d_cor de margem | — | m | evita correlação circular espúria |
| `inter_site_corr` | 0.0 | 0–1 | — | TR 38.901 §7.5 passo 4: enlaces de sítios diferentes descorrelacionados; 0,5 entre células é o valor da 3GPP TR 36.814 V9.0.0 Tab. A.2.1.1.2-3 (**corrigido**: não vem da ITU-R M.2135-1) |
| `per_floor_independent` | true | bool | — | Tab. 7.5-6 nota 3 |
| `float_dtype` | float32 (campos) | — | — | memória |

## 4. Método de geração — escolha e justificativa

**Escolhido (padrão): imersão circulante (circulant embedding, via FFT) em grade regular + interpolação bilinear normalizada.**

Justificativa:
- *Exato* na grade para a covariância exponencial $R(\Delta x)=e^{-\Delta x/d_\text{cor}}$ (eq. 7.4-5), pois a
  covariância exponencial isotrópica é positiva definida em R², e a imersão no toro com margem ≥ ~3 d_cor produz
  autovalores negativos desprezíveis (verificado: razão λ_min/λ_max ≈ −7·10⁻⁵ para grade 400×400, Δ = d_cor/10; são
  zerados).
- Custo O(G log G) por campo (G pontos de grade), independente do número de UEs; consultas O(1) por posição — adequado
  à mobilidade (o UE lê o mesmo campo ao se mover; consistência temporal automática).
- Duas realizações independentes por FFT (partes real e imaginária).
- Alternativas rejeitadas como padrão: *filtragem 2D de ruído branco* (a convolução do ruído com um núcleo exponencial **não**
  produz covariância exponencial — produz a autoconvolução do núcleo; exigiria núcleo = raiz espectral, que é
  exatamente a imersão circulante); *soma de senoides* (aproxima a covariância apenas assintoticamente no número de
  senoides e apresenta artefatos de periodicidade; mantida como opção `sos` para áreas enormes/contínuas);
  *Cholesky* (exato, mas O(U³) e não suporta mobilidade sem recálculo; opção `cholesky` para U ≤ 3000 e validação).

### 4.1 Imersão circulante (Dietrich & Newsam 1997; Wood & Chan 1994)

Para um campo com d_cor e caixa delimitadora [x0, x1]×[y0, y1] (área da realização + margem de mobilidade):
1. Δ = d_cor / `resolution_factor`; n_x = ⌈(x1−x0)/Δ⌉+1, n_y idem.
2. Toro de dimensões P_x ≥ 2 n_x, P_y ≥ 2 n_y (próxima potência com fatores pequenos; e P·Δ ≥ (n+3·d_cor/Δ)·Δ).
3. Primeira linha do bloco circulante (distâncias toroidais):
   $$c[i,j] = \exp\!\left(-\frac{\Delta\sqrt{\min(i,P_x-i)^2 + \min(j,P_y-j)^2}}{d_\text{cor}}\right) \tag{S-1}$$
4. Autovalores: $\Lambda = \mathrm{Re}\,\mathrm{FFT2}(c)$; $\Lambda \leftarrow \max(\Lambda, 0)$.
5. $Z = \xi_1 + j\xi_2$, ξ ~ N(0,1) i.i.d. [P_x, P_y]; $F = \mathrm{FFT2}\big(\sqrt{\Lambda/(P_xP_y)}\odot Z\big)$.
6. Campos independentes: $f_1 = \mathrm{Re}\,F[0{:}n_x, 0{:}n_y]$, $f_2 = \mathrm{Im}\,F[0{:}n_x, 0{:}n_y]$, ambos com
   $\mathrm{Cov}(f[p], f[q]) = c(p-q)$, variância 1.

### 4.2 Interpolação bilinear normalizada (preserva variância unitária)

Para um ponto x com os 4 vizinhos de grade q_1..q_4 e pesos bilineares w (Σw = 1):
$$z(\mathbf x) = \frac{\sum_i w_i f(q_i)}{\sqrt{\mathbf w^T \mathbf R\, \mathbf w}},\qquad R_{ik} = e^{-\|q_i-q_k\|/d_\text{cor}} \tag{S-2}$$
O denominador (exato, 4×4 com apenas 3 distâncias distintas: 0, Δ, √2Δ) corrige a perda de variância da interpolação
(no centro da célula com Δ = d_cor/10: wᵀRw = 0.919, i.e. −8 % sem correção).

### 4.3 Cholesky (exato nas posições)
$\mathbf R_{uv} = e^{-\|\mathbf x_u - \mathbf x_v\|_{xy}/d_\text{cor}}$, $\mathbf R = \mathbf L\mathbf L^T$ (jitter 1e-10·I),
$\mathbf z = \mathbf L\boldsymbol\xi$. Usado nos testes como referência.

### 4.4 Soma de senoides (opção `sos`)
$z(\mathbf x) = \sqrt{2/N_s}\sum_{k=1}^{N_s}\cos(\mathbf k_k\cdot\mathbf x + \phi_k)$, φ_k ~ U(0,2π), vetores de onda
$\mathbf k_k$ com direção uniforme e módulo amostrado da densidade espectral radial da covariância exponencial 2D,
$S(k) \propto d_\text{cor}^2 / (1 + (k d_\text{cor})^2)^{3/2}$ — densidade radial $p(k) = k\,S(k)\,2\pi$ normalizada,
amostrada por inversão: $k = \frac{1}{d_\text{cor}}\sqrt{(1-u)^{-2} - 1}$, u ~ U(0,1). N_s ≥ 500. (Derivação: transformada
de Fourier 2D de $e^{-r/d}$ ∝ $d^2/(1+k^2d^2)^{3/2}$; CDF radial $1 - (1+k^2d^2)^{-1/2}$ — derivação conferida analiticamente: $\int_0^\infty e^{-r/d}J_0(kr)\,r\,dr = d^2/(1+k^2d^2)^{3/2}$; o teste T6 verifica
numericamente.)

## 5. Algoritmo

### 5.1 Sombreamento isolado (`method=circulant`, sem desvanecimento estocástico)
1. `reset`: para cada sítio s, estado e ∈ {LOS, NLOS, O2I}, andar f (se `per_floor_independent`), registrar chave
   `("SF", s, e, f)` com d_cor = Tab. 7.5-6 (coluna SF) e σ = §3.1. Campos criados sob demanda.
2. `sample`: para cada (sítio, UE): estado e = O2I se o UE for interno; caso contrário, LOS/NLOS do enlace (o estado do sítio — compartilhado
   pelos setores); `sf = σ(e) · z_{(SF,s,e,f)}(x_u)`. Replicado para as células do sítio.
3. Correlação entre sítios (opcional, `inter_site_corr = ρ`): $z_s = \sqrt{\rho}\,z_\text{common} + \sqrt{1-\rho}\,z_{s}^\text{own}$
   com um campo comum por estado.

### 5.2 Gerador de LSPs correlacionados (usado por `lsp_coupled` e por `fading`)
TR 38.901 §7.5 passo 4 (procedimento da cláusula 3.3.1 do WINNER II D1.1.2 [ref. 14 da TR]), vetor na ordem
$\mathbf s_M = [s_\text{SF}, s_K, s_\text{DS}, s_\text{ASD}, s_\text{ASA}, s_\text{ZSD}, s_\text{ZSA}]^T$ (K omitido em NLOS/O2I):
1. Para cada LSP k, campo normal independente $\xi_k(\mathbf x)$ com d_cor,k da Tab. 7.5-6 (chave `("LSP", k, s, e, f)`).
2. Matriz de correlação cruzada $\mathbf C_{M\times M}$ da Tab. 7.5-6 (`fading.md` §3.2); $\mathbf C = \mathbf L\mathbf L^T$
   (Cholesky; todas as matrizes da norma são PD — menor autovalor: UMi LOS 0.0105, NLOS 0.0382, O2I 0.0155; UMa LOS
   0.0026, NLOS 0.0162, O2I 0.0155; RMa LOS 0.2236, NLOS 0.1467, O2I 0.1653; InH LOS 0.0007, NLOS 0.103).
3. $\tilde{\mathbf s} = \mathbf L\,\boldsymbol\xi(\mathbf x_u)$ (N(0,1) correlacionados).
4. Transformação para o domínio do LSP:
   $$SF = \sigma_\text{SF}\,\tilde s_\text{SF}\ [\text{dB}],\quad K = \mu_K + \sigma_K\,\tilde s_K\ [\text{dB}],\quad
   X = 10^{\mu_{\lg X} + \sigma_{\lg X}\tilde s_X}\ (X\in\{DS[s], ASD, ASA, ZSD, ZSA\ [°]\}) \tag{S-3}$$
5. Limites (passo 4): ASA, ASD ≤ 104°; ZSA, ZSD ≤ 52°.
6. Iguais para setores colocalizados; descorrelacionados entre andares (Tab. 7.5-6 nota 3).

Nota: a mistura $\mathbf L\boldsymbol\xi$ de campos com d_cor diferentes faz com que a autocorrelação de cada LSP seja uma
combinação de exponenciais (aproximação aceita no procedimento WINNER/3GPP).

### 5.3 Consistência espacial (§7.6.3)
- Estado LOS (§7.6.3.3): `u = bank.uniform(("LOS", s, f), dcor_los, x_u)`; LOS se `u < Pr_LOS(d2D-out)`.
- Estado interno/externo (indoor): idem, com `indoor_ratio` (apenas se `deployment.spatially_consistent_indoor=True`).
- O2I: σ_P·`bank.normal(("O2I_P", s?), 10, x)` (por UE: usar chave sem sítio — a penetração é do UE), tipo de prédio
  `bank.uniform(("BLDG",), 50, x) < P1`, d2D-in = 25·min(u1, u2) com `u_i = bank.uniform(("DIN", i), 25, x)`.
- Variáveis de cluster/raio (atrasos, sombreamento por cluster, deslocamentos e sinais de ângulos — §7.6.3.1): uma chave por
  (sítio, estado, cluster n, variável), d_cor da Tab. 7.6.3.1-2; consumidas por `fading` quando
  `spatial_consistency=True`. Os sinais de ângulo e o acoplamento de raios ficam fixos durante a realização (§7.6.3.1).

## 6. Casos de teste

| # | Teste | Esperado |
|---|---|---|
| T1 | média e variância (circulant, d_cor=50, Δ=5, 20 campos 200×200) | média 0 ± 0.05; variância 1 ± 0.05 (medido no protótipo: 0.97 — viés de amostra finita por correlação; usar 50 campos ou subtrair o efeito esperado) |
| T2 | autocorrelação | ρ̂(10 m) = e^{−0.2} = 0.8187 ± 0.03; ρ̂(50 m) = e^{−1} = 0.3679 ± 0.03; ρ̂(100 m) = e^{−2} = 0.1353 ± 0.03 (d_cor=50) |
| T3 | SF UMa NLOS em pares de UEs a 10 m | ρ̂ = e^{−10/50} = 0.8187; UMa LOS a 10 m: e^{−10/37} = 0.7632; UMi LOS a 5 m: e^{−0.5} = 0.6065 (tol ± 0.03, 10⁴ pares) |
| T4 | desvio por cenário | std(SF) UMa NLOS = 6.00 ± 0.1 dB; UMi NLOS = 7.82 ± 0.12; InH LOS = 3.00 ± 0.05 (amostras em pontos distantes ≫ d_cor) |
| T5 | interpolação normalizada | para 10⁵ pontos aleatórios, var(z) = 1 ± 0.02 (sem normalização (S-2): ≈ 0.95); wᵀRw no centro da célula com Δ=d/10 = 0.9190 ± 1e-4 |
| T6 | circulant vs Cholesky | KS de duas amostras sobre ρ̂ empírico por bin de distância: diferenças < 0.03; método `sos` com N_s=1000: ρ̂(d_cor) = 0.368 ± 0.04 |
| T7 | independência entre sítios | ρ̂ entre SF de sítios distintos no mesmo UE: \|ρ\| < 0.02 (10⁴ UEs); com inter_site_corr=0.5 → 0.5 ± 0.03 |
| T8 | co-sítio | os 3 setores do sítio têm SF idêntico (bit a bit) |
| T9 | andares | UEs no mesmo (x,y) e andares diferentes: \|ρ\| < 0.03 |
| T10 | correlação cruzada LSP (UMa NLOS, pontos independentes) | ρ̂(DS, SF) = −0.4 ± 0.02; ρ̂(ASD, DS) = 0.4; ρ̂(ASA, SF) = 0 ± 0.02; ρ̂(ZSD, ASD) = 0.5 (em log10 dos LSPs) |
| T11 | medianas dos LSPs (UMa NLOS, fc = 3.5 → usa fc = 6, Tab. 7.5-6 nota 6) | mediana DS = 10^{−6.28 − 0.204·log10(6)} s = 10^{−6.43875} = 363.9 ns ± 2 %; mediana ASA = 10^{2.08 − 0.27·log10 6} = 10^{1.86990} = 74.1° ± 2 % (antes do clipping em 104°) |
| T12 | consistência temporal | UE que se desloca 0.1 m: \|ΔSF\| pequeno, E[ΔSF²] = 2σ²(1 − e^{−0.1/d_cor}) ± 10 % |
| T13 | LOS consistente (UMi, d_cor 50 m) | P(LOS) marginal = Pr_LOS(d) ± 0.01; dois UEs a 5 m: P(estados iguais) > 0.9 |
| T14 | reprodutibilidade/ordem | mesmas chaves e semente → mesmos campos, independentemente da ordem de criação |

## 7. Referências
1. 3GPP TR 38.901 v17.0.0: Tab. 7.4.1-1 (σ_SF); §7.4.4 eq. 7.4-5; §7.5 passo 4; Tab. 7.5-6 Parte 1 e 2 (correlações,
   notas 2, 3, 6, 7); §7.6.3.1 (Tab. 7.6.3.1-2); §7.6.3.3.
2. IST-WINNER II D1.1.2 v1.2, "WINNER II Channel Models", 2008, §3.3.1 (geração de LSPs correlacionados).
3. C. R. Dietrich, G. N. Newsam, "Fast and exact simulation of stationary Gaussian processes through circulant
   embedding of the covariance matrix", *SIAM J. Sci. Comput.*, 18(4), 1997.
4. A. T. A. Wood, G. Chan, "Simulation of stationary Gaussian processes in [0,1]^d", *J. Comput. Graph. Stat.*, 3(4), 1994.
5. M. Gudmundson, "Correlation model for shadow fading in mobile radio systems", *Electronics Letters*, 27(23), 1991.
6. 3GPP TR 36.814 V9.0.0 (2010-03), Tab. A.2.1.1.2-3 — correlação de sombreamento 0,5 entre células (corrigido; a
   ITU-R M.2135-1 não fixa esse valor).
