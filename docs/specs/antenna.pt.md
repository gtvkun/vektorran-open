# Especificação — `antenna` e `precoder` (diagramas de radiação, arranjos, polarização, codebook Type I, grade de feixes)

Status: especificação para implementação (clean-room). Fontes: 3GPP TR 38.901 v17.0.0 §7.1 (eq. 7.1-1 a 7.1-26),
§7.3 (Tab. 7.3-1, eq. 7.3-1 a 7.3-5), Tab. 7.8-1/7.8-2; 3GPP TS 38.214 v17 §5.2.2.2.1 (codebook Type I single-panel,
Tab. 5.2.2.2.1-1/-2/-3) — conferido com o TS 38.214 V17.5.0 (ETSI TS 138 214 V17.5.0, 2023-04); ver `docs/standards_check.md`.

## 1. Propósito

1. Diagrama de potência do elemento da BS (Tab. 7.3-1) e diagramas de campo polarizados (modelos 1 e 2, §7.3.2).
2. Arranjos em painéis (M_g, N_g, M, N, P) com espaçamentos, posições dos elementos e vetor de direcionamento (steering).
3. Orientação mecânica (bearing α, downtilt β, slant γ) e transformação LCS↔GCS (§7.1.3/7.1.4).
4. Inclinação elétrica (tilt) por pesos de coluna (eq. 7.3-1) e ganho de arranjo.
5. UE omnidirecional (isotrópico) com 1 ou 2 polarizações.
6. Codebook Type I single-panel (TS 38.214) para `precoder`/`csi`, e conformação de feixe analógica por grade de feixes (grid of beams, opcional).

## 2. Interface

`kind = "antenna"` (ARCHITECTURE.md: `gain_db(az, el) -> g` / resposta do arranjo):
```
class AntennaArray:
    n_elements: int                       # = Mg·Ng·M·N·P
    element_pos: ndarray[E,3]             # LCS, em comprimentos de onda (λ)
    element_slant: ndarray[E]             # ζ [graus] por elemento
    def element_gain_db(theta_lcs, phi_lcs) -> ndarray            # A'_dB (Tab. 7.3-1), broadcast
    def field_gcs(theta, phi, orientation) -> (F_theta[...,E], F_phi[...,E])   # campo em GCS (√linear)
    def steering(theta, phi, orientation) -> a[...,E]             # exp(j2π r̂·d/λ), complexo
    def gain_db(theta, phi, orientation, weights=None) -> g[...]  # ganho direcional (dBi) com pesos de porta/tilt
    ports: PortMapping                    # mapeamento elementos → portas (CSI-RS) com pesos
```
- Ângulos em graus, GCS (θ zênite ∈ [0,180], φ azimute ∈ (−180,180]); `orientation = (α, β, γ)` em graus por célula.
- `gain_db` é a função usada no cálculo de grande escala (acoplamento sem desvanecimento): $G(\theta,\phi) = 10\log_{10}|\mathbf w^H(\mathbf a\odot\sqrt{\mathbf A})|^2$.
- Formas: entradas `theta[C,U]`, `phi[C,U]` → `g[C,U]`; `steering` → `[C,U,E]`.

`kind = "precoder"`: `weights(H, csi) -> W[...,T,L]` (L camadas). A classe `typeI_single_panel` gera o codebook e,
dado o PMI (i1, i2), retorna W; `csi` escolhe o PMI (§4.7).

## 3. Parâmetros

| Parâmetro | Valor padrão | Faixa | Unidade | Fonte |
|---|---|---|---|---|
| `theta_3db` | 65 | 10–180 | graus | Tab. 7.3-1 |
| `phi_3db` | 65 | 10–360 | graus | Tab. 7.3-1 |
| `sla_v` | 30 | — | dB | Tab. 7.3-1 |
| `a_max` | 30 | — | dB | Tab. 7.3-1 |
| `g_e_max` | 8 | — | dBi | Tab. 7.3-1 |
| `(Mg, Ng, M, N, P)` | (1, 1, 4, 8, 2) | M,N ≥1; P ∈ {1,2} | — | §7.3 (padrão do projeto: 64 elementos) |
| `d_h`, `d_v` | 0.5, 0.5 | >0 | λ | §7.3 |
| `d_gh`, `d_gv` | N·d_h, M·d_v | — | λ | §7.3 (ex. Tab. 7.8-2: 2.5) |
| `pol_slants` | P=1: [0]; P=2: [+45, −45] | — | graus | §7.3.2 |
| `pol_model` | 2 | 1, 2 | — | §7.3.2 |
| `elec_tilt` (θ_etilt) | 102 (UMa/UMi), 110 (InH) | 0–180 | graus | eq. 7.3-1; Tab. 7.8-1 |
| `orientation` (α, β, γ) | (azimute do setor, 0, 0) | — | graus | §7.1.3 |
| `port_mapping` | `column_tilt` | `per_element`, `column_tilt`, `subarray` | — | §7.3.1; Tab. 7.8-1/7.8-2 |
| `ue_type` | `isotropic` | `isotropic`, `panel` | — | Tab. 7.8-1/7.8-2 |
| `ue_pols` | 1 (vertical) | 1, 2 (0°/+90°) | — | Tab. 7.8-1/7.8-2 |
| `codebook` | `typeI_single_panel` | — | — | TS 38.214 §5.2.2.2.1 |
| `(N1, N2)`, `(O1, O2)` | derivados de (N, M) da porta | Tab. 5.2.2.2.1-2 | — | TS 38.214 |
| `codebook_mode` | 1 | 1, 2 | — | TS 38.214 |
| `gob_az`, `gob_zen` | az: −60:15:60; zen: 90:6:120 | — | graus | opcional |

## 4. Equações

### 4.1 Diagrama do elemento (Tab. 7.3-1), LCS

$$A'_{\text{dB},V}(\theta') = -\min\!\left\{12\left(\frac{\theta'-90°}{\theta_{3dB}}\right)^2,\ SLA_V\right\},\quad \theta'\in[0°,180°] \tag{A-1}$$
$$A'_{\text{dB},H}(\phi') = -\min\!\left\{12\left(\frac{\phi'}{\phi_{3dB}}\right)^2,\ A_\text{max}\right\},\quad \phi'\in[-180°,180°] \tag{A-2}$$
$$A'_\text{dB}(\theta',\phi') = G_{E,\max} - \min\!\left\{-\big(A'_{\text{dB},V}(\theta') + A'_{\text{dB},H}(\phi')\big),\ A_\text{max}\right\}\quad[\text{dBi}] \tag{A-3}$$
A (A-3) já inclui o ganho máximo G_E,max = 8 dBi (o "3D pattern" da tabela é normalizado em 0 dB; por isso, soma-se G_E,max).
UE isotrópico: $A'_\text{dB} = 0$ dBi.

### 4.2 LCS ↔ GCS (§7.1.3, eq. 7.1-7, 7.1-8, 7.1-15, 7.1-11)

Dado (θ, φ) em GCS e orientação (α, β, γ):
$$\theta' = \arccos\!\big(\cos\beta\cos\gamma\cos\theta + (\sin\beta\cos\gamma\cos(\phi-\alpha) - \sin\gamma\sin(\phi-\alpha))\sin\theta\big) \tag{A-4}$$
$$\phi' = \arg\!\big(\cos\beta\sin\theta\cos(\phi-\alpha) - \sin\beta\cos\theta + j(\cos\beta\sin\gamma\cos\theta + (\sin\beta\sin\gamma\cos(\phi-\alpha) + \cos\gamma\sin(\phi-\alpha))\sin\theta)\big) \tag{A-5}$$
$$\psi = \arg\!\big(\sin\gamma\cos\theta\sin(\phi-\alpha) + \cos\gamma(\cos\beta\sin\theta - \sin\beta\cos\theta\cos(\phi-\alpha)) + j(\sin\gamma\cos(\phi-\alpha) + \sin\beta\cos\gamma\sin(\phi-\alpha))\big) \tag{A-6}$$
$$\begin{bmatrix}F_\theta(\theta,\phi)\\F_\phi(\theta,\phi)\end{bmatrix} = \begin{bmatrix}\cos\psi & -\sin\psi\\ \sin\psi & \cos\psi\end{bmatrix}\begin{bmatrix}F'_{\theta'}(\theta',\phi')\\F'_{\phi'}(\theta',\phi')\end{bmatrix} \tag{A-7}$$
Diagrama de potência: $A(\theta,\phi) = A'(\theta',\phi')$ (7.1-1). β > 0 inclina a direção de máximo ganho (boresight) para baixo (θ = 90° + β).
Matriz de rotação (7.1-2/7.1-4) $\mathbf R = \mathbf R_Z(\alpha)\mathbf R_Y(\beta)\mathbf R_X(\gamma)$; posições de elementos em GCS:
$\mathbf d^\text{GCS} = \mathbf R\,\mathbf d^\text{LCS}$.

### 4.3 Polarização (§7.3.2)

Modelo 2 (padrão; eq. 7.3-4/7.3-5), ângulo de inclinação da polarização (slant) ζ:
$$F'_{\theta'} = \sqrt{A'(\theta',\phi')}\cos\zeta,\qquad F'_{\phi'} = \sqrt{A'(\theta',\phi')}\sin\zeta \tag{A-8}$$
Modelo 1 (eq. 7.3-3):
$$\begin{bmatrix}F'_{\theta'}\\F'_{\phi'}\end{bmatrix} = \begin{bmatrix}\cos\psi' & -\sin\psi'\\ \sin\psi' & \cos\psi'\end{bmatrix}\begin{bmatrix}\sqrt{A'(\theta',\phi')}\\0\end{bmatrix},\quad
\cos\psi' = \frac{\cos\zeta\sin\theta' + \sin\zeta\sin\phi'\cos\theta'}{\sqrt{1-(\cos\zeta\cos\theta' - \sin\zeta\sin\phi'\sin\theta')^2}},\ 
\sin\psi' = \frac{\sin\zeta\cos\phi'}{\sqrt{1-(\cos\zeta\cos\theta' - \sin\zeta\sin\phi'\sin\theta')^2}} \tag{A-9}$$
(A' em escala linear; ζ = 0 → vertical; ±45° → polarização cruzada.) Deve-se proteger o denominador (ε = 1e-12) nos polos.

### 4.4 Geometria do painel (§7.3, Fig. 7.3-1)

Elemento (m_g, n_g, m, n, p), m = 1..M (linha, vertical), n = 1..N (coluna, horizontal), p = 1..P. Posição em LCS
(x' na direção broadside, y' horizontal e crescente com a coluna, z' vertical), em λ:
$$\mathbf d' = \big[0,\ (n-1)d_H + (n_g-1)d_{g,H},\ (m-1)d_V + (m_g-1)d_{g,V}\big] \tag{A-10}$$
Os elementos p=1,2 são coincidentes (ocupam a mesma posição). Ordem do índice e (definida no contrato e usada em H[…,T,…]):
`e = (((p·Mg + mg)·Ng + ng)·N + n)·M + m` (índices a partir de 0) — isto é, a polarização é o índice de variação mais lenta.
Opcional: centralizar o arranjo (subtrair a média das posições); por padrão, **não** se centraliza (a referência de fase é o
elemento (0,0,0,0)); |H|² não depende dessa escolha.

Vetor de direcionamento (steering) no GCS:
$$a_e(\theta,\phi) = \exp\!\big(j2\pi\,\hat r(\theta,\phi)^T\mathbf R\,\mathbf d'_e\big),\quad \hat r = [\sin\theta\cos\phi, \sin\theta\sin\phi, \cos\theta]^T \tag{A-11}$$

### 4.5 Tilt elétrico e mapeamento de portas (§7.3.1, eq. 7.3-1)

Pesos de coluna (M elementos verticais da mesma polarização mapeados em uma porta):
$$w_m = \frac{1}{\sqrt M}\exp\!\left(-j2\pi(m-1)\frac{d_V}{\lambda}\cos\theta_\text{etilt}\right),\quad m=1..M \tag{A-12}$$
θ_etilt ∈ [0°, 180°], 90° = perpendicular ao array. Ganho da porta na direção (θ, φ) (LCS, sem inclinação mecânica):
$$G_\text{port}(\theta,\phi) = A'_\text{dB}(\theta,\phi) + 10\log_{10}\Big|\sum_{m=1}^M w_m^* \,e^{j2\pi(m-1)d_V\cos\theta}\Big|^2 \tag{A-13}$$
(com $w_m^*$ conjugado ⇒ o pico ocorre em θ = θ_etilt; equivalente a aplicar $\mathbf w^H\mathbf a$.)
Ganho máximo do arranjo (pesos casados, potência normalizada, ‖w‖ = 1): $G_\max = G_{E,\max} + 10\log_{10}(N_\text{elem})$.

Mapeamentos: `per_element` (cada elemento = porta, T = E); `column_tilt` (cada coluna×polarização = porta com
(A-12): T = P·N·Mg·Ng, ex. Tab. 7.8-2 config. 1 com M=4,N=4,P=2: todos os 16 elementos por polarização → 1 porta);
`subarray` (blocos K×1).

### 4.6 Codebook Type I single-panel (TS 38.214 §5.2.2.2.1) — conferido (V17.5.0)

Portas CSI-RS: $P_\text{CSI-RS} = 2N_1N_2$ (polarização dupla; primeira metade com inclinação +45°, segunda com −45°).
Índice de porta dentro de uma polarização: $i = n_1 N_2 + n_2$, n1 = 0..N1−1 (dimensão 1, horizontal: N1 = N·Ng),
n2 = 0..N2−1 (dimensão 2, vertical: N2 = número de portas verticais).

Configurações suportadas (Tab. 5.2.2.2.1-2):

| Portas | (N1, N2) | (O1, O2) |
|---|---|---|
| 4 | (2,1) | (4,1) |
| 8 | (2,2) | (4,4) |
| 8 | (4,1) | (4,1) |
| 12 | (3,2) | (4,4) |
| 12 | (6,1) | (4,1) |
| 16 | (4,2) | (4,4) |
| 16 | (8,1) | (4,1) |
| 24 | (4,3) | (4,4) |
| 24 | (6,2) | (4,4) |
| 24 | (12,1) | (4,1) |
| 32 | (4,4) | (4,4) |
| 32 | (8,2) | (4,4) |
| 32 | (16,1) | (4,1) |

Vetores DFT:
$$u_m = \big[1,\ e^{j\frac{2\pi m}{O_2N_2}},\ \dots,\ e^{j\frac{2\pi m(N_2-1)}{O_2N_2}}\big]^T\ (u_m = 1\text{ se }N_2=1),\qquad
v_{l,m} = \big[u_m^T,\ e^{j\frac{2\pi l}{O_1N_1}}u_m^T,\ \dots,\ e^{j\frac{2\pi l(N_1-1)}{O_1N_1}}u_m^T\big]^T \tag{A-14}$$
$$\varphi_n = e^{j\pi n/2},\quad n\in\{0,1,2,3\} \tag{A-15}$$

1 camada, codebookMode = 1: $i_{1,1}\in\{0..N_1O_1-1\}$, $i_{1,2}\in\{0..N_2O_2-1\}$, $i_2\in\{0..3\}$; l = i11, m = i12, n = i2:
$$W^{(1)}_{l,m,n} = \frac{1}{\sqrt{P_\text{CSI-RS}}}\begin{bmatrix}v_{l,m}\\ \varphi_n v_{l,m}\end{bmatrix} \tag{A-16}$$

2 camadas, codebookMode = 1: $i_2\in\{0,1\}$; $l' = l + k_1$, $m' = m + k_2$ com (k1, k2) de $i_{1,3}$ (Tab. 5.2.2.2.1-3):
$$W^{(2)}_{l,l',m,m',n} = \frac{1}{\sqrt{2P_\text{CSI-RS}}}\begin{bmatrix}v_{l,m} & v_{l',m'}\\ \varphi_n v_{l,m} & -\varphi_n v_{l',m'}\end{bmatrix} \tag{A-17}$$

Tab. 5.2.2.2.1-3 (i13 → (k1, k2)) — conferida com o TS 38.214 V17.5.0 (as Tab. 5.2.2.2.1-1 e -2 acima também):

| i13 | N1 > N2 > 1 | N1 = N2 | N1 = 2, N2 = 1 | N1 > 2, N2 = 1 |
|---|---|---|---|---|
| 0 | (0, 0) | (0, 0) | (0, 0) | (0, 0) |
| 1 | (O1, 0) | (O1, 0) | (O1, 0) | (O1, 0) |
| 2 | (0, O2) | (0, O2) | — | (2O1, 0) |
| 3 | (2O1, 0) | (O1, O2) | — | (3O1, 0) |

Os índices l' (e m') são tomados módulo N1O1 (N2O2). Verificado: o TS **não** limita i11 (i11 ∈ 0..N1O1−1, e l' = i11 + k1
pode ultrapassar N1O1−1), mas v_{l,m} de (A-14) é periódico em l, com período N1O1 (e em m, com período N2O2); logo, a
operação módulo é exatamente equivalente.

2 portas (Tab. 5.2.2.2.1-1): 1 camada, TPMI 0..3: $\frac{1}{\sqrt2}[1, 1]^T, \frac{1}{\sqrt2}[1, j]^T, \frac{1}{\sqrt2}[1, -1]^T, \frac{1}{\sqrt2}[1, -j]^T$;
2 camadas, 0..1: $\frac12\begin{bmatrix}1&1\\1&-1\end{bmatrix}$, $\frac12\begin{bmatrix}1&1\\j&-j\end{bmatrix}$.

codebookMode = 2 e 3–8 camadas: fora do escopo da fase 1 (marcar `NotImplemented`).

### 4.7 Seleção de PMI/RI (referência para `csi`)
Para cada RI ∈ {1,2} e W do codebook, com $\mathbf H_b$ [R×T] por RB e ruído+interferência σ²:
$$C(W) = \sum_{b}\log_2\det\!\Big(\mathbf I + \frac{1}{\sigma^2}\mathbf W^H\mathbf H_b^H\mathbf H_b\mathbf W\Big),\quad \text{PMI}^\* = \arg\max_W C(W) \tag{A-18}$$
(sub-banda: soma restrita aos RBs da sub-banda para i2; i1 em banda larga). Implementação eficiente: para 1 camada,
$C \approx \sum_b\log_2(1 + \|\mathbf H_b\mathbf w\|^2/\sigma^2)$, e todas as colunas são avaliadas por produto matricial em lote.

### 4.8 Grade de feixes analógica (opcional)
Feixe k apontado para (θ_k, φ_k): $\mathbf w_k = \mathbf a(\theta_k,\phi_k)/\sqrt{E}$ (sobre os elementos de uma polarização
de um painel). Ganho no UE: $G_k(\theta,\phi) = A_\text{dB}(\theta,\phi) + 10\log_{10}|\mathbf w_k^H\mathbf a(\theta,\phi)|^2$.
Seleção: $k^\* = \arg\max_k$ RSRP_k (com ou sem desvanecimento). Grade padrão: φ_k ∈ {−60, −45, …, 60}° (em relação ao boresight),
θ_k ∈ {90, 96, …, 120}°.

## 5. Algoritmo
1. Construir as posições (A-10), as inclinações de polarização e o mapeamento de portas.
2. A cada consulta: GCS→LCS (A-4..A-6) por célula (orientação), diagrama (A-1..A-3), campo (A-8/A-9) e rotação (A-7).
3. `steering` (A-11) com $\mathbf R\mathbf d'$ pré-calculado por célula.
4. `gain_db` = diagrama + fator de arranjo com os pesos da porta (A-13) (a grande escala usa a porta 0 / pesos de tilt).
5. Codebook: gerar todas as matrizes W uma vez por (N1,N2,O1,O2,RI) e armazená-las em cache (`[n_pmi, T, L]`).

## 6. Casos de teste

### 6.1 Elemento (Tab. 7.3-1)

| (θ', φ') [°] | A'_dB [dBi] |
|---|---|
| (90, 0) | 8.000 |
| (90, 30) | 5.444 |
| (90, ±32.5) | 5.000 (−3 dB) |
| (122.5, 0) | 5.000 (−3 dB) |
| (90, 60) | −2.225 |
| (90, 90) | −15.006 |
| (90, 180) | −22.000 (piso −30 dB + 8) |
| (102, 0) | 7.591 |
| (110, 0) | 6.864 |
| (120, 0) | 5.444 |
| (150, 0) | −2.225 |
| (120, 60) | −4.781 |

### 6.2 Transformação LCS (A-4..A-6) — (θ, φ; α, β, γ) → (θ', φ', ψ), A

| Caso | θ' | φ' | ψ | A [dBi] |
|---|---|---|---|---|
| (90, 0; 0, 0, 0) | 90 | 0 | 0 | 8.000 |
| (100, 0; 0, 10, 0) | 90 | 0 | 0 | 8.000 (downtilt 10° aponta para θ=100°) |
| (60, 0; 0, 10, 0) | 50 | 0 | 0 | 3.456 |
| (90, 30; 30, 0, 0) | 90 | 0 | 0 | 8.000 |
| (90, 90; 30, 0, 0) | 90 | 60 | 0 | −2.225 |
| (90, 270; 270, 0, 0) | 90 | 0 | 0 | 8.000 |
| (90, 0; 0, 0, 45) | 90 | 0 | 45 | 8.000 |
| (120, 150; 150, 12, 0) | 108 | 0 | 0 | 7.080 |
| (95, 40; 30, 10, 0) | 85.1511 | 9.9977 | 1.7341 | 7.649 |

### 6.3 Arrays
- Coluna de 10 elementos (Tab. 7.8-1: M=10, d_V = 0.5λ, θ_etilt = 102°), φ = 0: G(102°) = 17.591 dBi (= 8 + 10 −
  0.409); G(90°) = −10.260; G(95°) = 11.951; G(110°) = 9.145; G(120°) = 2.451; G(80°) = −8.195; G(102°, φ=60°) = 7.366.
- URA 8×8, P=1, pesos casados no boresight: 8 + 10log10(64) = 26.062 dBi; com 4×8×2 (64 elementos) e pesos sobre uma
  polarização (32 elem.): 8 + 15.051 = 23.051 dBi.
- Ganho máximo genérico: para qualquer (M,N) e direção de apontamento dentro do lobo principal do elemento,
  max G = A'_dB(direção) + 10log10(M·N) (tolerância 1e-9 dB).
- Pesos de (A-12) têm ‖w‖ = 1.
- Polarização: modelo 2 com ζ = ±45° → |F_θ|² + |F_φ|² = A (eq. 7.3-2) em qualquer direção (1e-12); modelo 1 idem.
- Polarização dupla ±45°: correlação ⟨F^{(+45)}, F^{(−45)}⟩ = 0 no boresight.

### 6.4 Codebook
- N1=4, N2=1, O1=4, O2=1 (8 portas): i11=0, i2=0 → W = (1/√8)·**1**₈; i11=4, i2=1 → v = [1, j, −1, −j],
  W = (1/√8)[v; j·v].
- ‖W‖_F² = 1 para todas as matrizes (1 e 2 camadas); 2 camadas: $W^HW = \frac12 I_2$ (colunas ortogonais) para todo
  i13 e i2 (com i13 = 0 a ortogonalidade vem do sinal ±φ_n).
- Número de PMIs 1 camada = N1O1·N2O2·4: (4,1,4,1) → 64; (4,2,4,4) → 512.
- Ganho de conformação de feixe: canal de 1 polarização h_i = e^{j2π l₀ i/(O1N1)} (N1 = 4, O1 = 4, l₀ = 5): busca exaustiva
  retorna i11 = 5 e |v^H h|²/N1 = N1 = 4 (6.02 dB).
- 2 portas: matrizes exatamente iguais à tabela; seleção (A-18) com H = [1, j] (R=1) → TPMI = 3 (w = [1, −j]/√2, |Hw|² = 2; TPMI 1 dá 0).

## 7. Referências
1. 3GPP TR 38.901 v17.0.0: §7.1.1–7.1.4 (eq. 7.1-1 a 7.1-26), §7.3 (Tab. 7.3-1, Fig. 7.3-1, eq. 7.3-1 a 7.3-5),
   Tab. 7.8-1 e 7.8-2.
2. 3GPP TS 38.214 V17.5.0 (ETSI TS 138 214 V17.5.0, 2023-04), "NR; Physical layer procedures for data", §5.2.2.2.1,
   Tab. 5.2.2.2.1-1, -2, -3 — conferido.
3. 3GPP TR 36.897 v13.0.0 (virtualização/DFT de portas, citado na Tab. 7.8-1).
