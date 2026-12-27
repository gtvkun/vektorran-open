# Especificação — `mobility` (estático, linear, random walk, random direction, Gauss-Markov)

Status: especificação para implementação (clean-room). Fontes: 3GPP TR 38.901 v17.0.0 §7.5 passo 1f, §7.6.3.2,
Tab. 7.2-1/7.8-5; literatura de modelos de mobilidade (Camp et al. 2002; Royer et al. 2001; Liang & Haas 1999).

## 1. Propósito

Atualizar as posições e velocidades dos UEs a cada passo de tempo `dt` (tipicamente 1 slot), mantendo-os dentro da área
de simulação, e fornecer ao motor (a) o vetor velocidade de cada UE, para o termo Doppler do `fading` (TR 38.901
eq. 7.5-25) e (b) a distância acumulada desde a última atualização de grande escala.

O movimento ocorre **apenas no plano horizontal** (TR 38.901 Tab. 7.2-1: "UT mobility (horizontal plane only)"); z = h_UT
permanece constante. O estado interno/externo (indoor/outdoor) e o andar não mudam durante a realização (TR 38.901 §7.6.3.3: o modelo não suporta
transições entre ambiente interno e externo).

## 2. Interface

`kind = "mobility"`. Assinatura (ARCHITECTURE.md):

```
update(ue_pos[U,3], ue_vel[U,3], dt, rng) -> ue_pos[U,3]
```

Contrato adicional:
- `ue_vel` (m/s, GCS) é **atualizado no próprio array (in-place)** (é a coluna `state.ue_vel`); `ue_vel[:,2] = 0` sempre.
- `reset(ue_pos, area, rng) -> ue_vel[U,3]`: inicializa as velocidades (chamado após `deployment.place`).
- Atributo `moved_since_ls[U]` (m): distância percorrida desde `mark_large_scale_updated(mask)`; o motor recalcula a
  grande escala (perda de percurso/sombreamento/LSPs) dos UEs com `moved_since_ls > ls_update_distance`.
- `area`: polígono (`DeploymentResult.area_polygon`) + `wrap_offsets` (para `boundary="wrap"`).
- `dt` em segundos; posições em metros.
- Laço vetorizado sobre UEs (nenhum objeto Python por UE).

## 3. Parâmetros

| Parâmetro | Valor padrão | Faixa | Unidade | Fonte / nota |
|---|---|---|---|---|
| `model` | `static` | `static`, `linear`, `random_walk`, `random_direction`, `gauss_markov` | — | — |
| `speed` | 3.0 | 0–500 | km/h | TR 38.901 Tab. 7.2-1/7.2-2 (3 km/h) |
| `speed_dist` | `fixed` | `fixed`, `uniform(vmin,vmax)`, `per_class` | — | — |
| `speed_indoor`, `speed_outdoor` | 3, 30 | ≥0 | km/h | ITU-R M.2412-0 Tab. 5b Dense Urban-eMBB (3 km/h indoor, 30 km/h in car) — conferido |
| `direction_dist` | `uniform` | `uniform`, `fixed(φ)` | graus | TR 38.901 Tab. 7.8-5 (Config2: "random direction and fixed speed") |
| `epoch_time` | 1.0 | >0 | s | random walk: duração de cada trecho |
| `epoch_dist` | `fixed` | `fixed`, `exponential` | — | — |
| `pause_time` | 0 | ≥0 | s | random direction (Royer 2001) |
| `gm_alpha` | 0.9 | [0,1] | — | Gauss-Markov: memória por `gm_step` |
| `gm_step` | 0.1 | >0 | s | Gauss-Markov: período de atualização |
| `boundary` | `wrap` (hex com wrap) / `reflect` | `wrap`, `reflect`, `redrop` | — | — |
| `ls_update_distance` | 1.0 | >0 | m | TR 38.901 §7.6.3.2 Procedure A (atualização limitada a 1 m de deslocamento) |

Conversão: v [m/s] = v [km/h] / 3.6.

## 4. Modelos e equações

Notação: `p_u(t) ∈ R²` é a posição horizontal, `v_u(t) ∈ R²` a velocidade, `s_u = ‖v_u‖` e `φ_u` a direção (azimute GCS).

### 4.1 Estático
$$\mathbf p_u(t+\Delta t) = \mathbf p_u(t),\qquad \mathbf v_u = \mathbf 0 \ \text{(ou } \mathbf v_u \text{ "virtual" para Doppler)} \tag{M-1}$$

Opção `virtual_velocity=True` (padrão **True**): posições fixas, mas `ue_vel` = s·(cos φ, sin φ) com φ ~ U(0, 2π) e
s = `speed`, para que o desvanecimento tenha Doppler (prática usual em simulação em nível de sistema com UEs "quase estáticos";
a TR 38.901 §7.5 passo 1f exige velocidade e direção mesmo em avaliações por realização). Documentar no ComponentCard.

### 4.2 Linear (velocidade constante)
$$\mathbf p_u(t+\Delta t) = \mathbf p_u(t) + \mathbf v_u\,\Delta t \tag{M-2}$$
com v_u sorteado em `reset`: φ_u ~ U[0, 2π), s_u conforme `speed_dist`. Tratamento de fronteira conforme o §4.6.

### 4.3 Random walk (trechos de duração fixa ou exponencial)
Cada UE tem um temporizador τ_u. A cada passo:
1. `p ← p + v·dt`; `τ_u ← τ_u − dt`.
2. Para UEs com τ_u ≤ 0: nova direção φ ~ U[0,2π), nova velocidade s ~ `speed_dist`, novo τ_u = `epoch_time`
   (ou ~ Exp(média `epoch_time`)).

Propriedade (teste): com trechos independentes de comprimento L = s·T e direção uniforme, após n trechos
$$\mathbb E\,\|\mathbf p(nT) - \mathbf p(0)\|^2 = n\,L^2 \tag{M-3}$$
(soma de n vetores i.i.d. de módulo L e média zero, sem fronteiras).

### 4.4 Random direction (Royer, Melliar-Smith, Moser 2001)
1. Escolher φ ~ U[0,2π) e s; mover em linha reta até atingir a fronteira da área.
2. Na fronteira: pausar `pause_time`; escolher nova direção uniformemente no semiplano que aponta para dentro
   (φ_new = φ_n + U(−π/2, π/2), φ_n = normal interna).
3. Repetir.

Diferentemente do *random waypoint*, a distribuição estacionária das posições é uniforme (Royer 2001; Bettstetter 2003);
por isso, é o modelo recomendado quando se deseja manter a densidade uniforme de UEs exigida pelos cenários do 3GPP.

### 4.5 Gauss-Markov (Liang & Haas 1999)
Atualizado a cada `gm_step` (Δ):
$$s_n = \alpha s_{n-1} + (1-\alpha)\bar s + \sqrt{1-\alpha^2}\,\sigma_s\,w_n,\qquad
\varphi_n = \alpha \varphi_{n-1} + (1-\alpha)\bar\varphi + \sqrt{1-\alpha^2}\,\sigma_\varphi\,w'_n \tag{M-4}$$
w, w' ~ N(0,1) i.i.d.; `σ_s` (m/s) e `σ_φ` (rad) são parâmetros; `s_n = max(s_n, 0)`. φ̄ é uniforme por UE; perto da fronteira,
φ̄ aponta para o centro da área (Liang & Haas). Velocidade estacionária: média s̄, variância σ_s² (antes do truncamento).

### 4.6 Fronteiras
- `wrap` (layouts hexagonais com wrap-around): se o UE sair da área (união dos hexágonos), é reposicionado com
  `p ← p − w_k*`, em que `w_k*` é o deslocamento de wrap que traz p de volta para dentro (o k que minimiza ‖p − w_k‖ entre
  pontos internos). Para retângulos: operação módulo em x e y. Mantém a densidade uniforme; a continuidade do canal na borda não é
  garantida (aceitável; documentar).
- `reflect`: refletir a componente normal da velocidade e a posição em relação à aresta atravessada.
- `redrop`: sortear novamente o UE, de forma uniforme, no setor original (descontinuidade; útil para estatísticas de longo prazo).
- Restrição `min_d2d`: se, após o passo, d2D < `min_d2d` em relação ao sítio mais próximo, aplicar `reflect` em relação ao círculo
  de raio `min_d2d` (implementação simples: inverter a componente radial da velocidade e projetar a posição no círculo).

### 4.7 Sinalização para grande escala
`moved_since_ls += s_u·dt`. TR 38.901 §7.6.3.2 (Procedure A) limita a atualização de canal espacialmente consistente a
1 m de deslocamento; o motor recalcula a grande escala (e, com consistência espacial, os parâmetros de cluster) quando
`moved_since_ls ≥ ls_update_distance`. Sem consistência espacial, a grande escala é recalculada por segmento (realização), e a
mobilidade afeta apenas o Doppler (prática dos modelos baseados em realizações, §7.5 Note "drop-based evaluations").

## 5. Algoritmo `update`
1. `p_xy ← p_xy + v_xy·dt` (vetorizado).
2. Detectar os UEs fora da área (teste de ponto em polígono vetorizado; para hexágonos, usar coordenadas axiais).
3. Aplicar a regra de fronteira.
4. Atualizar velocidades segundo o modelo (temporizadores / GM).
5. `moved_since_ls += ‖v‖·dt`; retornar `p`.

RNG: usar somente o `rng` recebido (fluxo `mobility`), com os sorteios na ordem: direções → velocidades → durações.

## 6. Casos de teste

| # | Teste | Esperado |
|---|---|---|
| T1 | `static`, 1000 passos | posições idênticas bit a bit; `ue_vel` constante; ‖v‖ = 3/3.6 = 0.8333 m/s (virtual) |
| T2 | `linear`, v = 3 km/h, φ = 0, dt = 1 ms, 1000 passos, sem fronteira | Δx = 0.83333 m (tol 1e-9), Δy = 0 |
| T3 | `linear`, 30 km/h, φ = 90°, 0.5 s | Δy = 4.16667 m |
| T4 | velocidade horizontal | `ue_vel[:,2] == 0` e z inalterado em todos os modelos |
| T5 | direções uniformes (10⁵ UEs) | teste de Rayleigh: \|mean(e^{jφ})\| < 0.01; histograma 36 bins χ² p > 0.001 |
| T6 | random walk sem fronteira, s = 1 m/s, T = 1 s, n = 100 trechos, 10⁴ UEs | E‖Δp‖² = 100 m² ± 3 % (M-3) |
| T7 | random walk, `epoch_dist=exponential` | média das durações = `epoch_time` ± 2 % |
| T8 | random direction em quadrado 100×100 m, 10⁴ UEs, 10⁴ s | distribuição espacial uniforme: χ² em grade 10×10, p > 0.001 |
| T9 | `wrap` hexagonal (19 sítios, ISD 500) | após 10⁴ passos todos os UEs dentro da união dos hexágonos; densidade por sítio = 1/19 ± 0.01 |
| T10 | `reflect` em retângulo | nenhum UE fora; energia cinética (‖v‖) conservada |
| T11 | Gauss-Markov α=0.9, s̄=10 m/s, σ_s=1 | média de s = 10 ± 0.05; autocorrelação lag-1 de (s−s̄) = 0.9 ± 0.01 |
| T12 | `moved_since_ls` | após 1.2 s a 3 km/h: 1.0 m; sinalizador de atualização acionado a partir de 1.2 s (1/0.8333 = 1.2 s) |
| T13 | reprodutibilidade | mesma semente → trajetórias idênticas |
| T14 | Doppler coerente | f_D = s·fc/c: 3 km/h @ 3.5 GHz → 9.722 Hz; 30 km/h @ 3.5 GHz → 97.22 Hz; 120 km/h @ 0.7 GHz → 77.78 Hz (usado pelo `fading`) |

## 7. Referências
1. 3GPP TR 38.901 v17.0.0, Tab. 7.2-1/7.2-2 (3 km/h, plano horizontal), §7.5 passo 1f, eq. 7.5-25, §7.6.3.2,
   §7.6.3.3, Tab. 7.8-5.
2. T. Camp, J. Boleng, V. Davies, "A survey of mobility models for ad hoc network research", *Wireless Commun. Mobile
   Comput.*, 2(5), 2002.
3. E. M. Royer, P. M. Melliar-Smith, L. E. Moser, "An analysis of the optimum node density for ad hoc mobile networks",
   *IEEE ICC*, 2001 (random direction).
4. B. Liang, Z. J. Haas, "Predictive distance-based mobility management for PCS networks", *IEEE INFOCOM*, 1999
   (Gauss-Markov).
5. C. Bettstetter, G. Resta, P. Santi, "The node distribution of the random waypoint mobility model for wireless ad hoc
   networks", *IEEE Trans. Mobile Comput.*, 2(3), 2003.
6. ITU-R Report M.2412-0 (10/2017), §8.4, Tab. 5a–5e (velocidades por ambiente de teste: InH 3 km/h; Dense Urban
   3 / 30 km/h; Rural 3 / 120 km/h, 500 km/h no caso de alta velocidade, LMLC 3 / 3 / 30 km/h; UMa-URLLC 3 / 30 km/h;
   UMa-mMTC 3 km/h) — conferido.
