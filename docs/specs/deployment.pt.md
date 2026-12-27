# Especificação — `deployment` (layouts, cenários e posicionamento de UEs)

Status: especificação para implementação (clean-room, a partir de 3GPP TR 38.901 v17.0.0, 3GPP TR 36.873
e ITU-R M.2412-0). Os itens antes marcados como CONFERIR foram verificados; ver `docs/standards_check.md`.

## 1. Propósito

Gerar, a cada *realização* (drop, `reset(seed)`), a geometria da simulação:

- posições 3D das células (setores) e os respectivos azimutes/inclinações (downtilts) de boresight;
- posições 3D dos UEs, estado interno/externo/em veículo (indoor/outdoor/in-car), andar, distância interna `d2D-in`, tipo de prédio (O2I low/high loss);
- os vetores de deslocamento de *wrap-around* (para o cálculo de distâncias em `channel/`).

Layouts suportados: (a) grade hexagonal de sítios com 1 ou 3 setores (19 sítios / 7 sítios / N anéis), com wrap-around;
(b) escritório interno (InH) de 120 m × 50 m com 12 sítios; (c) PPP (processo pontual de Poisson) de sítios em um retângulo;
(d) posições explícitas (lista do usuário).

## 2. Interface

`kind = "deployment"`. Assinatura de `core/interfaces/` (ARCHITECTURE.md):

```
place(cfg, rng) -> (cell_pos[C,3], cell_azimuth[C], ue_pos[U,3], indoor[U])
```

A implementação DEVE retornar, além da tupla acima, um objeto `DeploymentResult` (dataclass) acessível por
atributo `last_result` ou por `place_full(cfg, rng)`, com os campos extras abaixo (todos arrays NumPy, em layout SoA):

| Campo | Forma | Tipo / unidade | Descrição |
|---|---|---|---|
| `cell_pos` | `[C,3]` | float64, m | posição (x, y, z=h_BS) da antena do setor |
| `cell_azimuth` | `[C]` | float64, graus, GCS | azimute (bearing) α do boresight (0° = eixo +x, sentido anti-horário) |
| `cell_downtilt` | `[C]` | float64, graus | downtilt mecânico β (positivo = para baixo; TR 38.901 §7.1.3) |
| `cell_site` | `[C]` | int32 | índice do sítio (setores colocalizados compartilham LSPs — TR 38.901 §7.5 passo 4) |
| `site_pos` | `[S,3]` | float64, m | posição do sítio |
| `ue_pos` | `[U,3]` | float64, m | posição do UE; z = h_UT |
| `indoor` | `[U]` | bool | UE dentro de prédio (O2I building) |
| `in_car` | `[U]` | bool | UE em veículo (O2I car, TR 38.901 §7.4.3.2) |
| `ue_floor` | `[U]` | int16 | n_fl (1 = térreo); 1 para UE externo |
| `d2d_in` | `[U]` | float64, m | distância interna 2D (0 se o UE for externo) |
| `o2i_high_loss` | `[U]` | bool | prédio de alta perda (TR 38.901 Tab. 7.4.3-2) |
| `wrap_offsets` | `[W,2]` | float64, m | deslocamentos de imagem (W=7 para 19 sítios com wrap; W=1 sem wrap; linha 0 = (0,0)) |
| `area_polygon` | `[V,2]` | float64, m | contorno da área de distribuição dos UEs (para mobilidade e mapas de sombreamento) |
| `cell_channel_site` | `[C]` | int32, opcional | chave dos sorteios do canal (LOS, sombreamento / LSPs, h_E da perda de percurso, clusters, espalhamento de atraso do TDL); padrão `cell_site`. A implantação `tr38901` o define por setor com `channel_site: sector` (opcional, afasta-se do passo 4 da §7.5); `cell_site` continua sendo o sítio físico |
| `link_d2d_in_m` | `[C,U]` | float, opcional | profundidade O2I d2D-in por enlace; padrão `None` (`ue_d2d_in_m` por UE, TR 38.901 §7.4.3). A implantação `tr38901` a define com `o2i_draw: link` (opcional, afasta-se da §7.4.3): um sorteio por chave de `channel_site()` e UE, com a mesma distribuição e o mesmo limite de d2D do sorteio por UE, feito depois de todos os outros sorteios da realização; `Layout.d2d_in_m(cols)` retorna a que está em uso |

Convenções: GCS da TR 38.901 §7.1 (z para cima; azimute φ medido a partir de +x, no sentido anti-horário; zênite θ a partir de +z).
Índices de células: `c = s·n_sectors + k` (sítio `s`, setor `k`).

`d2d_in`, `indoor`, `in_car`, `o2i_high_loss` são **por UE** (TR 38.901 §7.4.3: "UT-specifically generated") e iguais
para todos os enlaces do UE (§7.5 passo 2: "all the links from a UT have the same indoor/outdoor state").

## 3. Parâmetros

### 3.1 Parâmetros gerais (`DeploymentConfig`, pydantic)

| Parâmetro | Valor padrão | Faixa | Unidade | Fonte |
|---|---|---|---|---|
| `layout` | `hex` | `hex`, `inh_office`, `ppp`, `explicit` | — | — |
| `n_rings` | 2 (=19 sítios) | 0..4 | — | TR 38.901 Tab. 7.2-1 (19 sítios) |
| `isd` | por cenário | 10–10000 | m | Tab. 7.2-1/7.2-3 |
| `n_sectors` | 3 | 1, 3 | — | Tab. 7.2-1 |
| `sector_azimuths` | [30, 150, 270] | — | graus | TR 38.901 Tab. 7.8-1 |
| `mech_downtilt` | 0 | 0–30 | graus | (a inclinação elétrica fica em `antenna`) |
| `h_bs` | por cenário | 1–150 | m | Tab. 7.2-1/7.2-2/7.2-3 |
| `ue_per_cell` | 10 | ≥0 | UEs/célula | ITU-R M.2412-0 Tab. 5 (10 UEs/TRxP em todos os ambientes; em mMTC/URLLC só para a CDF de SINR) — conferido |
| `ue_drop` | `per_cell` | `per_cell`, `uniform_area` | — | TR 36.873 / TR 38.901 Tab. 7.2-1 ("Uniform") |
| `min_d2d` | por cenário | ≥0 | m | Tab. 7.2-1/7.2-2/7.2-3 |
| `indoor_ratio` | por cenário | 0–1 | — | Tab. 7.2-1 (80 %) |
| `in_car_ratio` | por cenário | 0–1 | — | Tab. 7.2-3 (RMa: 50 % in car) |
| `o2i_high_loss_ratio` | 0.5 | 0–1 | — | TR 38.901 Tab. 7.8-1 ("50% low loss and 50% high loss") |
| `ue_height_model` | por cenário | `fixed`, `tr36873_floors` | — | TR 36.873 V12.7.0 Tab. 6-1 — conferido |
| `n_fl_min`, `n_fl_max` | 4, 8 | 1–30 | andares | TR 36.873 V12.7.0 Tab. 6-1 (N_fl ~ U{4..8}) — conferido |
| `d2d_in_max` | 25 (UMa/UMi), 10 (RMa) | ≥0 | m | TR 38.901 Tab. 7.4.3-2 |
| `wrap_around` | true (hex com 19 sítios) | bool | — | TR 38.901 Tab. 7.8-1 |
| `ppp_density` | — | >0 | sítios/km² | — |
| `ppp_area` | — | — | m×m | — |

### 3.2 Parâmetros de cenário (predefinições do catálogo)

TR 38.901 Tab. 7.2-1 (UMi-Street Canyon e UMa), Tab. 7.2-2 (InH), Tab. 7.2-3 (RMa):

| Preset | Layout | ISD [m] | h_BS [m] | h_UT | Indoor | Mobilidade | min d2D [m] | Distribuição |
|---|---|---|---|---|---|---|---|---|
| `uma` | hex 19 sítios × 3 setores | 500 | 25 | outdoor 1.5 m; indoor 3(n_fl−1)+1.5 (TR 36.873 3D-UMa) | 80 % | 3 km/h | 35 | uniforme |
| `umi` | hex 19 sítios × 3 setores | 200 | 10 | idem (TR 36.873 3D-UMi) | 80 % | 3 km/h | 10 | uniforme |
| `rma` | hex 19 sítios × 3 setores | 1732 ou 5000 | 35 | 1.5 m | 50 % indoor, 50 % in car | — (a Tab. 7.2-3 não especifica; M.2412-0 Tab. 5c: 3 km/h indoor, 120 km/h in car) | 35 | uniforme |
| `inh_open` / `inh_mixed` | 12 sítios em 120×50×3 m, ISD 20 m | 20 | 3 (teto) | 1 m (Tab. 7.2-2) | 100 % (indoor, sem O2I) | 3 km/h | 0 | uniforme |

Observações:
- A Tab. 7.2-2 indica h_UT = 1 m para InH; o modelo de perda de percurso foi derivado supondo a BS a 3 m (nota da Tab. 7.4.2-1).
  A M.2412-0 Tab. 5a usa 1,5 m para InH (conferido) — expor como parâmetro.
- O cenário RMa vale para fc ≤ 7 GHz (Tab. 7.2-3 e §7.5 passo 1a); a perda de percurso RMa, até 30 GHz (Tab. 7.4.1-1 nota 5).
- Para RMa, apenas o modelo O2I *low-loss* é aplicável (§7.4.3.1) → `o2i_high_loss_ratio = 0`.
- Distância interna: RMa `d2d_in_max = 10 m`; UMa/UMi 25 m.

### 3.3 Ambientes de teste ITU-R M.2412 (predefinições `imt2020_*`) — conferidos com M.2412-0 Tab. 5

| Preset | Base 38.901 | ISD [m] | h_BS [m] | UEs indoor/outdoor | O2I alta perda | Velocidades | UEs/TRxP | fc (configs) | NF UE / BS |
|---|---|---|---|---|---|---|---|---|---|
| `imt2020_inh_embb` | InH | 20 (12 TRxP em 120×50 m) | 3 | 100 % indoor | — | 3 km/h | 10 | A 4 / B 30 / C 70 GHz | 7 / 10 / 10 dB; 5 / 7 / 7 dB |
| `imt2020_dense_urban_embb` | UMa (macro) | 200 | 25 | 80 % indoor, 20 % in car | **20 %** | 3 km/h indoor, 30 km/h in car | 10 | A 4 / B 30 GHz | 7 / 10 dB; 5 / 7 dB |
| `imt2020_rural_embb` | RMa | 1732 (A, B), 6000 (C, LMLC) | 35 | A, B: 50 % indoor, 50 % in car; C: 40 % indoor, 40 % pedestre outdoor, 20 % in car | 0 % (100 % baixa perda) | A, B: 3 km/h indoor, 120 km/h in car (500 km/h no caso de alta velocidade); C: 3 / 3 / 30 km/h | 10 | A 0.7 / B 4 / C 0.7 GHz | 7 dB; 5 dB |
| `imt2020_uma_mmtc` | UMa | 500 (A), 1732 (B) | 25 | 80 % indoor, 20 % outdoor | 20 % | 3 km/h | 10 (só p/ CDF de SINR) | 0.7 GHz | 7 dB; 5 dB |
| `imt2020_uma_urllc` | UMa | 500 | 25 | **20 % indoor, 80 % outdoor** | 0 % | 3 km/h indoor, **30 km/h outdoor** | 10 (só p/ CDF de SINR) | A 4 / B 0.7 GHz | 7 dB; 5 dB |

(Fonte: ITU-R M.2412-0 (10/2017) §8.3–8.4, Tabela 5 a)–e). O texto do relatório cita "Table 8-2/8-3/8-4", mas as
tabelas impressas são numeradas 5a–5e. **Corrigido** em relação à versão anterior: URLLC tem 80 % de UEs externos e 30 km/h
em ambiente externo (constava 80 % internos e 3 km/h); Dense Urban e mMTC têm 20 % de prédios de alta perda (não 50 %); mMTC usa
10 UEs/TRxP; colunas de O2I e de NF acrescentadas.)

## 4. Equações

### 4.1 Grade hexagonal de sítios

Base do reticulado (sítio vizinho à distância ISD = D):

$$\mathbf a_1 = D\,(1,\,0),\qquad \mathbf a_2 = D\,(\tfrac12,\,\tfrac{\sqrt3}{2}) \tag{D-1}$$

Sítios em coordenadas axiais (q, r) com |q|, |r|, |q+r| ≤ n_rings; posição `p = q·a1 + r·a2`.
Número de sítios: `S = 1 + 3·n_rings·(n_rings+1)` (n_rings=1 → 7, n_rings=2 → 19).
Ordem canônica: sítio 0 = centro; em seguida, o anel 1 em sentido anti-horário a partir do ângulo 0°, depois o anel 2 etc.
(ordem fixa para reprodutibilidade).

Célula (Voronoi) de um sítio: hexágono "pointy-top" de circunraio `R = D/√3`, vértices nos ângulos 30°+60°k.
Com 3 setores de boresight 30°, 150°, 270° (Tab. 7.8-1), o setor k é o losango formado pelo centro do sítio e pelos
vértices nos ângulos `az_k − 60°`, `az_k`, `az_k + 60°` (área = 1/3 do hexágono, ver (D-2)).

$$A_\text{site} = \frac{\sqrt3}{2} D^2,\qquad A_\text{sector} = \frac{A_\text{site}}{3} = \frac{\sqrt3}{6} D^2 \tag{D-2}$$

### 4.2 Wrap-around (19 sítios)

O agrupamento (cluster) de 19 sítios ladrilha o plano com translações do reticulado de índice N = i² + ij + j² = 19 (i=3, j=2):

$$\mathbf w_1 = 3\mathbf a_1 + 2\mathbf a_2 = D\,(4,\ \sqrt3),\qquad \mathbf w_k = R(60°\,(k-1))\,\mathbf w_1,\ k=1..6 \tag{D-3}$$

`|w_k| = √19 · D`. `wrap_offsets = [(0,0), w_1, …, w_6]` (W=7). Para 7 sítios (n_rings=1): N=7, i=2, j=1,
`w_1 = 2a_1 + a_2 = D(2.5, √3/2)`, `|w_1| = √7 D`. Para outros n_rings: N = 3n²+3n+1 com i=n+1, j=n.

Distância com wrap-around (geográfica, obrigatória na Tab. 7.8-1): para cada par (célula c, UE u)

$$k^\* = \arg\min_k \big\| \mathbf x_u - (\mathbf x_c + \mathbf w_k) \big\|_2 ,\qquad
\mathbf x_c^\text{eff} = \mathbf x_c + \mathbf w_{k^\*} \tag{D-4}$$

e todas as grandezas do enlace (d2D, d3D, ângulos LOS, AOD/ZOD) usam `x_c^eff` (§7.5 passo 1, nota: "each wrapping copy
of a BS or site should be treated as a separate BS/site"). A função utilitária
`effective_cell_positions(cell_pos, ue_pos, wrap_offsets) -> (pos_eff[C,U,3], k_star[C,U])` fica em `deployment/geometry.py`
e é usada por `channel/`.

### 4.3 Distâncias (TR 38.901 Fig. 7.4.1-1/2, eq. 7.4-1)

$$d_\text{2D} = \|\mathbf x_u^{xy} - \mathbf x_c^{\text{eff},xy}\|,\quad
d_\text{3D} = \sqrt{d_\text{2D}^2 + (h_\text{BS}-h_\text{UT})^2} \tag{D-5}$$

Para UE interno: `d2D-out = d2D − d2D-in` e `d3D-out + d3D-in = sqrt((d2D-out + d2D-in)² + (h_BS − h_UT)²)` (7.4-1).
Esta especificação apenas fornece `d2d_in`; o cálculo está em `pathloss_los.md` §4.1.

### 4.4 Altura do UE (TR 36.873 Tab. 6-1, referenciada pela TR 38.901 Tab. 7.2-1) — conferido (TR 36.873 V12.7.0 Tab. 6-1; mesma fórmula em M.2412-0 Tab. 5b)

$$h_\text{UT} = 3\,(n_\text{fl} - 1) + 1.5\ \text{m},\quad n_\text{fl} \sim \mathcal U\{1,\dots,N_\text{fl}\},\quad N_\text{fl} \sim \mathcal U\{4,\dots,8\} \tag{D-6}$$

para UEs internos (N_fl sorteado por prédio; como não há prédios explícitos, sorteia-se por UE). UEs externos e em veículo:
h_UT = 1.5 m. Resultado: h_UT ∈ {1.5, 4.5, …, 22.5} m, consistente com a faixa 1.5 ≤ h_UT ≤ 22.5 m da Tab. 7.4.1-1.

Distribuição resultante de n_fl (marginal): P(n_fl = n) = (1/5)·Σ_{N=max(n,4)}^{8} 1/N para n ≤ 8.
Ex.: P(1) = (1/5)(1/4+1/5+1/6+1/7+1/8) = 0.17690; P(8) = (1/5)(1/8) = 0.025.

### 4.5 Distância interna e tipo de prédio (TR 38.901 Tab. 7.4.3-2)

$$d_\text{2D-in} = \min(U_1, U_2),\quad U_{1,2} \sim \mathcal U(0, d_\text{in,max}) \tag{D-7}$$

`o2i_high_loss ~ Bernoulli(o2i_high_loss_ratio)` por UE interno. Para a tabela 7.4.3-3 (<6 GHz, compatibilidade
TR 36.873) `d2D-in ~ U(0,25)` único (não mínimo de dois) — opção `o2i_model="tr36873"`.

Restrição geométrica: impor `d2D-in ≤ d2D` para todos os enlaces (se violada para a célula mais próxima, sortear novamente
d2D-in; decisão de implementação, pois a norma é omissa).

### 4.6 Distribuição (drop) de UEs

`per_cell` (TR 36.873 "3D dropping"; Tab. 7.8-1): para cada célula c, `ue_per_cell` UEs distribuídos uniformemente no losango do setor
(ou no hexágono do sítio se n_sectors=1), por amostragem por rejeição:
1. amostrar um ponto uniforme na caixa delimitadora (bounding box) do losango; aceitar se estiver dentro (teste de ponto em polígono);
2. rejeitar se `d2D < min_d2d` em relação ao **sítio** do setor;
3. repetir até aceitar.

Amostragem direta no losango (mais eficiente, preferida): com vértices O (sítio), P1, P2, P3 (P2 = ponta),
`x = O + u·(P1−O) + v·(P3−O)`, u, v ~ U(0,1) — uniforme, pois o losango é um paralelogramo.

`uniform_area`: U = C·ue_per_cell UEs distribuídos uniformemente na união dos hexágonos, com rejeição por `min_d2d` de **todos** os sítios.

Em seguida, por UE: `indoor ~ Bernoulli(indoor_ratio)`; se o UE não for interno, `in_car ~ Bernoulli(in_car_ratio/(1−indoor_ratio))`
(fração global igual a `in_car_ratio`); altura (D-6); `d2d_in` (D-7); `o2i_high_loss`.

### 4.7 InH-Office (TR 38.901 Tab. 7.2-2, Fig. 7.2-1)

Área x ∈ [−60, 60] m, y ∈ [−25, 25] m, altura 3 m. 12 sítios em grade 6×2 com ISD 20 m:

$$x_s \in \{-50,-30,-10,10,30,50\},\quad y_s \in \{-10, 10\},\quad h_\text{BS} = 3\ \text{m} \tag{D-8}$$

UEs distribuídos uniformemente na sala (min d2D = 0), h_UT = 1 m, `indoor=False` (no modelo InH, os UEs já são internos; O2I não se aplica).
Setorização: a Tab. 7.8-1 lista 3 setores (30°,150°,270°) também para o escritório interno na calibração de larga escala;
padrão `n_sectors=3` com inclinação elétrica de 110° em `antenna` (Tab. 7.8-1). Sem wrap-around.
Distribuição: `per_cell`, com a área da célula = célula de Voronoi retangular de 20×25 m do sítio, dividida em 3 setores angulares
(alternativa simples: distribuição `uniform_area` de U = 12·n_sectors·ue_per_cell UEs na sala — padrão para InH).

### 4.8 PPP

Número de sítios `S ~ Poisson(λ·A)` (λ em sítios/m², A = área do retângulo); posições uniformes i.i.d.;
azimutes dos setores: `θ_0 ~ U(0,360°)` por sítio + {0, 120°, 240°} (ou fixo 30/150/270 se `random_orientation=False`).
Garantir S ≥ 1 (se 0, sortear novamente e registrar). Wrap-around toroidal retangular opcional: `wrap_offsets` =
{(i·Lx, j·Ly) : i, j ∈ {−1,0,1}} (W=9). UEs: `uniform_area` no retângulo, ou PPP de UEs com densidade λ_UE.

## 5. Algoritmo (`place`)

1. Validar a configuração (pydantic) e resolver a predefinição.
2. Gerar sítios (§4.1/4.7/4.8/explicit); gerar células: `cell_pos = site_pos` repetido por setor com z = h_BS;
   `cell_azimuth`, `cell_downtilt`, `cell_site`.
3. Calcular `wrap_offsets` (§4.2) se `wrap_around`.
4. Distribuição de UEs (§4.6) usando um `rng` dedicado (`rng = rngs["deployment"]`), na ordem: posições xy → indoor/in_car →
   andar/altura → d2d_in → tipo de prédio. A ordem dos sorteios é parte do contrato (reprodutibilidade).
5. Montar o `DeploymentResult` e retornar a tupla.

Complexidade: O(C·ue_per_cell) com rejeição; nenhum laço Python por UE no caminho crítico (vetorizar a rejeição em lotes).

## 6. Casos de teste (testes de contrato `testing/deployment.py`)

| # | Teste | Esperado |
|---|---|---|
| T1 | hex n_rings=2, n_sectors=3 | S=19, C=57; sítio 0 em (0,0); `cell_azimuth[0:3] = [30,150,270]` |
| T2 | distâncias entre sítios vizinhos (ISD=500) | mínimo de ‖p_i − p_j‖ = 500.000 m (tol 1e-9); 6 vizinhos do sítio 0 |
| T3 | sítio mais distante (n_rings=2) | max ‖p_s‖ = 2·D = 1000 m (anel 2 em direção a1) ; segundo tipo do anel 2: √3·D = 866.03 m |
| T4 | wrap offsets (ISD 500) | ‖w_k‖ = √19·500 = 2179.45 m, ângulo de w_1 = atan2(√3,4) = 23.413°; Σ w_k = 0 |
| T5 | ladrilhamento | para 10⁴ pontos uniformes em um disco de raio 3D, a imagem mais próxima pela (D-4) cai dentro da união dos 19 hexágonos (100 %) |
| T6 | invariância por wrap | UE em (x,y) e em (x,y)+w_1 produzem os mesmos d2D mínimos por célula (tol 1e-9) |
| T7 | área do setor | fração de 10⁶ pontos uniformes no hexágono do sítio que caem em cada losango = 1/3 ± 0.002 |
| T8 | `min_d2d` | nenhum UE com d2D ao sítio < 35 m (UMa) / 10 m (UMi) |
| T9 | fração de UEs internos | U = 57·10·50 (28 500): fração interna = 0.80 ± 0.008 (≈3σ) |
| T10 | alturas (D-6) | conjunto de valores ⊂ {1.5, 4.5, …, 22.5}; P(h=1.5 \| indoor) = 0.1769 ± 0.01; P(h=22.5 \| indoor) = 0.025 ± 0.005; E[h \| indoor] = 9.0 m ± 0.15 (ver nota) |
| T11 | d2D-in (D-7), d_max=25 | E[min(U1,U2)] = d_max/3 = 8.333 m ± 0.15; P(d2D-in ≤ 12.5) = 1 − 0.25 = 0.75 ± 0.01 |
| T12 | InH | 12 sítios exatamente nas posições (D-8); todos UEs em [−60,60]×[−25,25], z=1 m |
| T13 | PPP | média de S em 2000 realizações = λA ± 3·sqrt(λA/2000); teste de dispersão (variância/média ≈ 1 ± 0.1) |
| T14 | reprodutibilidade | mesma semente → arrays idênticos bit a bit; sementes diferentes → posições diferentes |
| T15 | uniformidade no setor | teste χ² em grade 10×10 sobre coordenadas (u,v) do losango, p > 0.001 |

Nota T10: E[n_fl] = E_N[(N+1)/2] com N ~ U{4..8} → E[N] = 6 → E[n_fl] = 3.5, logo E[h_UT | indoor] = 3·2.5 + 1.5 = 9.0 m.
(a linha acima deve usar 9.0 m ± 0.15; o valor 6.75 é incorreto e está riscado). P(h=1.5) = 0.17690 conforme §4.4.

## 7. Referências

1. 3GPP TR 38.901 v17.0.0 (2022-03), "Study on channel model for frequencies from 0.5 to 100 GHz", §7.1, §7.2
   (Tab. 7.2-1, 7.2-2, 7.2-3), §7.4.3 (Tab. 7.4.3-2, 7.4.3-3), §7.5 passos 1–2, §7.8 (Tab. 7.8-1).
2. 3GPP TR 36.873 v12.7.0, "Study on 3D channel model for LTE", Tab. 6-1 (altura do UE interno, 3D dropping) — conferido.
3. ITU-R Report M.2412-0 (10/2017), "Guidelines for evaluation of radio interface technologies for IMT-2020", §8.3–8.4, Tab. 5a–5e — conferido.
4. M. Haenggi, *Stochastic Geometry for Wireless Networks*, Cambridge Univ. Press, 2012, cap. 2 (PPP).
