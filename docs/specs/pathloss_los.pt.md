# Especificação — `pathloss`, `los` e perda O2I (TR 38.901 §7.4)

Status: especificação para implementação (clean-room). Fonte primária: 3GPP TR 38.901 v17.0.0 (ETSI TR 138 901
V17.0.0, 2022-04), §7.4.1 (Tab. 7.4.1-1), §7.4.2 (Tab. 7.4.2-1), §7.4.3 (eq. 7.4-2 a 7.4-4, Tab. 7.4.3-1/2/3),
§7.6.3.3. Todos os valores numéricos dos casos de teste foram calculados com as equações abaixo (script de referência
independente; tolerância de comparação ±0,01 dB).

## 1. Propósito

Calcular, para cada enlace (célula c, UE u):
1. a probabilidade de LOS e o estado LOS/NLOS sorteado (`kind="los"`);
2. a perda de percurso básica PL_b [dB] para os cenários UMa, UMi-Street Canyon, RMa, InH-Office (`kind="pathloss"`);
3. a perda O2I (prédio ou carro) por UE;
4. o desvio-padrão do sombreamento (shadow fading) aplicável (usado por `shadowing`).

Fora do escopo: sombreamento (ver `shadowing.md`), ganhos de antena (`antenna.md`), InF (pode ser acrescentado posteriormente,
seguindo a mesma estrutura), absorção de oxigênio (§7.6.1), bloqueio (§7.6.4).

## 2. Interface

### 2.1 `kind = "los"`
```
p_los(d2d_out[C,U], h_ut[U], **kw) -> prob[C,U]          # float64 em [0,1]
sample(prob[C,U], rng, site_of_cell[C]) -> los[C,U]      # bool
```
- `d2d_out`: distância 2D externa (= d2D para UEs externos; d2D − d2D-in para internos), em m. A opção
  `indoor_plos_distance: d2d` (parâmetro de todo componente LOS da TR 38.901, padrão `d2d_out`) faz o motor passar o
  d2D inteiro também para UEs internos, como faz o ns-3 / 5G-LENA (afasta-se da Tab. 7.4.2-1; para comparações entre
  simuladores). Com a opção de implantação `o2i_draw: link`, o d2D-in, e portanto o d2D-out, é por enlace [C,U].
- Sorteio (TR 38.901 §7.5 passo 2): "propagation conditions for different BS-UT links are uncorrelated" →
  uma U(0,1) por (sítio, UE); **células colocalizadas (mesmo sítio) compartilham o estado** (mesmo raio físico; decisão
  coerente com "LSPs for links from co-sited sectors to a UT are the same", §7.5 passo 4). `los = U < prob`.
- Modo espacialmente consistente (§7.6.3.3): `U` provém de um campo uniforme correlacionado (gerado por `shadowing`,
  pelo método de `shadowing.md` §4 e transformado pela Φ(·) da normal), com distância de correlação da Tab. 7.6.3.1-2
  (RMa 60 m, UMi 50 m, UMa 50 m, Indoor 10 m).

### 2.2 `kind = "pathloss"`
```
compute(d2d[C,U], d3d[C,U], h_bs[C], h_ut[U], fc_ghz, los[C,U], *, rng=None,
        indoor=None[U], d2d_in=None[U], o2i_high_loss=None[U], in_car=None[U]) -> pl_db[C,U]
sigma_sf_db(d2d[C,U], los[C,U], indoor[U]) -> sigma[C,U]
o2i_loss_db(fc_ghz, d2d_in[U], o2i_high_loss[U], in_car[U], indoor[U], rng) -> L_o2i[U]
```
- `d2d`, `d3d`: distâncias totais (com wrap-around já aplicado — `deployment.md` §4.2), m.
- `pl_db = PL_b + L_O2I` (o termo O2I por UE é somado a todas as células do UE). Sombreamento NÃO incluído.
- `rng` necessário apenas para UMa (sorteio de h_E por enlace) e para a parte aleatória da O2I.
- Saídas float64, dB, positivas.

Classes registradas: `uma`, `uma_optional`, `umi`, `umi_optional`, `rma`, `inh_office`, `inh_office_optional`,
`free_space`. Cada uma tem um `ComponentCard` (faixas de validade abaixo).

## 3. Parâmetros

| Parâmetro | Valor padrão | Faixa | Unidade | Fonte |
|---|---|---|---|---|
| `fc_ghz` | 3.5 | 0.5–100 (RMa: 0.5–30) | GHz | Tab. 7.4.1-1 nota 5 |
| `h_bs` UMa / UMi / RMa / InH | 25 / 10 / 35 / 3 | UMa/UMi: — ; RMa 10–150 | m | Tab. 7.4.1-1, 7.2-1/2/3 |
| `h_ut` | 1.5 | UMa/UMi 1.5–22.5; RMa 1–10 | m | Tab. 7.4.1-1 |
| `h` (RMa altura média de prédios) | 5 | 5–50 | m | Tab. 7.4.1-1 |
| `W` (RMa largura média de rua) | 20 | 5–50 | m | Tab. 7.4.1-1 |
| `c` | 3.0·10⁸ | — | m/s | Tab. 7.4.1-1 nota 1 |
| `h_E` UMi | 1.0 | — | m | nota 1 |
| `d2d_min` | 10 (UMa/UMi/RMa) | — | m | faixa de aplicabilidade |
| `d3d_min` InH | 1 | — | m | Tab. 7.4.1-1 |
| `d2d_max` | 5000 (UMa, UMi, RMa NLOS); 10000 (RMa LOS); InH d3D 150 | — | m | Tab. 7.4.1-1 |
| `inh_variant` | `mixed` | `mixed`, `open` | — | Tab. 7.4.2-1 |
| `o2i_model` | `38901` | `38901`, `tr36873` | — | Tab. 7.4.3-2 / 7.4.3-3 |
| `car_mu`, `car_sigma` | 9, 5 (opcional µ=20 vidro metalizado) | — | dB | §7.4.3.2 |
| `use_optional_nlos` | false | bool | — | Tab. 7.4.1-1 ("Optional") |

Convenções: na Tab. 7.4.1-1, **fc é dado em GHz** (normalizado por 1 GHz) e as distâncias, em m (nota 6); no ponto de quebra (breakpoint),
**fc é dado em Hz** (notas 1 e 5). Implementação: `fc_hz = fc_ghz·1e9` apenas no ponto de quebra.

## 4. Equações

### 4.1 Distâncias (Fig. 7.4.1-1/2, eq. 7.4-1)

$$d_\text{3D} = \sqrt{d_\text{2D}^2 + (h_\text{BS}-h_\text{UT})^2} \tag{P-1}$$

UE interno: `d2D-out = d2D − d2D-in`, e PL_b é avaliado com `d3D-out + d3D-in` (eq. 7.4-2), que por (7.4-1) é igual a
$\sqrt{(d_\text{2D-out}+d_\text{2D-in})^2 + (h_\text{BS}-h_\text{UT})^2} = d_\text{3D}$ total. Portanto, PL_b usa o d3D
total e o d2D total; **a probabilidade de LOS usa d2D-out** (Tab. 7.4.2-1).

Tratamento fora da faixa (decisão de implementação): `d2D ← max(d2D, d2d_min)` antes de qualquer cálculo
(recalcular d3D); acima de `d2d_max`, extrapolar a fórmula e contar as ocorrências em um aviso único por realização.

### 4.2 Pontos de quebra (breakpoints)

UMa/UMi (nota 1):
$$d'_\text{BP} = \frac{4\,h'_\text{BS}\,h'_\text{UT}\,f_c}{c},\quad h'_\text{BS}=h_\text{BS}-h_E,\ h'_\text{UT}=h_\text{UT}-h_E \tag{P-2}$$

RMa (nota 5):
$$d_\text{BP} = \frac{2\pi\,h_\text{BS}\,h_\text{UT}\,f_c}{c} \tag{P-3}$$

Altura efetiva do ambiente h_E:
- UMi: h_E = 1.0 m.
- UMa: h_E = 1 m com probabilidade $1/(1+C(d_\text{2D},h_\text{UT}))$; caso contrário, h_E ~ uniforme discreta em
  {12, 15, …, h_UT − 1.5} m, com

$$C(d_\text{2D},h_\text{UT}) = \begin{cases}0, & h_\text{UT} < 13\,\text{m}\\ \left(\frac{h_\text{UT}-13}{10}\right)^{1.5} g(d_\text{2D}), & 13 \le h_\text{UT} \le 23\,\text{m}\end{cases} \tag{P-4}$$

$$g(d_\text{2D}) = \begin{cases}0, & d_\text{2D}\le 18\,\text{m}\\ \frac54\left(\frac{d_\text{2D}}{100}\right)^3 \exp\!\left(-\frac{d_\text{2D}}{150}\right), & d_\text{2D} > 18\,\text{m}\end{cases} \tag{P-5}$$

h_E é sorteado **independentemente por enlace (sítio, UE)** (nota 1: "needs to be independently determined for every link
between BS sites and UTs"); setores colocalizados usam o mesmo h_E. Se o conjunto {12, 15, …} ∩ (−∞, h_UT−1.5] for vazio,
usa-se h_E = 1 (decisão de implementação). Com alturas discretas da `deployment` (1.5 + 3k), h_UT = 13.5 → {12}; 22.5 → {12,15,18,21}.

### 4.3 UMa (Tab. 7.4.1-1)

LOS, 10 m ≤ d2D ≤ 5 km:
$$PL_1 = 28.0 + 22\log_{10}(d_\text{3D}) + 20\log_{10}(f_c) \tag{P-6}$$
$$PL_2 = 28.0 + 40\log_{10}(d_\text{3D}) + 20\log_{10}(f_c) - 9\log_{10}\!\big((d'_\text{BP})^2 + (h_\text{BS}-h_\text{UT})^2\big) \tag{P-7}$$
$$PL_\text{UMa-LOS} = \begin{cases}PL_1, & 10\,\text{m}\le d_\text{2D}\le d'_\text{BP}\\ PL_2, & d'_\text{BP} < d_\text{2D}\le 5\,\text{km}\end{cases},\quad \sigma_\text{SF}=4\ \text{dB}$$

NLOS:
$$PL'_\text{UMa-NLOS} = 13.54 + 39.08\log_{10}(d_\text{3D}) + 20\log_{10}(f_c) - 0.6\,(h_\text{UT}-1.5) \tag{P-8}$$
$$PL_\text{UMa-NLOS} = \max(PL_\text{UMa-LOS},\ PL'_\text{UMa-NLOS}),\quad \sigma_\text{SF} = 6\ \text{dB}$$

Opcional NLOS: $PL = 32.4 + 20\log_{10}(f_c) + 30\log_{10}(d_\text{3D})$, σ_SF = 7.8 dB. (P-9)

### 4.4 UMi-Street Canyon (Tab. 7.4.1-1)

LOS:
$$PL_1 = 32.4 + 21\log_{10}(d_\text{3D}) + 20\log_{10}(f_c) \tag{P-10}$$
$$PL_2 = 32.4 + 40\log_{10}(d_\text{3D}) + 20\log_{10}(f_c) - 9.5\log_{10}\!\big((d'_\text{BP})^2 + (h_\text{BS}-h_\text{UT})^2\big) \tag{P-11}$$
mesma comutação em d'_BP que na UMa; σ_SF = 4 dB.

NLOS:
$$PL'_\text{UMi-NLOS} = 35.3\log_{10}(d_\text{3D}) + 22.4 + 21.3\log_{10}(f_c) - 0.3\,(h_\text{UT}-1.5) \tag{P-12}$$
$$PL_\text{UMi-NLOS} = \max(PL_\text{UMi-LOS},\ PL'_\text{UMi-NLOS}),\quad \sigma_\text{SF} = 7.82\ \text{dB}$$

Opcional NLOS: $PL = 32.4 + 20\log_{10}(f_c) + 31.9\log_{10}(d_\text{3D})$, σ_SF = 8.2 dB. (P-13)

### 4.5 RMa (Tab. 7.4.1-1)

LOS:
$$PL_1(d) = 20\log_{10}\!\left(\frac{40\pi\,d\,f_c}{3}\right) + \min(0.03h^{1.72},10)\log_{10}(d) - \min(0.044h^{1.72},14.77) + 0.002\log_{10}(h)\,d \tag{P-14}$$
$$PL_2 = PL_1(d_\text{BP}) + 40\log_{10}\!\left(\frac{d_\text{3D}}{d_\text{BP}}\right) \tag{P-15}$$
$$PL_\text{RMa-LOS} = \begin{cases}PL_1(d_\text{3D}), & 10\,\text{m}\le d_\text{2D}\le d_\text{BP}, & \sigma_\text{SF}=4\\ PL_2, & d_\text{BP} < d_\text{2D}\le 10\,\text{km}, & \sigma_\text{SF}=6\end{cases}$$

Decisão (conferida com a TR 38.901 V17.0.0 Tab. 7.4.1-1): em (P-15), a norma escreve PL1(d_BP) e d3D/d_BP; PL1 é avaliado diretamente com d = d_BP (leitura
literal). A alternativa (PL1 em d3D correspondente a d2D = d_BP) difere < 0,01 dB nos casos de teste.

NLOS, 10 m ≤ d2D ≤ 5 km:
$$\begin{aligned}PL'_\text{RMa-NLOS} =\ & 161.04 - 7.1\log_{10}(W) + 7.5\log_{10}(h) - \big(24.37 - 3.7(h/h_\text{BS})^2\big)\log_{10}(h_\text{BS})\\ & + \big(43.42 - 3.1\log_{10}(h_\text{BS})\big)\big(\log_{10}(d_\text{3D}) - 3\big) + 20\log_{10}(f_c) - \big(3.2(\log_{10}(11.75h_\text{UT}))^2 - 4.97\big)\end{aligned} \tag{P-16}$$
$$PL_\text{RMa-NLOS} = \max(PL_\text{RMa-LOS},\ PL'_\text{RMa-NLOS}),\quad \sigma_\text{SF}=8\ \text{dB}$$

### 4.6 InH-Office (Tab. 7.4.1-1), 1 m ≤ d3D ≤ 150 m

$$PL_\text{InH-LOS} = 32.4 + 17.3\log_{10}(d_\text{3D}) + 20\log_{10}(f_c),\quad \sigma_\text{SF}=3 \tag{P-17}$$
$$PL'_\text{InH-NLOS} = 38.3\log_{10}(d_\text{3D}) + 17.30 + 24.9\log_{10}(f_c),\quad PL_\text{InH-NLOS}=\max(PL_\text{InH-LOS}, PL'_\text{InH-NLOS}),\quad \sigma_\text{SF}=8.03 \tag{P-18}$$

Opcional NLOS: $PL = 32.4 + 20\log_{10}(f_c) + 31.9\log_{10}(d_\text{3D})$, σ_SF = 8.29 dB. (P-19)

### 4.7 Espaço livre (referência, não 3GPP)
$$FSPL = 20\log_{10}\!\left(\frac{4\pi d_\text{3D} f_c}{c}\right) = 32.45 + 20\log_{10}(f_c[\text{GHz}]) + 20\log_{10}(d_\text{3D}[\text{m}]) \tag{P-20}$$

### 4.8 Probabilidade de LOS (Tab. 7.4.2-1)

RMa:
$$Pr_\text{LOS} = \begin{cases}1, & d_\text{2D-out}\le 10\\ \exp\!\left(-\frac{d_\text{2D-out}-10}{1000}\right), & d_\text{2D-out} > 10\end{cases} \tag{P-21}$$

UMi-Street Canyon:
$$Pr_\text{LOS} = \begin{cases}1, & d_\text{2D-out}\le 18\\ \frac{18}{d_\text{2D-out}} + \exp\!\left(-\frac{d_\text{2D-out}}{36}\right)\left(1-\frac{18}{d_\text{2D-out}}\right), & d_\text{2D-out} > 18\end{cases} \tag{P-22}$$

UMa:
$$Pr_\text{LOS} = \left[\frac{18}{d_\text{2D-out}} + \exp\!\left(-\frac{d_\text{2D-out}}{63}\right)\left(1-\frac{18}{d_\text{2D-out}}\right)\right]\left(1 + C'(h_\text{UT})\,\frac54\left(\frac{d_\text{2D-out}}{100}\right)^3 \exp\!\left(-\frac{d_\text{2D-out}}{150}\right)\right),\ d_\text{2D-out}>18;\quad 1\ \text{caso contrário} \tag{P-23}$$
$$C'(h_\text{UT}) = \begin{cases}0, & h_\text{UT}\le 13\\ \left(\frac{h_\text{UT}-13}{10}\right)^{1.5}, & 13 < h_\text{UT}\le 23\end{cases}$$

InH-Mixed office:
$$Pr_\text{LOS} = \begin{cases}1, & d_\text{2D-in}\le 1.2\\ \exp\!\left(-\frac{d_\text{2D-in}-1.2}{4.7}\right), & 1.2 < d_\text{2D-in} < 6.5\\ \exp\!\left(-\frac{d_\text{2D-in}-6.5}{32.6}\right)\cdot 0.32, & d_\text{2D-in}\ge 6.5\end{cases} \tag{P-24}$$

InH-Open office:
$$Pr_\text{LOS} = \begin{cases}1, & d_\text{2D-in}\le 5\\ \exp\!\left(-\frac{d_\text{2D-in}-5}{70.8}\right), & 5 < d_\text{2D-in}\le 49\\ \exp\!\left(-\frac{d_\text{2D-in}-49}{211.7}\right)\cdot 0.54, & d_\text{2D-in} > 49\end{cases} \tag{P-25}$$

(Para InH, "d2D-in" na Tab. 7.4.2-1 é a distância 2D BS-UT dentro do prédio, isto é, o d2D do enlace.)
Nota da tabela: derivada para alturas de antena de 3 m (interno), 10 m (UMi) e 25 m (UMa).

Soft LOS (opcional, §7.6.3.3, eq. 7.6-18/19): $LOS_\text{soft} = \frac12 + \frac1\pi\arctan\!\big(20\,(G + F(d))/\lambda\big)$,
$F(d) = \sqrt2\,\mathrm{erf}^{-1}(2Pr_\text{LOS}(d)-1)$, G gaussiano espacialmente consistente — constantes conferidas
(lidas do objeto de equação da fonte Word da TR 38.901 V17.0.0, `38901-h00.docx`, eq. 7.6-18:
$LOS_\text{soft} = \tfrac12 + \tfrac1\pi\arctan\!\big(\tfrac{20}{\lambda}\,(G+F(d))\big)$, λ = comprimento de onda; a
constante é 20 e λ entra com expoente 1).

### 4.9 Perda O2I em prédio (§7.4.3.1, eq. 7.4-2, 7.4-3)

$$PL = PL_b + PL_\text{tw} + PL_\text{in} + \mathcal N(0, \sigma_P^2) \tag{P-26}$$
$$PL_\text{tw} = PL_\text{npi} - 10\log_{10}\sum_{i=1}^N p_i\,10^{-L_{\text{material},i}/10} \tag{P-27}$$

Materiais (Tab. 7.4.3-1, f em GHz):

| Material | Perda [dB] |
|---|---|
| Vidro multicamada padrão | L_glass = 2 + 0.2 f |
| Vidro IRR (metalizado) | L_IIRglass = 23 + 0.3 f |
| Concreto | L_concrete = 5 + 4 f |
| Madeira | L_wood = 4.85 + 0.12 f |

Modelos (Tab. 7.4.3-2), com PL_npi = 5 dB:

| Modelo | PL_tw [dB] | PL_in [dB] | σ_P [dB] |
|---|---|---|---|
| Low-loss | 5 − 10log10(0.3·10^(−L_glass/10) + 0.7·10^(−L_concrete/10)) | 0.5·d2D-in | 4.4 |
| High-loss | 5 − 10log10(0.7·10^(−L_IIRglass/10) + 0.3·10^(−L_concrete/10)) | 0.5·d2D-in | 6.5 |

- Aplicabilidade: low-loss e high-loss para UMa/UMi; apenas low-loss para RMa (§7.4.3.1).
- A O2I é gerada por UE ("UT-specifically") e **somada à realização de SF em dB** (§7.4.3.1).
- Tab. 7.4.3-3 (compatibilidade TR 36.873, UMa/UMi, < 6 GHz, `o2i_model="tr36873"`): PL_tw = 20 dB, PL_in = 0.5·d2D-in
  (d2D-in ~ U(0,25) único), σ_P = 0 dB, e σ_SF = 7 dB substitui o valor da Tab. 7.4.1-1.

### 4.10 Perda O2I em carro (§7.4.3.2, eq. 7.4-4)
$$PL = PL_b + \mathcal N(\mu, \sigma_P^2),\quad \mu = 9\ \text{dB},\ \sigma_P = 5\ \text{dB}\ (\mu=20\ \text{opcional, janelas metalizadas}) \tag{P-28}$$
por UE; válida em 0.6–60 GHz.

### 4.11 Desvio-padrão de SF a reportar (`sigma_sf_db`)
Tab. 7.4.1-1: UMa 4/6 (LOS/NLOS); UMi 4/7.82; RMa LOS 4 (d2D ≤ d_BP) ou 6 (d2D > d_BP), NLOS 8; InH 3/8.03;
opcionais 7.8 (UMa), 8.2 (UMi), 8.29 (InH). Para UEs **O2I** em UMa/UMi, a Tab. 7.5-6 fornece σ_SF = 7 dB (coluna O2I) e,
para RMa O2I, 8 dB — esses valores devem ser usados para todo UE com `indoor=True` (exceto InH), tanto no modo apenas de larga escala quanto com o
modelo de desvanecimento estocástico.

**Decisão (fecha o item 44 da [Conferência com as normas](../standards_check.pt.md))**. A TR 38.901 V17.0.0 não define um
σ_SF separado "apenas de larga escala" para enlaces O2I; a questão, portanto, é qual das suas duas tabelas se aplica. Raciocínio:
(1) o §7.4.3.1 soma a perda de penetração O2I à perda de percurso externa básica PL_b e estabelece que a parte aleatória O2I
é gerada por UT e somada à realização do SF — o SF continua sendo um único termo log-normal por enlace, e não existe um "SF do
trecho externo" separado; (2) o SF é um parâmetro de larga escala, e o único σ_SF que a TR dá para um enlace O2I é a
coluna O2I da Tab. 7.5-6 (UMa/UMi 7 dB, RMa 8 dB); a Tab. 7.4.1-1 é indexada por LOS/NLOS de um UT externo e não tem
entrada O2I; (3) a opção O2I compatível com a TR 36.873 (Tab. 7.4.3-3) substitui explicitamente o σ_SF da
Tab. 7.4.1-1 por 7 dB para UTs O2I, ou seja, a própria TR nunca usa o σ LOS/NLOS externo para um UT interno; (4) o
gerador, na prática, já fazia isso: os kinds de sombreamento (`shadowing/spatial`, `shadowing/iid`) sorteiam UEs O2I com
o σ da Tab. 7.5-6, e apenas a função auxiliar de relatório `pathloss.sigma_sf_db` usava a Tab. 7.4.1-1 por padrão. Essa função auxiliar
agora usa por padrão o valor da Tab. 7.5-6 (`o2i_sigma_from_lsp: true`; `false` mantém o comportamento antigo). O
motor não chama essa função; portanto, nenhum resultado de simulação muda. Os TDocs de calibração (R1-165974/-165975) não
informam o valor usado por cada empresa; assim, as CDFs das empresas não permitem ir além desta leitura da TR.
σ_SF corresponde apenas ao sombreamento: a parte aleatória da perda de penetração O2I (σ_P = 4,4 dB baixa perda, 6,5 dB alta
perda, Tab. 7.4.3-2; 5 dB em carro, §7.4.3.2) é sorteada separadamente por `o2i_loss_db`; assim, o espalhamento log-normal
total de um enlace O2I é √(σ_SF² + σ_P²) (p.ex. UMa baixa perda √(7² + 4,4²) ≈ 8,3 dB). A opção `o2i_model: tr36873`
(σ_SF = 7 dB, Tab. 7.4.3-3) vale apenas para UMa/UMi; para RMa e InH, a função auxiliar a ignora (RMa: Tab. 7.5-6, InH:
Tab. 7.4.1-1).

## 5. Algoritmo

1. Componente `los`: calcular `d2d_out = d2d − d2d_in·indoor`; `prob = p_los(d2d_out, h_ut)`; sortear por (sítio, UE).
2. `pathloss.compute`:
   a. limitação das distâncias (§4.1);
   b. (UMa) sortear h_E por (sítio, UE): `u ~ U(0,1)`; se `u < 1/(1+C)` → 1; caso contrário, escolha uniforme no conjunto;
   c. ponto de quebra (P-2/P-3) vetorizado `[C,U]`;
   d. PL_LOS em todos os enlaces; PL'_NLOS; `pl = where(los, PL_LOS, max(PL_LOS, PL'_NLOS))`;
   e. somar `o2i_loss_db` (por UE, replicado em C).
3. Tudo vetorizado em `[C,U]` (sem laços Python).

## 6. Casos de teste numéricos

Condições padrão: UE externo, h_E = 1 m (UMa), salvo indicação em contrário; d2D em m; valores em dB.

### 6.1 UMi-Street Canyon (h_BS = 10, h_UT = 1.5)

d'_BP: 3.5 GHz → 210.00 m; 28 GHz → 1680.00 m.

| d2D | LOS 3.5 GHz | NLOS 3.5 GHz | LOS 28 GHz | NLOS 28 GHz |
|---|---|---|---|---|
| 10 | 66.76 | 73.46 | 84.82 | 92.69 |
| 20 | 71.36 | 81.19 | 89.42 | 100.42 |
| 50 | 79.09 | 94.18 | 97.15 | 113.42 |
| 100 | 85.31 | 104.64 | 103.38 | 123.88 |
| 200 | 91.61 | 115.23 | 109.67 | 134.46 |
| 300 | 98.24 | 121.44 | 113.37 | 140.67 |
| 500 | 107.11 | 129.26 | 118.02 | 148.50 |
| 700 | 112.96 | 134.42 | 121.09 | 153.66 |
| 1000 | 119.15 | 139.89 | 124.34 | 159.13 |
| 2000 | 131.19 | 150.52 | 132.10 | 169.75 |
| 5000 | 147.11 | 164.56 | 148.02 | 183.80 |

UMi h_UT = 7.5 m, 3.5 GHz (d'_BP = 2730 m): d2D 50/200/500 → LOS 78.97 / 91.60 / 99.96; NLOS 92.18 / 113.42 / 127.46.

### 6.2 UMa (h_BS = 25, h_UT = 1.5, h_E = 1)

d'_BP: 3.5 GHz → 560.00 m; 28 GHz → 4480.00 m.

| d2D | LOS 3.5 GHz | NLOS 3.5 GHz | LOS 28 GHz | NLOS 28 GHz |
|---|---|---|---|---|
| 10 | 69.84 | 79.42 | 87.90 | 97.48 |
| 20 | 71.65 | 82.63 | 89.71 | 100.69 |
| 50 | 77.21 | 92.51 | 95.27 | 110.57 |
| 100 | 83.14 | 103.04 | 101.20 | 121.10 |
| 200 | 89.57 | 114.46 | 107.63 | 132.52 |
| 300 | 93.41 | 121.28 | 111.47 | 139.34 |
| 500 | 98.27 | 129.92 | 116.33 | 147.98 |
| 700 | 103.22 | 135.62 | 119.54 | 153.68 |
| 1000 | 109.41 | 141.67 | 122.95 | 159.73 |
| 2000 | 121.45 | 153.43 | 129.57 | 171.49 |
| 5000 | 137.37 | 168.98 | 139.18 | 187.04 |

UMa h_UT = 22.5, h_E = 12 (determinístico para teste), 3.5 GHz: d'_BP = 6370 m; d2D 50/200/500 → LOS 76.27 / 89.50 /
98.26; NLOS 78.24 / 101.75 / 117.30.

### 6.3 C(d2D, h_UT) e P(h_E = 1) (P-4, P-5)

| h_UT | d2D | C | P(h_E=1) |
|---|---|---|---|
| ≤13 | qualquer | 0 | 1 |
| 16.5 | 10 | 0 | 1 |
| 16.5 | 50 | 0.0232 | 0.9773 |
| 16.5 | 100 | 0.1329 | 0.8827 |
| 16.5 | 200 | 0.5458 | 0.6469 |
| 16.5 | 450 | 1.1743 | 0.4599 |
| 16.5 | 1000 | 0.3294 | 0.7522 |
| 22.5 | 50 | 0.1037 | 0.9061 |
| 22.5 | 100 | 0.5942 | 0.6273 |
| 22.5 | 200 | 2.4408 | 0.2906 |
| 22.5 | 450 | 5.2511 | 0.1600 |
| 22.5 | 1000 | 1.4730 | 0.4044 |

Teste estatístico: h_UT = 22.5, d2D = 200, 10⁵ sorteios → fração h_E=1 = 0.2906 ± 0.005; demais igualmente divididos
entre {12,15,18,21} (0.1774 cada ± 0.005).

### 6.4 RMa (h_BS = 35, h_UT = 1.5, h = 5, W = 20)

d_BP: 0.7 GHz → 769.69 m; 3.5 GHz → 3848.45 m.

| d2D | LOS 0.7 GHz | NLOS 0.7 GHz | LOS 3.5 GHz | NLOS 3.5 GHz |
|---|---|---|---|---|
| 10 | 60.30 | 60.30 | 74.28 | 74.28 |
| 20 | 61.28 | 62.01 | 75.26 | 75.99 |
| 50 | 65.17 | 69.28 | 79.15 | 83.26 |
| 100 | 70.22 | 78.69 | 84.20 | 92.67 |
| 200 | 76.17 | 89.66 | 90.15 | 103.64 |
| 300 | 79.85 | 96.34 | 93.83 | 110.32 |
| 500 | 84.63 | 104.84 | 98.61 | 118.82 |
| 700 | 87.89 | 110.47 | 101.87 | 124.45 |
| 1000 | 93.38 | 116.44 | 105.46 | 130.42 |
| 2000 | 105.42 | 128.07 | 113.02 | 142.05 |
| 5000 | 121.33 | 143.44 | 125.97 | 157.42 |

(Em d2D = 10 m, PL'_NLOS = 60.17 / 74.15 < PL_LOS → max retorna o LOS — testa o `max`.)

### 6.5 InH-Office (d3D em m)

| d3D | LOS 3.5 GHz | NLOS 3.5 GHz | LOS 28 GHz | NLOS 28 GHz |
|---|---|---|---|---|
| 1 | 43.28 | 43.28 | 61.34 | 61.34 |
| 2 | 48.49 | 48.49 | 66.55 | 66.55 |
| 5 | 55.37 | 57.62 | 73.44 | 80.10 |
| 10 | 60.58 | 69.15 | 78.64 | 91.63 |
| 20 | 65.79 | 80.68 | 83.85 | 103.16 |
| 30 | 68.84 | 87.42 | 86.90 | 109.91 |
| 50 | 72.67 | 95.92 | 90.74 | 118.40 |
| 80 | 76.20 | 103.74 | 94.27 | 126.22 |
| 100 | 77.88 | 107.45 | 95.94 | 129.93 |
| 150 | 80.93 | 114.19 | 98.99 | 136.68 |

### 6.6 Probabilidade de LOS

| d2D-out | UMi | RMa | UMa h_UT=1.5 | UMa h_UT=16.5 | UMa h_UT=22.5 |
|---|---|---|---|---|---|
| 5 | 1 | 1 | 1 | 1 | 1 |
| 10 | 1 | 1 | 1 | 1 | 1 |
| 18 | 1 | 0.9920 | 1 | 1 | 1 |
| 20 | 0.9574 | 0.9900 | 0.9728 | 0.9746 | 0.9807 |
| 30 | 0.7738 | 0.9802 | 0.8485 | 0.8533 | 0.8702 |
| 50 | 0.5196 | 0.9608 | 0.6494 | 0.6645 | 0.7167 |
| 100 | 0.2310 | 0.9139 | 0.3477 | 0.3939 | 0.5543 |
| 200 | 0.0935 | 0.8270 | 0.1280 | 0.1979 | 0.4406 |
| 300 | 0.0602 | 0.7483 | 0.0680 | 0.1324 | 0.3558 |
| 500 | 0.0360 | 0.6126 | 0.0363 | 0.0783 | 0.2239 |
| 1000 | 0.0180 | 0.3716 | 0.0180 | 0.0239 | 0.0445 |
| 2000 | 0.0090 | 0.1367 | 0.0090 | 0.0090 | 0.0091 |

C'(16.5) = 0.20706; C'(22.5) = 0.92595.

| d2D (InH) | Mixed office | Open office |
|---|---|---|
| 0.5 | 1 | 1 |
| 1.2 | 1 | 1 |
| 2 | 0.8435 | 1 |
| 5 | 0.4455 | 1 |
| 6.5 | 0.3200 | 0.9790 |
| 10 | 0.2874 | 0.9318 |
| 20 | 0.2115 | 0.8091 |
| 49 | 0.0869 | 0.5372 |
| 50 | 0.0843 | 0.5375 |
| 80 | 0.0336 | 0.4664 |
| 100 | 0.0182 | 0.4244 |

(Observe a descontinuidade do open office em 49 m: 0.5372 → 0.54 — característica da norma, não um defeito.)

Teste estatístico do sorteio: UMi, 10⁵ enlaces em d2D = 50 m → fração LOS = 0.5196 ± 0.005.

### 6.7 O2I

PL_tw (determinístico):

| fc [GHz] | Low-loss | High-loss |
|---|---|---|
| 0.7 | 10.237 | 17.747 |
| 3.5 | 12.698 | 26.850 |
| 6 | 13.402 | 30.693 |
| 28 | 17.829 | 37.949 |
| 70 | 26.229 | 50.549 |

Exemplos: 3.5 GHz, low-loss, d2D-in = 5 m → PL_tw + PL_in = 15.198 dB (média); high-loss, d2D-in = 10 m → 31.850 dB.
Estatística: 10⁵ UEs low-loss com d2D-in fixo = 0 → média 12.698 ± 0.03, desvio 4.4 ± 0.03. Carro: média 9.0 ± 0.04,
desvio 5.0 ± 0.04. `tr36873`: PL_tw + PL_in com d2D-in ~ U(0,25) → média 26.25 dB, desvio 3.608 dB (= 0.5·25/√12).

### 6.8 Propriedades (testes baseados em propriedades)
- PL_NLOS ≥ PL_LOS sempre (por construção do max).
- PL_LOS contínuo em d'_BP para UMa/UMi (|PL1 − PL2| < 0.01 dB em d2D = d'_BP; ex.: UMa 3.5 GHz → 99.35 dB,
  UMi 3.5 GHz → 92.06 dB, UMa 28 GHz → 137.27 dB, UMi 28 GHz → 129.07 dB) e estritamente crescente em d2D.
- RMa LOS é contínuo em d_BP (P-15) — diferença < 0,05 dB entre d_BP−ε e d_BP+ε.
- Pr_LOS ∈ [0,1], não crescente em d2D para UMi/RMa/InH.

## 7. Referências
1. 3GPP TR 38.901 v17.0.0 (ETSI TR 138 901 V17.0.0, 2022-04): §7.4.1 Tab. 7.4.1-1 e notas 1–6; §7.4.2 Tab. 7.4.2-1;
   §7.4.3 eq. 7.4-1 a 7.4-4, Tab. 7.4.3-1/2/3; §7.5 passos 2–3; §7.6.3.3 eq. 7.6-18/19; Tab. 7.5-6 (σ_SF O2I);
   Tab. 7.6.3.1-2.
2. 3GPP TR 36.873 v12.7.0 (compatibilidade O2I < 6 GHz).
