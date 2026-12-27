# Especificação — Calibração e validação (TR 38.901 §7.8 e ITU-R M.2412)

Status: especificação para implementação (clean-room). Fontes: 3GPP TR 38.901 v17.0.0 §7.8 (Tab. 7.8-1 a 7.8-5);
contribuições 3GPP R1-165974 (resultados de calibração de grande escala), R1-165975 (calibração completa),
R1-1700990 (componentes adicionais) — **curvas de referência não incluídas aqui; devem ser obtidas do servidor público
do 3GPP: `tsg_ran/WG1_RL1/TSGR1_85/Docs/R1-165974.zip`, `TSGR1_85/Docs/R1-165975.zip` e
`TSGR1_AH/NR_AH_1701/Docs/R1-1700990.zip`. As CDFs das empresas são fornecidas em planilhas `.xlsx` anexas; portanto, não é
necessário digitalizá-las** (conferido); ITU-R M.2412-0 e M.2410-0.

## 1. Propósito

Definir as campanhas, métricas, procedimentos de pós-processamento e critérios de aceitação com que o VektorRAN
valida os componentes de canal (`deployment`, `los`, `pathloss`, `shadowing`, `antenna`, `fading`) e, depois, o
sistema completo. Uma campanha aprovada eleva os componentes a `status: validated` no `ComponentCard`.

Três níveis:
1. **Testes unitários/numéricos** (cada especificação, seção "Casos de teste") — determinísticos.
2. **Calibração 3GPP** (este documento §3–5): CDFs comparadas às curvas de referência das empresas do 3GPP.
3. **Avaliação IMT-2020** (§6): métricas de M.2412/M.2410 em nível de sistema (depende de PHY/MAC).

## 2. Interface (ferramenta de calibração)

Não se trata de um `kind` de componente, mas de um pacote `vektorran.calibration` com um comando de linha de comando (CLI):
```
vektor calibrate <campaign> [--drops N] [--seed S] [--out dir]
campaigns: 38901_large_scale_{uma,umi,inh}_{6,30,70}ghz, 38901_full_{uma,umi,inh}_{6,30,60,70}ghz[_cfg1|_cfg2],
           38901_o2_absorption, 38901_large_bw_array, 38901_spatial_consistency
```
Saída: `xarray.Dataset` com amostras por UE (perda de acoplamento, geometria, DS, ASD, ZSD, ASA, ZSA, valores singulares), CDFs
empíricas, relatório (`report.html`/`.md`) com as curvas de referência sobrepostas e veredito por métrica.
As curvas de referência ficam em `calibration/reference/<campaign>/<metric>.csv` (colunas `x, cdf, source`).

## 3. Calibração de grande escala (TR 38.901 §7.8.1, Tab. 7.8-1)

### 3.1 Configuração (Tab. 7.8-1)

| Parâmetro | Valor |
|---|---|
| Cenários | UMa, UMi-Street Canyon, Indoor-office (open office) |
| Setorização | 3 setores por sítio: 30°, 150°, 270° |
| Antena BS | M_g = N_g = 1; (M, N, P) = (10, 1, 1), d_V = 0.5λ |
| Mapeamento | os 10 elementos → 1 porta CRS |
| Downtilt elétrico | 102° (UMa, UMi), 110° (indoor) |
| Virtualização | precodificação DFT conforme TR 36.897 com panning e tilting (= pesos (A-12) de `antenna.md`) |
| Potência BS | 6 GHz: 44 dBm (UMi), 49 dBm (UMa); 30 e 70 GHz: 35 dBm (UMa, UMi); indoor: 24 dBm (todas) |
| Banda | 20 MHz (6 GHz); 100 MHz (30 e 70 GHz) |
| Antena UT | 1 elemento, polarização vertical, isotrópico |
| Margem de handover | 0 dB |
| Distribuição UT | TR 36.873 para UMa/UMi (3D dropping); uniforme em ambiente interno, d2D mín. 0 m |
| Associação | por perda de percurso considerando o ângulo LOS (isto é, perda de acoplamento incluindo o ganho de antena na direção LOS) |
| Figura de ruído UT | 9 dB |
| Desvanecimento em pequena escala | não modelado |
| O2I | 50 % low-loss, 50 % high-loss |
| fc | 6, 30, 70 GHz |
| Wrap-around | geográfico (obrigatório); radio distance (opcional) |
| Métricas | (1) perda de acoplamento (coupling loss) da célula servidora; (2) geometria (geometry, com e sem ruído branco) |

Demais parâmetros de cenário: `deployment.md` §3.2 (ISD 500/200 m, h_BS 25/10/3 m, 80 % de usuários internos, UE a 3 km/h).

### 3.2 Definições das métricas

Para o UE u e a célula c (sem desvanecimento em pequena escala):
$$CL_{c,u}\,[\text{dB}] = PL_{c,u} + L_{\text{O2I},u} - SF_{c,u} - G_{\text{BS},c}(\theta_{\text{LOS,ZOD}},\phi_{\text{LOS,AOD}}) - G_{\text{UT}} \tag{C-1}$$
(CL positiva = perda; G em dBi obtido por `antenna.gain_db` com pesos de tilt; G_UT = 0 dBi.)
Célula servidora: $c^\*(u) = \arg\min_c CL_{c,u}$ (margem 0 dB) — métrica (1) = CDF de $CL_{c^\*,u}$.
Potência recebida: $P_{c,u} = P_\text{tx,c} - CL_{c,u}$ [dBm], P_tx = potência total da célula (Tab. 7.8-1).
Ruído: $N = -174 + 10\log_{10}B + NF$ [dBm] (20 MHz: −91.99 dBm; 100 MHz: −85.00 dBm).
Geometria (SINR de banda larga no DL, com todas as células transmitindo à potência plena):
$$G_u = \frac{P_{c^\*,u}}{\sum_{c\ne c^\*}P_{c,u} + N}\ \text{(com ruído)},\qquad G_u^\text{SIR} = \frac{P_{c^\*,u}}{\sum_{c\ne c^\*}P_{c,u}}\ \text{(sem ruído)} \tag{C-2}$$
(somas em escala linear, sobre todas as C células com as imagens de wrap-around mais próximas.)

### 3.3 Procedimento
1. Para cada campanha: N_drops ≥ 20 realizações (sementes independentes), 10 UEs por célula (57 células → 570 UEs/realização;
   ≥ 11 400 amostras/métrica). Conferido: R1-165974/R1-165975 e a TR 38.901 §7.8 não fixam o número de realizações
   (cada empresa escolheu o seu); portanto, o valor acima é uma decisão de projeto.
2. Por realização: `deployment.place` → LOS → perda de percurso (UMa: sorteio de h_E) → O2I → sombreamento (sem LSPs acoplados) →
   ganhos de antena → CL, geometria.
3. Agregar todas as amostras; CDF empírica; percentis 5, 10, 50, 90, 95.

### 3.4 Critérios de aceitação (decisão de projeto)
Conferido: o 3GPP não define critério numérico de aprovação. R1-165974/R1-165975 apenas sobrepõem as CDFs de
19 empresas. O critério abaixo foi definido neste projeto.
Para cada métrica: seja $\bar F_\text{ref}^{-1}(p)$ a média das curvas das empresas e $s(p)$ a dispersão entre elas no
percentil p. Aceitar se, para p ∈ {0.05, 0.10, 0.50, 0.90, 0.95}:
$$|F_\text{VR}^{-1}(p) - \bar F_\text{ref}^{-1}(p)| \le \max(1\ \text{dB},\ 2s(p)) \tag{C-3}$$
e distância de Kolmogorov–Smirnov (KS) entre as CDFs ≤ 0.05. Falha em ≥ 1 percentil → relatório de diagnóstico (comparar as submétricas:
fração LOS, fração de usuários internos, CL por estado).

### 3.5 Verificações determinísticas de consistência (antes das curvas)

UMa 6 GHz, UE externo (outdoor) em LOS no azimute de boresight do setor, h_UT = 1.5 m, sem SF/O2I, antena da Tab. 7.8-1
(θ_ZOD = 90° + atan(23.5/d2D); G_BS por `antenna.md` (A-13)):

| d2D [m] | θ_ZOD [°] | PL_LOS [dB] | G_BS [dBi] | CL [dB] |
|---|---|---|---|---|
| 50 | 115.174 | 81.89 | −5.651 | 87.54 |
| 100 | 103.225 | 87.82 | 17.349 | 70.47 |
| 200 | 96.702 | 94.25 | 14.696 | 79.56 |
| 300 | 94.479 | 98.09 | 10.824 | 87.26 |
| 500 | 92.691 | 102.95 | 5.216 | 97.74 |

(d'_BP a 6 GHz, h_E = 1: 960 m. Ilustra o efeito do lóbulo vertical estreito da coluna de 10 elementos.)

Propriedades qualitativas esperadas (verificação automática):
- geometria com ruído ≤ SIR para todo UE;
- 30/70 GHz: CL maior (≈ +20log10(30/6) = +13.98 dB na perda de percurso LOS em d < d'_BP) e geometria dominada pelo ruído
  (P_tx 35 dBm e N = −85 dBm);
- fração de UEs servidos por célula ≈ 1/57 (± 20 %, o que confirma o funcionamento do wrap-around);
- fração LOS média (UEs externos) coerente com ∫Pr_LOS sobre a distribuição de distâncias.

## 4. Calibração completa (TR 38.901 §7.8.2, Tab. 7.8-2)

### 4.1 Configuração (além da Tab. 7.8-1)

| Parâmetro | Valor |
|---|---|
| fc / banda | 6 GHz / 20 MHz; 30, 60, 70 GHz / 100 MHz |
| Potência BS | 6 GHz: 44 dBm (UMi), 49 dBm (UMa); 30/60/70 GHz: 35 dBm (UMa/UMi); indoor 24 dBm |
| Antena BS config. 1 | M = 4, N = 4, P = 2, M_g = 1, N_g = 2, d_H = d_V = 0.5λ, d_g,H = d_g,V = 2.5λ; X-pol ±45°; métricas 1), 2), 3) |
| Mapeamento config. 1 | todos os 16 elementos de cada polarização de cada painel → 1 porta CRS; panning (0,0)°; mesmos downtilts da Tab. 7.8-1 |
| Antena BS config. 2 | M_g = N_g = 1, M = N = 2, P = 1; cada elemento = 1 porta CRS; métricas 1), 2), 4) |
| Antena UT | M_g = N_g = 1, M = N = 1, P = 2, X-pol (0°/+90°), diagrama isotrópico |
| Associação | RSRP (fórmula) da porta CRS 0 |
| Polarização | modelo 2 (TR 36.873) = `pol_model=2` |
| Orientação UT | Ω_UT,α ~ U[0°, 360°], Ω_UT,β = 90°, Ω_UT,γ = 0° (conferido na Tab. 7.8-2 da V17.0.0; aplicar literalmente por meio da rotação do §7.1.3, sem reinterpretação) |

### 4.2 Métricas (Tab. 7.8-2)
1) Perda de acoplamento da célula servidora (C-1, mas com RSRP: média de |H|² sobre portas/RBs da porta 0, incluindo o desvanecimento);
2) SIR de banda larga antes do receptor, sem ruído: $\sum$ potências médias por célula, como (C-2) sem N;
3) CDF de DS e de AS (ASD, ZSD, ASA, ZSA) da célula servidora, **definição circular da TR 25.996 Anexo A**:
   **Definição usada: TR 25.996 Anexo A** (exigida pela Tab. 7.8-2): valor rms ponderado pela potência de
   $\theta_{n,m}(\Delta)=\bmod(\phi_{n,m}+\Delta+\pi,2\pi)-\pi$, minimizado no deslocamento Δ. É a métrica principal de
   `validation/calibrate_full.py`. A forma da eq. (A-1) da TR 38.901, abaixo, é mantida apenas como coluna de diagnóstico
   `*_circ_*`, porque superestima a cauda superior do ASA (ver `docs/validation.md`). TR 25.996 Anexo A
   (P_{n,m} normalizadas para soma 1):
$$\mu_\theta(\Delta)=\sum_{n,m}P_{n,m}\,\theta_{n,m}(\Delta),\qquad
AS=\min_{\Delta}\sqrt{\sum_{n,m}P_{n,m}\big(\bmod(\theta_{n,m}(\Delta)-\mu_\theta(\Delta)+\pi,2\pi)-\pi\big)^2} \tag{C-4}$$
   e as formas de diagnóstico:
$$AS_{A\text{-}1} = \sqrt{-2\ln\left|\frac{\sum_{n,m}P_{n,m}e^{j\phi_{n,m}}}{\sum_{n,m}P_{n,m}}\right|}\ [\text{rad}],\qquad
DS = \sqrt{\frac{\sum_p P_p\tau_p^2}{\sum_p P_p} - \left(\frac{\sum_p P_p\tau_p}{\sum_p P_p}\right)^2} \tag{C-4b}$$
   (P_{n,m} = potência do raio; em LOS inclui o raio LOS com K_R/(K_R+1) e os NLOS escalados por 1/(K_R+1);
   DS sobre os caminhos de (F-15/F-17) de `fading.md`.)
4) CDF (em 10log10) do maior e do menor valor singular por PRB (autovalores da matriz de covariância média no PRB,
   $\mathbf R_\text{PRB} = \frac{1}{N_{sc}}\sum_{k\in\text{PRB}}\mathbf H_k^H\mathbf H_k$), e da razão entre eles, na
   célula servidora, em t = 0 (config. 2: H de 2×4 com UT X-pol).

### 4.3 Procedimento e aceitação
Como nos §3.3–3.4, com `fading=stochastic_38901` e LSPs acoplados (`shadowing=lsp_coupled`). Tolerância de (C-3) para DS
e AS: comparar em log10 — |Δ log10| ≤ max(0.05, 2s).

## 5. Componentes adicionais (TR 38.901 §7.8.3, Tab. 7.8-3/4/5) — fase 2

| Campanha | Cenário / fc | Antena BS | Métricas |
|---|---|---|---|
| Absorção O2 (Tab. 7.8-3) | UMi, 60 GHz | M=4, N=4, P=2, M_g=1, N_g=2, 0.5λ / 2.5λ | CDF CL; SINR de banda larga (RSRP porta 0); CDF DS |
| Banda larga / arranjo grande (Tab. 7.8-4) | UMi, 30 GHz, 2 GHz de banda | M=8, N=8, P=2, M_g=1, N_g=4, 0.5λ / 4λ; N_MPC = 40 raios | CDF CL; SINR de banda larga; CDF do maior valor singular por PRB |
| Consistência espacial (Tab. 7.8-5) | UMi, 30 GHz | M=4, N=4, P=2, N_g=2 | Config1 (UEs internos, 1º andar, estáticos, pares por faixa de distância 1/2/10 m): CL, SINR, correlação de atraso e AOA do 3º cluster, correlação do estado LOS, correlação da resposta (subportadora 1, porta 0); Config2 (UEs externos, 30 km/h, direção aleatória): CL, SINR, CDFs das taxas médias de variação (desvio-padrão por 100 ms) de potência, atraso [ns] e AOA [°] do 3º cluster |

Coeficiente de correlação (Tab. 7.8-5 nota 1): real
$\rho = \frac{E[XY]-E[X]E[Y]}{\sqrt{E[X^2]-E[X]^2}\sqrt{E[Y^2]-E[Y]^2}}$; complexo
$\rho = \left|\frac{E[XY^\*]-E[X]E[Y]^\*}{\sqrt{E[XX^\*]-E[X]E[X]^\*}\sqrt{E[YY^\*]-E[Y]E[Y]^\*}}\right|$. (C-5)

## 6. Avaliação IMT-2020 (ITU-R M.2412 / M.2410) — valores conferidos (M.2410-0 Tab. 1 e 2; M.2412-0 Tab. 5)

Ambientes: `deployment.md` §3.3. Métricas em nível de sistema (M.2410 §4; procedimentos M.2412 §7):
- Eficiência espectral média por TRxP: $SE_\text{avg} = \frac{\sum_u R_u}{N_\text{TRxP}\cdot W}$ [bit/s/Hz/TRxP] (R_u = bits
  corretamente recebidos por UE / tempo total).
- Eficiência espectral do usuário no 5º percentil: percentil 5 da CDF de $R_u/W$ [bit/s/Hz].
- Capacidade de tráfego por área: $SE_\text{avg}\cdot W\cdot \rho_\text{TRxP}$ [bit/s/m²].
- Requisitos mínimos de M.2410 (full buffer), DL/UL: média InH 9 / 6.75, Dense Urban 7.8 / 5.4, Rural 3.3 / 1.6
  bit/s/Hz/TRxP; 5º percentil InH 0.3 / 0.21, Dense Urban 0.225 / 0.15, Rural 0.12 / 0.045 bit/s/Hz — conferido
  (M.2410-0 §4.4 Tab. 1 e §4.5 Tab. 2). O requisito Dense Urban aplica-se à camada macro. O 5º percentil Rural não se aplica à
  configuração LMLC. A média Rural deve ser atingida na config. C (ISD 6000 m) e em uma das configurações com ISD 1732 m
  (M.2412-0 §8.4).
- Referência cruzada de resultados: 3GPP TR 37.910 (auto-avaliação 5G NR para IMT-2020) — usar como faixa de
  plausibilidade (não como critério de aprovação do canal).

## 7. Casos de teste (da própria ferramenta)

| # | Teste | Esperado |
|---|---|---|
| T1 | ruído | B = 20 MHz, NF = 9 → N = −91.990 dBm; 100 MHz → −85.000 dBm |
| T2 | CL determinístico | tabela §3.5 (±0.01 dB) |
| T3 | geometria, exemplo simples com 2 células | P_serv = −60 dBm, 1 interferente −70 dBm, N = −91.99 → G = 9.973 dB; SIR = 10.000 dB |
| T4 | AS circular | 2 raios de potência igual em ±10° → AS = √(−2 ln cos 10°) = 0.17498 rad = 10.026°; raio único → 0 |
| T5 | DS | 2 caminhos iguais em 0 e 100 ns → 50 ns; TDL-A normalizado → 1.0001 (unidade) |
| T6 | CDF/percentis | para amostras U(0,1) de tamanho 10⁵: p50 = 0.5 ± 0.005 |
| T7 | correlação (C-5) | X = Y → 1; X, Y independentes (10⁵) → \|ρ\| < 0.01 |
| T8 | valores singulares por PRB | H = I₂ → maior = menor = 0 dB, razão 0 dB; H = diag(2,1) → 6.02 dB, 0 dB, 6.02 dB |
| T9 | reprodutibilidade | `vektor calibrate` com a mesma semente → CDFs idênticas; registro de procedência (config resolvida, versões, sementes, hash) |

## 8. Referências
1. 3GPP TR 38.901 v17.0.0 (ETSI TR 138 901 V17.0.0, 2022-04), §7.8.1–7.8.3, Tab. 7.8-1 a 7.8-5; Anexo A.
2. 3GPP R1-165974, Samsung, "E-mail discussion summary of the large scale calibration", RAN1#85, Nanjing, maio 2016
   (anexo `Phase1Calibration_v42_CMCC.xlsx`) — conferido (a versão anterior desta especificação indicava RAN1#86).
3. 3GPP R1-165975, Samsung, "E-mail discussion summary of the full scale calibration", RAN1#85, Nanjing, maio 2016
   (anexos `Phase2Config1Calibration_v35_CMCC.xlsx`, `Phase2Config2Calibration_v28_CMCC.xlsx`) — conferido.
4. 3GPP R1-1700990, Samsung, "e-mail discussion summary [87-35] on additional feature calibration", RAN1 NR Ad-Hoc#1,
   Spokane, jan. 2017 (anexos `Phase3*.xlsx`: bloqueio, banda larga/array grande, absorção de oxigênio, consistência
   espacial) — conferido.
5. 3GPP TR 25.996 (definição circular do espalhamento angular).
6. 3GPP TR 36.873 v12.7.0 (3D dropping); TR 36.897 (virtualização).
7. ITU-R Report M.2412-0 (10/2017), "Guidelines for evaluation of radio interface technologies for IMT-2020";
   ITU-R Report M.2410-0 (11/2017), "Minimum requirements related to technical performance for IMT-2020 radio
   interface(s)" — conferido.
8. 3GPP TR 37.910 V16.1.0 (ETSI TR 137 910 V16.1.0, 2020-11), "Study on self evaluation towards IMT-2020
   submission" — conferido.
