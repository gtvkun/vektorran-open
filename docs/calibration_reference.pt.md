# Dados de referência e resultados de calibração

Números de referência públicos usados por `scripts/calibrate.py` e `tests/calibration/`
(especificação: [calibration](specs/calibration.pt.md)). Todo valor abaixo vem de um documento
público citado ao lado. Nenhum código ou dado de outro simulador foi usado.

Versões, seções e links oficiais de download de todas as normas usadas aqui, e os valores de referência em CSV com a fonte: [Normas usadas](standards.pt.md) e `validation/reference/`.

## 1. Calibração de larga escala da TR 38.901 §7.8.1 (3GPP R1-165974)

**Fonte.** 3GPP TSG RAN WG1 #85 (Nanjing, maio de 2016), **R1-165974**, Samsung, *"E-mail
discussion summary of the large scale calibration"* (discussão por e-mail [85-19]). Tem como anexo
`Phase1Calibration_v42_CMCC.xlsx` com os resultados de 21 empresas (20 para InH). Download público:
<https://www.3gpp.org/ftp/tsg_ran/WG1_RL1/TSGR1_85/Docs/R1-165974.zip>. A TR 38.901 §7.8.1
(V16.1.0 em diante) cita essa contribuição como referência da calibração de larga escala (feita
com a TR 38.900 V14.0.0).

**Conteúdo.** Uma planilha por {UMa, UMi-Street Canyon, Indoor-office} × {6, 30, 70} GHz. Para cada
empresa ela dá o valor x da CDF empírica em 0, 1, …, 100 % de:

| métrica (arquivo) | definição (calibration.md) |
|---|---|
| `coupling_gain_db` | −(perda de acoplamento) da célula servidora, eq. (C-1): G_BS − PL − L_O2I + SF |
| `geometry_sinr_db` | geometria com ruído branco, eq. (C-2) |
| `geometry_sir_db` | geometria sem ruído, eq. (C-2) |

**Arquivo de dados.** `tests/calibration/r1_165974_large_scale.csv` (formato próprio). Para cada
(scenario, fc_ghz, metric, percentil 0..100) guarda a média entre empresas (`mean`), o desvio
(`std`, ddof = 1), `min`, `max` e `n` (número de empresas). Só essas estatísticas são guardadas,
não as curvas por empresa. `scripts/calibrate_extract_r1_165974.py` regenera o arquivo a partir da
planilha (só biblioteca padrão; execute com `python -I`, a planilha é entrada externa).

Valores de referência (média ± desvio entre empresas, dB), percentis 5 / 50 / 95:

| campanha | ganho de acoplamento | SINR de geometria | SIR de geometria |
|---|---|---|---|
| UMa 6 GHz | −150.4±1.5 / −120.3±1.3 / −86.0±0.9 | −9.5±1.4 / 5.8±0.3 / 24.7±0.3 | −1.0±0.2 / 8.5±0.3 / 25.5±0.2 |
| UMa 30 GHz | −172.0±1.6 / −140.1±1.3 / −102.0±1.1 | −51.7±1.6 / −19.8±1.4 / 12.8±1.0 | −1.0±0.2 / 8.6±0.3 / 25.6±0.2 |
| UMa 70 GHz | −191.4±1.7 / −156.6±1.4 / −110.7±1.1 | −71.1±1.8 / −36.3±1.5 / 6.5±0.9 | −0.9±0.2 / 8.5±0.3 / 25.6±0.2 |
| UMi 6 GHz | −142.3±1.3 / −112.2±1.5 / −74.8±0.8 | −7.0±1.2 / 5.5±0.5 / 23.9±0.4 | −1.7±0.1 / 7.3±0.3 / 24.9±0.3 |
| UMi 30 GHz | −164.6±1.4 / −132.4±1.5 / −89.3±0.8 | −44.4±1.5 / −12.2±1.6 / 17.5±0.7 | −1.6±0.1 / 7.5±0.3 / 24.9±0.3 |
| UMi 70 GHz | −184.2±1.6 / −149.1±1.7 / −96.8±0.6 | −64.0±1.6 / −28.8±1.9 / 14.4±0.6 | −1.6±0.1 / 7.5±0.3 / 25.0±0.3 |
| InH 6 GHz | −71.1±0.3 / −59.3±0.4 / −45.0±0.4 | −4.4±0.1 / 3.0±0.3 / 17.9±0.3 | ≈ SINR (limitada por interferência) |
| InH 30 GHz | −85.0±0.3 / −73.3±0.4 / −59.1±0.5 | −4.3±0.1 / 3.1±0.3 / 18.0±0.3 | ≈ SINR |
| InH 70 GHz | −92.4±0.3 / −80.7±0.3 / −66.4±0.3 | −4.3±0.1 / 3.1±0.3 / 18.0±0.3 | ≈ SINR |

**Configuração (Tab. 7.8-1, como em `scripts/calibrate.py`).**
- UMa/UMi: 19 sítios × 3 setores com wrap-around, 10 UEs por setor, 80 % internos (andares da
  TR 36.873), O2I 50 % baixa perda / 50 % alta perda.
- InH: 12 sítios × 3 setores, UEs uniformes, **escritório aberto** (probabilidade LOS eq. P-25; o
  padrão de escritório misto de `los/tr38901` dá ganho de acoplamento 5–11 dB menor e falha).
- Antena da BS: coluna 10×1 (d_V = 0,5λ), inclinação elétrica (tilt) de 102° (UMa/UMi) ou 110° (InH).
  Potência: 49 / 44 dBm em 6 GHz (UMa / UMi), 35 dBm em 30/70 GHz, 24 dBm em InH. Banda:
  20 MHz em 6 GHz, 100 MHz acima.
- UE: isotrópico, NF 9 dB. Sem desvanecimento rápido. Célula servidora = maior ganho de
  acoplamento (margem 0 dB).
- 20 realizações, ou drops (11 400 UEs em UMa/UMi, 7 200 em InH).

**Aceitação (calibration.md C-3).** |Δ(p)| ≤ max(1 dB, 2·s(p)) em p = 5, 10, 50, 90, 95 %, e
distância KS ≤ 0,05 até a CDF média de referência (linear por partes pelos percentis médios de
1..99 %).

### 1.1 Resultados (VektorRAN, 20 realizações, semente 1): **as 9 campanhas passam**

Δ = VR − média da referência (dB) em p5 / p50 / p95. O maior |Δ| nos cinco percentis e a
distância KS estão nas duas últimas colunas.

| campanha | Δ ganho de acoplamento | Δ SINR | Δ SIR | máx \|Δ\| (tol) | máx KS |
|---|---|---|---|---|---|
| UMa 6 | +0.2 / +0.3 / +0.2 | −0.1 / −0.3 / −0.2 | −0.5 / −0.6 / −0.1 | 0.6 (1.0) | 0.030 |
| UMa 30 | +0.1 / +0.3 / +0.2 | −0.2 / +0.1 / +0.2 | −0.5 / −0.7 / −0.1 | 0.8 (2.4) | 0.032 |
| UMa 70 | +0.1 / +0.3 / −0.5 | −0.2 / −0.0 / −0.3 | −0.5 / −0.6 / −0.1 | 0.6 (1.0) | 0.032 |
| UMi 6 | +0.0 / +0.6 / +0.4 | −0.1 / −0.3 / −0.1 | −0.3 / −0.6 / −0.2 | 0.9 (2.0) | 0.027 |
| UMi 30 | +0.1 / +0.7 / +0.2 | −0.2 / +0.4 / −0.3 | −0.3 / −0.7 / −0.2 | 0.7 (1.0) | 0.030 |
| UMi 70 | +0.1 / +0.6 / −0.2 | −0.2 / +0.3 / −0.6 | −0.3 / −0.6 / −0.2 | 0.6 (1.0) | 0.030 |
| InH 6 | +0.2 / +0.2 / +0.3 | −0.0 / −0.0 / +0.3 | −0.0 / −0.0 / +0.3 | 0.3 (1.0) | 0.012 |
| InH 30 | +0.2 / +0.2 / +0.4 | −0.1 / −0.1 / +0.3 | −0.0 / −0.1 / +0.3 | 0.4 (1.0) | 0.010 |
| InH 70 | +0.1 / +0.2 / +0.3 | −0.0 / −0.1 / +0.3 | −0.0 / −0.1 / +0.3 | 0.3 (1.0) | 0.010 |

Observação: a SIR de UMa/UMi fica cerca de 0,5–0,7 dB abaixo da média da referência em torno da
mediana. Está dentro da tolerância, mas é sistemático. Fica dentro da dispersão das 21 empresas
(UMa 6 GHz p50: mínimo da referência 7,80 dB, nosso 7,90 dB) e não muda com nenhuma escolha de
modelagem conforme a Tab. 7.8-1 que testamos (método de sorteio das posições dos UEs, granularidade de LOS e SF,
correlação de SF entre sítios); só variantes fora da norma que mudam a interferência o movem. O
estudo de sensibilidade está em [Validação](validation.pt.md), §3.

Para reproduzir: `python scripts/calibrate.py` (cerca de 1 min por campanha) ou
`VEKTORRAN_SLOW=1 pytest tests/calibration`. Os testes rápidos de `tests/calibration` (arquivo de
referência, ruído T1, auxiliar de comparação, uma execução UMa com uma realização) são sempre executados.

### 1.2 Calibração completa da TR 38.901 §7.8.2 (3GPP R1-165975)

**Fonte.** 3GPP TSG RAN WG1 #85 (Nanjing, maio de 2016), **R1-165975**, Samsung, *"E-mail
discussion summary of the full scale calibration"* (discussão por e-mail [85-20], 19 empresas).
Download público:
<https://www.3gpp.org/ftp/email_discussions/RAN1/Archives/RAN1_ChM_Calibration/R1-165975.zip>
(23,2 MB), anexos `Phase2Config1Calibration_v35_CMCC.xlsx` (antena da BS configuração 1) e
`Phase2Config2Calibration_v28_CMCC.xlsx` (configuração 2). Uma planilha por cenário/frequência
(UMi, UMa, InH × 6/30/60/70 GHz); por empresa, o valor x da CDF em 0..100 % de: perda de
acoplamento (dada como ganho de acoplamento, dB), SIR de banda larga (dB) e, na configuração 1, DS
(ns) e ASD/ZSD/ASA/ZSA (graus); na configuração 2, 10log10 do 1º e do 2º valor singular e da razão
entre eles. Empresas por planilha: 19 (UMa/UMi), 16 (InH; 5 a 60 GHz); algumas métricas têm 18.

**Redução.** `python -I scripts/calibrate_extract_r1_165975.py <config1.xlsx> <config2.xlsx>
tests/calibration/r1_165975_full.csv` (só biblioteca padrão; as planilhas são tratadas como dados
não confiáveis, sem macros). Colunas de saída: scenario, fc_ghz, config, metric, percentile, mean,
std (ddof 1), min, max, n. DS/AS são convertidos para log10(s)/log10(graus) por empresa antes da
média. Resultados e aprovação/reprovação: [Validação](validation.pt.md), §2.

**Versão dos parâmetros.** As campanhas de 2016 usaram a TR 38.900 V14.0.0 (arquivo do 3GPP
`Specs/archive/38_series/38.900/38900-e00.zip`, de 2016-06), cuja coluna O2I de UMa/UMi (ASA/ZSA de
cluster e correlações cruzadas) e toda a coluna InH-Office (estatísticas dos LSPs, fator K, ZSD,
correlações cruzadas, parâmetros de cluster; perda de percurso e probabilidade de LOS são iguais)
diferem das tabelas da TR 38.901 V17; o VektorRAN a oferece como
`table_version: "2016"`, só para calibração (ver [Validação](validation.pt.md), §2.1). Os
espalhamentos angulares da §7.8.2 usam a definição do Anexo A da TR 25.996 (arquivo do 3GPP
`Specs/archive/25_series/25.996/`).

**Configuração e resultados (resumo).** Tab. 7.8-2 sobre a Tab. 7.8-1: configuração 1 (4×4×2
X-pol, 2 painéis, porta 0 = 16 elementos +45° com a inclinação (downtilt) da larga escala) ou configuração 2
(2×2 vertical, uma porta por elemento); UE X-pol 0°/90° isotrópico, Ω_UT,α aleatório,
Ω_UT,β = 90°, Ω_UT,γ = 0° (aplicado só no script de calibração, ver [Validação](validation.pt.md),
§2.1); célula servidora pelo RSRP da porta 0; 60 GHz usa a configuração de 30/70 GHz (100 MHz,
35 dBm). As 24 campanhas foram executadas (10–20 realizações). Modelo padrão: UMa/UMi passam ganho de
acoplamento, SIR, ASD e ZSD a 6/30/60/70 GHz, e os valores singulares exceto σ2, que falha no KS por
pouco em UMa 6 GHz (0,060), UMi 6 GHz (0,057) e UMi 70 GHz (0,055) com os percentis dentro da
tolerância; DS/ASA/ZSA precisam do conjunto de parâmetros de 2016 com SF do ganho de acoplamento
independente (nesse caso, o ZSA em UMi falha no KS, 0,053–0,062, e a SIR de UMa 70 GHz falha no KS, 0,052);
InH passa o ganho de acoplamento, exceto InH 30 GHz configuração 1 (pior |Δ|/tol 1,07), mas não os
espalhamentos angulares; com a coluna InH da TR 38.900 V14.0.0 e SF do ganho de acoplamento
independente passam ganho de acoplamento, SIR, DS, ASD, ASA e ZSD de InH (falhas só de KS: DS a
60 GHz, ZSD a 60/70 GHz), o ZSA fica 0,04–0,07 dex abaixo (percentis dentro da tolerância, KS
0,14–0,25) e σ2, σ1/σ2
falham no KS na configuração 2. Tabelas
completas: [Validação](validation.pt.md), §2.

## 2. Requisitos mínimos ITU-R M.2410-0 (eMBB)

Fonte: Report ITU-R M.2410-0 (11/2017), *"Minimum requirements related to technical
performance for IMT-2020 radio interface(s)"*, §4.2–4.6, Tabelas 1–2,
<https://www.itu.int/pub/R-REP-M.2410-2017>. Conferido com o PDF oficial; os valores de
calibration.md §6 estão confirmados.

| grandeza | Indoor Hotspot-eMBB | Dense Urban-eMBB (camada macro) | Rural-eMBB |
|---|---|---|---|
| SE do usuário no 5º percentil, DL / UL [bit/s/Hz] (Tab. 1) | 0.3 / 0.21 | 0.225 / 0.15 | 0.12 / 0.045 (não para LMLC) |
| SE média, DL / UL [bit/s/Hz/TRxP] (Tab. 2) | 9 / 6.75 | 7.8 / 5.4 | 3.3 / 1.6 (também LMLC) |

Outros valores do mesmo relatório: SE de pico 30 (DL) / 15 (UL) bit/s/Hz (§4.2); taxa de dados
experimentada pelo usuário 100 / 50 Mbit/s em Dense Urban (§4.3); capacidade de tráfego por área
10 Mbit/s/m² em InH DL (§4.6); taxa de dados normalizada do canal de tráfego 1,5 (InH, 10 km/h),
1,12 (DU, 30 km/h), 0,8 (Rural, 120 km/h), 0,45 (Rural, 500 km/h) bit/s/Hz (Tab. 4).

A ITU-R M.2412-0 define as configurações de avaliação (ambientes de teste, antenas, bandas), mas
não traz CDFs de referência. Esses requisitos exigem uma execução completa em nível de sistema
(PHY/MAC) e não fazem parte da calibração de larga escala. A avaliação com buffer cheio contra
esses requisitos, com os resultados de NR da 3GPP TR 37.910 como faixas de referência, está na página
[Avaliação IMT-2020](imt2020.pt.md).
