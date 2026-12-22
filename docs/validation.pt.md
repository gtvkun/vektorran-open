# Validação

Esta página relata como o VektorRAN foi verificado além dos testes unitários: (1) uma comparação
caixa-preta com um simulador de referência independente, (2) a calibração completa da TR 38.901
§7.8.2 contra as curvas 3GPP R1-165975 e (3) a investigação do desvio de ~0,6 dB na SIR da
calibração de grande escala (§7.8.1). A calibração de grande escala em si (as 9 campanhas passam)
está documentada em [Referência de calibração](calibration_reference.md).

Tudo aqui pode ser reexecutado a partir do repositório:

| o quê | comando | saídas |
|---|---|---|
| comparação com um simulador de referência (exige os dados da referência, ver §1.1) | `python validation/compare_reference.py --reference DIR` | `validation/results/<setup>/`, `validation/results/comparison.csv` |
| estudo de sensibilidade do desvio de SIR | `python validation/sir_offset_study.py` | `validation/results/sir_offset/` |
| calibração completa (§7.8.2) | `python validation/calibrate_full.py` | `validation/results/full_calibration/` |
| testes | `pytest tests/validation` (`VEKTORRAN_SLOW=1` para os testes de campanha) | |

A pasta `validation/` não faz parte do pacote instalado.

## 1. Comparação caixa-preta com um simulador de referência

### 1.1 Método

A referência é **uma implementação de referência independente e privada** de um simulador de
nível de sistema. Ela **não é distribuída, não é importada e não é descrita aqui**; nem as suas
saídas nem qualquer adaptador para ela fazem parte deste repositório. Só os resultados agregados
da comparação são publicados.

`validation/compare_reference.py` é genérico: define os cenários abaixo, exporta-os em JSON
(`--export-setups DIR`) e lê, de um diretório indicado pelo usuário (`--reference DIR` ou
`VEKTORRAN_REFERENCE_DATA`), arquivos CSV simples que qualquer simulador externo pode produzir:
posições de BS/UE, ganho de acoplamento por enlace (e indicador LOS) e, por UE, célula
servidora, SINR de banda larga, vazão e BLER (formato na docstring do script). Qualquer pessoa
pode, portanto, repetir a comparação contra o seu próprio simulador de referência.

O VektorRAN reconstrói a **mesma geometria** com `deployment: explicit` (as posições de BS e UE
da referência, os azimutes dos setores e as imagens de wrap-around, pelo parâmetro
`wrap_offsets_m`) e executa os mesmos escalonadores. As grandezas de grande escala são
comparadas enlace a enlace; as dinâmicas (vazão, BLER) como distribuições (média, p5, p50, p95,
distância KS de duas amostras).

Configuração comum: 2 GHz, 5 MHz (25 PRB, 15 kHz), BS 43 dBm (S1: 0 dBm), figura de ruído do UE
9 dB, CSI a cada slot com atraso de 1 slot, buffer cheio, constante de tempo do PF 100 slots,
5 slots de aquecimento, sem perda de acoplamento mínima.

| cenário | layout | canal | escalonadores | verificações |
|---|---|---|---|---|
| S1 `s1_awgn_single_cell` | 1 BS omni, 24 UEs de 40 m a 6 km em linha | espaço livre, AWGN | RR | SNR por UE; eficiência espectral vs SNR (abstração de enlace + cadeia CQI/MCS/TBS) |
| S2 `s2_hex21_geometry` | 7 sítios × 3 setores (ISD 500 m) num toro de 1 km × 1 km, 210 UEs | espaço livre, AWGN, diagrama de 3 setores (15 dBi, 65°, 20 dB) | — | ganho de acoplamento por enlace, wrap-around, associação, SINR de banda larga |
| S3 `s3_hex21_uma_fullbuffer` | como S2 | probabilidade LOS e perda de percurso UMa da TR 38.901, todos os UEs outdoor, sem sombreamento, desvanecimento seletivo em frequência, 30 km/h | RR, PF, Max C/I | perda de percurso por enlace e estado LOS, CDFs de SINR / vazão, ordem dos escalonadores |
| S4 `s4_hex21_uma_harq_olla` | como S3 | como S3 | PF + HARQ (4 tx) + OLLA (alvo 10 %) | BLER, vazão |

**Diferenças esperadas** (motivo de as métricas dinâmicas serem comparadas como distribuições,
e não casa a casa): os dois simuladores usam abstrações de PHY diferentes (tabelas CQI/MCS,
curvas de BLER, overhead de RE; VektorRAN: tabela 1 de MCS do NR da TS 38.214, MIESM
`analytic-v1`, 132 RE/PRB por padrão), modelos de desvanecimento diferentes com o mesmo
espalhamento de atraso rms (≈45 ns) e Doppler (VektorRAN: TDL-A escalado, `tdl` com
`ds_source: fixed`), divisão de recursos por slot diferente no RR (VektorRAN: um UE por slot na
banda inteira; as médias de longo prazo são comparáveis) e estados LOS sorteados de forma
independente (mesma lei de probabilidade). HARQ do VektorRAN: `harq/nr`, 8 processos, K1 = 4,
combinação IR. Quando duas células são exatamente igualmente fortes para um UE, qualquer
escolha é correta; por isso a célula servidora conta como "equivalente" quando as duas
escolhas têm o mesmo ganho de acoplamento (±0,01 dB).

### 1.2 Resultados

**S1 — célula isolada, AWGN.** A SNR por UE concorda em 0,002–0,02 dB (constante de espaço livre
+ arredondamento da banda de ruído). Eficiência espectral nos recursos realmente usados
(`validation/results/s1_awgn_single_cell/se_vs_snr.csv`, gráfico `se_vs_snr.png`):

| SNR [dB] | referência | VektorRAN (132 RE/PRB, padrão) | VektorRAN (155 RE/PRB, overhead igualado ao da referência) |
|---|---|---|---|
| 26.7 | 4.30 | 3.69 | 4.30 |
| 16.5 | 3.46 | 2.97 | 3.48 |
| 10.9 | 2.07 | 1.79 | 2.10 |
| 5.2 | 1.07 | 0.97 | 1.15 |
| −0.4 | 0.36 | 0.40 | 0.48 |
| −6.1 | 0.006 | 0.10 | 0.12 |

Com o overhead de RE igualado, as duas cadeias de PHY independentes concordam em ±2 % de 5 a
27 dB (mesmo teto de 64QAM). A diferença de 14 % do padrão vem da hipótese de overhead do NR
(132 vs ≈155 RE/PRB), não da abstração. Abaixo de ~2 dB o VektorRAN é mais agressivo: a tabela de
MCS do NR começa mais baixo que o menor CQI da referência, e a −6 dB o VektorRAN ainda transmite
MCS 0 com 22 % de BLER (UE entre os limiares de CQI 1 e MCS 0; por construção, ver pendências).

**S2 — mesma geometria, espaço livre, AWGN, 3 setores, wrap toroidal.** Os 4410 enlaces concordam
em −0,002 dB, a SINR de banda larga dos 210 UEs em < 0,001 dB, e a célula servidora é
equivalente para 100 % dos UEs. Isso valida, contra uma base de código independente, a seleção
das imagens de wrap-around, o diagrama e a convenção de azimute dos setores, a associação e a
contabilidade da SINR.

**S3 — UMa, desvanecimento, buffer cheio** (210 UEs, 300 slots; `validation/results/comparison.csv`,
`s3_hex21_uma_fullbuffer/cdf.png`). Em todo enlace em que os dois simuladores sortearam o mesmo
estado LOS (86 % dos enlaces) o ganho de acoplamento UMa da TR 38.901 concorda em 0,005 dB; a
fração LOS por faixa de distância segue a mesma lei (`los_probability.csv`).

| métrica | VektorRAN média / p5 / p50 / p95 | referência média / p5 / p50 / p95 | KS |
|---|---|---|---|
| ganho de acoplamento [dB] | −85.6 / −103.9 / −87.7 / −64.3 | −85.8 / −103.2 / −87.7 / −65.6 | 0.17 |
| SINR de banda larga [dB] | 4.5 / −4.7 / 3.3 / 15.6 | 4.6 / −3.5 / 2.9 / 17.9 | 0.08 |
| vazão RR [Mbit/s] | 0.41 / 0.050 / 0.25 / 1.28 | 0.43 / 0.053 / 0.25 / 1.43 | 0.08 |
| vazão PF [Mbit/s] | 0.76 / 0.13 / 0.51 / 2.16 | 0.80 / 0.18 / 0.61 / 2.08 | 0.13 |
| vazão Max C/I [Mbit/s] | 1.04 / 0 / 0.09 / 4.95 | 1.38 / 0 / 0.03 / 9.03 | 0.10 |
| BLER RR / PF / Max C/I | 0.25 / 0.18 / 0.30 | 0.20 / 0.08 / 0.05 | |

A ordem dos escalonadores é a mesma nos dois: vazão média por UE RR < PF < Max C/I; na borda
(p5) RR < PF, e o Max C/I deixa a borda sem serviço (p5 = 0).

**S4 — UMa + HARQ + OLLA (PF).** VektorRAN 0,77 / 0,14 / 0,56 / 2,22 Mbit/s
(média / p5 / p50 / p95) contra a referência 0,79 / 0,17 / 0,57 / 2,16; BLER da primeira
transmissão 0,12 (alvo do OLLA 0,10) contra 0,07.

### 1.3 Conclusões da comparação

* **Concordâncias (implementações independentes):** perda de percurso de espaço livre e UMa da
  TR 38.901 por enlace, lei de probabilidade LOS, diagrama de 3 setores, wrap-around, associação,
  SINR de geometria (S2: exata); eficiência espectral em AWGN contra SNR com o overhead igualado
  (±2 %, 5–27 dB); vazão média de RR/PF dentro de 5–6 % e com HARQ+OLLA dentro de 3 %; ordem dos
  escalonadores.
* **Diferenças explicadas pela construção:** overhead padrão do NR (−14 % na taxa de pico); tabela
  de MCS do NR em SNR baixa; RR como TDMA contra divisão de RBs por slot.
* **Diferenças atribuíveis à referência:** as caudas da SINR de geometria dela são mais largas
  (p95 17,9 vs 15,6 dB); compatível com um estado LOS sorteado por enlace de setor, e não uma
  vez por par sítio–UE como prescrevem a TR 38.901 (e o VektorRAN). O layout dela produz empates
  exatos entre células igualmente fortes para alguns UEs (tratados como "equivalentes" acima).
* **Diferença real de comportamento (não é bug):** sem OLLA, a BLER do VektorRAN é 2–6× maior a
  30 km/h com CQI de 1 slot de idade (PF 0,18, Max C/I 0,30). Diagnóstico (reexecução com a
  geometria em cache): com atraso de CSI 0 a BLER cai para 0,02 (PF) / 0,006 (Max C/I), a 3 km/h
  para 0,05 / 0,01; a autocorrelação temporal do TDL coincide com Jakes (|h|² com defasagem de
  1 ms: 0,93 vs 0,94; 2 ms: 0,74 vs 0,78). Ou seja, o CQI *envelhece* corretamente e os
  escalonadores oportunistas escolhem RBs cujo CQI reportado tem erro positivo (viés de
  seleção). A referência é bem menos sensível à idade da CSI; a causa exata não é visível de
  fora. Com OLLA (S4) a BLER converge perto do alvo e as vazões concordam. A vazão p5 do PF é
  27 % menor em S3 pelo mesmo motivo (UEs de borda atingidos pela BLER de CSI envelhecida).
* **Bugs encontrados no VektorRAN:** nenhum no código de modelo. Uma funcionalidade foi
  acrescentada para viabilizar a comparação: `deployment/explicit` agora aceita `wrap_offsets_m`
  (imagens de wrap-around para layouts dados pelo usuário; testado em `tests/validation`).

## 2. Calibração completa (TR 38.901 §7.8.2)

**Situação (UMa/UMi, 6 e 30 GHz, configurações 1 e 2, 20 drops cada).** Com o modelo padrão
(tabelas da TR 38.901 V17, SF do ganho de acoplamento tirado do vetor de LSPs correlacionados)
passam o ganho de acoplamento, a SIR de banda larga, ASD, ZSD e as três métricas de valores
singulares; o DS falha no KS (deslocamento uniforme de −0,1 dex), o ASA falha em UMi e fica no
limite em UMa, e o ZSA falha na cauda inferior. A causa está explicada (§2.1): a referência de
2016 usou os parâmetros O2I da TR 38.900 V14.0.0 e, como a maioria das empresas, um SF do ganho
de acoplamento independente de DS/AS. Com essa configuração (`--variant 2016_sf_indep`) todas as
métricas passam, exceto o ZSA em UMi, que cumpre a regra dos percentis e erra o KS por
0,002–0,010. O modelo padrão não mudou (a V17 é a norma atual).

**Referência.** 3GPP R1-165975 (Samsung, *"E-mail discussion summary of the full scale
calibration"*, RAN1#85, 19 empresas), arquivo
<https://www.3gpp.org/ftp/email_discussions/RAN1/Archives/RAN1_ChM_Calibration/R1-165975.zip>
com `Phase2Config1Calibration_v35_CMCC.xlsx` e `Phase2Config2Calibration_v28_CMCC.xlsx`.
`scripts/calibrate_extract_r1_165975.py` os reduz (valores da CDF por empresa em 0..100 %) a
média/desvio/mín/máx/n entre empresas em `tests/calibration/r1_165975_full.csv` (as 12 planilhas
de cenário/frequência das duas configurações; DS/AS convertidos para log10 por empresa). Detalhes
em [Referência de calibração](calibration_reference.md), §1.2. Regra de comparação C-3:
|Δ(p)| ≤ max(1 dB, 2s) (métricas em dB) ou max(0,05, 2s) (DS/AS em log10) em p = 5/10/50/90/95,
e KS ≤ 0,05.

**Implementação** (`validation/calibrate_full.py`). Grande escala do motor com
`shadowing/lsp_coupled` (SF e DS/AS/K sorteados juntos) e os raios de `fading/stochastic_38901`
em t = 0; as antenas da Tab. 7.8-2 são montadas explicitamente:

* configuração 1: BS M=4, N=4, P=2, M_g=1, N_g=2 (0,5λ / 2,5λ, ±45°); porta 0 = os 16 elementos
  +45° do painel 0 com os pesos de tilt de coluna (102°), sem panning; UE X-pol 0°/90° isotrópico
  com orientação aleatória;
* configuração 2: BS M=N=2, P=1, cada elemento uma porta (H é 2×4).

Métricas por enlace servidor: ganho de acoplamento pelo RSRP da porta 0 (|H|² nos RBs e nas duas
antenas do UE, incluindo atrasos de cluster e fases dos raios), célula servidora pelo RSRP
máximo; SIR de banda larga (os 20 enlaces mais fortes de cada UE com desvanecimento, o resto com o
ganho de grande escala); DS pelas potências/atrasos dos percursos e ASD/ASA/ZSD/ZSA pelas
potências dos raios, incluindo o raio LOS, sem ponderação de antena, com a "definição circular de
espalhamento angular da TR 25.996" que a Tab. 7.8-2 prescreve (Anexo A da TR 25.996: rms
ponderado por potência dos ângulos com wrap, minimizado sobre um deslocamento comum Δ; o desvio
circular da eq. A-1 da TR 38.901 fica nas colunas de diagnóstico `*_circ_*`); configuração 2:
autovalores de HᴴH por PRB (= valores singulares ao quadrado, só pequena escala e antena) e a
razão entre eles.

Resultados do modelo padrão (20 drops × ~570 UEs, semente 1; `python validation/calibrate_full.py
<campanhas> --drops 20 --jobs 2`, que roda as campanhas em processos paralelos e junta o
`summary.csv`; os drops concluídos ficam em cache em `validation/results/full_calibration/cache/`
(não versionado), então uma rodada interrompida continua ao ser repetida com os mesmos
argumentos). VektorRAN / média da referência; "worst" = máximo de |Δ|/tol nos 5 percentis (≤ 1
passa):

| campanha | métrica | p5 | p50 | p95 | worst | KS | resultado |
|---|---|---|---|---|---|---|---|
| uma:6:1 | coupling_gain_db | -146.48 / -147.08 | -117.45 / -118.00 | -89.26 / -88.75 | 0.26 | 0.016 | passa |
| uma:6:1 | sir_db | -3.08 / -3.07 | 4.23 / 4.42 | 24.60 / 24.54 | 0.17 | 0.017 | passa |
| uma:6:1 | ds_log10_s | -7.41 / -7.32 | -6.74 / -6.64 | -6.13 / -6.03 | 0.65 | 0.104 | **falha (KS)** |
| uma:6:1 | asd_log10_deg | 0.81 / 0.80 | 1.32 / 1.30 | 1.89 / 1.89 | 0.26 | 0.018 | passa |
| uma:6:1 | asa_log10_deg | 1.46 / 1.50 | 1.78 / 1.80 | 1.96 / 1.98 | 0.98 | 0.050 | **falha (KS)** |
| uma:6:1 | zsd_log10_deg | -0.69 / -0.67 | 0.25 / 0.28 | 1.09 / 1.12 | 0.32 | 0.031 | passa |
| uma:6:1 | zsa_log10_deg | 0.56 / 0.80 | 1.05 / 1.11 | 1.57 / 1.58 | 4.83 | 0.209 | **falha** |
| uma:6:2 | coupling_gain_db | -151.35 / -151.36 | -122.58 / -122.92 | -94.27 / -93.48 | 0.28 | 0.009 | passa |
| uma:6:2 | sir_db | -3.63 / -3.70 | 2.82 / 2.93 | 17.80 / 18.05 | 0.27 | 0.009 | passa |
| uma:6:2 | eig_max_db | 3.91 / 3.54 | 10.67 / 10.53 | 16.45 / 16.24 | 0.37 | 0.016 | passa |
| uma:6:2 | eig_min_db | -19.59 / -19.00 | -5.66 / -5.45 | 2.94 / 3.04 | 0.26 | 0.017 | passa |
| uma:6:2 | eig_ratio_db | 6.35 / 6.17 | 16.32 / 15.79 | 30.69 / 30.01 | 0.38 | 0.029 | passa |
| umi:6:1 | coupling_gain_db | -133.11 / -132.35 | -105.73 / -106.18 | -77.99 / -77.44 | 0.35 | 0.017 | passa |
| umi:6:1 | sir_db | -3.35 / -3.47 | 3.52 / 3.46 | 21.31 / 20.96 | 0.13 | 0.011 | passa |
| umi:6:1 | ds_log10_s | -7.77 / -7.59 | -6.83 / -6.72 | -6.22 / -6.12 | 0.72 | 0.110 | **falha (KS)** |
| umi:6:1 | asd_log10_deg | 0.76 / 0.77 | 1.31 / 1.29 | 1.90 / 1.89 | 0.54 | 0.029 | passa |
| umi:6:1 | asa_log10_deg | 1.32 / 1.42 | 1.75 / 1.78 | 1.95 / 1.97 | 1.36 | 0.075 | **falha** |
| umi:6:1 | zsd_log10_deg | -0.58 / -0.59 | -0.08 / -0.06 | 0.67 / 0.69 | 0.14 | 0.019 | passa |
| umi:6:1 | zsa_log10_deg | 0.51 / 0.74 | 0.97 / 1.04 | 1.58 / 1.58 | 4.73 | 0.226 | **falha** |
| umi:6:2 | coupling_gain_db | -136.14 / -135.74 | -109.49 / -109.59 | -82.78 / -82.29 | 0.25 | 0.013 | passa |
| umi:6:2 | sir_db | -3.66 / -3.76 | 2.49 / 2.45 | 16.57 / 16.71 | 0.22 | 0.013 | passa |
| umi:6:2 | eig_max_db | 3.96 / 3.62 | 10.80 / 10.61 | 16.45 / 16.27 | 0.34 | 0.020 | passa |
| umi:6:2 | eig_min_db | -25.69 / -23.43 | -6.74 / -6.43 | 2.73 / 2.77 | 0.56 | 0.027 | passa |
| umi:6:2 | eig_ratio_db | 6.74 / 6.47 | 17.50 / 16.83 | 36.49 / 34.39 | 0.65 | 0.036 | passa |
| uma:30:1 | coupling_gain_db | -167.37 / -167.32 | -136.35 / -137.33 | -104.82 / -104.76 | 0.45 | 0.022 | passa |
| uma:30:1 | sir_db | -3.28 / -3.18 | 3.92 / 4.26 | 24.00 / 23.98 | 0.33 | 0.021 | passa |
| uma:30:1 | ds_log10_s | -7.43 / -7.34 | -6.75 / -6.66 | -6.17 / -6.07 | 0.63 | 0.114 | **falha (KS)** |
| uma:30:1 | asd_log10_deg | 0.81 / 0.81 | 1.31 / 1.30 | 1.89 / 1.89 | 0.37 | 0.015 | passa |
| uma:30:1 | asa_log10_deg | 1.46 / 1.51 | 1.76 / 1.78 | 1.95 / 1.97 | 1.06 | 0.065 | **falha** |
| uma:30:1 | zsd_log10_deg | -0.68 / -0.67 | 0.24 / 0.27 | 1.09 / 1.11 | 0.29 | 0.027 | passa |
| uma:30:1 | zsa_log10_deg | 0.56 / 0.80 | 1.02 / 1.08 | 1.57 / 1.58 | 4.82 | 0.209 | **falha** |
| uma:30:2 | coupling_gain_db | -173.25 / -172.76 | -142.21 / -142.36 | -109.56 / -108.74 | 0.33 | 0.011 | passa |
| uma:30:2 | sir_db | -3.71 / -3.72 | 2.83 / 2.92 | 17.89 / 17.95 | 0.15 | 0.010 | passa |
| uma:30:2 | eig_max_db | 3.67 / 3.55 | 10.52 / 10.43 | 16.31 / 16.16 | 0.15 | 0.012 | passa |
| uma:30:2 | eig_min_db | -20.02 / -19.36 | -5.79 / -5.25 | 2.80 / 3.09 | 0.28 | 0.034 | passa |
| uma:30:2 | eig_ratio_db | 6.30 / 6.08 | 16.28 / 15.55 | 30.90 / 30.06 | 0.34 | 0.043 | passa |
| umi:30:1 | coupling_gain_db | -155.31 / -154.78 | -125.39 / -125.70 | -93.35 / -92.62 | 0.32 | 0.014 | passa |
| umi:30:1 | sir_db | -3.23 / -3.33 | 3.76 / 3.61 | 21.54 / 21.27 | 0.21 | 0.010 | passa |
| umi:30:1 | ds_log10_s | -7.95 / -7.74 | -6.83 / -6.72 | -6.22 / -6.11 | 0.81 | 0.110 | **falha (KS)** |
| umi:30:1 | asd_log10_deg | 0.75 / 0.77 | 1.30 / 1.28 | 1.89 / 1.89 | 0.39 | 0.024 | passa |
| umi:30:1 | asa_log10_deg | 1.30 / 1.40 | 1.75 / 1.78 | 1.95 / 1.98 | 1.35 | 0.077 | **falha** |
| umi:30:1 | zsd_log10_deg | -0.58 / -0.59 | -0.08 / -0.07 | 0.67 / 0.68 | 0.12 | 0.020 | passa |
| umi:30:1 | zsa_log10_deg | 0.51 / 0.72 | 0.96 / 1.03 | 1.57 / 1.58 | 4.32 | 0.233 | **falha** |
| umi:30:2 | coupling_gain_db | -158.37 / -157.94 | -129.18 / -129.36 | -97.56 / -97.22 | 0.19 | 0.015 | passa |
| umi:30:2 | sir_db | -3.51 / -3.66 | 2.65 / 2.63 | 16.84 / 16.75 | 0.19 | 0.009 | passa |
| umi:30:2 | eig_max_db | 3.72 / 3.62 | 10.67 / 10.62 | 16.36 / 16.26 | 0.10 | 0.009 | passa |
| umi:30:2 | eig_min_db | -25.57 / -23.67 | -6.77 / -6.23 | 2.68 / 2.86 | 0.50 | 0.036 | passa |
| umi:30:2 | eig_ratio_db | 6.63 / 6.42 | 17.42 / 16.65 | 36.43 / 34.54 | 0.53 | 0.041 | passa |

Os CSVs por campanha (todos os percentis) e o `summary.csv` (deltas, tolerâncias, KS, variante)
estão em `validation/results/full_calibration/`. As métricas de valores singulares da planilha
("10log10(1st/2nd singular value)") batem com os nossos autovalores de HᴴH em dB (valores
singulares ao quadrado) com diferença de até 0,4 dB na mediana, então as duas convenções
coincidem. As curvas de 60/70 GHz e InH estão no CSV mas não foram rodadas (orçamento de CPU).

### 2.1 Investigação das falhas de DS/ASA/ZSA

Fontes primárias (arquivo do 3GPP, lidas como dados não confiáveis): TR 38.900 V0.4.0, V1.0.0,
V14.0.0 e V14.2.0 (`Specs/archive/38_series/38.900/`), TR 38.901 V16.0.0 e TR 25.996 V19.0.0.

1. **A geração é coerente com as tabelas.** Em cada estado de propagação os DS/AS realizados dos
   enlaces servidores reproduzem os LSPs sorteados (UMa O2I: DS −6,72 realizado vs −6,69
   sorteado, ASA 1,78 vs 1,78, ZSA 1,06 vs 1,04), e o gerador de LSPs não tem viés (média/desvio
   das 7 normais correlacionadas 0 ± 0,02 / 1 ± 0,02). Nenhum bug em `lsp_tables`,
   `fading/stochastic` ou no escalonamento LOS (C_τ, C_φ, C_θ das eqs. 7.5-3/10/15 conferidos com
   o texto).
2. **Versão das tabelas.** As campanhas de 2016 usaram a TR 38.900 V14.0.0 (junho de 2016;
   V0.4/V1.0/V14.2 têm os mesmos valores). Em relação às tabelas V17 que implementamos, a coluna
   **O2I** de UMa/UMi difere: ASA de cluster 20° (V17: 8°), ZSA de cluster 6° (V17: 3°) e as
   correlações cruzadas ASA–SF 0,53 (0), ASD–SF 0 (0,2), ASA–DS 0 (0,4), ZSA–SF 0,4 (0),
   ZSA–DS −0,53 (−0,2), ZSA–ASD 0,42 (0), ZSD–DS 0 (−0,6), ZSD–ASD 0 (−0,2), ZSA–ASA 0 (0,5),
   ZSD–ZSA 0 (0,5). As médias e desvios dos LSPs, o fator K e os parâmetros de cluster e
   correlações LOS/NLOS conferidos são idênticos. A cauda inferior do ZSA (p5 3,6° contra 6,3° na
   referência) é o piso intra-cluster dos enlaces O2I: 3° na V17, 6° em 2016. Implementado como
   `table_version: "2016"` opcional de `shadowing/lsp_coupled` e `fading/stochastic_38901` (só
   para calibração; padrão `"v17"`; testes em `tests/validation/test_table_versions.py`).
3. **Definição do espalhamento angular.** A Tab. 7.8-2 (TR 38.900 V14.0.0 e TR 38.901 V16.0.0)
   pede a "definição circular de espalhamento angular da TR 25.996", isto é, o Anexo A da
   TR 25.996 (rms em torno da média ponderada, minimizado sobre uma rotação comum Δ). Nosso script
   de calibração usava o desvio circular da eq. A-1 da TR 38.901, que a TR 38.901 cita só na
   calibração de fábrica interna (§7.8.4). Para espalhamentos grandes as duas diferem (a A-1
   cresce mais rápido), o que inflava a cauda superior do ASA. **Era um bug em
   `validation/calibrate_full.py` e foi corrigido** (a TR 25.996 agora é a métrica principal;
   `test_annex_a_as_matches_circular_for_small_spreads`). Observação: o texto da especificação
   em `docs/specs/calibration.md` (C-4) traz a fórmula da eq. A-1 para essa métrica e deve ser
   alinhado (responsabilidade da verificação de normas).
4. **Acoplamento do SF.** O deslocamento uniforme de −0,1 dex no DS vem da seleção da célula
   servidora combinada com a anticorrelação SF–DS do vetor de LSPs (−0,5 em O2I, −0,4 em
   LOS/NLOS): os enlaces escolhidos (fortes) têm DS baixo. Com o SF do ganho de acoplamento
   sorteado independente de DS/AS (`*_sf_indep`, isto é, `shadowing/spatial` no ganho de
   acoplamento e o gerador de LSPs próprio do desvanecimento) o DS coincide. Usar no ganho de
   acoplamento o SF do vetor de LSPs é o que descrevem os passos 4/12 da TR 38.901, então o padrão
   o mantém; as empresas da referência aparentemente não o fizeram (inferência, não declarado no
   R1-165975).
5. **UEs O2I** fazem parte das CDFs de referência (a Tab. 7.8-2 usa o drop da Tab. 7.8-1, 80 %
   indoor); excluí-los não é uma explicação.

Estudo de variantes (configuração 1, 20 drops cada; worst |Δ|/tol / KS, ✓ = passa na C-3):

| campanha | variante | DS | ASA | ZSA | ASA (eq. A-1) |
|---|---|---|---|---|---|
| uma:6:1 | v17 | 0.65 / 0.104 ✗ | 0.98 / 0.050 ✗ | 4.83 / 0.209 ✗ | 1.53 / 0.074 ✗ |
| uma:6:1 | v17_sf_indep | 0.22 / 0.010 ✓ | 1.03 / 0.046 ✗ | 4.76 / 0.213 ✗ | 1.57 / 0.076 ✗ |
| uma:6:1 | 2016 | 0.72 / 0.109 ✗ | 0.62 / 0.086 ✗ | 0.50 / 0.054 ✗ | 1.65 / 0.120 ✗ |
| uma:6:1 | 2016_sf_indep | 0.24 / 0.013 ✓ | 0.33 / 0.033 ✓ | 0.16 / 0.031 ✓ | 1.30 / 0.081 ✗ |
| umi:6:1 | v17 | 0.72 / 0.110 ✗ | 1.36 / 0.075 ✗ | 4.73 / 0.226 ✗ | 1.86 / 0.086 ✗ |
| umi:6:1 | v17_sf_indep | 0.15 / 0.025 ✓ | 1.03 / 0.059 ✗ | 4.63 / 0.220 ✗ | 1.43 / 0.068 ✗ |
| umi:6:1 | 2016 | 0.71 / 0.111 ✗ | 1.08 / 0.060 ✗ | 0.88 / 0.055 ✗ | 1.82 / 0.103 ✗ |
| umi:6:1 | 2016_sf_indep | 0.15 / 0.021 ✓ | 0.53 / 0.031 ✓ | 0.80 / 0.052 ✗ | 1.34 / 0.066 ✗ |
| uma:30:1 | v17 | 0.63 / 0.114 ✗ | 1.06 / 0.065 ✗ | 4.82 / 0.209 ✗ | 1.57 / 0.073 ✗ |
| uma:30:1 | 2016_sf_indep | 0.23 / 0.012 ✓ | 0.24 / 0.028 ✓ | 0.19 / 0.029 ✓ | 1.20 / 0.066 ✗ |
| umi:30:1 | v17 | 0.81 / 0.110 ✗ | 1.35 / 0.077 ✗ | 4.32 / 0.233 ✗ | 1.81 / 0.087 ✗ |
| umi:30:1 | 2016_sf_indep | 0.23 / 0.029 ✓ | 0.48 / 0.031 ✓ | 0.73 / 0.060 ✗ | 1.19 / 0.065 ✗ |

O DS é corrigido só pela independência do SF; o ZSA só pelos parâmetros O2I de 2016; o ASA
precisa dos dois e da definição da TR 25.996 (com a eq. A-1 falha em todas as variantes). O KS
restante do ZSA em UMi (0,052/0,060, percentis dentro da tolerância) é pequeno. Testes lentos
(`VEKTORRAN_SLOW=1`, 3 drops, margem de 1,5× na tolerância): `test_full_calibration_6ghz_vs_r1_165975`
(modelo padrão, as métricas que passam) e `test_full_calibration_6ghz_2016_variant_spreads`
(variante 2016, DS/ASA/ZSA/ASD/ZSD).

## 3. O desvio de 0,6 dB na SIR da calibração de grande escala

As campanhas de grande escala passam, mas a SIR de geometria de UMa e UMi fica 0,5–0,7 dB abaixo
da média entre empresas em torno da mediana em todas as frequências (a SIR não depende da
frequência, da perda O2I nem da potência de transmissão, então uma só causa explica as seis
campanhas). `validation/sir_offset_study.py` roda de novo UMa/UMi 6 GHz (20 drops, 11 400 UEs)
mudando uma escolha de modelagem por vez; Δ = VektorRAN − média do R1-165974 (dB):

| variante | conforme a Tab. 7.8-1 | UMa 6 SIR Δp5 / Δp50 / Δp95 | UMa 6 CG Δp50 | UMi 6 SIR Δp5 / Δp50 / Δp95 | UMi 6 CG Δp50 |
|---|---|---|---|---|---|
| `baseline` | sim | -0.46 / -0.65 / -0.14 | +0.27 | -0.34 / -0.62 / -0.20 | +0.61 |
| `drop_uniform_area` | sim | -0.41 / -0.58 / -0.06 | +0.61 | -0.39 / -0.49 / -0.16 | +0.84 |
| `los_draw_per_link_rng` | não (sonda) | -0.46 / -0.62 / -0.13 | +0.44 | -0.33 / -0.46 / -0.10 | +0.68 |
| `sf_off` | não (sonda) | -0.35 / -0.48 / -0.09 | -1.04 | -0.53 / -0.24 / -0.04 | -0.68 |
| `sf_iid_links` | sim | -0.37 / -0.64 / -0.09 | +0.47 | -0.42 / -0.61 / -0.06 | +0.54 |
| `sf_inter_site_corr_0.5` | não (sonda) | -0.41 / -0.58 / -0.09 | -0.11 | -0.34 / -0.53 / -0.13 | +0.11 |
| `h_ut_fixed_1.5m` | não (sonda) | -0.46 / -0.82 / -0.48 | +0.88 | +0.15 / +0.49 / -0.05 | +7.82 |
| `element_amax_sla_20db` | não (sonda) | -0.66 / -1.43 / -9.35 | +0.27 | -0.57 / -1.23 / -8.77 | +0.61 |
| `single_element_12deg_tilt` | não (sonda) | -2.06 / -3.69 / -3.15 | +0.16 | -1.24 / -2.89 / -4.50 | +5.28 |
| `no_wrap_around` | não (sonda) | +0.19 / +0.95 / +0.31 | -0.36 | +0.10 / +0.75 / +0.61 | -0.14 |

Constatações:

* O desvio está **dentro da dispersão das empresas**: na p50 as 21 empresas vão de
  7,80…8,90 dB (UMa) e 6,54…7,79 dB (UMi); o VektorRAN dá 7,90 / 6,72 dB. Na p5 fica na borda
  inferior (UMa −1,43 contra o mínimo das empresas −1,35 dB).
* É **insensível a toda escolha conforme a norma** que identificamos como ambígua: drop de UE por
  setor ou uniforme na área, granularidade de LOS e de sombreamento, sombreamento espacialmente
  correlacionado ou i.i.d., correlação de SF entre sítios de 0,5 (todos a ±0,15 dB da base).
  Tirar o sombreamento por completo só o reduz para −0,48 / −0,24 dB.
* **É** sensível à quantidade de interferência dos anéis externos e lóbulos laterais (sondas fora
  da norma): sem wrap-around ele vira +0,95 / +0,75 dB; um limite de 20 dB de frente-costas/lóbulo
  lateral do elemento ou um único elemento com tilt mecânico de 12° o pioram em 1–4 dB. Um desvio
  de 0,6 dB corresponde a ~15 % a mais de potência de interferência total.
* As verificações determinísticas das peças envolvidas passam: o ganho da coluna 10×1
  (tabela de calibration.md §3.5, ±0,01 dB), a seleção das imagens de wrap-around e a convenção de
  setor contra o simulador de referência independente (§1, S2: exato), a perda de percurso
  UMa/UMi por enlace (S3: exata).

Conclusão: nenhum bug encontrado. Uma explicação plausível (não verificada) é um efeito de
população da referência (várias empresas com um pouco menos de interferência distante, p. ex.
menos imagens de wrap ou wrap-around por distância de rádio, que a Tab. 7.8-1 permite como opção),
e não um erro do VektorRAN; o valor é mantido, documentado, e o teste de tolerância continua
passando. Só pode ser resolvido com as curvas por empresa de empresas que documentem o método de
wrap-around.

## 4. Pendências

1. **DS/ASA/ZSA da §7.8.2** (§2.1): explicados pelo conjunto de parâmetros de 2016 (O2I) e pelo
   acoplamento do SF; com `--variant 2016_sf_indep` só o ZSA em UMi erra o KS (por ≤ 0,010).
   60/70 GHz e InH ainda não rodados. A C-4 de `docs/specs/calibration.md` deve citar o Anexo A
   da TR 25.996 para o AS da §7.8.2.
2. **BLER com CSI envelhecida sem OLLA** (§1.3): os escalonadores oportunistas do VektorRAN são bem
   mais sensíveis a um atraso de 1 slot no CQI a 30 km/h do que a referência. Fisicamente
   coerente, mas vale olhar como o CQI é quantizado por sub-banda (diferencial de 2 bits) e se
   deveria existir um recuo de CQI sem OLLA.
3. **UEs entre os limiares de CQI 1 e MCS 0** são escalonados em MCS 0 com ~20 % de BLER
   (`cqi0_policy` só cobre o CQI 0). Pode-se acrescentar uma opção "inelegível abaixo do limiar
   de MCS 0".
4. **Desvio de SIR** (§3): explicado como dentro da dispersão das empresas; não corrigido.
5. A comparação com a referência usa uma única semente (210 UEs); as caudas (p5/p95) têm
   incerteza de amostragem de ~±0,5 dB / ±10 %.
