# Validação

Esta página relata como o VektorRAN foi verificado além dos testes unitários: (1) uma comparação
caixa-preta com um simulador de referência independente, (2) a calibração completa da TR 38.901
§7.8.2 contra as curvas 3GPP R1-165975 e (3) a investigação do desvio de ~0,6 dB na SIR da
calibração de larga escala (§7.8.1). A calibração de larga escala em si (as 9 campanhas passam)
está documentada em [Referência de calibração](calibration_reference.pt.md). A avaliação de eficiência
espectral IMT-2020 (ITU-R M.2412 / M.2410, com os resultados de NR da 3GPP TR 37.910 como faixas de
referência) tem página própria, [Avaliação IMT-2020](imt2020.pt.md). A camada entre simuladores, uma comparação em condições equivalentes com o
5G-LENA (`nr` do ns-3), de código aberto, no seu cenário de calibração DenseA, que qualquer pessoa pode repetir,
está em [Comparação entre simuladores com o 5G-LENA](cross_sim_5glena.pt.md).

Versões, seções e links oficiais de download de todas as normas usadas aqui, e os valores de referência em CSV com a fonte: [Normas usadas](standards.pt.md) e `validation/reference/`.

Tudo aqui pode ser reexecutado a partir do repositório:

| o quê | comando | saídas |
|---|---|---|
| comparação com um simulador de referência (exige os dados da referência, ver §1.1) | `python validation/compare_reference.py --reference DIR` | `validation/results/<setup>/`, `validation/results/comparison.csv` |
| estudo de sensibilidade do desvio de SIR | `python validation/sir_offset_study.py` | `validation/results/sir_offset/` |
| calibração completa (§7.8.2) | `python validation/calibrate_full.py` | `validation/results/full_calibration/` |
| eficiência espectral IMT-2020 (ITU-R M.2412 / M.2410), ver [Avaliação IMT-2020](imt2020.pt.md) | `python scripts/imt2020_eval.py` | tabela no stdout, `--json ARQ` |
| comparação entre simuladores com o 5G-LENA (DenseA), ver [Comparação entre simuladores](cross_sim_5glena.pt.md) | `python scripts/cross_sim_5glena.py run/compare`, `scripts/5glena/` | `validation/results/cross_sim_5glena/` |
| testes | `pytest tests/validation` (`VEKTORRAN_SLOW=1` para os testes de campanha) | |

A pasta `validation/` não faz parte do pacote instalado.

## 1. Comparação caixa-preta com um simulador de referência

### 1.1 Método

A referência é **uma implementação de referência independente e privada** de um simulador em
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
`wrap_offsets_m`) e executa os mesmos escalonadores. As grandezas de larga escala são
comparadas enlace a enlace; as dinâmicas (vazão, BLER) como distribuições (média, p5, p50, p95,
distância KS de duas amostras).

Configuração comum: 2 GHz, 5 MHz (25 PRB, 15 kHz), BS 43 dBm (S1: 0 dBm), figura de ruído do UE
9 dB, CSI a cada slot com atraso de 1 slot, buffer cheio, constante de tempo do PF 100 slots,
5 slots de aquecimento, sem perda de acoplamento mínima.

| cenário | layout | canal | escalonadores | verificações |
|---|---|---|---|---|
| S1 `s1_awgn_single_cell` | 1 BS omni, 24 UEs de 40 m a 6 km em linha | espaço livre, AWGN | RR | SNR por UE; eficiência espectral vs SNR (abstração de enlace + cadeia CQI/MCS/TBS) |
| S2 `s2_hex21_geometry` | 7 sítios × 3 setores (ISD 500 m) em um toro de 1 km × 1 km, 210 UEs | espaço livre, AWGN, diagrama de 3 setores (15 dBi, 65°, 20 dB) | — | ganho de acoplamento por enlace, wrap-around, associação, SINR de banda larga |
| S3 `s3_hex21_uma_fullbuffer` | como S2 | probabilidade LOS e perda de percurso UMa da TR 38.901, todos os UEs outdoor, sem sombreamento, desvanecimento seletivo em frequência, 30 km/h | RR, PF, Max C/I | perda de percurso por enlace e estado LOS, CDFs de SINR / vazão, ordem dos escalonadores |
| S4 `s4_hex21_uma_harq_olla` | como S3 | como S3 | PF + HARQ (4 tx) + OLLA (alvo 10 %) | BLER, vazão |

**Diferenças esperadas** (motivo de as métricas dinâmicas serem comparadas como distribuições,
e não valor a valor): os dois simuladores usam abstrações de PHY diferentes (tabelas CQI/MCS,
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

**Situação (as 24 campanhas do R1-165975: UMa, UMi, InH × 6/30/60/70 GHz × configurações 1 e
2).** Com o modelo padrão (tabelas da TR 38.901 V17, SF do ganho de acoplamento tirado do vetor
de LSPs correlacionados):

* **UMa e UMi, todas as frequências:** passam o ganho de acoplamento, a SIR de banda larga, ASD,
  ZSD e as três métricas de valores singulares (σ2 fica fora do limiar do teste KS por ≤ 0,010 a 6 GHz e em UMi 70 GHz,
  percentis dentro da tolerância); o DS falha no KS, ASA e ZSA falham. A causa está explicada
  (§2.1): a referência de 2016 usou os parâmetros O2I da TR 38.900 V14.0.0 e um SF do ganho de
  acoplamento independente de DS/AS. Com essa configuração (`--variant 2016_sf_indep`) DS, ASA e
  ZSA também passam, exceto a cauda inferior do ZSA em UMi (KS 0,053–0,062, enlaces LOS, §2.1 item 8; a SIR de UMa 70 GHz fica fora do limiar do teste KS por 0,002).
  As falhas do ZSA de UMi ficam em 0,91–1,15 desvio-padrão entre empresas (dentro da dispersão da
  referência a 6/70 GHz, marginais a 30/60 GHz, §2.1 item 11). A falha da SIR dá 3,73 desvios-padrão
  por essa medida, mas as empresas concordam tanto (KS de uma empresa 0,014) que a medida não tem
  sentido ali; a falha está dentro do ruído de amostragem do KS.
* **InH (escritório aberto), todas as frequências:** com o modelo V17 padrão o ganho de
  acoplamento passa (InH 30 GHz configuração 1 falha por pouco, pior |Δ|/tol 1,07), a SIR falha
  por pouco na cauda superior, o DS falha a 6 e 60 GHz, os quatro espalhamentos angulares falham
  claramente (ASA por 3–5 tolerâncias) e na configuração 2 o σ1 falha na cauda inferior. A causa é
  o conjunto de parâmetros: a coluna InH-Office da 3GPP TR 38.900 V14.0.0 (2016-06), usada nas
  campanhas de 2016, difere da V17 na maioria dos valores (§2.1 item 7). Com ela e um SF do ganho
  de acoplamento independente (`--variant 2016_sf_indep`, configuração 1, 20 realizações) passam ganho
  de acoplamento, SIR, DS, ASD e ASA a 6/30/70 GHz e ZSD a 6/30 GHz (falhas só de KS: DS 0,056 a
  60 GHz, ZSD 0,081/0,059 a 60/70 GHz; 60 GHz tem 5 empresas); o ZSA tem os percentis dentro da
  tolerância, mas fica 0,04–0,07 dex abaixo e falha no KS (0,14–0,25). Na configuração 2
  (10 realizações) ganho de acoplamento e SIR passam, σ1 passa a 30–70 GHz, σ2 e σ1/σ2 falham no KS (a
  60 GHz também nos percentis, 1,02/1,01). As falhas de KS de DS/ZSD (1,07–1,66
  desvio-padrão entre empresas) e σ2, σ1/σ2 da configuração 2 (1,05–1,84; σ2 depende da leitura de
  Ω_UT,β) são marginais: coerentes com a dispersão entre as empresas da referência, não provadas
  por ela. O ZSA (1,32–2,20, desvio de mesmo sinal em todas as frequências) e o σ1 a 6 GHz na
  configuração 2 (2,13) continuam abertos (§2.1 item 11).

O modelo padrão não mudou (a V17 é a norma atual).

**Referência.** 3GPP R1-165975 (Samsung, *"E-mail discussion summary of the full scale
calibration"*, RAN1#85, 19 empresas; 16 em InH, 5 em InH 60 GHz), arquivo
<https://www.3gpp.org/ftp/email_discussions/RAN1/Archives/RAN1_ChM_Calibration/R1-165975.zip>
com `Phase2Config1Calibration_v35_CMCC.xlsx` e `Phase2Config2Calibration_v28_CMCC.xlsx`.
`scripts/calibrate_extract_r1_165975.py` os reduz (valores da CDF por empresa em 0..100 %) a
média/desvio/mín/máx/n entre empresas em `tests/calibration/r1_165975_full.csv` (as 12 planilhas
de cenário/frequência das duas configurações; DS/AS convertidos para log10 por empresa). Detalhes
em [Referência de calibração](calibration_reference.pt.md), §1.2. Regra de comparação C-3:
|Δ(p)| ≤ max(1 dB, 2s) (métricas em dB) ou max(0,05, 2s) (DS/AS em log10) em p = 5/10/50/90/95,
e KS ≤ 0,05.

**Implementação** (`validation/calibrate_full.py`). Larga escala do motor com
`shadowing/lsp_coupled` (SF e DS/AS/K sorteados juntos) e os raios de `fading/stochastic_38901`
em t = 0; configuração das Tab. 7.8-1/7.8-2 por campanha (20 MHz a 6 GHz, 100 MHz acima; 49/44 dBm
UMa/UMi a 6 GHz, 35 dBm acima, 24 dBm InH; InH escritório aberto, 12 sítios × 3 setores); as
antenas da Tab. 7.8-2 são montadas explicitamente:

* configuração 1: BS M=4, N=4, P=2, M_g=1, N_g=2 (0,5λ / 2,5λ, ±45°); porta 0 = os 16 elementos
  +45° do painel 0 com os pesos de inclinação (tilt) de coluna (102° UMa/UMi, 110° InH), sem panning;
* configuração 2: BS M=N=2, P=1, cada elemento uma porta (H é 2×4);
* UE: X-pol 0°/90° isotrópico, orientação Ω_UT,α ~ U[0°, 360°), **Ω_UT,β = 90°**, Ω_UT,γ = 0°
  (Tab. 7.8-2; `--ue-beta`, padrão 90).

Métricas por enlace servidor: ganho de acoplamento pelo RSRP da porta 0 (|H|² nos RBs e nas duas
antenas do UE, incluindo atrasos de cluster e fases dos raios), célula servidora pelo RSRP
máximo; SIR de banda larga (os 20 enlaces mais fortes de cada UE com desvanecimento, o resto com o
ganho de larga escala); DS pelas potências/atrasos dos percursos e ASD/ASA/ZSD/ZSA pelas
potências dos raios, incluindo o raio LOS, sem ponderação de antena, com a "definição circular de
espalhamento angular da TR 25.996" que a Tab. 7.8-2 prescreve (Anexo A da TR 25.996: rms
ponderado por potência dos ângulos com wrap, minimizado sobre um deslocamento comum Δ, buscado
em uma grade de 5° refinada para 0,5°; o desvio circular da eq. A-1 da TR 38.901 fica nas colunas
de diagnóstico `*_circ_*`); configuração 2: autovalores de HᴴH por PRB (= valores singulares ao
quadrado, só pequena escala e antena) e a razão entre eles.

Execuções: 20 realizações na configuração 1 de InH (7200 UEs; foi o primeiro e o mais barato conjunto de
campanhas, executado antes de o orçamento de CPU da máquina compartilhada impor 10 realizações), 10 realizações
nas outras campanhas (5700 UEs UMa/UMi, 3600 InH), semente 1. Com 10 realizações um valor de KS tem
ruído de amostragem de cerca de ±0,01, então resultados de KS entre 0,04 e 0,06 não são
significativos em nenhum sentido; `python validation/calibrate_full.py <campanhas> --drops 10 --jobs 2`
executa as campanhas em processos paralelos e junta o `summary.csv`; as realizações concluídas ficam em
cache em `validation/results/full_calibration/cache/` (não versionado), então uma execução
interrompida continua ao ser repetida com os mesmos argumentos.
`python validation/calibrate_full.py --report v17` imprime a matriz abaixo a partir do
`summary.csv`. `--merge` e `--report` usam só as linhas de resumo do `--ue-beta`
selecionado (padrão 90). `--sigma-report VARIANTE` lista as falhas de KS em unidades da dispersão
entre empresas (§2.1 item 11).

Modelo padrão (v17). ✓ = passa na C-3; ✗ a / b = pior |Δ|/tol em p5..p95 (≤ 1 passa) /
distância KS; "✗ ks" = só o critério KS falha. σ1, σ2 = maior/menor valor singular do PRB:

| campaign | CG | SIR | DS | ASD | ASA | ZSD | ZSA | σ1 | σ2 | σ1/σ2 |
|---|---|---|---|---|---|---|---|---|---|---|
| uma:6:1 | ✓ | ✓ | ✗ ks 0.108 | ✓ | ✗ 1.06 / 0.050 | ✓ | ✗ 4.85 / 0.211 |  |  |  |
| uma:30:1 | ✓ | ✓ | ✗ ks 0.112 | ✓ | ✗ 1.16 / 0.071 | ✓ | ✗ 4.87 / 0.213 |  |  |  |
| uma:60:1 | ✓ | ✓ | ✗ ks 0.113 | ✓ | ✗ ks 0.069 | ✓ | ✗ 4.84 / 0.212 |  |  |  |
| uma:70:1 | ✓ | ✓ | ✗ ks 0.075 | ✓ | ✗ 1.18 / 0.069 | ✓ | ✗ 4.85 / 0.211 |  |  |  |
| uma:6:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✗ ks 0.060 | ✓ |
| uma:30:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ | ✓ |
| uma:60:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ | ✓ |
| uma:70:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ | ✓ |
| umi:6:1 | ✓ | ✓ | ✗ ks 0.111 | ✓ | ✗ 1.36 / 0.071 | ✓ | ✗ 4.65 / 0.226 |  |  |  |
| umi:30:1 | ✓ | ✓ | ✗ ks 0.115 | ✓ | ✗ 1.24 / 0.076 | ✓ | ✗ 4.27 / 0.232 |  |  |  |
| umi:60:1 | ✓ | ✓ | ✗ ks 0.111 | ✓ | ✗ 1.23 / 0.072 | ✓ | ✗ 3.67 / 0.230 |  |  |  |
| umi:70:1 | ✓ | ✓ | ✗ 1.36 / 0.063 | ✓ | ✗ 1.13 / 0.087 | ✓ | ✗ 3.68 / 0.230 |  |  |  |
| umi:6:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✗ ks 0.057 | ✓ |
| umi:30:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ | ✓ |
| umi:60:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ | ✓ |
| umi:70:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✗ ks 0.055 | ✓ |
| inh:6:1 | ✓ | ✗ 1.50 / 0.064 | ✗ 1.06 / 0.086 | ✗ 1.72 / 0.185 | ✗ 4.03 / 0.463 | ✗ 2.67 / 0.211 | ✗ 1.93 / 0.216 |  |  |  |
| inh:30:1 | ✗ 1.07 / 0.042 | ✗ 1.56 / 0.059 | ✓ | ✗ 1.79 / 0.193 | ✗ 4.62 / 0.381 | ✗ 2.17 / 0.181 | ✗ 1.94 / 0.338 |  |  |  |
| inh:60:1 | ✓ | ✗ 1.41 / 0.053 | ✗ 1.71 / 0.034 | ✗ 1.52 / 0.172 | ✗ 3.23 / 0.313 | ✗ 1.41 / 0.164 | ✗ 1.07 / 0.337 |  |  |  |
| inh:70:1 | ✓ | ✗ 1.20 / 0.058 | ✓ | ✗ 1.71 / 0.196 | ✗ 4.57 / 0.336 | ✗ 1.70 / 0.180 | ✗ 1.63 / 0.429 |  |  |  |
| inh:6:2 | ✓ | ✗ 1.06 / 0.066 |  |  |  |  |  | ✗ 1.24 / 0.132 | ✗ ks 0.086 | ✗ ks 0.111 |
| inh:30:2 | ✓ | ✗ 1.33 / 0.075 |  |  |  |  |  | ✗ 1.51 / 0.117 | ✗ ks 0.072 | ✗ ks 0.067 |
| inh:60:2 | ✓ | ✗ 1.20 / 0.069 |  |  |  |  |  | ✗ 1.74 / 0.093 | ✗ ks 0.090 | ✗ ks 0.065 |
| inh:70:2 | ✓ | ✗ 1.10 / 0.069 |  |  |  |  |  | ✗ 1.25 / 0.106 | ✗ ks 0.073 | ✓ |

Variante `2016_sf_indep` (parâmetros O2I da TR 38.900 V14.0.0, SF do ganho de acoplamento
independente de DS/AS; UMa/UMi configurações 1 e 2, 10 realizações). Em InH as tabelas 2016 são a coluna
InH-Office da TR 38.900 V14.0.0 (§2.1 item 7; configuração 1 com 20 realizações, configuração 2 com 10
realizações):

| campaign | CG | SIR | DS | ASD | ASA | ZSD | ZSA | σ1 | σ2 | σ1/σ2 |
|---|---|---|---|---|---|---|---|---|---|---|
| uma:6:1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |  |  |
| uma:30:1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |  |  |
| uma:60:1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |  |  |
| uma:70:1 | ✓ | ✗ ks 0.052 | ✓ | ✓ | ✓ | ✓ | ✓ |  |  |  |
| uma:6:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✗ ks 0.056 | ✓ |
| uma:30:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ | ✓ |
| uma:60:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ | ✓ |
| uma:70:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ | ✓ |
| umi:6:1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ ks 0.053 |  |  |  |
| umi:30:1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ ks 0.062 |  |  |  |
| umi:60:1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ ks 0.061 |  |  |  |
| umi:70:1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ ks 0.061 |  |  |  |
| umi:6:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ | ✓ |
| umi:30:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ | ✓ |
| umi:60:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ | ✓ |
| umi:70:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ | ✓ |
| inh:6:1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ ks 0.139 |  |  |  |
| inh:30:1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ ks 0.166 |  |  |  |
| inh:60:1 | ✓ | ✓ | ✗ ks 0.056 | ✓ | ✓ | ✗ ks 0.081 | ✗ ks 0.252 |  |  |  |
| inh:70:1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ ks 0.059 | ✗ ks 0.171 |  |  |  |
| inh:6:2 | ✓ | ✓ |  |  |  |  |  | ✗ ks 0.077 | ✗ ks 0.173 | ✗ ks 0.121 |
| inh:30:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✗ ks 0.169 | ✗ ks 0.138 |
| inh:60:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✗ 1.02 / 0.186 | ✗ 1.01 / 0.163 |
| inh:70:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✗ ks 0.146 | ✗ ks 0.119 |

Variante `2016` em InH (coluna InH-Office da TR 38.900 V14.0.0 com o SF acoplado do vetor de
LSPs; mesmas realizações): o DS falha no KS (0,10–0,14; a 60 GHz também no p5, 2,08), ASD/ASA falham no
KS (0,05–0,10), o ZSA falha e a SIR falha por pouco a 6/30 GHz; a anticorrelação SF–DS/AS do
vetor de LSPs enviesa os enlaces servidores escolhidos, como em UMa/UMi (§2.1 item 4). Também em
InH a referência corresponde a um SF do ganho de acoplamento independente:

| campaign | CG | SIR | DS | ASD | ASA | ZSD | ZSA | σ1 | σ2 | σ1/σ2 |
|---|---|---|---|---|---|---|---|---|---|---|
| inh:6:1 | ✓ | ✗ 1.13 / 0.038 | ✗ ks 0.133 | ✗ ks 0.063 | ✗ ks 0.099 | ✓ | ✗ 1.08 / 0.175 |  |  |  |
| inh:30:1 | ✓ | ✗ 1.11 / 0.036 | ✗ ks 0.127 | ✗ ks 0.072 | ✗ ks 0.102 | ✓ | ✗ ks 0.203 |  |  |  |
| inh:60:1 | ✓ | ✓ | ✗ 2.08 / 0.144 | ✗ ks 0.052 | ✗ ks 0.068 | ✗ ks 0.065 | ✗ 1.07 / 0.290 |  |  |  |
| inh:70:1 | ✓ | ✓ | ✗ ks 0.097 | ✗ ks 0.072 | ✗ ks 0.094 | ✓ | ✗ ks 0.205 |  |  |  |
| inh:6:2 | ✓ | ✗ 1.26 / 0.054 |  |  |  |  |  | ✗ ks 0.085 | ✗ ks 0.134 | ✗ ks 0.088 |
| inh:30:2 | ✓ | ✗ 1.06 / 0.051 |  |  |  |  |  | ✗ ks 0.060 | ✗ ks 0.135 | ✗ ks 0.102 |
| inh:60:2 | ✓ | ✓ |  |  |  |  |  | ✗ 1.18 / 0.049 | ✗ ks 0.151 | ✗ ks 0.126 |
| inh:70:2 | ✓ | ✗ ks 0.051 |  |  |  |  |  | ✗ ks 0.061 | ✗ ks 0.117 | ✗ ks 0.088 |

Os CSVs por campanha (todos os percentis) e o `summary.csv` (deltas, tolerâncias, KS, variante,
downtilt do UE) estão em `validation/results/full_calibration/`. As métricas de valores singulares
da planilha ("10log10(1st/2nd singular value)") batem com os nossos autovalores de HᴴH em dB
(valores singulares ao quadrado) com diferença de até 1 dB na mediana, então as duas convenções
coincidem.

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
   correlações LOS/NLOS de UMa/UMi conferidos são idênticos (InH difere, item 7). A cauda inferior do ZSA (p5 3,6° contra 6,3° na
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
   `test_annex_a_as_matches_circular_for_small_spreads`). A (C-4) de `docs/specs/calibration.md`
   agora traz a fórmula do Anexo A da TR 25.996; a eq. A-1 é a (C-4b), só diagnóstico.
4. **Acoplamento do SF.** O deslocamento uniforme de −0,1 dex no DS vem da seleção da célula
   servidora combinada com a anticorrelação SF–DS do vetor de LSPs (−0,5 em O2I, −0,4 em
   LOS/NLOS): os enlaces escolhidos (fortes) têm DS baixo. Com o SF do ganho de acoplamento
   sorteado independente de DS/AS (`*_sf_indep`, isto é, `shadowing/spatial` no ganho de
   acoplamento e o gerador de LSPs próprio do desvanecimento) o DS coincide. Usar no ganho de
   acoplamento o SF do vetor de LSPs é o que descrevem os passos 4/12 da TR 38.901, então o padrão
   o mantém; as empresas da referência aparentemente não o fizeram (inferência, não declarado no
   R1-165975).
5. **UEs O2I** fazem parte das CDFs de referência (a Tab. 7.8-2 usa o sorteio de posições da Tab. 7.8-1, 80 %
   internos); excluí-los não é uma explicação.
6. **Orientação do UE (o script de calibração agora segue a Tab. 7.8-2 literalmente).** A
   Tab. 7.8-2 fixa Ω_UT,β = 90° (também listado na [verificação de normas](standards_check.pt.md),
   linha 7); o script usava β = 0. Com β = 90° na rotação da §7.1.3 (β = downtilt em torno de y')
   o par X-pol fica girado de modo que uma onda de polarização vertical vinda do horizonte acopla
   no elemento de 90° (`test_ue_orientation_tab_7_8_2`). O valor é ambíguo: a Tab. 7.8-1 dá a inclinação
   da BS na convenção zenital (102° = 12° abaixo do horizonte, 90° = horizontal), e se
   Ω_UT,β = 90° segue essa convenção significa um UE sem inclinação, isto é, β = 0 na rotação da
   §7.1.3. O ganho de acoplamento, a SIR e os espalhamentos angulares não dependem disso (o par
   capta todo o campo transversal; os espalhamentos não têm ponderação de antena); os valores
   singulares sim, e a evidência é mista. InH configuração 2, mediana de σ2: −25,3 dB (β = 0) →
   −21,6 dB (β = 90°) contra −19,0 dB na referência; σ1/σ2 36,5 → 32,7 dB (referência 28,9), isto
   é, melhor com 90°. UMa/UMi configuração 2 a 6 GHz: mediana de σ2 a −0,2 dB da referência com
   β = 0 e +0,9 dB com β = 90° (σ1/σ2 +0,5 / −0,6 dB), isto é, σ2 melhor com 0 (os dois passam na
   regra dos percentis; com β = 90° σ2 fica fora do limiar do teste KS por ≤ 0,010). O script usa a leitura literal
   (`--ue-beta`, padrão 90; `--ue-beta 0` reproduz as execuções anteriores); todas as campanhas
   foram refeitas. Só o script de calibração aplica isso: o `fading/stochastic_38901` do motor
   mantém a orientação do UE com β = γ = 0 (só azimute, `ray_base.py`), então as simulações
   não mudam.
7. **Espalhamentos angulares em InH: a coluna InH-Office da TR 38.900 V14.0.0.** 98 % dos enlaces
   servidores InH são LOS (escritório aberto). Nossas tabelas padrão batem valor a valor com a
   TR 38.901 V16.0.0/V17, Tab. 7.5-6 Parte 2 e Tab. 7.5-10, e os espalhamentos realizados dos
   enlaces LOS ficam 0,12 dex abaixo dos LSPs sorteados porque o raio LOS (K ≈ 7 dB) domina o rms
   ponderado por potência (uma reimplementação independente dos passos 5–7 dá a mesma compressão
   com diferença de até 0,03 dex). A coluna InH da 3GPP TR 38.900 V14.0.0 (2016-06; arquivo
   `Specs/archive/38_series/38.900/38900-e00.zip`, lido como dado não confiável), a versão das
   campanhas de 2016, difere da V17 em quase todos os valores (V14.0.0 / V17, L = log10(1+fc), fc
   em GHz):
   * LOS: µlgDS −0,01L−7,79 / −0,01L−7,692, σlgDS −0,16L+0,50 / 0,18; µlgASA −0,19L+1,86 /
     −0,19L+1,781, σlgASA 0,12L / 0,12L+0,119; µlgZSA −0,26L+1,21 / −0,26L+1,44, σlgZSA
     −0,04L+0,17 / −0,04L+0,264; µlgZSD −1,43L+2,25 / −1,43L+2,228, σlgZSD 0,13L+0,15 /
     0,13L+0,30; fator K µ 0,84L+2,12 / 7 dB, σ −0,58L+6,19 / 4 dB (2,8–3,7 dB em vez de 7 dB a
     6–70 GHz); N = 8 / 15 clusters; r_τ 2,15 / 3,6; XPR 15±3 / 11±4 dB; ASD de cluster 7° / 5°,
     ASA de cluster −6,2L+16,72 / 8°, ZSA de cluster −3,85L+10,28 / 9°; ASD 1,60±0,18 e ζ = 6 dB
     iguais;
   * NLOS: µlgDS −0,28L−7,29 / −0,28L−7,173, σlgDS 0,10L+0,11 / 0,10L+0,055; lgASD 1,49±0,17 /
     1,62±0,25; µlgASA −0,11L+1,80 / −0,11L+1,863, σlgASA 0,12L / 0,12L+0,059; µlgZSA
     −0,15L+1,04 / −0,15L+1,387, σlgZSA −0,09L+0,24 / −0,09L+0,746; lgZSD 1,37±0,38 /
     1,08±0,36; N = 10 / 19; r_τ 1,84 / 3,0; XPR 12±7 / 10±4 dB; ASD de cluster 3° / 5°, ASA de
     cluster −13,0L+30,53 / 11°, ZSA de cluster −3,72L+10,25 / 9°;
   * correlações cruzadas (DS/ASD/ASA vs SF e os pares com K são iguais à V17), LOS: ZSA–SF
     −0,1 (V17 0,3), ZSD–ASD 0,2 (0,5), ZSA–ASD 0,2 (0), ZSD–ASA 0,1 (0), ZSA–ASA 0,3 (0,5),
     ZSD–ZSA 0,2 (0); NLOS: ZSA–SF −0,1 (0), ZSD–DS −0,1 (−0,27), ZSA–DS −0,1 (−0,06), ZSD–ASD
     0,3 (0,35), ZSA–ASD 0,2 (0,23), ZSD–ASA 0,1 (−0,08), ZSA–ASA 0 (0,43), ZSD–ZSA 0,4 (0,42).
     As duas matrizes são positivas definidas (menores autovalores 3·10⁻⁴ LOS, 0,22 NLOS). Uma
     transcrição anterior deste trabalho tinha perdido os sinais de menos (travessão U+2013) de
     cinco células (LOS ASA–SF −0,5, ASD–SF −0,4, DS–SF −0,8; NLOS ASA–SF −0,4, DS–SF −0,5), o que
     fazia a matriz LOS parecer não positiva definida; os valores foram relidos das partes de texto
     do documento e todos os resultados abaixo foram refeitos;
   * distâncias de correlação de ZSA/ZSD 3 m (V17: 4 m). A V14.0.0 define a coluna InH para
     fc > 6 GHz; o piso fc < 6 GHz → 6 GHz é a convenção da V17, reusada. Iguais: perda de percurso e σ_SF
     (Tab. 7.4.1-1), probabilidade de LOS (Tab. 7.4.2-1), offset de ZOD 0, as tabelas C_φ/C_θ, o
     layout da Tab. 7.2-2 e os ajustes InH das Tab. 7.8-1/7.8-2.

   Implementado como parte de `table_version: "2016"` (só para calibração; padrão `"v17"` e
   goldens inalterados; testes em `tests/validation/test_table_versions.py`). **Resultado: a
   hipótese se confirma para DS, ASD, ASA e ZSD, não para o ZSA.** Com a coluna InH da V14.0.0 e
   um SF do ganho de acoplamento independente, DS, ASD e ASA passam na C-3 a 6/30/70 GHz (deltas
   das medianas ≤ 0,017 dex), onde o ASA falhava por 3–5 tolerâncias com a V17, e o ZSD passa a
   6/30 GHz; o fator K menor remove a maior parte da compressão pelo raio LOS. Falhas só de KS: DS
   a 60 GHz (0,056), ZSD a 60/70 GHz (0,081/0,059; mediana −0,075/−0,039 dex). O **ZSA** continua
   0,04–0,07 dex abaixo da referência na mediana em todas as frequências: percentis dentro da
   tolerância (pior 0,94), KS 0,14–0,25. A causa não foi identificada: os passos de ZOA da
   V14.0.0 (numeração da V14.0.0: eqs. 7.13–7.17, C_θ^LOS = C_θ·(1,3086 + 0,0339K − 0,0077K² +
   0,0002K³), conferidos nos objetos de equação do documento) são os implementados. Continuação no
   item 11 (o KS do ZSD a 60/70 GHz e σ2, σ1/σ2 da configuração 2 são marginais diante da dispersão
   entre empresas; o ZSA continua aberto).
8. **ZSA em UMi (variante 2016).** A falha restante é a cauda inferior (p5 0,63 vs 0,74). 69 %
   dos UEs no decil inferior de ZSA são enlaces LOS externos (11 % de todos os UEs; ZSA mediano
   0,67, µlgZSA LOS de UMi na V17 = 0,645 a 6 GHz), isto é, a mesma população de enlaces LOS de
   InH.
9. **Ganho de acoplamento e SIR em InH.** Com a coluna InH de 2016 e SF independente ambos passam em
   todas as campanhas; com o SF acoplado o ganho de acoplamento passa em todas e a SIR falha por
   pouco a 6/30 GHz (configuração 2: também KS 0,051 a 70 GHz). Com as tabelas V17 e o SF acoplado padrão o ganho de acoplamento passa,
   exceto em InH 30 GHz (pior 1,07); com SF independente passa em todas as frequências
   (KS ≤ 0,033) e a SIR passa a 60/70 GHz (6/30 GHz: pior 1,0–1,2 na cauda superior). Uma sonda
   que alarga o ZSD em +0,2 dex não muda o ganho de acoplamento, então ele não é consequência do
   desvio de ZSD.
10. **60/70 GHz** se comportam como 6/30 GHz em UMa/UMi (as mesmas métricas passam/falham, mesmos
    deltas dentro do ruído de amostragem); nada específico da frequência foi encontrado. A
    referência de InH 60 GHz tem só 5 empresas.
11. **Falhas de KS restantes de `2016_sf_indep` medidas contra a dispersão entre empresas.** O
    critério de KS compara com a CDF média entre empresas. Uma empresa cuja CDF esteja deslocada de
    um desvio-padrão entre empresas s(p50) tem, contra essa média, KS ≈ s(p50) · 0,8 /
    (x̄(p90) − x̄(p10)) (`ks_one_sigma` em `validation/calibrate_full.py`; `--sigma-report
    2016_sf_indep` imprime o KS e a razão KS / esse valor, escrita "σ" abaixo). 0,8 / (x̄(p90) −
    x̄(p10)) é a densidade média da CDF entre p10 e p90, não o seu pico (≈ 22 % menor para uma
    gaussiana), então o KS de uma empresa é subestimado e as razões ficam superestimadas, isto é,
    conservadoras. A medida ignora o nosso próprio ruído de amostragem (10 realizações: KS ±0,01) e o
    número pequeno de empresas (5 em InH 60 GHz), e não tem sentido onde as empresas concordam mais
    do que esse ruído: a SIR de UMa 70 GHz, KS 0,052, dá 3,73 σ só porque o KS de uma empresa é
    0,014. **Regra:** ≤ 1 σ = dentro da dispersão da referência; 1–2 σ = marginal, não resolvido só
    pela dispersão; > 2 σ = aberto. KS de uma empresa: ZSA de UMi 0,054–0,061, DS de InH a 60 GHz
    0,053, ZSD de InH a 60/70 GHz 0,049/0,051, σ2 e σ1/σ2 de InH 0,086–0,123, ZSA de InH
    0,063–0,146. Classificação:
    * **Dentro da dispersão (≤ 1 σ):** ZSA de UMi a 6 e 70 GHz (0,91 / 0,99 σ).
    * **Marginal (1–2 σ):** ZSA de UMi a 30/60 GHz (1,15 / 1,06 σ), DS de InH a 60 GHz (1,07 σ),
      ZSD de InH a 70 GHz (1,16 σ) e a 60 GHz (1,66 σ, 5 empresas; o seu p50 fica 0,007 dex abaixo
      da menor empresa, isto é, fora do envelope). Em p1–p95 as curvas de ZSA de UMi, DS de InH a
      60 GHz (exceto o p5, 0,017 dex abaixo da menor empresa) e ZSD de InH a 70 GHz ficam dentro do
      envelope mín–máx das empresas. A cauda inferior do ZSA de UMi é onde as empresas mais
      divergem: s = 0,19/0,11/0,07 dex em p1/p3/p5 (p1 mín–máx 0,25–0,79); o nosso p5 é 0,626
      contra o mínimo das empresas 0,605. O modelo não muda; coerente com a dispersão da
      referência, mas não provado por ela.
    * **Marginal (1–2 σ), configuração 2 de InH:** σ2 1,41–1,84 σ, σ1/σ2 1,05–1,62 σ. As empresas
      diferem em 3,3–4,3 dB na mediana (6 GHz mín–máx −24,0 … −10,3 dB). As duas leituras de
      Ω_UT,β (item 6) ficam dentro dessa faixa e cercam a média: σ2 mediano −14,7 dB (β = 90°) /
      −22,2 dB (β = 0°) a 6 GHz, referência −19,0 dB; −16,8 / −23,3 dB a 60 GHz, referência
      −22,3 dB (`--ue-beta 0`, 10 realizações: a 60 GHz passam então σ1 e σ2 e σ1/σ2 fica fora do limiar do teste KS por 0,052;
      a 6 GHz KS de σ2 0,173 → 0,115, σ1/σ2 0,121 → 0,141). A média das empresas fica entre as duas
      leituras, como esperado se ambas foram usadas: **coerente com a dispersão da referência mais
      a ambiguidade de Ω_UT,β, não provado**; a leitura literal continua o padrão.
    * Configuração 2 de UMa/UMi com `2016_sf_indep` (executada agora, 10 realizações): todas as métricas
      passam, exceto σ2 de UMa 6 GHz (KS 0,056; v17 0,060), dentro do ruído de amostragem do KS.
    * **Aberto (> 2 σ, ou desvio de mesmo sinal em todas as frequências):** ZSA de InH, 2,20 σ a
      6 GHz e 1,84 / 1,72 / 1,32 σ a 30/60/70 GHz, sempre abaixo da referência; σ1 da configuração
      2 de InH a 6 GHz (KS 0,077 = 2,13 σ; 0,087 com β = 0°). A nossa CDF de ZSA acompanha as
      empresas mais baixas (no mínimo das empresas em p30–p70 a 6/30/60 GHz). Sondas: (a) C_θ^NLOS
      também para enlaces LOS, i.e. sem a correção de fator K da eq. 7.5-15
      (`fading/stochastic_38901` `los_zenith_scaling: false`, `--variant 2016_sf_indep_cnlos`; InH,
      UMi, UMa 6 GHz configuração 1, 10 realizações): KS do ZSA de InH 0,139 → 0,069, mas a mediana passa
      do alvo em +0,020 dex, e o ZSD, que passava, falha (KS 0,029 → 0,095, mediana +0,055 dex); KS
      do ZSA de UMi 0,053 → 0,046 com o p5 inalterado; UMa inalterada. Rejeitada: não há melhora
      consistente, e a eq. 7.14 da V14.0.0 (conferida no objeto de equação do documento) prescreve
      a correção. (b) Um Monte Carlo independente dos passos 5–7 para um enlace LOS de InH: um ZSA
      de cluster × 1,3 só eleva a cauda inferior (+0,036 dex em p5, +0,008 em p95); um deslocamento
      de +0,06–0,08 dex em µlgZSA reproduziria o desvio a 60 GHz, mas nenhum dos dois tem apoio no
      texto da V14.0.0. Resolver isso exige as curvas por empresa ou as versões preliminares
      anteriores à V14.0.0.

Estudo de variantes (configuração 1, 10 realizações cada, downtilt do UE 90°; pior |Δ|/tol / KS, ✓ = passa na C-3):

| campaign | variant | DS | ASA | ZSA | ASA (eq. A-1) |
|---|---|---|---|---|---|
| uma:6:1 | v17 | 0.83 / 0.108 ✗ | 1.06 / 0.050 ✗ | 4.85 / 0.211 ✗ | 1.67 / 0.078 ✗ |
| uma:6:1 | v17_sf_indep | 0.52 / 0.017 ✓ | 1.12 / 0.052 ✗ | 4.73 / 0.213 ✗ | 1.81 / 0.074 ✗ |
| uma:6:1 | 2016 | 0.80 / 0.110 ✗ | 0.60 / 0.082 ✗ | 0.45 / 0.052 ✗ | 1.63 / 0.119 ✗ |
| uma:6:1 | 2016_sf_indep | 0.54 / 0.020 ✓ | 0.36 / 0.034 ✓ | 0.19 / 0.031 ✓ | 1.27 / 0.077 ✗ |
| umi:6:1 | v17 | 0.74 / 0.111 ✗ | 1.36 / 0.071 ✗ | 4.65 / 0.226 ✗ | 1.98 / 0.081 ✗ |
| umi:6:1 | v17_sf_indep | 0.18 / 0.024 ✓ | 1.19 / 0.059 ✗ | 4.67 / 0.225 ✗ | 1.71 / 0.068 ✗ |
| umi:6:1 | 2016 | 0.76 / 0.109 ✗ | 1.27 / 0.066 ✗ | 0.85 / 0.053 ✗ | 1.91 / 0.105 ✗ |
| umi:6:1 | 2016_sf_indep | 0.18 / 0.020 ✓ | 0.68 / 0.031 ✓ | 0.80 / 0.053 ✗ | 1.40 / 0.068 ✗ |
| uma:30:1 | v17 | 0.63 / 0.112 ✗ | 1.16 / 0.071 ✗ | 4.87 / 0.213 ✗ | 1.76 / 0.071 ✗ |
| uma:30:1 | 2016_sf_indep | 0.33 / 0.020 ✓ | 0.25 / 0.036 ✓ | 0.21 / 0.025 ✓ | 1.21 / 0.067 ✗ |
| umi:30:1 | v17 | 0.85 / 0.115 ✗ | 1.24 / 0.076 ✗ | 4.27 / 0.232 ✗ | 1.83 / 0.082 ✗ |
| umi:30:1 | 2016_sf_indep | 0.26 / 0.026 ✓ | 0.60 / 0.034 ✓ | 0.74 / 0.062 ✗ | 1.32 / 0.064 ✗ |
| uma:70:1 | v17 | 0.77 / 0.075 ✗ | 1.18 / 0.069 ✗ | 4.85 / 0.211 ✗ | 1.71 / 0.074 ✗ |
| uma:70:1 | 2016_sf_indep | 0.53 / 0.045 ✓ | 0.44 / 0.038 ✓ | 0.31 / 0.046 ✓ | 1.34 / 0.082 ✗ |
| umi:70:1 | v17 | 1.36 / 0.063 ✗ | 1.13 / 0.087 ✗ | 3.68 / 0.230 ✗ | 1.72 / 0.078 ✗ |
| umi:70:1 | 2016_sf_indep | 0.67 / 0.038 ✓ | 0.35 / 0.042 ✓ | 0.61 / 0.061 ✗ | 1.42 / 0.085 ✗ |

O DS é corrigido só pela independência do SF; o ZSA só pelos parâmetros O2I de 2016; o ASA
precisa dos dois e da definição da TR 25.996 (com a eq. A-1 falha em todas as variantes). A falha
restante do ZSA em UMi (KS 0,053–0,062, percentis dentro da tolerância) é a cauda inferior LOS
(item 8). Testes lentos (`VEKTORRAN_SLOW=1`, 3 realizações, margem de 1,5× na tolerância):
`test_full_calibration_6ghz_vs_r1_165975` (modelo padrão, as métricas que passam),
`test_full_calibration_high_freq_vs_r1_165975` (UMa 70 GHz configuração 1, UMi 60 GHz
configuração 2), `test_full_calibration_inh_coupling_gain` (InH 6 GHz configuração 2) e
`test_full_calibration_6ghz_2016_variant_spreads` (variante 2016, DS/ASA/ZSA/ASD/ZSD).

## 3. O desvio de 0,6 dB na SIR da calibração de larga escala

As campanhas de larga escala passam, mas a SIR de geometria de UMa e UMi fica 0,5–0,7 dB abaixo
da média entre empresas em torno da mediana em todas as frequências (a SIR não depende da
frequência, da perda O2I nem da potência de transmissão, então uma só causa explica as seis
campanhas). `validation/sir_offset_study.py` executa de novo UMa/UMi 6 GHz (20 realizações, 11 400 UEs)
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
* É **insensível a toda escolha conforme a norma** que identificamos como ambígua: sorteio de UEs por
  setor ou uniforme na área, granularidade de LOS e de sombreamento, sombreamento espacialmente
  correlacionado ou i.i.d., correlação de SF entre sítios de 0,5 (todos a ±0,15 dB da base).
  Tirar o sombreamento por completo só o reduz para −0,48 / −0,24 dB.
* **É** sensível à quantidade de interferência dos anéis externos e lóbulos laterais (sondas fora
  da norma): sem wrap-around ele vira +0,95 / +0,75 dB; um limite de 20 dB de frente-costas/lóbulo
  lateral do elemento ou um único elemento com inclinação mecânica de 12° o pioram em 1–4 dB. Um desvio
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

1. **§7.8.2** (§2.1): DS/ASA/ZSA de UMa/UMi explicados pelo conjunto de parâmetros de 2016 (O2I)
   e pelo acoplamento do SF; com `--variant 2016_sf_indep` só o ZSA em UMi (cauda inferior LOS)
   fica fora do limiar do teste KS por ≤ 0,012, i.e. 0,91–1,15 desvio-padrão entre empresas (§2.1 item 11: dentro da
   dispersão da referência a 6/70 GHz, marginal a 30/60 GHz). InH: DS/ASD/ASA/ZSD explicados pela
   coluna InH-Office da TR 38.900 V14.0.0 (§2.1 item 7); as falhas de KS do DS a 60 GHz, do ZSD a
   60/70 GHz (1,07–1,66) e de σ2, σ1/σ2 na configuração 2 (1,05–1,84; ambiguidade de Ω_UT,β) são
   marginais: coerentes com a dispersão entre empresas, não provadas (§2.1 item 11). **Continua
   aberto: o ZSA de InH** (0,04–0,07 dex abaixo, KS 0,14–0,25 = 1,32–2,20 desvios-padrão entre
   empresas, mesmo sinal em todas as frequências; a sonda de C_θ^LOS foi rejeitada) e o σ1 da
   configuração 2 de InH a 6 GHz (KS 0,077 = 2,13). Configuração 2 de UMa/UMi com `2016_sf_indep`: tudo passa (σ2 de UMa
   6 GHz KS 0,056).
2. **BLER com CSI envelhecida sem OLLA** (§1.3): os escalonadores oportunistas do VektorRAN são bem
   mais sensíveis a um atraso de 1 slot no CQI a 30 km/h do que a referência. Fisicamente
   coerente, mas convém examinar como o CQI é quantizado por sub-banda (diferencial de 2 bits) e se
   deveria existir um recuo de CQI sem OLLA.
3. **UEs entre os limiares de CQI 1 e MCS 0** são escalonados em MCS 0 com ~20 % de BLER
   (`cqi0_policy` só cobre o CQI 0). Pode-se acrescentar uma opção "inelegível abaixo do limiar
   de MCS 0".
4. **Desvio de SIR** (§3): explicado como dentro da dispersão das empresas; não corrigido.
5. A comparação com a referência usa uma única semente (210 UEs); as caudas (p5/p95) têm
   incerteza de amostragem de ~±0,5 dB / ±10 %.
