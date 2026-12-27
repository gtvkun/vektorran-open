# Normas usadas

Esta página lista todas as normas e contribuições da 3GPP em que se apoiam a calibração do VektorRAN,
a sua avaliação IMT-2020 e os seus modelos: a versão exata, as seções e tabelas usadas, para que o
documento serve no VektorRAN em uma frase simples, e onde baixá-lo no site oficial. Os números com os
quais o código é conferido estão em pequenos arquivos CSV, com a fonte, em
[`validation/reference/`](https://github.com/gtvkun/vektorran-open/tree/main/validation/reference).
A conferência item a item dos valores está na página [Conferência com as normas](standards_check.pt.md).

Para baixar os documentos para uma pasta local `standards_cache/`, ignorada pelo git:

```bash
python scripts/fetch_standards.py --list      # o que está no manifesto
python scripts/fetch_standards.py --dry-run   # o que seria baixado (sem rede)
python scripts/fetch_standards.py             # baixa tudo o que tem URL oficial direta
python scripts/fetch_standards.py --only tr38901-v17.0.0
```

O script usa só HTTPS e o arquivo oficial da 3GPP, não descompacta nem abre os arquivos, e confere o
SHA-256 (um valor conhecido quando o manifesto tem um; senão, o valor visto no primeiro download,
guardado em `standards_cache/manifest.lock.json`). Para os relatórios da ITU-R e para os documentos da
3GPP cuja versão exata o código não fixa, ele imprime a página oficial.

Os nomes dos arquivos da 3GPP codificam a versão: `38901-h00.zip` é a V17.0.0 (versão principal
10 = `a`, 11 = `b`, …, 16 = `g`, 17 = `h`, 19 = `j`).

## Direitos autorais

As especificações e contribuições da 3GPP são © dos Parceiros Organizacionais da 3GPP (ARIB, ATIS,
CCSA, ETSI, TSDSI, TTA, TTC), e as Recomendações e Relatórios da ITU-R são © da ITU. Eles estão
disponíveis gratuitamente nos sites oficiais indicados abaixo. **Eles não são redistribuídos neste
repositório**, e `standards_cache/` é excluída do git. Os arquivos CSV em `validation/reference/` e
`tests/calibration/` contêm só valores numéricos (e estatísticas resumidas de resultados publicados)
citados, com documento, versão e tabela, para que o código possa ser conferido com eles; nenhum texto
dos documentos é reproduzido. Esta nota descreve o que o projeto faz; não é aconselhamento jurídico.

## 1. Calibração e avaliação

| documento | versão | seções / tabelas usadas | para que serve no VektorRAN | download oficial |
|---|---|---|---|---|
| 3GPP TR 38.901, *Study on channel model for frequencies from 0.5 to 100 GHz* | **V17.0.0** (modelos e calibração); V16.0.0 (investigação da calibração) | §7.4 perda de percurso, probabilidade de LOS, O2I (Tab. 7.4.1-1, 7.4.2-1, 7.4.3-2); §7.5 desvanecimento rápido e parâmetros de larga escala (Tab. 7.5-6); §7.6 consistência espacial; §7.8 calibração (Tab. 7.8-1, 7.8-2) | O modelo de canal de rádio da 3GPP: como o sinal enfraquece com a distância e as paredes e como são os seus ecos em cenários urbanos, rurais e internos; a §7.8 também define as campanhas de calibração que todo simulador deve reproduzir. | [pasta 38.901](https://www.3gpp.org/ftp/Specs/archive/38_series/38.901/) (`38901-h00.zip`, `38901-g00.zip`) |
| 3GPP TR 38.900, *Study on channel model for frequency spectrum above 6 GHz* | **V14.0.0** (2016-06) | Tab. 7.5-6 (colunas UMa/UMi O2I e InH-Office) | A antecessora da TR 38.901 que as empresas usaram na calibração de 2016; o VektorRAN oferece as suas tabelas (`table_version: "2016"`) só para reproduzir essa calibração. | [pasta 38.900](https://www.3gpp.org/ftp/Specs/archive/38_series/38.900/) (`38900-e00.zip`) |
| 3GPP TR 25.996, *Spatial channel model for MIMO simulations* | V19.0.0 | Anexo A (espalhamento angular circular) | Define como se mede o espalhamento dos ângulos de chegada e de partida, como a Tab. 7.8-2 da TR 38.901 exige na calibração completa. | [pasta 25.996](https://www.3gpp.org/ftp/Specs/archive/25_series/25.996/) (`25996-j00.zip`) |
| 3GPP TR 36.873, *Study on 3D channel model for LTE* | V12.7.0 | Tab. 6-1 (altura do UE e andares) | Coloca os usuários internos nos andares dos prédios, como pedem os cenários da TR 38.901 e da M.2412. | [pasta 36.873](https://www.3gpp.org/ftp/Specs/archive/36_series/36.873/) (`36873-c70.zip`) |
| 3GPP **R1-165974** (RAN1#85, Samsung), *E-mail discussion summary of the large scale calibration* | como submetida (maio de 2016) | anexo `Phase1Calibration_v42_CMCC.xlsx` | Os resultados de 21 empresas na calibração de larga escala da TR 38.901 §7.8.1; as CDFs de ganho de acoplamento e de geometria do VektorRAN são comparadas com eles. Estatísticas resumidas: `tests/calibration/r1_165974_large_scale.csv`. | [R1-165974.zip](https://www.3gpp.org/ftp/tsg_ran/WG1_RL1/TSGR1_85/Docs/R1-165974.zip) |
| 3GPP **R1-165975** (RAN1#85, Samsung), *E-mail discussion summary of the full scale calibration* | como submetida (maio de 2016) | anexos `Phase2Config1Calibration_v35_CMCC.xlsx`, `Phase2Config2Calibration_v28_CMCC.xlsx` | Os resultados de 19 empresas na calibração completa da TR 38.901 §7.8.2 (espalhamentos de atraso e de ângulo, SIR, valores singulares). Estatísticas resumidas: `tests/calibration/r1_165975_full.csv`. | [R1-165975.zip](https://www.3gpp.org/ftp/tsg_ran/WG1_RL1/TSGR1_85/Docs/R1-165975.zip); também no [arquivo de discussões por e-mail da RAN1](https://www.3gpp.org/ftp/email_discussions/RAN1/Archives/RAN1_ChM_Calibration/) |
| 3GPP R1-1700990 (RAN1 NR AH#1, Samsung), *E-mail discussion summary [87-35] on additional feature calibration* | como submetida (jan. de 2017) | anexos `Phase3*.xlsx` | Calibração dos recursos opcionais do canal (bloqueio, banda/arranjo grandes, absorção de oxigênio, consistência espacial); citada pela especificação de calibração, ainda fora das campanhas de aprovação/reprovação. | [R1-1700990.zip](https://www.3gpp.org/ftp/tsg_ran/WG1_RL1/TSGR1_AH/NR_AH_1701/Docs/R1-1700990.zip) |
| Relatório **ITU-R M.2412-0**, *Guidelines for evaluation of radio interface technologies for IMT-2020* | M.2412-0 (10/2017) | §7.1.1–7.1.2 (métricas de eficiência espectral); Tab. 5a–5c (configuração A de InH-, Dense Urban-, Rural-eMBB); §8.4 | Como a ITU quer que os candidatos a 5G sejam avaliados: os ambientes de teste (leiaute, frequência, potência, usuários) e como medir a eficiência espectral. Valores: `validation/reference/itu_m2412_table5_config_a.csv`. | [página da ITU](https://www.itu.int/pub/R-REP-M.2412-2017) (download manual) |
| Relatório **ITU-R M.2410-0**, *Minimum requirements related to technical performance for IMT-2020 radio interface(s)* | M.2410-0 (11/2017) | §4.4–4.5, Tab. 1 (SE do usuário no 5º percentil) e Tab. 2 (SE média) | O desempenho mínimo que um sistema 5G tem de atingir; os resultados IMT-2020 do VektorRAN são comparados com ele. Valores: `validation/reference/itu_m2410_dl_requirements.csv`. | [página da ITU](https://www.itu.int/pub/R-REP-M.2410-2017) (download manual) |
| 3GPP **TR 37.910**, *Study on self evaluation towards IMT-2020 submission* | V16.1.0 (ETSI TR 137 910 V16.1.0, 2020-11) | Tab. B.3.1.1-2 (modelo de sobrecarga OH1); Tab. 5.4.1.1.1-1/-2, 5.4.1.2.1-1, 5.4.1.3.1-1 (resultados de NR FDD) | A autoavaliação IMT-2020 do 5G NR feita pela própria 3GPP: o VektorRAN usa o seu modelo de sobrecarga (overhead) dos sinais de controle e os seus resultados como faixas de referência. Valores: `validation/reference/tr37910_*.csv`. | [pasta 37.910](https://www.3gpp.org/ftp/Specs/archive/37_series/37.910/) (`37910-g10.zip`) |
| 3GPP **TR 38.821**, *Solutions for NR to support non-terrestrial networks (NTN)* | V16.2.0 | §6.1.1, Tab. 6.1.1.1-1/-2/-3, 6.1.1.1-9 (parâmetros dos satélites, casos), Tab. 6.1.1.2-1 (resultados de calibração DL) | Os parâmetros do sistema por satélite (NTN) e os resultados de calibração com os quais o módulo NTN é testado. Valores: `validation/reference/tr38821_dl_calibration.csv`. | [pasta 38.821](https://www.3gpp.org/ftp/Specs/archive/38_series/38.821/) (`38821-g20.zip`) |
| 3GPP TR 38.811, *Study on New Radio (NR) to support non-terrestrial networks* | V15.4.0 | §4.2 (geometria), §6.4.1 (antena do satélite), §6.6 (canal NTN de larga escala, Tab. 6.6.1-1, 6.6.2-1..3) | O modelo de canal dos enlaces entre satélites e usuários em terra. | [pasta 38.811](https://www.3gpp.org/ftp/Specs/archive/38_series/38.811/) (`38811-f40.zip`) |

## 2. Especificações por trás dos modelos

Estas definem a camada física do NR, os protocolos e os modelos de tráfego que o simulador implementa.
As seções usadas são citadas no código e em [`docs/specs/`](specs/calibration.pt.md); os valores
conferidos estão na página [Conferência com as normas](standards_check.pt.md).

| documento | versão | principais seções / tabelas usadas | para que serve no VektorRAN | download oficial |
|---|---|---|---|---|
| 3GPP TS 38.211, *NR; Physical channels and modulation* | V17.4.0 | Tab. 4.2-1 (numerologias); §5.1.3–5.1.5 (mapeamento QAM) | A estrutura de quadro do NR (espaçamento entre subportadoras, slots) e os alfabetos de modulação. | [pasta 38.211](https://www.3gpp.org/ftp/Specs/archive/38_series/38.211/) (`38211-h40.zip`) |
| 3GPP TS 38.212, *NR; Multiplexing and channel coding* | Rel-17 (V17.x) | §7.2.1 (CRC do bloco de transporte), §7.2.2 (base graph LDPC), §5.2.2 (segmentação em blocos de código) | Como um bloco de transporte é dividido e codificado, o que define os tamanhos de carga útil do modelo de enlace. | [pasta 38.212](https://www.3gpp.org/ftp/Specs/archive/38_series/38.212/) |
| 3GPP TS 38.213, *NR; Physical layer procedures for control* | Rel-17 (V17.x) | §4.1 (feixes SS/PBCH), §6 (falha de feixe), §7.1.1 (controle de potência do UL), §9.2.3 (temporização do HARQ-ACK), §11.1 | Controle de potência do enlace de subida (UL), gerenciamento de feixes e temporização da realimentação. | [pasta 38.213](https://www.3gpp.org/ftp/Specs/archive/38_series/38.213/) |
| 3GPP TS 38.214, *NR; Physical layer procedures for data* | V17.5.0 | Tab. 5.1.2.2.1-1 (RBG); §5.1.3.1 (tabelas de MCS); §5.2.2 (tabelas de CQI, codebook Tipo I Tab. 5.2.2.2.1-1..-3, recurso de referência de CSI §5.2.2.5) | Como a estação base escolhe modulação e codificação, e como o UE informa a qualidade do canal e os pré-codificadores. | [pasta 38.214](https://www.3gpp.org/ftp/Specs/archive/38_series/38.214/) (`38214-h50.zip`) |
| 3GPP TR 38.802, *Study on New Radio access technology; physical layer aspects* | Rel-14 (V14.x) | Anexo A (hipóteses de avaliação) | Hipóteses de avaliação dos cenários de UL. | [pasta 38.802](https://www.3gpp.org/ftp/Specs/archive/38_series/38.802/) |
| 3GPP TS 38.101-1 / 38.101-2, *UE radio transmission and reception* | V17.7.0 | Tab. 5.3.2-1 (número de RBs por banda) | Quantos blocos de recurso cabem em cada largura de banda do canal (FR1, FR2). | [38.101-1](https://www.3gpp.org/ftp/Specs/archive/38_series/38.101-1/), [38.101-2](https://www.3gpp.org/ftp/Specs/archive/38_series/38.101-2/) |
| 3GPP TS 38.331 (RRC), TS 38.133 (requisitos de RRM) | V17.3.0, V17.7.0 | TS 38.331 §5.5.3.2, §9.2.3; TS 38.133 §6.1.1.2.2, §8.1, §9.2.5 | Filtragem de medições, temporizadores e atrasos de handover e de falha de enlace de rádio. | [38.331](https://www.3gpp.org/ftp/Specs/archive/38_series/38.331/), [38.133](https://www.3gpp.org/ftp/Specs/archive/38_series/38.133/) |
| 3GPP TS 38.321 / 38.322 / 38.323 (MAC, RLC, PDCP) | Rel-17 | formatos de cabeçalho (TS 38.321 §6.1.2, TS 38.322 §6.2.2, TS 38.323 §6.2.2) | Tamanhos de cabeçalho de protocolo contados no modelo de tráfego e QoS. | [38.321](https://www.3gpp.org/ftp/Specs/archive/38_series/38.321/), [38.322](https://www.3gpp.org/ftp/Specs/archive/38_series/38.322/), [38.323](https://www.3gpp.org/ftp/Specs/archive/38_series/38.323/) |
| 3GPP TS 36.101 | V17.8.0 | Anexo B.2.3, B.2.3A (matrizes de correlação MIMO) | Referência da opção de desvanecimento com antenas correlacionadas. | [pasta 36.101](https://www.3gpp.org/ftp/Specs/archive/36_series/36.101/) |
| 3GPP TS 23.501, *System architecture for the 5G System* | V17.7.0 e V19.5.0 | Tab. 5.7.4-1 (5QI) | As classes de QoS (prioridade, orçamento de atraso, taxa de erro) do modelo de tráfego. | [pasta 23.501](https://www.3gpp.org/ftp/Specs/archive/23_series/23.501/) |
| 3GPP TR 36.814 | V9.0.0 | Tab. A.2.1.1.2-3; §A.2.1.3 (modelos de tráfego) | Correlação de sombreamento entre sítios e as convenções de VoIP e de tráfego. | [pasta 36.814](https://www.3gpp.org/ftp/Specs/archive/36_series/36.814/) (`36814-900.zip`) |
| 3GPP TR 36.839 | V11.1.0 | §5.2.2, Tab. 5.2.1.3.1, Tab. 5.2.4.1 | Atrasos de handover e a definição de pingue-pongue no modelo de mobilidade. | [pasta 36.839](https://www.3gpp.org/ftp/Specs/archive/36_series/36.839/) |
| 3GPP TR 36.872 / TR 36.889 | V12.1.0 / V13.0.0 | Anexo A.1 (modelo FTP 3) | O modelo de tráfego em rajadas de download de arquivos. | [36.872](https://www.3gpp.org/ftp/Specs/archive/36_series/36.872/), [36.889](https://www.3gpp.org/ftp/Specs/archive/36_series/36.889/) |
| 3GPP TR 38.838, *Study on XR evaluations for NR* | V17.0.0 | §5.1, 5.3, 5.4, 7.2.2 | O modelo de tráfego de vídeo de realidade estendida (XR). | [pasta 38.838](https://www.3gpp.org/ftp/Specs/archive/38_series/38.838/) |
| 3GPP TS 28.312, *Intent driven management services for mobile networks* | V18.6.0 | título e conceitos | Terminologia da interface de LLM / intenção. | [pasta 28.312](https://www.3gpp.org/ftp/Specs/archive/28_series/28.312/) |
| 3GPP R1-031303 (RAN1#35, Ericsson), *System-level evaluation of OFDM – further considerations* | como submetida (2003) | fórmula do EESM | A opção de abstração de enlace por mapeamento de SINR efetiva (EESM). | [pasta Docs da TSGR1_35](https://www.3gpp.org/ftp/tsg_ran/WG1_RL1/TSGR1_35/Docs/) |
| Relatório ITU-R M.2135-1 | M.2135-1 | Anexo 2, Tab. A2-1 (VoIP) | O modelo de tráfego VoIP. | [página da ITU](https://www.itu.int/pub/R-REP-M.2135-2009) |

As fontes que não são documentos da 3GPP ou da ITU (IEEE 802.16m EMD, NGMN, artigos de periódicos)
estão listadas, com os itens que sustentam, na página [Conferência com as normas](standards_check.pt.md).
