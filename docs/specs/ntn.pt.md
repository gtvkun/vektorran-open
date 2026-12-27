# Especificação: redes não terrestres (NTN)

> Kinds: apenas os existentes (`deployment`, `antenna`, `los`, `pathloss`, `shadowing`, `fading`, `mobility`, `harq`,
> `csi`). Pacote: `vektorran.ntn`. Cenários: `ntn_leo600`, `ntn_geo`.
> Dependências: `deployment.md`, `pathloss_los.md`, `shadowing.md`, `fading.md`, `csi_harq_la.md`.
> Clean-room: 3GPP TR 38.811 V15.4.0 (canal NTN), TR 38.821 V16.2.0 (soluções NTN, calibração em nível de sistema),
> TS 38.300 §16.14 e TS 38.213 §9.2.3 (temporização com K_offset), TS 38.321 §5.3.2 (feedback de HARQ desabilitado).

## 1. Escopo

Um satélite (LEO-600, LEO-1200 ou GEO) atende uma grade de feixes. Cada feixe é uma célula do motor. O suporte é
implementado por componentes plugin dos kinds existentes; assim, as interfaces não mudam (continuam na v1.7), e todo cenário
terrestre permanece idêntico bit a bit. O enlace de descida (DL) e o de subida (UL) funcionam: o caminho de UL usa o mesmo canal e o componente
de HARQ também atrasa as retransmissões de UL.

| Componente | Kind | O que modela |
|---|---|---|
| `ntn_beams` | deployment | grade hexagonal de feixes (plano UV ou solo), elevação do satélite, UEs por pegada de feixe |
| `ntn_satellite` | antenna | diagrama de Bessel da abertura do satélite (TR 38.811 §6.4.1), ganho do UE portátil (handheld)/VSAT |
| `ntn_38811` | los | probabilidade de LOS por elevação (TR 38.811 Tabela 6.6.1-1) |
| `ntn_38811` | pathloss | FSPL na distância oblíqua + perda por obstáculos (clutter) em NLOS + absorção gasosa + cintilação/margens fixas |
| `ntn_38811` | shadowing | SF log-normal com σ por elevação e estado LOS (TR 38.811 Tabelas 6.6.2-1..3) |
| `ntn_tdl` | fading | NTN-TDL-A..D (TR 38.811 §6.9.2) sobre o motor TDL, Doppler residual do satélite opcional |
| `ntn_earth_moving` | mobility | feixes móveis: deriva no solo à velocidade do traço, no referencial do satélite |
| `nr_ntn` | harq | HARQ-ACK em K1 + K_offset, retransmissão de PUSCH em K2 + K_offset, feedback de HARQ desabilitado por processo |
| `ntn_delayed` | csi | encapsula um modelo de CSI, com relatórios envelhecidos por K_offset |

Fora do modelo: vários satélites e handover entre satélites, rotação da Terra, a variação da elevação do satélite
durante uma execução (feixes fixos na Terra são um instantâneo), reúso de frequência dentro do motor (avaliado apenas no
utilitário de calibração, §7), o enlace de alimentação como enlace de rádio (apenas o seu atraso é considerado) e a polarização como
grandeza vetorial (pode-se especificar uma perda fixa).

## 2. Geometria

A Terra é uma esfera de raio R_E = 6371 km (TR 38.821 §4.2). O plano da simulação é a **projeção azimutal
equidistante centrada no nadir do satélite**, que fica na origem. Um ponto à distância de grande círculo `s` e no
azimute `φ` em relação ao nadir tem coordenadas no plano `s·(cos φ, sin φ)`. Todo feixe é uma célula na posição do satélite
`(0, 0, h_sat)`. A distância planar célula→UE calculada pelo motor é, então, a distância exata no solo a partir do nadir,
e cada componente NTN recupera dela a geometria exata (`vektorran.ntn.geometry`). Com o ângulo central γ = s / R_E,
r_s = R_E + h_sat e r_u = R_E + h_ut:

    distância oblíqua   d = sqrt(r_s² + r_u² − 2 r_s r_u cos γ)
    elevação            sin ε = (r_s cos γ − r_u) / d
    ângulo de nadir     cos η = (r_s − r_u cos γ) / d
    d a partir de ε     d(ε) = −R_E sin ε + sqrt(R_E² sin² ε + h² + 2 h R_E)      (TR 38.821 §4.2)

Distâncias radiais e azimutes vistos do nadir são exatos. As distâncias locais se contraem tangencialmente pelo fator
sin γ / γ (0,4 % a 950 km, o alcance no solo do LEO-600 a 30° de elevação), o que afeta apenas a mobilidade dos UEs e os
comprimentos de correlação espacial.

Doppler do enlace de serviço (órbita circular, velocidade `v = sqrt(GM / r_s)`, direção `ĥ`, rotação da Terra
ignorada): `f_D = f_c / c · (U − P)·V / |U − P|`. Para um UE no plano orbital, isso resulta em
`f_c / c · v · R_E / (R_E + h) · cos ε` (verificado em `tests/test_ntn.py`). Atraso: `τ = d / c`.

## 3. Implantação `ntn_beams`

As predefinições de satélite (`orbit`, `param_set`, `band`) vêm da TR 38.821, Tabelas 6.1.1.1-1 (set-1) e 6.1.1.1-2
(set-2):

| órbita / conjunto / banda | densidade de EIRP [dBW/MHz] | G_max [dBi] | HPBW [°] | abertura [m] | diâmetro do feixe [km] |
|---|---:|---:|---:|---:|---:|
| LEO-600 set-1 S | 34 | 30 | 4,4127 | 2 | 50 |
| LEO-1200 set-1 S | 40 | 30 | 4,4127 | 2 | 90 |
| GEO set-1 S | 59 | 51 | 0,4011 | 22 | 250 |
| LEO-600 set-2 S | 28 | 24 | 8,8259 | 1 | 90 |
| LEO-1200 set-2 S | 34 | 24 | 8,8259 | 1 | 180 |
| GEO set-2 S | 53,5 | 45,5 | 0,7353 | 12 | 450 |
| LEO-600 / LEO-1200 / GEO set-1 Ka | 4 / 10 / 40 | 38,5 / 38,5 / 58,5 | 1,7647 / 1,7647 / 0,1765 | 0,5 / 0,5 / 5 | 20 / 40 / 110 |

O set-2 em banda Ka não está tabelado no código. Nesse caso, informe explicitamente `eirp_dbw_per_mhz` e `g_max_dbi` (e o `aperture_m` da
antena).

* **Ponto de referência e elevação.** O centro do feixe central vê o satélite em `elevation_deg` (90° = nadir, o caso
  de calibração). Ele fica no eixo +x, à distância no solo `R_E (90° − ε − η)`.
* **Grade de feixes.** Com `grid: uv` (padrão, como na TR 38.821 §6.1.1.1) os centros dos feixes formam uma grade
  hexagonal de espaçamento Δuv no plano (u, v) de cossenos diretores de um referencial de antena cujo apontamento
  mira o ponto de referência. Δuv é 0,0668 (set-1) ou 0,1334 (set-2) nos conjuntos LEO em banda S (Tabela
  6.1.1.1-6), e `sin(HPBW)·√3/2` nos demais: feixes adjacentes se cruzam no contorno de 3 dB. Cada pegada é a imagem no
  solo da sua célula de Voronoi hexagonal; por isso, as pegadas se alongam em baixa elevação. Com `grid: ground`, os
  centros ficam em uma grade hexagonal no solo de espaçamento `beam_diameter·√3/2`. A grade tem `n_tiers` anéis em
  torno do feixe central (1 + 3t(t+1) feixes: 7, 19, 37, 61, 127).
* **Células.** Todos os feixes ficam em `(0, 0, h_sat)`, com `cell_site = 0` (um satélite: estado LOS e sombreamento
  compartilhados). `cell_azimuth_deg` / `cell_downtilt_deg` codificam o apontamento para o centro da pegada (azimute a
  partir de +x, inclinação abaixo da horizontal local no satélite).
* **Potência.** A potência conduzida por feixe é `densidade de EIRP + 10 log10(bandwidth_mhz) + 30 − G_max` [dBm]
  (48,77 dBm para LEO-600 set-1 banda S em 30 MHz). `bandwidth_mhz` deve ser igual a `carrier.bandwidth_mhz`. O
  motor a distribui uniformemente pelos `n_rb` RBs.
* **UEs.** `ue_per_beam` UEs são distribuídos uniformemente no solo dentro de cada pegada (amostragem por rejeição no
  plano da grade), nos feixes dos primeiros `ue_tiers` anéis (`None`: todos os feixes). Os UEs ficam em ambiente externo, a
  `ue_height_m`.

## 4. Antena `ntn_satellite`

Abertura circular de raio `a` da TR 38.811 §6.4.1, normalizada ao ganho de pico do preset:

    G(ψ) = G_max · 4 |J1(k a sin ψ) / (k a sin ψ)|²,   k = 2π f_c / c

ψ é o ângulo entre o apontamento do feixe e a direção satélite→UE. O ponto de meia potência é `k a sin ψ = 1,6163`,
o que reproduz as larguras de feixe das predefinições com erro inferior a 0,2 % (4,420° contra 4,4127° para uma abertura de
2 m em 2 GHz). O diagrama tem nulos verdadeiros; por isso, o ganho é limitado inferiormente a `G_max − floor_db` (80 dB). Esse piso também se aplica
além de 90° e abaixo do horizonte. O componente inverte os ângulos GCS planos do motor: φ é o azimute a partir do nadir
e `s = (h_sat − h_ut) / tan(θ − 90°)`. Em seguida, avalia ψ sobre a esfera.

Antena do UE (TR 38.821 Tabela 6.1.1.1-3): `handheld` 0 dBi, NF 7 dB (use `carrier.ue_noise_figure_db: 7`) ou `vsat`
39,7 dBi, NF 1,2 dB. O VSAT aponta para o satélite; assim, o ganho é o mesmo em todos os feixes e é somado como
constante. A temperatura de antena do VSAT (150 K) não é modelada: o ruído do motor é kT₀B·NF a 290 K.

## 5. Grande escala (TR 38.811 §6.6)

    PL = FSPL(d, f_c) + CL(ε, f_c)·[NLOS] + A_zenith(f_c) / sin ε + PL_s + L_extra,     SF ~ N(0, σ_SF(ε)²)

* **FSPL** = 32,45 + 20 log10(f_c/GHz) + 20 log10(d/m) na distância oblíqua exata (154,03 dB no nadir do LEO-600,
  2 GHz).
* **Probabilidade de LOS** (`los/ntn_38811`) e **σ_SF / perda de clutter** (`shadowing/ntn_38811`,
  `pathloss/ntn_38811`): Tabelas 6.6.1-1 e 6.6.2-1 (urbano denso), 6.6.2-2 (urbano), 6.6.2-3 (suburbano/rural). As
  colunas de banda S valem abaixo de 6 GHz, e as de banda Ka, acima (ou defina `band`). As tabelas são dadas em 10°,
  20°, …, 90°. Entre esses valores, o código interpola linearmente (`interp: nearest` adota a linha mais próxima). Abaixo
  de 10°, vale o valor de 10°. A perda por obstáculos só se aplica a enlaces NLOS.
* **Sorteio do LOS.** Uma variável uniforme baseada em contador por (satélite, UE): `LOS ⇔ u < p_LOS(ε)`. Todos os feixes do
  satélite o compartilham. Um UE em deriva (feixes móveis) mantém o seu estado até que p_LOS cruze o seu `u`; assim, não
  há novo sorteio independente.
* **Sombreamento.** `σ_SF(ε, estado) · z` com um z por (satélite, UE, estado). É fixo na realização e compartilhado pelos
  feixes. Não há correlação espacial: as distâncias de correlação da TR 38.811 são muito menores que um feixe.
* **Absorção gasosa** (§6.6.4) vale `A_zenith / sin ε`, válida para ε ≥ 10°. `gas_zenith_db: null` usa uma leitura
  aproximada da atmosfera padrão da ITU-R P.676, que resulta em alguns centésimos de dB em banda S e 0,3–0,5 dB perto de 20 GHz.
  Informe o valor explicitamente quando ele for relevante.
* **Cintilação** (§6.6.6) é uma margem constante `scintillation_db`, como nos balanços de enlace (link budgets) da TR 38.821. A série
  temporal não é modelada. `extra_loss_db` agrupa as demais perdas fixas (por exemplo, 3 dB de descasamento de polarização
  de um terminal portátil com polarização linear).

## 6. Pequena escala, mobilidade e temporização

**Desvanecimento `ntn_tdl`.** NTN-TDL-A/B (NLOS) e C/D (LOS: K = 10,224 dB e 11,707 dB, tap especular no atraso 0)
das Tabelas 6.9.2-1..4 da TR 38.811. Eles são executados no motor de `fading/tdl`: mudança de escala do DS por `ds_desired_ns`, reescala
opcional do K, Doppler de Zheng–Xiao a partir da velocidade do UE e top-k feixes detalhados. `sat_doppler_residual`
soma ao espalhamento Doppler do UE uma fração do Doppler do satélite. Ela modela a parcela que a pré-compensação do UE
(TS 38.300 §16.14.1) não compensa, o que faz a CSI envelhecer mais rapidamente. O valor padrão 0 significa pré-compensação
perfeita.

**Feixes fixos na Terra e feixes móveis.** Feixes fixos na Terra são o instantâneo de `ntn_beams`. Com feixes móveis
(`mobility/ntn_earth_moving`), todo ponto do solo deriva no referencial do satélite à velocidade do traço no solo
`v·R_E/(R_E + h)` (6,9 km/s para LEO-600), no sentido oposto a `heading_deg`. Essa deriva é somada a uma mobilidade
interna do UE. A velocidade retornada é a do próprio UE: o Doppler do satélite é um desvio comum, não um espalhamento
de desvanecimento. Os UEs que saem da área de distribuição ao longo do traço reentram pelo lado oposto. Use
`simulation.ls_update_distance_m` da ordem de dezenas de metros: os UEs se deslocam cerca de 3,5 m por slot.

**Temporização (`harq/nr_ntn`, `csi/ntn_delayed`).** O deslocamento específico da célula K_offset ≥ RTT (TS 38.300
§16.14.2) estende toda relação de temporização DL→UL:

* o HARQ-ACK de um PDSCH no slot `t` chega ao gNB em `t + K1 + K_offset` (TS 38.213 §9.2.3; com TDD, no primeiro slot
  UL a partir daí), e o processo pode ser reutilizado `gnb_proc_slots` depois;
* uma retransmissão de PUSCH recebe a concessão (grant) com `K2 + K_offset` (TS 38.214 §6.1.2.1);
* um relatório de CSI chega ao gNB K_offset slots mais tarde que com o modelo encapsulado; assim, a sua idade aumenta em
  K_offset.

`k_offset_slots: null` calcula `⌈RTT_max / T_slot⌉` a partir do layout: a maior distância oblíqua do enlace de serviço
dos UEs distribuídos, mais o enlace de alimentação para um payload transparente (gateway em `feeder_elevation_deg` =
10°, ou `feeder_length_km`). Os piores casos da TR 38.821 §5.3.2 são reproduzidos por `geometry.rtt_s`: 25,77 ms para
LEO-600 transparente (12,89 ms regenerativo), 41,77 ms para LEO-1200 e 541,46 ms para GEO. O `ntn_leo600` fica com
K_offset = 17 slots (nadir, μ = 0).

**Feedback de HARQ desabilitado** (TS 38.321 §5.3.2, TR 38.821 §6.2.1.1/§7.2.1.1): `feedback_disabled: all` ou uma
lista de ids de processo. Esse processo tem uma única transmissão. O seu resultado é final no slot de decodificação, e o
erro residual é tratado por `on_max_tx_failure`; assim, `requeue` atua como o ARQ do RLC. O processo não fornece ACK/NACK à adaptação de
enlace, de modo que o OLLA não se altera, e fica livre no slot seguinte. `n_processes: 32` é a extensão NTN da Rel-17.

## 7. Calibração reduzida (TR 38.821 §6.1.1)

`vektorran.ntn.calibration.run(orbit, param_set, reuse, n_drops)` reproduz a configuração da calibração de DL da
TR 38.821 §6.1.1 (Tabelas 6.1.1.1-4/-5, casos SC9/SC10/SC14/SC15 da Tabela 6.1.1.1-9):

* banda S 2 GHz, 30 MHz, UEs portáteis (0 dBi, NF 7 dB), satélite a 90° de elevação;
* 19 feixes de métrica com 10 UEs cada, mais 2 anéis extras (61 feixes) para reúso 1 ou 4 anéis extras (127 feixes)
  para reúso 3, grade UV;
* canal LOS com absorção gasosa, sem sombreamento, cintilação, clutter ou perda extra; associação por RSRP;
* perda de acoplamento = −(ganhos de antena − PL + SF) do feixe servidor; SINR de geometria = SINR de banda larga a plena
  carga. Com reúso 3, apenas os feixes da mesma cor do servidor interferem.

Apenas o reset do motor é necessário (nenhum slot é simulado); assim, uma realização leva cerca de 0,3 s. Resultados (5 realizações,
950 UEs):

| caso | perda de acoplamento 5 / 50 / 95 % [dB], VektorRAN (TR) | SINR de geometria 5 / 50 / 95 % [dB], VektorRAN (TR) |
|---|---|---|
| LEO-600 set-1, reúso 1 (SC9) | 124,3 / 125,3 / 126,5 (123,7 / 125,3 / 127,0) | −3,1 / −1,2 / 0,9 (−3,1 / −1,1 / 1,0) |
| LEO-600 set-1, reúso 3 (SC10) | 124,3 / 125,3 / 126,5 (123,7 / 125,3 / 127,0) | 7,4 / 8,2 / 8,4 (7,3 / 8,2 / 8,5) |
| LEO-1200 set-1, reúso 1 (SC14) | 130,3 / 131,4 / 132,6 (129,8 / 131,3 / 133,0) | −3,1 / −1,2 / 0,9 (−3,1 / −1,1 / 1,0) |
| LEO-1200 set-1, reúso 3 (SC15) | 130,3 / 131,4 / 132,6 (129,8 / 131,4 / 133,0) | 7,4 / 8,2 / 8,4 (7,3 / 8,2 / 8,5) |
| LEO-600 set-2, reúso 1 (SC24) | 130,5 / 131,5 / 132,9 (129,8 / 131,5 / 133,3) | −3,3 / −1,4 / 0,7 (−3,3 / −1,4 / 0,7) |
| LEO-600 set-2, reúso 3 (SC25) | 130,5 / 131,5 / 132,9 (129,8 / 131,5 / 133,3) | 5,3 / 6,3 / 6,7 (5,0 / 6,2 / 6,9) |

Referência: TR 38.821 V16.2.0 Tabela 6.1.1.2-1 (resultados de calibração DL, média das empresas), entre parênteses.
A perda de acoplamento mediana concorda em até 0,1 dB, e todos os percentis da SINR de geometria em até 0,3 dB. O espalhamento
da perda de acoplamento é cerca de 0,5 dB mais estreito em cada cauda, porque o cenário reduzido simula um único
satélite a exatamente 90° de elevação, sem cintilação por UE. `tests/test_ntn.py::test_reduced_calibration_tr38821_cases`
(marcado `slow`) verifica esses seis casos (perda de acoplamento mediana ±0,3 dB, seus 5/95 % ±0,8 dB, SINR de
geometria ±0,5 dB).

Uma versão com uma única realização é executada na suíte de testes padrão.

## 8. Resumo da validação

| Verificação | Teste |
|---|---|
| contratos dos 9 componentes (valores padrão e exemplos das fichas) | `test_ntn_contracts` |
| formas fechadas de distância oblíqua / elevação, inversa | `test_slant_range_closed_form_and_inverse` |
| RTTs de pior caso da TR 38.821 (transparente / regenerativo) | `test_round_trip_times_of_tr38821` |
| Doppler no plano orbital | `test_doppler_closed_form_in_orbital_plane` |
| FSPL em relação à forma fechada, clutter / gases / margens | `test_free_space_pathloss_matches_closed_form`, `test_clutter_gas_and_margins` |
| valores das tabelas, estatística de σ_SF | `test_tables_at_tabulated_points`, `test_shadowing_sigma_per_elevation` |
| HPBW de Bessel em relação às tabelas das predefinições, pico no centro do feixe | `test_bessel_beamwidth_matches_tr38821_tables`, `test_antenna_peak_at_beam_centre_and_ue_gain` |
| UEs dentro de cada pegada, elevação configurada, cores de reúso | `test_beam_grid_and_drop`, `test_beam_colors_never_adjacent` |
| temporização de HARQ com K_offset, feedback desabilitado, K_offset automático, idade da CSI | `test_harq_ack_waits_k1_plus_k_offset`, `test_harq_feedback_disabled`, `test_auto_k_offset_from_layout`, `test_csi_age_grows_by_k_offset`, `test_engine_harq_events_respect_k_offset` |
| deriva e wrap dos feixes móveis | `test_earth_moving_drift_and_wrap` |
| calibração reduzida | `test_reduced_calibration_quick`, `test_reduced_calibration_tr38821_cases` (slow) |
