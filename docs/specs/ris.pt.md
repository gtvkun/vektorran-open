# Especificação: superfícies inteligentes reconfiguráveis (RIS)

> Kind: `ris_control` (novo nas interfaces v1.8). Seção de cenário: `ris:`. Ação de RL: `ris_phase`.
> Módulos: `ris/geometry.py`, `ris/model.py`, `ris/control.py`, `ris/path.py`, `ris/rl_action.py`,
> `testing/contracts/ris.py`.
> Dependências: [pathloss_los](pathloss_los.pt.md) (enlace direto), [antenna](antenna.pt.md) (ganho da BS na direção de
> um painel), [fading](fading.pt.md) (pequena escala), [rl](rl.pt.md) (ambiente).
> Clean-room: ETSI GR RIS-001/002/003, 3GPP TR 38.901 e os artigos do §8.

## 1. Escopo

Uma RIS é um arranjo plano de elementos passivos. Cada elemento reflete a onda incidente com uma fase
controlável. O ETSI GR RIS-001 lista a extensão de cobertura e o aumento de capacidade como os casos de uso
principais. O GR RIS-003 descreve os modelos de comunicação e de canal. Até a Release 19, o 3GPP não havia padronizado a RIS. O elemento padronizado mais próximo é o repetidor controlado pela rede (NCR, TR 38.867, Release 18).
A RIS é uma das tecnologias candidatas discutidas para o 6G (estudos da Release 20). Ainda não existe um modelo
de canal normativo do 3GPP para RIS; por isso, este módulo usa um modelo físico revisado por pares, acrescentado ao enlace
direto da TR 38.901.

O que é modelado:

- qualquer número de painéis (`N_h × N_v` elementos, espaçamento `d_x × d_y`, qualquer posição e orientação), cada
  um controlado por uma célula;
- o caminho em cascata BS→RIS→UE de **todo** par célula–UE. A RIS também reflete os sinais das outras células;
  assim, ela altera a interferência, além do sinal útil;
- a larga escala (ganho de percurso em campo distante) e a pequena escala (uma componente de Rice da RIS misturada
  ao desvanecimento do enlace direto);
- políticas de controle de fase como componentes plugáveis (kind `ris_control`), incluindo um gancho externo para
  agentes de DRL;
- enlaces de descida (DL) e de subida (UL). O caminho de UL lê o mesmo `links.coupling_db`, e o modelo é recíproco.

O que **não** é modelado (ver §3.5): operação em campo próximo, múltiplas reflexões entre painéis, desvio de feixe
ao longo da banda, acoplamento mútuo e amplitude dependente da fase dos elementos, sobrecarga do canal de controle e
custo de aquisição de CSI (`aligned`/`codebook` supõem CSI ideal).

## 2. Geometria

### 2.1 Painel

Um painel centrado em `c` tem azimute `α` (GCS, a partir de +x, sentido anti-horário) e inclinação para baixo `β`
da sua normal:

    n   = (cos α cos β, sin α cos β, −sin β)
    u_h = (−sin α, cos α, 0),      u_v = n × u_h
    p_n = (i_h − (N_h−1)/2)·d_x·u_h + (i_v − (N_v−1)/2)·d_y·u_v,      n = i_h·N_v + i_v

Os espaçamentos são dados em comprimentos de onda (`spacing_h_wl`, `spacing_v_wl`, padrão λ/2). Uma fonte ou
destino na direção unitária `r` vista do centro tem a fase de onda plana `exp(j k r·p_n)` no elemento `n`, com
`k = 2π/λ`. As fases incidentes da célula `c` são `a_{c,n}` e as fases de saída para o UE `u` são `b_{u,n}`. Um ponto
é **visível** pelo painel apenas no seu semiespaço frontal (`r·n > 0`).

### 2.2 Posicionamento automático (`ris.auto`)

`ris.auto` coloca um painel por célula listada (`cells: all` ou uma lista):

- o centro fica a `distance_m` da BS, a `angle_deg` da direção de apontamento, na altura `height_m`;
- a normal é a bissetriz das direções do painel até a BS e até o ponto da direção de apontamento a
  `face_distance_m`. Isso mantém a BS e a borda da célula na frente do painel.

A célula torna-se a controladora do painel. Com `panels` explícitos, `cell: null` escolhe a célula com o salto BS→RIS
mais forte.

Com uma antena em painel da TR 38.901 (largura de feixe vertical de poucos graus, inclinação elétrica), o painel precisa
ficar dentro do feixe principal vertical da sua BS; caso contrário, o salto BS→RIS perde dezenas de dB. Exemplo: com inclinação de
12° e BS a 25 m, um painel a 120 m e 5 m de altura vê a BS a 2,5° do pico do feixe.

## 3. Modelo de canal

### 3.1 Potência em cascata em campo distante

Tang et al. (2021, Teorema 1) fornecem a potência recebida no espaço livre através de uma RIS como uma soma sobre os
elementos, com as distâncias e o diagrama de cada elemento. No campo distante de cada elemento, as distâncias dos
elementos podem ser substituídas pelas distâncias do centro `d_1` (BS–RIS) e `d_2` (RIS–UE). Os diagramas passam a ser
avaliados nos ângulos do centro, e o modelo torna-se

    G_ris[c,u] = G_t[c] G_r · G d_x d_y λ² / (64 π³) · F(θ_in) F(θ_out) · A² / (d_1² d_2²) · |AF[c,u]|²
    AF[c,u]    = Σ_n a_{c,n} b_{u,n} e^{jθ_n}

com

- `G_t[c]` o ganho do componente `antenna` do cenário na direção do painel;
- `G_r = 1` (UE de 0 dBi, como no enlace direto do motor);
- `F(θ) = cos^q θ` o diagrama de potência do elemento (`element_pattern_q`, padrão 1; 0 atrás do painel);
- `G` o ganho do elemento (`element_gain_db`, padrão `4π d_x d_y / λ²`, o ganho de abertura de um elemento);
- `A` a amplitude de reflexão (`reflection_amplitude`, padrão 1);
- `θ_n` as fases dos elementos definidas pela política (§4).

`hop_excess: umi_los` multiplica cada salto pela perda em excesso do UMi-LOS da TR 38.901 (Tabela 7.4.1-1) em relação ao
espaço livre (ITU-R P.525-4), limitada a 0 dB. Os dois saltos são considerados LOS. UEs internos não recebem caminho
RIS, a menos que `indoor_loss_db` seja informado (uma perda de penetração fixa no salto RIS→UE). O caminho RIS não tem
sombreamento.

O fator de arranjo de todas as células e todos os UEs de um painel é um produto de matrizes, `AF = A · (B ∘ W)ᵀ`.
Ele custa `O(C·U·N)` e só é executado quando a configuração ou a geometria mudam.

### 3.2 Ganho coerente, lei N², fases aleatórias e quantizadas

- **Fases coerentes**, `θ_n = −arg(a_{c,n} b_{u,n})`, resultam em `|AF|² = N²`. Com `q = 1`, `G = 4π d_x d_y/λ²` e `A = 1`,
  o §3.1 reduz-se ao resultado de placa da óptica física (Özdogan et al. 2020)

      G_ris = G_t G_r · S² cos θ_in cos θ_out / (16 π² d_1² d_2²),      S = N d_x d_y.

  Portanto, a potência recebida cresce com `N²`: +6 dB a cada vez que `N` dobra, +12 dB a cada vez que o lado do
  painel dobra com espaçamento fixo.
- **Fases uniformes i.i.d.** resultam em `E|AF|² = N`. Uma superfície não configurada espalha como um objeto difuso, e a
  sua potência cresce apenas com `N`.
- **Quantização uniforme de b bits** de fases coerentes multiplica o ganho coerente por cerca de
  `(2^b/π · sin(π/2^b))²` (Wu & Zhang 2020): −3,9 dB com 1 bit, −0,9 dB com 2 bits. `phase_bits` aplica a
  quantização a toda política.

### 3.3 Combinação com o enlace direto

O caminho RIS é somado **em potência** ao acoplamento da TR 38.901 (ganho de antena − perda de percurso +
sombreamento) de cada par célula–UE, somado sobre os painéis:

    G_tot[c,u] = G_dir[c,u] + Σ_p G_ris,p[c,u]

A fase relativa dos caminhos direto e refletido não é acompanhada. O enlace direto é um canal estocástico (por
sorteio), sem fase determinística; assim, a soma de potências equivale à média sobre essa fase. Por isso, todo consumidor de
`links.coupling_db` / `links.rx_rb_mw` passa a considerar a RIS sem nenhuma alteração: associação, handover, CSI, SINR por RB com a
interferência real, adaptação de enlace, HARQ, escalonadores, controle de potência de UL e métricas.

### 3.4 Pequena escala

No caminho SISO, o ganho de desvanecimento por RB `g` de um enlace (média 1) torna-se

    g' = (1 − s)·g + s,      s = η · K/(K+1),      η = G_ris / G_tot

Aqui `η` é a fração RIS da potência do enlace. Com fator K `K` (`rician_k_db`, padrão ∞), o caminho RIS é uma
componente de Rice: a sua parte LOS é determinística, e a sua parte difusa segue a realização do enlace direto. A
potência média é preservada, e a dispersão diminui conforme a fração da RIS cresce. `small_scale: shared` desativa a
mistura: o caminho RIS passa a desvanecer como o enlace direto. Saídas de desvanecimento esparsas são misturadas nos
seus enlaces detalhados (o ganho de fundo é mantido). No caminho MIMO, a potência da RIS entra apenas na larga escala, e
as matrizes de canal do enlace direto a escalam.

### 3.5 Validade

- **Campo distante.** O modelo exige `d_1, d_2 > 2D²/λ`, em que `D` é a diagonal do painel. Exemplos a
  3,5 GHz: `D` = 1,9 m e 88 m para 32×32 a λ/2; 3,9 m e 355 m para 64×64. UEs mais próximos recebem um ganho
  coerente superestimado, porque no campo próximo o ganho satura em vez de crescer como `N²`. O motor emite um aviso uma única vez
  quando a BS controladora ou mais de 10 % dos UEs visíveis estão mais perto que essa distância.
- Sem wrap-around nos saltos da RIS (geometria euclidiana simples a partir do painel), sem reflexões entre painéis,
  e com fator de arranjo plano em frequência (banda estreita, sem desvio de feixe).
- As políticas por UE (`aligned`, `codebook: best`) supõem que o painel é reconfigurado para cada UE atendido
  (compartilhamento de tempo ideal), com CSI ideal; portanto, representam limites superiores.

## 4. Controle de fase (kind `ris_control`)

`configure(slot, view, rng) -> list | None` retorna um array por painel, ou `None` (sem mudança):

- `[N_p]`: uma configuração, vista por todo UE;
- `[U, N_p]`: uma configuração por UE (a configuração que aquele UE vê quando é atendido).

O motor o chama no reset e no início de cada slot, antes do passo de handover e do desvanecimento. Apenas as colunas de
UE cujas fases mudaram são recalculadas. A `RisView` fornece:

- `panels`, `k`, `controller` [P];
- `serving` [U] (antes da primeira associação: o enlace direto mais forte);
- `visible[p]` [U];
- `incident(p)` [C,N], `outgoing(p, ues)` [n,N], `cascade(p, ues) = a_{ctrl}·b_u`, `targets(p)` (UEs da célula
  controladora que o painel alcança);
- `version`, que muda com a geometria e com as células servidoras.

| nome | regra | forma |
|---|---|---|
| `random` | `θ_n ~ U[0,2π)`, opcionalmente sorteadas novamente a cada `redraw_slots` | `[N]` |
| `aligned` (padrão) | `θ_{u,n} = −arg(a_{ctrl,n} b_{u,n})` para os alvos; os demais UEs veem uma configuração aleatória fixa (ou zero) | `[U,N]` |
| `codebook` | feixes DFT 2-D `θ = −2π(m_h i_h/M_h + m_v i_v/M_v)`, `M = O·N` por eixo. `best`: o feixe com o maior `|AF|` por alvo, obtido de uma FFT sobreamostrada por UE (treinamento exaustivo de feixe). `sweep`: o feixe `⌊slot/dwell⌋ mod O²N` para todos | `[U,N]` / `[N]` |
| `external` | fases comandadas de fora: `set_phases(panel, θ)`, `set_beam(panel, index)`; valem a partir do **próximo slot** (latência de controle de um slot) | `[N]` |

A configuração aleatória fixa dos UEs não alvo modela o que eles veem em média: uma configuração apontada para outro
UE (`E|AF|² ≈ N`).

## 5. Integração com o motor e custo

`Simulator.ris` é um `RisPath` quando o cenário tem uma seção `ris:`; caso contrário, é `None`. Com `None`, o motor apenas executa
testes `if self.ris is not None`; assim, todo cenário existente é **idêntico bit a bit** (§7.3). Os ganchos são:

1. `update_large_scale`: `coupling = ris.combine(cols, coupling)`;
2. `begin_slot`, depois da mobilidade e da atualização de larga escala, antes do passo de handover:
   `ris.begin_slot(slot)`;
3. desvanecimento SISO: `fo = ris.fading(fo)`.

Uma mudança de configuração custa `O(P·C·U·N)` multiplicações-somas, o que no `6g_ris_uma` (21 painéis de 1024
elementos, 21 células, 210 UEs) leva cerca de 0,25 s quando todas as colunas são recalculadas (uma CPU).
Configurações por UE usam memória `O(P·U·N)`. Um cenário estático com `aligned` só é reconfigurado quando as células
servidoras mudam. Resultados: `ris.serving_gain_db()` [U], `ris.ris_lin` / `ris.direct_lin` [C,U],
`ris.reconfigurations`.

## 6. RL: ação `ris_phase`

`Dict({"sched": <ação interna>, "ris": ...})`. A parte `sched` é repassada sem alterações ao modo de ação interno (padrão
`scores`). A parte `ris` comanda os painéis da célula agente pelo `ris_control/external`:

- `mode: phases`: `Box(−1, 1, (P_max, N_max))` com `θ = π·a`;
- `mode: beam`: `MultiDiscrete([n_beams]·P_max)`.

A ação neutra é a ação neutra interna com fases zero. O comando vale a partir do próximo slot. Cenário de catálogo:
`6g_ris_drl` (drl_small + uma RIS 16×16 na célula 0).

## 7. Validação

| verificação | onde | resultado |
|---|---|---|
| forma fechada de espalhamento por placa (§3.2) para 8², 16², 32² elementos | `tests/test_ris.py::test_aligned_matches_plate_scattering_closed_form` | erro rel. < 1e-9 |
| lei N²: potência da RIS ×16 a cada vez que o lado dobra, ganho de SNR crescente | `test_coherent_gain_grows_as_n_squared` | exata (1e-9) |
| lei N² em nível de sistema, `6g_ris_uma`, razão RIS/direto mediana dos UEs alvo | estudo abaixo | −24,5 / −12,4 / −0,4 dB para 8² / 16² / 32²: +12,0 dB por dobra |
| fases aleatórias `E|AF|² = N` | `test_random_phases_give_about_n` | dentro de 15 % (400 sorteios) |
| perda de quantização de 1 bit ≈ −3,9 dB | `test_one_bit_quantization_loss` | dentro de 0,3 dB |
| codebook `best` = argmax sobre o livro-código, ≤ `N²`; aligned ≥ codebook > random | `test_codebook_*`, `test_policies_order_*` | passa |
| RIS desligada / invisível é idêntica bit a bit (minimal, drl_small) | `test_invisible_ris_is_bit_exact` + testes de KPIs golden | idêntica |
| controle externo: latência de um slot; desfazer o comando restaura exatamente os enlaces | `test_external_control_*` | passa |
| contratos de todo `ris_control` e de `ris_phase` | `test_ris_control_contracts`, `tests/test_ris_rl.py` | passa |

Estudo em nível de sistema no `6g_ris_uma` (semente 1, 300 slots, PF, full buffer):

| caso | ganho da RIS no enlace servidor p90 | vazão por UE média / p5 / p50 [Mbit/s] | SINR de banda larga mediana [dB] |
|---|---:|---|---:|
| sem RIS (`ris: null`) | — | 3,83 / 0,80 / 3,08 | 8,4 |
| `random` | 0,0 dB | 3,80 / 0,77 / 3,06 | 8,2 |
| `codebook` (best, O = 1) | 6,8 dB | 3,88 / 0,85 / 3,38 | 10,0 |
| `aligned`, 1 bit | 5,3 dB | 3,88 / 0,89 / 3,45 | 9,6 |
| `aligned`, 2 bits | 7,6 dB | 3,90 / 0,89 / 3,52 | 10,4 |
| `aligned` (contínua) | 8,4 dB | 3,91 / 0,91 / 3,56 | 10,5 |

Uma superfície não configurada (`random`) acrescenta interferência sem ganho coerente e resulta em desempenho um pouco pior que sem RIS.
Uma superfície configurada beneficia os UEs próximos aos painéis: eles ganham SINR e, com o PF, a mediana e o 5º percentil melhoram.

## 8. Referências

- ETSI GR RIS-001 V1.1.1 (2023), *Reconfigurable Intelligent Surfaces (RIS); Use Cases, Deployment Scenarios and
  Requirements*.
- ETSI GR RIS-002 V1.1.1 (2023), *Technological challenges, architecture and impact on standardization*.
- ETSI GR RIS-003 V1.1.1 (2023), *Communication Models, Channel Models, Channel Estimation and Evaluation
  Methodology*.
- 3GPP TR 38.867, *Study on NR network-controlled repeaters* (Release 18).
- 3GPP TR 38.901 V17.0.0, Tabela 7.4.1-1 (perda de percurso UMi-LOS, `hop_excess`); ITU-R P.525-4, eq. (4) (espaço
  livre).
- W. Tang et al., "Wireless communications with reconfigurable intelligent surface: path loss modeling and
  experimental measurement", *IEEE Trans. Wireless Commun.*, 20(1), 2021.
- Ö. Özdogan, E. Björnson, E. G. Larsson, "Intelligent reflecting surfaces: physics, propagation, and pathloss
  modeling", *IEEE Wireless Commun. Lett.*, 9(5), 2020.
- Q. Wu, R. Zhang, "Intelligent reflecting surface enhanced wireless network via joint active and passive
  beamforming", *IEEE Trans. Wireless Commun.*, 18(11), 2019.
- Q. Wu, R. Zhang, "Beamforming optimization for wireless network aided by intelligent reflecting surface with
  discrete phase shifts", *IEEE Trans. Commun.*, 68(3), 2020.
- C. Huang, R. Mo, C. Yuen, "Reconfigurable intelligent surface assisted multiuser MISO systems exploiting deep
  reinforcement learning", *IEEE J. Sel. Areas Commun.*, 38(8), 2020.
