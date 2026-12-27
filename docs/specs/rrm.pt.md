# Especificação: RRM — associação de célula, handover A3 (TS 38.331) e interrupção

> Kinds: `association`, `handover`. Módulos: `rrm/association.py`, `rrm/handover.py`, `rrm/rlf.py`.
> Executado no passo 2 do slot (após a atualização de grande escala) — associação inicial no `reset`;
> handover avaliado a cada amostra de medição.

## 1. Propósito
- Definir a célula servidora inicial de cada UE (maior RSRP, com polarização (bias) opcional, e alternativas).
- Modelar a mobilidade em modo conectado: medições L1 → filtro L3 → evento A3 com deslocamento (offset),
  histerese e time-to-trigger → execução do handover com atraso e **interrupção** (UE não
  escalonável) → estatísticas (HO, ping-pong, RLF).

## 2. Interface

```python
class Association(Protocol):          # kind "association"
    def associate(self, rsrp_dbm: Float[C,U], sinr_wb_db: Float[C,U] | None,
                  cell_bias_db: Float[C], rng) -> Int[U]          # célula servidora

class Handover(Protocol):             # kind "handover"
    def reset(self, serving: Int[U], rsrp_dbm: Float[C,U]) -> None
    def step(self, t: int, rsrp_dbm: Float[C,U], sinr_serv_db: Float[U]) -> HoEvents
    serving: Int[U]                   # estado atual
    interrupted: Bool[U]              # True ⇒ eligible_base=False no SlotContext
@dataclass
class HoEvents:
    ue: Int[K]; source: Int[K]; target: Int[K]; t_trigger: Int[K]; t_exec: Int[K]
    kind: list[str]                   # "ho", "pingpong", "rlf", "reestablish"
```

## 3. RSRP (medição usada por associação e handover)

Segundo a TS 38.215 §5.1.1, o RSRP é a potência média por RE dos sinais de referência (SSB/CSI-RS). No
nível de sistema:

    RSRP_{c,u} [dBm] = P_RE,c + G_tx,c(u) + G_rx,u − PL_{c,u} − SF_{c,u} (+ F_{c,u} opcional)
    P_RE,c [dBm]     = P_tx,c [dBm] − 10·log10(12·N_RB)

- `G_tx` do kind `antenna` (diagrama do setor; para SSB com varredura de feixes (beam sweeping), usar o melhor feixe
  SSB — `rsrp_beam="best"`).
- `F_{c,u}`: desvanecimento de pequena escala médio sobre a banda (opcional, `rsrp_include_fading=false`;
  padrão false — a média L1 em ~40 ms remove a maior parte do desvanecimento rápido).
- Erro de medição opcional: `meas_error_std_db` (padrão 0), gaussiano i.i.d. por amostra L1
  (fluxo `rrm/meas`).

## 4. Associação inicial

| `rule` | Célula servidora | Referência |
|---|---|---|
| `max_rsrp` (padrão) | argmax_c (RSRP_{c,u} + bias_c) | TS 38.304 §5.2.4 (seleção por qualidade — aproximação) |
| `max_sinr` | argmax_c SINR de banda larga (carga plena) | – |
| `min_pathloss` | argmin_c (PL + SF − G_tx) | – |
| `nearest` | argmin_c d_3D | – |

- `bias_c` [dB]: expansão do alcance da célula (Cell Range Expansion, CRE) para small cells em HetNet (3GPP TR 36.839/36.932;
  valores estudados 0–12 dB; padrão 0). Parâmetro por camada/tipo de célula.
- Desempate exato: gerador aleatório (`rrm/assoc`).
- Restrição opcional `max_ues_per_cell` (admissão): os UEs excedentes vão para a 2ª melhor célula,
  processados em ordem aleatória.

Testes: A1 RSRP = [[−80],[−82]] (2 células, 1 UE), bias = [0, 3] → célula 1; sem bias → célula 0.
A2 `nearest` coincide com `max_rsrp` sem sombreamento, com antenas omnidirecionais, mesmo P_tx e PL monotônico.

## 5. Filtragem L3 (TS 38.331 §5.5.3.2)

    F_n = (1 − a)·F_{n−1} + a·M_n,      a = 1 / 2^(k/4)

- M_n: amostra L1 (dBm — a norma aplica o filtro no domínio logarítmico para o RSRP), F_0 = M_1 na primeira
  amostra.
- k = `filterCoefficient` ∈ {0,1,2,3,4,5,6,7,8,9,11,13,15,17,19}, padrão fc4 (IE
  `FilterCoefficient` da TS 38.331, padrão fc4). k = 0 ⇒ sem filtragem.
- A norma pressupõe um período de amostragem de referência (o UE adapta o filtro para preservar a
  característica temporal). Implementação: período de amostragem L1 `l1_period_ms` (padrão 40 ms,
  escolha de engenharia: com SMTC de 40 ms, correspondem às 5 amostras do período de medição da TS 38.133); período de referência
  `l3_ref_period_ms` = 200 ms (conferido: a TS 38.331 V17.3.0 §5.5.3.2 estabelece que k pressupõe uma taxa de amostragem igual a
  um período de medição L1 intrafrequência da TS 38.133 sem DRX; a TS 38.133 V17.7.0 Tab. 9.2.5.2-1 (FR1) fornece
  max(200 ms, ⌈5·K_p⌉·SMTC)·CSSF = 200 ms para SMTC ≤ 40 ms; em FR2, Tab. 9.2.5.2-2, é ≥ 400 ms), e
  `a_eff = 1 − (1 − a)^{l1_period_ms / l3_ref_period_ms}`.
- As amostras L1 ocorrem nos slots `t` com `t mod l1_period_slots == offset_u` (deslocamento aleatório por UE).

Testes: R1 k=4 → a = 0.5; F: M=[−90, −80] → F=[−90, −85]. R2 k=0 → F = M. R3 com período de
amostragem = período de referência, `a_eff = a`.

## 6. Evento A3 (TS 38.331 §5.5.4.4)

Condição de entrada (A3-1) e saída (A3-2):

    Entrada:  Mn + Ofn + Ocn − Hys > Mp + Ofp + Ocp + Off
    Saída:    Mn + Ofn + Ocn + Hys < Mp + Ofp + Ocp + Off

- Mn, Mp: medições filtradas L3 (dBm) da vizinha e da servidora (SpCell).
- Ofn, Ofp: deslocamentos específicos da frequência (padrão 0, intrafrequência).
- Ocn, Ocp: deslocamento individual da célula (Cell Individual Offset, CIO) da vizinha/servidora (padrão 0; parâmetro por célula
  `cio_db[C]` — usado também como alavanca de **balanceamento de carga por mobilidade** (MLB)/RL).
- Hys: `hysteresis` [dB] — IE em passos de 0,5 dB, 0..30 dB (valor IE 0..30 × 0,5).
- Off: `a3-Offset` [dB] — IE em passos de 0,5 dB, −15..15 dB (valor IE −30..30 × 0,5).
- **Time-to-trigger** (TTT): a condição de entrada deve se manter continuamente durante o TTT;
  valores permitidos (TS 38.331 IE `TimeToTrigger`): {0, 40, 64, 80, 100, 128, 160, 256, 320,
  480, 512, 640, 1024, 1280, 2560, 5120} ms. Avaliado nas amostras L1 (o TTT é arredondado para cima,
  para um múltiplo do período de avaliação).
- Se a condição de saída for satisfeita (ou a de entrada falhar, com `ttt_reset="entry_fail"`,
  o padrão) antes do TTT, o temporizador é reiniciado.
- Se várias vizinhas satisfizerem a condição: alvo = a de maior (Mn + Ofn + Ocn) ao fim do TTT
  (`target_rule="best"`), com desempate aleatório.
- `reportOnLeave`, `reportAmount`, `reportInterval` não modelados (relatório único ao disparar).

| Parâmetro | Valor padrão | Faixa | Unidade | Fonte |
|---|---|---|---|---|
| `a3_offset_db` | 3.0 | −15..15 (0,5) | dB | TS 38.331 `a3-Offset` |
| `hysteresis_db` | 1.0 | 0..15 (0,5) | dB | `hysteresis` |
| `ttt_ms` | 160 | conjunto acima | ms | `timeToTrigger` |
| `filter_k` | 4 | conjunto acima | – | `filterCoefficient` |
| `cio_db[C]` | 0 | −24..24 | dB | `cellIndividualOffset` (`Q-OffsetRange`, TS 38.331 V17.3.0 — conferido): valores discretos {−24, −22, …, −8, −6, −5, …, 5, 6, 8, …, 24} dB |
| `l1_period_ms` | 40 | 1..200 | ms | escolha de engenharia |
| `report_delay_ms` | 10 | 0..50 | ms | UE→gNB (MeasurementReport) — escolha de engenharia. A TR 36.839 V11.1.0 Tab. 5.2.4.1 usa 50 ms de "handover preparation (decision) delay", do disparo ao comando: `report_delay_ms + prep_delay_ms` = 50 |
| `prep_delay_ms` | 40 | 0..200 | ms | preparação Xn (fonte→alvo→fonte). **Corrigido** de 30 para 40, para que report + prep = 50 ms (TR 36.839 V11.1.0 Tab. 5.2.4.1) |
| `interruption_ms` | 40 | 0..200 | ms | ver §7. **Corrigido** de 30 para 40 (execução do HO, TR 36.839 Tab. 5.2.4.1) |

(Os valores padrão de deslocamento/histerese/TTT são escolhas de engenharia comuns na literatura de HO; não são
valores "padrão" da norma — ver a TR 36.839 para os conjuntos de parâmetros avaliados.)

## 7. Execução do handover e interrupção

Linha do tempo para o UE u (slots via `ms_to_slots(ceil)`):
1. `t_trig`: TTT expirado → MeasurementReport.
2. `t_dec = t_trig + report_delay`: o gNB decide (sempre aceita na v1; `admission` opcional).
3. `t_cmd = t_dec + prep_delay`: RRCReconfiguration (HO command) enviado pela fonte. Entre t_trig e
   t_cmd, o UE continua sendo servido pela fonte (pode sofrer RLF — §8 ⇒ HO failure).
4. `t_cmd ... t_cmd + interruption − 1`: **interrupção** — UE desconectado: `interrupted[u]=True`,
   não elegível no escalonador, sem CSI válida; HARQ da fonte: processos descartados
   (`harq_on_ho="drop"` → bytes em trânsito retornam à fila, como na retransmissão PDCP; ou `"lose"`).
5. `t_cmd + interruption`: serving[u] = alvo; CSI `valid=False` até um novo relatório; OLLA reiniciado
   (se configurado); R̄ do escalonador mantido (configurável).
- A fila de tráfego do UE é transferida (encaminhamento de dados via Xn, sem perda) — padrão.
- Tempo de interrupção: a TS 38.133 §6.1.1 define os requisitos de interrupção de HO
  (T_interrupt = T_search + T_IU + T_processing + T_Δ + T_margin, conferido no TS 38.133 V17.7.0 §6.1.1.2.2:
  T_search = 0 com alvo conhecido, T_Δ = T_rs (periodicidade SMTC), T_processing ≤ 20 ms, T_margin ≤ 2 ms, T_IU ≤ período
  de associação SSB→PRACH + 10 ms; ex.: alvo conhecido, SMTC 20 ms, associação 10 ms → ≤ 62 ms); padrão 40 ms
  (execução do HO na TR 36.839 V11.1.0 Tab. 5.2.4.1). `interruption_ms=0` emula DAPS/make-before-break
  (Rel-16) — documentado como idealização.

## 8. Falha de enlace de rádio (RLF; opcional, `rlf_enabled=true`)
Com base na TS 38.331 §5.3.10 e na TS 38.133 §8.1 (RLM):
- Qout: SINR de banda larga da servidora (média em `rlm_out_window_ms`=200) abaixo de `q_out_db` (padrão
  −8 dB) ⇒ indicação out-of-sync; Qin: acima de `q_in_db` (padrão −6 dB, janela 100 ms) ⇒ in-sync.
  (Os limiares correspondem a uma BLER hipotética do PDCCH de 10% e 2%; os valores em dB são uma convenção da literatura — conferido:
  BLER_out = 10 % e BLER_in = 2 % no TS 38.133 V17.7.0 Tab. 8.1.1-1; janelas 200/100 ms = T_Evaluate_out/in sem DRX
  (Tab. 8.1.2.2-1, FR1); −8/−6 dB, N310 = N311 = 1 e T310 = 1 s são os valores da TR 36.839 V11.1.0 Tab. 5.2.1.3.1.)
- N310 out-of-sync consecutivos ⇒ inicia T310; N311 in-sync ⇒ interrompe o T310. T310 expira ⇒ RLF.
  Valores padrão: N310 = 1, N311 = 1, T310 = 1000 ms (conferido: valores padrão da TS 38.331 V17.3.0 §9.2.3; T311 = 30 000 ms).
- RLF ⇒ UE interrompido por `reestablish_ms` (padrão 100) e reassociado por `max_rsrp`.
- Falha de HO: RLF na fonte entre t_trig e t_cmd, ou SINR do alvo < q_out em t_cmd + interrupção.

## 9. Métricas
`ho_count`, `ho_rate_per_ue_per_s`, `pingpong_count` (HO de volta à célula anterior em
`< t_pp` = 1 s; conferido: TR 36.839 V11.1.0 §5.2.2, Definição 5, MTS recomendado = 1 s), `rlf_count`, `ho_failure_count`, `time_interrupted_s`
por UE, `time_of_stay` entre HOs.

## 10. Testes
- H1 (A3 entrada): Mp = −90, Mn = −88, Off = 3, Hys = 1 → −89 > −87? Não. Mn = −85 → −86 > −87 → entra.
- H2 (TTT): l1_period 40 ms, TTT 160 ms: condição verdadeira nas amostras t = 0, 40, 80, 120, 160 ms
  → dispara em 160 ms; se falsa em 120 ms e verdadeira de 160 ms em diante → reinicia e dispara em 320 ms.
- H3 (saída): com o temporizador em andamento, Mn + Hys < Mp + Off → reinicia.
- H4 (linha do tempo): μ=1, trig no slot 100, report 10 ms, prep 30 ms, interrupção 30 ms →
  t_cmd = 100 + 20 + 60 = 180; interrompido nos slots 180..239; servido pelo alvo a partir de 240.
- H5 (ping-pong): HO A→B em t=1 s e B→A em t=1,5 s → 1 ping-pong.
- H6 (determinismo): mesma semente → mesmos eventos.
- H7 (cenário de trajetória): UE em movimento retilíneo entre 2 sites a 30 m/s, sem sombreamento → exatamente 1 HO, próximo
  ao ponto onde RSRP_B − RSRP_A = Off + Hys, atrasado ~TTT·v.

## 11. Referências
- 3GPP TS 38.331, "NR; RRC protocol specification", §5.3.10 (RLF), §5.5.3.2 (L3 filtering),
  §5.5.4.4 (Event A3), IEs `ReportConfigNR`, `TimeToTrigger`, `Hysteresis`, `FilterCoefficient`,
  `RLF-TimersAndConstants`.
- 3GPP TS 38.215, §5.1.1 (SS-RSRP).
- 3GPP TS 38.133, §6.1.1 (interrupção de HO), §8.1 (RLM).
- 3GPP TS 38.304, §5.2.4 (seleção/reseleção).
- 3GPP TR 36.839 V11.1.0, "Mobility enhancements in heterogeneous networks" (parâmetros de HO, ping-pong).
- 3GPP TR 36.932 (small cells, CRE).
