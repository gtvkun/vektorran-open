# Especificação: tráfego, fila por pacote e QoS (5QI)

> Kind: `traffic`. Módulos: `traffic/queue.py` (fila SoA), `traffic/qos.py` (tabela 5QI),
> `traffic/models/*.py` (geradores), `traffic/mix.py` (mistura por grupo).
> Passo 4 do slot: chegadas + descarte por prazo. O escalonador lê `buffer_bytes`, `hol_delay_s`,
> a QoS; o HARQ retira/repõe bytes; as métricas leem as estatísticas.

## 1. Propósito
Gerar chegadas de pacotes por UE com modelos padronizados, manter uma fila FIFO **por pacote**
(com segmentação), calcular o atraso HOL, aplicar descarte por prazo/estouro e produzir
estatísticas de QoS por UE e por 5QI, de forma reprodutível e independente das decisões do
escalonador.

## 2. Interface

```python
class TrafficModel(Protocol):                 # kind "traffic" (gerador)
    def reset(self, ue_ids: Int[K], numerology: Numerology, rng_factory) -> None
    def arrivals(self, t: int) -> PacketBatch   # pacotes que chegam no slot t (para seus UEs)

@dataclass
class PacketBatch:   # SoA
    ue: Int[N]; size_bytes: Int[N]; arrival_slot: Int[N]; arrival_time_s: Float[N]
    flow_tag: Int[N]  # opcional (ex. id do arquivo FTP / frame de vídeo)

class PacketQueue:                            # traffic/queue.py (não é kind; 1 instância global)
    def push(self, batch: PacketBatch) -> None
    def drop_expired(self, t: int) -> DropReport
    def buffer_bytes(self) -> Int[U]
    def hol_delay_s(self, t: int) -> Float[U]
    def pull(self, ue: int, n_bytes: int, t: int) -> list[Segment]   # retira p/ um TB (HARQ guarda)
    def requeue_front(self, ue: int, segments: list[Segment]) -> None
    def delivered(self, ue: int, segments: list[Segment], t: int) -> None  # ACK: fecha pacotes completos
    def lost(self, ue: int, segments, t, reason) -> None
    stats: QueueStats
```

### 2.1 Estrutura (struct-of-arrays, sem objetos por pacote)
Buffers circulares pré-alocados `[U, Q_max]` (Q_max padrão 4096 por UE; cresce ×2 se necessário):
`size`, `remaining`, `arrival_slot`, `arrival_time_s`, `deadline_slot`, `flow_tag`,
mais `head[U]`, `tail[U]`, `count[U]`, `bytes[U]`. Os bytes em trânsito (HARQ) **não** ficam em
`bytes[U]`, mas em `in_flight[U]`; cada `Segment = (ue, slot_idx_do_pacote, offset, n_bytes, arrival_slot)`.

Buffer cheio (full buffer): indicador `full_buffer[U]`; `buffer_bytes = INT64_MAX//2`; `pull` sintetiza segmentos;
sem atraso/descarte.

### 2.2 Regras da fila
- FIFO por UE (um fluxo por UE na v1; vários fluxos por UE são uma extensão: `flow` como 2ª dimensão).
- `pull(n_bytes)`: retira da cabeça da fila, segmentando o último pacote (segmentação RLC; TS 38.322).
  `n_bytes = floor(TBS/8) − header_bytes·(nº de SDUs/segmentos)`; `header_bytes` padrão 0
  (sobrecarga de MAC/RLC/PDCP desconsiderada; parâmetro para estudos — valores conferidos:
  PDCP 2 B (SN de 12 bits) ou 3 B (SN de 18 bits), TS 38.323 V17.5.0 §6.2.2; RLC UMD 1 B (SDU inteira) ou 1–2 B + 2 B
  de SO (segmento), AMD 2–3 B (SN de 12/18 bits) + 2 B de SO por segmento, TS 38.322 V17.3.0 §6.2.2; subcabeçalho
  MAC 2–3 B (campo L de 8/16 bits), TS 38.321 §6.1.2).
- Um pacote é **entregue** quando todos os seus bytes tiverem ACK; atraso do pacote =
  `(t_ack_tx − arrival_slot + 1)·slot_s`, em que t_ack_tx = slot da transmissão (bem-sucedida) do
  último segmento (o "+1" contabiliza o fim do slot). O atraso de realimentação do HARQ não é incluído (opção
  `delay_includes_harq_feedback=false`).
- Atraso HOL: `(t − arrival_slot[head] )·slot_s` do pacote na cabeça da fila com bytes não enviados;
  0 se a fila estiver vazia. (Os bytes em trânsito não contam — o escalonador vê o próximo dado a enviar.)
- **Descarte por prazo** (passo 4; equivalente ao `discardTimer` do PDCP, TS 38.323 §5.2.2.2 —
  modelado no gNB): pacotes inteiramente na fila com `t > deadline_slot` são removidos,
  `reason="deadline"`. Pacotes parcialmente transmitidos não são descartados (simplificação).
  `deadline_slot = arrival_slot + ceil(discard_ms·2^μ)`. Padrão: `discard_ms = PDB do 5QI`
  para GBR/delay-critical GBR; `None` (sem descarte) para non-GBR. O parâmetro `discard_factor`
  (padrão 1.0) multiplica o PDB.
- **Estouro**: `max_queue_bytes[U]` (padrão None); o pacote que não cabe é descartado na chegada
  (`reason="overflow"`, tail drop).
- Perdas HARQ: `reason="harq"` (do kind `harq` com `on_max_tx_failure="drop"`).

### 2.3 Estatísticas (`QueueStats`, acumuladas; janelas via observadores)
Por UE: `arrived_pkts/bytes`, `delivered_pkts/bytes`, `dropped_pkts/bytes[reason]`,
`delay_sum_s`, `delay_sumsq_s`, `delay_count`, `delay_hist[U, n_bins]` (bins log-espaçados
0,1 ms … 10 s, 64 bins — permite percentis aproximados), `pdb_violations` (entregues com
atraso > PDB + descartados por prazo), `bytes_within_pdb`.
Derivadas: vazão útil (goodput) = delivered_bytes·8/T; PLR = (dropped)/(arrived); taxa de violação de PDB;
p50/p95/p99 do atraso; para FTP: vazão percebida pelo usuário (user perceived throughput) por arquivo (§4.3).
Por 5QI: agregação das mesmas grandezas.

## 3. QoS: tabela 5QI (TS 23.501 Tab. 5.7.4-1)

Conferida com a TS 23.501 V19.5.0 (ETSI TS 123 501 V19.5.0, 2026-01) e V17.7.0, Tab. 5.7.4-1 (e com uma reprodução
pública da V20.2.0). Nota: na Rel-17 (V17.7.0), o 5QI 75 estava reservado (NOTE 14); na V19.5.0, voltou a ser usado para V2X/A2X,
com os valores abaixo. Colunas: tipo de recurso, nível de prioridade
padrão, PDB (Packet Delay Budget, CN+AN), PER (Packet Error Rate), MDBV (Maximum Data Burst
Volume), janela de média, exemplos. As NOTAS da norma (ajustes de PDB, p.ex., subtrair o atraso
da CN) não são reproduzidas — ver §3.1.

| 5QI | Tipo | Prior. | PDB | PER | MDBV | Janela | Exemplos |
|---|---|---|---|---|---|---|---|
| 1 | GBR | 20 | 100 ms | 1e−2 | – | 2000 ms | Voz conversacional |
| 2 | GBR | 40 | 150 ms | 1e−3 | – | 2000 ms | Vídeo conversacional (live) |
| 3 | GBR | 30 | 50 ms | 1e−3 | – | 2000 ms | Jogos em tempo real, V2X, automação de processos (monitoramento) |
| 4 | GBR | 50 | 300 ms | 1e−6 | – | 2000 ms | Vídeo não conversacional (streaming com buffer) |
| 65 | GBR | 7 | 75 ms | 1e−2 | – | 2000 ms | MC-PTT voz (mission critical) |
| 66 | GBR | 20 | 100 ms | 1e−2 | – | 2000 ms | Voz PTT não-MC |
| 67 | GBR | 15 | 100 ms | 1e−3 | – | 2000 ms | Vídeo mission critical |
| 75 | GBR | 25 | 50 ms | 1e−2 | – | 2000 ms | Mensagens V2X/A2X |
| 71 | GBR | 56 | 150 ms | 1e−6 | – | 2000 ms | Live uplink streaming |
| 72 | GBR | 56 | 300 ms | 1e−4 | – | 2000 ms | Live uplink streaming |
| 73 | GBR | 56 | 300 ms | 1e−8 | – | 2000 ms | Live uplink streaming |
| 74 | GBR | 56 | 500 ms | 1e−8 | – | 2000 ms | Live uplink streaming |
| 76 | GBR | 56 | 500 ms | 1e−4 | – | 2000 ms | Live uplink streaming |
| 5 | Non-GBR | 10 | 100 ms | 1e−6 | – | – | Sinalização IMS |
| 6 | Non-GBR | 60 | 300 ms | 1e−6 | – | – | Vídeo com buffer, TCP (web, e-mail, FTP) |
| 7 | Non-GBR | 70 | 100 ms | 1e−3 | – | – | Voz, vídeo live, jogos interativos |
| 8 | Non-GBR | 80 | 300 ms | 1e−6 | – | – | Vídeo com buffer, TCP |
| 9 | Non-GBR | 90 | 300 ms | 1e−6 | – | – | Vídeo com buffer, TCP (padrão) |
| 10 | Non-GBR | 90 | 1100 ms | 1e−6 | – | – | Idem, incluindo acesso por satélite |
| 69 | Non-GBR | 5 | 60 ms | 1e−6 | – | – | Sinalização MC sensível a atraso |
| 70 | Non-GBR | 55 | 200 ms | 1e−6 | – | – | Dados MC |
| 79 | Non-GBR | 65 | 50 ms | 1e−2 | – | – | Mensagens V2X |
| 80 | Non-GBR | 68 | 10 ms | 1e−6 | – | – | eMBB baixa latência, AR |
| 82 | Delay-critical GBR | 19 | 10 ms | 1e−4 | 255 B | 2000 ms | Automação discreta |
| 83 | Delay-critical GBR | 22 | 10 ms | 1e−4 | 1354 B | 2000 ms | Automação discreta; V2X platooning |
| 84 | Delay-critical GBR | 24 | 30 ms | 1e−5 | 1354 B | 2000 ms | Sistemas de transporte inteligentes |
| 85 | Delay-critical GBR | 21 | 5 ms | 1e−5 | 255 B | 2000 ms | Distribuição elétrica alta tensão; V2X remote driving |
| 86 | Delay-critical GBR | 18 | 5 ms | 1e−4 | 1354 B | 2000 ms | V2X anticolisão, platooning |
| 87 | Delay-critical GBR | 25 | 5 ms | 1e−3 | 500 B | 2000 ms | Interativo — dados de rastreamento de movimento |
| 88 | Delay-critical GBR | 25 | 10 ms | 1e−3 | 1125 B | 2000 ms | Interativo — rastreamento de movimento |
| 89 | Delay-critical GBR | 25 | 15 ms | 1e−4 | 17000 B | 2000 ms | Conteúdo visual para renderização cloud/edge/split |
| 90 | Delay-critical GBR | 25 | 20 ms | 1e−4 | 63000 B | 2000 ms | Conteúdo visual para renderização cloud/edge/split |

Implementação: `QOS_TABLE: dict[int, Qos5qi]` (dataclass: `resource_type`, `priority`, `pdb_ms`,
`per`, `mdbv_bytes|None`, `avg_window_ms|None`, `examples`), arquivo de dados
`traffic/data/5qi.yaml` com campo `source: "TS 23.501 V20.2.0 Tab. 5.7.4-1"`. 5QIs não padronizados
(128–254) podem ser definidos no cenário.

### 3.1 PDB na RAN
A norma define o PDB fim a fim entre o UE e a UPF; parte dele cabe à CN (a TS 23.501 cita valores de
1–20 ms, conforme as NOTEs; conferido nas NOTEs 4–7 e 13 da Tab. 5.7.4-1: CN PDB estático de 1 ms para os 5QI
82, 83, 87–90; 2 ms para 80, 85, 86; 5 ms para 84; 10 ms para 65, 69, 70; 20 ms para 1–10, 66, 67, 71–73, 75, 76, 79;
nenhum para 74). Parâmetro global `cn_delay_ms` (padrão 0; ex.: 20 para os
5QI GBR "clássicos"): `pdb_ran = PDB − cn_delay_ms`, usado para descarte, métricas e escalonadores.

### 3.2 Arrays expostos ao escalonador (`QosArrays`)
`five_qi[U]`, `priority[U]`, `pdb_s[U]` (RAN), `per[U]`, `is_gbr[U]` (GBR ou DC-GBR),
`is_rt[U]` (= is_gbr ou pdb ≤ `rt_pdb_threshold_ms`=100), `gbr_bps[U]` (do grupo de tráfego;
padrão = taxa média do modelo de fonte para GBR), `mdbv_bytes[U]`.

## 4. Modelos de tráfego

Todos geram instantes de chegada em **tempo contínuo** [s] e os mapeiam para slots,
`arrival_slot = floor(t_arr / slot_s + 1e−9)` (vários pacotes no mesmo slot permitidos).
Cada UE tem o seu próprio fluxo `rng = factory("traffic", ue_id)` (SeedSequence com spawn key
(ID_TRAFFIC, ue)), gerado de forma **antecipada e sob demanda (lazy)**: a sequência de chegadas de um
UE não depende de nada além da semente → idêntica entre escalonadores (números aleatórios comuns).
Deslocamento inicial: fase uniforme em [0, período) por UE (fluxo do UE) para fontes periódicas.

### 4.1 Buffer cheio (`full_buffer`)
Fila sempre com dados. Parâmetros: nenhum. Métricas de atraso indefinidas (NaN).

### 4.2 CBR (`cbr`)
Pacote de `size_bytes` a cada `period_ms` (+ jitter opcional ~ U[−j, j]).

| Parâmetro | Valor padrão | Faixa | Unidade |
|---|---|---|---|
| `size_bytes` | 1500 | 1..10⁶ | B |
| `period_ms` | 10 | >0 | ms |
| `jitter_ms` | 0 | ≥0 | ms |
| `phase` | `random` | random, zero | – |

Teste T1: μ=1, 100 B a cada 20 ms, fase zero → chegadas nos slots 0, 40, 80, …; em 1 s: 50 pacotes, 5000 B.

### 4.3 FTP Model 3 (`ftp3`)
Referência: 3GPP TR 36.872 V12.1.0 Anexo A.1 e TR 36.889 V13.0.0 Anexo A.1 (definição de "FTP
traffic model 3") — seções conferidas: linha "Traffic model" das tabelas de hipóteses (ex. TR 36.872 Tab. A.1.1-1;
TR 36.889 A.1.1/A.1.2), arquivo de 0,5 Mbytes; FTP 1/2 em TR 36.814 V9.0.0 §A.2.1.3.1. Modelo: arquivos de tamanho fixo chegam a cada UE
segundo um processo de Poisson; cada arquivo torna-se um "pacote" grande (segmentado pela fila).

| Parâmetro | Valor padrão | Faixa | Unidade | Fonte |
|---|---|---|---|---|
| `file_size_bytes` | 500 000 (0,5 MB) | 0,1 MB / 0,5 MB / 2 MB usuais | B | TR 36.872/36.889 (conferido: MB = 10⁶ B; a TR 36.814 V9.0.0 §A.2.1.3.4 usa "500kbyte = 4 Mbit") |
| `lambda_per_s` | 1.0 | >0 | arquivos/s por UE | escolhido para a carga ofertada |
| `offered_load_bps` | – | – | bit/s | alternativa: λ = carga/(8·tamanho) |

Decisão: o valor padrão é `file_size_bytes = 500_000` (0,5·10⁶) — explícito no YAML para evitar
ambiguidade (convenção conferida: 10⁶ B).
Métrica específica: **vazão percebida pelo usuário** (user perceived throughput, UPT) por arquivo = `8·file_size / (t_last_byte_ack − t_arrival)`;
informar média, p5, p50 e p95 da UPT (métrica 3GPP usual para FTP 3).
Teste T2: λ = 2/s, 2000 s → nº de arquivos ≈ 4000 ± 3·√4000 (≈190); inter-chegadas com média 0,5 s
(teste KS em relação à exponencial, p > 0,01).

### 4.4 VoIP (`voip`) — modelo on–off de 2 estados
Referências: ITU-R M.2135-1 (2009), Anexo 2 §2 ("VoIP traffic model", Tab. A2-1) e 3GPP TR 36.814 V9.0.0
§A.2.1.3.2 (métricas VoIP) — seções conferidas; modelo também em IEEE 802.16m EMD.

- Cadeia de Markov com estados ON (talk spurt) e OFF (silêncio), avaliada a cada quadro de voz
  de 20 ms; probabilidade de mudança de estado por quadro `c = 0.01` em ambos → duração média de
  cada estado 2 s, fator de atividade 50%.
- ON: um pacote a cada 20 ms com `payload_on_bytes` = 40 B (AMR 12,2 kbit/s: 244 bits ≈ 31 B
  + sobrecarga, conferido na M.2135-1 Tab. A2-1: pré-cabeçalho RTP de 10 bits (244 + 10 = 254 bits → 32 B), RTP/UDP/IP
  comprimido 4 B, RLC/segurança 2 B, CRC 2 B → 40 B).
- OFF: SID a cada 160 ms com `payload_sid_bytes` = 15 B (conferido: M.2135-1 Tab. A2-1, "5 bytes + header").
- Estado inicial: estacionário (ON com prob. 0,5). 5QI padrão 1.
- Critério usual de capacidade VoIP: UE satisfeito se ≥ 98% dos pacotes forem entregues com ≤ 50 ms de
  atraso na RAN; capacidade = nº de UEs/célula com ≥ 95% satisfeitos (conferido: TR 36.814 V9.0.0
  §A.2.1.3.2, valores entre colchetes [95 %], [98 %], [50 ms]; a ITU-R M.2135-1 §7.1.3 exige < 2 % de usuários em
  outage, i.e. ≥ 98 % satisfeitos). Implementar como métrica `voip_satisfaction(threshold_ms=50, ratio=0.98)`.

| Parâmetro | Valor padrão | Unidade |
|---|---|---|
| `frame_ms` | 20 | ms |
| `p_switch` | 0.01 | por quadro |
| `payload_on_bytes` | 40 | B |
| `sid_period_ms` | 160 | ms |
| `payload_sid_bytes` | 15 | B |

Teste T3: 10⁴ s simulados → fração de tempo ON ∈ [0,48, 0,52]; taxa média ≈ 0,5·40·8/0,02 +
0,5·15·8/0,16 = 8000 + 375 = 8375 bit/s (±3%).

### 4.5 Vídeo — NGMN streaming (`video_ngmn`)
Referência: NGMN Alliance, "NGMN Radio Access Performance Evaluation Methodology", v1.0, jan. 2008,
Anexo A, Tab. 8 "Video Streaming Traffic Parameters" — conferido. O k da Pareto (40 B / 2,5 ms) foi confirmado na
Tab. 40 do IEEE 802.16m-08/004r5 (EMD), que traz os mesmos parâmetros. Nota: o EMD descarta e sorteia novamente x > máx;
o NGMN (e esta especificação) satura em máx.

- Quadros a cada 100 ms (10 fps); 8 pacotes (slices) por quadro.
- Tamanho do pacote: Pareto truncada, K = 40 B, α = 1.2, máx 250 B (média ≈ 100 B).
- Intervalo entre pacotes no quadro: Pareto truncada, K = 2.5 ms, α = 1.2, máx 12.5 ms (média ≈ 6 ms).
- Taxa média nominal 64 kbit/s (8·100 B·8 bit / 0,1 s).
- Pareto truncada: `x = K / U^{1/α}`, U ~ U(0,1]; se x > máx → x = máx (truncamento por
  saturação, como no NGMN). Média: `E = αK/(α−1) − K^α·máx^{1−α}/(α−1)`
  → tamanho: 240 − 138,6 = 101,4 B; intervalo: 15 − 9,06 = 5,94 ms.

Teste T4: 10⁵ amostras → médias 101,4 B ± 1% e 5,94 ms ± 1%.

### 4.6 XR / cloud gaming (`xr`) — 3GPP TR 38.838
Referência: 3GPP TR 38.838 V17.0.0, "Study on XR (Extended Reality) evaluations for NR", §5.1
(modelos de tráfego DL) — conferido: §5.1.1 Tab. 5.1.1.1-1 (tamanho), 5.1.1.2-1 (jitter), 5.1.1.4-1 (X = 99 %);
§5.3.1 Tab. 5.3.1-1 (VR: R = 30/45 Mb/s, opcional 60; F = 60 fps; PDB 10 ms, opcional 5/20); §5.4.1 Tab. 5.4.1-1
(CG: R = 30/8 Mb/s, opcional 45; PDB 15 ms, opcional 10/30); §7.2.2 (capacidade com Y = 90 %, opcional 95 %).
F = 30/90 fps são extensões deste trabalho (a TR usa 60 fps e menciona 120).

- Um pacote (frame/"PDU set") por quadro de vídeo a `fps` (padrão 60; opções 30, 90, 120).
- Tamanho: Gaussiana truncada com média `S̄ = R/(8·fps)` bytes, desvio 10,5% de S̄, faixa
  [50%, 150%]·S̄ (reamostrar fora da faixa).
- Jitter de chegada: Gaussiana truncada média 0, desvio 2 ms, faixa [−4, 4] ms, somada ao instante
  nominal k/fps.
- `rate_mbps` padrão 30 (VR/AR; 45 alternativo; CG 8 ou 30).
- PDB padrão 10 ms (VR/AR), 15 ms (CG); confiabilidade: UE satisfeito se ≥ 99% dos pacotes
  entregues dentro do PDB; capacidade = nº de UEs/célula com ≥ 90% satisfeitos.
- Um pacote > MTU é um "pacote" lógico na fila (segmentado pelo MAC). Teste T5: R=30 Mb/s, 60 fps
  → S̄ = 62 500 B; amostras ∈ [31 250, 93 750]; taxa média 30 Mb/s ± 1%.

### 4.7 Mistura por grupo (`mix`)
```yaml
traffic:
  assignment: fraction        # fraction | count | by_ue_index
  groups:
    - {name: embb, fraction: 0.6, model: ftp3, params: {lambda_per_s: 1.5}, five_qi: 9}
    - {name: voice, fraction: 0.3, model: voip, five_qi: 1}
    - {name: xr, fraction: 0.1, model: xr, params: {rate_mbps: 30, fps: 60}, five_qi: 89, gbr_bps: 3.0e7}
```
Atribuição: `fraction` → contagens pelo método dos maiores restos (largest remainder) aplicado a fraction·U; depois, permutação aleatória dos
UEs com o fluxo `traffic/assign` (independente dos demais). `group[U]` exposto em `SlotReport` para
métricas por grupo. A soma das frações deve ser 1 (±1e−9) — validação pydantic.
Teste T6: U=10, frações (0.6, 0.3, 0.1) → contagens (6, 3, 1); mesma semente → mesma atribuição.

## 5. Conversão de tempos (ms → slots)
Por meio de `Numerology.ms_to_slots` (`phy_tables.md` §3.1): prazos e descarte com `ceil`; janelas de média
com `floor`; mínimo 1 slot. Toda grandeza de QoS é armazenada em segundos **e** em slots
(`pdb_slots[U]`) no `reset()`. Teste: PDB 5 ms em μ=3 → 40 slots; em μ=0 → 5 slots.

## 6. Testes de contrato (kind `traffic`)
1. Determinismo: mesma semente → mesmas chegadas (bytes e slots) por UE.
2. Independência: as chegadas não mudam se o escalonador mudar (executar com RR e PF e comparar `arrived`).
3. Conservação: `arrived = delivered + dropped + in_queue + in_flight` (bytes) a todo slot.
4. FIFO: o atraso dos pacotes entregues de um UE é consistente com a ordem de chegada (pacotes entregues
   em ordem de `arrival_slot`).
5. Descarte: nenhum pacote entregue com `t_tx > deadline_slot` se o descarte está ativo e o pacote
   estava inteiro na fila no prazo.
6. HOL: `hol_delay_s(t)` = 0 para fila vazia; cresce 1 slot por slot sem serviço.

## 7. Referências
- 3GPP TS 23.501, "System architecture for the 5G System", §5.7.3–5.7.4, Tab. 5.7.4-1.
- 3GPP TS 38.322 (RLC), TS 38.323 (PDCP, §5.2.2.2 discardTimer), TS 38.321 (MAC).
- 3GPP TR 36.814 V9.2.0, Annex A (modelos de tráfego); 3GPP TR 36.872 V12.1.0, Annex A; 3GPP TR 36.889 V13.0.0, Annex A (FTP model 3).
- 3GPP TR 25.814 V7.1.0 (critério de capacidade VoIP).
- ITU-R M.2135-1, "Guidelines for evaluation of radio interface technologies for IMT-Advanced", 2009.
- NGMN Alliance, "NGMN Radio Access Performance Evaluation Methodology", v1.0, 2008.
- 3GPP TR 38.838 V17.0.0, "Study on XR (Extended Reality) evaluations for NR", 2021.
