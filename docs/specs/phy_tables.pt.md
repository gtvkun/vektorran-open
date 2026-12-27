# Especificação: `phy/tables` — numerologia, grade de recursos, CQI, MCS e TBS

> Status: especificação normativa para implementação. Fonte única para o implementador.
> Clean-room: redigida a partir de 3GPP TS 38.211, TS 38.212, TS 38.214, TS 38.101-1/-2.
> Os itens antes marcados como CONFERIR foram verificados com a TS 38.211 V17.4.0, TS 38.214 V17.5.0,
> TS 38.101-1 V17.7.0 e TS 38.101-2 V17.7.0; ver `docs/standards_check.md`.

## 1. Propósito

Fornecer, como funções puras e tabelas constantes (sem estado, sem RNG), tudo o que o
restante do simulador precisa para converter "RBs + MCS + camadas" em bits:

1. numerologia (μ, SCS, duração de slot/símbolo, slots por quadro);
2. número de RBs por largura de banda de canal e SCS (máxima configuração de transmissão);
3. tabelas de CQI (3 tabelas) e de MCS (3 tabelas de PDSCH);
4. cálculo do tamanho do bloco de transporte (TBS) segundo a TS 38.214 §5.1.3.2, incluindo N_RE,
   sobrecarga (overhead), DMRS, segmentação em blocos de código (code blocks) e seleção do base graph do LDPC (TS 38.212 §7.2.2);
5. capacidade em bits por RB, para uso dos escalonadores (tabela pré-calculada `[n_mcs]`).

Módulo: `src/vektorran/phy/tables.py` (+ `phy/numerology.py`). Não é um `kind` do registro;
trata-se de uma biblioteca usada por `link_abstraction`, `link_adaptation`, `scheduler`, `csi`, `traffic`.

## 2. Interface

```python
# phy/numerology.py
@dataclass(frozen=True)
class Numerology:
    mu: int                     # 0..6
    cp: Literal["normal", "extended"] = "normal"
    @property scs_khz -> float            # 15 * 2**mu
    @property slots_per_subframe -> int   # 2**mu
    @property slots_per_frame -> int      # 10 * 2**mu
    @property slot_duration_s -> float    # 1e-3 / 2**mu
    @property symbols_per_slot -> int     # 14 (normal) | 12 (extended, só mu=2)
    @property rb_bandwidth_hz -> float    # 12 * scs
    def ms_to_slots(self, t_ms: float, mode="ceil") -> int

def n_rb(bw_mhz: float, scs_khz: int, fr: Literal["FR1","FR2"]="FR1") -> int   # §4

# phy/tables.py
CQI_TABLES: dict[int, np.ndarray]   # 1,2,3 -> array [16, 3] (Qm, R*1024, eficiência); linha 0 = out of range (NaN)
MCS_TABLES: dict[int, np.ndarray]   # 1,2,3 -> array [32, 3] (Qm, R*1024, eficiência); reservados = NaN em R
TBS_TABLE_SMALL: np.ndarray         # [93] int, Tabela 5.1.3.2-1

def mcs_params(mcs: np.ndarray, table: int) -> tuple[Qm[...], R[...]]       # vetorizado; R já /1024
def n_re_per_prb(n_symb_sh, n_dmrs_prb, n_oh_prb) -> int                 # §6.1
def tbs(n_prb, mcs, layers, table=1, n_symb_sh=12, n_dmrs_prb=12, n_oh_prb=0) -> np.ndarray[int]
def tbs_scalar(...) -> TbsInfo   # dataclass com n_re, n_info, n_info_q, tbs, C, base_graph, crc_bits
def ldpc_base_graph(A: int, R: float) -> Literal[1, 2]
def code_block_segmentation(B: int, bg: int) -> tuple[C, K_prime, K]   # TS 38.212 §5.2.2 (opcional)
def bits_per_rb_table(table, n_symb_sh, n_dmrs_prb, n_oh_prb, layers_max=8) -> np.ndarray  # [32, layers_max]
```

Requisitos de implementação:
- `tbs` **vetorizado** sobre arrays de `n_prb`, `mcs`, `layers` com broadcasting (forma de
  saída = forma do broadcast). Os escalonadores a chamam para `[U]` ou `[U, B]` por slot.
- Para desempenho, `tbs` pode ser memoizado em uma tabela `[n_mcs, n_prb_max+1, layers_max]`
  construída no `reset()` (273 × 32 × 8 ≈ 70 k entradas — trivial).
- Inteiros: usar `int64`; o TBS máximo (≈1,3 Mbit para 4 camadas, ≈2,5 Mbit para 8) é representável.
- Arredondamento "round" da norma: implementar como `floor(x + 0.5)` (NÃO o `round()` do
  Python/NumPy, que usa arredondamento bancário).

## 3. Numerologia (TS 38.211 §4.2, §4.3)

Δf = 2^μ · 15 kHz (TS 38.211 Tab. 4.2-1).

| μ | SCS [kHz] | CP | símbolos/slot | slots/subquadro | slots/quadro | duração do slot [ms] | Faixa |
|---|---|---|---|---|---|---|---|
| 0 | 15 | normal | 14 | 1 | 10 | 1 | FR1 |
| 1 | 30 | normal | 14 | 2 | 20 | 0,5 | FR1 |
| 2 | 60 | normal/estendido | 14 / 12 | 4 | 40 | 0,25 | FR1, FR2 |
| 3 | 120 | normal | 14 | 8 | 80 | 0,125 | FR2 |
| 4 | 240 | normal | 14 | 16 | 160 | 0,0625 | FR2 (só SSB em Rel-15) |
| 5 | 480 | normal | 14 | 32 | 320 | 0,03125 | FR2-2 (Rel-17) |
| 6 | 960 | normal | 14 | 64 | 640 | 0,015625 | FR2-2 (Rel-17) |

Fontes: TS 38.211 Tab. 4.2-1, 4.3.2-1, 4.3.2-2. μ = 5, 6 foram introduzidos na Rel-17 (conferido: presentes
na Tab. 4.2-1 da TS 38.211 V17.4.0). O simulador aceita μ ∈ {0..6}; a validação pydantic emite um aviso se
(μ, FR) não for uma combinação padronizada para dados.

Duração de símbolo (com CP normal, média): T_symb ≈ slot_duration / 14. O simulador não modela
o CP explicitamente no nível de sistema (a sobrecarga do CP já está implícita na taxa de símbolos).

Um RB = 12 subportadoras (TS 38.211 §4.4.4.1): largura = 12 · Δf (180 kHz em μ=0; 360 kHz em μ=1).

### 3.1 Conversão ms → slots
`ms_to_slots(t_ms, mode)`: `n = t_ms * 2**mu` (pois 1 ms = 2^μ slots).
- `mode="ceil"` (padrão para prazos/atrasos de processamento): `ceil(n - 1e-9)`;
- `mode="floor"` (para janelas de média): `floor(n + 1e-9)`;
- `mode="round"`: `floor(n + 0.5)`.
Testes: μ=1, 100 ms → 200; μ=3, 0,5 ms → 4; μ=0, 0,3 ms ceil → 1, floor → 0.

## 4. Número de RBs por largura de banda (TS 38.101-1 Tab. 5.3.2-1; TS 38.101-2 Tab. 5.3.2-1)

N_RB = configuração máxima de transmissão (RBs utilizáveis, já descontada a banda de guarda).

### 4.1 FR1 (TS 38.101-1 Tab. 5.3.2-1)

| SCS \ BW [MHz] | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 50 | 60 | 70 | 80 | 90 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 15 kHz | 25 | 52 | 79 | 106 | 133 | 160 | 188 | 216 | 242 | 270 | N/A | N/A | N/A | N/A | N/A |
| 30 kHz | 11 | 24 | 38 | 51 | 65 | 78 | 92 | 106 | 119 | 133 | 162 | 189 | 217 | 245 | 273 |
| 60 kHz | N/A | 11 | 18 | 24 | 31 | 38 | 44 | 51 | 58 | 65 | 79 | 93 | 107 | 121 | 135 |

Conferido: a tabela inteira, inclusive as colunas de 35 e 45 MHz (242/92/119/44/58), é igual à TS 38.101-1
V17.7.0 Tab. 5.3.2-1.
Larguras < 5 MHz (Rel-18, ex. 3 MHz) estão fora do escopo.

### 4.2 FR2 (TS 38.101-2 Tab. 5.3.2-1)

| SCS \ BW [MHz] | 50 | 100 | 200 | 400 |
|---|---|---|---|---|
| 60 kHz | 66 | 132 | 264 | N/A |
| 120 kHz | 32 | 66 | 132 | 264 |

Conferido com a TS 38.101-2 V17.7.0 Tab. 5.3.2-1. Fora do escopo: SCS 480 kHz (400/800/1600 MHz → 66/124/248)
e 960 kHz (400/800/1600/2000 MHz → 33/62/124/148), opcionais nesta versão (release).

`n_rb(bw, scs)` gera `ValueError` para uma combinação N/A. O parâmetro de cenário alternativo
`n_rb_override: int` permite qualquer valor (ex. estudos com 6G "genérico").

### 4.3 Agrupamento em RBGs / sub-bandas
O simulador escalona com granularidade configurável `rbg_size` (padrão 1 = por PRB).
Para referência, TS 38.214 Tab. 5.1.2.2.1-1 (tamanho P do RBG nominal pela largura do BWP:
1–36 → 2/4; 37–72 → 4/8; 73–144 → 8/16; 145–275 → 16/16, configurações 1/2) — conferido (TS 38.214 V17.5.0).
Sub-bandas de CSI: ver `csi_harq_la.md`. Se `B % rbg_size != 0`, o último RBG é menor.
Toda a cadeia usa `B = ceil(N_RB / rbg_size)` "RBs lógicos"; o `n_prb` de cada RB lógico é
armazenado em `rb_width[B]` (int) para o cálculo de TBS.

## 5. Tabelas de CQI (TS 38.214 §5.2.2.1)

Colunas: índice de CQI, modulação (Qm), taxa de código × 1024, eficiência (bits/RE = Qm·R).
CQI 0 = "out of range" (o UE não deve ser escalonado com base nele).

### 5.1 Tabela 1 — TS 38.214 Tab. 5.2.2.1-2 (até 64QAM)

| CQI | Mod | R×1024 | Efic. |
|---|---|---|---|
| 0 | out of range | – | – |
| 1 | QPSK | 78 | 0.1523 |
| 2 | QPSK | 120 | 0.2344 |
| 3 | QPSK | 193 | 0.3770 |
| 4 | QPSK | 308 | 0.6016 |
| 5 | QPSK | 449 | 0.8770 |
| 6 | QPSK | 602 | 1.1758 |
| 7 | 16QAM | 378 | 1.4766 |
| 8 | 16QAM | 490 | 1.9141 |
| 9 | 16QAM | 616 | 2.4063 |
| 10 | 64QAM | 466 | 2.7305 |
| 11 | 64QAM | 567 | 3.3223 |
| 12 | 64QAM | 666 | 3.9023 |
| 13 | 64QAM | 772 | 4.5234 |
| 14 | 64QAM | 873 | 5.1152 |
| 15 | 64QAM | 948 | 5.5547 |

### 5.2 Tabela 2 — TS 38.214 Tab. 5.2.2.1-3 (até 256QAM)

| CQI | Mod | R×1024 | Efic. |
|---|---|---|---|
| 0 | out of range | – | – |
| 1 | QPSK | 78 | 0.1523 |
| 2 | QPSK | 193 | 0.3770 |
| 3 | QPSK | 449 | 0.8770 |
| 4 | 16QAM | 378 | 1.4766 |
| 5 | 16QAM | 490 | 1.9141 |
| 6 | 16QAM | 616 | 2.4063 |
| 7 | 64QAM | 466 | 2.7305 |
| 8 | 64QAM | 567 | 3.3223 |
| 9 | 64QAM | 666 | 3.9023 |
| 10 | 64QAM | 772 | 4.5234 |
| 11 | 64QAM | 873 | 5.1152 |
| 12 | 256QAM | 711 | 5.5547 |
| 13 | 256QAM | 797 | 6.2266 |
| 14 | 256QAM | 885 | 6.9141 |
| 15 | 256QAM | 948 | 7.4063 |

### 5.3 Tabela 3 — TS 38.214 Tab. 5.2.2.1-4 (baixa eficiência / URLLC)

| CQI | Mod | R×1024 | Efic. |
|---|---|---|---|
| 0 | out of range | – | – |
| 1 | QPSK | 30 | 0.0586 |
| 2 | QPSK | 50 | 0.0977 |
| 3 | QPSK | 78 | 0.1523 |
| 4 | QPSK | 120 | 0.2344 |
| 5 | QPSK | 193 | 0.3770 |
| 6 | QPSK | 308 | 0.6016 |
| 7 | QPSK | 449 | 0.8770 |
| 8 | QPSK | 602 | 1.1758 |
| 9 | 16QAM | 378 | 1.4766 |
| 10 | 16QAM | 490 | 1.9141 |
| 11 | 16QAM | 616 | 2.4063 |
| 12 | 64QAM | 466 | 2.7305 |
| 13 | 64QAM | 567 | 3.3223 |
| 14 | 64QAM | 666 | 3.9023 |
| 15 | 64QAM | 772 | 4.5234 |

BLER-alvo associada (TS 38.214 §5.2.2.1): tabelas 1 e 2 → 0,1; tabela 3 → 10⁻⁵.
Tabela 4 (Rel-17, 1024QAM, Tab. 5.2.2.1-5; existe na TS 38.214 V17.5.0, junto com a tabela MCS 5.1.3.1-4)
**não está incluída** (decisão de escopo).

## 6. Tabelas de MCS para PDSCH (TS 38.214 §5.1.3.1)

As linhas "reserved" contêm apenas Qm (usadas em retransmissões para indicar a modulação); R = NaN.
A adaptação de enlace NUNCA escolhe um índice reservado.

### 6.1 Tabela MCS 1 — Tab. 5.1.3.1-1 (64QAM), índices válidos 0..28

| MCS | Qm | R×1024 | Efic. | | MCS | Qm | R×1024 | Efic. |
|---|---|---|---|---|---|---|---|---|
| 0 | 2 | 120 | 0.2344 | | 16 | 4 | 658 | 2.5703 |
| 1 | 2 | 157 | 0.3066 | | 17 | 6 | 438 | 2.5664 |
| 2 | 2 | 193 | 0.3770 | | 18 | 6 | 466 | 2.7305 |
| 3 | 2 | 251 | 0.4902 | | 19 | 6 | 517 | 3.0293 |
| 4 | 2 | 308 | 0.6016 | | 20 | 6 | 567 | 3.3223 |
| 5 | 2 | 379 | 0.7402 | | 21 | 6 | 616 | 3.6094 |
| 6 | 2 | 449 | 0.8770 | | 22 | 6 | 666 | 3.9023 |
| 7 | 2 | 526 | 1.0273 | | 23 | 6 | 719 | 4.2129 |
| 8 | 2 | 602 | 1.1758 | | 24 | 6 | 772 | 4.5234 |
| 9 | 2 | 679 | 1.3262 | | 25 | 6 | 822 | 4.8164 |
| 10 | 4 | 340 | 1.3281 | | 26 | 6 | 873 | 5.1152 |
| 11 | 4 | 378 | 1.4766 | | 27 | 6 | 910 | 5.3320 |
| 12 | 4 | 434 | 1.6953 | | 28 | 6 | 948 | 5.5547 |
| 13 | 4 | 490 | 1.9141 | | 29 | 2 | reserved | |
| 14 | 4 | 553 | 2.1602 | | 30 | 4 | reserved | |
| 15 | 4 | 616 | 2.4063 | | 31 | 6 | reserved | |

### 6.2 Tabela MCS 2 — Tab. 5.1.3.1-2 (256QAM), índices válidos 0..27

| MCS | Qm | R×1024 | Efic. | | MCS | Qm | R×1024 | Efic. |
|---|---|---|---|---|---|---|---|---|
| 0 | 2 | 120 | 0.2344 | | 16 | 6 | 719 | 4.2129 |
| 1 | 2 | 193 | 0.3770 | | 17 | 6 | 772 | 4.5234 |
| 2 | 2 | 308 | 0.6016 | | 18 | 6 | 822 | 4.8164 |
| 3 | 2 | 449 | 0.8770 | | 19 | 6 | 873 | 5.1152 |
| 4 | 2 | 602 | 1.1758 | | 20 | 8 | 682.5 | 5.3320 |
| 5 | 4 | 378 | 1.4766 | | 21 | 8 | 711 | 5.5547 |
| 6 | 4 | 434 | 1.6953 | | 22 | 8 | 754 | 5.8906 |
| 7 | 4 | 490 | 1.9141 | | 23 | 8 | 797 | 6.2266 |
| 8 | 4 | 553 | 2.1602 | | 24 | 8 | 841 | 6.5703 |
| 9 | 4 | 616 | 2.4063 | | 25 | 8 | 885 | 6.9141 |
| 10 | 4 | 658 | 2.5703 | | 26 | 8 | 916.5 | 7.1602 |
| 11 | 6 | 466 | 2.7305 | | 27 | 8 | 948 | 7.4063 |
| 12 | 6 | 517 | 3.0293 | | 28 | 2 | reserved | |
| 13 | 6 | 567 | 3.3223 | | 29 | 4 | reserved | |
| 14 | 6 | 616 | 3.6094 | | 30 | 6 | reserved | |
| 15 | 6 | 666 | 3.9023 | | 31 | 8 | reserved | |

Observe que R×1024 não é inteiro (682,5 e 916,5) — armazenar como float.

### 6.3 Tabela MCS 3 — Tab. 5.1.3.1-3 (baixa eficiência), índices válidos 0..28

| MCS | Qm | R×1024 | Efic. | | MCS | Qm | R×1024 | Efic. |
|---|---|---|---|---|---|---|---|---|
| 0 | 2 | 30 | 0.0586 | | 16 | 4 | 378 | 1.4766 |
| 1 | 2 | 40 | 0.0781 | | 17 | 4 | 434 | 1.6953 |
| 2 | 2 | 50 | 0.0977 | | 18 | 4 | 490 | 1.9141 |
| 3 | 2 | 64 | 0.1250 | | 19 | 4 | 553 | 2.1602 |
| 4 | 2 | 78 | 0.1523 | | 20 | 4 | 616 | 2.4063 |
| 5 | 2 | 99 | 0.1934 | | 21 | 6 | 438 | 2.5664 |
| 6 | 2 | 120 | 0.2344 | | 22 | 6 | 466 | 2.7305 |
| 7 | 2 | 157 | 0.3066 | | 23 | 6 | 517 | 3.0293 |
| 8 | 2 | 193 | 0.3770 | | 24 | 6 | 567 | 3.3223 |
| 9 | 2 | 251 | 0.4902 | | 25 | 6 | 616 | 3.6094 |
| 10 | 2 | 308 | 0.6016 | | 26 | 6 | 666 | 3.9023 |
| 11 | 2 | 379 | 0.7402 | | 27 | 6 | 719 | 4.2129 |
| 12 | 2 | 449 | 0.8770 | | 28 | 6 | 772 | 4.5234 |
| 13 | 2 | 526 | 1.0273 | | 29 | 2 | reserved | |
| 14 | 2 | 602 | 1.1758 | | 30 | 4 | reserved | |
| 15 | 4 | 340 | 1.3281 | | 31 | 6 | reserved | |

Pareamento CQI↔MCS padrão: tabela k de CQI ↔ tabela k de MCS (k=1,2,3). Validar no `config`.
Tabelas de MCS para PUSCH com transform precoding (Tab. 6.1.4.1-1/2) e a Tab. 4 de MCS (1024QAM) estão
fora do escopo da v1.

### 6.4 Testes das tabelas
- Para toda linha válida: `abs(Qm*R/1024 - efic) < 5e-4`.
- Eficiência não decrescente nos MCS válidos de cada tabela (há quase empate
  na Tab. 1: MCS 9 = 1.3262 < MCS 10 = 1.3281; MCS 16 = 2.5703 > MCS 17 = 2.5664 — **a
  eficiência NÃO é monotônica na Tab. 1 entre 16 e 17**; o teste verifica monotonicidade
  apenas com tolerância −0,005 e documenta esta exceção).
- CQI: eficiência estritamente crescente em 1..15 nas três tabelas.

## 7. Determinação do TBS (TS 38.214 §5.1.3.2)

Entradas: `n_symb_sh` (N_symb^sh, nº de símbolos alocados ao PDSCH no slot), `n_dmrs_prb`
(N_DMRS^PRB), `n_oh_prb` (N_oh^PRB), `n_prb`, MCS (→ Qm, R), `ν` (camadas).

### 7.1 REs por PRB
Passo 1 (§5.1.3.2):

    N'_RE = N_sc^RB · N_symb^sh − N_DMRS^PRB − N_oh^PRB,   N_sc^RB = 12
    N_RE  = min(156, N'_RE) · n_PRB

- N_DMRS^PRB: REs de DMRS por PRB na duração alocada, **incluindo** a sobrecarga dos grupos CDM
  sem dados (indicados pela DCI).
- N_oh^PRB: parâmetro `xOverhead` de `PDSCH-ServingCellConfig` ∈ {0, 6, 12, 18}; 0 se não
  configurado (padrão).

### 7.2 Símbolos de dados e DMRS (valores padrão do simulador)

O simulador NÃO modela PDCCH/SSB/CSI-RS RE a RE; a sobrecarga é representada por estes parâmetros
de cenário (todos por slot):

| Parâmetro | Valor padrão | Faixa | Unidade | Fonte/justificativa |
|---|---|---|---|---|
| `pdcch_symbols` | 2 | 0..3 | símbolos | CORESET de 1–3 símbolos (TS 38.211 §7.3.2.2) |
| `n_symb_sh` | 14 − `pdcch_symbols` = 12 | 1..14 | símbolos | PDSCH mapping type A (TS 38.214 §5.1.2.1) |
| `dmrs_type` | 1 | 1, 2 | – | TS 38.211 §7.4.1.1 |
| `dmrs_symbols` | 1 | 1..4 | símbolos (front-loaded + additional) | `dmrs-AdditionalPosition` pos0..pos3 |
| `dmrs_cdm_groups_no_data` | 2 | 1..2 (tipo 1), 1..3 (tipo 2) | – | TS 38.214 §5.1.6.2 |
| `x_overhead` | 0 | 0, 6, 12, 18 | RE/PRB | TS 38.331 `xOverhead` |

REs DMRS por PRB por símbolo DMRS (incluindo grupos CDM sem dados):
- Tipo 1: 6 REs por grupo CDM por símbolo → `6 · n_cdm_no_data` (1 grupo = 6, 2 grupos = 12).
- Tipo 2: 4 REs por grupo CDM por símbolo → `4 · n_cdm_no_data` (1 = 4, 2 = 8, 3 = 12).

    N_DMRS^PRB = dmrs_symbols · (6 | 4) · dmrs_cdm_groups_no_data

Valores padrão → N_DMRS^PRB = 1·6·2 = 12; N'_RE = 12·12 − 12 − 0 = 132.
Configuração "máxima" alternativa usual (14 símbolos, sem PDCCH) → 168 − 12 = 156.

Observação: a sobrecarga do PDCCH entra por meio de `n_symb_sh`; a de CSI-RS/TRS/SSB pode ser
aproximada por `x_overhead`. Documentar no card que a sobrecarga é média, e não exata por RE.

### 7.3 N_info
Passo 2:

    N_info = N_RE · R · Q_m · ν

com R = (R×1024)/1024 da tabela MCS. Se N_info ≤ 3824 → passo 3; caso contrário → passo 4.

### 7.4 Passo 3 (N_info ≤ 3824)

    n = max(3, ⌊log2(N_info)⌋ − 6)
    N'_info = max(24, 2^n · ⌊N_info / 2^n⌋)
    TBS = menor valor da Tab. 5.1.3.2-1 que seja ≥ N'_info

Tab. 5.1.3.2-1 (93 entradas, índice 1..93):

    24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160, 168, 176,
    184, 192, 208, 224, 240, 256, 272, 288, 304, 320, 336, 352, 368, 384, 408, 432, 456, 480,
    504, 528, 552, 576, 608, 640, 672, 704, 736, 768, 808, 848, 888, 928, 984, 1032, 1064,
    1128, 1160, 1192, 1224, 1256, 1288, 1320, 1352, 1416, 1480, 1544, 1608, 1672, 1736, 1800,
    1864, 1928, 2024, 2088, 2152, 2216, 2280, 2408, 2472, 2536, 2600, 2664, 2728, 2792, 2856,
    2976, 3104, 3240, 3368, 3496, 3624, 3752, 3824

(conferida com uma reprodução pública da tabela).

### 7.5 Passo 4 (N_info > 3824)

    n = ⌊log2(N_info − 24)⌋ − 5
    N'_info = max(3840, 2^n · round((N_info − 24) / 2^n))        # round = floor(x+0.5)
    se R ≤ 1/4:
        C = ⌈(N'_info + 24) / 3816⌉
        TBS = 8·C·⌈(N'_info + 24) / (8·C)⌉ − 24
    senão se N'_info > 8424:
        C = ⌈(N'_info + 24) / 8424⌉
        TBS = 8·C·⌈(N'_info + 24) / (8·C)⌉ − 24
    senão:
        TBS = 8·⌈(N'_info + 24) / 8⌉ − 24

Caso N_RE·R·Qm·ν = 0 (n_PRB = 0): TBS = 0 (retorno imediato, sem aplicar log2).

### 7.6 CRC, base graph e segmentação (TS 38.212)

- CRC do TB (TS 38.212 §7.2.1): L = 24 bits (CRC24A) se A > 3824, caso contrário, L = 16 (CRC16), em que A = TBS.
- Seleção do base graph do LDPC (TS 38.212 §7.2.2), R = taxa do MCS:
  - **BG2** se A ≤ 292, ou (A ≤ 3824 e R ≤ 0,67), ou R ≤ 0,25;
  - **BG1** caso contrário.
- Segmentação (TS 38.212 §5.2.2), B = A + L:
  - K_cb = 8448 (BG1) ou 3840 (BG2).
  - Se B ≤ K_cb: C = 1, B' = B; caso contrário, C = ⌈B / (K_cb − 24)⌉, B' = B + 24·C (CRC24B por CB).
  - K' = B'/C. (O cálculo de K_b, Z_c e K com bits de preenchimento (filler bits) é necessário apenas para o gerador
    de curvas de BLER — ver `link_abstraction.md` §6; o Sionna faz isso internamente.)
- Por construção do passo 4, o C obtido aqui coincide com o C do cálculo de TBS (teste).
- Número de bits codificados disponíveis (para taxa efetiva e IR-HARQ):
  `G = N_RE · Q_m · ν` e taxa efetiva `R_eff = (TBS + L + 24·(C>1)·C) / G`.

### 7.7 Algoritmo vetorizado (referência para implementação)

```
nre_prb = min(156, 12*n_symb_sh - n_dmrs_prb - n_oh_prb)      # escalar por cenário
n_re    = nre_prb * n_prb                                     # [..]
n_info  = n_re * R[mcs] * Qm[mcs] * layers                    # float64 [..]
small   = n_info <= 3824
# ramo pequeno
n_s  = maximum(3, floor(log2(maximum(n_info,1))) - 6)
ni_s = maximum(24, 2**n_s * floor(n_info / 2**n_s))
tbs_s = TBS_TABLE_SMALL[searchsorted(TBS_TABLE_SMALL, ni_s, side="left")]
# ramo grande
n_l  = floor(log2(maximum(n_info-24, 1))) - 5
ni_l = maximum(3840, 2**n_l * floor((n_info-24)/2**n_l + 0.5))
C_low  = ceil((ni_l+24)/3816);  C_high = ceil((ni_l+24)/8424)
tbs_l = where(R<=0.25, 8*C_low*ceil((ni_l+24)/(8*C_low)) - 24,
         where(ni_l>8424, 8*C_high*ceil((ni_l+24)/(8*C_high)) - 24,
                          8*ceil((ni_l+24)/8) - 24))
tbs = where(n_info<=0, 0, where(small, tbs_s, tbs_l)).astype(int64)
```
Cuidado com o ponto flutuante: R×1024 é exato em binário quando inteiro; 682,5 e 916,5 também são
exatos. Usar `float64`.

### 7.8 Casos de teste numéricos (calculados com o algoritmo acima)

Todos com N_oh = 0, salvo indicação em contrário; R = (R×1024)/1024.

| # | N_symb^sh | N_DMRS^PRB | N_oh | n_PRB | Tabela/MCS | Qm | R×1024 | ν | N_RE | N_info | N'_info | TBS | C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 | 14 | 12 | 0 | 1 | T1/0 | 2 | 120 | 1 | 156 | 36.5625 | 32 | **32** | 1 |
| T2 | 14 | 12 | 0 | 10 | T1/0 | 2 | 120 | 1 | 1560 | 365.625 | 360 | **368** | 1 |
| T3 | 14 | 12 | 0 | 24 | T3/0 | 2 | 30 | 1 | 3744 | 219.375 | 216 | **224** | 1 |
| T4 | 14 | 12 | 0 | 52 | T1/13 | 4 | 490 | 1 | 8112 | 15526.875 | 15616 | **15624** | 2 |
| T5 | 12 | 12 | 0 | 50 | T1/15 | 4 | 616 | 1 | 6600 | 15881.25 | 15872 | **15880** | 2 |
| T6 | 14 | 12 | 0 | 273 | T1/0 | 2 | 120 | 1 | 42588 | 9981.5625 | 9984 | **9984** | 3 (ramo R≤1/4) |
| T7 | 14 | 12 | 0 | 106 | T1/28 | 6 | 948 | 2 | 16536 | 183704.625 | 184320 | **184424** | 22 |
| T8 | 14 | 12 | 0 | 273 | T2/27 | 8 | 948 | 4 | 42588 | 1261669.5 | 1277952 | **1277992** | 152 |
| T9 | 14 | 24 | 6 | 100 | R=0.3008 (direto) | 2 | 308.0192 | 1 | 13800 | 8302.08 | 8192 | **8192** | 1 |

Notas: T8 reproduz o TBS máximo amplamente citado para 273 PRB, 256QAM, 4 camadas (1 277 992 bits).
T9 exercita N_oh e o ramo "R>1/4, N'_info ≤ 8424"; chamar `tbs` com R explícito (API interna
`_tbs_from_rate`).

Testes adicionais (propriedades):
- P1: TBS monotônico não decrescente em `n_prb` (MCS e ν fixos) e em ν.
- P2: TBS % 8 == 0 para todos os casos.
- P3: para N_info > 3824 o TBS + 24 é divisível por 8·C.
- P4: `ldpc_base_graph(292, 0.9) == 2`; `(293, 0.9) == 1`; `(3824, 0.67) == 2`; `(3825, 0.5) == 1`;
  `(10000, 0.25) == 2`; `(10000, 0.26) == 1`.
- P5: `code_block_segmentation(B=8448, bg=1)` → C=1; `B=8449` → C=2; `B=3841, bg=2` → C=2.

## 8. Bits por RB (atalho para escalonadores)

`bits_per_rb_table(table, ...)[m, ν-1] = N'_RE·Qm(m)·R(m)·ν` (float, **sem** quantização de TBS).
Uso: métricas instantâneas `r_{u,b}` dos escalonadores (taxa "alcançável" por RB) e estimativa
rápida em ações de RL. A vazão contabilizada nas métricas SEMPRE usa `tbs()` sobre o conjunto
alocado (o TBS é por UE, não por RB).

Taxa por RB [bit/s] = `bits_per_rb / slot_duration_s`.

Teste: valores padrão (N'_RE=132), Tab.1 MCS 28, ν=1 → 132·6·948/1024 = 733.21875 bits/RB/slot.

## 9. Parâmetros de cenário (pydantic, seção `phy:`)

| Campo | Tipo | Valor padrão | Faixa | Unidade |
|---|---|---|---|---|
| `mu` | int | 1 | 0..6 | – |
| `bandwidth_mhz` | float | 20 | conforme Tab. §4 | MHz |
| `fr` | str | "FR1" | FR1/FR2 | – |
| `n_rb_override` | int\|None | None | 1..275 | RB |
| `rbg_size` | int | 1 | 1..16 | PRB |
| `cqi_table` | int | 1 | 1..3 | – |
| `mcs_table` | int | 1 | 1..3 | – |
| `pdcch_symbols` | int | 2 | 0..3 | símbolos |
| `dmrs_type`, `dmrs_symbols`, `dmrs_cdm_groups_no_data`, `x_overhead` | ver §7.2 | | | |
| `max_layers` | int | 1 | 1..8 | – |

## 10. Referências
- 3GPP TS 38.211, "NR; Physical channels and modulation", §4.2, §4.3, §4.4, §7.3.2, §7.4.1.1 (Rel-17/18).
- 3GPP TS 38.212, "NR; Multiplexing and channel coding", §5.2.2, §7.2.1, §7.2.2.
- 3GPP TS 38.214, "NR; Physical layer procedures for data", §5.1.2.2.1, §5.1.3.1 (Tab. 5.1.3.1-1/2/3),
  §5.1.3.2 (Tab. 5.1.3.2-1), §5.1.6.2, §5.2.2.1 (Tab. 5.2.2.1-2/3/4).
- 3GPP TS 38.101-1, "NR; UE radio transmission and reception; Part 1: Range 1 Standalone", Tab. 5.3.2-1.
- 3GPP TS 38.101-2, "... Part 2: Range 2 Standalone", Tab. 5.3.2-1.
- 3GPP TS 38.331, "NR; RRC protocol specification", IE `PDSCH-ServingCellConfig` (`xOverhead`).
