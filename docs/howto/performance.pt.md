# Guia: dicas de desempenho

Para o treinamento de DRL (desvanecimento em bloco, `top_k_cells`, N ambientes paralelos e o erro medido), veja
[Velocidade para treinamento de DRL](../performance.pt.md).

O VektorRAN é vetorizado. Um slot custa um número fixo de operações NumPy sobre arrays de
tamanho aproximado C × U, U × B ou (enlaces detalhados) × B. Assim, a maior parte do tempo é
gasta em poucas operações grandes sobre arrays, e os ajustes abaixo mudam o tamanho desses
arrays. Meça com:

```bash
python scripts/bench.py <scenario> --slots 200 [--scheduler NAME] [--record]
python -m cProfile -o prof.out scripts/bench.py 3gpp_uma --slots 100    # depois: snakeviz prof.out
```

Efeito medido dos principais ajustes (mesma máquina das [avaliações comparativas (benchmarks)](../benchmarks.pt.md),
em slots/s; quanto maior, melhor):

Medido em um único processo depois das medições do catálogo, com outros processos carregando
a máquina; por isso, os valores absolutos são menores que os da tabela de
[avaliações comparativas (benchmarks)](../benchmarks.pt.md). Compare apenas as linhas de um mesmo bloco (mesma execução,
mesma carga). O ruído de medição é de cerca de ±15 %.

| cenário | variante | slots/s | vs. padrão |
|---|---|---|---|
| `3gpp_uma` | TDL, `top_k_cells: 1` | 27.2 | 1.8× |
| `3gpp_uma` | TDL, `top_k_cells: 3` | 25.8 | 1.7× |
| `3gpp_uma` | **TDL, `top_k_cells: 8` (padrão)** | 15.4 | 1 |
| `3gpp_uma` | TDL, todos os enlaces detalhados (`top_k_cells: null`, 57 por UE) | 4.1 | 0.27× |
| `3gpp_uma` | `channel.fading: flat` (sem desvanecimento de pequena escala) | 24.0 | 1.6× |
| `3gpp_uma` | 100 MHz (273 PRB) | 2.7 | 0.18× |
| `3gpp_uma` | `results.record: true` (todo slot) | 10.1 | 0.66× |
| `3gpp_uma_mimo` | `top_k_cells: 1` | 8.9 | 1.2× |
| `3gpp_uma_mimo` | **`top_k_cells: 3` (padrão)** | 7.2 | 1 |
| `3gpp_uma_mimo` | `top_k_cells: 8` | 4.8 | 0.67× |
| `3gpp_uma_mimo` | `phy.max_layers: 1` | 8.6 | 1.2× |
| `3gpp_uma_mimo` | `mac.scheduler: mu_sus` | 5.9 | 0.82× |
| `minimal_dense` | round_robin | 224 | — |
| `minimal_dense` | max_ci | 242 | — |
| `minimal_dense` | score | 230 | — |
| `minimal_dense` | fls | 198 | — |
| `minimal_dense` | exp_rule | 187 | — |
| `minimal_dense` | mlwdf | 179 | — |

Nos cenários 3GPP completos, o escalonador é uma parte pequena do slot. O bloco
`minimal_dense` (sem desvanecimento, PHY de Shannon) mostra o custo relativo das próprias regras
de escalonamento.

## 1. Desvanecimento rápido: enlaces detalhados (`top_k_cells`) e saída esparsa

O desvanecimento costuma ser o maior custo. Os modelos TDL / CDL / estocástico calculam o canal
seletivo em frequência detalhado só para as `top_k_cells` células mais fortes de cada UE. Isso
sempre inclui a célula servidora. Os demais enlaces mantêm seu ganho de larga escala (ganho de
desvanecimento 1), o que é suficientemente preciso para interferentes fracos. Quando existem K < C·U enlaces
detalhados, a saída é **esparsa**: um array `[K, B]` mais os índices dos enlaces, em vez de um
`[C, U, B]` denso (`channel.fading.params.output: auto | dense | sparse`).

* `top_k_cells: 8` (no `3gpp_uma`) captura quase toda a potência de interferência na borda da
  célula.
* `top_k_cells: 3` (no `3gpp_uma_mimo`) deixa o caminho MIMO cerca de 1,5× mais rápido que com
  8 (tabela acima). O arquivo do cenário relata uma variação de −0,15 dB na SINR efetiva ao
  longo de 200 slots.
* `channel.fading: flat` remove completamente o desvanecimento de pequena escala. Use-o em
  estudos de larga escala e de calibração, nunca para avaliar ganhos de escalonamento, porque a
  diversidade multiusuário vem do desvanecimento.

## 2. SISO vs MIMO

O caminho MIMO (`phy.max_layers > 1` ou `carrier.n_tx/n_rx > 1`) monta matrizes de canal
`[R, T]` por enlace detalhado e grupo de RBs. Também avalia a SINR MMSE por camada e a busca de
RI/PMI. Custa cerca de 1,3–2× o SISO em 4T2R e cresce com o número de portas.

| ajuste | mais barato | mais fiel |
|---|---|---|
| `phy.max_layers` | 1 (só conformação de feixe) | 2–4 |
| `phy.mimo.matrix_top_k` | 1–2 (demais espacialmente brancos) | `None` (todos os enlaces detalhados) |
| `phy.mimo.coherence_rb` | maior (menos assinaturas independentes) | 1 |
| `phy.mimo.update_slots` | maior | 1 |
| `channel.fading` | `tdl` + aproximação de Kronecker | `stochastic_38901` (raios nativos, ~1,5× mais lento) |
| `carrier.n_tx` | 4 | 32 (~4× mais lento) |

Use SISO na maioria dos estudos de escalonamento. Passe para MIMO quando o escalonador decidir
camadas ou coescalonamento (MU-MIMO), ou quando a eficiência espectral absoluta for relevante.

## 3. Tamanho do sistema

* **Largura de banda**: o custo é aproximadamente linear no número de PRBs (51 PRB em 20 MHz,
  273 em 100 MHz, cerca de 5–6× mais lento). Comparações de escalonadores raramente precisam de
  100 MHz.
* **Layout**: `deployment.params.n_rings: 1` (7 sítios, 21 células) em vez de 2 (19 sítios,
  57 células) dá cerca de 3× menos células e UEs. O wrap-around mantém a estatística de
  interferência de uma rede infinita.
* **UEs por célula**: linear em U.
* **Larga escala**: os parâmetros de larga escala só são recalculados para UEs que se moveram
  mais que `simulation.ls_update_distance_m`. Cenários estáticos pagam isso uma vez, no `init`.

## 4. Gravação e métricas

* `results.record: false` desativa a gravação xarray por slot. `vektor run` sem `--out` e
  `vektor compare` já fazem isso. Quando precisar de séries temporais, grave um slot a cada N
  (`results.every: 10`) e só os campos necessários (`results.ue_fields`).
* Cada item de `metrics:` é um observador chamado a cada slot. Mantenha só os que você usa.

## 5. Escalonadores

Subclasses de `MetricScheduler` (PF, M-LWDF, ...) custam uma métrica `[U, B]` mais um argmax
por célula. Isso é desprezível perto do canal nos cenários 3GPP. Para manter barata uma
métrica própria:

* calcule fatores por UE em `[U]` e faça broadcast (`m * w[:, None]`). Não faça laços sobre UEs
  ou células em Python;
* evite `np.exp` / `np.log` sobre `[U, B]` quando um fator `[U]` dá a mesma ordenação;
* o `optim_milp_slot` resolve um MILP por slot. É uma referência, não um escalonador de
  produção.

## 6. Muitas execuções

Execuções isoladas usam uma só thread. Para estudos, execute sementes e variantes em processos
paralelos:

```bash
vektor compare --scenario 3gpp_uma --schedulers pf,rr,mlwdf --seeds 8 --workers 8
vektor sweep --scenario 3gpp_uma --grid deployment.params.ue_per_cell=5,10,20 --seeds 4 --workers 8
```

Se o NumPy usa um BLAS multithread (caminho MIMO), limite-o a uma thread por processo quando
executar muitos workers. Caso contrário, as threads disputam os núcleos:
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 vektor compare ... --workers 8`.
