# Medições de desempenho (benchmarks)

Velocidade de simulação dos cenários do catálogo, medida com `scripts/bench.py`. Cada número é
o tempo por slot do laço completo: mobilidade, larga escala quando necessário, desvanecimento,
tráfego, CSI, escalonamento, SINR, abstração de enlace, HARQ e métricas. A gravação por slot
está desligada (`results.record: false`), e há 20 slots de aquecimento.

```bash
python scripts/bench.py minimal_dense --slots 2000
python scripts/bench.py 3gpp_uma --slots 200
python scripts/bench.py 3gpp_uma --slots 200 --scheduler mlwdf --record
```

## Cenários do catálogo

Máquina: notebook com CPU Intel de 11ª geração (Tiger Lake), 8 núcleos lógicos, Windows 11,
Python 3.12, NumPy 2.5, um único processo. VektorRAN 0.1.0.dev0 (commit 9886b89 + árvore de
trabalho, 2026-12-10). Outros processos eram executados na máquina ao mesmo tempo; considere, portanto, uma
incerteza de ±20 % nos números.

| cenário | células | UEs | PRB | escalonador | init [s] | slots/s | ms/slot | tempo simulado por minuto de relógio |
|---|---|---|---|---|---|---|---|---|
| `minimal` | 21 | 105 | 52 | proportional_fair | 1.5 | 478 | 2.1 | 29 s (μ = 0) |
| `minimal_dense` | 21 | 210 | 50 | proportional_fair | 1.6 | 529 | 1.9 | 32 s (μ = 0) |
| `drl_small` | 21 | 84 | 24 | score | 2.4 | 68 | 14.6 | 2.0 s |
| `3gpp_uma` | 57 | 570 | 51 | proportional_fair | 1.9 | 16 | 64 | 0.47 s |
| `3gpp_umi` | 57 | 570 | 51 | proportional_fair | 2.7 | 16 | 63 | 0.48 s |
| `3gpp_rma` | 57 | 570 | 52 | proportional_fair | 2.1 | 18 | 57 | 1.06 s (μ = 0) |
| `3gpp_inh` | 36 | 360 | 51 | proportional_fair | 3.8 | 25 | 39 | 0.76 s |
| `qos_mix` | 57 | 285 | 51 | mlwdf | 1.6 | 35 | 29 | 1.04 s |
| `3gpp_uma_mobility` | 57 | 570 | 51 | proportional_fair | 2.5 | 16 | 62 | 0.48 s |
| `3gpp_uma_mimo` (4T2R, posto ≤ 2) | 57 | 570 | 51 | proportional_fair | 2.0 | 12 | 84 | 0.36 s |
| `3gpp_uma_cdl` (§7.5 estocástico) | 57 | 570 | 51 | proportional_fair | 2.6 | 17 | 58 | 0.51 s |

A última coluna supõe μ = 1 (slots de 0,5 ms), salvo indicação. O `init` inclui o primeiro
cálculo de larga escala de todos os enlaces e as importações de módulos na primeira execução.

## Custo das opções

Medido em um único processo depois das medições do catálogo, com outros processos carregando
a máquina; por isso, os valores absolutos são menores que os da tabela acima. Compare apenas as
linhas de um mesmo bloco (mesma execução, mesma carga). O ruído de medição é de cerca de ±15 %.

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

## Notas

* As execuções usam NumPy em uma só thread. O paralelismo vem da execução de sementes e variantes
  independentes em processos separados: `vektor run --seeds N --workers J`,
  `vektor compare ... --workers J`, `vektor sweep ... --workers J`. Isso escala quase
  linearmente até o número de núcleos físicos.
* O custo cresce aproximadamente de forma linear com UEs × RBs na parte PHY/MAC, e com
  UEs × `top_k_cells` × RBs no desvanecimento. Veja as [dicas de desempenho](howto/performance.pt.md).
* Para reproduzir na sua máquina, execute os comandos acima. Inclua a saída de
  `python -c "import numpy; numpy.show_config()"` ao relatar números (a biblioteca BLAS
  influi no desempenho do caminho MIMO).
