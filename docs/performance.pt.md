# Velocidade para treinamento de DRL

O treinamento de DRL exige milhões de slots; por isso, a velocidade do simulador determina quais cenários são viáveis. Esta
página trata de dois tipos de ganho:

* os **exatos**, sempre ativos, com resultados idênticos bit a bit;
* os **opcionais**, que trocam precisão por velocidade. Eles vêm desativados por padrão, e o erro deles é
  medido abaixo.

O modelo geral de custo e os ajustes de tamanho (banda, layout, gravação, MIMO) estão em
[Guia: dicas de desempenho](howto/performance.pt.md). Os scripts de medição estão em `benchmarks/perf/` (veja o
`README.md` de lá).

## 1. O que continua exato

A configuração padrão de todo cenário dá os mesmos resultados, bit a bit, que antes das otimizações. Duas
verificações garantem isso:

* os testes de KPIs de referência (golden) (`tests/test_golden_kpis.py`), no nível exato;
* `benchmarks/perf/check_bitexact.py`. Ele calcula o hash (SHA-256) de todo array de todo relatório de slot e
  do resumo, para 9 cenários do catálogo (`minimal`, `drl_small`, `3gpp_uma`, `3gpp_uma_mimo`,
  `3gpp_uma_cdl`, `3gpp_uma_ca`, `slicing_embb_urllc`, `3gpp_umi_fr2` e `3gpp_uma_mobility` em 400 slots,
  para mobilidade e handover), mais o caminho de passo de RL do `drl_small` e do `drl_slicing`
  (observações e recompensas). Ele compara os hashes com `bitexact_reference.json`, gravado a partir do
  código anterior ao trabalho.

```bash
python benchmarks/perf/check_bitexact.py --check     # código de saída 1 em qualquer divergência
```

Resultados de ponto flutuante só são reprodutíveis bit a bit na mesma plataforma (CPU, BLAS, versão do
NumPy). Em outra máquina, grave primeiro a sua própria referência com `--save`.

Os ganhos exatos são internos e não precisam de configuração. O caminho esparso de potência recebida monta
o termo de interferência em um só buffer. Ele reutiliza esse termo enquanto a saída do desvanecimento não
muda, e dispensa uma operação de reunião (gather) `[K, B]` quando toda célula transmite em todo RB (buffer cheio). As consultas de
informação mútua e de curvas de BLER evitam passadas redundantes sobre os dados. Ganho medido:
1,00–1,09× conforme o cenário (tabela em `benchmarks/perf/README.md`).

## 2. Opcional: desvanecimento em bloco (`update_period_slots`)

```yaml
channel:
  fading:
    name: tdl            # também cdl e stochastic_38901
    params:
      update_period_slots: 4
```

Por padrão o canal de pequena escala é avaliado em todo slot. Com `update_period_slots: N` ele é avaliado a
cada N slots e mantido entre as atualizações, como desvanecimento em bloco com bloco de N slots. A
retenção termina imediatamente quando a larga escala muda (`links.version`: um novo sorteio de posições (drop), atualizações de larga
escala por mobilidade) ou uma célula servidora muda (handover): os enlaces detalhados são então
selecionados novamente, e o novo enlace servidor é sempre detalhado. A larga escala em si (perda de percurso,
sombreamento, SINR de banda larga, decisões de handover) não é aproximada.

O erro fica pequeno enquanto N slots forem bem mais curtos que o tempo de coerência do canal,
T_c ≈ 0,423 / f_D. A 3 km/h e 3,5 GHz, f_D ≈ 9,7 Hz e T_c ≈ 43 ms, ou seja, 87 slots em μ = 1. O último
slot de um bloco usa um canal com (N − 1) slots de idade. A correlação dele com o canal verdadeiro é
J0(2π f_D (N − 1) T_slot):

| velocidade (3,5 GHz, μ = 1) | N = 2 | N = 4 | N = 8 |
|---|---:|---:|---:|
| 3 km/h | 0,9998 | 0,998 | 0,989 |
| 30 km/h | 0,977 | 0,80 | 0,14 |
| 60 km/h | 0,91 | 0,32 | −0,36 |

A opção é adequada aos cenários estáticos e de pedestres (os UMa/UMi do catálogo usam velocidade virtual de
3 km/h). Para velocidades veiculares, mantenha N em 1 ou 2.

Com TDL e MIMO, o caminho alternativo (fallback) MIMO monta as matrizes a partir de `fading.channel()`, então os ganhos SISO e a
seleção de enlaces também ficam retidos; só a assinatura espacial continua evoluindo em todo slot, e o
fallback não fica mais rápido. CDL e `stochastic_38901` também retêm a saída de `matrix()`. Para reduzir o custo do
próprio MIMO, use `phy.mimo.update_slots` ([Guia: dicas de desempenho](howto/performance.pt.md) §2).

## 3. Velocidade e erro medidos (`3gpp_uma`, 1000 slots)

`python benchmarks/perf/approx_error.py 3gpp_uma --slots 1000` compara cada variante com a execução exata
padrão (mesma semente); ele também imprime um ganho de velocidade (melhor de `--repeat 3` blocos de
`--time-slots 40` slots, tempo de CPU, sequencial). Os ganhos das tabelas abaixo vêm, em vez disso, das
execuções pareadas do `ab_compare.py` (§ máquina e método em `benchmarks/perf/README.md`), que também dão a
coluna do passo de RL (`--rl`). Duas linhas de
"piso de ruído" mostram quanto os KPIs se movem sem aproximação nenhuma: o mesmo sorteio de posições (drop) com outra
realização de pequena escala, e outro sorteio (semente 2). Uma aproximação cujo erro fica dentro desse piso de ruído não
custa nada mensurável nesta duração de execução.

| variante (sobrescritas de `channel.fading.params`) | ganho sim (pareado) | ganho passo RL | vazão média UE | vazão p5 UE | SINR efetiva média | BLER |
|---|---:|---:|---:|---:|---:|---:|
| `update_period_slots: 2` | 1,20× | — | +0,03 % | −1,0 % | +0,008 dB | −0,0001 |
| `update_period_slots: 4` | 1,36× | 1,37× | +0,00 % | −0,8 % | −0,004 dB | +0,0003 |
| `update_period_slots: 8` | 1,63× | — | −0,31 % | −2,6 % | −0,028 dB | +0,0007 |
| `top_k_cells: 4` | 1,22× | 1,21× | +0,04 % | +0,9 % | −0,011 dB | −0,0000 |
| `n_sinusoids: 8` | 1,04× | — | +0,16 % | +4,7 % | +0,053 dB | +0,0005 |
| `update_period_slots: 4` + `top_k_cells: 4` | **1,61×** | **1,55×** | −0,03 % | −0,6 % | −0,010 dB | +0,0002 |
| *piso de ruído: mesmo sorteio (drop), outra realização do desvanecimento* | — | — | +0,75 % | +4,3 % | +0,087 dB | −0,0004 |
| *piso de ruído: outro sorteio (drop) (semente 2)* | — | — | −4,1 % | +11,3 % | −0,368 dB | +0,0022 |

A SINR de banda larga não muda em nenhuma variante (+0,000 dB), porque a larga escala não é tocada. Os ganhos vêm
de execuções pareadas (dois simuladores ao mesmo tempo, que dividem a banda de memória). Um simulador
isolado mediu cerca de 1,7× para hold 4 e 1,85–2× para hold 4 + top-k 4, porque os kernels do TDL são
limitados por memória.

* **hold 4** dá a maior parte do ganho. Os erros de vazão e de SINR ficam bem abaixo do ruído de realização.
* **`top_k_cells: 4`** (em vez de 8) corta pela metade o número de enlaces detalhados. Os enlaces além das 4
  células mais fortes mantêm o ganho de larga escala, o que é suficientemente preciso para interferentes fracos.
* **`n_sinusoids: 8`** (em vez de 16) economiza menos e muda o espectro Doppler. Não é recomendado.

Para DRL no `drl_small` (21 células, 84 UEs, já com `top_k_cells: 4`):

| variante | ganho sim | ganho passo RL | vazão média UE | SINR efetiva média | BLER |
|---|---:|---:|---:|---:|---:|
| `update_period_slots: 4` | 1,10× | 1,06× | −0,44 % | −0,054 dB | +0,0010 |
| *piso de ruído: outra realização do desvanecimento* | — | — | −0,50 % | +0,063 dB | −0,0005 |

No `drl_small` o desvanecimento é uma parte pequena do slot (84 UEs, 4 enlaces detalhados cada), então a
retenção ganha pouco ali. O 5º percentil da vazão do tráfego FTP3 em rajadas é instável demais em 1000
slots para comparar (só o piso de ruído já o move em 50 %).

## 4. Receita para DDPG no UMa 3GPP completo

1. Desenvolva e ajuste no `drl_small`, depois passe para o `3gpp_uma`.
2. No `3gpp_uma`, use `channel.fading.params.update_period_slots: 4` e `top_k_cells: 4`. O ambiente de RL
   aceita isso como sobrescritas do cenário: `VektorRanEnv("3gpp_uma", ...)` com
   `reset(options={"scenario_overrides": {...}})`, ou um pequeno arquivo de cenário com
   `extends: 3gpp_uma`.
3. Execute vários ambientes em paralelo. Um simulador usa um núcleo, então
   `make_env("3gpp_uma", n_envs=4, vectorization="async")` multiplica as transições por segundo até acabarem
   os núcleos. Meça a sua máquina com `python benchmarks/perf/parallel_envs.py 3gpp_uma`. Defina
   `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` para os workers.
4. Avalie a política final na configuração exata (sem hold, `top_k_cells: 8`).

Medido no mesmo notebook de 4 núcleos carregado (`parallel_envs.py`, `AsyncVectorEnv`, BLAS com uma
thread por processo):

| `3gpp_uma` | 1 amb. | 2 amb. | 4 amb. |
|---|---:|---:|---:|
| configuração padrão exata, transições/s | 33 | — | 66 |
| hold 4 + `top_k_cells: 4`, transições/s | 53 | 93 | 137 |

A 137 transições/s, um milhão de transições de DDPG no UMa completo de 57 células leva cerca de 2 h, contra
cerca de 4,2 h na configuração exata com 4 ambientes. Sem a retenção e sem ambientes paralelos levaria cerca
de 8,4 h (33 transições/s). Um desktop com mais núcleos e canais de memória escala mais.

## 5. Para onde vai o tempo

Depois destas mudanças, cerca de um terço de um slot do `3gpp_uma` é a atualização de soma de senoides do
TDL. Ela é a rotação de fasores `Z ← Z·R` em um array complex64 `[K, L, 2, N]` (K = 4560 enlaces detalhados,
L = 23 ou 13 taps, N = 16) e a sua soma sobre N. A resposta em frequência `[K, L] × [L, B]` soma cerca de
7 %. O resto se espalha por muitos kernels vetorizados pequenos: CSI (MIESM sobre `[U', B]`), adaptação de
enlace (curvas de BLER sobre `[U, 28]`), os termos de potência recebida e SINR (`[K, B]` e
`[U, C] × [C, B]`), MAC e HARQ. Cada um leva poucos por cento. `benchmarks/perf/README.md` lista os kernels
com os formatos dos arrays.
