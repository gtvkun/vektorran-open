# Avaliação comparativa (benchmark) de escalonadores DRL

> Duas versões: **v1** (seções 1–3, discussão, custo, arquivos: inalteradas, reproduzidas por
> `run_all.py`) e **[v2](#benchmark-v2)**: um protocolo de referência (recompensa recalibrada,
> escala de ação menor) só com resultados das referências. **Traga o seu próprio agente**:
> construa-o com [Criar seu escalonador DRL do zero](tutorials/10-drl-from-scratch.pt.md) e
> avalie-o com `vektor rl evaluate <modelo> --bench <nome>`.

Esta página é o resultado de referência para escalonadores com aprendizado por reforço profundo
(DRL) no VektorRAN: quatro cenários de avaliação comparativa com protocolo de avaliação fixo, quatro agentes
(DDPG, TD3, SAC, PPO) e as seis regras clássicas, comparados nas mesmas sementes reservadas com
intervalos de confiança pareados de 95 %. Tudo é reproduzido por um script:

```bash
pip install "vektorran[rl]" matplotlib
python benchmarks/drl/run_all.py            # treinamento + avaliação + relatório (só CPU, ver "Custo")
python benchmarks/drl/run_all.py --quick    # execução rápida usada pelos testes (minutos)
python benchmarks/drl/run_all.py --phase report   # refaz tabelas e figuras a partir de results/
```

Versão curta do resultado: **com o orçamento usado aqui (25 000 slots de treinamento por execução),
nenhum agente de DRL supera o proportional fair (PF) em nenhum dos quatro cenários de avaliação.** Os
melhores checkpoints são no máximo tão bons quanto o PF, e os checkpoints posteriores costumam
ser piores. A [discussão](#discussao) explica por quê, e o que mudar.

## 1. Cenários de benchmark

Os cenários estão na pasta do catálogo `catalog/bench/`. Execute-os pelo nome, por exemplo
`vektor run bench_fullbuffer_7` ou `VektorRanEnv("bench_qos_mixed")`. Cada um tem uma seção
`rl:` com os valores padrão do ambiente e um bloco `rl.benchmark` com o protocolo, lido por
`vektorran.rl.bench.load_benchmark(name)`:

| | `bench_fullbuffer_7` | `bench_qos_mixed` | `bench_mobility` | `bench_multicell` |
|---|---|---|---|---|
| rede | 7 sites × 3 setores (21 células, wrap-around), UMa, 3,5 GHz, 10 MHz / 24 PRB, desvanecimento TDL (2 células mais fortes por UE), CQI a cada 10 slots com 4 slots de atraso, OLLA, HARQ | igual | igual | igual |
| UEs por setor | 6 | 8 | 6 | 6 |
| tráfego | buffer cheio | 25 % VoIP, 50 % vídeo (≈ 2 Mbit/s, GBR 1,5 Mbit/s, PDB 150 ms), 25 % FTP3 (100 kB, 5 arquivos/s) | buffer cheio | buffer cheio |
| mobilidade | estático (3 km/h virtual) | estático | linhas retas a 30 / 60 / 120 km/h, handover A3 | estático |
| agente | célula 0 (demais PF) | célula 0 | célula 0 | células 0, 1, 2 (PettingZoo, política compartilhada, recompensa mista ρ = 0,5) |
| ação | `scores`, `pf_mult`, κ = 2: métrica PF·exp(2·a_u), a = 0 é o PF bit a bit | igual | igual | igual, por célula |
| observação | `ue_features` (14 colunas) + atributos relativos, achatados | todas as 23 colunas, achatadas | como buffer cheio | como buffer cheio, por célula |
| recompensa por slot | vazão + 0,6 · Jain(R̄) | vazão + delay_norm + 0,5 · gbr_deficit + drops | como buffer cheio | como buffer cheio (escopo misto) |
| episódio | 100 de aquecimento + 300 slots | 200 de aquecimento + 300 slots | 100 + 300 | 100 + 300 |

Protocolo comum (versão 1): sementes de treinamento 0–899 (em uma ordem aleatória própria de cada
execução), sementes de validação 900–904 (as 3 primeiras são usadas para seleção de checkpoint e
curvas de aprendizado), **sementes de avaliação 1000–1019**. Esses conjuntos são disjuntos. As
referências são `round_robin`, `proportional_fair`, `max_ci`, `mlwdf`, `exp_rule` e `log_rule`.
A métrica principal é o retorno do episódio. `config_hash` (em `BenchSpec`) identifica o cenário
resolvido.

Por que esta recompensa para buffer cheio? Uma recompensa só de vazão é maximizada pelo Max C/I,
então um agente de DRL não tem nada a aprender. Uma utilidade PF com base em potencial faz o ótimo
guloso igual ao PF, então o DRL no máximo o redescobre. *Vazão + 0,6 · Jain* é um compromisso
que nenhuma regra clássica mira por construção. O peso 0,6 deu retornos iguais ao PF e ao Max C/I
em uma versão preliminar do cenário; na final o PF fica à frente (ver a [discussão](#discussao)).
Use `info["reward_vec"]` e `ScalarizeReward` para estudar outros pesos.

### Métricas de episódio

`VektorRanEnv.episode_metrics()` (UEs das células agente, após o aquecimento):

* `return`;
* `cell_tput_mbps`, `tput_mean_mbps`, `tput_p5_mbps` (5º percentil das vazões dos UEs);
* `jain`;
* `pf_utility` (média do log das vazões dos UEs em Mbit/s);
* `bler`;
* `delay_p95_ms`, `delay_mean_ms` (pacotes entregues), `plr` (pacotes descartados / chegados) e
  `pdb_violation_ratio`, para tráfego de pacotes. Essas quatro são NaN para buffer cheio.

## 2. Agentes e treinamento

| agente | ação | hiperparâmetros (`benchmarks/drl/common.py`) |
|---|---|---|
| DDPG | `scores` | MLP 256-256, batch 256, buffer 200k, γ = 0,9, τ = 0,005, ruído gaussiano σ = 0,2, 2 passos de gradiente por slot |
| TD3 | `scores` | como DDPG + atraso de política 2, ruído de alvo 0,2 |
| SAC | `scores` | MLP 256-256, batch 256, γ = 0,9, entropia automática, 2 passos de gradiente por slot |
| PPO | `rule_choice` entre as seis regras (uma regra por slot) | MLP 128-128, n_steps 1024, batch 256, 10 épocas, γ = 0,9, λ = 0,95, entropia 0,01 |

* **Normalização.** O `VecNormalize` normaliza observações e recompensas (estatísticas
  correntes). As estatísticas de observação são congeladas com cada checkpoint
  (`<algo>_best_obs_norm.npz`), e `vektorran.rl.sb3.load_policy` as aplica na avaliação.
* **Inicialização como resíduo do PF.** A última camada do ator começa em zero, então a política
  determinística não treinada produz a = 0, que é exatamente o PF. Toda curva de aprendizado
  começa, portanto, no valor do PF. O PPO começa com preferência pela regra PF.
* **Busca de taxa de aprendizado.** Em `bench_fullbuffer_7`, cada algoritmo é treinado com taxas
  3·10⁻⁴ e 10⁻³. A configuração com o melhor retorno de validação é avaliada
  (`results/selected.json`). Os outros cenários usam os valores padrão: 10⁻³ para DDPG e TD3, 3·10⁻⁴
  para SAC e PPO.
* **Seleção de checkpoint.** Um checkpoint é selecionado pelo retorno de validação, medido a cada
  5000 passos. Se nenhum checkpoint supera a política PF inicial nas sementes de validação, o
  "melhor" checkpoint *é* o PF. Esse é um resultado honesto da seleção de modelo, e as tabelas o
  relatam assim.
* **Treinamento multicelular.** `vektorran.rl.marl.ParallelVecEnv` transforma o ambiente PettingZoo
  em um ambiente vetorizado com um subambiente por célula agente (compartilhamento de parâmetros).
  A avaliação executa a política compartilhada linha a linha no ambiente centralizado
  (`vektorran.rl.bench.shared_policy`).

Orçamento: 25 000 slots por execução de célula única, 15 000 para multicelular (45 000
transições de agente), uma thread de CPU por processo, todas as execuções em paralelo.

## 3. Resultados

Avaliação: 20 sementes reservadas (1000–1019). Todas as políticas são avaliadas nas mesmas
sementes e, portanto, veem os mesmos canais e chegadas de tráfego. Cada célula das tabelas é a média
sobre as sementes. A última coluna é a diferença pareada do retorno para o PF, com intervalo
bootstrap de 95 % (10⁴ reamostragens); fica em **negrito** quando o intervalo exclui 0. Cada
execução treinada aparece duas vezes:

* `DDPG`, `TD3`, ... é o checkpoint selecionado nas sementes de validação;
* `... (final)` é o último checkpoint.

Tabelas completas com intervalos para cada métrica: `benchmarks/drl/reference/*.md` e `*.csv`.
Seleção das execuções: `reference/selected.json`. Das duas taxas de aprendizado, 3·10⁻⁴ foi a
selecionada para os quatro algoritmos; para DDPG, TD3 e SAC isso ocorre porque as duas taxas
empataram no valor do PF (ver abaixo).

### bench_fullbuffer_7

| política | retorno | vazão da célula [Mbit/s] | vazão p5 de UE [Mbit/s] | Jain | Δ retorno vs PF [IC 95 %] |
|---|---|---|---|---|---|
| DDPG | 233.2 | 15.9 | 1.095 | 0.725 | +0.000 [+0.000, +0.000] |
| DDPG (final) | 213.3 | 14.7 | 0.738 | 0.639 | **-19.9 [-26.4, -14.0]** |
| TD3 | 233.2 | 15.9 | 1.095 | 0.725 | +0.000 [+0.000, +0.000] |
| TD3 (final) | 213.6 | 15.3 | 0.720 | 0.615 | **-19.6 [-26.6, -13.6]** |
| SAC | 233.2 | 15.9 | 1.095 | 0.725 | +0.000 [+0.000, +0.000] |
| SAC (final) | 213.0 | 13.8 | 0.901 | 0.672 | **-20.2 [-25.1, -15.9]** |
| PPO-regra | 225.7 | 15.5 | 1.069 | 0.711 | **-7.521 [-11.8, -3.744]** |
| PPO-regra (final) | 227.0 | 17.5 | 0.980 | 0.638 | **-6.231 [-10.5, -2.650]** |
| RR | 202.0 | 12.0 | 0.776 | 0.688 | **-31.2 [-34.6, -27.7]** |
| PF | 233.2 | 15.9 | 1.095 | 0.725 | referência |
| Max C/I | 217.9 | 25.6 | 0.081 | 0.321 | **-15.3 [-26.0, -4.042]** |
| M-LWDF | 233.2 | 15.9 | 1.095 | 0.725 | +0.000 [+0.000, +0.000] |
| regra EXP | 204.0 | 13.2 | 0.900 | 0.686 | **-29.2 [-39.8, -20.3]** |
| regra LOG | 204.0 | 13.2 | 0.900 | 0.686 | **-29.2 [-39.8, -20.3]** |

### bench_qos_mixed

| política | retorno | vazão da célula [Mbit/s] | atraso p95 [ms] | viol. de PDB | Δ retorno vs PF [IC 95 %] |
|---|---|---|---|---|---|
| DDPG | 113.2 | 12.2 | 83.8 | 0.040 | +0.000 [+0.000, +0.000] |
| DDPG (final) | 99.3 | 11.7 | 76.8 | 0.046 | **-13.9 [-19.8, -8.441]** |
| TD3 | 113.2 | 12.2 | 83.8 | 0.040 | +0.000 [+0.000, +0.000] |
| TD3 (final) | 97.1 | 11.1 | 82.1 | 0.047 | **-16.1 [-25.3, -8.399]** |
| SAC | 112.3 | 12.2 | 86.9 | 0.041 | **-0.894 [-1.806, -0.077]** |
| SAC (final) | 94.6 | 11.1 | 86.9 | 0.047 | **-18.6 [-26.5, -11.2]** |
| PPO-regra | 113.1 | 12.3 | 78.1 | 0.040 | -0.032 [-0.390, +0.455] |
| PPO-regra (final) | 113.3 | 12.5 | 77.6 | 0.041 | +0.168 [-1.909, +2.321] |
| RR | 95.0 | 10.3 | 84.0 | 0.048 | **-18.2 [-24.4, -12.5]** |
| PF | 113.2 | 12.2 | 83.8 | 0.040 | referência |
| Max C/I | 98.3 | 13.5 | 59.8 | 0.068 | **-14.8 [-23.9, -6.864]** |
| M-LWDF | 112.0 | 11.1 | 76.4 | 0.027 | -1.163 [-3.936, +1.594] |
| regra EXP | 74.3 | 9.9 | 85.8 | 0.030 | **-38.8 [-51.3, -26.9]** |
| regra LOG | 80.9 | 10.5 | 85.8 | 0.033 | **-32.3 [-42.6, -22.4]** |

As linhas da regra EXP e da regra LOG foram refeitas com as constantes corrigidas
a_u = a_coeff/τ_u e `a_coeff` = 6 da EXP (`docs/standards_check.md` itens 63–64; a primeira
execução do v1 usava a_coeff/(0,99 τ_u) e `a_coeff` = 5: EXP −36,3, LOG −32,4). A conclusão não
muda. Nos três cenários de buffer cheio, as linhas não mudaram (sem atrasos as duas regras se
reduzem à mesma métrica taxa-sobre-média).

### bench_mobility

| política | retorno | vazão da célula [Mbit/s] | vazão p5 de UE [Mbit/s] | Jain | Δ retorno vs PF [IC 95 %] |
|---|---|---|---|---|---|
| SAC | 180.0 | 10.8 | 0.504 | 0.575 | +0.000 [+0.000, +0.000] |
| SAC (final) | 170.3 | 9.694 | 0.411 | 0.557 | **-9.650 [-14.4, -5.078]** |
| RR | 172.8 | 8.922 | 0.490 | 0.612 | **-7.142 [-10.3, -4.063]** |
| PF | 180.0 | 10.8 | 0.504 | 0.575 | referência |
| Max C/I | 181.4 | 19.7 | 0.084 | 0.280 | +1.386 [-10.2, +13.4] |
| M-LWDF | 180.0 | 10.8 | 0.504 | 0.575 | +0.000 [+0.000, +0.000] |
| regra EXP | 176.7 | 10.3 | 0.486 | 0.561 | -3.267 [-9.039, +1.933] |
| regra LOG | 176.7 | 10.3 | 0.486 | 0.561 | -3.267 [-9.039, +1.933] |

### bench_multicell

| política | retorno | vazão da célula [Mbit/s] | vazão p5 de UE [Mbit/s] | Jain | Δ retorno vs PF [IC 95 %] |
|---|---|---|---|---|---|
| SAC | 237.2 | 16.5 | 0.591 | 0.667 | -0.083 [-0.470, +0.278] |
| SAC (final) | 236.2 | 16.3 | 0.574 | 0.667 | **-1.066 [-1.626, -0.535]** |
| RR | 207.0 | 12.6 | 0.387 | 0.624 | **-30.3 [-32.5, -28.0]** |
| PF | 237.3 | 16.4 | 0.594 | 0.671 | referência |
| Max C/I | 225.4 | 26.4 | 0.001 | 0.273 | **-11.9 [-19.0, -4.805]** |
| M-LWDF | 237.3 | 16.4 | 0.594 | 0.671 | +0.000 [+0.000, +0.000] |
| regra EXP | 208.3 | 13.7 | 0.381 | 0.605 | **-29.0 [-34.5, -24.1]** |
| regra LOG | 208.3 | 13.7 | 0.381 | 0.605 | **-29.0 [-34.5, -24.1]** |

![Diferença pareada para o PF](assets/benchmark_drl/fig_primary.png)

![Curvas de aprendizado](assets/benchmark_drl/fig_learning_curves.png)

![Compromisso vazão / borda da célula](assets/benchmark_drl/fig_tradeoff.png)

![Métricas de QoS](assets/benchmark_drl/fig_qos.png)

## Discussão

**O que os números mostram.**

* O PF é a melhor política, ou empata como melhor, nos quatro cenários. Nenhum agente de DRL o
  supera com um intervalo de confiança que exclua 0.
* Para DDPG, TD3 e SAC, nenhum checkpoint superou a política inicial nas sementes de validação.
  Essa política inicial é a = 0, que é o PF. Assim, o checkpoint selecionado é o próprio PF: as
  linhas são idênticas às do PF, com diferença exatamente 0. (O SAC em `bench_qos_mixed` escolheu
  um checkpoint um pouco acima do PF na validação; ele fica em −0,9 nas sementes de avaliação.)
* Os últimos checkpoints são significativamente piores que o PF: −20 no retorno de buffer cheio
  (cerca de −9 %), −14 a −19 em QoS, −10 com mobilidade e −1 com três células.
* Nas curvas de aprendizado, todos os agentes ator-crítico primeiro se *afastam* do PF
  (5000–10 000 passos) e depois sobem de volta em direção a ele. Não o cruzam em 25 000 slots.
* O PPO com `rule_choice` mantém quase sempre o PF. É o agente de DRL mais próximo: em QoS seu
  checkpoint final fica em +0,2 [−1,9, +2,3] com atraso p95 6 ms menor, ambos não significativos.
* Em buffer cheio, trocar de regra a cada slot custa 6–8 pontos. O estado interno da regra (o
  ponteiro do RR, os termos de atraso) não combina bem com trocas frequentes.

**Por quê.** Três razões, em ordem de importância:

1. *Pouca folga.* O peso de Jain 0,6 foi calibrado em uma versão preliminar do cenário (8 UEs por
   célula, desvanecimento rápido para 8 células), em que PF e Max C/I tinham o mesmo retorno. Na
   versão final, o PF supera o Max C/I por 15 pontos, o que coloca o PF perto do ótimo do
   compromisso.
   O PF também é o ótimo míope de um objetivo de utilidade logarítmica, e tanto o termo de vazão
   (imediato) quanto o termo de Jain (uma função suave das médias do PF) recompensam o que o PF
   já faz. Com tráfego de QoS, o PF já é tão bom quanto o M-LWDF neste retorno. O M-LWDF só
   reduz o atraso à custa da vazão.
2. *Atribuição de crédito difícil para a ação `scores` por UE.* A ação tem 12–16 dimensões, a
   recompensa é um escalar por célula por slot e o ruído por slot é alto (desvanecimento, HARQ,
   CQI com 4–14 slots de idade). O crítico precisa de muito mais que 25 000 amostras para estimar
   como o escore de um UE muda o retorno. Até lá, o ator segue um gradiente enviesado para
   longe do ponto a = 0 (PF) de onde partiu, que é a queda inicial das curvas.
3. *Orçamento.* 25 000 slots são 83 episódios de 300 slots. Nesta CPU (e com a máquina
   compartilhada), uma execução de 25 000 passos leva 45–80 min. Escalonadores DRL publicados
   tipicamente usam 10⁵–10⁶ passos, várias sementes de treinamento e treinamento em GPU.

**O que mudaria o quadro** (em aberto, não feito aqui):

* Recalibrar o peso do compromisso no cenário final (ou varrê-lo), para que o ótimo fique
  claramente longe do PF.
* Usar uma **escala de ação menor** (κ = 0,5) ou uma região de confiança em torno do PF, para
  que a exploração não destrua a referência PF.
* Usar um **ator equivariante a permutações** (rede compartilhada por UE sobre os atributos por
  UE, em vez de uma MLP sobre o vetor achatado). Isso reduz o problema de atribuição de crédito
  de 12 dimensões a um UE por vez.
* Usar objetivos em que o PF claramente não é ótimo: prazos com PDBs heterogêneos
  (`delay_violation` + restrições lagrangianas), coordenação de interferência multicelular
  (`neighbor_obs`) ou restrições de justiça de longo prazo.
* Treinar por 10⁵–10⁶ passos com várias sementes de treinamento e relatar a dispersão entre elas.

**Leitura honesta para um artigo.** Esta avaliação comparativa mostra que o ambiente, o protocolo e a
avaliação funcionam de ponta a ponta: a política a = 0 reproduz o PF exatamente, os ICs são
pareados e a seleção de modelo usa sementes reservadas. Mostra também que, com este orçamento,
as receitas padrão de DDPG/TD3/SAC/PPO *não* superam o PF. Qualquer escalonador DRL avaliado
nesses cenários deveria superar a linha do PF com um IC pareado antes de afirmar um ganho.

Outros fatos visíveis nas tabelas:

* Com buffer cheio, o M-LWDF é exatamente o PF (não há atrasos), e as regras EXP e LOG
  coincidem.
* Com mobilidade e CSI envelhecida, o Max C/I empata com o PF no retorno (+1,4 [−10, +13]). Seu
  ganho de vazão compensa sua injustiça.
* No cenário multicelular, o SAC fica dentro de ±1 do PF.

## Custo

Em uma CPU de notebook de 4 núcleos / 8 threads com até 14 processos em paralelo (compartilhada com
outras tarefas), um passo de ambiente de `bench_fullbuffer_7` leva 25–40 ms, uma execução de
25 000 passos leva 45–80 min, e avaliar uma política nas 20 sementes leva 3–8 min. Um
`run_all.py` completo leva cerca de 3–4 h. Cada processo precisa de cerca de 1 GB de RAM: com
`--jobs 14` em uma máquina de 16 GB, o Windows pode falhar com *"paging file is too small"*. Use
`--jobs 6–8` nesse caso. Os scripts podem ser retomados: execuções e avaliações terminadas são
puladas (`--force` as refaz).

## Arquivos

* `src/vektorran/catalog/bench/*.yaml`: os cenários.
* `vektorran.rl.bench`: `load_benchmark`, `BenchSpec.make_env` / `.evaluate`, `shared_policy`.
* `vektorran.rl.marl.ParallelVecEnv`: treinamento multiagente com parâmetros compartilhados no SB3.
* `vektorran.rl.sb3`: `load_policy`, `NormalizedPolicy`.
* `benchmarks/drl/`:
    * `train.py`: uma execução;
    * `evaluate.py`: uma política nas sementes de avaliação;
    * `run_all.py`: tudo;
    * `report.py`: tabelas e figuras;
    * `reference/`: as tabelas desta página (CSV / Markdown) e `selected.json`.
* `results/` (ignorado pelo git): modelos, logs (`progress.csv`, TensorBoard `tb/`), curvas de
  aprendizado (`val_curve.csv`) e avaliações por semente.

## Benchmark v2

O v2 é um **protocolo de referência com resultados das referências: traga o seu próprio
agente.** O VektorRAN não distribui agentes treinados para ele. Você desenvolve seu escalonador
com o kit de ferramentas (`vektor new drl-scheduler`, ver
[Criar seu escalonador DRL do zero](tutorials/10-drl-from-scratch.pt.md)) e o compara com as
referências abaixo nas mesmas sementes de avaliação:

```bash
vektor rl evaluate runs/ddpg_s0/best_model.zip --bench bench_fullbuffer_7_v2 --env-config env.yaml
```

O comando escreve `report.md`, `paired.csv` (diferença para cada referência, IC bootstrap
pareado de 95 %), `summary.csv`, `per_seed.csv` e `paired.png`. As referências são calculadas uma
vez por configuração de benchmark e guardadas em cache. Sua recompensa de treinamento pode diferir da
recompensa do benchmark; a avaliação sempre usa a recompensa do benchmark. Relate a diferença
pareada para o PF com seu IC e o número de sementes de treinamento.

O v1 não encontrou folga para o DRL acima do PF e listou o que mudar. O v2 aplica as mudanças ao
protocolo. Os arquivos, resultados e textos do v1 acima estão inalterados e continuam sendo
reproduzidos por `run_all.py`.

```bash
python benchmarks/drl/sweep_weights.py --bench bench_fullbuffer_7_v2   # calibração do peso
python benchmarks/drl/run_v2.py --phase baselines --jobs 3             # referências (retomável)
python benchmarks/drl/run_v2.py --phase report                         # tabelas + figuras
python benchmarks/drl/run_v2.py --phase demo                           # demonstração curta de treinamento
```

A fase `demo` treina o TD3 (ator compartilhado por UE) por 3000 passos e o avalia em 5
sementes. Ela mostra as ferramentas de ponta a ponta e é um teste rápido. **Não** é um
resultado do benchmark.

### O que mudou em relação ao v1

| | v1 | v2 |
|---|---|---|
| cenários | `bench_*` | `bench_*_v2` (mesma rede, UEs, tráfego, sementes) |
| atraso de CSI | 4 slots (2 ms), fixo | padrão do catálogo 4·2^μ slots = 4 ms (TS 38.214 §5.2.2.5) |
| handover (mobilidade) | 30 ms de preparação / 30 ms de interrupção, fixo | padrão do componente 40 / 40 ms |
| recompensa de buffer cheio | vazão + 0,6·Jain (+ 1·pf_utility herdado, ver abaixo) | vazão + **1,0**·Jain, exatamente |
| recompensa de QoS | vazão + delay_norm + 0,5·gbr_deficit + drops (+ 0,6·Jain + 1·pf_utility herdados) | vazão + delay_norm + 0,5·gbr_deficit + drops, exatamente |
| ação | `scores`, κ = 2 | `scores`, **κ = 0,5** (métrica PF·e^{0.5·a}, a ∈ [−1, 1]) |
| referências extras | – | PF generalizado r/R̄^β com β = 2 e β = 5 |
| agentes | DDPG, TD3, SAC, PPO-regra, treinados e relatados | nenhum: traga o seu |

**Correção do v1.** Os cenários do v1 estendem `drl_small`, e o carregador de cenários mescla os
mapeamentos de `rl.reward`. Assim, as recompensas do v1 também contêm o termo `pf_utility: 1.0`
de `drl_small`, e a recompensa de QoS do v1 também contém `jain: 0.6`. As tabelas do v1 usaram
essas recompensas para todas as políticas, então as comparações continuam pareadas e válidas.
As descrições de recompensa da seção 1, porém, estão incompletas. Os cenários do v2 zeram os
termos indesejados explicitamente, e um teste confere os pesos efetivos.

### Calibração do peso de justiça

`sweep_weights.py` executa o round robin e a família PF generalizado M = r / R̄^β (β = 0 é o Max
C/I, β = 1 é o PF) em 10 sementes de calibração (800–809). Essas sementes ficam dentro da faixa
de treinamento e são disjuntas das sementes de validação e avaliação. O script registra Σ vazão e
Σ Jain por episódio, então o retorno de cada regra pode ser calculado para qualquer peso w sem
executar de novo.

![Varredura de calibração](assets/benchmark_drl/fig_v2_sweep.png)

O compromisso é quase linear em β:

* com w ≤ 0,3, o Max C/I é a melhor regra;
* com w ≈ 0,6 (o peso do v1), todas as regras de β = 0 a 1,5 ficam dentro de ±6 pontos, e
  nenhuma é significativamente melhor que o PF;
* com w ≥ 1, a melhor regra fixa é uma mais justa que o PF.

O v2 usa **w = 1,0**. O PF então claramente não é ótimo: β = 3–5 pontuam cerca de 14 pontos
acima dele nas sementes de calibração, e o IC pareado exclui 0. O PF ainda supera o Max C/I por
43 e o round robin por 37. O retorno da família é plano para β ≥ 2, então o peso não aponta para
uma regra óbvia. Um peso maior (1,5) dá mais folga (+47), mas seu ótimo é "o mais justo
possível". Esse ótimo fica perto do round robin com desempate pelo canal, um alvo menos
interessante. O mesmo peso é usado, sem calibração separada, em `bench_mobility_v2` e
`bench_multicell_v2`.

### Resultados das referências

20 sementes de avaliação por cenário. As tabelas dão a média de cada métrica e a diferença
pareada do retorno do episódio para o PF com seu IC bootstrap de 95 % (**negrito** quando o IC
exclui 0). Tabelas: `benchmarks/drl/reference/v2/`.

![Referências do v2: diferença pareada para o PF](assets/benchmark_drl/fig_v2_primary.png)

**bench_fullbuffer_7_v2** (retorno = Σ vazão + 1,0·Σ Jain)

| política | Δ retorno vs PF [IC 95 %] | retorno | vazão da célula [Mbit/s] | UE p5 [Mbit/s] | Jain |
|---|---|---|---|---|---|
| PF | referência | 309.3 | 15.6 | 1.035 | 0.711 |
| RR | **−32.2 [−37.1, −27.0]** | 277.2 | 11.6 | 0.721 | 0.678 |
| Max C/I | **−49.8 [−63.3, −34.8]** | 259.6 | 25.1 | 0.069 | 0.309 |
| M-LWDF | 0 (= PF) | 309.3 | 15.6 | 1.035 | 0.711 |
| regra EXP / LOG | **−32.6 [−45.8, −21.0]** | 276.8 | 13.1 | 0.824 | 0.669 |
| GPF β = 2 | **+15.4 [+8.5, +22.5]** | 324.7 | 11.4 | 1.265 | 0.887 |
| GPF β = 5 | **+19.3 [+8.8, +30.2]** | 328.6 | 8.56 | 1.306 | 0.965 |

**bench_qos_mixed_v2** (retorno = vazão + delay_norm + 0,5·gbr_deficit + drops)

| política | Δ retorno vs PF [IC 95 %] | retorno | vazão da célula [Mbit/s] | UE p5 [Mbit/s] | atraso p95 [ms] | taxa de perda |
|---|---|---|---|---|---|---|
| PF | referência | 16.6 | 12.0 | 0.050 | 85.6 | 0.038 |
| RR | **−17.2 [−22.7, −11.9]** | −0.5 | 10.0 | 0.046 | 80.2 | 0.048 |
| Max C/I | −1.0 [−7.2, +5.3] | 15.7 | 13.2 | 0.019 | 58.7 | 0.068 |
| M-LWDF | **−4.4 [−7.2, −1.7]** | 12.2 | 10.9 | 0.056 | 79.7 | 0.026 |
| regra EXP | **−28.4 [−39.0, −18.3]** | −11.8 | 9.57 | 0.033 | 87.6 | 0.025 |
| regra LOG | **−23.3 [−31.7, −15.3]** | −6.6 | 10.1 | 0.053 | 86.8 | 0.034 |

**bench_mobility_v2** (retorno = Σ vazão + 1,0·Σ Jain)

| política | Δ retorno vs PF [IC 95 %] | retorno | vazão da célula [Mbit/s] | UE p5 [Mbit/s] | Jain |
|---|---|---|---|---|---|
| PF | referência | 253.1 | 10.6 | 0.503 | 0.575 |
| RR | **−5.4 [−9.2, −1.9]** | 247.6 | 8.90 | 0.470 | 0.599 |
| Max C/I | **−26.6 [−43.1, −9.7]** | 226.5 | 19.7 | 0.080 | 0.273 |
| M-LWDF | 0 (= PF) | 253.1 | 10.6 | 0.503 | 0.575 |
| regra EXP / LOG | −4.4 [−11.3, +2.5] | 248.7 | 10.0 | 0.478 | 0.570 |
| GPF β = 2 | **+27.2 [+18.0, +36.3]** | 280.3 | 6.69 | 0.701 | 0.801 |
| GPF β = 5 | **+46.3 [+32.0, +60.1]** | 299.4 | 4.66 | 0.787 | 0.955 |

**bench_multicell_v2** (3 células agente, retorno = Σ vazão + 1,0·Σ Jain, média sobre as células)

| política | Δ retorno vs PF [IC 95 %] | retorno | vazão da célula [Mbit/s] | UE p5 [Mbit/s] | Jain |
|---|---|---|---|---|---|
| PF | referência | 314.7 | 16.0 | 0.570 | 0.664 |
| RR | **−31.2 [−34.3, −28.0]** | 283.5 | 12.1 | 0.373 | 0.616 |
| Max C/I | **−45.6 [−55.2, −36.6]** | 269.1 | 25.8 | 0.001 | 0.263 |
| M-LWDF | 0 (= PF) | 314.7 | 16.0 | 0.570 | 0.664 |
| regra EXP / LOG | **−31.1 [−38.5, −24.4]** | 283.7 | 13.6 | 0.325 | 0.609 |
| GPF β = 2 | **+12.7 [+8.7, +16.5]** | 327.5 | 11.8 | 0.784 | 0.780 |
| GPF β = 5 | **+16.6 [+10.2, +22.3]** | 331.3 | 8.86 | 0.814 | 0.826 |

![Referências do v2: compromisso vazão / borda da célula](assets/benchmark_drl/fig_v2_tradeoff.png)

O que isso significa para o seu agente:

* **Há folga acima do PF.** Uma regra PF fixa e mais justa (GPF β = 2–5) supera o PF
  significativamente nos três cenários de vazão/Jain. Um agente que não supera o **GPF β = 5**
  não aprendeu mais do que um expoente fixo melhor. Essa é a marca a superar.
* **QoS é diferente.** Nenhuma referência supera o PF ali. O Max C/I empata com ele: seu atraso
  menor compensa sua injustiça.
* Com `scores` / `pf_mult` (κ = 0,5) a ação a = 0 é exatamente o PF, então um agente cujo ator
  começa em zero começa na referência (`vektorran.rl.sb3.pf_residual_init`).
* A faixa de ação limita o quanto um agente pode se afastar do PF. O GPF β = 5 corresponde a
  a_u = −4·ln R̄_u / κ (a menos de uma constante), isto é, offsets por UE de 8·Δln R̄ com
  κ = 0,5. Eles saem de a ∈ [−1, 1] assim que as vazões médias de dois UEs diferem mais que cerca
  de 30 %. Um agente precisa, portanto, chegar ao comportamento do GPF pelo estado (por exemplo,
  agindo sobre os UEs que importam em cada slot), não copiando a regra.

### Arquivos (v2)

* `src/vektorran/catalog/bench/*_v2.yaml`: o protocolo (cenário, recompensa, sementes, métricas,
  referências).
* `vektorran.rl.harness`: `evaluate_on_bench` (por trás de `vektor rl evaluate --bench`).
* `vektorran.rl.extend`, `vektorran.testing.rl`, `vektorran.rl.debug`: classes base, verificações de
  contrato e auxiliares de depuração para a sua própria observação, recompensa e ação.
* `vektorran.rl.policies`: atores compartilhados por UE (equivariantes a permutações)
  `SetTD3Policy` e `SetSACPolicy` para o SB3.
* `benchmarks/drl/run_v2.py`, `report_v2.py`, `sweep_weights.py`; `reference/v2/`: tabelas desta
  seção e a varredura de calibração.
