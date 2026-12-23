# benchmarks/perf — simulator speed (WP-PERF)

*English first; [português abaixo](#pt-br).*

Scripts to measure the speed of the simulator, profile it, check that the default path stays bit-exact,
and measure the error of the opt-in speed/accuracy knobs. User documentation:
[docs/performance.md](../../docs/performance.md).

| script | what it does |
|---|---|
| `bench.py` | slots/s of catalog scenarios (`Simulator.step` and the RL `env.step` path, `--rl NAME`), best of `--repeat` blocks, CPU and wall time; `--profile DIR` writes cProfile `.prof` and top-40 text files; `--set KEY=VALUE` applies overrides |
| `ab_compare.py` | A/B speed of two source trees (or one tree with `--set-b` overrides), paired rounds (A and B at the same time) in fresh subprocesses; the robust way to measure a speed-up on a loaded machine |
| `check_bitexact.py` | SHA-256 of every slot report + summary of 9 scenarios (incl. `3gpp_uma_mobility`, 400 slots) and of the `drl_small` / `drl_slicing` RL step paths; `--save` / `--check` against `bitexact_reference.json` |
| `approx_error.py` | KPI error and speed-up of the opt-in knobs vs. the exact run, with two noise-floor rows (other fading realization, other drop) |
| `parallel_envs.py` | aggregate RL transitions/s with `n` environments in subprocesses (`AsyncVectorEnv`) |

```bash
python benchmarks/perf/bench.py --repeat 3                                  # all scenarios
python benchmarks/perf/bench.py --rl drl_small --rl 3gpp_uma --repeat 3      # RL step path
python benchmarks/perf/check_bitexact.py --check                           # after any change of the engine
python benchmarks/perf/approx_error.py 3gpp_uma --slots 1000
```

## Machine and method

Intel Core i5-1135G7 (4 cores / 8 threads, laptop), Windows 11, Python 3.12, NumPy 2.5.4 (OpenBLAS
0.3.34), SciPy 1.18.1. The machine ran other jobs during the measurements, and its speed drifted by up to
±30 % over minutes. All speed-ups below therefore come from `ab_compare.py`: in each round A (before)
and B (after) run **at the same time** in two fresh processes, so they see the same conditions. The
speed-up is the median of the paired B/A ratios (CPU-time slots/s, best of 3 blocks per run), and the
table shows the min–max over the rounds. Sequential A-then-B runs were biased by up to ±10 %. Absolute
slots/s depend on the load, and are lower than on an idle desktop.

## Baseline (before WP-PERF) and hotspots

Baseline slots/s are the medians of the paired A/B rounds (next section). The hotspots are the largest
self-time functions under cProfile (`bench.py --profile`). Profiling overhead inflates the share of
Python-level code.

| scenario | cells / UEs / PRB | path | baseline slots/s | top self-time (cProfile) |
|---|---|---|---:|---|
| `minimal` | 21 / 105 / 52 | sim | 582 | ufunc reduce 6 %, `per_cell_argmax` 5 %, `broadcast_to` 5 % |
| `drl_small` | 21 / 84 / 24 | sim | 99.0 | `tdl.advance` 4 %, `broadcast_to` 3 %, `tdl.channel` 3 % |
| `3gpp_uma` | 57 / 570 / 51 | sim | 24.6 | `tdl.advance` 14 %, einsum (`tap_amplitudes`) 8 %, `RxPower.signal_interference` 7 % |
| `3gpp_uma_mimo` | 57 / 570 / 51 | sim | 15.0 | einsum 8 %, `precoding.linear.bmm` 6 %, `mimo_path._signature` 6 % |
| `3gpp_uma_cdl` | 57 / 570 / 51 | sim | 24.3 | `rays.response` 14 %, ufunc reduceat 10 %, `rays.advance` 8 % |
| `3gpp_umi_fr2` | 21 / 210 / 66 (μ = 3) | sim | 42.7 | `tdl.advance` 9 %, `tdl.channel` 7 %, `RxPower.signal_interference` 5 % |
| `3gpp_uma_ca` | 57 / 570 / 2 × 51 (2 CC) | sim | 12.1 | `tdl.advance` 15 %, einsum 8 %, `RxPower.signal_interference` 7 % |
| `slicing_embb_urllc` | 21 / 84 / 24 | sim | 70.3 | ufunc reduce 3 %, `broadcast_to` 3 %, `tdl.channel` 3 % |
| `drl_small` | | rl | 81.0 | `broadcast_to` 3 %, `tdl.channel` 3 %, ufunc reduce 3 % |
| `3gpp_uma` | | rl | 21.6 | `tdl.advance` 12 %, einsum 7 %, `tdl.channel` 6 % |

Cumulative split of a baseline `3gpp_uma` slot (cProfile, 60 slots): fading 32 % (`tdl.advance` 14 %,
amplitudes 11 %, frequency response 7 %), CSI measurement 11 %, link-adaptation decision 10 %, TB pipeline
10 %, SINR (CSI + actual) 11 %, `RxPower` build 8 %, rest (MAC, traffic, HARQ, metrics) 18 %.

## After (default configuration, bit-exact)

| scenario | path | before slots/s | after slots/s | speed-up (median) | min–max over 5 rounds |
|---|---|---:|---:|---:|---|
| `minimal` | sim | 582 | 582 | 1.00× | 0.97–1.00 |
| `drl_small` | sim | 99.0 | 105.5 | 1.06× | 1.06–1.07 |
| `3gpp_uma` | sim | 24.6 | 26.7 | 1.08× | 1.06–1.13 |
| `3gpp_uma_mimo` | sim | 15.0 | 15.2 | 1.04× | 1.01–1.06 |
| `3gpp_uma_cdl` | sim | 24.3 | 26.7 | 1.09× | 1.04–1.13 |
| `3gpp_umi_fr2` | sim | 42.7 | 45.2 | 1.08× | 1.02–1.12 |
| `3gpp_uma_ca` | sim | 12.1 | 12.6 | 1.03× | 1.03–1.10 |
| `slicing_embb_urllc` | sim | 70.3 | 72.7 | 1.03× | 1.02–1.07 |
| `drl_small` | rl | 81.0 | 88.1 | 1.07× | 1.06–1.10 |
| `3gpp_uma` | rl | 21.6 | 22.3 | 1.08× | 0.98–1.12 |

Paired A/A check (the same tree on both sides): 0.98–1.03×. The absolute slots/s were measured with two
simulators running at once on a loaded laptop. A single simulator on the same machine reaches about
30–35 slots/s on `3gpp_uma`.

Exact optimizations (no configuration):

* `RxPower` (sparse form): `delta = rx_k·(g − bg)` is built in one float64 buffer, without first making a
  float64 copy of the whole gain array (`gk` is now a lazy property). It is reused while the fading
  output object is the same (static channel, or the opt-in hold). The `[K, B]` gather `a[cells]` is
  skipped when every cell transmits on every RB (full buffer: `x · 1.0 == x`).
* MI tables and BLER curves: `fmax`/`fmin` replace `nan_to_num` + `clip`. They give the same positions
  for NaN/±inf, in 2 passes instead of 5. The hot `np.clip` calls use the `clip` ufunc directly
  (`vektorran.phy._fastnp.uclip`), without the three Python wrapper layers.

The default path is still dominated by the TDL sum-of-sinusoids kernels. In NumPy they cannot be made
much faster without changing the rounding: a cache-blocked fused `Z·R` + sum was measured at only
5–10 % faster, and the reductions alternative to `einsum` are either slower or not bit-identical.

## Opt-in knobs (`3gpp_uma`, 1000 slots)

| variant (overrides of `channel.fading.params`) | speed-up sim (paired) | speed-up RL step | mean UE tput | p5 UE tput | mean eff. SINR | BLER |
|---|---:|---:|---:|---:|---:|---:|
| `update_period_slots: 2` | 1.20× | — | +0.03 % | −1.0 % | +0.008 dB | −0.0001 |
| `update_period_slots: 4` | 1.36× | 1.37× | +0.00 % | −0.8 % | −0.004 dB | +0.0003 |
| `update_period_slots: 8` | 1.63× | — | −0.31 % | −2.6 % | −0.028 dB | +0.0007 |
| `top_k_cells: 4` | 1.22× | 1.21× | +0.04 % | +0.9 % | −0.011 dB | −0.0000 |
| `n_sinusoids: 8` | 1.04× | — | +0.16 % | +4.7 % | +0.053 dB | +0.0005 |
| `update_period_slots: 4` + `top_k_cells: 4` | **1.61×** | **1.55×** | −0.03 % | −0.6 % | −0.010 dB | +0.0002 |
| *noise floor: same drop, other fading realization* | — | — | +0.75 % | +4.3 % | +0.087 dB | −0.0004 |
| *noise floor: other drop (seed 2)* | — | — | −4.1 % | +11.3 % | −0.368 dB | +0.0022 |

The wideband SINR is unchanged in every variant (+0.000 dB), because the large scale is not touched. The
speed-ups come from paired runs (two simulators at once, which share the memory bandwidth). A single
simulator alone measured about 1.7× for hold 4 and 1.85–2× for hold 4 + top-k 4, because the TDL kernels
are memory-bound.

`drl_small`:

| variant | speed-up sim | speed-up RL step | mean UE tput | mean eff. SINR | BLER |
|---|---:|---:|---:|---:|---:|
| `update_period_slots: 4` | 1.10× | 1.06× | −0.44 % | −0.054 dB | +0.0010 |
| *noise floor: other fading realization* | — | — | −0.50 % | +0.063 dB | −0.0005 |

In `drl_small` the fading is a small part of the slot (84 UEs, 4 detailed links each), so the hold gains
little there. The 5th-percentile throughput of the bursty FTP3 traffic is too unstable over 1000 slots
to compare (the noise floor alone moves it by 50 %).

## Remaining hotspots (input for a GPU work package)

Per `3gpp_uma` slot (57 cells, 570 UEs, 51 PRB, K = 4560 detailed links = 8 per UE):

| kernel | arrays (dtype) | share of slot |
|---|---|---:|
| TDL phasor rotation `Z *= R` (`tdl._Bank.advance`) | Z, R `[K, L, 2, N]` complex64, L = 23 (TDL-A) / 13 (TDL-D), N = 16: ≈ 2.6 M elements, 21 MB each | ~16 % |
| tap amplitudes Σ_N Re(Z) (`sos.tap_amplitudes`, einsum) | `[K·L·2, N]` float32 → `[K, L]` complex64 | ~12 % |
| frequency response `a @ E`, `|h|²` (`TdlFading.channel`) | `[K_g, L] × [L, B·S]` complex64 per DS group → `[K, B]` float32 | ~7 % |
| received power and interference (`RxPower`) | `delta [K, B]` float64; `S [U, K]` sparse one-hot × `[K, B]`; `rx.T [U, C] × a [C, B]` | ~13 % (both SINR evaluations included) |
| SINR → CSI (MIESM per Qm, `cqi_matrix`) | `[U'·B]` values (U' = UEs reporting in the slot) × 5 Qm tables, BLER curves `[U', 15]` | ~11 % |
| link adaptation (`OllaLinkAdaptation._select`) | MIESM on allocated RBs + BLER curves `[U_active, 28]` | ~10 % |
| TB pipeline, HARQ, MAC (`per_cell_argmax`, `_place_retx` Python loop over retx) | `[U, B]`, `[C, B]` | ~25 % |

MIMO (`3gpp_uma_mimo`): batched small-matrix algebra (`einsum` / `bmm` on `[K, B', R, T]` with
R × T = 2 × 4, MMSE 2 × 2 per layer pair, slogdet for rank selection) and the Kronecker spatial signature
(`mimo_path._signature`). CDL / `stochastic_38901`: ray responses `[K, rays, F]` with `reduceat` over
the rays of each cluster.

The fading kernels are large, regular, elementwise or batched-matmul work, so they suit a GPU well. The
CSI/LA/MAC part is many small kernels, so it gains only if fused, or if many environments are batched on
one device.

---

<a id="pt-br"></a>

## PT-BR

Scripts para medir a velocidade do simulador, gerar perfis, verificar que o caminho padrão continua exato
bit a bit e medir o erro dos ajustes opcionais de velocidade/precisão. Documentação para o usuário:
[docs/performance.pt.md](../../docs/performance.pt.md).

| script | o que faz |
|---|---|
| `bench.py` | slots/s de cenários do catálogo (`Simulator.step` e o caminho `env.step` de RL, `--rl NOME`), melhor de `--repeat` blocos, tempo de CPU e de relógio; `--profile DIR` grava `.prof` do cProfile e o top-40 em texto; `--set CHAVE=VALOR` aplica sobrescritas |
| `ab_compare.py` | velocidade A/B de duas árvores de código (ou uma árvore com sobrescritas `--set-b`), em rodadas pareadas (A e B ao mesmo tempo) em subprocessos novos; o jeito robusto de medir um ganho numa máquina carregada |
| `check_bitexact.py` | SHA-256 de todo report de slot + resumo de 9 cenários (incl. `3gpp_uma_mobility`, 400 slots) e dos caminhos de passo de RL do `drl_small` / `drl_slicing`; `--save` / `--check` contra `bitexact_reference.json` |
| `approx_error.py` | erro de KPI e ganho de velocidade dos ajustes opcionais contra a execução exata, com duas linhas de piso de ruído (outra realização de desvanecimento, outro drop) |
| `parallel_envs.py` | transições de RL por segundo agregadas com `n` ambientes em subprocessos (`AsyncVectorEnv`) |

**Máquina e método.** Intel Core i5-1135G7 (4 núcleos / 8 threads, notebook), Windows 11, Python 3.12,
NumPy 2.5.4 (OpenBLAS 0.3.34), SciPy 1.18.1. A máquina rodava outros jobs durante as medições, e a
velocidade dela variou até ±30 % em poucos minutos. Por isso todos os ganhos acima vêm do `ab_compare.py`:
em cada rodada A (antes) e B (depois) rodam **ao mesmo tempo** em dois processos novos, sob as mesmas
condições. O ganho é a mediana das razões pareadas B/A (slots/s em tempo de CPU), e a tabela mostra o
mínimo–máximo das rodadas. Execuções sequenciais A-depois-B tiveram viés de até ±10 %.

**Baseline e hotspots.** As tabelas acima (em inglês) dão os slots/s antes e depois e as funções com mais
tempo próprio. No `3gpp_uma` de baseline, o desvanecimento leva 32 % do slot (`tdl.advance` 14 %,
amplitudes 11 %, resposta em frequência 7 %). Depois vêm medição de CSI 11 %, decisão da adaptação de
enlace 10 %, pipeline de TB 10 %, SINR 11 %, montagem do `RxPower` 8 %, e o resto 18 %.

**Otimizações exatas** (sem configuração):

* `RxPower` esparso: `delta` é montado num só buffer float64, e `gk` virou propriedade sob demanda. Ele é
  reutilizado enquanto a saída do desvanecimento é o mesmo objeto. A reunião `[K, B]` é pulada quando toda
  célula transmite em todo RB.
* Tabelas de MI e curvas de BLER: `fmax`/`fmin` no lugar de `nan_to_num` + `clip`, e o ufunc `clip`
  chamado direto (`uclip`).

Os resultados padrão continuam idênticos bit a bit: testes golden sem atualização, e o `check_bitexact.py`
dá os mesmos digests.

**Ajustes opcionais** (tabela acima): `channel.fading.params.update_period_slots` (desvanecimento em
bloco, novo), `top_k_cells` e `n_sinusoids` (já existentes). Explicação e limites (velocidade do UE) em
[docs/performance.pt.md](../../docs/performance.pt.md).

**Hotspots restantes** (para um pacote de GPU): a tabela "Remaining hotspots" acima lista os kernels com
os formatos dos arrays. Os kernels de desvanecimento são trabalho grande e regular (elemento a elemento ou
matmul em lote), por isso combinam bem com uma GPU. A parte de CSI/LA/MAC é feita de muitos kernels
pequenos, então só ganha se for fundida ou se vários ambientes forem processados em lote num mesmo
dispositivo.
