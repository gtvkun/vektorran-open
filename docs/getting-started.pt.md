# Primeiros passos

## Instalação

```bash
pip install -e .[dev]          # núcleo + ferramentas de teste/lint/docs
pip install -e .[rl]           # Gymnasium/PettingZoo/SB3/torch (opcional)
pip install -e .[gui,mcp,onnx] # GUI em Panel, servidor MCP, exportação ONNX / escalonador (opcional)
```

Python ≥ 3.10. Dependências do núcleo: numpy, scipy, pydantic 2, pyyaml, rich, typer, xarray.

## Linha de comando

```bash
vektor scenarios                                  # cenários embutidos
vektor catalog [kind]                             # componentes registrados
vektor show pathloss free_space                   # ficha de um componente
vektor run minimal --slots 500 --out results/     # executa, salva NetCDF + proveniência
vektor run minimal --set mac.scheduler=round_robin --show-config
vektor compare --scenario minimal_dense --schedulers round_robin,proportional_fair
vektor test scheduler proportional_fair           # testes de contrato
vektor rl train --scenario drl_fullbuffer         # [rl] treina + avalia um escalonador DDPG
vektor gui --workspace my_ws                      # [gui] interface no navegador
vektor mcp config                                 # [mcp] trecho de configuração para clientes LLM
```

Os nomes de componentes aceitam os apelidos listados nas suas fichas (`pf`, `rr`, `maxci`, ...).

`vektor run` grava `summary.json`, `provenance.json` e `results.nc` (acrescente
`--format netcdf,parquet` para tabelas Parquet).

### Idioma da GUI

A interface no navegador (`vektor gui`) está disponível em inglês (padrão) e em português do Brasil:

- `vektor gui --lang pt` (ou `--lang en`; `pt-BR` e `pt_BR` também são aceitos);
- a variável de ambiente `VEKTOR_LANG=pt`;
- a query de URL `?lang=pt`, por exemplo `http://localhost:5006/?lang=pt`, que tem prioridade sobre as duas opções
  anteriores;
- o seletor `EN | PT-BR` no cabeçalho, que recarrega a página com `?lang=`.

Apenas o texto da interface é traduzido: os nomes de componentes, as chaves de configuração e os arquivos YAML
gravados pelo editor são os mesmos nos dois idiomas.

## Python

```python
from vektorran import Simulator, load_scenario

cfg = load_scenario("minimal_dense", overrides={"mac.scheduler": "round_robin"})
sim = Simulator(cfg, seed=7)
report = sim.step()                 # um slot -> SlotReport
print(report.ue["served_bits"].sum(), report.cell["rb_used"])

results = sim.run(1000)             # continua a partir do slot atual
results.dataset                     # xarray.Dataset (slot, ue, cell)
results.summary                     # métricas
results.provenance                  # config, linhagem, componentes, sementes, versões, git
results.save("out/")
```

### Controlando o escalonador a partir de um agente (DRL)

```python
ctx = sim.begin_slot()              # passos 1-5: canal, tráfego, CSI -> SlotContext
alloc = my_agent(ctx)               # qualquer Allocation (rb_owner [C,B], mcs, tbs ...)
report = sim.end_slot(alloc)        # passos 7-10: SINR, BLER, HARQ, métricas -> SlotReport
```

Ou mantenha o escalonador configurado e passe só uma *ação* (interfaces v1.1,
`SlotContext.action`). Com `mac.scheduler: score` (o padrão do cenário `drl_small`), a ação é
um escore por UE `[U]` ou por UE e RB `[U,B]` em `[-1, 1]` que modula a métrica
proportional fair (`0` = exatamente o PF):

```python
sim = Simulator("drl_small")
report = sim.step(action=scores)    # scores: np.ndarray [U] ou [U,B]
```

`vektorran.mac.base.MetricScheduler.finalize(ctx, rb_owner)` transforma uma matriz de atribuição
de RBs em uma `Allocation` completa usando a adaptação de enlace configurada.

## Cenários

Cenários embutidos (`vektor scenarios`, detalhes no [catálogo](catalog/index.md)):

| Nome | O que é |
|---|---|
| `minimal`, `minimal_dense` | só componentes de referência (espaço livre, sem desvanecimento, PHY de Shannon) — testes de fumaça |
| `3gpp_uma` | TR 38.901 UMa, 19 sítios × 3 setores, ISD 500 m, 3,5 GHz, 20 MHz μ=1, 10 UEs/setor (80 % internos), desvanecimento TDL, painel 38.901, CSI por CQI, MIESM, OLLA, HARQ do NR, PF, buffer cheio |
| `3gpp_umi`, `3gpp_rma` | a mesma configuração para UMi-Street Canyon (ISD 200 m) e RMa (ISD 1732 m, 700 MHz) |
| `3gpp_inh` | TR 38.901 InH-Office: sala de 120 × 50 m, 12 sítios no teto × 3 setores, 6 GHz, 24 dBm, LOS de **escritório aberto** (Tab. 7.8-1) |
| `3gpp_uma_cdl` | `3gpp_uma` com o canal estocástico de clusters completo do §7.5 (`fading/stochastic_38901`) e LSPs acoplados (`shadowing/lsp_coupled`) |
| `3gpp_uma_mimo` | `3gpp_uma` com SU-MIMO 4T2R (codebook Tipo I, posto ≤ 2, LMMSE), CSI RI/PMI/CQI; `--set mac.scheduler=mu_sus` para MU-MIMO |
| `3gpp_uma_mobility` | `3gpp_uma` com UEs a 30/60/120 km/h, handover A3, estatísticas de RLF e de handover |
| `qos_mix` | `3gpp_uma` com uma mistura VoIP / vídeo / FTP3 (5QI 1/2/9) e M-LWDF; FTP sobre RLC AM (`traffic/rlc_am`) |
| `drl_small` | 7 sítios, 84 UEs, 10 MHz, FTP3 sobre RLC AM, escalonador `score` — episódios rápidos para RL |
| `drl_fullbuffer` | `drl_small` com tráfego de buffer cheio e a configuração `rl:` da avaliação comparativa com DDPG ([tutorial 8](tutorials/08-rl.pt.md)) |

Velocidade típica em um núcleo de notebook (NumPy, 200 slots após um aquecimento de 10 slots,
sem gravação, medida na 0.1.0.dev0; veja as [avaliações comparativas (benchmarks)](benchmarks.pt.md)): `minimal` ≈ 500
slots/s, `drl_small` / `drl_fullbuffer` ≈ 90–100 slots/s, `3gpp_uma` ≈ 22 slots/s,
`3gpp_uma_cdl` ≈ 20 slots/s, `3gpp_uma_mimo` ≈ 12 slots/s.

```bash
vektor run 3gpp_uma --slots 1000
vektor compare --scenario 3gpp_uma --schedulers round_robin,proportional_fair,max_ci,mlwdf --slots 300
```

Cenários próprios podem herdar deles:

```yaml
# my_scenario.yaml
extends: minimal              # nome do catálogo ou caminho
name: my_scenario
simulation: {n_slots: 2000, seed: 3}
carrier: {bandwidth_mhz: 20}  # n_rb derivado (TS 38.101-1 Tabela 5.3.2-1)
mac:
  scheduler:
    name: proportional_fair
    params: {alpha: 1.0, beta: 1.0}
  tc_slots: 50  # janela EWMA de avg_tput_bps (arcabouço)
```

Traços de mobilidade: `mobility: {name: trajectory, params: {path: my_trace.csv}}` (colunas
`t_s,ue,x_m,y_m[,z_m]`) posiciona cada UE que tem traço no ponto inicial do seu traço em t = 0 (gancho
`init_position`; `initial: deployment` mantém a posição da implantação até a primeira
atualização).

Cada seção de componente é `{name, params}` (ou só o nome); os parâmetros são validados contra
a ficha do componente. Execute `vektor run my_scenario.yaml --show-config` para ver a configuração
totalmente resolvida, incluindo a cadeia de herança (`lineage`).
