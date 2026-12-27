# VektorRAN (open) — Arquitetura

Simulador em nível de sistema para redes móveis 5G/6G em Python, **open source (Apache-2.0)**,
voltado à pesquisa em gerenciamento de recursos de rádio — em especial **escalonadores
(clássicos, por otimização e por DRL)** — e extensível por plugins.

## Regra de clean-room (obrigatória para todo colaborador/agente)
Este projeto é escrito **a partir de normas (3GPP/ITU) e da literatura**.
- É PROIBIDO copiar ou transliterar código, nomes de classes/funções/atributos, comentários,
  tabelas numéricas ou arquivos de dados de simuladores com licença restritiva (ou de
  derivados deles). Implemente sempre a partir da norma/especificação, com estrutura própria (a de
  `docs/INTERFACES.md`). Valores numéricos vêm da norma.
- Mantenedores: regras específicas de pastas locais ficam em `CLEANROOM.local.md` na raiz
  (arquivo local, fora do git). Leia-o se existir.
Código de projetos open source compatíveis (Apache-2.0, MIT, BSD) só pode ser usado como
dependência, nunca copiado. Toda fórmula deve citar a norma/artigo (seção/equação/tabela).

## Princípios
1. **Estado em arrays (struct-of-arrays)**: células, UEs e enlaces são colunas NumPy; modelos
   operam em lote sobre todos os enlaces/RBs. Não há um objeto Python por UE no laço crítico.
2. **Tudo é componente do catálogo**: cada modelo é uma classe registrada com uma *ficha*
   (`ComponentCard`) e testada por *testes de contrato* do seu tipo.
3. **Configuração tipada e herdável**: cenários em YAML validados por pydantic; `extends:`
   herda de outro cenário do catálogo e sobrescreve só o que muda.
4. **Motor passo a passo**: `reset(seed)` / `step()` / `run(n)`; observadores de métricas.
5. **Números aleatórios comuns**: um `numpy.random.Generator` por componente/finalidade
   (derivados por `SeedSequence`), independentes das decisões do escalonador.
6. **Núcleo leve**: dependências pesadas (torch, panel, cvxpy, sionna, mcp) só como extras.
7. **Reprodutibilidade/proveniência**: todo resultado guarda config resolvida, componentes e
   versões, sementes e hash do código.

## Pacote (`src/vektorran/`)
| Subpacote | Conteúdo |
|---|---|
| `core/` | `config.py` (pydantic, `extends`), `registry.py` (registro + `ComponentCard`), `rng.py`, `state.py` (SoA), `engine.py` (`Simulator`), `tb_pipeline.py` (TB → HARQ → abstração → ACK, compartilhado pelo DL e pelo UL), `events.py`, `results.py` (xarray + proveniência), `interfaces/` (classes de dados e Protocols de todos os tipos; `static`, `phy`, `mac`, `protocols`, `kinds`), `scenarios.py` (nomes de cenários de propagação) |
| `deployment/` | layouts (hexagonal com wrap-around, PPP, posições do usuário), alturas, indoor/outdoor |
| `mobility/` | estático, random walk/direction, trajetórias |
| `channel/` | `pathloss/` (TR 38.901 §7.4), `los/`, `shadowing/` (correlação espacial), `fading/` (TDL/CDL, modelo estocástico §7.5) |
| `antenna/` | padrões e arrays (TR 38.901 §7.3), conformação de feixe/codebooks (TS 38.214 Tipo I) |
| `phy/` | tabelas CQI/MCS e TBS (TS 38.214), abstração de enlace (EESM/MIESM), curvas BLER, HARQ, OLLA, relatórios de CSI com atraso; `mimo_path.py` (o caminho MIMO do motor: matrizes de canal, interferência pré-codificada, SINR do receptor) |
| `uplink/` | controle de potência do PUSCH, duplexação FDD/TDD, BSR, métricas de UL; `path.py` (o caminho de UL do motor, `UplinkPath`) |
| `mac/` | arcabouço de escalonamento (`MetricScheduler`), RR, PF, α-fair, BET, Max C/I, M-LWDF, EXP/PF, EXP-Rule, LOG-Rule, FLS; `optim/` (CVXPY, extra) |
| `traffic/` | fila por pacote, 5QI (TS 23.501), buffer cheio, CBR, FTP model 3, VoIP, vídeo, mistura |
| `rrm/` | associação de célula, handover A3 (TS 38.331) |
| `metrics/` | vazão, p5, Jain, atraso, perda, BLER, SINR; observadores |
| `rl/` (extra) | Gymnasium/PettingZoo, ações, observações, recompensas, conjuntos de dados |
| `gui/` (extra) | Panel: catálogo, editor de cenário, execução, resultados, comparação |
| `cli/` | `vektor catalog|show|new|test|compare|run` (typer) |
| `mcp/` (extra) | servidor MCP: ferramentas para que LLMs executem estudos |
| `testing/` | testes de contrato por tipo de componente |
| `catalog/` | cenários YAML prontos |

## Tipos de componente (chaves do registro) e Protocols
Definidos no pacote `core/interfaces/` (`vektorran.core.interfaces`). Formas de arrays: `C` células (setores), `U` UEs,
`B` RBs, `R`/`T` antenas rx/tx.

| kind | Responsabilidade (assinatura conceitual) |
|---|---|
| `deployment` | `place(cfg, rng) -> (cell_pos[C,3], cell_azimuth[C], ue_pos[U,3], indoor[U])` |
| `mobility` | `update(ue_pos, ue_vel, dt, rng) -> ue_pos` |
| `los` | `p_los(d2d[C,U], h_ut[U], ...) -> prob[C,U]` |
| `pathloss` | `compute(d2d, d3d, h_bs, h_ut, fc_ghz, los[C,U]) -> pl_db[C,U]` |
| `shadowing` | `sample(positions, los, rng) -> sf_db[C,U]` (com correlação espacial) |
| `fading` | `channel(links, t, rng) -> H[C,U,R,T,B]` (ou ganho por RB nos modos simplificados) |
| `antenna` | `gain_db(az, el) -> g` / resposta de array |
| `precoder` | `weights(H, csi) -> W` |
| `csi` | relatórios CQI/PMI/RI com atraso configurável |
| `csi_predictor` | `update(ue, t_meas, x)` / `predict(ue, t_target)` / `forget(ue)`: CSI no instante de uso (usado por `csi/predictive`, [csi_prediction](specs/csi_prediction.pt.md)) |
| `link_abstraction` | `effective_sinr(sinr_rb[...], mcs) -> sinr_eff`; `bler(sinr_eff, mcs) -> p` |
| `harq` | processos, RV, combinação, atraso de ACK/NACK |
| `link_adaptation` | escolha de MCS + OLLA |
| `scheduler` | `allocate(ctx: SlotContext) -> Allocation` (`rb_owner[C,B]`, `mcs[U]`, `layers[U]`) |
| `traffic` | chegadas por UE, fila por pacote, HOL, prazo, descarte, estatísticas QoS |
| `association` / `handover` | célula servidora / eventos A3 |
| `metric` | observador que acumula métricas por slot |
| `reward` / `observation` / `action` | blocos do ambiente RL (extra) |
| `ul_power_control` / `duplex` / `bsr` | UL (v1.4): controle de potência e headroom do PUSCH, posse dos slots FDD/TDD, estado de buffer no gNB ([uplink](specs/uplink.pt.md)) |

`MetricScheduler`: base em que a subclasse só implementa `metric(ctx) -> [U, B]`; a base faz
elegibilidade (fila, HARQ), alocação por RB, MCS por adaptação de enlace e montagem da `Allocation`.

## Camadas (interfaces v1.6)
- As dependências apontam para dentro: os pacotes-folha (`channel/`, `antenna/`, `phy/`, `uplink/`, `mac/`, ...)
  importam o `core/`; o `core/` não importa nenhum pacote-folha no nível do módulo. O motor importa os caminhos
  de física de que precisa só quando uma execução os usa (`phy.mimo_path` no MIMO, `uplink.path` com
  `link: ul | both`, `uplink.duplex` no reset), então uma execução SISO de DL nunca os carrega.
- O `core/` não contém física: a física de cada enlace (como a SINR por RB da alocação real é calculada,
  controle de potência de UL, BSR, TPC) fica nos caminhos; os passos 8–9 abaixo são uma instância de
  `core.tb_pipeline.TbPipeline` por enlace, com ganchos (hooks) para os passos exclusivos do UL (concessão de BSR antes de a
  carga útil ser retirada da fila, TPC entre a SINR efetiva e a combinação HARQ).
- `vektorran.core.mimo` e `vektorran.core.uplink` são camadas de compatibilidade (shims) obsoletas (`DeprecationWarning`) que reexportam
  `vektorran.phy.mimo_path` e `vektorran.uplink.path`.

## Ordem do slot (`Simulator.step`)
1. mobilidade → 2. larga escala (por segmento/quando a posição muda) → 3. desvanecimento →
4. chegadas de tráfego e descarte por prazo → 5. CSI disponível (com atraso) →
6. escalonamento → 7. SINR por RB com interferência real das alocações →
8. abstração de enlace → BLER → ACK/NACK → 9. HARQ/OLLA (8–9: `TbPipeline`) → 10. métricas/observadores.
`step()` retorna `SlotReport` (dict de arrays por UE/célula) — base do ambiente RL e da GUI.

## Catálogo, herança e contribuição
- `ComponentCard`: `name, kind, summary, params` (modelo pydantic: tipo, valor padrão, faixa,
  unidade), `references`, `status` (`validated|tested|experimental`), `version`, `author`, `examples`,
  `aliases`, `requires_extra`, `interface_version` (versão mínima de interface) e `capabilities`
  (palavras-chave opcionais recebidas, `"method.keyword"`).
- `@register(kind, name, card=...)` é a declaração única de um embutido (indexado sob demanda em
  `core/_builtin_index.py` pelo `scripts/gen_cards.py`); plugins externos via entry points `vektorran.<kind>`.
  O registro (`core.registry.Registry`) importa o módulo de um componente só quando ele é pedido.
- Cenário YAML com `extends: <nome>`; resultado registra a cadeia de herança.
- `vektor new <kind> --from <nome>` gera uma pasta com código-base, ficha, testes e exemplo de comparação.
- `vektor test <nome>` executa os testes de contrato do tipo; se passar, o status vira `tested`.

## Extras (pyproject)
`[gui]` panel · `[rl]` gymnasium, pettingzoo, stable-baselines3, torch · `[optim]` cvxpy,
highspy · `[bler]` sionna (geração de curvas de BLER) · `[mcp]` mcp · `[dev]` pytest, ruff, mypy, mkdocs-material, mkdocs-static-i18n.
