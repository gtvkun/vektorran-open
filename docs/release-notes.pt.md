# Notas de versão

Esta página resume cada versão. A lista completa de mudanças está no
[CHANGELOG](https://github.com/gtvkun/vektorran-open/blob/main/CHANGELOG.md) (em inglês), e os
pacotes ficam na página de [releases do GitHub](https://github.com/gtvkun/vektorran-open/releases).

!!! warning "Em desenvolvimento"
    O VektorRAN é pré-alfa. Até a 1.0, APIs, valores padrão e resultados podem mudar entre versões
    menores. Consulte o [FAQ](faq.pt.md) (itens ainda a confirmar com as normas) e o
    [relatório de validação](validation.pt.md) antes de confiar em um número.

## 0.2.0 — 2026-12-27

Segunda versão pré-alfa: um RIC no estilo O-RAN, agregação de portadoras, fatiamento,
gerenciamento de feixes, uma comparação com a 5G-LENA e uma GUI bilíngue.

### O que há de novo

| área | destaques | para saber mais |
|---|---|---|
| RIC no estilo O-RAN | pacote `vektorran.oran`: relatórios KPM e controles RC inspirados na E2, RIC quase em tempo real, xApps por regras e por DRL (`XAppEnv` do Gymnasium), nó E2 por gNB opcional, políticas de conflito entre xApps; disponível no servidor MCP e na GUI | [O-RAN](specs/oran.pt.md), [Tutorial 17](tutorials/17-oran-xapp.pt.md) |
| Agregação de portadoras | até 15 portadoras componentes secundárias no enlace de descida, cada uma com sua perda de percurso, desvanecimento, CSI, OLLA, HARQ e escalonador | [Agregação de portadoras](specs/carrier_aggregation.pt.md) |
| Fatiamento da RAN | fatias no estilo S-NSSAI com cotas de PRB e um tipo de alocador entre fatias | [Fatiamento](specs/slicing.pt.md), [Tutorial 16](tutorials/16-slicing.pt.md) |
| Gerenciamento de feixes | conformação analógica de feixes em FR2: varredura de SSB, refinamento opcional por CSI-RS, relatos de L1-RSRP, recuperação de falha de feixe e o tipo `beam_scheduler` | [Gerenciamento de feixes](specs/beam_management.pt.md) |
| Validação | §7.8.2 do TR 38.901 contra as 24 campanhas do R1-165975 do 3GPP, eficiência espectral do IMT-2020 no enlace de descida e comparação com a 5G-LENA (ns-3) no cenário DenseA | [Validação](validation.pt.md), [IMT-2020](imt2020.pt.md), [5G-LENA](cross_sim_5glena.pt.md) |
| Velocidade para DRL | ambientes de treinamento paralelos (`make_vec_env`, `--n-envs`), desvanecimento em blocos opcional e um caminho padrão mais rápido com resultados idênticos bit a bit | [Desempenho](performance.pt.md) |
| GUI | inglês e português do Brasil (`vektor gui --lang pt`), um cartão de O-RAN e o registro do RIC | [Primeiros passos](getting-started.pt.md) |
| Normas | verificação de 83 itens contra as normas, 58 confirmados e 23 corrigidos | [Verificação das normas](standards_check.pt.md) |

### Mudanças de comportamento

* `pathloss` (tipos do TR 38.901): `o2i_sigma_from_lsp` passa a ter padrão `true`.
* A métrica `bler`, a recompensa `bler` e as estatísticas de RL contam os blocos de transporte de
  todas as tentativas de HARQ.
* O motor passa uma cópia do buffer de tráfego em `SlotContext.buffer_bits` e no relatório do slot.
* O macOS deixa de ser suportado e testado (só Linux e Windows).

### Problemas conhecidos

* Agregação de portadoras, fatiamento e gerenciamento de feixes valem só para o enlace de descida e
  ainda não podem ser combinados entre si.
* Comparação com a 5G-LENA: as medianas concordam dentro de 0,3–0,4 dB, mas 3,6–4,7 dB da
  diferença na cauda superior continuam sem explicação ([5G-LENA §6](cross_sim_5glena.pt.md)).
* Os itens da 0.1.0 ainda em aberto estão listados no CHANGELOG.

### Instalação

```bash
pip install "vektorran==0.2.0"
```

(ou `pip install "vektorran @ git+https://github.com/gtvkun/vektorran-open@v0.2.0"`)

### Como citar

DOI desta versão no Zenodo: [10.5281/zenodo.25702549](https://doi.org/10.5281/zenodo.25702549).

## 0.1.0 — 2026-12-23

Primeira versão pública.

### O que ela traz

| área | destaques | para saber mais |
|---|---|---|
| Canal | implantações UMa / UMi / RMa / InH do TR 38.901 e configurações predefinidas da ITU-R M.2412, LOS, perda de percurso, O2I, sombreamento correlacionado e LSPs acoplados, TDL / CDL-A..E e o canal de clusters completo do §7.5 | [Specs](specs/pathloss_los.pt.md), [Desvanecimento](specs/fading.pt.md) |
| PHY | CQI / MCS / TBS do TS 38.214, abstração de enlace MIESM / EESM, CSI com atraso, OLLA, HARQ do NR | [Abstração de enlace](specs/link_abstraction.pt.md), [CSI, HARQ, LA](specs/csi_harq_la.pt.md) |
| MAC | 15 escalonadores, do RR e PF às regras de QoS, MU-MIMO SUS, MILP por slot e os `score` / `weighted` para DRL | [Escalonadores](specs/schedulers.pt.md), [Tutorial 1](tutorials/01-compare-schedulers.pt.md) |
| MIMO | SU-MIMO com o codebook Tipo I (RI / PMI / CQI), MU-MIMO, receptores e precodificadores lineares | [Tutorial 5](tutorials/05-mimo.pt.md) |
| Enlace de subida (UL) e TDD | controle de potência do PUSCH, SINR de UL, CSI por SRS, BSR / SR, HARQ de UL, padrões FDD e TDD | [Uplink](specs/uplink.pt.md), [Tutorial 11](tutorials/11-uplink.pt.md) |
| Predição de CSI | tipo `csi_predictor` (último valor, linear, AR, Wiener, Kalman, GRU) e `csi/predictive` | [Predição de CSI](specs/csi_prediction.pt.md), [Tutorial 12](tutorials/12-csi-prediction.pt.md) |
| Kit de DRL | ambientes Gymnasium / PettingZoo, observações / ações / recompensas, `vektor new drl-scheduler`, avaliação comparativa (benchmark) v2 com referências de base e intervalos de confiança pareados, exportação ONNX | [Tutorial 8](tutorials/08-rl.pt.md), [Tutorial 10](tutorials/10-drl-from-scratch.pt.md), [Benchmark DRL](benchmark_drl.pt.md) |
| Clientes LLM | servidor MCP com workspace, orçamentos e sandbox em subprocesso | [Servidor MCP](mcp.pt.md), [Tutorial 9](tutorials/09-llm-mcp.pt.md) |
| 6G: RIS | superfícies inteligentes reconfiguráveis: caminho em cascata de campo distante, controle de fase (aleatório, alinhado, codebook, controlado por agente), ação de RL | [RIS](specs/ris.pt.md), [Tutorial 13](tutorials/13-ris.pt.md) |
| 6G: NTN | feixes de satélites LEO / GEO, canal TR 38.811, HARQ com K_offset, calibrado contra a TR 38.821 Tabela 6.1.1.2-1 | [NTN](specs/ntn.pt.md), [Tutorial 14](tutorials/14-ntn.pt.md) |
| Laços de projeto com LLM | `vektor llm evolve-scheduler` (estilo FunSearch) e `design-reward` (estilo Eureka), no sandbox | [Projeto com LLM](specs/llm_design.pt.md), [Tutorial 15](tutorials/15-llm-design.pt.md) |
| GUI | interface Panel: editor de cenários, execução ao vivo, comparações | [Primeiros passos](getting-started.pt.md) |
| Calibração e validação | TR 38.901 §7.8.1 (9 de 9 campanhas passam) e §7.8.2 contra o 3GPP R1-165975 | [Referência de calibração](calibration_reference.pt.md), [Validação](validation.pt.md) |

### Correções antes do lançamento

Uma revisão antes do lançamento corrigiu o contrato de alocação (verificação de `modcod` e TBS
em alocações externas e de DRL), o desvanecimento do UL em FDD e a temporização de HARQ e
CSI em TDD, o tratamento de ações de RL mantidas, o sandbox do MCP e o empacotamento (o modelo GRU
padrão agora é incluído no wheel). Os detalhes estão no CHANGELOG.

### Problemas conhecidos

* TR 38.901 §7.8.2: DS / ASA / ZSA não passam com os parâmetros padrão (explicado em
  [Validação §2.1](validation.pt.md)); as tabelas opcionais de 2016 com sombreamento independente passam em todas as métricas, exceto ZSA no UMi (marginal).
* A avaliação no sandbox dos laços de projeto com LLM ainda não funciona no macOS.
* Vários valores ainda estão marcados como *a confirmar* com as normas ([FAQ](faq.pt.md)).

### Instalação

```bash
pip install "vektorran @ git+https://github.com/gtvkun/vektorran-open@v0.1.0"
```

Depois que o pacote estiver no PyPI: `pip install vektorran` (extras:
`pip install "vektorran[rl,gui]"`).

### Como citar

Use os metadados do
[CITATION.cff](https://github.com/gtvkun/vektorran-open/blob/main/CITATION.cff); o DOI do Zenodo
desta versão será acrescentado aqui quando existir.
