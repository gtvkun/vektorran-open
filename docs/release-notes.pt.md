# Notas de versão

Esta página resume cada versão. A lista completa de mudanças está no
[CHANGELOG](https://github.com/gtvkun/vektorran-open/blob/main/CHANGELOG.md) (em inglês), e os
pacotes ficam na página de [releases do GitHub](https://github.com/gtvkun/vektorran-open/releases).

!!! warning "Em desenvolvimento"
    O VektorRAN é pré-alfa. Até a 1.0, APIs, valores padrão e resultados podem mudar entre versões
    menores. Consulte o [FAQ](faq.pt.md) (itens ainda a confirmar com as normas) e o
    [relatório de validação](validation.pt.md) antes de confiar em um número.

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
