# Perguntas frequentes

## Geral

**Para que serve o VektorRAN?**
Simulação em nível de sistema de redes 5G/6G multicelulares, no enlace de descida (DL) e no de subida (UL). O foco
é o gerenciamento de recursos de rádio, em especial escalonadores (clássicos, com QoS, por
otimização e por aprendizado por reforço profundo), junto com os modelos de canal, abstração de PHY, tráfego e
mobilidade de que eles precisam. Não é um simulador em nível de enlace: não modela forma de onda,
codificação nem detecção símbolo a símbolo. A PHY é abstraída por SINR efetiva e curvas de BLER.

**Preciso de MATLAB ou de um servidor de licenças?**
Não. É Python puro. O núcleo precisa só de NumPy, SciPy, pydantic, PyYAML, Typer e xarray.
Pacotes pesados (torch, Panel, CVXPY/HiGHS, Sionna, MCP) são extras opcionais.

**É rápido o suficiente?**
Uma rede TR 38.901 UMa com 57 células e 570 UEs, desvanecimento TDL, CQI/OLLA/HARQ e PF é
simulada a cerca de 16 slots/s em um núcleo de notebook. Cenários pequenos de RL atingem 70–500 slots/s.
Veja as [avaliações comparativas (benchmarks)](benchmarks.pt.md) e as [dicas de desempenho](howto/performance.pt.md).

**Enlace de subida (UL)? Sidelink? NTN?**
O enlace de subida (PUSCH com controle de potência, CSI por SRS, BSR/SR, HARQ de UL, FDD e TDD) é
suportado: veja o [Tutorial 11](tutorials/11-uplink.pt.md). Redes não terrestres (NTN) também: veja o
[Tutorial 14](tutorials/14-ntn.pt.md). O sidelink ainda não está disponível. Contribuições são bem-vindas.
O desenho de componentes e interfaces ([Interfaces](INTERFACES.pt.md)) é o ponto de partida.

**Quais versões do Python?**
3.10 em diante. A integração contínua (CI) é executada no Linux e no Windows.

## Uso

**Por que dois escalonadores recebem exatamente o mesmo canal?**
Por causa dos *números aleatórios comuns*: há um fluxo aleatório por finalidade, derivado da
semente mestra. Veja [reprodutibilidade](howto/reproducibility.pt.md). Isso é proposital e torna as
comparações pareadas.

**De quantos slots e sementes eu preciso?**
Simule por pelo menos algumas vezes `mac.tc_slots` (a janela de média do PF), para que as médias
se estabilizem. Use 5 ou mais sementes (realizações) para estatísticas do percentil de 5 %.
`vektor compare --seeds N` informa intervalos de confiança de 95 %.

**Como mudo um parâmetro sem escrever um YAML?**
Use `--set caminho=valor` na CLI ou `overrides={"caminho": valor}` no Python. Exemplo:
`--set mac.scheduler=mlwdf --set deployment.params.ue_per_cell=20`.

**O resumo mostra `nan`.**
Uma métrica não teve amostras. Por exemplo, `mean_time_of_stay_s` é `nan` quando não houve
handover, e os percentis de atraso são `nan` quando nenhum pacote foi entregue. Simule por mais
tempo ou aumente a carga da rede.

**Posso conectar minha própria política treinada?**
Sim. Use os escalonadores `score` / `weighted` com `sim.step(action=...)`, ou monte uma
`Allocation` completa entre `begin_slot()` e `end_slot()`. Veja o [Tutorial 8](tutorials/08-rl.pt.md).

## Conformidade com as normas

**Quais normas estão implementadas?**
Cada ficha de componente lista suas referências com seção, equação e tabela (veja o
[catálogo](catalog/index.md)). As principais são:

| área | documentos |
|---|---|
| implantação, LOS, perda de percurso, O2I, sombreamento, desvanecimento rápido, antenas | 3GPP TR 38.901 (V17) §7.2–7.8, TR 36.873 (alturas dos UEs), ITU-R M.2412 (ambientes de teste IMT-2020) |
| numerologia, largura de banda / N_RB | TS 38.211 §4, TS 38.101-1 Tabela 5.3.2-1 |
| CQI / MCS / TBS, CSI, codebooks | TS 38.214 §5.1.3, §5.2.2 (Tipo I, painel único) |
| temporização do HARQ, medição e handover | TS 38.213 §9.2.3, TS 38.331 (A3, filtragem L3, temporizadores de RLF), TS 38.133 |
| QoS, tráfego | TS 23.501 Tabela 5.7.4-1 (5QI), modelos de tráfego TR 36.814 / TR 38.838 / NGMN, TS 38.322 (RLC AM) |
| abstração de enlace | MIESM/EESM da literatura aberta, curvas de BLER geradas pelos nossos próprios scripts |

**Está calibrado?**
O canal de larga escala (TR 38.901 §7.8.1) passa na comparação com a referência de 21 empresas
do 3GPP R1-165974 nas 9 campanhas. Veja o [Tutorial 7](tutorials/07-calibration.pt.md) e a
[referência de calibração](calibration_reference.pt.md). A calibração completa do canal (§7.8.2) e
uma calibração em nível de sistema estão pendentes. Até lá, trate números absolutos de vazão
como indicativos. Comparações entre escalonadores no mesmo cenário são o uso pretendido.

**O que significa o `status` do componente?**
`experimental`: novo ou não totalmente testado. `tested`: passa em todos os testes de contrato
obrigatórios e nos testes unitários. `validated`: a concordância com uma referência publicada
foi documentada e revisada.

### Itens conferidos contra as normas ("CONFERIR")

As especificações de implementação (`docs/specs/`, escritas originalmente em português)
marcavam com **CONFERIR** cada valor escrito sem a norma exata em mãos. Os 83 itens foram
conferidos contra fontes primárias públicas: 58 confirmados, 23 corrigidos, 2 em aberto. A
tabela completa, com documento, versão, seção e as mudanças de código que implica, está em
[Conferência com as normas](standards_check.pt.md).

Os últimos itens resolvidos e o resultado de cada um:

| especificação | item | resultado | evidência |
|---|---|---|---|
| link_abstraction | gap de implementação analítico (1 dB), offsets Δ(modcod), inclinação para blocos curtos, custo das tabelas de BLER | 1 dB confirmado (Δ ajustado médio de 0,96 dB, erro de ±0,28 dB em BLER 10 %); sem necessidade de tabela Δ(modcod); a curva analítica é um pouco *mais íngreme* que o LDPC real (≤ 0,3 dB em BLER 1 %); um curveset Sionna completo custa ≈ 7·10⁴ CPU-horas (8,9 µs medidos por bit codificado); taxas abaixo de 251/1024 não validadas | 28 casos LDPC do NR simulados com o Sionna 2.2.1, [link_abstraction §6.5](specs/link_abstraction.pt.md) |
| pathloss_los | σ_SF de enlaces O2I no modo só de larga escala | valor O2I da Tab. 7.5-6 (7 dB UMa/UMi, 8 dB RMa) em todos os modos | TR 38.901 V17.0.0 §7.4.3.1, Tab. 7.4.3-3, 7.5-6; [pathloss_los §4.11](specs/pathloss_los.pt.md) |
| schedulers | valor padrão de ε do SUS | 0,4, ajustável (sem valor padronizado) | `validation/sus_epsilon_study.py`; [schedulers §5](specs/schedulers.pt.md) |
| schedulers | α_F do FTPA do NOMA | 0,4, ajustável (sem valor padronizado) | `validation/noma_ftpa_study.py`; [schedulers §6](specs/schedulers.pt.md) |

Ainda em aberto: o documento O-RAN para a temporização dos laços RT / near-RT / non-RT (llm_mcp,
rl). Os documentos do O-RAN WG1 exigem aceitar uma licença para baixar, e o projeto não os
baixou; os valores em uso vêm de fontes secundárias.

Contribuições são muito bem-vindas neste ponto. Se você tem acesso aos documentos citados, abra uma issue com o
modelo "Standards conformance". Informe o documento, a versão, a seção e o valor correto.

## Projeto

**O que significa "clean-room" aqui?**
O VektorRAN é escrito apenas a partir de normas e artigos públicos. Código, identificadores,
tabelas ou dados de simuladores com licenças restritivas nunca são copiados nem
transliterados. Veja o `CONTRIBUTING.md`.

**Como cito o projeto?**
Veja o [CITATION.cff](https://github.com/gtvkun/vektorran-open/blob/main/CITATION.cff) ou o README.

**Como relato um bug ou proponho um componente?**
Abra uma issue no GitHub com um dos modelos (bug, funcionalidade, componente novo, conformidade
com as normas).
