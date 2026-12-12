# Perguntas frequentes

## Geral

**Para que serve o VektorRAN?**
Simulação de nível de sistema de redes 5G/6G multicelulares no enlace direto (downlink). O foco
é o gerenciamento de recursos de rádio, em especial escalonadores (clássicos, com QoS, por
otimização e por RL profundo), junto com os modelos de canal, abstração de PHY, tráfego e
mobilidade de que eles precisam. Não é um simulador de nível de enlace: não há forma de onda,
codificação ou detecção por símbolo. A PHY é abstraída por SINR efetiva e curvas de BLER.

**Preciso de MATLAB ou de um servidor de licenças?**
Não. É Python puro. O núcleo precisa só de NumPy, SciPy, pydantic, PyYAML, Typer e xarray.
Pacotes pesados (torch, Panel, CVXPY/HiGHS, Sionna, MCP) são extras opcionais.

**É rápido o suficiente?**
Uma rede TR 38.901 UMa com 57 células e 570 UEs, desvanecimento TDL, CQI/OLLA/HARQ e PF roda a
cerca de 16 slots/s em um núcleo de notebook. Cenários pequenos de RL rodam a 70–500 slots/s.
Veja os [benchmarks](benchmarks.md) e as [dicas de desempenho](howto/performance.md).

**Uplink? Sidelink? NTN?**
Ainda não. A versão 0.1 simula apenas o enlace direto. Contribuições são bem-vindas. O projeto
de componentes/interfaces ([Interfaces](INTERFACES.md)) é o ponto de partida.

**Quais versões do Python?**
3.10 em diante. A CI roda no Linux e no Windows.

## Uso

**Por que dois escalonadores recebem exatamente o mesmo canal?**
Por causa dos *números aleatórios comuns*: há um fluxo aleatório por finalidade, derivado da
semente mestra. Veja [reprodutibilidade](howto/reproducibility.md). Isso é proposital e torna as
comparações pareadas.

**De quantos slots e sementes eu preciso?**
Rode pelo menos algumas vezes `mac.tc_slots` (a janela de média do PF) para que as médias se
estabilizem. Use 5 ou mais sementes (sorteios) para estatísticas do percentil de 5 %.
`vektor compare --seeds N` reporta intervalos de confiança de 95 %.

**Como mudo um parâmetro sem escrever um YAML?**
Use `--set caminho=valor` na CLI ou `overrides={"caminho": valor}` no Python. Exemplo:
`--set mac.scheduler=mlwdf --set deployment.params.ue_per_cell=20`.

**O resumo mostra `nan`.**
Uma métrica não teve amostras. Por exemplo, `mean_time_of_stay_s` é `nan` quando não houve
handover, e os percentis de atraso são `nan` quando nenhum pacote foi entregue. Rode por mais
tempo ou carregue mais a rede.

**Posso conectar minha própria política treinada?**
Sim. Use os escalonadores `score` / `weighted` com `sim.step(action=...)`, ou monte uma
`Allocation` completa entre `begin_slot()` e `end_slot()`. Veja o [Tutorial 8](tutorials/08-rl.md).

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
do 3GPP R1-165974 nas 9 campanhas. Veja o [Tutorial 7](tutorials/07-calibration.md) e a
[referência de calibração](calibration_reference.md). A calibração completa do canal (§7.8.2) e
uma calibração de nível de sistema estão pendentes. Até lá, trate números absolutos de vazão
como indicativos. Comparações entre escalonadores no mesmo cenário são o uso pretendido.

**O que significa o `status` do componente?**
`experimental`: novo ou não totalmente testado. `tested`: passa em todos os testes de contrato
obrigatórios e nos testes unitários. `validated`: a concordância com uma referência publicada
foi documentada e revisada.

### Itens ainda a confirmar contra as normas ("CONFERIR")

As especificações de implementação (`docs/specs/`, escritas originalmente em português)
marcavam com **CONFERIR** cada valor escrito sem a norma exata em mãos. Os 83 itens foram
conferidos contra fontes primárias públicas: 54 confirmados, 20 corrigidos, 9 em aberto. A
tabela completa, com documento, versão, seção e as mudanças de código que implica, está em
[Conferência com as normas](standards_check.md). Os itens ainda em aberto são:

| especificação | item em aberto | motivo |
|---|---|---|
| link_abstraction | gap de implementação analítico (1 dB), offsets Δ(modcod), inclinação para blocos curtos, custo de geração das tabelas de BLER | empíricos; precisam das curvas de referência do Sionna |
| llm_mcp, rl | documento O-RAN para a temporização dos laços RT / near-RT / non-RT | os documentos do O-RAN WG1 exigem aceitar uma licença para baixar |
| pathloss_los | σ_SF da parte externa em enlaces O2I no modo só de larga escala | não especificado pelo TR 38.901 nem pelos TDocs de calibração |
| schedulers | valor padrão de ε do SUS (Yoo & Goldsmith 2006) | artigo sem acesso aberto; mantido como parâmetro ajustável |
| schedulers | NOMA FTPA α_F = 0,4 | sem valor padronizado |

Ajuda é muito bem-vinda aqui. Se você tem acesso aos documentos citados, abra uma issue com o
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
