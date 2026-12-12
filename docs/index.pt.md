# VektorRAN

!!! warning "Em construção"
    O VektorRAN ainda está em desenvolvimento (pré-alfa). APIs, padrões, resultados e
    documentação mudam com frequência, e vários modelos ainda estão sendo validados.

O VektorRAN é um **simulador de nível de sistema para redes de acesso por rádio 5G/6G**, de
código aberto (Apache-2.0) e escrito em Python. Foi feito para pesquisa em gerenciamento de
recursos de rádio, em especial **escalonamento** com métodos clássicos, com QoS, por otimização
e por aprendizado por reforço profundo.

* **Vetorizado.** Células, UEs e enlaces são colunas NumPy (estrutura de arrays). Cada modelo
  opera sobre todos os enlaces e RBs de uma vez.
* **Tudo é um componente do catálogo.** Cada componente tem uma *ficha* e *testes de
  contrato*. Componentes novos são derivados por herança (`vektor new ... --from ...`).
* **Cenários tipados e herdáveis.** Cenários são YAML validados pelo pydantic, e `extends:`
  permite que um cenário herde de outro.
* **Motor passo a passo.** Tem `reset` / `step` / `run`, e `begin_slot` / `end_slot` para
  agentes de RL.
* **Reprodutível.** Há um fluxo aleatório por finalidade, então escalonadores diferentes veem
  os mesmos números aleatórios. Cada resultado guarda sua proveniência completa.

!!! warning "Pré-alfa"
    As APIs ainda podem mudar. O canal de larga escala passa na calibração TR 38.901 §7.8.1
    ([referência de calibração](calibration_reference.md)). A calibração completa de nível de
    sistema está pendente. Os extras de RL, GUI e MCP estão em desenvolvimento ativo.

## Por onde começar

| Quero... | Vá para |
|---|---|
| instalar e rodar um primeiro cenário | [Primeiros passos](getting-started.md) |
| comparar escalonadores em um cenário 3GPP | [Tutorial 1](tutorials/01-compare-schedulers.md) |
| montar meu próprio cenário | [Tutorial 2](tutorials/02-extend-scenario.md) |
| escrever um escalonador novo | [Tutorial 3](tutorials/03-new-scheduler.md), [Guia: adicionar um componente](howto/add-component.md) |
| estudar QoS, MIMO ou mobilidade | [Tutoriais 4–6](tutorials/index.md) |
| conferir os modelos contra o 3GPP | [Tutorial 7](tutorials/07-calibration.md), [Referência de calibração](calibration_reference.md) |
| treinar um escalonador DRL | [Tutorial 8](tutorials/08-rl.md) |
| distribuir componentes no meu próprio pacote | [Guia: plugins](howto/plugins.md) |
| analisar resultados | [Guia: análise com xarray](howto/analyze-results.md) |
| saber o que está implementado e qual a velocidade | [Catálogo](catalog/index.md), [Benchmarks](benchmarks.md), [FAQ](faq.md) |

O projeto é descrito em [Arquitetura](ARCHITECTURE.md) e [Interfaces](INTERFACES.md). A seção
[Especificações](specs/antenna.md) traz as notas de implementação norma por norma. Todo o site
está disponível em inglês e em português do Brasil (seletor de idioma no cabeçalho); o
[glossário](glossary.md) lista os termos usados nos dois idiomas.
