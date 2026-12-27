# VektorRAN

<p>
  <a href="https://github.com/gtvkun/vektorran-open/actions/workflows/ci.yml"><img src="https://github.com/gtvkun/vektorran-open/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/gtvkun/vektorran-open/actions/workflows/docs.yml"><img src="https://github.com/gtvkun/vektorran-open/actions/workflows/docs.yml/badge.svg?branch=main" alt="docs"></a>
  <a href="https://github.com/gtvkun/vektorran-open/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-green" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue" alt="Python 3.10-3.13">
  <a href="https://github.com/gtvkun/vektorran-open"><img src="https://img.shields.io/badge/GitHub-gtvkun%2Fvektorran--open-black" alt="GitHub"></a>
  <a href="https://pypi.org/project/vektorran/"><img src="https://img.shields.io/pypi/v/vektorran" alt="PyPI"></a>
  <a href="https://doi.org/10.5281/zenodo.25565599"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25565599.svg" alt="DOI"></a>
</p>

!!! warning "Em construção"
    O VektorRAN ainda está em desenvolvimento (pré-alfa). APIs, valores padrão, resultados e
    documentação mudam com frequência, e vários modelos ainda estão sendo validados.

O VektorRAN é um **simulador em nível de sistema para redes de acesso por rádio 5G/6G**, de
código aberto (Apache-2.0) e escrito em Python. Foi feito para pesquisa em gerenciamento de
recursos de rádio, em especial **escalonamento** com métodos clássicos, com QoS, por otimização
e por aprendizado por reforço profundo.

* **Vetorizado.** Células, UEs e enlaces são colunas NumPy (estrutura de arrays). Cada modelo
  opera sobre todos os enlaces e RBs de uma vez.
* **Tudo é um componente do catálogo.** Cada componente tem uma *ficha* e *testes de
  contrato*. Componentes novos são derivados por herança (`vektor new ... --from ...`).
* **Cenários tipados e herdáveis.** Cenários são YAML validados pelo pydantic, e `extends:`
  permite que um cenário herde de outro.
* **Motor passo a passo.** Oferece `reset` / `step` / `run`, e `begin_slot` / `end_slot` para
  agentes de RL.
* **Reprodutível.** Cada finalidade tem seu próprio fluxo de números aleatórios; assim,
  escalonadores diferentes recebem os mesmos números aleatórios. Cada resultado guarda sua proveniência completa.

!!! warning "Pré-alfa"
    As APIs ainda podem mudar. O canal de larga escala passa na calibração TR 38.901 §7.8.1
    ([referência de calibração](calibration_reference.pt.md)). A calibração completa em nível de
    sistema está pendente. Os extras de RL, GUI e MCP estão em desenvolvimento ativo.

## Instalação

Python ≥ 3.10 (testado em 3.10–3.13, Linux / Windows).

```bash
pip install vektorran                 # só o núcleo
pip install "vektorran[rl,gui]"       # com extras
```

A versão de desenvolvimento se instala a partir do GitHub:
`pip install "vektorran @ git+https://github.com/gtvkun/vektorran-open"`.

| extra | acrescenta | para |
|---|---|---|
| *(núcleo)* | numpy, scipy, pydantic, pyyaml, rich, typer, xarray | simulador, CLI, catálogo, `csi_predictor/nn` (GRU em NumPy) |
| `rl` | gymnasium, pettingzoo, stable-baselines3, torch | ambientes Gymnasium / PettingZoo, `vektor rl` |
| `onnx` | onnx, onnxruntime | exportação ONNX e o escalonador `onnx` |
| `gui` | panel | `vektor gui` |
| `mcp` | mcp | `vektor mcp serve` (clientes LLM) |
| `optim` | cvxpy, highspy | escalonador de referência `optim_milp_slot` |
| `io` | pandas, pyarrow, h5netcdf | saída Parquet / NetCDF |
| `bler` | sionna | curvas de BLER em nível de enlace (pesado: TensorFlow) |
| `all` | todos os extras acima, exceto `bler` | |

Para desenvolver o próprio VektorRAN, veja o
[guia de contribuição](https://github.com/gtvkun/vektorran-open/blob/main/CONTRIBUTING.pt-BR.md).
O que mudou em cada versão está nas [notas de versão](release-notes.pt.md).

## Por onde começar

| Quero... | Vá para |
|---|---|
| instalar e executar um primeiro cenário | [Primeiros passos](getting-started.pt.md) |
| comparar escalonadores em um cenário 3GPP | [Tutorial 1](tutorials/01-compare-schedulers.pt.md) |
| montar meu próprio cenário | [Tutorial 2](tutorials/02-extend-scenario.pt.md) |
| escrever um escalonador novo | [Tutorial 3](tutorials/03-new-scheduler.pt.md), [Guia: adicionar um componente](howto/add-component.pt.md) |
| estudar QoS, MIMO ou mobilidade | [Tutoriais 4–6](tutorials/index.pt.md) |
| conferir os modelos contra o 3GPP | [Tutorial 7](tutorials/07-calibration.pt.md), [Referência de calibração](calibration_reference.pt.md) |
| treinar um escalonador DRL | [Tutorial 8](tutorials/08-rl.pt.md) |
| distribuir componentes no meu próprio pacote | [Guia: plugins](howto/plugins.pt.md) |
| analisar resultados | [Guia: análise com xarray](howto/analyze-results.pt.md) |
| saber o que está implementado e qual a velocidade | [Catálogo](catalog/index.md), [Desempenho (benchmarks)](benchmarks.pt.md), [FAQ](faq.pt.md) |

A concepção do projeto é descrita em [Arquitetura](ARCHITECTURE.pt.md) e [Interfaces](INTERFACES.pt.md). A seção
[Especificações](specs/antenna.pt.md) traz as notas de implementação norma por norma. Todo o site
está disponível em inglês e em português do Brasil (seletor de idioma no cabeçalho); o
[glossário](glossary.pt.md) lista os termos usados nos dois idiomas.
