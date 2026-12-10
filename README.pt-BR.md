<p align="center"><img src="docs/assets/logo.png" alt="VektorRAN" width="260"></p>

# VektorRAN (português)

> [!WARNING]
> **🚧 Em construção.** O VektorRAN ainda está em desenvolvimento (pré-alfa). APIs, padrões,
> resultados e documentação mudam com frequência, e vários modelos ainda estão sendo validados.
> Não use em resultados publicados sem conferir o [FAQ](docs/faq.md) (itens CONFERIR) e o
> estado da calibração.

[English](README.md) · [Documentação](docs/index.md)

O **VektorRAN** é um simulador de nível de sistema para redes de acesso por rádio 5G/6G. É
**open source** (Apache-2.0), **vetorizado** e escrito em Python puro, sem MATLAB. Foi feito
para pesquisa em gerenciamento de recursos de rádio, em especial **escalonadores** clássicos,
com QoS, por otimização e por **aprendizado por reforço profundo** (DDPG, TD3, SAC, PPO).
Esses escalonadores são avaliados em cenários multicelulares no estilo 3GPP (TR 38.901).

> **Situação: pré-alfa (0.1.0.dev0).** As APIs ainda podem mudar. O canal de grande escala
> passa na calibração TR 38.901 §7.8.1 contra o R1-165974. A calibração de sistema completa
> ainda está pendente.

## Instalação e primeiro uso

```bash
pip install "vektorran[rl,gui]"      # ou, a partir do clone: pip install -e ".[dev]"
vektor scenarios
vektor run 3gpp_uma --slots 300
vektor compare --scenario 3gpp_uma --schedulers round_robin,proportional_fair,max_ci --slots 200 --seeds 3
vektor new scheduler --from proportional_fair --name meu_escalonador --dir .
```

```python
from vektorran import Simulator
sim = Simulator("drl_small", seed=1)
ctx = sim.begin_slot()            # observação para o agente (SlotContext)
rel = sim.step(action=scores)     # escalonador `score`: PF modulado pelas notas do agente
```

## Conceitos principais

* **Catálogo de componentes.** Cada modelo (perda de percurso, desvanecimento, escalonador,
  tráfego, ...) é uma classe registrada. Ela tem uma ficha com parâmetros, unidades,
  referências e status, e passa por testes de contrato.
* **Herança.** Um componente novo herda de um existente (`vektor new ... --from ...`). Um
  cenário novo usa `extends:` e muda só o que for diferente.
* **Reprodutibilidade.** Há um fluxo aleatório por finalidade. Assim, todos os
  escalonadores veem o mesmo canal e o mesmo tráfego. Cada resultado guarda a configuração,
  as sementes e as versões.

## Documentação

A documentação pública está em inglês: [tutoriais](docs/tutorials/index.md),
[guias práticos](docs/howto/index.md), [FAQ](docs/faq.md) e o [catálogo](docs/catalog/index.md).
As especificações internas (`docs/specs/`) e a arquitetura (`docs/ARCHITECTURE.md`) estão em
português.

## Como citar e licença

Veja [CITATION.cff](CITATION.cff). A licença é Apache 2.0 ([LICENSE](LICENSE)). Para
contribuir, leia o [CONTRIBUTING.md](CONTRIBUTING.md). Em particular, a **regra de
clean-room** é obrigatória.
