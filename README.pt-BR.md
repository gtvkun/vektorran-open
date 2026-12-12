<p align="center"><img src="docs/assets/logo.png" alt="VektorRAN" width="260"></p>

# VektorRAN

> [!WARNING]
> **🚧 Em construção.** O VektorRAN ainda está em desenvolvimento (pré-alfa). APIs, padrões,
> resultados e documentação mudam com frequência, e vários modelos ainda estão sendo validados.
> Ainda não use o simulador em resultados publicados sem conferir o
> [FAQ](docs/faq.pt.md) (itens em aberto marcados CONFERIR) e o estado da calibração.

**Simulador de nível de sistema para redes de acesso por rádio 5G/6G, vetorizado, de código
aberto e em Python puro.** Foi feito para pesquisa em gerenciamento de recursos de rádio, em
especial **escalonadores**: clássicos, com QoS, baseados em otimização e por **aprendizado por
reforço profundo** (DDPG/TD3/SAC/PPO), todos avaliados em cenários multicelulares no estilo
3GPP. Sem MATLAB e sem servidor de licenças. O NumPy é a única dependência pesada.

[English](README.md) · [Documentação](docs/index.pt.md) · [Tutoriais](docs/tutorials/index.pt.md) · [Catálogo](docs/catalog/index.pt.md) · [Glossário](docs/glossary.pt.md)

> **Situação: pré-alfa (0.1.0.dev0).** As APIs ainda podem mudar. O canal de larga escala
> passa na calibração TR 38.901 §7.8.1 contra o R1-165974 do 3GPP (9 de 9 campanhas). A
> calibração completa de nível de sistema ainda não foi feita
> ([referência de calibração](docs/calibration_reference.md)).

## Por que o VektorRAN

* **Vetorizado.** Células, UEs e enlaces são colunas NumPy (estrutura de arrays). Cada modelo
  opera sobre todos os enlaces e RBs de uma vez, então uma rede TR 38.901 UMa com 57 células e
  570 UEs roda a cerca de 10–25 slots/s em um núcleo de notebook (veja os
  [benchmarks](docs/benchmarks.pt.md)).
* **Feito para pesquisa em escalonadores.** Cada slot expõe um `SlotContext` tipado (CSI, taxa
  por RB, vazão média EWMA, buffers, atraso HOL, QoS, estado do HARQ). Você pode devolver
  qualquer `Allocation`, ou passar só uma *ação* para os escalonadores `score` / `weighted`
  (PF modulado pelo agente). `begin_slot()` / `end_slot()` é o gancho para RL.
* **Catálogo e herança.** Cada modelo é um *componente* registrado, com uma ficha
  (parâmetros, unidades, referências, status) e *testes de contrato*. Um escalonador novo é
  escrito como subclasse de um existente (`vektor new scheduler --from proportional_fair`). Um
  cenário novo usa `extends:` sobre um cenário do catálogo e muda só o que for diferente.
* **Reprodutível.** Há um fluxo aleatório por finalidade, então todos os escalonadores veem a
  mesma implantação, o mesmo canal e o mesmo tráfego (números aleatórios comuns). Cada
  resultado guarda a configuração resolvida, as versões dos componentes, as sementes e o hash
  do git.
* **Clean-room e Apache-2.0.** É escrito a partir de documentos do 3GPP/ITU e da literatura.
  Cada fórmula cita sua fonte.

## Funcionalidades (implementadas)

| Área | Componentes |
|---|---|
| Implantação | TR 38.901 UMa / UMi / RMa / InH-Office (grade hexagonal com wrap-around, indoor/andares, O2I), presets ITU-R M.2412, PPP, posições explícitas |
| Canal | probabilidade de LOS do TR 38.901 (inclusive espacialmente consistente), perda de percurso (inclusive modelos opcionais), sombreamento espacialmente correlacionado e LSPs acoplados, TDL-A..E, CDL-A..E, modelo estocástico de clusters completo do §7.5, desvanecimento em bloco/plano |
| Antenas / MIMO | elemento e painel do 38.901 (tilt), SU-MIMO com o codebook Tipo I do TS 38.214 (RI/PMI/CQI), MU-MIMO (seleção de usuários SUS), pré-codificadores ZF / RZF / SVD, receptores LMMSE/ZF/MRC |
| PHY | tabelas CQI/MCS/TBS do TS 38.214, abstração de enlace MIESM/EESM com curvas de BLER, adaptação de enlace OLLA, HARQ do NR (chase/IR, atraso K1), CSI periódica e atrasada |
| Escalonadores MAC | 15 escalonadores, veja a tabela abaixo |
| Tráfego / QoS | buffer cheio, CBR, modelo FTP 3, VoIP, vídeo NGMN, XR (TR 38.838), misturas com 5QI (TS 23.501), RLC AM (ARQ), atrasos de pacote e PDB |
| Mobilidade / RRM | estática, linear, random walk/direction, Gauss-Markov, trajetórias em CSV, associação por máximo RSRP, handover A3 com filtro L3, TTT, estatísticas de RLF e MRO |
| Métricas / saída | vazão (média, 5 %, 50 %, 95 %), Jain, SINR, BLER, handover; saída xarray/NetCDF e Parquet com proveniência |
| Ferramentas | CLI `vektor` (run, compare com intervalos de confiança, sweep, new, test, catalog), testes de contrato, entry points de plugin |
| Extras | RL `[rl]` (ambientes Gymnasium / PettingZoo, treinamento SB3 via `vektor rl`, avaliação com ICs, datasets offline, exportação ONNX `[onnx]`), interface gráfica `[gui]` (`vektor gui`), servidor MCP para clientes LLM `[mcp]` (`vektor mcp serve`), escalonador MILP de referência `[optim]` |

### Escalonadores

| nome | regra | uso típico |
|---|---|---|
| `round_robin` | o UE elegível que espera há mais tempo recebe o slot | linha de base |
| `proportional_fair` | r / R̄ (expoentes α, β) | referência |
| `gpf`, `alpha_fair` | rᵅ / R̄ᵝ, gradiente da utilidade α-justa | compromisso de justiça |
| `max_ci` | taxa máxima | limite superior de vazão |
| `bet` | vazão igual às cegas (blind equal throughput) | justiça max-min |
| `mlwdf`, `exp_pf`, `exp_rule`, `log_rule` | regras de QoS sensíveis ao atraso | VoIP / vídeo |
| `fls` | escalonador em nível de quadro (cotas RT + PF) | QoS |
| `mu_sus` | seleção semiortogonal de usuários MU-MIMO sobre qualquer escalonador | MIMO |
| `optim_milp_slot` | MILP por slot (HiGHS), extra `[optim]` | referência de limite superior |
| `score` | PF modulado por notas externas por UE ou por (UE, RB) | **ação de DRL** (DDPG/TD3/SAC) |
| `weighted` | métrica log-linear de atributos com pesos externos | ajuste por DRL / LLM |

## Instalação

```bash
pip install vektorran                 # núcleo: numpy, scipy, pydantic, pyyaml, typer, xarray
pip install "vektorran[rl,gui]"       # + Gymnasium/PettingZoo/SB3/torch e a GUI em Panel
# extras: rl, onnx, gui, optim, mcp, io (pandas/pyarrow/h5netcdf), bler (sionna)
```

Para desenvolver o próprio VektorRAN (ele ainda não está no PyPI durante o pré-alfa, então use
um clone):

```bash
git clone https://github.com/gtvkun/vektorran-open && cd vektorran
pip install -e ".[dev]"
pytest -q -m "not slow" && ruff check .
```

Python ≥ 3.10.

## Início rápido em 30 segundos

```bash
vektor scenarios                                 # cenários embutidos
vektor run 3gpp_uma --slots 300                  # TR 38.901 UMa, 57 células, 570 UEs
vektor compare --scenario 3gpp_uma --schedulers round_robin,proportional_fair,max_ci --slots 200 --seeds 3
vektor new scheduler --from proportional_fair --name meu_escalonador --dir .
vektor rl train --scenario drl_fullbuffer --algo ddpg --steps 5000   # [rl]: DDPG vs RR/PF/Max C/I com ICs
vektor gui                                       # [gui]: interface no navegador
vektor mcp config                                # [mcp]: trecho de configuração para Claude Code / Desktop
```

```python
from vektorran import Simulator

sim = Simulator("3gpp_uma", seed=1, overrides={"mac.scheduler": "mlwdf"})
res = sim.run(300)                    # Results: .summary (dict), .dataset (xarray), .provenance
print(res.summary["mean_ue_tput_mbps"], res.summary["p5_ue_tput_mbps"])

# Gancho de DRL: observar, decidir, aplicar
sim = Simulator("drl_small")
ctx = sim.begin_slot()                # SlotContext: rate_rb_bps [U,B], avg_tput_bps [U], buffers, QoS...
report = sim.end_slot(sim.scheduler.allocate(ctx))   # ou: sim.step(action=scores)
```

Próximo passo: os [tutoriais](docs/tutorials/index.pt.md). Eles cobrem comparação de
escalonadores, extensão de um cenário, escrita de um escalonador, QoS, MIMO, mobilidade,
calibração, escalonadores com RL e assistentes LLM via MCP. Cada um tem um script executável em
[`examples/`](examples/).

## Documentação

A documentação é bilíngue (inglês e português do Brasil, com seletor de idioma no site).
`pip install -e ".[dev]" && mkdocs serve`, depois abra <http://127.0.0.1:8000> (português em
<http://127.0.0.1:8000/pt/>). As páginas principais são:
[primeiros passos](docs/getting-started.pt.md), [tutoriais](docs/tutorials/index.pt.md),
[guias práticos](docs/howto/index.pt.md), [extensão](docs/extending.pt.md),
[interfaces](docs/INTERFACES.pt.md), [catálogo](docs/catalog/index.pt.md), [FAQ](docs/faq.pt.md),
[glossário](docs/glossary.pt.md).

## Como citar

Se você usar o VektorRAN em trabalhos acadêmicos, cite-o. Os metadados estão em
[CITATION.cff](CITATION.cff), e o GitHub mostra um botão "Cite this repository".

```bibtex
@software{vektorran,
  title   = {VektorRAN: an open-source vectorized system-level simulator for 5G/6G RANs},
  author  = {Domingos, Gustavo and {The VektorRAN contributors}},
  year    = {2026},
  version = {0.1.0.dev0},
  url     = {https://github.com/gtvkun/vektorran-open},
  license = {Apache-2.0}
}
```

## Como contribuir

Contribuições são bem-vindas: componentes, cenários, dados de calibração e relatos de bugs.
Leia antes o [CONTRIBUTING.pt-BR.md](CONTRIBUTING.pt-BR.md), em especial a **regra de
clean-room**: implemente apenas a partir de normas e artigos, e nunca copie de simuladores com
licenças restritivas.

## Licença

Apache License 2.0. Veja [LICENSE](LICENSE) e [NOTICE](NOTICE).
