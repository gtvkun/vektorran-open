# 13. Superfícies inteligentes reconfiguráveis (RIS)

Uma RIS é um painel passivo cujos elementos refletem a onda incidente com uma fase controlável. Este tutorial
acrescenta painéis RIS a uma rede UMa do TR 38.901 e compara as políticas de controle de fase. Ele mostra a lei `N²`
em nível de sistema e depois escreve uma política própria como plugin. A última parte deixa um agente de DRL
comandar as fases da RIS junto com o escalonador. O modelo, as equações, as hipóteses e a validação estão na
[spec](../specs/ris.pt.md).

## 1. Ligar a RIS em um cenário

A RIS é uma seção opcional do cenário. Sem ela, o motor executa o caminho original, inalterado (idêntico bit a bit). O cenário de
catálogo `6g_ris_uma` estende o `3gpp_uma` (21 setores, 210 UEs, 20 % internos) com um painel 32×32 por setor:

```yaml
extends: 3gpp_uma
deployment:
  params: {n_rings: 1, indoor_ratio: 0.2}
ris:
  auto:               # um painel por célula, relativo à sua direção de apontamento
    cells: all
    distance_m: 120   # no feixe principal vertical do painel da BS com tilt de 12°
    angle_deg: 40
    height_m: 5
    face_distance_m: 300
    n_h: 32
    n_v: 32           # espaçamento λ/2: 1,4 m × 1,4 m a 3,5 GHz
  control: aligned    # kind ris_control: random | aligned | codebook | external
  small_scale: rician # caminho RIS LOS-LOS determinístico (rician_k_db: null = K → ∞)
```

Painéis explícitos usam `ris.panels: [{position_m: [x, y, z], azimuth_deg, tilt_deg, n_h, n_v, cell}]`.

```bash
vektor run 6g_ris_uma --slots 300
vektor run 6g_ris_uma --slots 300 --set ris=null                 # mesma rede, sem RIS
vektor run 6g_ris_uma --slots 300 --set ris.control=codebook
vektor run 6g_ris_uma --slots 300 --set ris.phase_bits=1         # defasadores de 1 bit
```

## 2. Comparar as políticas

```python
import numpy as np
from vektorran.core.engine import Simulator

cases = {"no RIS": {"ris": None}, "random": {"ris.control": "random"},
         "codebook": {"ris.control": "codebook"}, "aligned": {},
         "aligned 1-bit": {"ris.phase_bits": 1}, "aligned 2-bit": {"ris.phase_bits": 2}}
for name, ov in cases.items():
    sim = Simulator("6g_ris_uma", seed=1, overrides={**ov, "simulation.n_slots": 300})
    gain = sim.ris.serving_gain_db() if sim.ris is not None else np.zeros(1)   # [U] dB no enlace servidor
    sim.run(300)
    s = sim.summary()
    print(f"{name:14s} p90 gain {np.percentile(gain, 90):4.1f} dB  mean {s['mean_ue_tput_mbps']:.2f}  "
          f"p5 {s['p5_ue_tput_mbps']:.2f}  p50 {s['p50_ue_tput_mbps']:.2f} Mbit/s")
```

| caso | ganho RIS p90 | média / p5 / p50 [Mbit/s] | SINR de banda larga mediana [dB] |
|---|---:|---|---:|
| sem RIS | — | 3,83 / 0,80 / 3,08 | 8,4 |
| `random` | 0,0 dB | 3,80 / 0,77 / 3,06 | 8,2 |
| `codebook` (melhor feixe) | 6,8 dB | 3,88 / 0,85 / 3,38 | 10,0 |
| `aligned`, 1 bit | 5,3 dB | 3,88 / 0,89 / 3,45 | 9,6 |
| `aligned`, 2 bits | 7,6 dB | 3,90 / 0,89 / 3,52 | 10,4 |
| `aligned` | 8,4 dB | 3,91 / 0,91 / 3,56 | 10,5 |

Três pontos se destacam:

- Uma superfície não configurada (`random`) espalha o sinal de toda célula com `E|AF|² ≈ N`. Ela acrescenta interferência,
  mas nenhum ganho coerente, e fica um pouco pior que sem RIS.
- O ganho beneficia os UEs perto dos painéis. Com o proportional fair, esses UEs precisam de menos RBs, então a mediana
  e o 5º percentil sobem mais que a média.
- `aligned` é um limite superior: CSI ideal e uma reconfiguração para cada UE atendido. Um livro-código DFT com
  treinamento de feixe perde cerca de 1,6 dB no p90, e defasadores de 1 bit perdem cerca de 3 dB, perto dos −3,9 dB
  teóricos sobre a parte coerente.

## 3. A lei N²

Com fases coerentes, a potência da RIS cresce como `N²`: +12 dB a cada vez que o lado do painel dobra. A razão
mediana entre a potência da RIS e a potência direta no enlace servidor dos UEs alvo mostra isso:

```python
for side in (8, 16, 32, 48):
    sim = Simulator("6g_ris_uma", seed=1, overrides={"ris.auto.n_h": side, "ris.auto.n_v": side})
    R, v = sim.ris, sim.ris.view()
    t = np.zeros(R.n_ues, bool)
    for p in range(len(R.panels)):
        t |= v.targets(p)
    u = np.flatnonzero(t)
    s = sim.ues.serving_cell[u]
    print(side * side, np.median(10 * np.log10(R.ris_lin[s, u] / R.direct_lin[s, u])))
```

| N | 64 | 256 | 1024 | 2304 |
|---|---:|---:|---:|---:|
| RIS / direto mediana [dB] | −24,5 | −12,4 | −0,4 | +6,6 |
| ganho p50 / p90 nos UEs alvo [dB] | 0,0 / 0,2 | 0,2 / 2,8 | 2,8 / 11,9 | 7,5 / 18,6 |

O passo é +12,0 dB a cada duplicação do lado, como previsto (+7,0 dB de 32² para 48², ou seja 40·log10(1,5)). Painéis
maiores têm uma distância de Fraunhofer `2D²/λ` maior: 88 m para 32×32 e 198 m para 48×48. O motor avisa quando
muitos UEs estão mais perto que isso, porque o modelo de campo distante então superestima o ganho (spec §3.5).

## 4. Escrever a sua própria política

Uma política é um componente do kind `ris_control`. Ela devolve um array de fases por painel: `[N]` para uma
configuração que todo UE vê, ou `[U, N]` para uma configuração por UE. Ela devolve `None` quando nada mudou. Aqui, um
feixe por painel aponta para o centroide dos seus UEs alvo:

```python
import numpy as np
from vektorran.core.registry import register
from vektorran.ris.control import RisControlBase
from vektorran.ris.geometry import steering


@register("ris_control", "centroid_beam", summary="One beam per panel towards the centroid of its target UEs.")
class CentroidBeam(RisControlBase):
    def configure(self, slot, view, rng):
        if view.version == self._version:  # geometria e células servidoras inalteradas: mantém as fases
            return None
        self._version = view.version
        out = []
        for p, pn in enumerate(view.panels):
            t = view.targets(p)
            if not t.any():
                out.append(np.zeros(pn.n_elements))
                continue
            d = view.ue_dir[p][t].mean(axis=0)
            b = steering((d / np.linalg.norm(d))[None, :], pn.elements_m, view.k)[0]
            a = view.incident(p)[view.controller[p]]
            out.append(-np.angle(a * b))  # coerente na direção do centroide
        return out
```

```bash
vektor test ris_control centroid_beam --plugin centroid_beam.py
vektor run 6g_ris_uma --plugin centroid_beam.py --set ris.control=centroid_beam --slots 300
```

Resultado: ganho p90 de 0,1 dB e média de 3,70 Mbit/s, ou seja *pior* que sem RIS. O feixe de um painel 32×32 tem
só alguns graus de largura. Um único feixe, portanto, quase não alcança os UEs espalhados pelo setor, e ainda acrescenta
interferência. São necessárias configurações por UE (compartilhamento de tempo) ou feixes mais largos (um subarranjo
menor, um livro-código de resolução mais grosseira). É esse tipo de compromisso que uma política aprendida pode explorar.

## 5. DRL: escalonar e apontar a RIS

`ris.control: external` deixa qualquer coisa fora do simulador definir as fases (`set_phases(panel, θ)`,
`set_beam(panel, index)`). Um comando vale a partir do próximo slot. A ação de RL `ris_phase` junta uma ação de
escalonamento e as fases da RIS da célula agente. O cenário de catálogo `6g_ris_drl` é o `drl_small` com uma RIS
16×16 na célula 0:

```python
import gymnasium as gym
import vektorran.rl  # registra VektorRAN/Scheduling-v0
from vektorran.rl.wrappers import FlattenDictAction

env = gym.make("VektorRAN/Scheduling-v0", scenario="6g_ris_drl", episode_slots=500, warmup_slots=50)
print(env.action_space)   # Dict('ris': Box(-1, 1, (1, 256)), 'sched': Box(-1, 1, (8,)))
obs, info = env.reset(seed=1)
obs, r, term, trunc, info = env.step(env.action_space.sample())

flat = FlattenDictAction(env)   # um Box(264,) para DDPG / TD3 / SAC (ação zero = PF + fases zero)
```

- `mode: phases` mapeia `a ∈ [−1, 1]` em `θ = π·a` por elemento.
- `mode: beam` (`MultiDiscrete`, um feixe DFT por painel) serve para DQN/PPO.
- `sched` é a ação `scores` que modula o PF, do [tutorial 10](10-drl-from-scratch.pt.md).

Dois pontos práticos:

- A ação de fase é grande (`N` por painel). Comece por uma ação de feixe, ou por uma parametrização de baixa
  dimensão (por exemplo, os dois ângulos de apontamento de um feixe) escrita como um componente de ação próprio.
- Cada comando faz o simulador recalcular as colunas da RIS. Prefira `decision_period > 1` para a parte RIS em
  treinamentos longos.

## 6. Limites

- Só campo distante, com CSI ideal para `aligned` / `codebook` e sem sobrecarga de sinalização de controle.
- Os caminhos direto e RIS são combinados em potência, o fator de arranjo é plano em frequência e não há múltiplas
  reflexões.
- No caminho MIMO, a RIS altera só a larga escala.

A lista completa e a tabela de validação estão na [spec](../specs/ris.pt.md#35-validade).
