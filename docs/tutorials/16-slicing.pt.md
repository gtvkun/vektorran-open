# Tutorial 16 — Fatiamento de rede (slicing)

Este tutorial divide os PRBs de toda célula entre fatias de rede (*network slices*). Ele compara os alocadores entre
fatias, mede o isolamento e deixa um agente de RL escolher as frações das fatias. O modelo está descrito na
[spec de fatiamento](../specs/slicing.pt.md).

Tempo: cerca de 3 min (4 execuções de 600 slots + 9 execuções de 300 slots).

## 1. Um cenário com fatiamento

`slicing_embb_urllc` estende `drl_small` (21 células, 84 UEs, 24 PRB). Três quartos dos UEs geram tráfego eMBB FTP3
que sobrecarrega as células. O quarto restante gera um fluxo CBR do tipo URLLC: 200 B a cada 2 ms, 5QI 85, orçamento de
atraso de pacote de 5 ms. Cada grupo de tráfego tem a sua fatia:

```yaml
slicing:
  slices:
    - name: embb
      type: eMBB              # SST 1 (TS 23.501 Tabela 5.15.2.2-1)
      groups: [embb]          # grupo de tráfego do modelo mix
      min_ratio: 0.3          # rRMPolicyMinRatio da TS 28.541, como fração
      max_ratio: 1.0
      thpt_per_ue_bps: 2.0e6
    - name: urllc
      type: URLLC             # SST 2
      groups: [urllc]
      scheduler: mlwdf        # cada fatia tem o seu escalonador
      min_ratio: 0.3
      max_ratio: 0.7
      dedicated_ratio: 0.1    # nunca emprestado ao eMBB
      max_delay_ms: 5
      priority: 1
      weight: 2
  allocator: sla_dynamic
```

```bash
vektor run slicing_embb_urllc --slots 600
vektor run slicing_embb_urllc --slots 600 --set slicing.allocator=rrm_policy
vektor run slicing_embb_urllc --slots 600 --set slicing=null      # mesma rede, sem fatiamento
```

O resumo ganha um bloco de chaves por fatia: `slice_<nome>_tput_mbps`, `_prb_util`, `_quota_util`,
`_hol_delay_ms`, `_sla_violation_rate` e `_isolation`.

## 2. Compare os alocadores

```python
from vektorran.core.engine import Simulator

base = Simulator("slicing_embb_urllc", overrides={"simulation.n_slots": 1}).config.slicing
static = [s.model_dump(mode="json", exclude_none=True) for s in base.slices]
static[0]["share"], static[1]["share"] = 0.7, 0.3
cases = {"no slicing": {"slicing": None},
         "static 70/30": {"slicing.allocator": "static", "slicing.slices": static},
         "rrm_policy": {"slicing.allocator": "rrm_policy"},
         "sla_dynamic": {}}
for name, ov in cases.items():
    sim = Simulator("slicing_embb_urllc", seed=1, overrides={**ov, "simulation.n_slots": 600})
    sim.run(600)
    s, g = sim.summary(), sim.traffic.summary_by_group()
    print(name, round(s["sum_tput_mbps"], 1), g["urllc"]["delay_p95_s"], g["urllc"]["pdb_violation_ratio"],
          s.get("slice_urllc_isolation"))
```

| caso | vazão total [Mbit/s] | atraso URLLC médio / p95 [ms] | violações de PDB URLLC | fração de PRBs eMBB / URLLC | isolamento URLLC |
|---|---:|---|---:|---|---:|
| sem fatiamento | 244,2 | 1,55 / 6,00 | 15,1 % | — | — |
| `static` 70/30 | 203,6 | 1,80 / 5,50 | 14,5 % | 0,48 / 0,10 | 0,88 |
| `rrm_policy` | 221,4 | 1,71 / 5,00 | 12,6 % | 0,54 / 0,17 | 0,88 |
| `sla_dynamic` | 224,6 | 1,96 / 5,50 | 14,2 % | 0,55 / 0,16 | 0,89 |

A divisão rígida 70/30 desperdiça os PRBs de URLLC de que a fatia URLLC não precisa: ela usa 10 % dos PRBs de 30 %, e a
vazão total cai 17 %. `rrm_policy` e `sla_dynamic` emprestam esses PRBs ao eMBB e deixam ociosos só os 10 %
dedicados. Neste cenário, a maior parte das violações de atraso de URLLC vem de retransmissões HARQ e de erros de CSI,
não de falta de PRBs. Por isso o fatiamento muda pouco as violações de PDB, embora mude muito a divisão dos PRBs. O
isolamento abaixo de 1 para URLLC vem de retransmissões que esperam o próximo slot (§3 da spec).

## 3. Isolamento

Isolamento significa que uma fatia mantém a sua garantia qualquer que seja o comportamento das outras fatias. Em
`minimal` (21 células, 52 PRB, buffer cheio), o tenant *a* tem um UE por célula e o tenant *b* acrescenta cada vez
mais UEs:

```python
import numpy as np
from vektorran.core.engine import Simulator

for k in (1, 4, 9):
    ov = {"simulation.n_slots": 300, "deployment.params.ue_per_cell": k + 1}
    probe = Simulator("minimal", overrides=ov)
    serv = probe.ues.serving_cell
    a = sorted(int(np.flatnonzero(serv == c)[0]) for c in range(probe.info.n_cells) if (serv == c).any())
    for name, extra in {
        "plain": {},
        "static": {"slicing": {"slices": [{"name": "a", "ues": a, "share": 0.5}, {"name": "b", "share": 0.5}]}},
        "rrm": {"slicing": {"slices": [{"name": "a", "ues": a, "min_ratio": 0.5}, {"name": "b", "min_ratio": 0.3}],
                            "allocator": "rrm_policy"}},
    }.items():
        sim = Simulator("minimal", overrides={**ov, **extra})
        bits = np.zeros(sim.info.n_ues)
        sim.add_observer(lambda r: bits.__iadd__(r.ue["served_bits"]))
        sim.run(300)
        is_a = np.isin(np.arange(sim.info.n_ues), a)
        dur = 300 * sim.info.slot_duration_s
        print(k, name, bits[is_a].sum() / dur / 1e6, bits[~is_a].sum() / dur / 1e6)
```

| UEs de *b* por célula | *a* / *b* sem fatiamento [Mbit/s] | estático 50/50 | `rrm_policy` (mín 0,5 / 0,3) |
|---|---|---|---|
| 1 | 124,5 / 97,3 | 120,0 / 102,3 | 152,4 / 72,0 |
| 4 | 41,7 / 163,4 | 85,7 / 105,1 | 105,5 / 80,8 |
| 9 | 19,9 / 198,5 | 89,6 / 110,9 | 110,3 / 85,3 |

Sem fatiamento, o proportional fair dá ao tenant *a* cerca de `1/(k+1)` dos PRBs, então *a* perde 84 % da sua vazão
quando *b* cresce de 1 para 9 UEs por célula. Com fatiamento, *a* mantém os seus PRBs. As pequenas variações vêm das
posições dos UEs, que diferem entre as execuções. Com `rrm_policy`, os 20 % de PRBs fora dos dois mínimos são divididos
entre os dois tenants por `weight` (1:1 aqui), porque eles têm a mesma prioridade. Use `priority` ou `weight` para
mudar isso.

## 4. Um agente escolhe as frações

`drl_slicing` usa `slicing.allocator: external`. O agente da célula 0 produz um valor por fatia em [−1, 1]
(`action/slice_shares`), e as frações são `softmax(2·a)`. Ele observa uma matriz `[S, 8]` por fatia
(`observation/slice_features`). A sua recompensa é `slice_sla + 0.5·throughput`: `slice_sla` é a fração ponderada
das fatias ativas que cumprem o SLA. A ação é contínua, adequada a DDPG, TD3 ou SAC.

```python
import numpy as np
from vektorran.rl.core import SchedulingCore

core = SchedulingCore("drl_slicing", warmup_slots=50, episode_slots=200)
obs, _ = core.reset(seed=0)
for t in range(40):
    a = np.array([0.5, -0.5], dtype=np.float32)             # softmax([1, -1]): 88 % eMBB, 12 % URLLC
    obs, rew, done, info = core.step([a])
print(core.sim.scheduler.budget.quota[0], info["reward_terms"])   # [21 3] dos 24 PRB (URLLC ociosa: min_ratio vale só para fatias ativas)
```

Os termos da recompensa são somados sobre o `decision_period` de 5 slots, então `slice_sla` fica em [0, 5] aqui.

Com o ambiente Gymnasium (`pip install -e ".[rl]"`), você pode treinar nele qualquer agente do
[tutorial 8](08-rl.pt.md):

```bash
vektor rl train --scenario drl_slicing --algo ddpg --steps 5000 --out runs/ddpg-slicing
```

Um passo são 5 slots da rede de 21 células: cerca de 3 passos/s, então 5000 passos levam cerca de 30 min.

`SliceSharesAction.from_allocation` transforma os PRBs de uma alocação na ação correspondente. Você pode usá-la para
gravar conjuntos de dados de um alocador heurístico para RL offline ou clonagem de comportamento ([tutorial 8](08-rl.pt.md)).

## 5. O seu próprio alocador

Um alocador é um componente do kind `slice_allocator` com um método:

```python
import numpy as np
from vektorran.core.registry import register
from vektorran.slicing.allocators import SliceAllocatorBase
from vektorran.slicing.model import SliceBudget, quota_from_shares


@register("slice_allocator", "queue_share", status="experimental",
          summary="Shares in proportion to the queued bits of each slice.")
class QueueShare(SliceAllocatorBase):
    def budgets(self, slot, state, rng):
        q = np.minimum(state.demand_bits, 1e9) + 1.0
        quota = quota_from_shares(q / q.sum(axis=1, keepdims=True), state.n_rb)
        quota = self.feasible(state, quota)   # razões mín / máx / dedicada
        return SliceBudget(quota=quota, cap=self._caps(state, quota), dedicated=self._dedicated(state, quota))
```

Depois, `vektor test slice_allocator queue_share` executa os contratos `slice_budget_valid` e
`slice_budget_deterministic`, e `--set slicing.allocator=queue_share` o usa em qualquer cenário com fatiamento.
