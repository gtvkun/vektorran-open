# Tutorial 6 — Mobilidade e handover

**Objetivo:** simular a mobilidade em modo conectado com transferência (handover) por evento A3 e varrer o
time-to-trigger (TTT). O estudo mostra o compromisso clássico entre handovers pingue-pongue e
falhas de enlace de rádio.

**Script:** `examples/06_mobility_handover.py`

## 1. O cenário

O [`3gpp_uma_mobility`](../catalog/scenario__3gpp_uma_mobility.md) estende o `3gpp_uma` com:

* **mobility/linear**: linhas retas com wrap-around na borda do cluster, em três grupos de
  velocidade iguais de 30 / 60 / 120 km/h (o UE *u* está no grupo *u* mod 3);
* **LOS espacialmente consistente** (TR 38.901 §7.6.3.3), para que o estado de LOS não mude a
  cada atualização de larga escala enquanto os UEs se movem. Os parâmetros de larga escala são
  renovados quando um UE se deslocou `simulation.ls_update_distance_m`;
* **association/max_rsrp** e **handover/a3** (TS 38.331): filtro L3 (`filter_k` = 4),
  a3-Offset de 3 dB, histerese de 1 dB, TTT de 160 ms, atraso de relatório de 10 ms e de
  preparação de 30 ms, interrupção de 30 ms, e monitoramento do enlace de rádio com RLF
  (Qout −8 dB, Qin −6 dB, T310 1 s);
* **metric/handover** com taxa de HO, razão de pingue-pongue, taxa de RLF, contagens de
  too-late / too-early / wrong-cell (MRO), tempo interrompido e tempo de permanência, por
  grupo de velocidade.

## 2. Varra o TTT

```python
for ttt in [40, 160, 640]:
    sim = Simulator("3gpp_uma_mobility", seed=1, overrides={
        "deployment.params.n_rings": 1, "deployment.params.ue_per_cell": 5,
        "rrm.handover.params.ttt_ms": ttt})
    s = sim.run(4000).summary
    print(ttt, s["ho_rate_per_ue_per_s"], s["pingpong_ratio"], s["rlf_rate_per_ue_per_s"])
```

```bash
python examples/06_mobility_handover.py                         # TTT 40/160/640 ms, 4000 slots (2 s)
python examples/06_mobility_handover.py --ttt 0,80,320,1280 --a3-offset 2 --slots 10000
vektor sweep --scenario 3gpp_uma_mobility --grid rrm.handover.params.ttt_ms=40,160,640 \
    --set deployment.params.n_rings=1 --slots 4000 --seeds 3
```

Saída (7 sítios, 105 UEs, 2 s de tempo simulado, semente 1):

| TTT [ms] | HO /UE/s | razão de pingue-pongue | RLF /UE/s | fração interrompida | HO /UE/s a 30 km/h | HO /UE/s a 120 km/h | vazão média por UE [Mbit/s] |
|---|---|---|---|---|---|---|---|
| 40 | 0.167 | 0.114 | 0.000 | 0.009 | 0.071 | 0.214 | 5.287 |
| 160 | 0.133 | 0.071 | 0.000 | 0.008 | 0.071 | 0.171 | 5.251 |
| 640 | 0.090 | 0.000 | 0.005 | 0.004 | 0.057 | 0.157 | 5.229 |

Como esperado, um TTT maior dá menos handovers e elimina os pingue-pongues. Em 640 ms aparecem
as primeiras falhas de enlace de rádio, porque UEs rápidos fazem handover tarde demais. As
taxas de handover crescem com a velocidade.

!!! warning "Estatística"
    2 s com 105 UEs dão só cerca de 30 handovers no total. É suficiente para um tutorial, mas não para
    um artigo. Para estudos de MRO, use `--slots 20000` ou mais, várias sementes
    (`vektor sweep --seeds`) e o layout completo de 19 sítios. O cenário de mobilidade é simulado a cerca
    de 16 slots/s no layout de 57 células ([avaliações comparativas (benchmarks)](../benchmarks.pt.md)).

## 3. Suas próprias trajetórias

Troque `linear` por qualquer componente de mobilidade (`random_walk`, `random_direction`,
`gauss_markov`) ou reproduza um traço:

```yaml
mobility:
  name: trajectory
  params: {path: my_trace.csv}     # colunas t_s, ue, x_m, y_m[, z_m]; interpolação linear
```
