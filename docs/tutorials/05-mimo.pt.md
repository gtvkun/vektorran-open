# Tutorial 5 — Estudo de MIMO: SISO, SU-MIMO e MU-MIMO

**Objetivo:** quantificar os ganhos de conformação de feixe, de multiplexação espacial e de
multiusuário no leiaute 3GPP UMa. Coletar estatísticas próprias (camadas por UE, UEs
coescalonados por RB) com um observador.

**Script:** `examples/05_mimo_study.py`

## 1. O cenário MIMO

O [`3gpp_uma_mimo`](../catalog/scenario__3gpp_uma_mimo.md) estende o `3gpp_uma` com:

```yaml
carrier: {n_tx: 4, n_rx: 2}          # 4T2R: portas com polarização cruzada N1=2, N2=1 (TS 38.214 Tab. 5.2.2.2.1-2)
phy:
  max_layers: 2
  csi: {name: mimo, params: {period_slots: 10}}   # relatórios RI / PMI / CQI (atraso padrão de 4 ms)
  precoder: type1                                                 # codebook Tipo I de painel único
  mimo: {receiver: mmse}                                          # LMMSE (também zf, mrc)
channel:
  fading: {name: tdl, params: {top_k_cells: 3}}
```

O motor segue o caminho MIMO quando `phy.max_layers > 1` ou `n_tx`/`n_rx > 1`
(`phy.mimo.mode: auto`). O UE reporta posto, PMI e CQI com atraso. A gNB pré-codifica com o PMI
reportado, e a SINR pós-MMSE por camada passa pela abstração MIESM.

## 2. As variantes

| variante | como | o que isola |
|---|---|---|
| `siso` | `3gpp_uma` do catálogo | referência (1 porta) |
| `su_mimo_rank1` | `3gpp_uma_mimo` + `phy.max_layers: 1` | só o ganho de pré-codificação (conformação de feixe) e de combinação na recepção |
| `su_mimo` | `3gpp_uma_mimo` | + multiplexação espacial (posto ≤ 2) |
| `mu_mimo` | `3gpp_uma_mimo` + `mac.scheduler: mu_sus` | + coescalonamento de UEs com feixes PMI semiortogonais |

## 3. Um observador para estatísticas de MIMO

O `SlotReport` de cada slot contém `ue["layers"]`, `ue["scheduled"]`, `ue["n_rb"]` e
`cell["rb_used"]`. Um pequeno objeto chamável os acumula:

```python
class LayerStats:
    def __init__(self):
        self.layers = self.n_sched = self.rb_used = self.ue_rb = 0.0

    def __call__(self, report):
        sched = report.ue["scheduled"].astype(bool)
        self.layers += report.ue["layers"][sched].sum()
        self.n_sched += sched.sum()
        self.rb_used += report.cell["rb_used"].sum()
        self.ue_rb += report.ue["n_rb"].sum()

sim = Simulator("3gpp_uma_mimo", seed=1, overrides={"mac.scheduler": "mu_sus"})
stats = LayerStats()
sim.add_observer(stats)
res = sim.run(200)
```

## 4. Resultados

```bash
python examples/05_mimo_study.py               # 200 slots por variante
```

Saída (57 células, 570 UEs, buffer cheio, PF, 200 slots, semente 1):

| variante | vazão média por UE [Mbit/s] | vazão 5 % | vazão da célula [Mbit/s] | SINR efetiva [dB] | BLER | camadas / UE escalonado | UEs / RB usado | slots/s |
|---|---|---|---|---|---|---|---|---|
| siso | 3.503 | 0.434 | 35.03 | 11.9 | 0.080 | 1.00 | 1.00 | 15.2 |
| su_mimo_rank1 | 4.914 | 1.230 | 49.14 | 18.0 | 0.052 | 1.00 | 1.00 | 15.0 |
| su_mimo | 6.441 | 1.230 | 64.41 | 13.2 | 0.083 | 1.73 | 1.00 | 10.1 |
| mu_mimo | 6.292 | 1.122 | 62.92 | 11.8 | 0.089 | 1.67 | 1.11 | 7.9 |

Interpretação:

* A **pré-codificação de posto 1** com 4 portas e 2 antenas de recepção acrescenta cerca de
  6 dB de SINR efetiva. Isso resulta em +40 % de vazão média e quase 3× a vazão da borda da célula.
* **Posto 2**: um UE escalonado recebe em média 1,73 camadas, então o posto 2 é usado em cerca
  de 73 % das transmissões. Acrescenta mais +31 % de vazão média. A SINR por camada é menor
  que com posto 1, porque a potência e o canal são divididos entre as camadas.
* O **MU-MIMO** com SUS coescalona apenas cerca de 10 % de UEs extras por RB com 4 portas e UEs
  de 2 antenas. Neste cenário de buffer cheio, em que o posto 2 é frequente, ele não supera o SU-MIMO: a
  interferência extra entre usuários anula o ganho de multiplexação. O MU-MIMO passa a compensar com
  mais portas (`--set carrier.n_tx=32`), UEs de posto 1 ou um pré-codificador melhor
  (`phy.mimo.mu_precoder: rzf`).

São execuções com uma única semente e 0,1 s de tempo simulado: use-as como verificação de
consistência, não como resultado final.

## 5. Ajustes de custo e fidelidade

| ajuste | efeito |
|---|---|
| `channel.fading.params.top_k_cells` | enlaces detalhados (com desvanecimento, espaciais) por UE. 3 em vez de 8 é cerca de 1,5× mais rápido; o comentário do cenário documenta −0,15 dB de SINR efetiva |
| `phy.mimo.matrix_top_k` | enlaces com matriz de canal completa; os demais interferem como espacialmente brancos |
| `channel.fading.name: stochastic_38901` + `channel.shadowing: lsp_coupled` | canal MIMO nativo, com base em raios, do TR 38.901 §7.5 em vez do TDL com correlação de Kronecker (~1,5× mais lento) |
| `carrier.n_tx: 32` | 32 portas (N1 = 4, N2 = 4), ~4× mais lento |

Veja as [dicas de desempenho](../howto/performance.pt.md) para tempos medidos.
