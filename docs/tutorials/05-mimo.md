# Tutorial 5 — MIMO study: SISO, SU-MIMO and MU-MIMO

**Goal:** quantify the beamforming, spatial-multiplexing and multi-user gains on the 3GPP UMa
layout. Collect custom statistics (layers per UE, co-scheduled UEs per RB) with an
observer.

**Script:** `examples/05_mimo_study.py`

## 1. The MIMO scenario

[`3gpp_uma_mimo`](../catalog/scenario__3gpp_uma_mimo.md) extends `3gpp_uma` with:

```yaml
carrier: {n_tx: 4, n_rx: 2}          # 4T2R: N1=2, N2=1 cross-polarized ports (TS 38.214 Tab. 5.2.2.2.1-2)
phy:
  max_layers: 2
  csi: {name: mimo, params: {period_slots: 10}}   # RI / PMI / CQI reports (delay 4 ms default)
  precoder: type1                                                 # Type I single-panel codebook
  mimo: {receiver: mmse}                                          # LMMSE (also zf, mrc)
channel:
  fading: {name: tdl, params: {top_k_cells: 3}}
```

The engine follows the MIMO path when `phy.max_layers > 1` or `n_tx`/`n_rx > 1`
(`phy.mimo.mode: auto`). The UE reports rank, PMI and CQI with delay. The gNB precodes with
the reported PMI, and the per-layer post-MMSE SINR goes through the MIESM abstraction.

## 2. The variants

| variant | how | what it isolates |
|---|---|---|
| `siso` | catalog `3gpp_uma` | baseline (1 port) |
| `su_mimo_rank1` | `3gpp_uma_mimo` + `phy.max_layers: 1` | precoding (beamforming) and receive-combining gain only |
| `su_mimo` | `3gpp_uma_mimo` | + spatial multiplexing (rank ≤ 2) |
| `mu_mimo` | `3gpp_uma_mimo` + `mac.scheduler: mu_sus` | + co-scheduling of UEs with semi-orthogonal PMI beams |

## 3. An observer for MIMO statistics

The `SlotReport` of every slot contains `ue["layers"]`, `ue["scheduled"]`, `ue["n_rb"]` and
`cell["rb_used"]`. A small callable accumulates them:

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

## 4. Results

```bash
python examples/05_mimo_study.py               # 200 slots per variant
```

Output (57 cells, 570 UEs, full buffer, PF, 200 slots, seed 1):

| variant | mean UE tput [Mbit/s] | 5 % UE tput | cell tput [Mbit/s] | eff. SINR [dB] | BLER | layers / scheduled UE | UEs / used RB | slots/s |
|---|---|---|---|---|---|---|---|---|
| siso | 3.503 | 0.434 | 35.03 | 11.9 | 0.080 | 1.00 | 1.00 | 15.2 |
| su_mimo_rank1 | 4.914 | 1.230 | 49.14 | 18.0 | 0.052 | 1.00 | 1.00 | 15.0 |
| su_mimo | 6.441 | 1.230 | 64.41 | 13.2 | 0.083 | 1.73 | 1.00 | 10.1 |
| mu_mimo | 6.292 | 1.122 | 62.92 | 11.8 | 0.089 | 1.67 | 1.11 | 7.9 |

How to read it:

* **Rank-1 precoding** with 4 ports and 2 receive antennas adds about 6 dB of effective
  SINR. That gives +40 % mean throughput and almost 3× the cell-edge throughput.
* **Rank 2**: a scheduled UE gets 1.73 layers on average, so rank 2 is used in about 73 %
  of the transmissions. It adds another +31 % in mean throughput. The per-layer SINR is lower than with rank 1,
  because power and the channel are shared between layers.
* **MU-MIMO** with SUS co-schedules only about 10 % extra UEs per RB with 4 ports and
  2-antenna UEs. In this full-buffer, rank-2-heavy setting, it does not beat SU-MIMO: the
  extra inter-user interference cancels the multiplexing gain. MU-MIMO pays off with more
  ports (`--set carrier.n_tx=32`), rank-1 UEs, or a better precoder
  (`phy.mimo.mu_precoder: rzf`).

These are single-seed, 0.1 s runs: use them as a sanity check, not as a result.

## 5. Cost and fidelity knobs

| knob | effect |
|---|---|
| `channel.fading.params.top_k_cells` | detailed (faded, spatial) links per UE. 3 instead of 8 is about 1.5× faster; the scenario comment documents −0.15 dB effective SINR |
| `phy.mimo.matrix_top_k` | links with a full channel matrix; the others interfere as spatially white |
| `channel.fading.name: stochastic_38901` + `channel.shadowing: lsp_coupled` | native ray-based TR 38.901 §7.5 MIMO channel instead of the Kronecker-correlated TDL fallback (~1.5× slower) |
| `carrier.n_tx: 32` | 32 ports (N1 = 4, N2 = 4), ~4× slower |

See [performance tips](../howto/performance.md) for measured timings.
