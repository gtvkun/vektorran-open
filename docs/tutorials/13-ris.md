# 13. Reconfigurable intelligent surfaces (RIS)

A RIS is a passive panel whose elements reflect the incident wave with a controllable phase. This tutorial adds
RIS panels to a TR 38.901 UMa network and compares the phase-control policies. It shows the `N²` law at system
level, then writes a custom policy as a plugin. The last part lets a DRL agent drive the RIS phases together with
the scheduler. The model, equations, assumptions and validation are in the [spec](../specs/ris.md).

## 1. Turn RIS on in a scenario

The RIS is an optional scenario section. Without it, the engine runs the unchanged path (bit-exact). The catalog
scenario `6g_ris_uma` extends `3gpp_uma` (21 sectors, 210 UEs, 20 % indoor) with one 32×32 panel per sector:

```yaml
extends: 3gpp_uma
deployment:
  params: {n_rings: 1, indoor_ratio: 0.2}
ris:
  auto:               # one panel per cell, relative to its boresight
    cells: all
    distance_m: 120   # in the vertical main beam of the 12°-tilted BS panel
    angle_deg: 40
    height_m: 5
    face_distance_m: 300
    n_h: 32
    n_v: 32           # λ/2 spacing: 1.4 m × 1.4 m at 3.5 GHz
  control: aligned    # kind ris_control: random | aligned | codebook | external
  small_scale: rician # deterministic LOS-LOS RIS path (rician_k_db: null = K → ∞)
```

Explicit panels use `ris.panels: [{position_m: [x, y, z], azimuth_deg, tilt_deg, n_h, n_v, cell}]`.

```bash
vektor run 6g_ris_uma --slots 300
vektor run 6g_ris_uma --slots 300 --set ris=null                 # same network, no RIS
vektor run 6g_ris_uma --slots 300 --set ris.control=codebook
vektor run 6g_ris_uma --slots 300 --set ris.phase_bits=1         # 1-bit phase shifters
```

## 2. Compare the policies

```python
import numpy as np
from vektorran.core.engine import Simulator

cases = {"no RIS": {"ris": None}, "random": {"ris.control": "random"},
         "codebook": {"ris.control": "codebook"}, "aligned": {},
         "aligned 1-bit": {"ris.phase_bits": 1}, "aligned 2-bit": {"ris.phase_bits": 2}}
for name, ov in cases.items():
    sim = Simulator("6g_ris_uma", seed=1, overrides={**ov, "simulation.n_slots": 300})
    gain = sim.ris.serving_gain_db() if sim.ris is not None else np.zeros(1)   # [U] dB on the serving link
    sim.run(300)
    s = sim.summary()
    print(f"{name:14s} p90 gain {np.percentile(gain, 90):4.1f} dB  mean {s['mean_ue_tput_mbps']:.2f}  "
          f"p5 {s['p5_ue_tput_mbps']:.2f}  p50 {s['p50_ue_tput_mbps']:.2f} Mbit/s")
```

| case | p90 RIS gain | mean / p5 / p50 [Mbit/s] | median wideband SINR [dB] |
|---|---:|---|---:|
| no RIS | — | 3.83 / 0.80 / 3.08 | 8.4 |
| `random` | 0.0 dB | 3.80 / 0.77 / 3.06 | 8.2 |
| `codebook` (best beam) | 6.8 dB | 3.88 / 0.85 / 3.38 | 10.0 |
| `aligned`, 1 bit | 5.3 dB | 3.88 / 0.89 / 3.45 | 9.6 |
| `aligned`, 2 bits | 7.6 dB | 3.90 / 0.89 / 3.52 | 10.4 |
| `aligned` | 8.4 dB | 3.91 / 0.91 / 3.56 | 10.5 |

Three things stand out:

- A non-configured surface (`random`) scatters every cell's signal with `E|AF|² ≈ N`. It adds interference but no
  coherent gain, and does slightly worse than no RIS.
- The gain goes to the UEs near the panels. Through proportional fair, those UEs need fewer RBs, so the median and
  the 5th percentile rise more than the mean.
- `aligned` is an upper bound: ideal CSI, and a re-configuration for every served UE. A DFT codebook with beam
  training loses about 1.6 dB at p90, and 1-bit phase shifters lose about 3 dB, close to the theoretical −3.9 dB
  on the coherent part.

## 3. The N² law

With coherent phases, the RIS power grows as `N²`: +12 dB each time the panel side doubles. The median ratio of
the RIS power to the direct power on the serving link of the target UEs shows it:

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
| median RIS / direct [dB] | −24.5 | −12.4 | −0.4 | +6.6 |
| p50 / p90 gain on the target UEs [dB] | 0.0 / 0.2 | 0.2 / 2.8 | 2.8 / 11.9 | 7.5 / 18.6 |

The step is +12.0 dB per doubling of the side, as predicted (+7.0 dB from 32² to 48², i.e. 40·log10(1.5)).
Larger panels have a larger Fraunhofer distance `2D²/λ`: 88 m for 32×32 and 198 m for 48×48. The engine warns
when many UEs are closer than that, because the far-field model then over-estimates the gain (spec §3.5).

## 4. Write your own policy

A policy is a component of kind `ris_control`. It returns one phase array per panel: `[N]` for a configuration
that every UE sees, or `[U, N]` for one configuration per UE. It returns `None` when nothing changed. Here, one beam
per panel points at the centroid of its target UEs:

```python
import numpy as np
from vektorran.core.registry import register
from vektorran.ris.control import RisControlBase
from vektorran.ris.geometry import steering


@register("ris_control", "centroid_beam", summary="One beam per panel towards the centroid of its target UEs.")
class CentroidBeam(RisControlBase):
    def configure(self, slot, view, rng):
        if view.version == self._version:  # geometry and serving cells unchanged: keep the phases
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
            out.append(-np.angle(a * b))  # coherent towards the centroid direction
        return out
```

```bash
vektor test ris_control centroid_beam --plugin centroid_beam.py
vektor run 6g_ris_uma --plugin centroid_beam.py --set ris.control=centroid_beam --slots 300
```

Result: p90 gain 0.1 dB, mean 3.70 Mbit/s, which is *worse* than no RIS. The beam of a 32×32 panel is only a few
degrees wide. A single beam therefore reaches almost none of the UEs spread over the sector, and it still adds
interference. Per-UE configurations (time sharing) or wider beams (a smaller sub-array, a coarser codebook) are
needed. This is the kind of trade-off a learned policy can explore.

## 5. DRL: schedule and steer the RIS

`ris.control: external` lets anything outside the simulator set the phases (`set_phases(panel, θ)`,
`set_beam(panel, index)`). A command takes effect at the next slot. The RL action `ris_phase` wraps a scheduling
action and the RIS phases of the agent cell. The catalog scenario `6g_ris_drl` is `drl_small` with a 16×16 RIS in
cell 0:

```python
import gymnasium as gym
import vektorran.rl  # registers VektorRAN/Scheduling-v0
from vektorran.rl.wrappers import FlattenDictAction

env = gym.make("VektorRAN/Scheduling-v0", scenario="6g_ris_drl", episode_slots=500, warmup_slots=50)
print(env.action_space)   # Dict('ris': Box(-1, 1, (1, 256)), 'sched': Box(-1, 1, (8,)))
obs, info = env.reset(seed=1)
obs, r, term, trunc, info = env.step(env.action_space.sample())

flat = FlattenDictAction(env)   # one Box(264,) for DDPG / TD3 / SAC (zero action = PF + zero phases)
```

- `mode: phases` maps `a ∈ [−1, 1]` to `θ = π·a` per element.
- `mode: beam` (`MultiDiscrete`, one DFT beam per panel) suits DQN/PPO.
- `sched` is the PF-modulating `scores` action of [tutorial 10](10-drl-from-scratch.md).

Two practical points:

- The phase action is large (`N` per panel). Start from a beam action, or from a low-dimensional
  parametrization (for example, the two steering angles of a beam) written as your own action component.
- Each command makes the simulator recompute the RIS columns. Prefer `decision_period > 1` for the RIS part of
  long trainings.

## 6. Limits

- Far field only, with ideal CSI for `aligned` / `codebook` and no control-signalling overhead.
- The direct and RIS paths are combined in power, the array factor is frequency-flat, and there are no multiple
  bounces.
- In the MIMO path, the RIS changes the large scale only.

The full list and the validation table are in the [spec](../specs/ris.md#35-validity).
