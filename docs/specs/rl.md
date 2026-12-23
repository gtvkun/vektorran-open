# Spec: Reinforcement Learning environment (`rl/`, extra `[rl]`)

> Kinds: `action`, `observation`, `reward` (pluggable blocks) + the environments
> `VektorRanEnv` (Gymnasium) and `VektorRanParallelEnv` (PettingZoo). Main audience:
> research on **DRL schedulers** (DDPG, TD3, SAC, PPO, DQN, GNN, offline RL).
> Dependencies: `schedulers.md` (the environment reuses `MetricScheduler` to materialize actions),
> `traffic_qos.md`, `csi_harq_la.md`.

## 1. Design principles
1. **step = slot** (TTI) by default; `decision_period` > 1 allows slower decisions
   (the action is held and the "materializing" scheduler runs at every slot).
2. The agent's action **never** bypasses the physical/MAC rules: it goes through the `MetricScheduler` base
   (eligibility, HARQ, buffer, MCS by LA). Invalid actions are corrected by a mask.
3. Observation = what the gNB knows (delayed CSI, queues, HARQ) — never the true channel
   (except `obs_oracle=true`, explicitly marked for bound studies).
4. Common random numbers: channel/traffic/decoding independent of the actions (ARCHITECTURE §5);
   two policies evaluated with the same seed see the same channels and arrivals.
5. Everything in fixed shapes with padding: `U_max` (UEs per cell) and `B` (logical RBs), with masks.

## 2. Gymnasium environment (`VektorRanEnv`)

```python
env = gymnasium.make("VektorRan-v0", scenario="bench_fullbuffer_7",
                     action="scores", observation="ue_features", reward="pf_utility",
                     agent_cells=[0], decision_period=1, episode_slots=1000, warmup_slots=200)
obs, info = env.reset(seed=123)
obs, reward, terminated, truncated, info = env.step(action)
```

| Aspect | Specification |
|---|---|
| `reset(seed, options)` | recreates the `Simulator` with `seed` (root SeedSequence); `options["scenario_overrides"]` allows domain randomization; runs `warmup_slots` with the default scheduler (`warmup_scheduler="pf"`) to fill queues/averages; returns the obs of the 1st decision slot; with `reset_cache` a repeated seed is restored from a post-warm-up snapshot (§2.3) |
| `step(a)` | applies `a` to the `agent_cells` cells (the others use `default_scheduler`), advances `decision_period` slots (steps 1–10 of the slot), accumulates the reward (sum, or mean with `reward_aggregation="mean"`; §2.1), returns the obs of the next slot |
| Episode | `episode_slots` (default 1000); `terminated=False` always (continuing task); `truncated=True` at the end. Correct bootstrapping requires the agent to treat truncation ≠ termination (Gymnasium ≥ 0.26 API) |
| `info` | `action_mask`, `reward_terms` (dict), `reward_vec` (np.ndarray, multi-objective), `costs` (CMDP), `invalid_actions` (count), `rb_owner`, `t`, `slot`, `slot_type`, `ue_ids`, `skipped_slots` (§2.1–2.2) |
| Centralized multi-cell agent | `agent_cells="all"`: obs/action concatenated per cell (extra dim. `C_a` in front) |
| Spaces | always `gymnasium.spaces` with `dtype=float32` (Box) / `int64` (Discrete/MultiDiscrete) |
| Check | `gymnasium.utils.env_checker.check_env(env)` must pass (CI test) |

### 2.1 UE slots and held actions (`ue_slots`, `decision_period > 1`)
- **Slot assignment** (`ue_slots`): `"sorted"` (default) puts the UEs of the cell in the first
  slots by global UE index — when a UE enters or leaves, the UEs of larger index shift by one
  slot. `"persistent"`: a UE keeps its slot while it stays in the cell; a freed slot becomes
  padding and is reused by the next UE that enters (lowest free slot, newcomers by global
  index); valid slots are then not necessarily a prefix (use the `valid` column / mask).
  UEs beyond `U_max` always get the neutral action. `info["ue_ids"]` gives the global UE of
  every slot of the next observation (`-1` = padding). For policies invariant to the UE
  order, use `graph` or `ue_rb_tensor` with a permutation-equivariant network (shared per-UE
  encoder + pooling/attention): the slot order then carries no information.
- **Held action = identity, not position.** With `decision_period = K > 1` the action chosen
  at slot `t` is applied at slots `t … t+K−1` to the UEs that held each slot at `t`
  (`vektorran.rl.view.hold_view`). A UE that leaves the cell mid-period (handover,
  re-association) drops out: its action row is ignored. A UE that enters mid-period gets the
  neutral action (as a UE beyond `U_max`) until the next decision gives it a slot. The
  materializer still runs at every slot with the current association.
- **Aggregation over the period**: the reward is the **sum** of the per-slot rewards
  (`reward_aggregation="mean"`: their mean, so its scale does not depend on `K`); the costs
  (`info["costs"]`, CMDP) are always the **mean** per slot, so a constraint threshold does not
  depend on `K`. `reward_vec` follows the reward.

### 2.2 TDD slots and episode semantics
- **TDD** (`uplink.duplex`): with `skip_non_dl=True` (default) the slots without DL (`U`) are
  simulated between decisions with an empty DL allocation (as `Simulator.step`); they are not
  observed and not rewarded, but they count in the episode statistics (wall-clock throughput).
  `t`, `decision_period` and `episode_slots` count **controlled** slots only;
  `info["skipped_slots"]` gives how many were skipped. `info["slot_type"]` is the duplex type
  of the next decision slot (`D`, `S`, `U`, `F` = FDD); `ue_features(slot_type=True)` adds it
  as a column (D/F = 1, S = 0.5, U = 0). With `skip_non_dl=False` the agent also acts in `U`
  slots, where the engine discards the DL allocation. With `link: ul` no slot is skipped.
- **Termination**: `terminated` is always `False` (continuing task: queues and channels do not
  end); `truncated=True` after `episode_slots` controlled slots. Bootstrap through truncation.
- **Warm-up**: `warmup_policy=None` (default) runs `warmup_slots` with the configured
  scheduler; `"neutral"` or a callable `(obs_list, info) -> actions` (also
  `reset(options={"warmup_policy": ...})`) runs the warm-up as agent decisions that count
  neither in `t` nor in the episode statistics.

### 2.2.1 Non-agent cells (`cells=` of the configured scheduler)
The cells outside `agent_cells` keep the configured scheduler, called as
`allocate(ctx, cells=<non-agent mask>)` (`MetricScheduler` and subclasses; schedulers without the
argument, e.g. `mu_sus`, get a full `allocate(ctx)`). The agent cells are therefore not scheduled
twice: no phantom link adaptation, OLLA `last_mcs` update or stateful `post_allocate` for rows that
the materializer overwrites. `step_scheduler` calls its scheduler with the agent-cell mask in the
same way. **Results changed** with respect to the versions that ran the full base allocation
(stateful link adaptation in the agent cells no longer sees that allocation); the neutral action
still reproduces a PF simulation bit-exactly (tested).

### 2.3 Fast resets: post-warm-up snapshots (`reset_cache`)
A cold `reset(seed)` rebuilds every component (deployment, shadowing maps, fading) and runs the
warm-up: about 2 s on `drl_small`, against ~15 ms per step. `reset_cache=N` keeps the state right
after the warm-up of the last `N` seeds (`copy.deepcopy` of the simulator, the RL components and
the episode statistics; LRU). A later `reset` with one of those seeds (and the same scenario
overrides and non-callable `warmup_policy`) restores a copy instead: **the episode is identical**
to the one of a cold reset (observations, rewards, allocations, metrics; tested). Use it where
seeds repeat:

* **evaluation** — every policy/baseline runs on the same seeds (`reset_cache=len(seeds)`);
* **validation during training** — the scaffold's `train.py` sets it on the validation env;
* **training on a seed pool** — `SeedCycle(env, seeds)` (or `train.py --seed-pool N`) cycles a
  fixed list of training seeds; every reset after the first round is a restore.

Costs and caveats: memory (≈ 45 MB per snapshot on `drl_small`); `core.sim` is a new object after
a restored reset (observers added with `core.sim.add_observer` are carried over, but they do not
see the warm-up slots of a restored episode); a callable warm-up policy is never cached;
changing `scenario_overrides` drops the cache. `core.cache_info()` gives hits/misses.

### 2.4 Joint DL+UL control (`joint_ul`)
With `link: both` and `joint_ul=True` the agent controls both directions of its cells:

* `action_space = Dict({"dl": A_dl, "ul": A_ul})`, `observation_space = Dict({"dl": O_dl,
  "ul": O_ul})`; `ul_action` (default: the DL action spec) is materialized on `sim.ul_ctx` (UL
  HARQ, PHR/BSR-limited buffer, UL link adaptation) and `ul_observation` defaults to
  `ul_ue_features` (§5, PHR and BSR columns). Both halves use the same UE slots (`info["ue_ids"]`).
* Reward: `r = r_DL + r_UL`, with `ul_reward` (default: the `reward` spec) evaluated on the UL
  report; `info["reward_dl"]` / `info["reward_ul"]` give the parts; `info["ul_action_mask"]` and
  `info["ul_invalid_actions"]` mirror the DL fields; `episode_metrics()` adds `ul_tput_mean_mbps`,
  `ul_tput_p5_mbps`, `ul_cell_tput_mbps`.
* TDD: every slot with DL **or** UL is a decision (only slots with neither are skipped).
  `info["dl_active"]` / `info["ul_active"]` say which half of the next action has an effect; the
  other half is ignored (no scheduler call, as `Simulator.step`) and not rewarded.
* The neutral action `core.neutral()` = `{"dl": neutral_dl, "ul": neutral_ul}` reproduces a PF/PF
  simulation slot by slot in both directions (tested, FDD and TDD).
* SB3 has no `Dict` actions: wrap with `FlattenDictAction` (one flat `Box`, zero stays zero, so
  `pf_residual_init` keeps the PF start) and use `MultiInputPolicy` or flatten the observation.

### 2.5 Normalization and action masks for your own agents
* `RunningObsNorm(env)` normalizes `Box` (or `Dict` of `Box`) observations with running
  statistics, `clip((o − μ)/√(σ² + ε), ±10)`; padding UE slots (`info["ue_ids"] == −1`) do not
  update the statistics. `training=False` freezes them; `save(path)` writes the `obs_norm.npz`
  read by `vektorran.rl.sb3.load_policy` (`<model>_obs_norm.npz`). `RunningMeanStd` is the
  underlying element-wise Welford estimator (with mask), usable in a custom loop.
* `RunningRewardScale(env, gamma)` divides the reward by the running std of the discounted return
  (`info["reward_raw"]` keeps the raw reward).
* Masks: `info["action_mask"]` comes from the action component's `mask(ctx, view)`. Discrete modes
  use it for validity (`MaskablePPO`); for continuous actions it marks the entries that can matter
  (the scaffold's action returns real and eligible UE slots), and the scaffold's `TorchDDPG`
  replaces the masked entries by the neutral action in the step, the replay buffer and the actor
  loss.

## 3. Multi-cell PettingZoo (`VektorRanParallelEnv`)
- `ParallelEnv`; agents = `"cell_<c>"` for c in `agent_cells`; all act at every slot.
- `observation_space(agent)` / `action_space(agent)` equal to the single-agent ones per cell.
- Reward per agent: `reward_scope ∈ {"local", "global", "mixed"}`;
  mixed: `r_c = (1−ρ)·r_local,c + ρ·mean_c' r_local,c'` (ρ default 0.5).
- Optional neighbourhood observation (`neighbor_obs=k`): aggregates features of the k most
  interfering cells (load, RB utilization per RB — enables interference coordination).
- Test: `pettingzoo.test.parallel_api_test(env, num_cycles=100)`.
- RLlib integration through `ParallelPettingZooEnv` (RLlib's own wrapper).

## 4. Action modes (kind `action`)

Each mode implements `space(ctx_shape)`, `mask(ctx) -> np.ndarray|None` and
`to_scheduler(a, ctx) -> SchedulerInput` (scores `[U,B]` or rule name / weights).

| `action` | Space | Materialization | Typical algorithms |
|---|---|---|---|
| `rb_discrete` | `MultiDiscrete([U_max+1]·B)` (U_max = "leave empty") | owner of RB b = a[b]; if invalid (ineligible UE/padding/no remaining buffer) → `invalid_policy`: `"fallback"` (owner = argmax of the default metric) or `"empty"`; counts `invalid_actions` | PPO/MaskablePPO, A2C |
| `rb_sequential` | `Discrete(U_max+1)` per micro-step; B micro-steps per slot | builds the allocation RB by RB (autoregressive); the slot advances after the last RB; reward only at the last micro-step (or distributed) | DQN, PPO |
| `scores` | `Box(−1, 1, (U_max,))` or `(U_max, B)` (`score_shape`) | `MetricScheduler` metric = function of the scores (§4.1) | DDPG, TD3, SAC, continuous PPO |
| `rule_choice` | `Discrete(K)` | chooses a rule from the `rules` list (e.g. [rr, pf, max_ci, mlwdf, exp_rule, log_rule]) for the slot / period | DQN, PPO |
| `metric_weights` | `Box(−1, 1, (F,))` → w ∈ [lo, hi] | log-linear metric of features (§4.2) | DDPG, TD3, SAC |
| `noma_power` | `Box(0, 1, (1,))` or `(B,)` | power fraction of the strong UE in each NOMA pair (mapped to [p_min, 0.5]) | DDPG, SAC |
| `la_offset` | `Box(−Δ, Δ, (U_max,))` | MCS/SINR offset added to OLLA (RL for link adaptation) | SAC, TD3 |
| `hierarchical` | `Dict({"high": ..., "low": ...})` | high level every `N_high` slots (rule/weights), low level per slot (scores) | HRL, options |

Mask (`info["action_mask"]`): `rb_discrete` → `bool[B, U_max+1]` (True = allowed; always
allows "empty"); `rule_choice` → `bool[K]`; `rb_sequential` → `bool[U_max+1]`. Compatible with
`sb3_contrib.MaskablePPO` through the `action_masks()` method exposed by the env.

### 4.1 Mapping of continuous scores
`score_map` (parameter):
- `"raw"`: M[u,b] = a[u,b] (or a[u] broadcast) — the agent learns the whole rule.
- `"pf_mult"` (default): M[u,b] = (r_{u,b}/R̄_u) · exp(κ·a_u), κ = 3 — the agent modulates PF;
  a = 0 ⇒ exact PF (a good starting point for DDPG; noisy exploration ≈ perturbed PF).
- `"softmax_share"`: a_u → RB fraction `π_u = softmax(κ a)_u` (eligible UEs only); RBs
  assigned by "largest remainder" and, within the quota, by r_{u,b} (proportional allocation).
Scores of ineligible/padding UEs are ignored (−inf). DDPG/TD3 with a `tanh` output match
the domain [−1, 1].

### 4.2 Metric from feature weights
`log M[u,b] = Σ_k w_k · log(f_k(u,b) + ε_k)`, with positive features:
f = (r_{u,b}, R̄_u, W_u + w0, Q_u + q0, 1/τ_u, priority, …). Examples: w = (1, −1, 0, …) ⇒ PF;
(1, −1, 1, 0, 1) ≈ M-LWDF (up to −ln δ); (1, 0, …) ⇒ Max C/I; (0, −1, …) ⇒ BET.
Space `Box(−1, 1, (F,))`, mapped to w = c + h·a with c = (lo+hi)/2, h = (hi−lo)/2 (default lo = −2,
hi = 2: PF is a = (0.5, −0.5, 0, …) = `neutral()`); `normalized=False` keeps the legacy `Box(lo, hi)` with
w = a. Allows interpretable policies that transfer between scenarios.

### 4.3 Action tests
- A1 `rb_discrete`, U=2 eligible, B=3, a = [0, 1, 2(empty)] → rb_owner = [0, 1, −1].
- A2 a = [5 (padding), …] with `fallback` → owner = argmax PF; `invalid_actions == 1`.
- A3 `scores` + `pf_mult` with a = 0 ⇒ allocation identical to the `pf` scheduler (same seed).
- A4 `metric_weights` w = (1, −1, 0…) ⇒ identical to `pf`.
- A5 `rule_choice` index of `mlwdf` ⇒ identical to `mlwdf`.
- A6 mask: UEs without buffer/without a free HARQ process masked on all RBs.
- A7 held action with `decision_period = 4` and a forced handover at the 2nd slot: the action row keeps
  its UE, the UE that left is dropped, the UE that entered gets PF (`test_held_action_follows_ue_identity_across_handover`).
- A8 per-UE rows follow the slot order of the view (holes, permuted UEs), for every per-UE mode.

## 5. Observations (kind `observation`)

### 5.1 Features per UE (`ue_features`): `Box(0, 1, (U_max, F))` + `mask[U_max]`
**Fixed, physical** normalization (default; reproducible across scenarios). Table of standard features:

| Feature | Source | Normalization |
|---|---|---|
| `valid` | UE present/attached | {0,1} |
| `cqi_wb` | CSI | /15 |
| `sinr_est_db` | LA (mean γ_adj) | clip((x+10)/40, 0, 1) |
| `rate_wb` | expected mean bits/RB | / max bits/RB of the MCS table (ν_max) |
| `avg_tput` | R̄_u | log1p(R̄·slots/s)/log1p(1e9) |
| `buffer` | Q_u bytes | log1p(Q)/log1p(1e8) (full buffer = 1) |
| `hol_over_pdb` | W_u/τ_u | clip(·, 0, 2)/2 |
| `pdb` | τ_u | log10(τ_ms)/log10(1100) |
| `is_gbr`, `is_rt` | QoS | {0,1} |
| `gbr_ratio` | R̄_u·(slots/s)/GBR | clip(·, 0, 2)/2 (0 if non-GBR) |
| `harq_free`, `retx_pending` | HARQ | {0,1} |
| `ri` | CSI | /4 |
| `csi_age` | CSI | clip(age/period, 0, 2)/2 |
| `priority` | 5QI | /100 |
| `olla_offset` | LA | (Δ+10)/20 |

Option `obs_normalization="running"` (running mean/var, which can be frozen for evaluation) for those who
prefer `VecNormalize`. UE order: see §2.1 (`ue_slots`); `shuffle_ues=true` permutes
randomly at each episode (stream `rl/perm`) to induce permutation invariance.

### 5.2 UE×RB tensor (`ue_rb_tensor`): `Box(0, 1, (U_max, B, F_rb))`
Channels per RB: normalized `sinr_est_db[u,b]`, normalized `rate_rb[u,b]`, `subband_cqi/15`,
+ broadcast of the UE features (optional `broadcast_ue=true`) — suited to CNN/Transformer.
Size: U_max·B·F_rb (e.g. 20·51·4 ≈ 4 k floats).

### 5.3 Graph (`graph`) for GNN
Heterogeneous graph per agent cell (or the whole network with `scope="network"`):
- Nodes: `ue` (features §5.1), `rb` (occupation in the previous slot, mean measured interference per RB),
  `cell` (load, no. of UEs, utilization).
- Edges: `ue–rb` (attributes: rate_rb, sinr_est), `ue–cell serving`, `cell–ue interferes`
  (normalized large-scale gain in dB, top-k interferers, k=`graph_k`=3).
- Gymnasium representation: `Dict` of `Box` with fixed padding: `x_ue[U_max,F]`, `x_rb[B,F_rb]`,
  `x_cell[C_max,F_c]`, `edge_index_<type>[2, E_max]` (int64, −1 padding), `edge_attr_<type>[E_max, F_e]`,
  `mask_<type>`. Utility `rl.graph.to_pyg(obs) -> torch_geometric.data.HeteroData` (optional dependency).

### 5.4 Observation tests
- O1 `observation_space.contains(obs)` for 1000 random steps.
- O2 padding UE: all features 0 and `mask=False`.
- O3 normalization: R̄ = 0 → avg_tput = 0; buffer 1e8 B → 1.
- O4 obs does not depend on the true channel of the current slot (perturbing H of slot t does not change obs_t
  with a CSI delay ≥ 1).

## 6. Rewards (kind `reward`)

Reward = weighted sum of modular terms, each one recorded in `info["reward_terms"]`
and stacked in `info["reward_vec"]` (fixed order, for multi-objective RL — compatible with the
`mo-gymnasium` standard, which uses a vector reward).

| Term | Definition per slot (cell c) | Scale |
|---|---|---|
| `throughput` | Σ_u delivered bits (ACK) / (B·bits_max_rb) | ∈[0,1] |
| `pf_utility` | Σ_u [log(R̄_u(t+1)+ε) − log(R̄_u(t)+ε)] (Δ-utility; potential) | ~[−1,1] |
| `alpha_utility` | Δ Σ_u U_α(R̄_u), α parameter | – |
| `jain` | J = (Σ R̄)²/(n Σ R̄²) over active UEs | ∈[0,1] |
| `delay_violation` | −(1/n)Σ_u 1[W_u > τ_u] | ∈[−1,0] |
| `delay_norm` | −(1/n)Σ_u min(W_u/τ_u, 2)/2 | ∈[−1,0] |
| `drops` | −discarded bytes/(arrived bytes + 1) in the slot | ∈[−1,0] |
| `gbr_deficit` | −(1/n_gbr)Σ_{u∈GBR} max(0, 1 − R̄_u/GBR_u) | ∈[−1,0] |
| `bler` | −fraction of TBs with NACK | ∈[−1,0] |
| `rb_usage` | −used RBs/B (energy) | ∈[−1,0] |
| `invalid` | −invalid_actions/B | ∈[−1,0] |

Config:
```yaml
reward:
  terms: {throughput: 1.0, pf_utility: 0.0, delay_violation: 0.5, invalid: 0.1}
  clip: [-10, 10]
  scale: 1.0
```
**Potential-based** rewards (Ng, Harada & Russell 1999) such as `pf_utility` do not change the optimal
policy with respect to maximizing the final utility; document it in the card.

### 6.1 Lagrangian CMDP
Problem: max_π E[Σ γ^t r_t] s.t. E[(1/T)Σ c_k,t] ≤ d_k (Altman 1999). Standard costs:
mean `c_delay = 1[W_u > τ_u]`, `c_drop`, `c_gbr`. Wrapper `LagrangianWrapper`:

    r̃_t = r_t − Σ_k λ_k (c_k,t − d_k)
    λ_k ← max(0, λ_k + η_λ (Ĉ_k − d_k))     at the end of each episode (or every N steps)

Ĉ_k = mean cost in the episode; η_λ default 0.05; initial λ 0; λ exposed in `info["lambda"]`
(RCPO — Tessler, Mankowitz & Mannor 2019). With SB3 the wrapper updates λ through a callback.
Test: constant cost c = 0.3, d = 0.1, η = 0.05 → λ_n = n·0.05·0.2 = 0.01·n; after 4 episodes λ = 0.04;
with c = 0.05 < d from λ=0.04 on: λ decreases by 0.0025 per episode down to 0 (never negative).

## 7. Common random numbers and evaluation
- Streams derived from `SeedSequence(seed)` per purpose: `channel`, `shadowing`, `traffic/<ue>`,
  `link/decode`, `csi`, `sched/<cell>`, `rl/perm`, `rl/explore` (the latter only for exploration wrappers).
- Tested guarantee: with the same seed, the arrays `H`, the arrivals and the decoding uniforms are
  bit-identical regardless of the policy (test with RR vs. random actions).
- Evaluation protocol: fixed `eval_seeds` per benchmark (e.g. 1000–1019); metrics per seed;
  **paired** comparison (difference per seed, 95% CI by bootstrap with 10⁴ resamples).
  Training and evaluation seeds are disjoint (training uses 0–999 by default).

## 8. Standardized benchmark scenarios (`catalog/bench/*.yaml`)

v1 benchmarks in the catalog (`src/vektorran/catalog/bench/`, details and results in
`docs/benchmark_drl.md`):

| Name | Description | Focus | Baselines |
|---|---|---|---|
| `bench_fullbuffer_7` | 7 sites × 3 sectors wrap-around (21 cells), 6 UEs/sector, full buffer, μ=1, 10 MHz (24 PRB), UMa + TDL; agent in cell 0 | throughput × fairness | RR, PF, Max C/I, M-LWDF, EXP-rule, LOG-rule |
| `bench_qos_mixed` | `bench_fullbuffer_7` network with 8 UEs/sector: 25 % VoIP, 50 % NGMN video (GBR), 25 % FTP3 (RLC AM) | delay/QoS | RR, PF, Max C/I, M-LWDF, EXP-rule, LOG-rule |
| `bench_mobility` | `bench_fullbuffer_7` with 30/60/120 km/h mobility, A3 HO and aged CSI | robustness to HO/delayed CSI | RR, PF, Max C/I, M-LWDF, EXP-rule, LOG-rule |
| `bench_multicell` | `bench_fullbuffer_7` with 3 agent cells (PettingZoo, shared policy, mixed reward ρ = 0.5) | multi-agent, interference | RR, PF, Max C/I, M-LWDF, EXP-rule, LOG-rule |

Planned (not yet in the catalog): XR (5QI 89, sweep of the no. of UEs), MU-MIMO 32T (SUS-PF)
and NOMA (PF-NOMA FTPA).

Each benchmark fixes: the resolved config (hash), `episode_slots`, `warmup_slots`, `eval_seeds`,
the reported metrics (mean throughput, 5th-percentile throughput, Jain, p95 delay, PDB violation rate,
loss) and the format of the `leaderboard.json` result:
```json
{"benchmark": "bench_fullbuffer_7", "config_hash": "...", "policy": "ppo-scores-v1",
 "seeds": [1000, ...], "metrics": {"tput_mean_mbps": [..per seed..], "tput_p5_mbps": [...], ...},
 "inference_ms_p99": 0.21, "vektorran_version": "...", "code_hash": "..."}
```

## 9. Inference budget and ONNX export
- Slot duration: 1 ms (μ=0), 0.5 ms (μ=1), 0.125 ms (μ=3). A real scheduler has a
  fraction of that. Parameter `inference_budget_us` (default = 0.2·slot, e.g. 100 µs at μ=1 —
  engineering decision; there is no normative value. The O-RAN RT loop is < 10 ms, see below).
- The environment measures (optional `time_policy=true`) the inference time per step and reports p50/p99.
- `rl.export.to_onnx(policy, env, path, opset=17)`: exports the (deterministic) actor with fixed shapes
  `[1, U_max, F]` (or a flattened dict), including the observation normalization; validated with
  ONNX Runtime: |a_torch − a_onnx|_∞ ≤ 1e−5 on 100 sampled observations.
- `rl.export.OnnxScheduler`: catalog scheduler (`kind="scheduler"`, `name="onnx"`) that
  loads the `.onnx` and runs in the simulator **without torch** (only `onnxruntime`) — allows comparing with
  classic rules and measuring single-thread CPU latency.
- O-RAN context: non-RT (> 1 s), near-RT RIC (10 ms–1 s), RT/dApps (< 10 ms) loops — O-RAN
  Alliance WG1 (open: secondary sources attribute these limits to
  O-RAN.WG1.O-RAN-Architecture-Description-v06.00; primary document not checked). Per-slot decisions correspond to
  the real-time (MAC) loop.

## 10. Offline datasets
Format: **Minari** (Farama Foundation; HDF5) — an open standard for offline RL. Each dataset:
- episodes with `observations`, `actions`, `rewards`, `terminations`, `truncations`, `infos`
  (subset: `reward_vec`, `costs`, `action_mask`);
- metadata: `dataset_id = "vektorran/<benchmark>/<behavior>-v0"`, resolved config,
  VektorRAN version, `code_hash`, seeds, behaviour policy, spaces.
- Standard behaviour policies: `rr`, `pf`, `mlwdf`, `pf_eps` (PF with ε=0.1 of valid random
  actions), `random_valid`, `mix` (episodes of each) — emulates "random/medium/expert" levels.
- Generation: `vektor rl dataset --benchmark ... --behavior pf --episodes 100`.
- Alternative without Minari: Parquet per episode with flattened columns + `meta.json` (same fields).
- For `scores` actions from classic policies: record the "equivalent" action (e.g. `pf_mult`
  with a=0) and also the actual allocation (`rb_owner`), allowing behaviour cloning in any mode.

## 11. Integration with libraries
- **Stable-Baselines3**: `vektorran.rl.make_vec_env(scenario, n_envs=8, seed=0, backend="sb3", **env_kwargs)`
  (`SubprocVecEnv` subclass with disjoint per-env training seeds; `backend="gymnasium"` gives an
  `AsyncVectorEnv`; see Tutorial 10); PPO,
  A2C, DQN (Discrete), DDPG/TD3/SAC (Box); `sb3_contrib.MaskablePPO` for `rb_discrete`. Examples
  `examples/rl/sb3_ppo_rb.py`, `examples/rl/sb3_ddpg_scores.py`.
- **CleanRL**: single-file scripts in `examples/rl/cleanrl_*.py` (PPO, DDPG, TD3, SAC) using
  `gymnasium.vector.SyncVectorEnv`.
- **RLlib**: `register_env` with `ParallelPettingZooEnv(VektorRanParallelEnv(...))`; policies
  shared between cells (`policy_mapping_fn = lambda agent, *a, **k: "shared"`).
- Wrappers provided (`vektorran.rl.wrappers`): `LagrangianWrapper` (also `info["episode_costs"]`,
  `info["skipped_slots_total"]` at the end of an episode), `ScalarizeReward(weights)`, `SeedCycle`,
  `RunningObsNorm`, `RunningRewardScale`, `FlattenDictAction` (§2.3–2.5). For `Dict` observations
  use `gymnasium.wrappers.FlattenObservation`; `decision_period` is an environment parameter.
- `vektorran.rl.sb3.load_model` loads SB3 checkpoints on PyTorch ≥ 2.15 without patching
  `torch.load` (`readable_checkpoint` rewrites the `.pth` members in memory).
- `vektorran.rl.marl.ParallelVecEnv` passes the per-agent infos through, fills `reset_infos`,
  adds `skipped` to `info["episode"]` and answers `env_method("action_masks")` per agent.
- Versions (**corrected**, as in the current `pyproject.toml`): `gymnasium>=0.29`, `pettingzoo>=1.24`,
  `stable-baselines3>=2.2`, `torch>=2.1`, `threadpoolctl>=3.1`. This spec used to say Gymnasium ≥ 1.0 and SB3 ≥ 2.3; align them if the
  Gymnasium 1.x API is needed.

## 12. Environment contract tests
1. `check_env` / `parallel_api_test` pass.
2. Determinism: `reset(seed=s)` + the same sequence of actions ⇒ same obs/rewards.
3. CRN: identical channels and arrivals with different policies (same seed).
4. `truncated=True` exactly at `episode_slots`; `terminated` always False.
5. The neutral action (`scores` a=0 with `pf_mult`) reproduces the `pf` scheduler slot by slot.
6. Performance: `step()` with 1 cell, 10 UEs, 51 RBs, SISO < 2 ms (reference CPU; reported).

## 13. References
- M. Towers et al., "Gymnasium: A standard interface for reinforcement learning environments",
  arXiv:2407.17032, 2024.
- J. K. Terry et al., "PettingZoo: Gym for multi-agent reinforcement learning", NeurIPS 2021.
- A. Raffin et al., "Stable-Baselines3: Reliable reinforcement learning implementations", JMLR 22, 2021.
- S. Huang et al., "CleanRL: High-quality single-file implementations of deep RL algorithms", JMLR 23, 2022.
- E. Liang et al., "RLlib: Abstractions for distributed reinforcement learning", ICML 2018.
- T. P. Lillicrap et al., "Continuous control with deep reinforcement learning" (DDPG), ICLR 2016.
- S. Fujimoto, H. van Hoof, D. Meger, "Addressing function approximation error in actor-critic methods" (TD3), ICML 2018.
- T. Haarnoja et al., "Soft actor-critic", ICML 2018.
- J. Schulman et al., "Proximal policy optimization algorithms", arXiv:1707.06347, 2017.
- S. Huang, S. Ontañón, "A closer look at invalid action masking in policy gradient algorithms", FLAIRS 2022.
- A. Y. Ng, D. Harada, S. Russell, "Policy invariance under reward transformations", ICML 1999.
- E. Altman, *Constrained Markov Decision Processes*, Chapman & Hall, 1999.
- C. Tessler, D. J. Mankowitz, S. Mannor, "Reward constrained policy optimization", ICLR 2019.
- I.-S. Comşa et al., "Towards 5G: A reinforcement learning-based scheduling solution for data traffic
  management", IEEE TNSM 15(4), pp. 1661–1675, 2018, doi:10.1109/TNSM.2018.2863563 (selection/parametrization of
  rules by RL — checked).
- Farama Foundation, Minari (documentation), https://minari.farama.org.
- ONNX / ONNX Runtime, https://onnx.ai, https://onnxruntime.ai.
