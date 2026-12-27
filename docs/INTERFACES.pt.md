# Interfaces v1 (v1.11)

`vektorran.core.interfaces.INTERFACE_VERSION = "1.11"` (também guardado na proveniência dos
resultados como `interface_version`). Esta página é o contrato que os autores de componentes
seguem; a fonte da verdade é `src/vektorran/core/interfaces/`, e os contratos executáveis
estão em `vektorran.testing.contracts` (`vektor test <kind> <name>`).

A v1 é uma extensão **aditiva** da v0: campos e métodos novos têm valores padrão sempre que
possível. Mudanças que quebram um componente só são feitas com um aumento de versão maior.
A v1.1 (aditiva, veja [Mudanças na v1.1](#mudancas-na-v11)) acrescenta o cenário de
propagação, chaves por UE para as partes aleatórias de larga escala, célula servidora/posições
no `LinkState`, uma ação de RL de primeira classe, extras opcionais, palavras-chave de
HARQ/tráfego, grupos de QoS e um `FadingOutput` esparso.
A v1.2 (aditiva, veja [Mudanças na v1.2](#mudancas-na-v12)) acrescenta o caminho MIMO:
`fading.matrix` (`ChannelMatrix` H[K,R,T,B]), o layout de portas da BS `SystemInfo.ports`,
canais branqueados para a CSI, convenções de pré-codificador/receptor e `rb_users` do MU-MIMO.
A v1.3 (aditiva, veja [Mudanças na v1.3](#mudancas-na-v13)) define os tipos de RL
`observation`, `action`, `reward` (pacote `vektorran.rl`), a seção `rl:` do cenário e o
escalonador `onnx`.
A v1.4 (aditiva, veja [Mudanças na v1.4](#mudancas-na-v14)) acrescenta o enlace de subida (UL, PUSCH): os tipos
`ul_power_control`, `duplex`, `bsr`, as chaves de cenário `link` / `uplink:` e os campos de UL do
`SlotContext` (spec [uplink](specs/uplink.pt.md)), além do tipo de predição de CSI `csi_predictor`
e do invólucro `csi/predictive` (spec [csi_prediction](specs/csi_prediction.pt.md)).
A v1.5 (veja [Mudanças na v1.5](#mudancas-na-v15)) faz o motor **verificar o contrato de `Allocation`**
(`modcod` ausente derivado da tabela MCS; TBS/MCS/camadas/retransmissões validados) e acrescenta
`FadingOutput.selection_version`.
A v1.6 (aditiva, veja [Mudanças na v1.6](#mudancas-na-v16)) agrupa os campos de contexto só de UL em
`SlotContext.ul` (`UlInfo`), tira do `core` os caminhos MIMO e de UL do motor
(`vektorran.phy.mimo_path`, `vektorran.uplink.path`; os módulos antigos são camadas de compatibilidade obsoletas) e processa os dois
enlaces em um único pipeline de TB compartilhado (`vektorran.core.tb_pipeline`).
A v1.7 (aditiva, veja [Mudanças na v1.7](#mudancas-na-v17)) permite que a ficha de um componente declare a
`interface_version` mínima de que precisa e as palavras-chave opcionais que recebe (`capabilities`), e torna o
registro sob demanda (fonte única de verdade para os embutidos, classe `Registry`).
A v1.8 (aditiva, veja [Mudanças na v1.8](#mudancas-na-v18)) acrescenta as superfícies inteligentes
reconfiguráveis: o kind `ris_control` e a seção opcional de cenário `ris:` (spec [ris](specs/ris.pt.md)).
A v1.9 (aditiva, veja [Mudanças na v1.9](#mudancas-na-v19)) acrescenta a agregação de portadoras
(`SlotContext.ca`, seção `carriers:`), o fatiamento de rede (kind `slice_allocator`, seção `slicing:`,
`MetricScheduler.rb_allowed`) e o gerenciamento de feixes em FR2 (kind `beam_scheduler`, seção `beam_management:`) (specs
[carrier_aggregation](specs/carrier_aggregation.pt.md), [slicing](specs/slicing.pt.md),
[beam_management](specs/beam_management.pt.md)).
A v1.10 (aditiva, veja [Mudanças na v1.10](#mudancas-na-v110)) acrescenta um RIC near-RT no estilo O-RAN: o kind
`xapp` (`XAppProtocol`), `Simulator.ric`, a seção opcional de cenário `oran:` e os atributos de escalonador
`supports_ue_weight` / `runtime_params` (spec [oran](specs/oran.pt.md)).
A v1.11 (aditiva, veja [Mudanças na v1.11](#mudancas-na-v111)) acrescenta um nó E2 por gNB (`oran.node_scope`) e uma
política para xApps que controlam o mesmo alvo (`oran.conflict`) (spec [oran](specs/oran.pt.md)).

## Convenções

| Símbolo | Significado |
|---|---|
| `C` | células (setores), `S` sítios, `U` UEs, `B` blocos de recursos (RBs), `L` camadas, `K` blocos de transporte (TBs) do slot |
| distâncias | metros (`_m`); alturas `h_bs_m [C]`, `h_ut_m [U]` |
| ângulos | graus; zênite GCS `theta_deg` (90 = horizonte) e azimute `phi_deg`, TR 38.901 §7.1 |
| potências | `_dbm`, `_db` (log) ou `_mw`, `_lin` (linear) — o sufixo é a unidade |
| dados | **bits** em todo o motor (`_bits`, `_bps`); especificações que usam bytes são convertidas na borda (`ctx.buffer_bytes` é uma visão de conveniência) |
| tempo | `slot` (int), `t_s` segundos, `dt_s` duração do slot |
| RNG | os componentes recebem um `numpy.random.Generator`; nunca crie o seu |
| ausente | `nan` para "sem valor" em arrays float (por exemplo, a SINR efetiva de um UE não escalonado), `-1` para "nenhum" em arrays de índices |

Todo componente deriva de `vektorran.core.component.Component`:
`reset(info: SystemInfo)`, `bind(layout: Layout)` opcional (chamado **antes** de `reset`,
fornece `self.layout`), `observe(report: SlotReport)` (≡ `on_slot_end` nas especificações),
`state_dict()` / `load_state_dict()`.

## Estruturas de dados compartilhadas

| Tipo | Campos (formato, unidade) |
|---|---|
| `SystemInfo` | `n_cells, n_ues, n_rb, n_sites, fc_hz, bandwidth_hz, numerology, scs_hz, slot_duration_s, bs_tx_power_dbm, noise_figure_db, n_tx, n_rx, max_layers, symbols_per_slot, subcarriers_per_rb, n_re_per_rb (=132)`, `scenario` (v1.1: `uma`/`umi`/`rma`/`inh_office` ou `None`); v1.2: `ports: PortLayout \| None`, `receiver` (`mmse`/`zf`/`mrc`), `mimo` (bool, caminho MIMO do motor ligado); propriedades `rb_bandwidth_hz, fc_ghz, noise_power_rb_dbm` |
| `PortLayout` (v1.2) | `n1, n2, o1, o2, n_pol` (TS 38.214 Tab. 5.2.2.2.1-2); `n_ports = n_pol·n1·n2 = n_tx`; **ordem das portas** `t = pol·n1·n2 + i1·n2 + i2` (inclinação de +45° primeiro) |
| `Layout` (`DeploymentResult`) | `cell_pos_m [C,3], cell_azimuth_deg [C], cell_site [C], ue_pos_m [U,3], ue_indoor [U]`; opcionais `ue_cell_hint, cell_tx_power_dbm, cell_downtilt_deg [C], site_pos_m [S,3], ue_in_car, ue_floor, ue_d2d_in_m, ue_o2i_high_loss [U], wrap_offsets_m [W,2], area_polygon_m, cell_channel_site [C], link_d2d_in_m [C,U]`; `cell_orientation_deg() -> [C,3]` (α, β, γ), `channel_site() -> [C]`, `d2d_in_m(cols) -> [C,U'] ou [U']` |
| `LinkState` (`LinkSet`) | `[C,U]`: `d2d_m, d3d_m, az_rel_deg, el_deg, theta_deg, phi_deg, los, pathloss_db, shadowing_db, antenna_gain_db, coupling_db, rx_rb_mw`; `ue_vel_mps [U,3]`; v1.1: `serving_cell [U]`, `ue_pos_m [U,3]`; `version` incrementada a cada mudança de larga escala **ou de célula servidora**. O wrap-around escolhe a imagem mais próxima (`link_geometry(..., wrap_offsets_m)`) |
| `FadingOutput` | `gain [C,U,B]` (ou compatível por broadcast, por exemplo `[1,1,1]` = plano) **ou** `H [C,U,Nr,Nt,B]`; `includes_antenna_gain`, `normalized`; forma esparsa da v1.1: `cells [K], ues [K]` + `gain [K,B]` (ou `[K,1]`), todos os outros enlaces têm ganho `background` (= 1); `dense(C,U,B)` converte; v1.5: `selection_version` (int) opcional do conjunto de enlaces detalhados |
| `ChannelMatrix` (v1.2) | `cells [K], ues [K], H [K,R,T,B']` complexo (`E‖H_b‖²_F = R·T`, sem larga escala), `gain [K,B']?` (= `‖H_b‖²_F/(R·T)`), `background` (ganho médio branco dos demais enlaces); `siso_gain()` |
| `SinrMeasurement` | `slot, sinr_rb_lin [U,B], interference ("previous_slot" \| "full_load"), sinr_layer_lin [U,B,L]?`; v1.2: `h_white [U,B,R,T]?` (canal servidor branqueado, caminho MIMO), `measured [U]?` (linhas efetivamente avaliadas; `None` = todas) |
| `CsiReport` | `ri [U], age_slots [U], valid [U]`, opcionais `cqi_wb [U], cqi_sb [U,Nsb], pmi [U], sinr_eff_db [U], sinr_rb_lin [U,B], subband_size_rb` |
| `RbEstimate` | `sinr_db, mcs, bits` — cada um `[U,B]` (podem ser visões com broadcast de passo 0: não escreva nelas) |
| `LaDecision` | `mcs [U], tbs_bits [U], modcod [U]` |
| `RetxList` | `[K]`: `ue, proc, tb_id, tbs_bits, mcs, modcod, layers, n_rb, rv, n_tx, t_first_tx`; `rbs [K,B]`; `RetxList.empty(n_rb)` |
| `HarqEvents` | `acked_* / failed_* / requeue_*` (`ue, tb, bits`), `fb_ue, fb_ack, fb_first_tx` (realimentação para LA/OLLA); opcional da v1.1 `acked_tx_slot [K]` |
| `QosArrays` | `[U]`: `five_qi, priority, pdb_s, per, gbr_bps, is_gbr, is_rt`; opcionais da v1.1 `pdb_slots` (PDB da RAN em slots, arredondado para cima) e `group` (grupo de tráfego, 0 se nenhum); `QosArrays.default(U)` = 5QI 9, grupo 0 |
| `HoEvents` | `ue, source, target, t_trigger, t_exec, kind` |
| `Allocation` | `rb_owner [C,B]` (id do UE ou -1), `mcs, layers, tbs_bits, is_retx [U]`; opcionais `modcod` (v1.5: omitido = `-1`, **derivado pelo motor** como `link_adaptation.modcod(mcs)` — nunca uma cópia de `mcs`), `harq_proc, tb_id [U]`, `rb_users, power_frac, precoder, debug`; v1.2: `rb_users [C,B,K]` = UEs coescalonados no MU-MIMO (`-1` vazio, `[...,0] == rb_owner`), respeitado por `ue_rb_mask`/`n_rb`; v1.5: contrato verificado em `end_slot`, veja [Mudanças na v1.5](#mudancas-na-v15) |
| `SlotContext` | veja abaixo |
| `SlotReport` | `slot, t_s, ue{...}, cell{...}, allocation, extra{harq_events, ho_events}`; v1.1: `ue["group"]` (de `qos.group`) |

### `SlotContext` (o que um escalonador / agente de RL vê)

| Campo | Formato | Unidade / significado |
|---|---|---|
| `slot, t_s, info` | | |
| `serving_cell` | `[U]` int32 | |
| `eligible_base` | `[U]` bool | não interrompido por handover |
| `csi` | `CsiReport` | o relatório **disponível** neste slot (atraso/periodicidade aplicados) |
| `sinr_est_db, mcs_rb, bits_per_rb` | `[U,B]` | estimativas da LA a partir de `csi` (`mcs_rb = -1` quando a LA não tem tabela) |
| `rate_rb_bps` | `[U,B]` | `bits_per_rb / slot_duration_s` |
| `avg_tput_bps` | `[U]` | EWMA mantida **pelo arcabouço** (`mac.tc_slots`, `mac.average_on`), não pelo PF |
| `wideband_sinr_db` | `[U]` | SINR de geometria (larga escala) do enlace servidor |
| `buffer_bits` | `[U]` | bits na fila (dados novos; as retransmissões estão em `retx`) |
| `hol_delay_s, deadline_remaining_s` | `[U]` | atraso de cabeça de fila; PDB − HOL (`inf` se nenhum) |
| `qos` | `QosArrays` | |
| `harq_free` | `[U]` bool | há um processo HARQ livre para dados novos |
| `retx` | `RetxList` | retransmissões pendentes (atenda-as primeiro) |
| `rng` | `Generator` | fluxo do escalonador |
| `link_adaptation, link_abstraction` | componentes | |
| `action` | qualquer | v1.1: decisão externa de primeira classe (agente de RL / LLM) para este slot, `None` = nenhuma; `score` lê pontuações `[U]`/`[U,B]`, `weighted` lê pesos `[F]`/`[U,F]` (ambos recorrem a `extra` por compatibilidade). Defina-a entre `begin_slot()` e `allocate`, ou use `Simulator.step(action=...)` |
| `extra` | dict | **reservado para plugins**; o arcabouço nunca coloca dados de primeira classe aqui |
| `link` | str | v1.4: `"dl"` ou `"ul"` |
| `ul` | `UlInfo \| None` | v1.6: campos só de UL, `None` no DL: `phr_db [U]` (headroom de potência reportado), `bsr_bits [U]` (último BSR utilizável). Os campos planos `phr_db` / `bsr_bits` (v1.4) continuam como aliases |
| `ca` | `CaInfo \| None` | v1.9: campos de agregação de portadoras, `None` sem `carriers:`: `cc` (0 = PCell), `n_cc`, `configured [U]`, `policy`, `avg_tput_cc_bps [U]`, `avg_tput_agg_bps [U]`, `granted_bits [U]` (dados novos já concedidos nas CCs de índice menor neste slot), `fc_hz` |

Auxiliares: `eligible()` = `eligible_base & (buffer_bits > 0) & harq_free`, `cell_ues()`,
`buffer_bytes`, `csi_sinr_lin`, `est_rate_rb_bps()` (apelido de `rate_rb_bps`).

A CSI é medida com a interferência da alocação do **slot anterior**
(`phy.csi_interference: previous_slot`, slot 0 = carga plena) ou sempre com carga plena
(`full_load`). Os parâmetros de larga escala de um UE são recalculados depois que ele se move
`simulation.ls_update_distance_m` (padrão 1 m) — `Simulator.update_large_scale(ue_idx)` e
`LargeScalePolicy.due()` são os ganchos.

## Tipos

| Tipo | Assinatura (v1) | Formatos / unidades | Especificação | Componente mínimo |
|---|---|---|---|---|
| `deployment` | `place(rng) -> Layout` | veja `Layout` | [deployment](specs/deployment.pt.md) | `hex_simple` |
| `mobility` | `init_velocity(ue_pos_m, rng) -> [U,3]` (v1.1: chamado **depois** de `reset`); `update(ue_pos_m, ue_vel_mps, dt_s, rng) -> (pos [U,3], vel [U,3])`; opcional `mark_large_scale_updated(mask)` | m, m/s | [mobility](specs/mobility.pt.md) | `static` (velocidade virtual de 3 km/h por padrão) |
| `los` | `p_los(d2d_m, h_bs_m, h_ut_m, indoor) -> [C,U]`; opcional `sample(prob, rng, cell_site) -> bool [C,U]` (sorteio compartilhado por sítio) | probabilidade | [pathloss_los](specs/pathloss_los.pt.md) | `always_los` |
| `pathloss` | `compute(d2d_m, d3d_m, h_bs_m, h_ut_m, fc_ghz, los, *, rng=None, indoor=None, d2d_in_m=None, o2i_high_loss=None, in_car=None, ue_idx=None, cell_site=None) -> [C,U]` (v1.1: `ue_idx [U]` colunas globais de UE, `cell_site [C]`); opcional `sigma_sf_db(d2d, los, indoor)` | dB > 0, inclui O2I | [pathloss_los](specs/pathloss_los.pt.md) | `free_space` |
| `shadowing` | `sample(ue_pos_m [U',3], los [C,U'], rng, *, ue_idx=None, indoor=None, floor=None, cell_site=None) -> [C,U']` | dB, **positivo = ganho** (o motor usa `PL − SF`) | [shadowing](specs/shadowing.pt.md) | `none` |
| `fading` | `channel(links, t_s, rng) -> FadingOutput`; opcional da v1.2 `matrix(links, t_s, rng) -> ChannelMatrix` (caminho MIMO) | ganho de potência linear ou `H` | [fading](specs/fading.pt.md) | `flat` |
| `antenna` | `gain_db(theta_deg [C,U], phi_deg [C,U], orientation_deg [C,3]) -> [C,U]` | dBi, ângulos GCS | [antenna](specs/antenna.pt.md) | `omni`, `sector_simple` |
| `precoder` | `weights(H, csi) -> W`; chamada SU da v1.2 `weights(H [K,B,R,T], csi, ues=, layers=) -> W [K,B',T,L]`; chamada MU `weights(Heff [G,N,T], csi) -> [G,T,N]` | colunas de norma unitária (‖W‖²_F = L) | [antenna](specs/antenna.pt.md) §4.6 | `type1`, `svd`, `zf`, `rzf` |
| `csi` | `measure(slot, meas: SinrMeasurement[, rng=]) -> None` (v1.1: `rng` = fluxo `"csi"`, se aceito); `available(slot) -> CsiReport` | atraso/periodicidade em slots | [csi_harq_la](specs/csi_harq_la.pt.md) | `ideal` (`delay_slots`, `period_slots`) |
| `csi_predictor` | `update(ue, t_meas, x[K,F]) -> None`; `predict(ue, t_target) -> [K,F]`; `forget(ue) -> None` | slots; x real (dB/CQI) ou complexo | [csi_prediction](specs/csi_prediction.pt.md) | `none` (contornado por `csi/predictive`) |
| `link_abstraction` | `effective_sinr(sinr_layer_lin [K,B,L], mask [K,B,L], modcod [K]) -> [K] dB` (nan se vazio); `bler(sinr_eff_db [K], modcod, n_re [K], harq_state=None, *, tbs_bits=None, layers=None) -> [K]`; `decode(p [K], rng) -> ack [K]` | BLER em [0,1], não crescente na SINR | [link_abstraction](specs/link_abstraction.pt.md) | `shannon` (BLER de interrupção, outage) |
| `link_adaptation` | `rb_estimates(csi, layers) -> RbEstimate`; `select(csi, rbs [U,B], layers) -> mcs [U]`; `sinr_estimate_db(csi, rbs)`; `tbs(mcs, rbs, layers, csi) -> bits [U]`; `modcod(mcs)`; `update(ue, ack, first_tx)` (OLLA); `decide(csi, rbs, layers) -> LaDecision`; opcional `reset_offset(ue)` (v1.1: chamado para UEs que trocam de célula servidora) | bits | [csi_harq_la](specs/csi_harq_la.pt.md), [phy_tables](specs/phy_tables.pt.md) | `shannon` (base: `phy/la_base.py`) |
| `harq` | `free_process(slot) -> [U]`; `pending_retx(slot) -> RetxList`; `register_tx(slot, ue, proc, tb_id, tbs_bits, payload_bits, mcs, rbs, layers, is_new[, modcod=]) -> proc [K]`; `combine(ue, proc, sinr_eff_db) -> [K] dB`; `feedback(slot, ue, proc, ack) -> HarqEvents` | K1 / RV dentro do componente | [csi_harq_la](specs/csi_harq_la.pt.md) | `none` |
| `scheduler` | `allocate(ctx: SlotContext) -> Allocation` | | [schedulers](specs/schedulers.pt.md) | `round_robin`, `proportional_fair` (sobre `mac.base.MetricScheduler`) |
| `traffic` | `arrive(slot, t_s, dt_s, rng)`; `buffer_bits() -> [U]`; `hol_delay_s(t_s)`; `deadline_remaining_s(t_s)`; `qos() -> QosArrays`; `pull(bits [U], slot, tb_id [U]) -> payload [U]`; `delivered(ue, tb_id, bits, slot[, tx_slot=])`; `lost(ue, tb_id, bits, slot, reason)`; `requeue(ue, tb_id, bits, slot)`; `stats() -> {arrived_bits, delivered_bits, dropped_bits, in_flight_bits}` | bits, s | [traffic_qos](specs/traffic_qos.pt.md) | `full_buffer` |
| `association` | `associate(rsrp_dbm [C,U], sinr_wb_db [C,U] or None, cell_bias_db, rng) -> serving [U]` | dBm por RE | [rrm](specs/rrm.pt.md) | `max_rx_power` |
| `handover` | `start(serving, rsrp_dbm)`; `step(slot, rsrp_dbm, sinr_serv_db) -> HoEvents`; atributos `serving [U]`, `interrupted [U]` | | [rrm](specs/rrm.pt.md) | `a3` |
| `metric` | `on_slot(report)`; `summary() -> dict[str, float]` | | [calibration](specs/calibration.pt.md) | `throughput`, `sinr`, `jain` |
| `observation` | `space(info)`; `observe(ctx, last_report, *, view=None)` (v1.3) | espaço gymnasium de **uma** célula agente; valores em [0,1] | [rl](specs/rl.pt.md) | `ue_features` |
| `action` | `space(info)`; `mask(ctx, *, view=None)`; `to_scheduler(action, ctx, *, view=None) -> Decision` (v1.3) | veja Mudanças na v1.3 | [rl](specs/rl.pt.md) | `scores` |
| `reward` | `reward(report, prev, ctx, *, view=None, data=None) -> float` (v1.3) | por célula | [rl](specs/rl.pt.md) | `throughput` |
| `ul_power_control` | `psd_dbm(pl_db [U]) -> [U]`; `tx_power_dbm(pl_db, n_rb [U]) -> [U]` (NaN se `n_rb = 0`, ≤ P_CMAX); `headroom_db(pl_db, n_rb) -> [U]`; `tpc(ue [K], sinr_db [K])` (v1.4) | dBm por PRB, dBm, dB | [uplink](specs/uplink.pt.md) | `fractional` |
| `duplex` | `slot_type(slot) -> "D" \| "U" \| "S" \| "F"`; `dl_active(slot)`; `ul_active(slot)` (v1.4) | | [uplink](specs/uplink.pt.md) | `fdd`, `tdd` |
| `bsr` | `update(slot, buffer_bits [U])`; `known_bits(slot) -> [U]`; `granted(ue [K], bits [K])` (v1.4) | bits (`inf` = sem limite) | [uplink](specs/uplink.pt.md) | `ideal`, `periodic` |
| `ris_control` | `configure(slot, view: RisView, rng) -> list[[N_p] \| [U,N_p]] \| None` (v1.8) | radianos; `None` = mantém | [ris](specs/ris.pt.md) | `random`, `aligned`, `codebook`, `external` |
| `beam_scheduler` | `select(slot, view: BeamView, rng) -> [C,K]` (v1.9) | índices de feixe, `K` = cadeias de RF, `-1` = sem uso | [beam_management](specs/beam_management.pt.md) | `round_robin`, `max_weight`, `external` |
| `slice_allocator` | `budgets(slot, state: SliceState, rng) -> SliceBudget` (v1.9) | PRBs inteiros `quota`, `cap`, `dedicated` [C,S], `0 ≤ dedicated ≤ quota ≤ cap ≤ n_rb`, `Σ quota ≤ n_rb` | [slicing](specs/slicing.pt.md) | `static`, `rrm_policy`, `sla_dynamic`, `external` |
| `xapp` | `start(node: E2NodeInfo) -> [KpmSubscription]`, `on_indication(report)`, `control() -> [RcControl]` | os controles passam em `RcControl.check` no nó; períodos de relatório entre 10 ms e 1 s | [oran](specs/oran.pt.md) | `slice_delay_balancer`, `pf_fairness_tuner` |

### `MetricScheduler` (base da maioria dos escalonadores)

`metric(ctx) -> [U,B]` (o maior vence) é o único método obrigatório. Depois, `allocate`:
(1) posiciona `ctx.retx` primeiro (`retx_priority`, `retx_mode: adaptive | non_adaptive`),
(2) executa passagens de argmax por célula sobre `ctx.eligible()` (`max_passes`),
(3) retira os RBs que excedem o buffer de cada UE (`buffer_aware`, `trim`) e os repassa a outros,
(4) `complete()` chama `la.decide`; UEs com TBS 0 perdem seus RBs, (5) `post_allocate`.
`MetricScheduler.finalize(ctx, rb_owner)` monta uma `Allocation` completa a partir de uma
decisão externa (agentes de RL).
v1.9: `rb_allowed` (`[C,B]` bool ou `None`, o padrão) restringe as passadas de dados novos (e o escalonador
MILP) a um conjunto de PRBs; o escalonador fatiado o usa para as regiões das fatias.

## Pipeline do slot

`reset()`: construir componentes → `deployment.place` → `bind(layout)` → `reset(info)` →
`mobility.init_velocity` → larga escala → associação.

`begin_slot()`: mobilidade → larga escala para UEs que se moveram ≥ N m (reassociação se não
houver handover) → `handover.step` → `fading.channel` → `traffic.arrive` → `csi.measure` com a
interferência do slot anterior → `csi.available` → `la.rb_estimates` → `SlotContext`.

Sempre que a célula servidora de um UE muda (associação após uma renovação de larga escala, ou
`handover.step`), o motor atualiza `links.serving_cell`, incrementa `links.version` e chama
`link_adaptation.reset_offset(changed_ues)` se o componente o tiver.

`end_slot(alloc)`: contrato da alocação (`validate_allocation`, v1.5) → SINR real → novos ids de TB, `traffic.pull` → `harq.register_tx` →
`link.effective_sinr` → `harq.combine` → `link.bler` → `link.decode` →
`harq.feedback` → `traffic.delivered / lost / requeue`, `la.update` → EWMA
`avg_tput_bps` → métricas/observadores. `report.ue["served_bits"]` é a carga útil com ACK.

## Desvios das especificações (deliberados)

* **Handover**: `start(serving, rsrp)` em vez de `reset(...)` (o `reset(info)` do componente é o gancho do arcabouço).
* **HARQ**: `register_tx` também recebe `tb_id` e `payload_bits` (carga útil vs. TBS para a contabilidade do tráfego); `combine` devolve a SINR efetiva combinada em **dB**.
* **Adaptação de enlace** acrescenta `rb_estimates`, `tbs`, `modcod` e `decide` (auxiliares vetorizados de que o escalonador e o motor precisam).
* **Tráfego** é indexado por `tb_id` e contado em bits (especificações em bytes são convertidas na borda).
* **Sombreamento**: valor positivo = ganho (sinal do TR 38.901).
* **Antena**: `θ/φ` GCS mais orientação por célula `[C,3]` em vez de azimute/elevação relativos.
* **Gancho de componente** `observe(report)` é o `on_slot_end` das especificações.

## Mudanças na v1.1

Todos os acréscimos são opcionais para autores de componentes: o motor passa uma palavra-chave
nova apenas a componentes cuja assinatura a aceita (`inspect.signature`, `**kwargs` conta), e
todo campo de dados novo tem padrão `None`.

| Área | Acréscimo |
|---|---|
| Cenário | `SystemInfo.scenario` a partir de `channel.scenario` no YAML (ou inferido do nome da implantação: `uma`, `umi`, `rma`, `inh_office`, `imt2020_*`). Componentes de canal com parâmetro `scenario` (`shadowing/spatial`, `shadowing/iid`, `fading/tdl`, `los/tr38901`, `pathloss/tr38901`) o usam quando o seu parâmetro é `None`; o parâmetro continua como sobrescrita. Auxiliar: `vektorran.channel.scenario.resolve(param, info)`. |
| Chaves da perda de percurso | `compute(..., ue_idx=, cell_site=)`. Os modelos do TR 38.901 sorteiam h_E por (sítio, UE) e o N(0,σ²) do O2I por UE com um RNG de hash sem estado indexado por (semente, sítio, `ue_idx`), de modo que atualizações parciais de larga escala os mantêm fixos. |
| `LinkState` | `serving_cell [U]`, `ue_pos_m [U,3]`; a seleção `top_k_cells` do TDL sempre contém a célula servidora. |
| Motor | `mobility.init_velocity` depois de `reset`; `la.reset_offset(ue)` na troca de célula servidora; a CSI recebe o fluxo `"csi"` (`measure(..., rng=)`). |
| Ação de RL | `SlotContext.action`; `Simulator.step(action=...)`. |
| Extras | `ComponentCard.requires_extra` (por exemplo `"optim"`); `registry.create` lança `MissingExtraError` (um `ImportError`) quando ele falta; o plugin do pytest e o `vektor test` pulam esses componentes. `registry.missing_extra(extra)` lista os módulos ausentes. |
| HARQ | `register_tx(..., modcod=None)`: Qm é tirado da tabela unificada de modcod quando informado; `HarqEvents.acked_tx_slot`. |
| Tráfego | `delivered(..., tx_slot=None)`: o atraso do pacote termina no slot da transmissão bem-sucedida (não na realimentação do HARQ). `QosArrays.pdb_slots`, `QosArrays.group`; `SlotReport.ue["group"]`. |
| Desvanecimento | `FadingOutput(cells, ues, gain[K,B])` esparso. O motor calcula a interferência como `bg·rxᵀa + S·(Δ∘a[cells])` (S one-hot [U,K], Δ = rx·(g − bg)) sem um array denso float64 [C,U,B] (`vektorran.core.engine.RxPower`). O `fading/tdl` o devolve quando menos de C·U enlaces são detalhados (`output: auto|dense|sparse`). Medido no `3gpp_uma` (57 células, 570 UEs, top-8): +6 % de slots/s em 20 MHz (51 PRB), +14 % em 100 MHz (273 PRB), e ~10 MB em vez de ~71 MB por slot para o canal em 100 MHz. |
| Padrões | `bler_interp = "probit"` (`miesm`/`eesm`, `olla`, `cqi`); `mobility/static` `virtual_velocity = True`; `round_robin` e `proportional_fair` são `tested`. `MetricScheduler.skip_zero_rate = True` (um RB com estimativa de 0 bit nunca é dado a um UE para dados novos). |

## Mudanças na v1.2

MIMO (SU-MIMO com codebook Tipo I / pré-codificação SVD, MU-MIMO básico). Todos os acréscimos
são opcionais: o caminho SISO (`phy.mimo.mode: auto` com `n_tx = n_rx = max_layers = 1`) não
mudou.

| Área | Acréscimo |
|---|---|
| Configuração | `phy.mimo`: `mode` (`auto`/`siso`/`mimo`; auto = MIMO quando `phy.max_layers>1` ou `carrier.n_tx>1` ou `carrier.n_rx>1`), `receiver` (`mmse` padrão, `zf`, `mrc`), `n1, n2, o1, o2` (layout de portas; `None` = primeira linha da TS 38.214 Tab. 5.2.2.2.1-2 para `n_tx`), `mu_precoder` (`rzf`), parâmetros da aproximação (`top_k_cells`, `tx_corr`, `rx_corr`, `coherence_rb`, `update_slots`). `phy.precoder` tem padrão `type1` no caminho MIMO. |
| `SystemInfo` | `ports: PortLayout` (None para 1 porta), `receiver`, `mimo`. |
| `fading.matrix` | `matrix(links, t_s, rng) -> ChannelMatrix(cells[K], ues[K], H[K,R,T,B'], gain=None, background=1)`. Mesma semântica de seleção/tempo/rng que `channel` (enlaces detalhados esparsos, incluindo todo enlace servidor; os demais espacialmente brancos com ganho de potência `background`). R = `info.n_rx`, T = `info.n_tx`, ordem de portas do `PortLayout`, `E‖H_b‖²_F = R·T`, sem perda de percurso/sombreamento/ganho de antena (o motor aplica `links.rx_rb_mw`, cujo `antenna_gain_db` é o ganho de **uma porta**). Chamado *em vez de* `channel` no caminho MIMO. Sem ele, o motor usa `SpatialFallback`: ganhos por RB de `channel` (potência equivalente SISO, mantida exatamente) × uma assinatura espacial com correlação de Kronecker (correlação exponencial `tx_corr`/`rx_corr`, fase DFT a partir dos ângulos do enlace, portas com polarização cruzada não correlacionadas, evolução temporal AR(1) de Jakes, interpolação linear sobre `coherence_rb`). |
| Entrada da CSI | `SinrMeasurement.h_white [U,B,R,T]`: canal servidor branqueado pelo ruído + interferência medidos (espacialmente branco, slot anterior ou carga plena); `sinr_rb_lin = ‖h_white‖²_F / T`. |
| Saída da CSI | `CsiReport.ri` (1..4), `pmi` [U] ou [U,S] (índice plano no codebook Tipo I de posto `ri`, `vektorran.antenna.codebook.TypeICodebook`), CQI/`sinr_rb_lin` por camada (equivalente em capacidade sobre as RI camadas). Componente `csi/mimo`. |
| Pré-codificador | SU: `weights(H, csi, ues=, layers=)` → `[K,B',T,L_max]` (colunas de norma unitária, zero além de `layers`). MU: `weights(Heff[G,N,T]) → [G,T,N]`. Componentes `type1` (PMI), `svd` (conformação de feixe por autovetores no canal do slot = CSIT ideal), `zf`, `rzf`. |
| Motor | SINR pós-receptor por RB e por camada `[U,B,L]` (MMSE/ZF/MRC) com interferência intercelular das alocações **reais** por meio dos seus pré-codificadores (`H_c,u W_c`) nos enlaces detalhados e potência branca nos demais; fluxos MU intracelulares como interferência. O TBS usa `layers`; `link_abstraction.effective_sinr` recebe `[K,B,L]` com a máscara de camadas. A potência do RB é dividida igualmente entre todas as camadas de todos os UEs coescalonados. |
| MU-MIMO | `Allocation.rb_users [C,B,K]`; invólucro de escalonador `mu_sus` (`mac/mumimo.py`, seleção semiortogonal de usuários sobre os feixes PMI reportados, Yoo & Goldsmith 2006); UEs pareados têm posto 1 e o seu TBS é recalculado com um recuo pela divisão de potência. |
| Ganchos de RRM | Palavras-chave opcionais passadas quando aceitas: `los.sample(prob, rng, cell_site, ue_idx=, ue_pos_m=)`, `handover.start(..., rng=)` / `handover.step(..., rng=)` (fluxo `"handover"`). Opcional `mobility.init_position(ue_pos_m [U,3], rng) -> [U,3]` (depois de `reset`, antes de `init_velocity`). A cada troca de célula servidora o motor esvazia o HARQ (`harq.flush(ue) -> (ue, tb_id, payload_bits)`, depois `traffic.requeue` para `rrm.harq_on_ho = "drop"` (padrão), `traffic.lost(..., "handover")` para `"lose"`, nada para `"keep"`) e chama `csi.invalidate(ue)` (relatório inválido até chegar uma medição posterior). Retransmissões de UEs interrompidos são removidas de `ctx.retx`; `report.ue["interrupted"]` [U] bool. |
| Desempenho (motor) | O caminho MIMO avalia as matrizes de canal **sob demanda, por enlace** (`vektorran.phy.mimo_path.LinkChannels`, antes `vektorran.core.mimo`): só os enlaces servidores dos UEs que medem/estão escalonados e, para a interferência, só os pares (enlace, RB) dos RBs alocados. Quando o componente de CSI tem `measuring(slot)` (todos os modelos com base em `csi/cqi`), `h_white`/`sinr_rb_lin` são calculados só para esses UEs (as demais linhas são NaN, `measured` marca as linhas válidas) — um modelo de CSI com agenda de relatórios deve ler só as linhas de `measuring(slot)`. O estado dependente da geometria (seleção de enlaces, ordem, fases DFT, mapas esparsos) fica em cache por `links.version`, então UEs estáticos nunca o recalculam. Os resultados são idênticos bit a bit à avaliação imediata (`MimoPath.eager = True`, `tests/test_mimo_perf.py`). |
| `phy.mimo.matrix_top_k` | Opcional: só os `k` enlaces detalhados mais fortes de cada UE (+ servidor) carregam matriz de canal; os outros enlaces detalhados da saída de desvanecimento interferem como espacialmente brancos com seu ganho SISO por RB (`LinkChannels.white`). `None` (padrão) = todos os enlaces detalhados. |
| Mobilidade | `mobility/trajectory` implementa `init_position` (os UEs começam no seu traço em t = 0; `initial: deployment` restaura o comportamento antigo). |
| Tráfego | Parâmetro `groups` de `traffic/rlc_am`: com um modelo interno `mix`, só os grupos de tráfego citados usam RLC AM; os demais se comportam como UM (falhas de HARQ são perdidas). |
| Adaptação de enlace | anti-windup do `olla` (`anti_windup: true`): o último MCS dado por `decide` é guardado por UE (`last_mcs`); nenhum passo para cima enquanto ele for o MCS máximo, nenhum passo para baixo no MCS 0. |

## Mudanças na v1.3

Blocos de construção de aprendizado por reforço (`src/vektorran/rl/`, especificação
[rl](specs/rl.pt.md)). Todos os acréscimos são opcionais; o motor não mudou.

| Área | Acréscimo |
|---|---|
| Configuração | `ScenarioConfig.rl: dict` — padrões do ambiente de RL (`action`, `observation`, `reward`, `agent_cells`, `decision_period`, `episode_slots`, `warmup_slots`, `u_max`, `default_scheduler`); ignorado pelo motor, os argumentos nomeados do ambiente o sobrescrevem. O `drl_small` traz um. |
| Registro | `BUILTIN_MODULES` += `vektorran.rl.{observations,actions,rewards,onnx_scheduler}` (só NumPy: `gymnasium` é importado sob demanda por `space()`; as fichas de observation/action definem `requires_extra="rl"`). `EXTRA_MODULES["onnx"] = ("onnxruntime",)`; novo extra `[onnx]` no `pyproject.toml`. |
| Visões de RL | `vektorran.rl.view.CellView(cell, ues [U_max] (-1 = preenchimento), valid [U_max], overflow)`; `cell_view(serving, cell, u_max)`: os UEs da célula, ordenados pelo índice global, ocupam as primeiras posições; UEs além de `U_max` recebem a ação neutra. `U_max` padrão = `max(4, ceil(2·U/C))`. Componentes de RL aceitam `params.u_max` e `params.cell` (usado quando nenhuma `view` é dada). |
| `action` | `to_scheduler` devolve `vektorran.rl.materialize.Decision(view, ues, metric [n,B\|1] \| owner [B] (-1 vazio, -2 recurso padrão) \| rule (componente escalonador), la_offset_db [n], invalid)`. `Materializer.allocate_decisions(ctx, decisions, base)` (um `MetricScheduler`) as materializa pelo pipeline normal (retx primeiro, elegibilidade, descarte de RBs de 0 bit, corte para decisões por métrica, `complete`) e as mescla linha a linha na alocação `base` do escalonador padrão (`merge_rows`). Métodos extras: `neutral()`, `from_allocation(alloc, ctx, view, scheduler)`. `la_offset` soma Δ a `link_adaptation.offset_db` só durante `complete` (restaurado depois). |
| `reward` | Palavra-chave `data: StepData(hol_delay_s [U] após o slot, invalid {cell: n})`; `ctx` = contexto da decisão (estado anterior), `report` = relatório do slot (posterior). `RewardSet` = soma ponderada + vetor (`reward_vec`) + custos de CMDP (`delay`, `drop`, `gbr`). |
| Escalonador `onnx` | `vektorran.rl.onnx_scheduler.OnnxScheduler` (`requires_extra="onnx"`): executa um ator ONNX exportado por `vektorran.rl.export.to_onnx` (arquivo JSON auxiliar `<model>.onnx.json` com observation/action/`u_max`) sem torch; proportional fair sem modelo; `inference_stats()` vs `inference_budget_us` (padrão 0,2·slot). |
| Contratos | `observation_in_space`, `action_materializes`, `reward_is_finite` (`vektorran.testing.contracts`). |
| Apelidos nas fichas | `ComponentCard.aliases` (por exemplo `scheduler/proportional_fair`: `pf`; `round_robin`: `rr`; `max_ci`: `maxci`, `max_c/i`, `max_rate`; `mlwdf`: `m-lwdf`; `exp_pf`: `exp/pf`), sem diferenciar maiúsculas, não herdados por fichas filhas. `registry.get/create` os aceitam, `registry.canonical_name(kind, name)` e `registry.aliases(kind)` os expõem; uma configuração guarda o nome canônico. |
| Configuração | `ScenarioConfig.resolved()` (proveniência, `--show-config`) recarrega com `load_scenario(dict)`: o `simulation.slot_duration_s` derivado é aceito (deve casar com a numerologia) e a `lineage` guardada é mantida. `apply_overrides` / `with_overrides` aplicam primeiro os caminhos mais curtos e leem uma string em uma seção de componente como `{name: ...}`, então `{"x": "name", "x.params.p": v}` funciona em qualquer ordem. `find_scenario`: um nome simples é procurado na pasta do arquivo que o declara, nos caminhos de busca, no catálogo e só então no diretório atual (`./name.yaml` ou `name.yaml` = caminho explícito, diretório atual primeiro); `extends:` nunca resolve para o próprio arquivo que o declara. |
| Resultados | coordenada estática `cell_azimuth_deg [cell]` (direção de apontamento do setor) ao lado de `cell_x_m`, `cell_y_m`. |
| Ferramentas de RL | `vektorran.rl.sb3` (`load_model`, `make_model`, `train`), `vektorran.rl.make_vec_env` / `make_env_fns` (ambientes de treinamento paralelos), CLI `vektor rl train / evaluate / record-dataset / bench`; cenário do catálogo `drl_fullbuffer` (benchmark DRL). |

## Mudanças na v1.4

Enlace de subida (PUSCH), especificação [uplink](specs/uplink.pt.md). Todas as adições são opcionais: um cenário sem
`link` / `uplink:` simula o DL exatamente como na v1.3 (idêntico bit a bit,
`tests/test_uplink.py`).

| Área | Adição |
|---|---|
| Configuração | `ScenarioConfig.link`: `dl` (padrão), `ul`, `both`. `ScenarioConfig.uplink` (`UplinkConfig`, preenchido com os padrões quando `link` não é `dl`): `duplex`, `power_control`, `bsr`, `csi` (padrão `ideal` com `delay_slots: 2`), `link_adaptation`, `link_abstraction`, `harq`, `scheduler`, `traffic` opcionais (`None` = a escolha do DL: a mesma instância com `link: ul`, uma instância separada com `link: both`), `gnb_noise_figure_db` (5), `ue_antenna_gain_db` (0), `bandwidth_mhz` (portadora UL FDD com `link: both`), `phr_aware`, `mcs_backoff`. `resolved()` omite `link`/`uplink` quando não usados. |
| Tipos | `ul_power_control` (`fractional`), `duplex` (`fdd`, `tdd`), `bsr` (`ideal`, `periodic`); contratos `ul_power_capped_monotone`, `duplex_flags_consistent`, `bsr_known_buffer`. |
| `SlotContext` | `link` (`"dl"`/`"ul"`), `phr_db [U]` (headroom de potência de 1 PRB reportado, só UL), `bsr_bits [U]` (último BSR utilizável, só UL). Em um contexto de UL, `buffer_bits` é o BSR limitado pelo headroom de potência (`uplink.phr_aware`). |
| Motor | `link: ul`: `begin_slot`/`end_slot` trabalham sobre o UL (`vektorran.uplink.path.UplinkPath`, antes `vektorran.core.uplink`); `Simulator.scheduler`, `traffic`, `harq`, `la`, `link`, `csi` apontam para as instâncias de UL. `link: both`: `begin_slot` devolve o contexto de DL, `Simulator.ul_ctx` é o de UL; `end_slot(alloc, ul_allocation=None)`, `step(..., ul_allocation=, ul_action=)`; o relatório de UL é `report.extra["ul_report"]`. Um padrão TDD em `uplink.duplex` apaga o enlace que não é dono de um slot (`Simulator.dl_active(slot)`). Novos streams de RNG `ul_traffic`, `ul_csi`, `ul_link`, `ul_scheduler`. Só o caminho SISO. |
| Relatório de UL | `extra["link"] = "ul"`, `extra["ul_active"]`; `ue`: `tx_power_dbm`, `psd_dbm`, `phr_db` (tipo 1, virtual sem PUSCH), `pathloss_db`, `bsr_bits`; `cell`: `iot_db`. |
| Tabelas | Tabela MCS 4 = TS 38.214 Tabela 6.1.4.1-1 (PUSCH com transform precoding, q = 2) em `vektorran.phy.tables`; `link_adaptation/olla` aceita `mcs_table: 4`. |
| Métrica / RL | métrica `uplink` (vazão de UL, eficiência espectral, SINR do PUSCH, distribuições de potência de Tx e de PHR, BLER de UL); observação `ul_ue_features` (`ue_features` + `phr` + `bsr`). |
| Predição de CSI | tipo `csi_predictor` (`update(ue, t_meas, x)`, `predict(ue, t_target)`, `forget(ue)`; `none`, `last_value`, `linear`, `ar`, `wiener`, `kalman`, `nn`; classe base `vektorran.phy.prediction.CsiPredictorBase`) e o invólucro `csi/predictive` (modelo de CSI base + preditor; `predictor: none` é bit-exato com o modelo base). Contratos `csi_predictor_shapes_deterministic`, `csi_predictor_forget_and_scalar_target`, `csi_predictor_constant_and_fresh`; observação `ue_features_csi`; CLI `vektor csi dataset / train / evaluate`; extra opcional `ml` (PyTorch/ONNX, só para treinamento); cenário de catálogo `3gpp_uma_mobility_pred`. Spec [csi_prediction](specs/csi_prediction.pt.md). |

## Mudanças na v1.5

Contrato de alocação (achados de revisão COR-01, COR-02, COR-06). Todo escalonador embutido já o
cumpria: os cenários do catálogo produzem resultados **idênticos bit a bit** aos da v1.4. Só alocações feitas à mão,
por um agente de RL ou por um otimizador externo podem se comportar de outro modo.

| Área | Mudança |
|---|---|
| `Allocation.modcod` | Opcional como antes, mas um `modcod` omitido agora vale `-1` ("desconhecido") e o motor o deriva em `end_slot` como `link_adaptation.modcod(mcs)` para todo UE escalonado com `mcs >= 0`. Até a v1.4 ele virava em silêncio uma **cópia de `mcs`**, que é a curva de BLER errada para toda tabela MCS (o MCS 0 da tabela 1 é o modcod 6; só a tabela 3 começa em 0): em `drl_small`, semente 3, a mesma alocação PF dava BLER média de 0,106 com `modcod` e 0,035 sem ele. O objeto do chamador nunca é modificado; `report.allocation` é a alocação de fato simulada. |
| Verificações | `vektorran.core.engine.validate_allocation(alloc, info, serving, la, csi, retx, mode)` é executada no início de `end_slot`. Sempre: formas (`rb_owner [C,B]`; `mcs, layers, tbs_bits, is_retx, modcod, harq_proc, tb_id [U]`), faixas de índices, célula servidora, `mcs >= -1`, `tbs_bits >= 0` e `1 <= layers <= info.max_layers` para UEs escalonados. Exceto com `off`, para todo TB **novo**: `mcs` dentro da tabela MCS da LA (`la.modcod(mcs) >= 0`; linhas reservadas rejeitadas; uma LA sem tabela, como a `shannon`, mapeia todo MCS nele mesmo e não tem a faixa verificada), um `modcod` dado `== la.modcod(mcs)` e, quando `mcs >= 0`, `tbs_bits <= la.tbs(mcs, rbs, layers, csi)` (TS 38.214 §5.1.3.2 para a `olla`; um TBS **menor** é permitido, um maior deixaria um escalonador declarar bits que o MCS não carrega; um TB sem MCS — `mcs = -1`, LA `shannon` — tem como TBS a própria decisão de taxa, que um `la_offset` de RL pode enviesar, e a abstração resolve o seu modcod a partir do TBS, então ele não é limitado); `tbs_bits == 0` para UEs não escalonados; cada retransmissão (`is_retx`) casa com uma entrada pendente de `ctx.retx` (mesmo UE, `tb_id` quando dado, mesmo `tbs_bits`). |
| Política | `Simulator.allocation_check`: `"strict"` (padrão) levanta `AllocationError` (um `ValueError`); `"clamp"` reduz um TBS inflado à referência, troca um `modcod` errado e zera o TBS de UEs não escalonados, e informa as contagens em `report.extra["allocation_fixes"]`; o que não pode ser corrigido sem adivinhar a intenção (formas, camadas, MCS fora da tabela, retransmissões) ainda levanta; `"off"` mantém só as verificações estruturais e a derivação do `modcod` (a confiança da v1.4, para depuração). Uma futura chave `simulation.validate_allocations` é lida quando existir. Uma alocação rejeitada deixa o slot aberto: `end_slot` pode ser chamado de novo com uma corrigida. |
| Por que levantar por padrão | Um clamp silencioso esconde bugs de escalonador e enviesa resultados; um agente de RL que deva ser perdoado usa `"clamp"` explicitamente, e as camadas de ação de `vektorran.rl` montam as alocações pela LA, então nunca disparam as verificações. |
| `FadingOutput` | `selection_version: int` opcional. O cache de enlaces esparsos do motor era indexado por `id(fo.cells)`, que o coletor de lixo pode reciclar; agora usa `selection_version` quando dado, senão a identidade de `fo.cells` guardando uma referência (de modo que o id não pode ser reutilizado). Um componente de desvanecimento que reseleciona enlaces **no lugar** deve incrementar `selection_version`. |
| Escopo | `end_slot` do DL. O caminho de UL (`vektorran.uplink.path`) tem as suas próprias verificações; ele pode chamar `validate_allocation` com os componentes de UL. |

## Mudanças na v1.6

Camadas do motor (achados de revisão ARQ-01, ARQ-04, ARQ-05, QUA-04, COR-09). Nenhuma interface de componente
muda: todo cenário do catálogo produz resultados **idênticos bit a bit** aos da v1.5.

| Área | Mudança |
|---|---|
| `SlotContext.ul` | Novo `UlInfo(phr_db, bsr_bits)` opcional (`vektorran.core.interfaces.UlInfo`), `None` em um contexto de DL. Os campos planos `phr_db` / `bsr_bits` continuam como aliases: qualquer das formas dada na construção preenche a outra. Código novo deve ler `ctx.ul`. |
| Caminhos de módulo | O caminho MIMO é `vektorran.phy.mimo_path` (`MimoPath`, `SpatialFallback`, `LinkChannels`, `is_mimo`, o novo `port_layout_for`); o caminho de UL é `vektorran.uplink.path` (`UplinkPath`, `UlGain`, `quantize_phr`, `PHR_RANGE_DB`). `vektorran.core.mimo` e `vektorran.core.uplink` os reexportam e emitem um `DeprecationWarning`; serão removidos em uma versão minor posterior. Os nomes de cenários de propagação ficam em `vektorran.core.scenarios` (reexportados sem mudança por `vektorran.channel.scenario`). O `is_mimo` fica em `vektorran.core.config`. |
| Pipeline de TB | `vektorran.core.tb_pipeline.TbPipeline(harq, link, la, traffic, n_re_per_rb).run(slot, alloc, mask, layer_sinr, rng, on_new=, on_effective=)` são os passos 8–9 de um slot para um enlace: ids dos TBs novos → `traffic.pull` → `harq.register_tx` → `effective_sinr` → (`on_effective`, TPC do UL) → `harq.combine` → `bler` → `decode` → `harq.feedback` → `traffic.delivered/lost/requeue` → `la.update`. O DL (`Simulator._tb`) e o UL (`UplinkPath.tb`) têm um cada; os caminhos só fornecem a SINR por RB (`layer_sinr(k) -> (sinr [K,B,L], mask [K,B,L])`). Auxiliares compartilhados: `ewma_throughput`, `qos_group`, `ue_report_fields`, `pending_retx`, `flush_on_handover`. |
| Palavras-chave opcionais | `vektorran.core.component.accepts(fn, name)` é a verificação de assinatura única (também importável de `vektorran.core.engine`). |
| Imports | O `core/` não importa nenhum pacote-folha no nível do módulo; uma execução SISO de DL nunca carrega a física MIMO nem a de UL. |
| LOS sob mobilidade | Quando uma atualização parcial (mobilidade) de larga escala sorteia de novo um estado LOS aleatório de forma independente (um modelo de LOS sem `sample`, ou `draw: rng`), o motor avisa uma vez (`UserWarning`): sem consistência espacial (TR 38.901 §7.6.3.3). Os modelos `los/*` embutidos usam `draw: hash` por padrão, que é consistente; o padrão não muda. |

## Mudanças na v1.7

Registro e interfaces versionadas (achados da revisão ARQ-02, ARQ-03, ARQ-07, PERF-06). Aditiva: componentes
que não declaram nada se comportam exatamente como na v1.6, e todo cenário do catálogo produz resultados **idênticos
bit a bit**.

| Área | Mudança |
|---|---|
| `ComponentCard.interface_version` | Versão mínima de interface opcional (`"1.7"`). No registro, outra versão major gera `InterfaceVersionError`; uma minor mais nova só gera aviso (o motor ignora os recursos opcionais que não conhece). Herdada pelas fichas filhas. |
| `ComponentCard.capabilities` | Lista opcional das palavras-chave opcionais que o componente recebe, como `"method.keyword"` (a tabela `vektorran.core.component.OPTIONAL_KEYWORDS`: `compute.ue_idx`, `compute.cell_site`, `sample.ue_idx`, `sample.ue_pos_m`, `measure.rng`, `register_tx.modcod`, `delivered.tx_slot`, `start.rng`, `step.rng`, `weights.ues`, `weights.layers`, `allocate.cells`). Quando declarada, `accepts(fn, name)` responde pela lista em vez da assinatura, então um método com `**kwargs` deixa de receber todas as palavras-chave. O registro verifica cada entrada: um método que não recebe a palavra-chave gera `TypeError` (sem erro de digitação silencioso); uma entrada desconhecida gera aviso. `None` (padrão) mantém a verificação pela assinatura. Não é herdada. `capabilities_of(cls)` dá o conjunto efetivo (mostrado nas páginas do catálogo). |
| Índice dos embutidos | Os decoradores `@register` são a fonte única de verdade. O `scripts/gen_cards.py` escreve `vektorran/core/_builtin_index.py` (`kind/name → module:Class`, aliases); os embutidos deixam de ser entry points `vektorran.<kind>` do próprio VektorRAN (pacotes externos não mudam). `BUILTIN_MODULES` é derivado do índice. Nomes e aliases embutidos ficam reservados mesmo antes de o módulo deles ser importado. |
| Carregamento preguiçoso | `get` / `create` / `canonical_name` importam só o módulo do componente pedido; os entry points são lidos dos metadados e importados só para um nome que não é embutido (primeiro o grupo daquele kind), ou por `catalog` / `aliases` / `load_plugins`, que carregam tudo. `import vektorran` não importa mais o motor (`__getattr__` da PEP 562). |
| `Registry` | `vektorran.core.registry.Registry(builtins=, builtin_aliases=, entry_points=)` guarda o estado; as funções do módulo usam a instância padrão (`default_registry()`). Um `Registry()` isolado resolve os embutidos e os entry points sem tocar no padrão. |

## Mudanças na v1.8

Superfícies inteligentes reconfiguráveis (spec [ris](specs/ris.pt.md)). Aditiva: um cenário sem seção `ris:` é executado
exatamente como na v1.7 (idêntico bit a bit; nenhum módulo de `vektorran.ris` é importado).

| Área | Adição |
|---|---|
| Config | `ScenarioConfig.ris` (`RisConfig`, padrão `None`): `panels` (`RisPanelConfig`: `position_m`, `azimuth_deg`, `tilt_deg`, `n_h`, `n_v`, `spacing_h_wl`, `spacing_v_wl`, `cell`), `auto` (`RisAutoPlacement`, um painel por célula), `control` (componente do kind `ris_control`, padrão `aligned`), `reflection_amplitude`, `element_pattern_q`, `element_gain_db`, `phase_bits`, `hop_excess`, `indoor_loss_db`, `small_scale`, `rician_k_db`. `resolved()` omite `ris` quando não usada. |
| Kind | `ris_control` (Protocol `RisControl`): `configure(slot, view, rng)`; embutidos `random`, `aligned`, `codebook`, `external`; contratos `ris_control_shapes_finite`, `ris_control_deterministic`, `ris_control_idle_when_unchanged`. |
| Motor | `Simulator.ris` (`vektorran.ris.path.RisPath` ou `None`). Ganchos: a potência em cascata é somada a `links.coupling_db` / `links.rx_rb_mw` em `update_large_scale`; `ris.begin_slot(slot)` antes do passo de handover (reconfiguração, só as colunas de UE alteradas, `links.version` incrementado); `ris.fading(fo)` sobre a saída de desvanecimento SISO. Novo stream de RNG `ris`. |
| RL | Ação `ris_phase` (`Dict(sched, ris)`), exige `ris.control: external`; cenários de catálogo `6g_ris_uma`, `6g_ris_drl`. |

## Mudanças na v1.9

Agregação de portadoras, fatiamento de rede e gerenciamento de feixes em FR2 (specs
[carrier_aggregation](specs/carrier_aggregation.pt.md), [slicing](specs/slicing.pt.md),
[beam_management](specs/beam_management.pt.md)). Aditiva: um cenário sem `carriers:`, `slicing:` ou `beam_management:`
é executado exatamente como na v1.8 (idêntico bit a bit; goldens inalterados). As três seções ainda não podem ser combinadas
entre si (rejeitado na validação).

| Área | Adição |
|---|---|
| Contexto | `SlotContext.ca` (`CaInfo`, padrão `None`), exportado por `vektorran.core.interfaces`; um contexto por portadora componente. |
| Config | `ScenarioConfig.carriers` (`CarrierAggregationConfig`: CCs secundárias, `max_ccs_per_ue`, `capable_fraction`, `policy: independent \| cross_cc_pf`, `power_split: per_cc \| shared`); `vektorran.core.config.tabulated_n_rb`. `ScenarioConfig.slicing` (`SlicingConfig`: `slices` [`SliceConfig`], `allocator`, `period_slots`, `default_slice`). `ScenarioConfig.beam_management` (codebook, feixes do UE, P1/P2/P3, relatórios, falha de feixe, bloqueio, `scheduler`). `resolved()` e os dumps de configuração omitem as seções quando não usadas. |
| Kinds | `beam_scheduler` (`BeamScheduler`: `select(slot, view, rng)`; contratos `beam_scheduler_shapes`, `_deterministic`, `_serves_demand`, recomendados `_idle_without_demand`, `_no_starvation`). `slice_allocator` (`SliceAllocator`: `budgets(slot, state, rng)`; contratos `slice_budget_valid`, `slice_budget_deterministic`). |
| MAC | `MetricScheduler.rb_allowed` (`[C,B]` bool ou `None`) restringe `_assign_new` e o escalonador MILP a um conjunto de PRBs. Novo escalonador `sliced` (dois níveis). |
| Motor | `Simulator.ca` (`CarrierAggregationPath`: `contexts()`, `set_allocation(k, alloc)`, `clear_allocation(k)`, `configured`, `infos()`); `Simulator.bm` (`BeamPath` ou `None`); `Simulator.reset` envolve o `mac.scheduler` em `scheduler/sliced` quando `slicing:` está definida. Novos streams de RNG `slicing` e `beam`. |
| Relatório | Com CA: chaves por CC `ue.cc_served_bits`, `ue.cc_n_rb`, `ue.cc_tbs_bits`, `ue.cc_sinr_eff_db`, `cell.cc_rb_used`, `cell.cc_served_bits`, `extra["cc_reports"]`; os campos aditivos são agregados sobre as CCs; o conjunto de dados de resultados pode ter uma dimensão `cc`. Com fatiamento: `extra["slicing"]` (`SliceSlotStats`). Com gerenciamento de feixes: `ue.serving_beam`, `ue.beam_misalignment_db`, `ue.beam_recovery`, `extra["beam"]` e KPIs de feixe em `Simulator.summary()`. |
| RL | Ações `slice_shares` e `beam_select`, observações `slice_features` e `beam_features`, recompensa `slice_sla`; o núcleo de RL rejeita uma ação de escalonamento sem `slice_aware = True` em um cenário com fatiamento. |

## Mudanças na v1.10

RIC near-RT no estilo O-RAN (spec [oran](specs/oran.pt.md), tutorial
[17](tutorials/17-oran-xapp.pt.md)). Aditiva: um cenário sem `oran:` é executado exatamente como na v1.9 (idêntico
bit a bit; `vektorran.oran` não é importado), assim como uma execução cujos xApps não enviam controles.

| Área | Adição |
|---|---|
| Kinds | `xapp` (`XAppProtocol`: `start(node) -> [KpmSubscription]`, `on_indication(report)`, `control() -> [RcControl]`; classe base `vektorran.oran.XApp`; contratos `xapp_controls_valid`, `xapp_deterministic`, recomendado `xapp_period_near_rt`). Embutidos `slice_delay_balancer`, `pf_fairness_tuner`. |
| Config | `ScenarioConfig.oran` (`OranConfig`: `enabled`, `xapps` [especificações de componentes do kind `xapp`], `control_delay_slots`, `near_rt_bounds`, `on_invalid: raise \| drop`); omitida dos dumps quando não usada. Cenário de catálogo `oran_slicing`. |
| Motor | `Simulator.ric` (`NearRtRic` ou `None`): criado no `reset` a partir da seção `oran:`, ou acoplado com `NearRtRic.attach(sim, xapps)`; chamado ao fim de cada slot, depois dos observadores; os controles são aplicados por meio de `Simulator.events`. Novo stream de RNG `oran` (um por xApp). |
| MAC | Atributos de classe `MetricScheduler.supports_ue_weight` (padrão `False`) e `MetricScheduler.runtime_params` (padrão vazio), definidos nos escalonadores embutidos que aceitam pesos por UE e mudanças de parâmetros durante a execução; constante `vektorran.mac.base.RUNTIME_BASE`. Eles não alteram nenhuma decisão de escalonamento. |
| RL | `vektorran.oran.env.XAppEnv` (Gymnasium; um passo = um período de controle; extra `[rl]`). |

## Mudanças na v1.11

Escopo de nós e política de conflito da O-RAN (spec [oran](specs/oran.pt.md) §2.1, §5.1, §5.2, §12). Aditiva: com
os padrões `node_scope: ran` e `conflict: last_wins`, toda execução é idêntica bit a bit à da v1.10.

| Área | Adição |
|---|---|
| Config | `OranConfig.node_scope: ran \| per_gnb`, `OranConfig.conflict: last_wins \| reject \| priority`, `OranConfig.claim_ttl_slots` (tempo de vida das reivindicações; padrão: o período de relatório do xApp), `OranConfig.max_log` (registros de conflito e de liberação mantidos; padrão 10 000). |
| xApps | Parâmetros `nodes` (`None`, um id ou uma lista de ids) e `priority` (inteiro, padrão 0) em `XApp.Params`; `XApp.start` guarda a visão restrita ao escopo em `self.node`. `nodes` é estrito (`True`, `1.0` e `"1"` são rejeitados). O `pf_fairness_tuner` embutido recusa um escopo parcial (ele altera um parâmetro de alcance global). |
| Modelo de dados | `KpmSubscription.node`; `E2NodeInfo.node_scope`, `node`, `cells`, `node_ids`, `node_cells()`, `select()`, `scope_cells`, `full_scope`, `in_scope()`; `KpmReport.node`, `cells`, `ue_mask`; `RcControl.claims()`; constantes `NODE_SCOPES`, `RAN_WIDE_CONTROLS`. |
| RIC | `NearRtRic(node_scope=, conflict=, claim_ttl_slots=, max_log=)`, `NearRtRic.conflicts` (`ConflictRecord`, com `n_targets`), `released`, `n_conflicts`, `n_released`, `scopes`, `priorities`, `view()`, `log(max_rows, tail=)`, `nodes()`; `ControlRecord.to_dict()`, `ConflictRecord.to_dict()`; `CONFLICT_POLICIES`, `MAX_TARGET_LABELS`, `DEFAULT_MAX_LOG`; `vektorran.oran.e2node.node_table()`; `vektorran.oran.service` (inclusive `run_oran_job`). |
| MCP / GUI | Ferramentas `list_xapps`, `describe_e2_nodes`, `run_oran`; cartão O-RAN e log do RIC na aba Execução. |
