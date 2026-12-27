# Tutorial 11 — Enlace de subida (PUSCH): controle de potência e TDD

**Objetivo:** simular o enlace de subida (UL, uplink), ajustar o controle de potência fracionário (P0, α) da TS 38.213
§7.1.1 e ver o compromisso entre a eficiência espectral da borda da célula e a média; depois
simular DL e UL juntos em um quadro TDD `DDDSU`. Por fim, colocar um agente de DRL no
escalonador de UL.

**Script:** `examples/11_uplink.py` · **Especificação:** [uplink](../specs/uplink.pt.md)

## 1. Como passar um cenário para o UL

Todo cenário simula o DL, a menos que defina `link`. O cenário do catálogo
[`3gpp_uma_ul`](../catalog/scenario__3gpp_uma_ul.md) estende o `3gpp_uma` com:

```yaml
link: ul
uplink:
  duplex: fdd
  power_control: {name: fractional, params: {p0_dbm: -87, alpha: 0.8, p_cmax_dbm: 23}}
  bsr: ideal                                       # full buffer: o gNB conhece os buffers
  csi: {name: ideal, params: {delay_slots: 2, period_slots: 1}}   # CSI de UL tipo SRS
  gnb_noise_figure_db: 5.0
```

Com `link: ul`, as seções de sempre (`mac.scheduler`, `traffic`, `phy.harq`,
`phy.link_adaptation`, `phy.link_abstraction`) configuram o UL, e as métricas genéricas
(`throughput`, `sinr`, `bler`) passam a medi-lo. A métrica `uplink` acrescenta os números
próprios do UL: potência de transmissão, headroom de potência (PHR), a fração de transmissões
limitadas em potência e a interferência sobre o térmico (IoT).

```python
from vektorran import Simulator

sim = Simulator("3gpp_uma_ul", seed=1, overrides={"deployment.params.n_rings": 1})
s = sim.run(200).summary
print(s["ul_avg_se_bps_hz"], s["ul_p5_user_se_bps_hz"], s["ul_tx_power_p50_dbm"], s["ul_phr_p50_db"])
```

Qualquer cenário funciona da mesma forma, por exemplo
`Simulator("minimal", overrides={"link": "ul"})`.

## 2. O que o motor faz no UL

O gNB conhece a perda de percurso de cada UE, então a potência pedida pelo UE por PRB é
`P0 + 10·log10(2^μ) + α·PL`. Um UE que recebe M PRBs transmite
`min(23 dBm, PSD + 10·log10 M)`. O escalonador vê três campos próprios do UL no contexto do
slot:

- `ctx.phr_db`, o headroom reportado de um PUSCH de 1 PRB. Um UE com headroom PH consegue
  preencher no máximo `10^(PH/10)` PRBs com a PSD cheia. Com `uplink.phr_aware: true` (padrão),
  o buffer que o escalonador vê é limitado ao que esses PRBs carregam, e os demais PRBs vão para
  outros UEs.
- `ctx.bsr_bits`, o buffer que o gNB conhece pelos relatórios de estado de buffer (BSR).
- `ctx.sinr_est_db` / `bits_per_rb`, estimados pelo SRS com a interferência medida no slot de
  UL anterior.

A SINR de cada PRB do PUSCH usa a interferência dos UEs que as **outras células escalonaram
naquele PRB no mesmo slot**. Por isso, um escalonador que muda a própria alocação muda a
interferência que os vizinhos veem.

## 3. Varredura do controle de potência

```
python examples/11_uplink.py --workers 2        # 13 pontos (α, P0), 57 células, 400 slots, 2 sementes
python examples/11_uplink.py --quick            # 3 pontos, 21 células, 40 slots
```

A grade cobre a compensação total (α = 1) e dois ajustes fracionários (α = 0,8 e 0,6). Para
cada ponto o script imprime a SE média por célula, a SE do usuário no 5º percentil, a SINR
média do PUSCH, a IoT, a fração de transmissões em P_CMAX e a BLER inicial. Os resultados da
varredura completa estão em
[uplink](../specs/uplink.pt.md) §11.
O que observar:

- **α = 1:** aumentar o P0 eleva, ao mesmo tempo, a PSD recebida de todos os UEs e a
  interferência. A SINR satura e mais UEs chegam a P_CMAX; assim, a SE da borda cai depois de um ponto ótimo.
- **α < 1:** UEs perto do seu gNB transmitem com PSD recebida maior, o que aumenta a SE média.
  Os UEs da borda recebem menos e interferem menos nos vizinhos. O melhor P0 cresce à medida que
  α diminui (cerca de −106, −87 e −68 dBm para α = 1; 0,8; 0,6).
- Os valores absolutos são baixos porque, neste modelo, o gNB tem uma única antena de recepção
  (sem combinação na recepção). Compare as tendências entre ajustes, não com os requisitos do
  IMT-2020.

## 4. TDD: DL e UL na mesma execução

O [`3gpp_uma_tdd`](../catalog/scenario__3gpp_uma_tdd.md) usa `link: both` com o padrão `DDDSU`.
O slot especial conta como DL. Cada enlace usa só os próprios slots. As vazões são médias sobre
todos os slots, então incluem os fatores de duplexação de 4/5 e 1/5.

```python
sim = Simulator("3gpp_uma_tdd", seed=1, overrides={"deployment.params.n_rings": 1})
for _ in range(10):
    rep = sim.step()
    ul = rep.extra["ul_report"]
    print(rep.slot, sim.duplex.slot_type(rep.slot), rep.cell["rb_used"].sum(), ul.cell["rb_used"].sum())
```

Quando você mesmo conduz o motor, `begin_slot()` devolve o contexto de DL e `sim.ul_ctx` guarda o
de UL. Chame `end_slot(alocacao_dl, alocacao_ul)`, ou `step(action=..., ul_action=...)` para os
ganchos de pontuação/RL.

## 5. Um agente de DRL no UL

O ambiente gymnasium funciona no UL sem mudanças de código. Passe a sobrescrita de cenário
`link: ul`. A observação `ul_ue_features` acrescenta o PHR e o BSR normalizados aos atributos por
UE de sempre:

```python
from vektorran.rl.env import VektorRanEnv

env = VektorRanEnv("drl_small", overrides={"link": "ul"}, observation="ul_ue_features")
obs, _ = env.reset(seed=0)
print(env.core.observation.features)    # (..., 'phr', 'bsr')
```

A ação neutra (todas as pontuações iguais a 0) reproduz o proportional fair no UL slot a slot
(`tests/test_rl_uplink.py`), então o agente parte do PF exatamente como no DL. Um UE limitado em
potência (coluna PHR perto de 0) não ganha nada com PRBs extras. Um agente que aprende isso
libera PRBs para os outros UEs.

## Próximos passos

- Ative a malha fechada: `uplink.power_control.params.closed_loop: accumulated` com um
  `sinr_target_db`.
- Troque `bsr: ideal` por `bsr: periodic` com tráfego em rajadas (`traffic: ftp3`) para ver o
  atraso de BSR/SR na latência do UL.
- Escreva seu próprio componente `ul_power_control`: ele precisa de `psd_dbm`, `tx_power_dbm`,
  `headroom_db` e `tpc`. Os contratos são verificados com `vektor test ul_power_control <nome>`.
