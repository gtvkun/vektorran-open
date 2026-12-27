# 14. Redes não terrestres: um satélite LEO com K_offset

Um satélite LEO a 600 km atende 19 feixes de 50 km. Cada feixe é uma célula. Em relação a uma célula terrestre, três
coisas mudam. A perda de percurso é de cerca de 125 dB no centro do feixe e a borda do feixe é só 3 dB pior. A
interferência entre células do reúso 1 é forte: a SINR de geometria mediana é de cerca de −1 dB. E o tempo de ida e
volta de cerca de 17 ms atrasa todo HARQ-ACK e todo relatório de CSI. Este tutorial executa o cenário do catálogo, confere a
geometria e a calibração, e mede o custo do atraso na vazão e o efeito da desabilitação do feedback de HARQ. Fundamentos
e equações estão na [spec](../specs/ntn.pt.md).

## 1. Executar o cenário

```bash
vektor run ntn_leo600 --slots 1000
vektor run ntn_geo --slots 1000          # GEO: K_offset = 523 slots, feedback de HARQ desabilitado
```

O `ntn_leo600` é composto apenas por componentes de plugin:

```yaml
deployment: {name: ntn_beams, params: {orbit: leo600, param_set: set1, elevation_deg: 90, n_tiers: 2, ue_per_beam: 5}}
channel:
  los:       {name: ntn_38811, params: {scenario: suburban_rural}}
  pathloss:  {name: ntn_38811, params: {scenario: suburban_rural}}
  shadowing: {name: ntn_38811, params: {scenario: suburban_rural}}
  fading:    {name: ntn_tdl,   params: {profile_los: C, profile_nlos: A}}
  antenna:   {name: ntn_satellite, params: {orbit: leo600, ue_antenna: handheld}}
phy:
  csi:  {name: ntn_delayed, params: {base: {name: cqi, params: {period_slots: 10}}}}   # idade += K_offset
  harq: {name: nr_ntn, params: {n_processes: 32}}                                       # K_offset a partir do RTT
```

Mude a elevação (`--set deployment.params.elevation_deg=30`), a órbita (`leo1200`, `geo`) ou o conjunto de parâmetros
(`set2`) com `--set`. Uma portadora acima de 6 GHz seleciona as tabelas e as configurações predefinidas de banda Ka. Nenhum cenário
terrestre é alterado.

## 2. Geometria, atraso e Doppler

O plano é uma projeção azimutal equidistante centrada no nadir, então os componentes recuperam a distância oblíqua e
a elevação exatas de cada enlace:

```python
from vektorran.core.engine import Simulator
from vektorran.ntn import geometry as geo

sim = Simulator("ntn_leo600")
slant, elev, nadir = geo.layout_geometry(sim.layout.cell_pos_m[:1], sim.ues.pos_m)   # [1, U]: um satélite
print(elev.min(), elev.max())                          # 79,7 .. 89,5 graus
print(1e3 * slant.min() / geo.SPEED_OF_LIGHT)          # 2,00 ms só de ida
print(geo.doppler_hz(sim.ues.pos_m, 600e3, sim.info.fc_hz).max())   # 8,2 kHz antes da pré-compensação
print(sim.harq.k_offset)                               # 17 slots: serviço 600 km + alimentação 1932 km, ida e volta
```

`geo.rtt_s` reproduz os RTTs de pior caso da TR 38.821 §5.3.2: 25,77 ms (LEO-600 transparente), 41,77 ms (LEO-1200)
e 541,46 ms (GEO).

## 3. Calibração reduzida

```python
from vektorran.ntn import calibration
r = calibration.run("leo600", "set1", reuse=1, n_drops=5)    # ~2 s, nenhum slot simulado
print(r["percentiles"])
```

| caso | perda de acoplamento 5 / 50 / 95 % [dB] | SINR de geometria 5 / 50 / 95 % [dB] |
|---|---|---|
| LEO-600 set-1, reúso 1 | 124,3 / 125,3 / 126,5 | −3,1 / −1,2 / 0,9 |
| LEO-600 set-1, reúso 3 | 124,3 / 125,3 / 126,5 | 7,4 / 8,2 / 8,4 |
| LEO-1200 set-1, reúso 1 | 130,3 / 131,4 / 132,6 | −3,1 / −1,2 / 0,9 |

A perda de acoplamento no centro do feixe é a forma fechada 154,0 dB de FSPL + gases − 30 dBi. O LEO-1200 acrescenta 6 dB
de perda por distância, compensados pela sua densidade de EIRP maior; assim, a SINR é a mesma. Com reúso 3 a SINR ganha cerca de
9 dB, mas cada feixe fica com só um terço da banda. A spec (§7) compara esses valores com as referências publicadas.

## 4. Custo da ida e volta

Estudo: 19 feixes com 1 UE por feixe (buffer cheio, PF), 1000 slots (1 s), μ = 0. Com um UE por feixe, os processos de
HARQ do UE limitam a sua taxa:

| configuração | vazão média por UE [Mbps] | UE 5 % [Mbps] | BLER | fração de retx |
|---|---:|---:|---:|---:|
| K_offset = 0 (como se o RTT fosse zero), 16 processos | 17,4 | 7,9 | 0,10 | 0,10 |
| K_offset = 17, 32 processos (Rel-17) | 11,5 | 5,7 | 0,11 | 0,11 |
| K_offset = 17, 16 processos | 9,6 | 4,7 | 0,17 | 0,16 |
| K_offset = 17, 8 processos | 5,4 | 2,4 | 0,43 | 0,39 |
| K_offset = 17, 16 processos, feedback de HARQ desabilitado | 13,4 | 5,3 | 0,24 | 0 |

```bash
vektor run ntn_leo600 --slots 1000 --set deployment.params.ue_per_beam=1 --set phy.harq.params.n_processes=16
vektor run ntn_leo600 --slots 1000 --set deployment.params.ue_per_beam=1 --set phy.harq.params.n_processes=16 \
    --set phy.harq.params.feedback_disabled=all --set phy.harq.params.max_tx=1
```

* Um processo fica ocupado por cerca de K1 + K_offset + 1 ≈ 22 slots. Com 16 processos o UE não pode ser escalonado em
  todo slot ("HARQ stalling"), e é por isso que a Rel-17 subiu o limite para 32.
* A CSI fica K_offset slots mais defasada e o OLLA reage K_offset slots mais tarde. A BLER sobe quando os processos
  acabam, porque a adaptação de enlace passa a trabalhar com feedback ainda mais defasado.
* Com o feedback desabilitado o processo fica livre no slot seguinte, então a taxa de pico volta. O preço é uma BLER
  residual de cerca de 24 % que o RLC (ou `on_max_tx_failure: requeue`) precisa recuperar, e o OLLA não recebe
  feedback. Uma implantação real usaria uma tabela de MCS ou um alvo de BLER mais conservador nesses processos.

Com 5 UEs por feixe (o cenário do catálogo) o escalonador intercala UEs, então a paralisação (stall) pesa menos (2,6 Mbps por UE com
32 ou 16 processos, 3,5 Mbps com K_offset = 0).

## 5. Feixes móveis, Doppler residual, GEO

```bash
# feixes que se movem com o satélite (deriva no solo de 6,9 km/s no referencial do satélite)
vektor run ntn_leo600 --set mobility.name=ntn_earth_moving --set simulation.ls_update_distance_m=50
# 2 % do Doppler do satélite sobram após a pré-compensação do UE: CSI envelhece mais rápido
vektor run ntn_leo600 --set channel.fading.params.sat_doppler_residual=0.02
```

O `ntn_geo` usa K_offset ≈ 523 slots para GEO, e todo processo opera com feedback desabilitado. Esperar meio segundo por
ACK deixaria os processos ociosos quase o tempo todo.

## 6. Para escalonadores com DRL

Os componentes NTN emitem os mesmos relatórios que os terrestres, então os ambientes de RL funcionam sem mudança.
Observações úteis: `sim.harq.k_offset`, `sim.csi.delay_slots`, os processos livres (`sim.harq.free_process(slot)`) e
`ue["wideband_sinr_db"]`. O longo atraso entre ação e recompensa (K_offset) é um teste natural de atribuição de
crédito. A desabilitação de feedback por processo (`feedback_disabled: [0, 1, 2, 3]`) dá um espaço de ações que mistura
processos rápidos e confiáveis.
