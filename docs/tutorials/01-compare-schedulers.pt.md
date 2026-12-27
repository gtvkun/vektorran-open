# Tutorial 1 — Executar e comparar escalonadores no 3GPP UMa

**Objetivo:** executar o cenário embutido TR 38.901 Urban Macro e comparar quatro escalonadores
sobre o mesmo canal e o mesmo tráfego. Depois, ler os resultados corretamente: uma semente
contra várias sementes, e métricas resumidas contra distribuições por UE.

**Script:** `examples/01_compare_schedulers.py`

## 1. Conheça o cenário

```bash
vektor scenarios
vektor run 3gpp_uma --show-config      # configuração totalmente resolvida
```

O `3gpp_uma` tem 19 sítios × 3 setores com wrap-around, ISD 500 m, 3,5 GHz e 20 MHz a 30 kHz
(51 PRB). Tem 10 UEs por setor (80 % internos), desvanecimento TDL, o painel de antenas do
38.901, relatórios de CQI com atraso, MIESM, OLLA, HARQ do NR, tráfego de buffer cheio e
proportional fair. A sua [página no catálogo](../catalog/scenario__3gpp_uma.md) lista cada
componente e parâmetro.

## 2. Uma execução

```bash
vektor run 3gpp_uma --slots 300
vektor run 3gpp_uma --slots 300 --set mac.scheduler=round_robin --out results/rr
```

`--set` sobrescreve qualquer campo usando caminhos com pontos. `--out` grava `summary.json`,
`provenance.json` e `results.nc` (veja [analisar resultados](../howto/analyze-results.pt.md)).

## 3. Compare escalonadores a partir do Python

O núcleo do script:

```python
from vektorran import Simulator, load_scenario

base = load_scenario("3gpp_uma")
for name in ["round_robin", "proportional_fair", "max_ci", "bet"]:
    sim = Simulator(base.with_overrides({"mac.scheduler": name}), seed=1)
    res = sim.run(300)
    print(name, res.summary["mean_ue_tput_mbps"], res.summary["p5_ue_tput_mbps"], res.summary["jain_index"])
```

```bash
python examples/01_compare_schedulers.py                     # 300 slots, ~2 min
python examples/01_compare_schedulers.py --plot ue_cdf.png   # + CDF da vazão por UE
python examples/01_compare_schedulers.py --quick             # 7 sítios, 30 slots
```

Saída (57 células, 570 UEs, 300 slots, semente 1):

| escalonador | vazão média por UE [Mbit/s] | vazão 5 % | vazão mediana | vazão da célula [Mbit/s] | Jain | BLER |
|---|---|---|---|---|---|---|
| round_robin | 2.647 | 0.281 | 1.890 | 26.47 | 0.597 | 0.101 |
| proportional_fair | 3.606 | 0.421 | 2.887 | 36.06 | 0.662 | 0.081 |
| max_ci | 6.471 | 0.000 | 0.000 | 64.71 | 0.156 | 0.052 |
| bet | 1.412 | 0.626 | 1.308 | 14.12 | 0.806 | 0.114 |

Os quatro escalonadores se comportam como a teoria prevê:

* **max_ci** maximiza a vazão da célula, mas deixa mais da metade dos UEs sem serviço
  (mediana 0).
* **bet** iguala as vazões. Tem o melhor percentil de 5 % e o melhor índice de Jain, e a menor
  vazão da célula.
* **proportional_fair** supera o round robin tanto na média quanto na borda da célula. Esse é o
  ganho de diversidade multiusuário em relação a um RR no domínio do tempo.

## 4. Por que a comparação é justa: números aleatórios comuns

Todo simulador criado com `seed=1` sorteia implantação, sombreamento, desvanecimento, tráfego
e decodificação do HARQ a partir de **fluxos aleatórios separados, um por finalidade**. Assim,
trocar o escalonador não muda o canal que os UEs veem. A diferença entre duas linhas é o efeito
do escalonador, e não ruído de uma realização diferente. Veja
[reprodutibilidade](../howto/reproducibility.pt.md).

## 5. Várias sementes e intervalos de confiança

Uma semente corresponde a uma realização (posições dos UEs). Para tirar conclusões, use várias
sementes. A CLI faz isso e informa um intervalo de confiança de 95 %, pareado contra a primeira variante:

```bash
vektor compare --scenario 3gpp_uma --schedulers round_robin,proportional_fair,max_ci,bet \
    --slots 300 --seeds 5 --workers 4 --markdown \
    --metrics mean_ue_tput_mbps,p5_ue_tput_mbps,jain_index
```

!!! tip "Quantos slots?"
    `avg_tput_bps` (o R̄ do PF) é uma EWMA com `mac.tc_slots` = 100 no `3gpp_uma`. Simule por
    pelo menos algumas vezes `tc_slots` e, para o percentil de 5 %, use realizações (sementes)
    suficientes para reunir algumas centenas de UEs. Execuções curtas (como `--quick`) só verificam se o
    código funciona.

## Próximos passos

* [Tutorial 2](02-extend-scenario.pt.md): crie sua própria variante do `3gpp_uma`.
* [Tutorial 3](03-new-scheduler.pt.md): acrescente seu próprio escalonador a esta comparação.
