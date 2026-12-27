# Tutorial 4 — Estudo de QoS: mistura de tráfego e CDF de atraso

**Objetivo:** simular uma mistura de tráfego VoIP, vídeo e FTP com QoS definida pelo 5QI.
Comparar escalonadores sensíveis ao atraso e sensíveis ao canal por grupo de tráfego (goodput,
percentis de atraso, violações de PDB, perdas) e traçar a CDF do atraso de pacote.

**Arquivos:** `examples/04_qos/qos_loaded.yaml`, `examples/04_qos/qos_study.py`

## 1. O modelo de tráfego

O cenário do catálogo [`qos_mix`](../catalog/scenario__qos_mix.md) estende o `3gpp_uma` com o
modelo de tráfego `mix`. Os UEs são divididos em grupos, e cada grupo tem seu próprio modelo e
5QI (TS 23.501 Tabela 5.7.4-1):

| grupo | modelo | 5QI | PDB | notas |
|---|---|---|---|---|
| voip (40 %) | `voip`: 40 B a cada 20 ms na fala, SID no silêncio | 1 | 100 ms | GBR, RLC UM |
| video (30 %) | `video_ngmn`: 8 fatias Pareto por quadro de 100 ms | 2 | 150 ms | GBR 1 Mbit/s, RLC UM |
| ftp (30 %) | `ftp3`: arquivos de 0,5 MB, chegadas de Poisson | 9 | 300 ms | não GBR, **RLC AM** (ARQ) |

O invólucro `rlc_am` retransmite os dados FTP que falharam no HARQ (TS 38.322). VoIP e vídeo
usam o modo UM; assim, uma falha de HARQ resulta em um pacote perdido. Cada pacote é acompanhado da
chegada até a entrega, o que dá estatísticas de atraso exatas.

O `qos_mix` tem carga leve; por isso, todos os escalonadores cumprem os orçamentos. O
`qos_loaded.yaml` aumenta a carga da rede:

```yaml
extends: qos_mix
name: qos_loaded
carrier: {bandwidth_mhz: 10}
deployment:
  params: {n_rings: 1, ue_per_cell: 20}
traffic:
  params:
    inner:
      params:
        # listas são substituídas, não mescladas: repita todos os grupos
        groups:
          - {name: voip, model: voip, fraction: 0.4, five_qi: 1}
          - {name: video, model: video_ngmn, fraction: 0.3, five_qi: 2, gbr_bps: 1000000}
          - {name: ftp, model: ftp3, fraction: 0.3, five_qi: 9, params: {file_size_bytes: 500000, lambda_per_s: 1.0}}
```

## 2. QoS por grupo a partir do Python

O componente de tráfego guarda estatísticas por UE e por pacote. Depois de uma execução:

```python
sim = Simulator("examples/04_qos/qos_loaded.yaml", seed=1, overrides={"mac.scheduler": "mlwdf"})
sim.run(1000)
groups = sim.traffic.summary_by_group(duration_s=1000 * sim.info.slot_duration_s)
# {"voip": {"five_qi": 1, "goodput_bps": ..., "delay_mean_s": ..., "delay_p95_s": ...,
#           "pdb_violation_ratio": ..., "packet_loss_ratio": ...}, "video": {...}, "ftp": {...}}

rec = sim.traffic.queue.rec               # um registro por pacote entregue
delay_s, ue = rec["delay_s"], rec["ue"]   # + bits, instante de chegada, etiqueta
group_of_ue = sim.traffic.group           # [U] índice do grupo
per_ue = sim.traffic.stats()              # arrays [U]: delay_p95_s, packet_loss_ratio, ...
```

## 3. Execute o estudo

```bash
python examples/04_qos/qos_study.py --plot delay_cdf.png
python examples/04_qos/qos_study.py --schedulers proportional_fair,mlwdf,exp_pf,log_rule,fls
```

Saída (21 células, 420 UEs, 10 MHz, 1000 slots, semente 1):

| escalonador | grupo | 5QI | goodput Mbit/s | atraso médio ms | atraso p95 ms | violação de PDB | PLR |
|---|---|---|---|---|---|---|---|
| proportional_fair | voip | 1 | 1.62 | 0.9 | 2.0 | 0.023 | 0.027 |
| proportional_fair | video | 2 | 7.61 | 1.2 | 2.5 | 0.011 | 0.014 |
| proportional_fair | ftp | 9 | 200.90 | 231.5 | 416.4 | 0.051 | 0.000 |
| mlwdf | voip | 1 | 1.62 | 1.2 | 2.5 | 0.023 | 0.027 |
| mlwdf | video | 2 | 7.60 | 1.6 | 3.5 | 0.012 | 0.014 |
| mlwdf | ftp | 9 | 202.15 | 230.8 | 414.9 | 0.051 | 0.000 |
| exp_rule | voip | 1 | 1.52 | 12.8 | 58.2 | 0.030 | 0.032 |
| exp_rule | video | 2 | 6.82 | 17.7 | 81.0 | 0.018 | 0.018 |
| exp_rule | ftp | 9 | 199.68 | 231.8 | 448.1 | 0.068 | 0.000 |
| max_ci | voip | 1 | 1.45 | 6.8 | 48.5 | 0.091 | 0.094 |
| max_ci | video | 2 | 6.74 | 10.8 | 72.0 | 0.057 | 0.057 |
| max_ci | ftp | 9 | 228.05 | 181.1 | 267.6 | 0.017 | 0.000 |

O que a tabela mostra:

* **max_ci** serve melhor os UEs FTP com bons canais. Tem o maior goodput FTP e o menor atraso
  FTP, mas deixa sem serviço os UEs de VoIP/vídeo da borda da célula (violações de PDB de
  9 % / 6 %).
* **proportional_fair** e **mlwdf** cumprem facilmente os orçamentos de tempo real aqui. A
  carga RT é pequena, e a ponderação por atraso do M-LWDF só reordena pacotes que já estão no
  prazo (1–2 ms). As violações de VoIP/vídeo deles (≈ 2 % / 1 %) são quase todas falhas de HARQ
  sobre RLC UM (PLR ≈ violações), e não atrasos de escalonamento.
* **exp_rule** com as constantes padrão pondera os UEs RT uns contra os outros com tanta força
  que as caudas crescem (p95 de 58–81 ms). Isso mostra que as constantes da regra importam
  (`schedulers.md`).

Outros ajustes são `traffic.params.inner.params.groups[*].params` (tamanho de arquivo, taxas),
`mac.tc_slots` (a constante de tempo do PF) e o 5QI de cada grupo (PDB e prioridade vêm da
TS 23.501).

## 4. A CDF de atraso

Com `--plot`, o script desenha um painel por grupo. O eixo x é o atraso de pacote em escala
logarítmica, e há uma curva por escalonador. Uma CDF mostra o que as médias escondem: quanto
da distribuição de atraso de cada escalonador está perto do PDB. Essa cauda é o que importa
para VoIP/vídeo. A vazão média não a mostra.

```python
x = np.sort(1e3 * delay_s[group_of_ue[ue] == 0])          # atrasos de VoIP em ms
plt.plot(x, np.arange(1, x.size + 1) / x.size)
```

!!! tip "Uma recompensa de QoS para DRL"
    As mesmas grandezas por grupo (`pdb_violation_ratio`, `delay_p95_s`, satisfação de GBR)
    são termos de custo naturais para um escalonador com RL restrito. Veja o
    [Tutorial 8](08-rl.pt.md).
