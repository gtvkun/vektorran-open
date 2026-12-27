# Tutorial 7 — Calibração contra o 3GPP (TR 38.901 §7.8.1, R1-165974)

**Objetivo:** reproduzir a calibração de larga escala do modelo de canal contra os resultados
que 21 empresas submeteram ao 3GPP. Depois, ler o critério de aceitação e traçar nossas CDFs
sobre a faixa de referência.

**Script:** `examples/07_calibration_plot.py` (usa `scripts/calibrate.py`)

## 1. O que é calibrado

O TR 38.901 §7.8.1 (Tabela 7.8-1) define uma calibração de *larga escala*. Não há
desvanecimento rápido, há uma coluna de antenas 10×1 por setor com inclinação elétrica (tilt), e leiautes
UMa / UMi-Street Canyon / InH-Office em 6, 30 e 70 GHz. As métricas são:

* **ganho de acoplamento** da célula servidora, CG = G_BS − PL + SF (= −perda de acoplamento);
* **geometria**: SINR de banda larga com todas as células em potência plena, com e sem ruído
  branco (SINR e SIR).

A referência é o 3GPP R1-165974 (RAN1 #85). É o resumo por e-mail da calibração de larga
escala, com as CDFs de 21 empresas. Guardamos só estatísticas resumidas entre empresas (média,
desvio-padrão, mínimo e máximo por percentil) em
`tests/calibration/r1_165974_large_scale.csv`. A proveniência de cada número está na
[referência de calibração](../calibration_reference.pt.md).

**Aceitação** (`specs/calibration.md`, eq. C-3; decisão do projeto): em p = 5, 10, 50, 90,
95 %,

$$|F_{VR}^{-1}(p) - \bar F_{ref}^{-1}(p)| \le \max(1\ \mathrm{dB},\ 2\,s(p)),$$

em que s(p) é a dispersão entre empresas. Além disso, a distância de Kolmogorov–Smirnov à CDF
de referência média deve ser ≤ 0,05.

## 2. Execute uma campanha

```bash
python examples/07_calibration_plot.py --campaign uma:6 --plot uma6.png   # 20 sorteios, ~20 s
python examples/07_calibration_plot.py --campaign inh:30 --drops 5
python scripts/calibrate.py                     # as 9 campanhas, 20 sorteios (~3 min)
VEKTORRAN_SLOW=1 pytest tests/calibration       # o mesmo, como teste
```

Saída para UMa em 6 GHz (20 realizações = 11 400 UEs, semente 1):

| métrica | p5 | p10 | p50 | p90 | p95 | KS |
|---|---|---|---|---|---|---|
| ganho de acoplamento, Δ [dB] (tol) | +0.17 (2.93) | +0.34 (2.25) | +0.27 (2.51) | +0.56 (1.60) | +0.19 (1.77) | 0.010 |
| SINR de geometria, Δ [dB] (tol) | −0.10 (2.82) | −0.11 (1.76) | −0.33 (1.00) | −0.48 (1.00) | −0.19 (1.00) | 0.023 |
| SIR de geometria, Δ [dB] (tol) | −0.46 (1.00) | −0.30 (1.00) | −0.65 (1.00) | −0.26 (1.00) | −0.14 (1.00) | 0.030 |

As 9 campanhas passam. A tabela completa está na
[referência de calibração](../calibration_reference.pt.md#11-resultados-vektorran-20-realizacoes-semente-1-as-9-campanhas-passam).
A SIR de UMa e UMi fica cerca de 0,5–0,7 dB abaixo da média de referência perto da mediana. Isso
está dentro da tolerância, mas é sistemático, e está anotado lá como ponto em aberto.

## 3. Como o script monta uma campanha

O `scripts/calibrate.py` não usa um caminho de código especial. Ele configura o cenário
`3gpp_uma` com sobrescritas para a Tabela 7.8-1: `channel.fading = flat`, o painel 10×1 com
inclinação de 102°/110°, a potência de TX e a banda por frequência, LOS de escritório aberto para
InH, e associação por ganho de acoplamento. Depois lê o próprio estado de enlace de larga escala
do motor (`sim.links`) após cada `reset(seed)`. Assim, os modelos calibrados são exatamente os
mesmos usados nas execuções em nível de sistema.

```python
cal = load_calibrate()                        # importa scripts/calibrate.py
camp = cal.Campaign("uma", 6.0)
samples = cal.run_campaign(camp, drops=20, seed=1)     # {métrica: [n_ue * sorteios]}
ref = cal.load_reference()
c = cal.compare(samples["geometry_sinr_db"], ref[("uma", 6.0, "geometry_sinr_db")])
c["delta"], c["tol"], c["pass"], c["ks"]
```

## 4. O que *ainda não* está calibrado

* A **calibração completa** do TR 38.901 §7.8.2 (com desvanecimento rápido: espalhamentos de
  atraso/ângulo, valores singulares; R1-165975) precisa de curvas de referência digitalizadas.
  Elas ainda não estão no repositório.
* Uma calibração em **nível de sistema** (CDFs de vazão / eficiência espectral, autoavaliação
  ITU-R M.2412 / 3GPP TR 37.910) está pendente. Os requisitos mínimos da ITU-R M.2410 estão
  listados na referência de calibração para comparação futura.

Contribuições de dados públicos de referência digitalizados são muito bem-vindas. Cite o
documento e a tabela exatos.
