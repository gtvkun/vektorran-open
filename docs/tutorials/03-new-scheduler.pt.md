# Tutorial 3 — Escrever um escalonador novo a partir do proportional fair

**Objetivo:** criar um escalonador *herdando* de `proportional_fair`, dar a ele parâmetros e
uma ficha, fazê-lo passar nos testes de contrato e compará-lo com o pai.

**Arquivos:** `examples/03_new_scheduler/pf_delay/` (gerado e depois editado) e `compare.py`

O exemplo é um *PF reforçado por atraso*. A métrica PF dos UEs de tempo real é multiplicada
por um fator que cresce com o atraso de cabeça de fila (HOL) em relação ao seu orçamento de
atraso de pacote (PDB):

$$
m_{u,b} = \frac{r_{u,b}}{\bar R_u}\,\Big(1 + w\,\frac{\mathrm{HOL}_u}{\mathrm{PDB}_u}\Big)^{\gamma}
\quad\text{(UEs de tempo real)},\qquad m_{u,b} = \frac{r_{u,b}}{\bar R_u}\quad\text{(demais)}.
$$

Com $w = 0$ é exatamente o PF. Trata-se de uma heurística didática, não de uma regra
publicada.

## 1. Gere a pasta

```bash
vektor new scheduler --from proportional_fair --name pf_delay --dir examples/03_new_scheduler
```

```text
pf_delay/
  pf_delay.py        # class PfDelay(ProportionalFair) + @register("scheduler", "pf_delay", ...)
  test_pf_delay.py   # testes de contrato + execução de fumaça do example.yaml
  example.yaml       # extends: minimal, plugins: [./pf_delay.py], mac.scheduler: pf_delay
```

## 2. Edite o módulo

A maioria dos escalonadores deriva de `MetricScheduler`. Você implementa só
`metric(ctx) -> [U, B]` (o maior vence). A classe base faz o resto: retransmissões HARQ
primeiro, elegibilidade (com dados, processo HARQ livre, sem interrupção por handover), o argmax por
célula e por RB, a limitação pelo buffer e MCS/TBS pela adaptação de enlace configurada. O `pf_delay.py`
editado:

```python
@register(
    "scheduler",
    "pf_delay",
    summary="Delay-boosted PF: r/R̄ · (1 + w·HOL/PDB)^γ for real-time UEs (tutorial example).",
    references=[
        "A. Jalali, R. Padovani, R. Pankaj, 'Data throughput of CDMA-HDR ...', IEEE VTC2000-Spring",
        "M. Andrews et al., 'Providing quality of service over a shared wireless link', IEEE Commun. Mag. 39(2), 2001",
        "3GPP TS 23.501 Table 5.7.4-1 (packet delay budget per 5QI)",
    ],
    author="VektorRAN tutorial",
    status="experimental",
)
class PfDelay(ProportionalFair):
    class Params(ProportionalFair.Params):          # herda alpha, beta, buffer_aware, ...
        weight: float = Field(4.0, ge=0, description="Weight w of the normalized HOL delay.")
        gamma: float = Field(1.0, ge=0, description="Exponent γ of the delay boost.")

    def metric(self, ctx: SlotContext) -> np.ndarray:
        m = super().metric(ctx)  # PF: r / R̄, formato [U, B]
        p = self.params
        rt = np.asarray(ctx.qos.is_rt, dtype=bool)
        hol_norm = np.asarray(ctx.hol_delay_s) / np.maximum(np.asarray(ctx.qos.pdb_s), 1e-6)
        boost = np.where(rt, (1.0 + p.weight * hol_norm) ** p.gamma, 1.0)  # [U]
        return m * boost[:, None]
```

As regras essenciais:

* **Vetorizado.** Trabalhe com arrays `[U]` / `[U, B]` inteiros. Nunca faça laço sobre UEs.
* **Números aleatórios** vêm somente de `ctx.rng` (o fluxo do escalonador). Assim, o mecanismo de
  números aleatórios comuns continua válido.
* **Todo parâmetro** tem valor padrão, limites, descrição e unidade
  (`json_schema_extra={"unit": ...}`). A ficha, a GUI e a documentação os leem dali.
* **Cite a fonte** em `references` (regra de clean-room, veja `CONTRIBUTING.md`).

Os campos disponíveis em `ctx` (`SlotContext`) estão listados em
[Interfaces](../INTERFACES.pt.md): `rate_rb_bps`, `avg_tput_bps`, `buffer_bits`, `hol_delay_s`,
`deadline_remaining_s`, `qos` (5QI, PDB, GBR, ...), `csi`, `harq_free`, `retx` e outros.

## 3. Teste

```bash
pytest examples/03_new_scheduler/pf_delay
vektor test scheduler pf_delay --plugin examples/03_new_scheduler/pf_delay/pf_delay.py
```

Os testes de contrato verificam invariantes de escalonador: no máximo um dono por RB e célula,
RBs só para UEs daquela célula que têm dados, MCS/TBS consistentes e determinismo para uma
semente. Eles também executam cada conjunto de parâmetros dos `examples` da ficha. Quando todos os
contratos obrigatórios passam, o `vektor test` sugere promover a ficha a `status="tested"`.

Também acrescentamos um teste unitário próprio: com `weight = 0`, a execução deve ser igual ao
`proportional_fair` bit a bit, graças aos números aleatórios comuns.

```python
def test_zero_weight_is_proportional_fair():
    base = {"mac.scheduler": {"name": "pf_delay", "params": {"weight": 0.0}}}
    a = Simulator("qos_mix", seed=3, overrides={**base, "deployment.params.n_rings": 1}).run(20).summary
    b = Simulator("qos_mix", seed=3, overrides={"mac.scheduler": "proportional_fair",
                                                "deployment.params.n_rings": 1}).run(20).summary
    assert a["sum_tput_mbps"] == b["sum_tput_mbps"]
```

## 4. Compare com o pai

Pela CLI (qualquer cenário, plugin carregado com `--plugin`):

```bash
vektor compare --scenario examples/04_qos/qos_loaded.yaml \
    --schedulers proportional_fair,mlwdf,pf_delay --slots 600 --seeds 3 \
    --plugin examples/03_new_scheduler/pf_delay/pf_delay.py
```

Também é possível fazer isso em Python, com uma varredura de parâmetros. Este é o
`compare.py`:

```python
import_path("examples/03_new_scheduler/pf_delay/pf_delay.py")   # registra scheduler/pf_delay
cfg = load_scenario("examples/04_qos/qos_loaded.yaml")
for spec in [{"name": "proportional_fair"},
             {"name": "pf_delay", "params": {"weight": 4.0}},
             {"name": "pf_delay", "params": {"weight": 20.0, "gamma": 2.0}}]:
    sim = Simulator(cfg.with_overrides({"mac.scheduler": spec}), seed=1)
    res = sim.run(600)
    print(spec, sim.traffic.summary_by_group(duration_s=600 * sim.info.slot_duration_s)["voip"])
```

```bash
python examples/03_new_scheduler/compare.py
```

Saída (cenário qos_loaded, 21 células, 420 UEs, 600 slots, semente 1). A linha `w=0` coincide
exatamente com o PF, como o teste unitário exige:

| escalonador | atraso p95 VoIP ms | atraso p95 vídeo ms | goodput FTP Mbit/s | vazão média por UE Mbit/s | Jain |
|---|---|---|---|---|---|
| proportional_fair | 2.0 | 2.5 | 163.68 | 0.411 | 0.053 |
| mlwdf | 2.5 | 3.5 | 164.32 | 0.413 | 0.053 |
| pf_delay w=0 (= PF) | 2.0 | 2.5 | 163.68 | 0.411 | 0.053 |
| pf_delay w=4 | 2.0 | 2.5 | 163.63 | 0.411 | 0.053 |
| pf_delay w=20, gamma=2 | 2.0 | 2.5 | 163.46 | 0.411 | 0.053 |

Interprete o resultado com cautela. Neste cenário, a carga de tempo real é pequena em comparação
com a capacidade da célula. Pacotes de VoIP e vídeo já são servidos em 2–3 ms pelo PF simples.
Por isso, o reforço por atraso quase não tem efeito, e todas as variantes de PF dão
resultados quase iguais. Para observar diferenças, aumente a carga de tempo real (mais UEs de
VoIP/vídeo, menos banda). O [tutorial de QoS](04-qos-study.pt.md) mostra como. Use `--seeds` para
verificar se uma diferença é significativa.

## 5. Use-o a partir de um cenário

O `example.yaml` mostra como um cenário carrega o módulo:

```yaml
extends: minimal
plugins: [./pf_delay.py]     # caminho relativo a este arquivo YAML
mac:
  scheduler: pf_delay
```

Para compartilhar o escalonador como pacote instalável, veja [Guia: plugins](../howto/plugins.pt.md).
Para incluí-lo no catálogo principal, siga o `CONTRIBUTING.md` §3.
