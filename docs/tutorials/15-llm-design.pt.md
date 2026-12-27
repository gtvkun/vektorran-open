# 15. Projeto assistido por LLM: escalonadores e termos de recompensa evoluídos

No [tutorial 9](09-llm-mcp.pt.md) um LLM *conduz* o VektorRAN pelo servidor MCP. Aqui o LLM *escreve o
código*, e o simulador atribui a nota. Há dois laços:

* `vektor llm evolve-scheduler` evolui uma métrica de escalonamento `metric(v)`. Funciona no espírito do
  FunSearch (Romera-Paredes et al., Nature 2024): o laço mantém um banco de programas, mostra os melhores ao
  LLM e pede um melhor.
* `vektor llm design-reward` projeta um termo de recompensa DRL. Funciona no espírito do Eureka (Ma et al.,
  ICLR 2024): o LLM propõe recompensas, cada uma treina uma execução DRL curta, e um resumo em texto do
  treinamento volta ao LLM.

Todo comando desta página é executado **offline** com o backend determinístico `mock`, o que permite
acompanhar sem chave de API. A §4 mostra como trocar para um modelo real. A especificação está na
[spec](../specs/llm_design.pt.md). Os números abaixo vêm de um notebook com o VektorRAN 0.1.0.dev0 e são
exatos para o backend mock.

!!! warning "Código gerado é código hostil"
    Os laços nunca importam um candidato no seu processo Python. Cada candidato passa pela verificação
    estática do servidor MCP, depois pelos testes de contrato, e só então é executado, apenas no sandbox em
    subprocesso. O sandbox tem um ambiente mínimo sem chaves de API, um timeout, limites de CPU e memória e
    um audit hook que bloqueia processos, sockets e acesso a arquivos. Leia o
    [modelo de ameaça](../mcp.pt.md#modelo-de-ameaca) antes de executar um modelo real com um objetivo escrito por
    outra pessoa.

## 1. Evoluir uma métrica de escalonamento

```bash
vektor llm evolve-scheduler --export my_metric
```

Com os valores padrão, cada candidato é executado por 200 slots do `minimal` nas sementes 1, 2 e 3. O
proportional fair (PF) é executado nas mesmas sementes. A nota é o ganho relativo pareado e ponderado sobre o PF de `p5_ue_tput_mbps` +
`mean_ue_tput_mbps`. O laço executa 3 gerações × 2 propostas e começa do PF escrito como programa (geração 0):

```text
generation 0: evaluating the proportional-fair seed program
gen 0 (seed): #1 llm_7b1b02397f6f score +0.0000 (p5_ue_tput_mbps +0.00%, mean_ue_tput_mbps +0.00%)
gen 1 (mutation): #2 llm_333d77a47b02 score -0.0786 (p5_ue_tput_mbps -14.57%, mean_ue_tput_mbps +6.71%)
gen 1 (mutation): #3 llm_45b5f9d74948 score +0.1115 (p5_ue_tput_mbps +19.65%, mean_ue_tput_mbps -8.50%)
gen 2 (crossover): #4 llm_8c916aade1f1 score +0.0000 (p5_ue_tput_mbps +0.00%, mean_ue_tput_mbps +0.00%)
gen 2 (mutation): #5 llm_01ab702d855b score +0.0295 (p5_ue_tput_mbps +6.93%, mean_ue_tput_mbps -3.98%)
gen 3 (mutation): #6 llm_c101e3c78c25 score +0.1156 (p5_ue_tput_mbps +20.62%, mean_ue_tput_mbps -9.06%)
gen 3 (mutation): #7 llm_1a8901d341c7 score +0.0495 (p5_ue_tput_mbps +9.37%, mean_ue_tput_mbps -4.42%)
run folder: runs\llm_evolve
stopped: done
programs: ok 7
LLM usage (this run): 6 calls, 4439 tokens, 80 s
best: #6 llm_c101e3c78c25 score +0.1156
exported: my_metric\my_metric.py
```

Interpretação:

* **A semente tem nota 0.** O PF escrito como programa `metric(v)` dá exatamente as execuções do PF. Isso
  valida o avaliador.
* **Cada linha é uma chamada ao LLM.** O bloco de código da resposta é verificado, testado e executado. Os
  programas #2 a #4 são as propostas prontas do mock: um PF generalizado com o expoente β da vazão média
  abaixo de 1 (mais guloso por taxa) e acima de 1 (mais justo), e um PF sensível a atraso. Os outros
  programas são mutações dos melhores pais.
* **O #4 tem nota exatamente 0.** Esse candidato reforça UEs pelo atraso head-of-line. Em um cenário de
  buffer cheio esse atraso fica perto de zero, então o programa se comporta exatamente como o PF. A
  verificação de duplicatas compara código, não comportamento, e por isso não detecta esse caso.
* **O objetivo é um compromisso.** Os melhores programas elevam o percentil 5 em ~20 % e perdem ~9 % da
  média. A nota pesa os dois KPIs igualmente, então eles vencem. Mude `--objective` (por exemplo
  `p5_ue_tput_mbps=1,mean_ue_tput_mbps=3`) e a classificação muda.

`vektor llm show` lista o banco, do melhor para o pior. `--source ID` imprime um programa:

```bash
vektor llm show runs/llm_evolve
vektor llm show runs/llm_evolve --source 6
```

```text
| id | gen | op        | name             | score    | parents | llm          |
| 6  | 3   | mutation  | llm_c101e3c78c25 | 0.1156   | 3,5     | mock:offline |
| 3  | 1   | mutation  | llm_45b5f9d74948 | 0.1115   | 1       | mock:offline |
...
| 2  | 1   | mutation  | llm_333d77a47b02 | -0.07862 | 1       | mock:offline |

def metric(v):
    """PF with a fairness push: stronger penalty on the average throughput (beta=1.5)."""
    return v.rate_rb_bps / (v.avg_tput_bps[:, None] + 0.9057) ** 1.557
```

O programa #6 descende do #3 (β = 1,5) e do #5. O mock só muda os números do código, então a docstring
ainda diz β = 1,5, mas o expoente evoluído é 1,557. Um modelo real também muda a estrutura do programa.

**Retomar e estender.** Todo candidato fica em `runs/llm_evolve/programs.sqlite`, com código, pais,
operador, nota, métricas e modelo. Execute o mesmo comando de novo e a execução retoma. Um `--generations`
maior continua uma execução terminada. Uma execução com outro cenário, outras sementes ou outro objetivo é
recusada.

**O componente exportado.** `--export my_metric` escreve `my_metric/` no layout do `vektor new`: o módulo,
os testes de contrato e `example.yaml`. A nota da busca é dentro da amostra, porque usa as mesmas sementes
da busca. Confirme o programa em outras sementes antes de confiar nele:

```bash
pytest my_metric
cd my_metric
vektor compare --scenario example.yaml --schedulers proportional_fair,my_metric --seeds 10
```

## 2. O que o LLM escreve, e o que ele não pode fazer

O programa é uma função de uma `MetricView` somente leitura (`vektorran.llm.program`):

```python
import numpy as np

def metric(v):
    # v.rate_rb_bps [U,B], v.avg_tput_bps [U], v.buffer_bits [U], v.hol_delay_s [U], v.cqi_wb [U], ...
    return v.rate_rb_bps / (v.avg_tput_bps[:, None] + 1.0)      # proportional fair
```

O arcabouço continua cuidando das retransmissões HARQ, da elegibilidade, da limitação pelo buffer e da adaptação
de enlace. O programa só ordena os UEs em cada RB. Um candidato com `import os`, `open(...)`, `getattr` ou
atributos dunder é rejeitado antes de qualquer escrita. Um candidato em laço infinito é encerrado pelo tempo limite do
sandbox (`--timeout`). `vektor llm show` lista os dois tipos como `rejected` e `failed`, com o motivo.

## 3. Projetar um termo de recompensa

```bash
vektor llm design-reward "maximize the 5th-percentile user throughput without losing mean throughput" \
    --steps 600 --episode-slots 50 --iterations 2 --samples 2
```

Cada candidato é um `CellRewardTerm` (`rl/extend.py`). Ele é a **única** recompensa de um treinamento curto do
agente do scaffold: por padrão `custom`, o DDPG em PyTorch puro do `vektor new drl-scheduler`. O cenário é
o `drl_fullbuffer`, célula 0. Treinamento e avaliação são executados dentro do sandbox. A aptidão vem de você, não da
recompensa: o ganho relativo pareado sobre o PF de `tput_p5_mbps` + `tput_mean_mbps` (`--kpis`), nas
sementes de avaliação 1000 e 1001:

```text
iter 1: #1 llm_r_bbdf6390378b fitness -0.2063
iter 1: #2 llm_r_220d2c062828 fitness -0.3697
iter 2: #3 llm_r_c94db36dec95 fitness -0.2063
iter 2: #4 llm_r_40342bc1b32b fitness -0.2063
run folder: runs\llm_reward
stopped: done
programs: ok 4
LLM usage (this run): 4 calls, 3486 tokens, 157 s
best: #1 llm_r_bbdf6390378b score -0.2063
```

`vektor llm show runs/llm_reward --source 3` imprime um candidato e a *reflexão da recompensa* que o prompt
da próxima iteração recebe:

```text
class Reward(CellRewardTerm):
    """Cell throughput as a fraction of the slot capacity."""

    def value(self, s):
        return float(np.sum(s.served_bits) / max(s.capacity_bits, 1.316))

Reward reflection:
fitness -0.2063 (weighted mean relative gain over proportional fair on the eval seeds)
  tput_p5_mbps: agent 1.466 vs PF 1.926 (-22.87%, 95% CI [-35.81%, -9.93%])
  tput_mean_mbps: agent 7.511 vs PF 7.135 (+2.24%, 95% CI [-18.52%, +23.00%])
training: 600 steps, 12 episodes; reward per step mean 0.3139, std 0.2066, min 0, max 0.7426, non-finite 0
  reward per step by quarter of training: 0.3651, 0.3248, 0.2086, 0.3573
  correlation of the episode reward with: tput_mean_mbps +0.82, tput_p5_mbps +0.72, cell_tput_mbps +1.00, ...
```

Interpretação:

* **Todos os candidatos perdem para o PF aqui.** 600 passos é curto demais. O agente sai do início
  residual-PF e ainda não aprendeu. Use estas configurações só para conferir o pipeline. Em uma busca
  real, use os valores padrão (2000 passos) ou mais, e confirme todo vencedor com um treinamento completo
  (tutorial 10).
* **A reflexão diz por quê.** Uma recompensa de vazão se correlaciona com a vazão da célula (+1,00) e eleva a
  média (+2 %), mas custa 23 % no percentil 5. O próximo prompt recebe exatamente este texto. Um modelo
  real pode então acrescentar um termo de justiça ou de utilidade logarítmica.
* **O #3 e o #4 são mutações do #1 que não mudam nada.** Em `max(s.capacity_bits, 1.316)` a constante
  nunca vence, então o treinamento é idêntico. O mock só perturba constantes. Um modelo real propõe termos
  novos.

A melhor recompensa é um arquivo de plugin (`runs/llm_reward/programs/llm_r_<hash>.py`). Para usá-la no seu
projeto, copie a classe `Reward` para o `reward.py` de um projeto `vektor new drl-scheduler`.

## 4. Usar um modelo real

Os mesmos comandos aceitam `--provider`:

```bash
# Claude pelo SDK oficial (extra [llm]); credenciais só do ambiente
pip install "vektorran[llm]"
ant auth login        # ou defina ANTHROPIC_API_KEY
vektor llm evolve-scheduler --provider anthropic --max-calls 20 --max-wall-s 3600 -o runs/evolve_claude

# um modelo local com servidor compatível com OpenAI (Ollama, vLLM): sem chave, nenhum dado sai da máquina
vektor llm evolve-scheduler --provider openai --base-url http://localhost:11434/v1 --model qwen2.5-coder \
    -o runs/evolve_local

# OpenAI ou outro endpoint hospedado: a chave é lida de OPENAI_API_KEY (ou --api-key-env NOME)
vektor llm design-reward "keep VoIP delay low" --provider openai --model gpt-5 --max-tokens 200000
```

* O modelo Anthropic padrão é o `claude-opus-5-6` (`--model` troca), com raciocínio adaptativo e
  `--effort high`. O Claude Opus 5.6 exige retenção de dados de 30 dias. Sob retenção zero de dados, use
  `--model claude-opus-5-5`.
* **Orçamentos.** Defina-os em toda execução real. `--max-calls` limita as chamadas ao LLM, `--max-tokens`
  os tokens de entrada + saída e `--max-wall-s` o tempo de relógio (chamadas ao LLM e avaliações). Quando um
  limite é atingido a execução é interrompida de forma limpa e mantém todos os programas. Execute de novo para
  continuar. `vektor llm show` imprime o uso acumulado.
* **Chaves** vêm só de variáveis de ambiente. Nunca são escritas no banco, nos logs nem nos filhos isolados.
  Só `provedor:modelo` é registrado com cada programa.
* **Injeção de prompt.** O prompt marca programas e reflexões anteriores como dados (tags `<data>`). O
  sandbox continua sendo a fronteira: trate um arquivo `--env-doc` ou um objetivo de outra pessoa como
  qualquer entrada não confiável.

## Veja também

* [Spec](../specs/llm_design.pt.md): os provedores, a API de programas, a nota, o banco, testes e segurança.
* [Tutorial 10](10-drl-from-scratch.pt.md): o projeto DRL completo em que uma recompensa projetada é treinada de
  verdade.
* [Tutorial 3](03-new-scheduler.pt.md): escrever um escalonador à mão. `vektor compare` funciona da mesma forma
  para métricas exportadas.
