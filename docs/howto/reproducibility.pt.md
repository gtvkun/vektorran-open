# Guia: reprodutibilidade, números aleatórios comuns e proveniência

**Script:** `examples/reproducibility.py` verifica cada afirmação desta página.

## Sementes

Uma execução é totalmente determinada por **(configuração resolvida, semente mestra, versão
do VektorRAN, comportamento numérico da plataforma)**. A semente mestra é `simulation.seed` no YAML. Você pode
sobrescrevê-la com `Simulator(cfg, seed=...)`, `vektor run --seed` ou `sim.reset(seed)`.

```python
r1 = Simulator("minimal_dense", seed=7).run(100)
r2 = Simulator("minimal_dense", seed=7).run(100)
# r1.dataset e r2.dataset são idênticos bit a bit
```

## Um fluxo aleatório por finalidade (números aleatórios comuns)

O motor nunca compartilha um único gerador. Cada *finalidade* (`deployment`, `mobility`,
`channel`, `shadowing`, `fading`, `traffic`, `csi`, `link` para os sorteios de ACK/NACK,
`harq`, `scheduler`, `association`, `rl`, ...) recebe seu próprio `numpy.random.Generator`
(PCG64):

```text
SeedSequence(master_seed, spawn_key=(primeiros 4 bytes de sha256(purpose), [index]))
```

As consequências:

* Os fluxos são independentes entre si. O mapeamento é estável entre sessões e plataformas,
  porque não usa o `hash()` do Python.
* **Sortear mais números em um fluxo nunca muda outro fluxo.** Se um escalonador sorteia
  desempates aleatórios ou serve UEs diferentes, a implantação, o sombreamento, o
  desvanecimento e as chegadas de tráfego continuam exatamente iguais.
* Assim, duas execuções que diferem só no escalonador (ou em qualquer componente que não mude
  as realizações) veem **a mesma realização, o mesmo canal e o mesmo tráfego**. A diferença entre
  elas é uma comparação *pareada*. A sua variância é muito menor que a diferença entre duas
  execuções independentes. `vektor compare` e `vektor sweep` usam as mesmas sementes para todas
  as variantes e informam intervalos de confiança pareados.

```python
rr = Simulator("minimal_dense", seed=7, overrides={"mac.scheduler": "round_robin"})
pf = Simulator("minimal_dense", seed=7, overrides={"mac.scheduler": "proportional_fair"})
assert (rr.ues.pos_m == pf.ues.pos_m).all()            # mesma implantação
# mesma SINR de banda larga no slot 0, mesmo desvanecimento e mesmas chegadas em todo slot
```

!!! note "O que muda"
    Tudo o que depende de *decisões* muda com o escalonador: quais UEs são servidos,
    retransmissões HARQ, tamanhos de fila e o padrão de interferência (um RB ocioso não
    interfere). É esse o efeito que se quer medir. Os sorteios de ACK/NACK vêm do fluxo `link`,
    então o mesmo resultado de decodificação é sorteado para a mesma oportunidade de
    transmissão.

Para seus próprios componentes: sorteie somente do argumento `rng` que você recebe (ou de
`ctx.rng` nos escalonadores). Nunca use as funções globais `np.random.*`.

## Sementes para estatística

Uma semente corresponde a uma realização. Para obter resultados, use várias sementes; as mesmas
sementes são usadas em todas as variantes:

```bash
vektor run 3gpp_uma --seeds 5 --workers 5 --slots 500
vektor compare --scenario 3gpp_uma --schedulers pf,rr --seeds 10 --workers 4
```

## Proveniência

`Results.provenance` é um dict, salvo como `provenance.json` e também nos atributos do NetCDF.
Ele contém:

| chave | conteúdo |
|---|---|
| `scenario`, `lineage` | nome e cadeia de `extends` (nomes do catálogo e caminhos de arquivos) |
| `config` | a configuração **totalmente resolvida**: todos os parâmetros, inclusive os padrões |
| `components` | por componente: nome no registro, caminho da classe, versão e status da ficha, pai, parâmetros |
| `rng` | semente mestra, gerador de bits, regra de derivação, finalidades usadas |
| `vektorran_version`, `interface_version`, `python`, `numpy`, `platform` | versões de software |
| `git` | hash do commit e indicador de árvore de trabalho modificada (quando executado de um clone) |
| `system`, `created_utc` | tamanho do sistema (células, UEs, RBs, duração do slot) e carimbo de tempo |

Executando de novo a partir de uma proveniência salva:

```python
prov = json.load(open("results/run1/provenance.json"))
cfg_dict = prov["config"]          # valores derivados (slot_duration_s) são aceitos de volta
res = Simulator(load_scenario(cfg_dict), seed=prov["rng"]["master_seed"]).run(...)
```

Um indicador git `dirty: true` significa que o código diferia do commit. Para resultados
publicáveis, faça o commit antes, ou arquive o diff junto com os resultados.

## Lista de verificação para um artigo

* Fixe e informe as sementes. Use ≥ 5 realizações para CDFs no percentil de 5 %.
* Informe a versão e o commit do VektorRAN (`provenance.json`).
* Publique os arquivos YAML dos cenários. Graças ao `extends`, eles são curtos.
* Informe o aquecimento: a média do PF precisa de algumas vezes `mac.tc_slots` slots.
* Compare as variantes nas mesmas sementes e informe intervalos de confiança pareados.
