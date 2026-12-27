# Tutorial 2 — Criar um cenário estendendo outro

**Objetivo:** montar seu próprio cenário sem copiar uma configuração inteira. Você herda de um
cenário do catálogo com `extends:` e escreve só o que muda. Depois, encadeia um segundo nível
de herança.

**Arquivos:** `examples/02_extend_scenario/uma_small_ftp.yaml`, `uma_small_ftp_40mhz.yaml`, `run.py`

## 1. Gere o esqueleto (opcional)

```bash
vektor new scenario --from 3gpp_uma --name uma_small_ftp --dir my_scenarios \
    --set deployment.params.n_rings=1 --set mac.scheduler=alpha_fair \
    --description "3gpp_uma reduced to 7 sites"
```

Isso grava um arquivo YAML com `extends: 3gpp_uma` e apenas as chaves sobrescritas.

## 2. O cenário filho

```yaml
# examples/02_extend_scenario/uma_small_ftp.yaml
extends: 3gpp_uma
name: uma_small_ftp
description: 3gpp_uma reduced to 7 sites, FTP model 3 traffic and an alpha-fair scheduler.
simulation:
  n_slots: 1000
deployment:
  params:
    n_rings: 1          # 7 sítios x 3 setores em vez de 19 x 3
    ue_per_cell: 10
traffic:
  name: ftp3            # novo nome de componente: os parâmetros do full_buffer são descartados
  params:
    file_size_bytes: 500000
    lambda_per_s: 2.0
mac:
  scheduler:
    name: alpha_fair
    params: {alpha: 2.0}
```

As regras de mesclagem (veja `vektorran.core.config`) são:

* Mapeamentos são mesclados chave a chave. Escalares e **listas são substituídos** por inteiro.
* Quando uma seção de componente muda seu `name`, a seção é substituída *inteira*, então os
  parâmetros do `full_buffer` não vazam para o `ftp3`. Quando mantém o nome, só os parâmetros
  informados mudam.
* `extends:` aceita um nome do catálogo, um caminho relativo ao arquivo atual ou uma lista
  (mesclada da esquerda para a direita). Os caminhos de `plugins:` são resolvidos em relação ao
  arquivo que os declara.
* Cada parâmetro é validado contra a ficha do componente. Um erro de digitação como
  `lamda_per_s` falha imediatamente e lista os nomes válidos.

## 3. Um segundo nível

```yaml
# examples/02_extend_scenario/uma_small_ftp_40mhz.yaml
extends: ./uma_small_ftp.yaml
name: uma_small_ftp_40mhz
carrier:
  bandwidth_mhz: 40     # n_rb derivado da TS 38.101-1 Tabela 5.3.2-1 (106 PRB a 30 kHz)
mac:
  scheduler:
    params: {alpha: 1.0}  # mesmo nome de componente: só este parâmetro muda
```

## 4. Inspecione e execute

```bash
vektor run examples/02_extend_scenario/uma_small_ftp_40mhz.yaml --show-config   # YAML resolvido + linhagem
vektor run examples/02_extend_scenario/uma_small_ftp_40mhz.yaml --slots 400
python examples/02_extend_scenario/run.py
```

O `run.py` carrega os dois arquivos, imprime o que cada um herdou, executa ambos e verifica que
a linhagem fica guardada nos resultados:

```text
== uma_small_ftp_40mhz
   lineage:  catalog:3gpp_uma -> uma_small_ftp.yaml -> uma_small_ftp_40mhz.yaml
   carrier:  40.0 MHz -> 106 PRB
   traffic:  ftp3 {... 'file_size_bytes': 500000.0, 'lambda_per_s': 2.0, ...}
   scheduler: alpha_fair {... 'alpha': 1.0, ...}
   fading (inherited): tdl
```

A lista `lineage` também é gravada em `provenance.json` com cada resultado. Assim, um número em
um artigo sempre pode ser rastreado até a cadeia exata de arquivos.

!!! note "Os próprios cenários do catálogo são montados assim"
    `qos_mix`, `3gpp_uma_mimo`, `3gpp_uma_mobility`, `3gpp_umi`, ... todos usam
    `extends: 3gpp_uma`. Execute `vektor scenarios` para ver a árvore e leia o YAML deles em
    `src/vektorran/catalog/` como exemplos adicionais.

## Próximos passos

O [Tutorial 3](03-new-scheduler.pt.md) adiciona um componente seu e o usa a partir de um cenário
por meio de `plugins:`.
