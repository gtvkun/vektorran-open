# Simu5G side of the cross-simulator comparison / Lado Simu5G da comparação entre simuladores

Files authored for VektorRAN (Apache-2.0). They name Simu5G / INET modules and parameters and follow the wiring
conventions of the Simu5G examples; they contain no Simu5G or INET source code. The comparison itself is described
in `docs/cross_sim_simu5g.md`.

| file | content |
|---|---|
| `VrHexNetwork.ned` | network: `numGnb` gNBs (`gNodeB`) and `numUe` UEs (`NrUe`), a traffic server and one UPF in a star backhaul, one `CellularRadioMedium` |
| `base.ini` | template of the omnetpp.ini (tokens between at-signs filled in by `scripts/cross_sim_simu5g.py gen`, which also writes the positions, the destination address and source port of every flow; the IPv4 plan is inline), with the configs `PF`, `PF_ROBUST`, `PF_FLAT`, `PF_DET`, `MAXCI*`, `DRR*` |
| `run_cases.sh` | runs the drops of one config (at most `PARALLEL` at a time), times them and exports the scalars with `opp_scavetool export -F CSV-R` |

Versions used: OMNeT++ 6.5.0, INET 4.7.0, Simu5G 1.9.0 (built as documented by each project), Python 3.12 for
VektorRAN. The runs were made in WSL 2 (Ubuntu) with about 3.7 GB of RAM: one 21-cell, 105-UE drop needs 350–1190 MB (the
queues of the CBR flows grow with time; the 60 Mbit/s `MAXCI*` flows need the most) and, with 3 runs in parallel,
90–150 s of wall-clock time per simulated second.

## How to reproduce

```bash
# 1. VektorRAN: write the case (positions of every drop) / grava o caso (posições de cada realização)
python scripts/cross_sim_simu5g.py gen --drops 6 --sim-time 2 --warmup 0.2 --out <CASE_DIR>

# 2. Simu5G (in the shell where <SIMU5G_ROOT>/setenv was sourced, after those of OMNeT++ and INET)
#    no shell em que o <SIMU5G_ROOT>/setenv foi carregado, depois dos do OMNeT++ e do INET
cd <CASE_DIR>
for cfg in PF_FLAT PF PF_ROBUST MAXCI_FLAT DRR_FLAT MAXCI_ROBUST DRR_ROBUST; do
    bash run_cases.sh . $cfg 6 1      # 6 drops, one at a time (MAXCI* needs ~1.2 GB per run) / uma por vez
done                                  # -> scalars/drop<d>_<cfg>.csv, runtime.csv
bash run_cases.sh . PF_DET 6 1        # deterministic check (0.5 s) / verificação determinística (0,5 s)

# 3. per-UE CSVs and comparison / CSVs por UE e comparação
python scripts/cross_sim_simu5g.py parse --case <CASE_DIR> --scalars <CASE_DIR>/scalars --config PF_FLAT \
    --out validation/results/cross_sim_simu5g/simu5g_pf_flat.csv
python scripts/cross_sim_simu5g.py run --drops 6 --slots 2000 --warmup 200 --scheduler pf --fading none \
    --out validation/results/cross_sim_simu5g/vr_pf_flat.csv
python scripts/cross_sim_simu5g.py compare --simu5g validation/results/cross_sim_simu5g/simu5g_pf_flat.csv \
    --vr validation/results/cross_sim_simu5g/vr_pf_flat.csv --plot cdf.png
# PF_DET <-> run --deterministic --slots 500 --warmup 100; compare ... --paired (per-UE differences)
```

`<CASE_DIR>` must be reachable from both sides (e.g. generate on the host and copy it into the Linux file system,
where Simu5G runs much faster than on a mounted Windows drive). The Simu5G case reads `ned-path = .`, so run it from
the case directory.

PT-BR: Arquivos escritos para o VektorRAN (Apache-2.0). Eles citam módulos e parâmetros do Simu5G / INET e seguem as
convenções de conexão dos exemplos do Simu5G; não contêm código-fonte do Simu5G nem do INET. A comparação em si está em
`docs/cross_sim_simu5g.pt.md`. Versões usadas: OMNeT++ 6.5.0, INET 4.7.0, Simu5G 1.9.0 (compilados como cada
projeto documenta), Python 3.12 para o VektorRAN, em WSL 2 (Ubuntu) com cerca de 3,7 GB de RAM: uma realização de
21 células e 105 UEs precisa de 350 a 1190 MB (as filas dos fluxos CBR crescem com o tempo; os fluxos de 60 Mbit/s
de `MAXCI*` são os que mais precisam) e, com 3 execuções em paralelo, de 90 a 150 s de relógio por segundo simulado. Para reproduzir,
siga os três passos acima (`gen` no VektorRAN; `run_cases.sh` no shell do Simu5G; `parse`, `run` e `compare` no
VektorRAN). O `<CASE_DIR>` precisa ser acessível dos dois lados (por exemplo, gerado no host e copiado para o sistema
de arquivos do Linux, onde o Simu5G roda bem mais rápido que num disco do Windows montado). O caso do Simu5G lê
`ned-path = .`, então execute-o a partir do diretório do caso.
