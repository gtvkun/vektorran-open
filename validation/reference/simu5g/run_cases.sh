#!/bin/bash
# Run the Simu5G drops of a case written by `scripts/cross_sim_simu5g.py gen` and export their scalars.
# PT-BR: executa as realizações do Simu5G de um caso gravado por `cross_sim_simu5g.py gen` e exporta os escalares.
#
# usage / uso:  run_cases.sh <CASE_DIR> <CONFIG> <N_DROPS> [PARALLEL=3]
#   run inside the shell where Simu5G's setenv was sourced (`simu5g` and `opp_scavetool` on PATH)
#   PT: rodar no shell em que o setenv do Simu5G foi carregado (`simu5g` e `opp_scavetool` no PATH)
# output / saída: <CASE_DIR>/results/drop<d>/<CONFIG>.sca, <CASE_DIR>/scalars/drop<d>_<CONFIG>.csv,
#   <CASE_DIR>/logs/drop<d>_<CONFIG>.log and one line per run in <CASE_DIR>/runtime.csv
#   (config, drop, wall-clock seconds, peak RSS in kB / PT: config, realização, segundos de relógio, RSS máximo em kB)
set -euo pipefail
case_dir=$(cd "$1" && pwd); cfg=$2; n=$3; par=${4:-3}
mkdir -p "$case_dir/scalars" "$case_dir/logs"
one() {
    local d=$1 t0 t1 rss
    cd "$case_dir"
    t0=$(date +%s.%N)
    /usr/bin/time -f "%M" -o "logs/drop${d}_${cfg}.rss" simu5g -u Cmdenv -f "drop${d}.ini" -c "$cfg" \
        > "logs/drop${d}_${cfg}.log" 2>&1
    t1=$(date +%s.%N)
    rss=$(tail -n 1 "logs/drop${d}_${cfg}.rss")
    opp_scavetool export -F CSV-R -o "scalars/drop${d}_${cfg}.csv" "results/drop${d}/${cfg}.sca" > /dev/null
    echo "${cfg},${d},$(awk "BEGIN{print $t1 - $t0}"),${rss}" >> runtime.csv
}
export -f one
export case_dir cfg
seq 0 $((n - 1)) | xargs -P "$par" -I{} bash -c 'one {}'
