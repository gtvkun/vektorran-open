#!/usr/bin/env bash
# Run the 5G-LENA calibration example (DenseA) for a range of RngRun values and export the per-UE mean DL SINR.
# See docs/cross_sim_5glena.md for the ns-3 / nr versions, the build and the three local changes of the
# like-for-like campaign (they are made in your own ns-3 tree; this script only runs the binary).
#
# usage: NS3_DIR=/path/to/ns-3 scripts/5glena/run_densea.sh OUT_DIR FIRST_RUN LAST_RUN [GEN_MS] [extra args...]
#   NS3_DIR   ns-3.49 tree with contrib/nr (v5.4) built (default: $HOME/ns-3)
#   OUT_DIR   one sub-folder per run (r<RUN>/) with run.log and the SQLite output s.db; OUT_DIR/lena.csv at the end
#   GEN_MS    application traffic generation time in ms (default 20; the like-for-like campaign used 20)
#   extra     passed to the example (e.g. --numRings=0 for one site)
#
# PT: Roda o exemplo de calibração do 5G-LENA (DenseA) para uma faixa de valores de RngRun e exporta a SINR média
# PT: de DL por UE. Ver docs/cross_sim_5glena.pt.md para as versões do ns-3 / nr, a compilação e as três mudanças
# PT: locais da campanha comparável (feitas na sua própria árvore do ns-3; este script só roda o binário).
# PT: uso: ver acima. NS3_DIR = árvore do ns-3.49 com contrib/nr (v5.4) compilada; OUT_DIR = uma subpasta por
# PT: execução; GEN_MS = tempo de geração de tráfego da aplicação em ms (padrão 20); extra = repassado ao exemplo.
set -euo pipefail
OUT=${1:?OUT_DIR}; FIRST=${2:?FIRST_RUN}; LAST=${3:?LAST_RUN}; GEN=${4:-20}
shift $(( $# >= 4 ? 4 : 3 ))
NS3_DIR=${NS3_DIR:-$HOME/ns-3}
BIN=${LENA_BIN:-$NS3_DIR/build/contrib/nr/examples/ns3.49-cttc-nr-3gpp-calibration-user}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export LD_LIBRARY_PATH=$NS3_DIR/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
mkdir -p "$OUT"
dbs=()
for r in $(seq "$FIRST" "$LAST"); do
  d=$OUT/r$r; mkdir -p "$d"
  start=$(date +%s)
  (cd "$d" && "$BIN" \
    --configurationType=calibrationConf --technology=NR --simulator=5GLENA --operationMode=FDD \
    --nrConfigurationScenario=DenseA --numRings=1 --ueNumPergNb=10 --appGenerationTime=+"${GEN}"ms \
    --trafficScenario=0 --outputDir=./ --simTag=s --RngRun="$r" "$@" > run.log 2>&1)
  echo "run $r done in $(( $(date +%s) - start )) s"
  dbs+=("$d/s.db")
done
python3 "$HERE/export_sinr.py" "${dbs[@]}" -o "$OUT/lena.csv"
