#!/usr/bin/env bash
# Lädt die Datensätze und schreibt corpus.txt und queries_*.tsv für `fusion_bench`.
#
#   bench/experimental-fusion-100x/daten.sh <arbeitsordner außerhalb des Repos>
#
# Braucht curl und python3 mit pyarrow (PY=...). Quellen und Prüfsummen stehen nur einmal, in ben_v1.sh; hier werden
# genau deren `get`-Zeilen ausgeführt.
set -euo pipefail
W=$(realpath "${1:?Arbeitsordner angeben}")
PY=${PY:-python3}
HERE=$(cd "$(dirname "$0")" && pwd)
HF=https://huggingface.co/datasets
mkdir -p "$W"/{scifact,fiqa,cosqa,nfcorpus}
eval "$(sed -n '/^get() /,/^get_locomo/p' "$HERE/../../cortex-rs/realbench/scripts/ben_v1.sh" | sed '$d')"
"$PY" -I "$HERE/vorbereiten.py" "$W" "$W"
