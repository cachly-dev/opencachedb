#!/usr/bin/env bash
# Lernkurve von Ben (0 bis 1 000 Rueckmeldungen) gegen eingefrorene Modelle, von Grund auf.
# Protokoll: ../results/lernkurve-2026-12-protokoll.md. Dauert auf 4 Kernen rund 3 Stunden, fast alles davon im Cross-Encoder.
#
#   cortex-rs/realbench/scripts/lernkurve.sh <arbeitsordner ausserhalb des Repos>
#
# Braucht: cargo, curl, python3 mit onnxruntime numpy pyarrow tokenizers==0.22.1 (PY=...).
set -euo pipefail
W=$(realpath "${1:?Arbeitsordner angeben}")
S=$(cd "$(dirname "$0")" && pwd)
CR=$(cd "$S/../.." && pwd)
PY=${PY:-python3}
HF=https://huggingface.co
mkdir -p "$W/bge-small" "$W/ce"

PY=$PY "$S/ben_v1.sh" "$W" # Daten mit Pruefsummen, training.json, baut das Programm
get() { # url ziel sha256
  [ -f "$W/$2" ] || curl -sfL -o "$W/$2" "$HF/$1"
  echo "$3  $W/$2" | sha256sum -c --quiet
}
get datasets/Mohammadta/BEAM/resolve/main/data/100K-00000-of-00001.parquet beam100k.parquet \
  c0519be25907005ba873c927c50877471d550873039d96c041554d0075a78ace
get BAAI/bge-small-en-v1.5/resolve/main/onnx/model.onnx bge-small/model.onnx \
  828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35
[ -f "$W/bge-small/tokenizer.json" ] || curl -sfL -o "$W/bge-small/tokenizer.json" "$HF/BAAI/bge-small-en-v1.5/resolve/main/tokenizer.json"
R=onnx-community/bge-reranker-v2-m3-ONNX/resolve/6f5ff65298512715a1e669753bc754d2bc8f367b
get $R/onnx/model_int8.onnx ce/model.onnx 912fc1215c2dbff6499700534bd8d31253af01573861abbfc43afd1fab6cce5d
get $R/tokenizer.json ce/tokenizer.json 8bf8afbfd11306bd872018c53bfdf2e160a56f8edbcf49933324404791c148d3

"$PY" -I "$S/prepare_hf.py" beam-retrieval "$W/beam100k.parquet" "$W/beam.json"
"$PY" -I "$S/prepare_beir.py" "$W" "$W/lernkurve-fragen.json" lernkurve
BIN="${CARGO_TARGET_DIR:-$CR/target}/release/cortex-realbench"
SETS=(--training "$W/training.json" --lern "$W/lernkurve-fragen.json" --locomo "$W/locomo10.json" --beam "$W/beam.json")
"$BIN" lernkurve "${SETS[@]}" --dump "$W/pool.jsonl"
"$PY" -I "$S/embed_tokens.py" "$W/bge-small" "$W/pool.jsonl" "$W/vektoren" --pca-aus 3 # 3 = NFCorpus, kein Ziel
"$PY" -I "$S/score_onnx.py" ce "$W/ce" "$W/pool.jsonl" "$W/ce.jsonl" --nur-eval --zeiten "$W/ce-zeiten.json"
# Lehrer fuer Ben v2.0: jede fuenfte Trainingsfrage (ds 0 bis 3), nie Strom oder Auswertung.
"$PY" -I -c "import json,sys;[sys.stdout.write(l) for l in open(sys.argv[1]) if json.loads(l)['ds'] < 4]" "$W/pool.jsonl" > "$W/pool-training.jsonl"
"$PY" -I "$S/score_onnx.py" ce "$W/ce" "$W/pool-training.jsonl" "$W/lehrer.jsonl" --teil 0/5
"$BIN" lernkurve "${SETS[@]}" --vektoren "$W/vektoren" --ce "$W/ce.jsonl" --lehrer "$W/lehrer.jsonl" --ce-zeiten "$W/ce-zeiten.json" --aus "$W"
"$PY" -I "$S/lernkurve_tabellen.py" "$W/lernkurve.json" > "$W/lernkurve-tabellen.md"
echo "$W/lernkurve.json"
echo "$W/lernkurve-tabellen.md"
