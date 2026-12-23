#!/usr/bin/env bash
# Öffentlicher Benchmark von Grund auf: Daten laden (sha256 geprüft), vorbereiten, Token zählen,
# einbetten, Dev-Kalibrierung, drei getrennte Prozessläufe, Tabelle.
# Ergebnis: benchmarks/results/cortex-fctx-calibration.md
#
#   cortex-rs/realbench/scripts/public_bench.sh <arbeitsordner außerhalb des Repos>
#
# Braucht: go, cargo, python3 (venv mit onnxruntime numpy pyarrow tokenizers==0.22.1), curl.
# Ohne Semantik (schneller, keine Vektoren): SEMANTIK=0 public_bench.sh <ordner>
set -euo pipefail

W=$(realpath "${1:?Arbeitsordner angeben}")
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
PY=${PY:-python3}
SEMANTIK=${SEMANTIK:-1}
mkdir -p "$W/data" "$W/bge" "$W/cl100k" "$W/pm32k" "$W/runs"
HF=https://huggingface.co

get() { # url ziel sha256
  [ -f "$2" ] || curl -sfL -o "$2" "$1"
  echo "$3  $2" | sha256sum -c --quiet
}
get https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json "$W/data/locomo10.json" \
  79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4
get $HF/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json "$W/data/longmemeval_s_cleaned.json" \
  d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442
get $HF/datasets/bowen-upenn/PersonaMem-v2/resolve/main/benchmark/text/benchmark.csv "$W/data/benchmark.csv" \
  95f2a8a324aab7baf2af937feae12731369e2abf7cad5ab3e170594cb25a3e52
get $HF/datasets/Mohammadta/BEAM/resolve/main/data/100K-00000-of-00001.parquet "$W/data/beam100k.parquet" \
  c0519be25907005ba873c927c50877471d550873039d96c041554d0075a78ace
get $HF/Xenova/gpt-4/resolve/main/tokenizer.json "$W/cl100k/tokenizer.json" \
  239eb2359f79c38497476671aaa835e01fb43d42743c612a8514a0dfa2ac93a2
# PersonaMem-Verläufe: nur die 200, auf die benchmark.csv verweist.
"$PY" -I -c "
import csv,os,sys; csv.field_size_limit(10**9)
print('\n'.join(sorted({os.path.basename(r['chat_history_32k_link']) for r in csv.DictReader(open(sys.argv[1]))})))
" "$W/data/benchmark.csv" | while read -r f; do
  [ -f "$W/pm32k/$f" ] || curl -sfL -o "$W/pm32k/$f" "$HF/datasets/bowen-upenn/PersonaMem-v2/resolve/main/data/chat_history_32k/$f"
done

S="$REPO/cortex-rs/realbench/scripts"
"$PY" -I "$S/prepare_hf.py" personamem "$W/data/benchmark.csv" "$W/pm32k" "$W/data/personamem.json"
"$PY" -I "$S/prepare_hf.py" beam-retrieval "$W/data/beam100k.parquet" "$W/data/beam_retrieval.json"

(cd "$REPO/api" && go build -o "$W/bm25-offline" ./cmd/bm25-offline)
(cd "$REPO/cortex-rs" && cargo build --release -q -p cortex-realbench)
BIN="$REPO/cortex-rs/target/release/cortex-realbench"
SETS=(--locomo "$W/data/locomo10.json" --lme "$W/data/longmemeval_s_cleaned.json"
      --personamem "$W/data/personamem.json" --beam "$W/data/beam_retrieval.json")

"$BIN" public --split test "${SETS[@]}" --dump-texts "$W/data/texts.json"
"$PY" -I "$S/count_tokens.py" "$W/data/texts.json" "$W/cl100k/tokenizer.json" "$W/data/tokens.json"
EMB=()
if [ "$SEMANTIK" = 1 ]; then
  for f in onnx/model.onnx tokenizer.json; do
    [ -f "$W/bge/$(basename $f)" ] || curl -sfL -o "$W/bge/$(basename $f)" "$HF/BAAI/bge-small-en-v1.5/resolve/main/$f"
  done
  echo "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35  $W/bge/model.onnx" | sha256sum -c --quiet
  [ -f "$W/data/emb.json" ] || "$PY" -I "$S/embed_onnx.py" "$W/data/texts.json" "$W/bge" "$W/data/emb.json"
  EMB=(--emb-cache "$W/data/emb.json")
fi

# Wahl der Längengrenze von `F_CTX` nur auf Dev (Protokoll; der Standard steht in
# `LexConfig::tuned`). Danach wird Test genau einmal gemessen, in drei getrennten Prozessen.
"$BIN" public --split dev --calibrate-ctx "${SETS[@]}" > "$W/runs/ctxcal-dev.md"

for i in 1 2 3; do
  "$BIN" public --split test "${SETS[@]}" --go-bm25 "$W/bm25-offline" --token-counts "$W/data/tokens.json" \
    "${EMB[@]}" --ablate --json "$W/runs/run$i.json" > "$W/runs/run$i.md"
done
"$PY" -I "$S/aggregate_runs.py" "$W/runs/run1.json" "$W/runs/run2.json" "$W/runs/run3.json" > "$W/runs/tabelle.md"
echo "Tabelle: $W/runs/tabelle.md"
