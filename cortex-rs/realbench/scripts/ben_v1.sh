#!/usr/bin/env bash
# Ben v1 (crates/cortex-ltr/modell/ben-v1.txt) von Grund auf: Daten laden (sha256 geprueft), lernen, vergleichen,
# messen. Herkunft und Ergebnis stehen in crates/cortex-ltr/modell/ben-v1.json.
#
#   cortex-rs/realbench/scripts/ben_v1.sh <arbeitsordner ausserhalb des Repos>
#
# Braucht: cargo, python3 mit pyarrow (PY=...), curl. Lernt neu und endet mit Fehler, wenn das Ergebnis von der
# Datei im Repo abweicht (gleiche Plattform vorausgesetzt: `exp` und `sqrt` kommen aus der Systembibliothek).
set -euo pipefail
W=$(realpath "${1:?Arbeitsordner angeben}")
CR=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PY:-python3}
mkdir -p "$W"/{scifact,fiqa,cosqa,nfcorpus}
HF=https://huggingface.co/datasets

get() { # url ziel sha256
  [ -f "$W/$2" ] || curl -sfL -o "$W/$2" "$HF/$1"
  echo "$3  $W/$2" | sha256sum -c --quiet
}
P=00000-of-00001.parquet
get "BeIR/scifact/resolve/b3b5335604bf5ee3c4447671af975ea25143d4f5/corpus/corpus-$P" scifact/corpus.parquet \
  243324b35f03d82bd6d98a5f575966876e86cad7ce16e5333a35b1b793dc4f45
get "BeIR/scifact/resolve/b3b5335604bf5ee3c4447671af975ea25143d4f5/queries/queries-$P" scifact/queries.parquet \
  1c37956c5dc8b810b60302323c24d1a9e79e26411ba8f5ad9d0888642e2a9034
get "BeIR/scifact-qrels/resolve/2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029/train.tsv" scifact/train.tsv \
  a53f2114831916c096b6c37d9e54da68cef4efdcdbd5ed46533601af972acf1d
get "BeIR/scifact-qrels/resolve/2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029/test.tsv" scifact/test.tsv \
  0864bb985e0ca2367ba217977e72004d549054b2b06666ed9d4825ac7c21284c
get "BeIR/fiqa/resolve/979c07a7cb5ccc6ca009792241fa1250b98055dd/corpus/corpus-$P" fiqa/corpus.parquet \
  b36bb07dab3bfad488190818828e749a52faf5ba391c1d51dac8b06064576f99
get "BeIR/fiqa/resolve/979c07a7cb5ccc6ca009792241fa1250b98055dd/queries/queries-$P" fiqa/queries.parquet \
  e9b3863724ffd538d8efff19684ef8ae495bdbddd96b35e81bdc39e3e22860d6
get "BeIR/fiqa-qrels/resolve/252958f2d646e22cab6d0c72dd3f0d5de6d0655a/train.tsv" fiqa/train.tsv \
  e46a99529aa61b12e086a5c057e4e0ecaeda9502e53d5fe855efce778f1ec59a
get "BeIR/fiqa-qrels/resolve/252958f2d646e22cab6d0c72dd3f0d5de6d0655a/test.tsv" fiqa/test.tsv \
  6adc2a640dcdd22bb8b3858f89107adef2a7c3db20a63550dfa7a0f71e379e44
get "CoIR-Retrieval/cosqa/resolve/0846fa3b963a21bead36e9fab61451fc83b777a6/corpus/corpus-$P" cosqa/corpus.parquet \
  ae1ad54bfe4fdb73f203b9b85b400be8dbc5d84db2ca1bfa8fd9866f8d13980b
get "CoIR-Retrieval/cosqa/resolve/0846fa3b963a21bead36e9fab61451fc83b777a6/queries/queries-$P" cosqa/queries.parquet \
  052b54069b0553ea89e61a15bdce26f35265adeec337c0d9b7e30c2d4d1e1d30
get "CoIR-Retrieval/cosqa/resolve/0846fa3b963a21bead36e9fab61451fc83b777a6/data/train-$P" cosqa/train.parquet \
  0565c6779ce3fe10c4f66a8fd258b5ca6b4124c511081a611331884624c3f475
get "CoIR-Retrieval/cosqa/resolve/0846fa3b963a21bead36e9fab61451fc83b777a6/data/test-$P" cosqa/test.parquet \
  95fe31bf2bc16fb55053275a15d374da0f22e5f0aa53c5c83dd350e6a39ab38f
get "mteb/nfcorpus/resolve/52ac3f19d3449632d9f00aab0ad34a110fc03816/corpus.jsonl" nfcorpus/corpus.jsonl \
  ee3db77bc2183e66b9c114e6eca4adf44de381705b1f8c94de8efdd232f0c4ff
get "mteb/nfcorpus/resolve/52ac3f19d3449632d9f00aab0ad34a110fc03816/queries.jsonl" nfcorpus/queries.jsonl \
  1b893f53f3f62e8f2949a6db619a9cb058e8d97901a5010e108e60c4ef5fd924
get "mteb/nfcorpus/resolve/52ac3f19d3449632d9f00aab0ad34a110fc03816/qrels/train.tsv" nfcorpus/train.tsv \
  6336b80f9bffc4f063f3aa450047ad35c0b7c534efe4a6ba35e16dbace047f6a
get "mteb/nfcorpus/resolve/52ac3f19d3449632d9f00aab0ad34a110fc03816/qrels/test.tsv" nfcorpus/test.tsv \
  f8fba6ef3d4dd9c3a242a8ba4ae38276fc3622fce7dcbae764766d564542fd2a
get_locomo=https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
[ -f "$W/locomo10.json" ] || curl -sfL -o "$W/locomo10.json" "$get_locomo"
echo "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4  $W/locomo10.json" | sha256sum -c --quiet

"$PY" -I "$CR/realbench/scripts/prepare_beir.py" "$W" "$W/training.json" training
"$PY" -I "$CR/realbench/scripts/prepare_beir.py" "$W" "$W/pruefung.json" pruefung
(cd "$CR" && cargo build --release -q -p cortex-realbench)
BIN="${CARGO_TARGET_DIR:-$CR/target}/release/cortex-realbench"
"$BIN" ben --training "$W/training.json" --aus "$W/ben-v1.txt"
cmp "$W/ben-v1.txt" "$CR/crates/cortex-ltr/modell/ben-v1.txt" && echo "bitgleich mit der Datei im Repo"
"$BIN" ben --pruefung "$W/pruefung.json" --locomo "$W/locomo10.json"
