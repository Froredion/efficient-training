#!/bin/sh
# Fetch pre-tokenized FineWeb-Edu shards (GPT-2 tokens) into data/ (or $FINEWEB_DIR). Run from the repo root.
# Usage: sh scripts/fetch_data.sh [N_TRAIN_SHARDS]   (each shard = 100M tokens; default 10)
set -e
N=${1:-10}
export FINEWEB_DIR=${FINEWEB_DIR:-data/finewebedu10B-gpt2}
mkdir -p "$FINEWEB_DIR"
python -c "import numpy" 2>/dev/null || pip install -q numpy
BASE=https://huggingface.co/datasets/kjj0/finewebedu10B-gpt2/resolve/main
fetch() { [ -s "$FINEWEB_DIR/$1" ] || curl -sfL -o "$FINEWEB_DIR/$1" "$BASE/$1"; }
fetch finewebedu_val_000000.bin
i=1; while [ $i -le "$N" ]; do fetch "$(printf 'finewebedu_train_%06d.bin' $i)" & i=$((i+1)); done; wait
ls -la "$FINEWEB_DIR"
