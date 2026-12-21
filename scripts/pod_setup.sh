#!/bin/sh
# Run on a fresh CUDA pod (PyTorch image) from the repo root: installs deps and fetches FineWeb-Edu shards.
# Usage: sh scripts/pod_setup.sh [N_TRAIN_SHARDS]   (each shard = 100M tokens; default 10)
set -e
N=${1:-10}
export FINEWEB_DIR=${FINEWEB_DIR:-/workspace/finewebedu10B-gpt2}
mkdir -p "$FINEWEB_DIR"
pip install -q numpy
BASE=https://huggingface.co/datasets/kjj0/finewebedu10B-gpt2/resolve/main
fetch() { [ -s "$FINEWEB_DIR/$1" ] || curl -sfL -o "$FINEWEB_DIR/$1" "$BASE/$1"; }
fetch finewebedu_val_000000.bin
i=1; while [ $i -le "$N" ]; do fetch "$(printf 'finewebedu_train_%06d.bin' $i)" & i=$((i+1)); done; wait
ls -la "$FINEWEB_DIR"
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
