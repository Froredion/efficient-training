#!/bin/sh
# Experiment 042 (renumbered from a colliding 041): extend the d=256 AdamW curve (015: 11M/22M/44M tokens) so the d=256 recipe on the 8-shard
# set (040: 3.7910 +- 0.0092, beyond every d=256 AdamW point) is measured, not extrapolated.
#   d256-adamw-88M, d256-adamw-176M   tuned AdamW (lr 2.25e-3, 015), 8-shard set. Loss only: the Mac mini
#   is shared with other sessions' runs tonight. Output next to 015's curve. Analysis: harness/analyze_040.py
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/042
mkdir -p $OUT
C="--d 256 --layers 6 --seq 256 --batch 16 --eval-every 2000 --vocab 8192 --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k-big --out $OUT --lr 2.25e-3"
run() { _rn=$1; shift; [ -f "$OUT/$_rn.jsonl" ] && grep -q summary "$OUT/$_rn.jsonl" || $PY harness/train2.py --name "$_rn" $C "$@"; }
run d256-adamw-88M --steps 21688
run d256-adamw-176M --steps 43376
echo "042 done"
