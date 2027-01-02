#!/bin/sh
# Experiment 043 (MacBook Pro): extend the AdamW envelope to d=768 (~42M non-embedding params), so recipe cells
# that beat every d<=576 AdamW run can be scored: d=576 recipe (3.2948, 3 seeds) and d=384 recipe at 200M
# tokens (031: 3.2957). Best AdamW so far near them: d=576 at 450M tokens, 3.3101.
#   A. LR check at 100M tokens: 2.5e-4, 3.75e-4 (= 7.5e-4 * 384/768, the rule that fit d=384 and d=576), 5.6e-4
#   B. best LR at 200M and 400M tokens
# 8-shard set. Loss only (shared machine); two jobs at a time. Analysis: harness/analyze_040.py
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/043
mkdir -p $OUT
DATA_DIR=${DATA_DIR:-data/finewebedu-bpe8k-big}
C="--d 768 --layers 6 --seq 256 --batch 16 --eval-every 2000 --vocab 8192 --data-dir $DATA_DIR --out $OUT"
run() { _rn=$1; shift; [ -f "$OUT/$_rn.jsonl" ] && grep -q summary "$OUT/$_rn.jsonl" || $PY harness/train2.py --name "$_rn" $C "$@"; }
loss() { grep -h summary "$OUT/$1.jsonl" | sed 's/.*"final_val_loss": \([0-9.]*\).*/\1/'; }
( run d768-lr2.5e-4-100M --lr 2.5e-4 --steps 24400; run d768-lr5.6e-4-100M --lr 5.6e-4 --steps 24400 ) &
run d768-lr3.75e-4-100M --lr 3.75e-4 --steps 24400
wait
B=$(for lr in 2.5e-4 3.75e-4 5.6e-4; do echo "$(loss d768-lr$lr-100M) $lr"; done | sort -n | head -1 | cut -d' ' -f2)
echo "best d=768 AdamW lr: $B" | tee $OUT/BEST.txt
( run "d768-lr$B-200M" --lr $B --steps 48800 ) &
run "d768-lr$B-400M" --lr $B --steps 97600
wait
echo "043 done"
