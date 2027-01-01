#!/bin/sh
# Experiment 032: extend the AdamW envelope so the recipe's 200M-token point (031: 3.2957 at 1.8e16 FLOPs)
# can be scored. Best AdamW so far near it: d=576 at 225M tokens, 3.4083 (4.1e16 FLOPs).
#   d576-450M   tuned AdamW d=576 (lr 5e-4, 015) at 450M tokens, 8-shard set (~8.3e16 FLOPs, ~7 h)
# Timed alone. Analysis: harness/analyze_031.py (envelope section)
set -e
cd "$(dirname "$0")/.."
OUT=runs/032
mkdir -p $OUT
while pgrep -f "experiments/0[0-9][0-9]-" | grep -v $$ >/dev/null || pgrep -f "harness/train2.py" >/dev/null; do sleep 120; done
[ -f $OUT/d576-450M.jsonl ] && grep -q summary $OUT/d576-450M.jsonl || .venv/bin/python harness/train2.py --name d576-450M \
  --d 576 --layers 6 --seq 256 --batch 16 --eval-every 2000 --vocab 8192 \
  --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k-big --out $OUT --steps 109800 --lr 5e-4
echo "032 done"
