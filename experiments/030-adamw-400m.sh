#!/bin/sh
# Experiment 030: tuned AdamW d=384 at 400M tokens, so the recipe's 100M-token result (029: 3.4387,
# below AdamW's 200M point) is measured instead of extrapolated. Timed alone. Analysis: harness/analyze_029.py
set -e
cd "$(dirname "$0")/.."
OUT=runs/030
mkdir -p $OUT
while pgrep -f "experiments/0[0-9][0-9]-" | grep -v $$ >/dev/null || pgrep -f "harness/train2.py" >/dev/null; do sleep 120; done
[ -f $OUT/adamw-400M.jsonl ] && grep -q summary $OUT/adamw-400M.jsonl || .venv/bin/python harness/train2.py --name adamw-400M \
  --d 384 --layers 6 --seq 256 --batch 16 --eval-every 1000 --vocab 8192 \
  --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k --out $OUT --steps 97600 --lr 7.5e-4
.venv/bin/python harness/analyze_029.py
echo "030 done"
