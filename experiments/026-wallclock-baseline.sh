#!/bin/sh
# Experiment 026: re-time the tuned AdamW curve (d=384) with the Mac otherwise idle.
# 010's runs shared the Mac with other runs, so their seconds are inflated (50M tokens: 3,324 s, while
# 017+ stack runs timed alone take ~1,700-1,850 s). Same configs as 010 (lr 7.5e-4, seed 0), new out dir.
# Also re-times Muon+tst (009's mlr0.01-muon+tst) alone. Waits until no other experiment script or train2.py is running.
# Analysis: harness/analyze_026.py (wall-clock speedup = AdamW seconds to reach a loss / cell seconds)
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/026
mkdir -p $OUT
while pgrep -f "experiments/0[0-9][0-9]-" | grep -v $$ >/dev/null || pgrep -f "harness/train2.py" >/dev/null; do sleep 120; done
C="--d 384 --layers 6 --seq 256 --batch 16 --eval-every 1000 --vocab 8192 --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k --out $OUT"
run() { _rn=$1; shift; [ -f "$OUT/$_rn.jsonl" ] && grep -q summary "$OUT/$_rn.jsonl" || $PY harness/train2.py --name "$_rn" $C "$@"; }
for spec in 12M:3050 25M:6100 50M:12200 100M:24400; do
  run "adamw-${spec%%:*}" --steps ${spec#*:} --lr 7.5e-4
done
run muon-tst --steps 12200 --muon --muon-lr 0.01 --tst 4,0.25
$PY harness/analyze_026.py
echo "026 done"
