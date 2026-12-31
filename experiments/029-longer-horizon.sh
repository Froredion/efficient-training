#!/bin/sh
# Experiment 029: does the 024 recipe's speedup hold with 2x longer training?
# All results so far are at 50M tokens (~4.7 tokens/param, d=384). Speedups often shrink with longer
# training; the over-encoding paper says large tables need long training to converge (could grow).
#   adamw-200M     tuned AdamW (lr 7.5e-4) at 200M tokens, extends the 026 curve (12M-100M, timed alone)
#   recipe-100M    024 recipe at 100M tokens (24,400 steps, tst phase 25% of steps)
# Waits for other experiment scripts to finish. Analysis: harness/analyze_029.py
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/029
mkdir -p $OUT
while pgrep -f "experiments/0[0-9][0-9]-" | grep -v $$ >/dev/null || pgrep -f "harness/train2.py" >/dev/null; do sleep 120; done
C="--d 384 --layers 6 --seq 256 --batch 16 --eval-every 1000 --vocab 8192 --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k --out $OUT"
run() { _rn=$1; shift; [ -f "$OUT/$_rn.jsonl" ] && grep -q summary "$OUT/$_rn.jsonl" || $PY harness/train2.py --name "$_rn" $C "$@"; }
run adamw-200M --steps 48800 --lr 7.5e-4
run recipe-100M --steps 24400 --tst 4,0.25 --muon --muon-lr 0.01 --value-res --pko --x0-shortcut --normuon --ve 2 --oe 4194304,3,4 --oe-opt rowrms
$PY harness/analyze_029.py
echo "029 done"
