#!/bin/sh
# Experiment 031: does the speedup keep growing? 029/030 (d=384): 4.08x at 50M tokens, ~5.1x at 100M
# (>= 3.96x measured: the recipe at 100M beats AdamW at 400M).
#   recipe-200M   024 recipe at 200M tokens (48,800 steps)
#   adamw-400M    tuned AdamW at 400M tokens again, on the 8-shard set: 030 ran on the 2-shard set (~237M
#                 tokens), so it saw the data ~1.7 times; this measures what that repetition cost AdamW
#   adamw-800M    tuned AdamW at 800M tokens (195,200 steps), so the 100M point is measured and the 200M
#                 point is bracketed (~0.85 passes over the 8-shard set)
# Data: finewebedu-bpe8k-big = the same tokenizer and val shard as finewebedu-bpe8k, plus train shards 3-8
# (scripts/retokenize.py --tokenizer; checked to reproduce shard 1 token for token).
# Timed alone. Analysis: harness/analyze_031.py
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/031
mkdir -p $OUT
while pgrep -f "experiments/0[0-9][0-9]-" | grep -v $$ >/dev/null || pgrep -f "harness/train2.py" >/dev/null; do sleep 120; done
C="--d 384 --layers 6 --seq 256 --batch 16 --eval-every 2000 --vocab 8192 --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k-big --out $OUT"
run() { _rn=$1; shift; [ -f "$OUT/$_rn.jsonl" ] && grep -q summary "$OUT/$_rn.jsonl" || $PY harness/train2.py --name "$_rn" $C "$@"; }
run recipe-200M --steps 48800 --tst 4,0.25 --muon --muon-lr 0.01 --value-res --pko --x0-shortcut --normuon --ve 2 --oe 4194304,3,4 --oe-opt rowrms
$PY harness/analyze_031.py || true
run adamw-400M --steps 97600 --lr 7.5e-4
$PY harness/analyze_031.py || true
run adamw-800M --steps 195200 --lr 7.5e-4
$PY harness/analyze_031.py
echo "031 done"
