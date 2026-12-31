#!/bin/sh
# Experiment 027: stacking batch 4 on the 024 recipe (four-lever stack + ve x2 + oe 4M rows rowrms;
# 3.5405 +- 0.0032 over 3 seeds, 3.27x vs tuned AdamW at d=384).
#   inj1, inj13   Engram-style re-injection of the n-gram memory at block 1 / blocks 1 and 3 (context gate
#                 sigmoid(<norm x, norm K m>/sqrt d), value V m, V zero-init; DeepSeek Engram arXiv 2601.07372).
#                 Reuses the same tables: no extra memory; +2d^2 matmul params per injecting block (counted).
#   tst0.15, tst0.4   token-superposition phase 25% -> 15% / 40% of steps (tuned before the tables existed;
#                 the tables only train after the phase)
# One seed each; cells >= 0.008 nats (~2.5 seed sd) better than the recipe get seeds 1 and 2.
# Analysis: harness/analyze_027.py
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/027
mkdir -p $OUT
C="--d 384 --layers 6 --seq 256 --batch 16 --eval-every 1000 --vocab 8192 --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k --steps 12200 --out $OUT"
S="--muon --muon-lr 0.01 --value-res --pko --x0-shortcut --normuon --ve 2 --oe 4194304,3,4 --oe-opt rowrms"
run() { _rn=$1; shift; [ -f "$OUT/$_rn.jsonl" ] && grep -q summary "$OUT/$_rn.jsonl" || $PY harness/train2.py --name "$_rn" $C $S "$@"; }
loss() { grep -h summary "$OUT/$1.jsonl" | sed 's/.*"final_val_loss": \([0-9.]*\).*/\1/'; }
CELLS="inj1:--tst_4,0.25_--inject_1 inj13:--tst_4,0.25_--inject_1,3 tst0.15:--tst_4,0.15 tst0.4:--tst_4,0.4"
for c in $CELLS; do run ${c%%:*} $(echo ${c#*:} | tr _ ' '); done
for c in $CELLS; do
  cell=${c%%:*}
  if awk -v l="$(loss $cell)" 'BEGIN{exit !(l < 3.5405 - 0.008)}'; then
    for s in 1 2; do run "$cell@s$s" $(echo ${c#*:} | tr _ ' ') --seed $s; done
  fi
done
$PY harness/analyze_027.py
echo "027 done"
