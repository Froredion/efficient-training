#!/bin/sh
# Experiment 019: stacking batch 2 on the new stack (Muon 0.01 + tst + over-encoding 262144,3,4; 017:
# 3.6523 +- 0.0043 over 3 seeds, 2.00x vs tuned AdamW at d=384). Inventory ranks 2, 4, 5, 7
# (notes/frontier/stacking-inventory.md), all untested here:
#   --value-res    value residual from layer 1, learnable lambda (speedrun #9: ~1.15x fixed-step with lambda)
#   --pko          partial RoPE on half the head dims + keys shifted +1 on the static half (Open Athena ~1.2x)
#   --x0-shortcut  x <- a*x + b*x0 before each block (speedrun #9: ~1.07x fixed-step)
#   --normuon      NorMuon per-row normalization after Newton-Schulz (+11% over Muon at 1.1B)
#   all four together
# One seed each; any cell >= 0.011 nats (~1.05x) better than the stack gets seeds 1 and 2.
# Analysis: harness/analyze_019.py
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/019
mkdir -p $OUT
C="--d 384 --layers 6 --seq 256 --batch 16 --eval-every 1000 --vocab 8192 --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k --steps 12200 --out $OUT"
S="--muon --muon-lr 0.01 --tst 4,0.25 --oe 262144,3,4"
run() { _rn=$1; shift; [ -f "$OUT/$_rn.jsonl" ] && grep -q summary "$OUT/$_rn.jsonl" || $PY harness/train2.py --name "$_rn" $C $S "$@"; }
loss() { grep -h summary "$OUT/$1.jsonl" | sed 's/.*"final_val_loss": \([0-9.]*\).*/\1/'; }

run vres --value-res
run pko --pko
run x0 --x0-shortcut
run normuon --normuon
run all4 --value-res --pko --x0-shortcut --normuon
for c in vres:--value-res pko:--pko x0:--x0-shortcut normuon:--normuon "all4:--value-res --pko --x0-shortcut --normuon"; do
  n=${c%%:*}; f=${c#*:}
  if awk -v l="$(loss $n)" 'BEGIN{exit !(l < 3.6523 - 0.011)}'; then
    for s in 1 2; do run "$n@s$s" $f --seed $s; done
  fi
done
$PY harness/analyze_019.py
echo "019 done"
