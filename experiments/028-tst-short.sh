#!/bin/sh
# Experiment 028: with the tables, does tst still pay? 027: tst phase 40% +0.013, 15% -0.004 vs 25%.
# The oe tables only train after the tst phase, so a shorter phase gives them more steps.
#   tst0.1   phase 10% of steps
#   notst    no token superposition
# Base: 024 recipe (four-lever stack + ve x2 + oe 4M rows rowrms; 3.5405 +- 0.0032). One seed each;
# cells >= 0.008 better get seeds 1-2. tst0.15 (027) also gets seeds 1-2 if the trend points shorter.
# Analysis: harness/analyze_028.py
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/028
mkdir -p $OUT
C="--d 384 --layers 6 --seq 256 --batch 16 --eval-every 1000 --vocab 8192 --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k --steps 12200 --out $OUT"
S="--muon --muon-lr 0.01 --value-res --pko --x0-shortcut --normuon --ve 2 --oe 4194304,3,4 --oe-opt rowrms"
run() { _rn=$1; shift; [ -f "$OUT/$_rn.jsonl" ] && grep -q summary "$OUT/$_rn.jsonl" || $PY harness/train2.py --name "$_rn" $C $S "$@"; }
loss() { grep -h summary "$OUT/$1.jsonl" | sed 's/.*"final_val_loss": \([0-9.]*\).*/\1/'; }
run tst0.1 --tst 4,0.1
run notst
for c in tst0.1:--tst_4,0.1 notst:; do
  cell=${c%%:*}
  if awk -v l="$(loss $cell)" 'BEGIN{exit !(l < 3.5405 - 0.008)}'; then
    for s in 1 2; do run "$cell@s$s" $(echo ${c#*:} | tr _ ' ') --seed $s; done
  fi
done
# the 15% cell from 027: seed it here if either shorter cell beat the recipe at all
if awk -v a="$(loss tst0.1)" -v b="$(loss notst)" 'BEGIN{exit !(a < 3.5405 || b < 3.5405)}'; then
  cp runs/027/tst0.15.jsonl $OUT/tst0.15.jsonl
  for s in 1 2; do run "tst0.15@s$s" --tst 4,0.15 --seed $s; done
fi
$PY harness/analyze_028.py
echo "028 done"
