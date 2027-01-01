#!/bin/sh
# Experiment 037 (moved to the MacBook Pro 2027-01-02: the Mac mini ran out of memory with other sessions' jobs):
# batch 5, lever 1 -- over-encoding up to 4-grams.
# --oe ROWS,N,K: N=3 (current) uses 2- and 3-gram tables; N=4 adds 4-grams. Total table values stay
# ROWS x d (the slice width shrinks from d/8 to d/12), so memory is unchanged. The paper (2501.16975) found
# 3-grams beat 2-grams; 4-grams untested at our scale.
#   reference    the MBP recipe on the same data: runs/033/repro-4m + runs/036/recipe-4m@s1,@s2
#   oe4gram      same with --oe 4194304,4,4
# Seeds 1-2 for oe4gram if >= 0.006 better than ref (~2 seed sd). Analysis: harness/analyze_037.py
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/037
mkdir -p $OUT
DATA_DIR=${DATA_DIR:-data/finewebedu-bpe8k-big}
C="--d 384 --layers 6 --seq 256 --batch 16 --eval-every 1000 --vocab 8192 --data-dir $DATA_DIR --steps 12200 --out $OUT"
S="--tst 4,0.25 --muon --muon-lr 0.01 --value-res --pko --x0-shortcut --normuon --ve 2 --oe-opt rowrms"
run() { _rn=$1; shift; [ -f "$OUT/$_rn.jsonl" ] && grep -q summary "$OUT/$_rn.jsonl" || $PY harness/train2.py --name "$_rn" $C $S "$@"; }
loss() { grep -h summary "$OUT/$1.jsonl" | sed 's/.*"final_val_loss": \([0-9.]*\).*/\1/'; }
run oe4gram --oe 4194304,4,4
if awk -v a="$(loss oe4gram)" 'BEGIN{exit !(a < 3.5344 - 0.006)}'; then
  for s in 1 2; do run "oe4gram@s$s" --oe 4194304,4,4 --seed $s; done
fi
echo "037 done"
