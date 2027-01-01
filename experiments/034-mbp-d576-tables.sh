#!/bin/sh
# Experiment 034 (MacBook Pro): is the d=576 table gain real? 033: d=576 with 4M rows = 3.2921 (1 seed),
# 0.052 below 025's 2M rows on the Mac mini (3 seeds) -- but 033's d=384 repro ran 0.006 below the Mac mini.
#   d576-2m        same-machine reference for 025 (2M rows)
#   d576-4m@s1,@s2 seeds for 033's d576-4m
#   d576-8m        8M rows (~19 GB of tables)
# Loss-per-FLOP only. Analysis: harness/analyze_033.py
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/033
DATA_DIR=${DATA_DIR:-data/finewebedu-bpe8k-big}
C="--layers 6 --seq 256 --batch 16 --eval-every 1000 --vocab 8192 --data-dir $DATA_DIR --out $OUT"
L="--tst 4,0.25 --muon --value-res --pko --x0-shortcut --normuon --ve 2 --oe-opt rowrms --d 576 --steps 27450 --muon-lr 0.01"
run() { _rn=$1; shift; [ -f "$OUT/$_rn.jsonl" ] && grep -q summary "$OUT/$_rn.jsonl" || $PY harness/train2.py --name "$_rn" $C $L "$@"; }
run d576-2m --oe 2097152,3,4
for s in 1 2; do run "d576-4m@s$s" --oe 4194304,3,4 --seed $s; done
run d576-8m --oe 8388608,3,4
echo "034 done"
