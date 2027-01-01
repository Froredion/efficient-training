#!/bin/sh
# Experiment 033 (MacBook Pro, M5 Max, 64 GB): table sizes that don't fit in 16 GB.
# Loss-per-FLOP only: this machine is shared with other work, so its seconds are not used.
#   A. repro-4m        the 024 recipe (seed 0) on the 8-shard set: should land near 024's 3.5405 +- 0.0032
#   B. rows-8m, rows-16m   d=384, oe 8M / 16M rows rowrms (~13 / ~26 GB of tables)
#   C. d576-4m         d=576 with 4M rows (025 could only fit 2M there: 1.11x on the four-lever stack)
# DATA_DIR defaults to the MacBook Pro copy of finewebedu-bpe8k-big. Analysis: harness/analyze_033.py
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/033
mkdir -p $OUT
DATA_DIR=${DATA_DIR:-data/finewebedu-bpe8k-big}
C="--layers 6 --seq 256 --batch 16 --eval-every 1000 --vocab 8192 --data-dir $DATA_DIR --out $OUT"
L="--tst 4,0.25 --muon --value-res --pko --x0-shortcut --normuon --ve 2 --oe-opt rowrms"
run() { _rn=$1; shift; [ -f "$OUT/$_rn.jsonl" ] && grep -q summary "$OUT/$_rn.jsonl" || $PY harness/train2.py --name "$_rn" $C $L "$@"; }
D384="--d 384 --steps 12200 --muon-lr 0.01"
run repro-4m $D384 --oe 4194304,3,4
run rows-8m  $D384 --oe 8388608,3,4
run rows-16m $D384 --oe 16777216,3,4
run d576-4m --d 576 --steps 27450 --muon-lr 0.01 --oe 4194304,3,4
$PY harness/analyze_033.py
echo "033 done"
