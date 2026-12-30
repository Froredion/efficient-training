#!/bin/sh
# Experiment 024: can a leaner table optimizer unlock bigger oe tables on the Mac?
# 023: ve + oe 1M rows (lazy Adam, 12 bytes per table value, ~4.8 GB) = 3.5621 +- 0.0036, 2.97x at d=384.
# --oe-opt rowrms: lazy row-wise RMSprop (no first moment, one second-moment scalar per row; ~4 bytes per
# value), so 2M rows ~3.2 GB and 4M ~6.4 GB.
#   rowrms-1m   same table as 023's best, new optimizer: does it cost loss?
#   rowrms-2m, rowrms-4m   bigger tables
#   seeds 1-2 for the better of 2m/4m if it beats Adam-1m by >= 0.011
# Analysis: harness/analyze_024.py
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/024
mkdir -p $OUT
C="--d 384 --layers 6 --seq 256 --batch 16 --eval-every 1000 --vocab 8192 --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k --steps 12200 --out $OUT"
S="--tst 4,0.25 --muon --muon-lr 0.01 --value-res --pko --x0-shortcut --normuon --ve 2 --oe-opt rowrms"
run() { _rn=$1; shift; [ -f "$OUT/$_rn.jsonl" ] && grep -q summary "$OUT/$_rn.jsonl" || $PY harness/train2.py --name "$_rn" $C $S "$@"; }
loss() { grep -h summary "$OUT/$1.jsonl" | sed 's/.*"final_val_loss": \([0-9.]*\).*/\1/'; }
run rowrms-1m --oe 1048576,3,4
run rowrms-2m --oe 2097152,3,4
run rowrms-4m --oe 4194304,3,4
B=$(awk -v a="$(loss rowrms-2m)" -v b="$(loss rowrms-4m)" 'BEGIN{print (a < b) ? "2m:2097152" : "4m:4194304"}')
if awk -v l="$(loss rowrms-${B%%:*})" 'BEGIN{exit !(l < 3.5621 - 0.011)}'; then
  for s in 1 2; do run "rowrms-${B%%:*}@s$s" --oe ${B#*:},3,4 --seed $s; done
fi
$PY harness/analyze_024.py
echo "024 done"
