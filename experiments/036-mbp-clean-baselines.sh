#!/bin/sh
# Experiment 036 (MacBook Pro): rebuild the reference cells on the 8-shard set, so no comparison mixes data sets.
# 034/035: repeating the 2-shard set costs the recipe ~0.04 nats at d=576 (less at d=384, little for AdamW).
#   AdamW d=384 (lr 7.5e-4): 12M / 25M / 50M / 100M / 200M tokens    (400M / 800M already on 8 shards: 031)
#   AdamW d=576 (lr 5e-4):   56M / 112M / 225M tokens                 (450M already on 8 shards: 032)
#   recipe d=384 4M rows: seeds 1, 2 (seed 0 = 033 repro-4m)
# Loss-per-FLOP only (shared machine). Runs two at a time. Analysis: harness/analyze_036.py
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/036
mkdir -p $OUT
DATA_DIR=${DATA_DIR:-data/finewebedu-bpe8k-big}
C="--layers 6 --seq 256 --batch 16 --eval-every 1000 --vocab 8192 --data-dir $DATA_DIR --out $OUT"
run() { _rn=$1; shift; [ -f "$OUT/$_rn.jsonl" ] && grep -q summary "$OUT/$_rn.jsonl" || $PY harness/train2.py --name "$_rn" $C "$@"; }
R="--d 384 --steps 12200 --muon-lr 0.01 --tst 4,0.25 --muon --value-res --pko --x0-shortcut --normuon --ve 2 --oe-opt rowrms --oe 4194304,3,4"
( for spec in 12M:3050 25M:6100 50M:12200 100M:24400 200M:48800; do
    run "d384-adamw-${spec%%:*}" --d 384 --lr 7.5e-4 --steps ${spec#*:}; done ) &
( for spec in 56M:13725 112M:27450 225M:54900; do
    run "d576-adamw-${spec%%:*}" --d 576 --lr 5e-4 --steps ${spec#*:}; done
  for s in 1 2; do run "recipe-4m@s$s" $R --seed $s; done ) &
wait
echo "036 done"
