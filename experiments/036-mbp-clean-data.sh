#!/bin/sh
# Experiment 036 (MacBook Pro): rerun the headline cells on the 8-shard set, since 035 showed the tables
# lose ~0.04 nats to repetition on the 2-shard set at d=576. Loss-per-FLOP only.
#   d=384 recipe seeds 1, 2 (seed 0 = 033's repro-4m); d=256 recipe seeds 0-2; d=384 recipe at 100M tokens
# Analysis: harness/analyze_036.py
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/033
DATA_DIR=${DATA_DIR:-data/finewebedu-bpe8k-big}
C="--layers 6 --seq 256 --batch 16 --eval-every 1000 --vocab 8192 --data-dir $DATA_DIR --out $OUT"
L="--tst 4,0.25 --muon --value-res --pko --x0-shortcut --normuon --ve 2 --oe-opt rowrms --oe 4194304,3,4"
run() { _rn=$1; shift; [ -f "$OUT/$_rn.jsonl" ] && grep -q summary "$OUT/$_rn.jsonl" || $PY harness/train2.py --name "$_rn" $C $L "$@"; }
for s in 1 2; do run "repro-4m@s$s" --d 384 --steps 12200 --muon-lr 0.01 --seed $s; done
for s in 0 1 2; do sfx=""; [ $s -gt 0 ] && sfx="@s$s"; run "d256-4m$sfx" --d 256 --steps 5422 --muon-lr 0.005 --seed $s; done
run recipe-100M --d 384 --steps 24400 --muon-lr 0.01
echo "036 done"
