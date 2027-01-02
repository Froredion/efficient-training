#!/bin/sh
# Experiment 046 (MacBook Pro): how does MoE's effect inside the recipe change with model size?
# 044 (d=384): MoE G=4 inside the recipe costs +0.017 nats. Frontier MoE gains grow with compute, so the question a
# small setup can answer is the slope: does the cost shrink (MoE on course to pay off at larger scale) or stay/grow
# (something in the stack, likely the tables, fights it)?
# References are the existing 8-shard recipe runs on this machine, 3 seeds each: runs/033/d256-4m{,@s1,@s2}
# (3.7910 +- 0.0092) and runs/033/d576-4m{,@s1,@s2} (3.2948 +- 0.0024). Same flags plus --moe 4,4.
#   d256-moe-G4, @s1   (d=256's seed sd is 0.009, so two seeds)
#   d576-moe-G4
# Loss-per-FLOP only; the three run concurrently. Analysis: harness/analyze_046.py (needs runs/033 and runs/044)
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/046
mkdir -p $OUT
DATA_DIR=${DATA_DIR:-data/finewebedu-bpe8k-big}
C="--layers 6 --seq 256 --batch 16 --eval-every 1000 --vocab 8192 --data-dir $DATA_DIR --out $OUT"
L="--tst 4,0.25 --muon --value-res --pko --x0-shortcut --normuon --ve 2 --oe-opt rowrms --oe 4194304,3,4 --moe 4,4"
run() { _rn=$1; shift; [ -f "$OUT/$_rn.jsonl" ] && grep -q summary "$OUT/$_rn.jsonl" || $PY harness/train2.py --name "$_rn" $C $L "$@"; }
run d576-moe-G4 --d 576 --steps 27450 --muon-lr 0.01 > $OUT/d576.log 2>&1 &
run d256-moe-G4 --d 256 --steps 5422 --muon-lr 0.005 > $OUT/d256.log 2>&1 &
run d256-moe-G4@s1 --d 256 --steps 5422 --muon-lr 0.005 --seed 1 > $OUT/d256s1.log 2>&1 &
wait
echo "046 done"
