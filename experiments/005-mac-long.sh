#!/bin/sh
# Experiment 005: each lever alone at a budget where gains should start to show (50M tokens), on the Mac.
# Baseline at 3 budgets, each fully decayed, gives the reference curve. One seed, untuned LR: a go/no-go
# check per lever before renting GPUs, not the measurement.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/005
C="--d 256 --layers 4 --seq 256 --batch 16 --eval-every 500 --out $OUT"
S=12200   # 4096 positions/step -> ~50M tokens
$PY harness/train2.py --name base-12M $C --steps 3050
$PY harness/train2.py --name base-25M $C --steps 6100
$PY harness/train2.py --name base-50M $C --steps $S
$PY harness/train2.py --name muon     $C --steps $S --muon
$PY harness/train2.py --name tst      $C --steps $S --tst 4,0.25
$PY harness/train2.py --name grow     $C --steps $S --grow 0.25
$PY harness/train2.py --name seqwarm  $C --steps $S --seqwarm 0.25
$PY harness/train2.py --name ngram    $C --steps $S --ngram
$PY harness/train2.py --name merge    $C --steps $S --merge 0.999
$PY harness/compare2.py $OUT --base base | tee $OUT/RESULTS.txt
