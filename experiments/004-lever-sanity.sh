#!/bin/sh
# Experiment 004: Mac sanity check — does each lever run and move in the expected direction at tiny scale?
# Not a measurement of gains (untuned, tiny, one seed); a bug check before renting GPUs.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/004
C="--d 256 --layers 4 --seq 256 --batch 16 --steps 1500 --eval-every 100 --out $OUT"
$PY harness/train2.py --name base    $C
$PY harness/train2.py --name muon    $C --muon
$PY harness/train2.py --name grow    $C --grow 0.25
$PY harness/train2.py --name tst     $C --tst 4,0.25
$PY harness/train2.py --name seqwarm $C --seqwarm 0.25
$PY harness/train2.py --name ngram   $C --ngram
$PY harness/train2.py --name merge   $C --merge 0.995
