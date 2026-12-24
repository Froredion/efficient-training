#!/bin/sh
# Experiment 009: is Muon x {token superposition, seq warmup} a real synergy, or mistuning?
# 008 found tst and seqwarm help only together with Muon. Here every cell gets an LR sweep:
#   AdamW cells (base, tst, seqwarm): lr 1.5e-3 / 3e-3 / 6e-3
#   Muon cells (muon, muon+tst, muon+seqwarm): muon-lr 0.01 / 0.02 / 0.04
# Runs at the default LR (3e-3, muon-lr 0.02) come from 007 where they exist.
# Synergy is real if tst/seqwarm still don't beat base at their best AdamW LR but do help Muon at its best LR.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/009
C="--d 384 --layers 6 --seq 256 --batch 16 --eval-every 1000 --out $OUT --vocab 8192 --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k --steps 12200"
for lr in 1.5e-3 6e-3; do
  $PY harness/train2.py --name "lr$lr-adamw"   $C --lr $lr
  $PY harness/train2.py --name "lr$lr-tst"     $C --lr $lr --tst 4,0.25
  $PY harness/train2.py --name "lr$lr-seqwarm" $C --lr $lr --seqwarm 0.25
done
$PY harness/train2.py --name "mlr0.02-muon+tst"     $C --muon --tst 4,0.25
$PY harness/train2.py --name "mlr0.02-muon+seqwarm" $C --muon --seqwarm 0.25
for m in 0.01 0.04; do
  $PY harness/train2.py --name "mlr$m-muon"          $C --muon --muon-lr $m
  $PY harness/train2.py --name "mlr$m-muon+tst"      $C --muon --muon-lr $m --tst 4,0.25
  $PY harness/train2.py --name "mlr$m-muon+seqwarm"  $C --muon --muon-lr $m --seqwarm 0.25
done
