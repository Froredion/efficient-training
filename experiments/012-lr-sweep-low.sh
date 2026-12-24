#!/bin/sh
# Experiment 012: extend the 009 LR sweep downward. In 009 every cell's best LR was the lowest tried
# (AdamW cells 1.5e-3, Muon cells 0.01), and 010 found AdamW better still at 7.5e-4. If tst or
# seqwarm improve more than the baseline at lower LRs, the Muon x tst interaction could be mistuning.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/012
C="--d 384 --layers 6 --seq 256 --batch 16 --eval-every 1000 --out $OUT --vocab 8192 --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k --steps 12200"
run() { [ -f "$OUT/$1.jsonl" ] && grep -q summary "$OUT/$1.jsonl" || $PY harness/train2.py --name "$@"; }
for lr in 7.5e-4 3.75e-4; do
  run "lr$lr-tst"     $C --lr $lr --tst 4,0.25
  run "lr$lr-seqwarm" $C --lr $lr --seqwarm 0.25
done
for m in 0.005 0.0025; do
  run "mlr$m-muon"         $C --muon --muon-lr $m
  run "mlr$m-muon+tst"     $C --muon --muon-lr $m --tst 4,0.25
  run "mlr$m-muon+seqwarm" $C --muon --muon-lr $m --seqwarm 0.25
done
echo "012 done"
