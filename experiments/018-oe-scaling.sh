#!/bin/sh
# Experiment 018: does over-encoding's gain on top of the stack hold with model size?
# 017 (d=384): --oe 262144,3,4 on Muon+tst = 2.00x vs tuned AdamW, 1.36x on the stack, 3 seeds.
# Rerun the same table at d=256 (4.7M) and d=576 (23.9M), each on its own tuned stack from 015
# (Muon+tst at the best muon-lr per size: 0.005 at d=256, 0.01 at d=576), same steps, 3 seeds.
# Table params: 262144 x d in total (2- and 3-gram slices together) = 67M / 101M / 151M at d=256/384/576,
# all lookups (no FLOPs); memory ~12 bytes x params with lazy Adam, ~1.8 GB at d=576.
# Analysis: harness/analyze_018.py (reads 017 for d=384).
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/018
mkdir -p $OUT
DATA="--seq 256 --batch 16 --vocab 8192 --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k --eval-every 1000 --out $OUT"
run() { [ -f "$OUT/$1.jsonl" ] && grep -q summary "$OUT/$1.jsonl" || $PY harness/train2.py --name "$@"; }
for spec in 256:5422:0.005 576:27450:0.01; do
  D=${spec%%:*}; R=${spec#*:}; S=${R%%:*}; M=${R#*:}
  for s in 0 1 2; do
    sfx=""; [ $s -gt 0 ] && sfx="@s$s"
    run "d$D-oe262144-stack$sfx" --d $D --layers 6 $DATA --steps $S --muon --muon-lr $M --tst 4,0.25 --oe 262144,3,4 --seed $s
  done
  $PY harness/analyze_018.py || true
done
echo "018 done"
