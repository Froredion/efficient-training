#!/bin/sh
# Experiment 022: do batch 3's small levers compound, and does a bigger oe table still pay?
# Base: 019's four-lever stack (3.5875 +- 0.0058, 2.65x at d=384).
#   combo3     + value embeddings x2 + U-net skips + tail average 10%   (021: 1.044x / 1.031x / 1.034x alone)
#   oe512k     over-encoding table 262,144 -> 524,288 rows (017 slope: ~0.03 nats per 10x rows); ~2.4 GB
# 3 seeds for combo3 (expected gain ~0.02 nats, near the noise); oe512k 1 seed, seeds if >= 0.011 better.
# Analysis: harness/analyze_022.py
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/022
mkdir -p $OUT
C="--d 384 --layers 6 --seq 256 --batch 16 --eval-every 1000 --vocab 8192 --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k --steps 12200 --out $OUT"
S="--tst 4,0.25 --muon --muon-lr 0.01 --value-res --pko --x0-shortcut --normuon"
run() { _rn=$1; shift; [ -f "$OUT/$_rn.jsonl" ] && grep -q summary "$OUT/$_rn.jsonl" || $PY harness/train2.py --name "$_rn" $C $S "$@"; }
loss() { grep -h summary "$OUT/$1.jsonl" | sed 's/.*"final_val_loss": \([0-9.]*\).*/\1/'; }
COMBO="--oe 262144,3,4 --ve 2 --unet --tail-avg 0.1"
run combo3 $COMBO
for s in 1 2; do run "combo3@s$s" $COMBO --seed $s; done
run oe512k --oe 524288,3,4
if awk -v l="$(loss oe512k)" 'BEGIN{exit !(l < 3.5875 - 0.011)}'; then
  for s in 1 2; do run "oe512k@s$s" --oe 524288,3,4 --seed $s; done
fi
$PY harness/analyze_022.py
echo "022 done"
