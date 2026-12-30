#!/bin/sh
# Experiment 023: the two batch-3 winners together, and a 1M-row oe table (d=384).
# Base: 019's four-lever stack (Muon+tst + value residual + PKO + x0 + NorMuon).
#   ve-oe512k   value embeddings x2 + oe 524,288 rows (021: ve 1.044x; 022: oe512k 1.056x); 3 seeds
#   ve-oe1m     value embeddings x2 + oe 1,048,576 rows (~4.8 GB of tables + lazy-Adam moments); 1 seed,
#               seeds 1-2 if >= 0.011 better than ve-oe512k
# Analysis: harness/analyze_023.py
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/023
mkdir -p $OUT
C="--d 384 --layers 6 --seq 256 --batch 16 --eval-every 1000 --vocab 8192 --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k --steps 12200 --out $OUT"
S="--tst 4,0.25 --muon --muon-lr 0.01 --value-res --pko --x0-shortcut --normuon --ve 2"
run() { _rn=$1; shift; [ -f "$OUT/$_rn.jsonl" ] && grep -q summary "$OUT/$_rn.jsonl" || $PY harness/train2.py --name "$_rn" $C $S "$@"; }
loss() { grep -h summary "$OUT/$1.jsonl" | sed 's/.*"final_val_loss": \([0-9.]*\).*/\1/'; }
mean() { for f in "$@"; do loss $f; done | awk '{s+=$1} END {print s/NR}'; }
run ve-oe512k --oe 524288,3,4
for s in 1 2; do run "ve-oe512k@s$s" --oe 524288,3,4 --seed $s; done
run ve-oe1m --oe 1048576,3,4
if awk -v l="$(loss ve-oe1m)" -v r="$(mean ve-oe512k ve-oe512k@s1 ve-oe512k@s2)" 'BEGIN{exit !(l < r - 0.011)}'; then
  for s in 1 2; do run "ve-oe1m@s$s" --oe 1048576,3,4 --seed $s; done
fi
$PY harness/analyze_023.py
echo "023 done"
