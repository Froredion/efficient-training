#!/bin/sh
# Experiment 044 (Mac mini): does fine-grained MoE add on top of the full recipe?
# 035: alone, MoE is ~1.03-1.07x over dense AdamW at d=384 / 25M tokens (AdamW, wants ~2x the dense LR).
# Here the recipe's dense FFN is swapped for --moe 4,G (4x routed FFN params, active FLOPs matched), everything
# else unchanged. d=384, 50M tokens, 4M-row tables, 8-shard set (no repetition).
#   recipe-ref            same-code, same-machine reference (033 repro-4m on the MBP was 3.5344; 043 is the AdamW d=768 envelope)
#   recipe-moe-G16 / G4   Muon LR 0.01 (the recipe's)
#   recipe-moe-G16-mlr0.02  experts are orthogonalised per expert, so their update scale differs from the dense
#                         FFN's (035 also found MoE wants a higher LR)
# Loss-per-FLOP only (wall-clock not comparable: experts computed dense-then-masked). One run at a time (memory).
# Analysis: harness/analyze_044.py
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/044
DATA_DIR=${DATA_DIR:-/Volumes/KINGSTON/caches/finewebedu-bpe8k-big}
C="--layers 6 --seq 256 --batch 16 --eval-every 1000 --vocab 8192 --data-dir $DATA_DIR --out $OUT"
R="--d 384 --steps 12200 --tst 4,0.25 --muon --value-res --pko --x0-shortcut --normuon --ve 2 --oe-opt rowrms --oe 4194304,3,4"
run() { _rn=$1; shift; [ -f "$OUT/$_rn.jsonl" ] && grep -q summary "$OUT/$_rn.jsonl" || $PY harness/train2.py --name "$_rn" $C $R "$@"; }
run recipe-ref --muon-lr 0.01
run recipe-moe-G16 --muon-lr 0.01 --moe 4,16
run recipe-moe-G4 --muon-lr 0.01 --moe 4,4
run recipe-moe-G16-mlr0.02 --muon-lr 0.02 --moe 4,16
echo "044 done"
