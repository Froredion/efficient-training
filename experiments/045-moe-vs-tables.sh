#!/bin/sh
# Experiment 045 (Mac mini): do MoE and the over-encoding tables overlap?
# 044: inside the full recipe, MoE costs 0.017-0.033 nats. If MoE helps once the oe tables are removed, the two
# levers compete for the same job (cheap parameters for n-gram-like knowledge); if it still hurts, the cause is
# elsewhere (undertrained experts, the tst phase, Muon on experts).
# Recipe minus --oe (value embeddings kept), d=384, 50M tokens, 8-shard set, Muon LR 0.01, 1 seed per cell.
#   notab-ref        recipe without oe tables
#   notab-moe-G4/G16 the same with --moe 4,G
# Loss-per-FLOP only. One run at a time. Analysis: harness/analyze_045.py
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/045
DATA_DIR=${DATA_DIR:-/Volumes/KINGSTON/caches/finewebedu-bpe8k-big}
C="--layers 6 --seq 256 --batch 16 --eval-every 1000 --vocab 8192 --data-dir $DATA_DIR --out $OUT"
R="--d 384 --steps 12200 --muon-lr 0.01 --tst 4,0.25 --muon --value-res --pko --x0-shortcut --normuon --ve 2"
run() { _rn=$1; shift; [ -f "$OUT/$_rn.jsonl" ] && grep -q summary "$OUT/$_rn.jsonl" || $PY harness/train2.py --name "$_rn" $C $R "$@"; }
run notab-ref
run notab-moe-G4 --moe 4,4
run notab-moe-G16 --moe 4,16
echo "045 done"
