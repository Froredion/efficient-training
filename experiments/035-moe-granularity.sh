#!/bin/sh
# Experiment 035: fine-grained MoE with the fixed router, against the tuned dense AdamW curve (026, same machine/data).
# d=384 x 6, 25M tokens, AdamW (no other levers). Routed FFN params 4x dense (X=4); G experts of width 4d/G active,
# so active FLOPs match dense (+ router). G=1 is classic top-1 (4 experts), G=64 is 256 experts of width 24.
# The first pilot (branch moe-expert-sweep, runs/008 there) had a dead router at G=1 and slow balancing; see log 035.
#   moe-G{1,4,16,64}     LR 7.5e-4 (the tuned dense LR)
#   moe-G16-lr{3.75e-4,1.5e-3}   is the dense LR right for MoE? (Tian et al. 2609.08690: it shifts with sparsity)
# Wall-clock is not comparable: experts are computed dense-then-masked (~2.2x dense seconds/step on MPS).
# Analysis: harness/analyze_035.py
set -e
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
OUT=runs/035
DATA_DIR=${DATA_DIR:-/Volumes/KINGSTON/caches/finewebedu-bpe8k}
C="--d 384 --layers 6 --seq 256 --batch 16 --steps 6100 --eval-every 1000 --vocab 8192 --data-dir $DATA_DIR --out $OUT"
run() { _rn=$1; shift; [ -f "$OUT/$_rn.jsonl" ] && grep -q summary "$OUT/$_rn.jsonl" || $PY harness/train2.py --name "$_rn" $C "$@"; }
for g in 16 1 4 64; do run "moe-G$g" --lr 7.5e-4 --moe 4,$g; done
run moe-G16-lr1.5e-3 --lr 1.5e-3 --moe 4,16
run moe-G16-lr3.75e-4 --lr 3.75e-4 --moe 4,16
echo "035 done"
