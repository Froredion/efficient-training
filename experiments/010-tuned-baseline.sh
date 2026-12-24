#!/bin/sh
# Experiment 010: a tuned AdamW baseline curve.
# 009 found the baseline was mistuned: lr 1.5e-3 beat our default 3e-3 by 1.35x, and the lowest
# LR tried won, so the optimum may be lower still. Here:
#   1. extend the AdamW sweep down (7.5e-4, 3.75e-4) at the 50M-token budget,
#   2. pick the best of {3.75e-4, 7.5e-4, 1.5e-3, 3e-3},
#   3. rebuild the baseline curve at that LR: 12M, 25M, 100M tokens, plus two more seeds at 50M.
# Every speedup is then re-measured against this curve.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/010
mkdir -p $OUT
C="--d 384 --layers 6 --seq 256 --batch 16 --eval-every 1000 --out $OUT --vocab 8192 --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k"
for lr in 7.5e-4 3.75e-4; do
  [ -f "$OUT/lr$lr-adamw.jsonl" ] || $PY harness/train2.py --name "lr$lr-adamw" $C --steps 12200 --lr $lr
done
cp runs/009/lr1.5e-3-adamw.jsonl $OUT/
BEST=$($PY - <<'EOF'
import json, glob, statistics
runs = {"3e-3": [json.loads(l) for p in glob.glob("runs/007/base-50M@s*.jsonl") for l in open(p)]}
for p in glob.glob("runs/010/lr*-adamw.jsonl"):
    runs[p.split("/")[-1][2:-12]] = [json.loads(l) for l in open(p)]
loss = {lr: statistics.mean(r["final_val_loss"] for r in rs if r["type"] == "summary") for lr, rs in runs.items()}
print(min(loss, key=loss.get))
EOF
)
echo "best AdamW lr: $BEST" | tee $OUT/BEST_LR.txt
for spec in 12M:3050 25M:6100 100M:24400; do
  n=${spec%%:*}; s=${spec##*:}
  [ -f "$OUT/tuned-base-$n.jsonl" ] || $PY harness/train2.py --name "tuned-base-$n" $C --steps $s --lr $BEST
done
if [ "$BEST" = 3e-3 ]; then echo "default LR was already best; 007 baseline stands"; exit 0; fi
cp "$OUT/lr$BEST-adamw.jsonl" "$OUT/tuned-base-50M@s0.jsonl"
for seed in 1 2; do
  [ -f "$OUT/tuned-base-50M@s$seed.jsonl" ] || $PY harness/train2.py --name "tuned-base-50M@s$seed" $C --steps 12200 --lr $BEST --seed $seed
done
echo "010 done"
