#!/bin/sh
# Experiment 017: over-encoding (hashed 2- and 3-gram input embeddings) on top of the stack.
# Published (Huang et al. 2025, arXiv 2501.16975): loss falls log-linearly with table rows
# (-0.0256 per 10x at OLMoE-1.3B); 5.7x faster loss convergence at 1B. Lookups cost no FLOPs.
# 016 (stacking batch 1) scans the modded-nanogpt bigram table at 1x/4x/16x vocab rows on the same
# stack. 017 asks what the paper's design adds beyond that: trigrams, the hierarchical sum into the
# input, sliced tables (k=4), and lazy Adam. Note: under tst the first 25% of steps feed token
# groups, so the n-gram tables only train in the last 75%.
# Memory: 12 bytes x d per row (table + two lazy-Adam moments): 256k rows at d=384 is ~1.2 GB.
# The Mac is shared, so tables stop at 256k rows; 1M+ waits for the GPU stage.
#   A. stack + --oe 65536,3,4 and + --oe 262144,3,4
#   B. seeds 1,2 of the better size
# Reference: stack = mlr0.01-muon+tst, 3 seeds, 3.7259 +- 0.0063 (009/013); 016's ngram-rows cells.
# Bars: >= 1.05x over the stack with 3 seeds, and beat 016's best bigram-table cell.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/017
C="--d 384 --layers 6 --seq 256 --batch 16 --eval-every 1000 --vocab 8192 --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k --steps 12200 --out $OUT"
S="--muon --muon-lr 0.01 --tst 4,0.25"
run() { n=$1; shift; [ -f "$OUT/$n.jsonl" ] && grep -q summary "$OUT/$n.jsonl" || $PY harness/train2.py --name "$n" $C $S "$@"; }
loss() { grep -h summary "$OUT/$1.jsonl" | sed 's/.*"final_val_loss": \([0-9.]*\).*/\1/'; }

for m in 65536 262144; do run oe${m}-stack --oe $m,3,4; done
M=$(awk -v a="$(loss oe65536-stack)" -v b="$(loss oe262144-stack)" 'BEGIN{print (a < b) ? 65536 : 262144}')
echo "best over-encoding size: $M" | tee $OUT/BEST.txt
for s in 1 2; do run "oe${M}-stack@s$s" --oe $M,3,4 --seed $s; done
echo "017 done"
