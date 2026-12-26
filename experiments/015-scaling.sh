#!/bin/sh
# Experiment 015: does the Muon x tst result hold as the model grows?
# 010-013 measured everything at one size (d=384, 6 layers, 10.6M non-embedding params, 50M tokens).
# Known from the literature: Muon's own speedup shrinks with scale (Wen et al. 2025: 1.4x at 130M ->
# 1.1x at 1.2B). Not measured anywhere: whether the Muon x tst interaction (013a: +6%, CI 1.04-1.09)
# shrinks, holds or grows with size (notes/novelty/compounding-pairs.md: no TST x Muon study).
#
# Two more widths at 6 layers, same tokens/param as 010 (~4.7): d=256 (4.7M, 22M tokens) and
# d=576 (23.9M, 113M tokens). d=384 is reused from 010/012/013. At each size, every cell is tuned:
#   1. AdamW LR sweep around 7.5e-4*384/d (x0.5, x1, x2); extended one step if the best is at an edge
#   2. baseline curve at the best AdamW LR: 0.5x and 2x budgets, plus seeds 1,2 at 1x
#   3. Muon sweep (muon-lr 0.0025/0.005/0.01, extended at an edge); tst at the AdamW LR;
#      muon+tst at the best Muon LR and 2x it
#   4. seeds 1,2 of muon, tst and muon+tst at their best LRs
# d=256 runs first (about 2 h in total) for an early read; d=576 takes about 2 days.
# Analysis: harness/analyze_015.py
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/015
mkdir -p $OUT
DATA="--seq 256 --batch 16 --vocab 8192 --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k --eval-every 1000 --out $OUT"
run() { [ -f "$OUT/$1.jsonl" ] && grep -q summary "$OUT/$1.jsonl" || $PY harness/train2.py --name "$@"; }
# best NAME_PREFIX CELL: the LR label with the lowest final loss among $OUT/<prefix>-lr<LR>-<cell>.jsonl
best() { $PY - "$1" "$2" <<'EOF'
import json, sys, glob
pre, cell = sys.argv[1:]
loss = {}
for p in glob.glob(f"runs/015/{pre}-lr*-{cell}.jsonl"):
    s = [json.loads(l) for l in open(p) if '"summary"' in l]
    if s:
        loss[p.split("-lr")[1].rsplit("-" + cell, 1)[0].split("@")[0]] = s[0]["final_val_loss"]
lrs = sorted(loss, key=float)
b = min(loss, key=loss.get)
edge = "lo" if b == lrs[0] else "hi" if b == lrs[-1] else "in"
print(b, edge)
EOF
}
mul() { $PY -c "print(f'{$1*$2:.4g}')"; }

for spec in 256:5422 576:27450; do
  D=${spec%%:*}; S=${spec##*:}; P="d$D"
  C="--d $D --layers 6 $DATA"
  # 1. AdamW LR sweep
  A0=$(mul 7.5e-4 "384/$D")
  for lr in $(mul $A0 0.5) $A0 $(mul $A0 2); do run "$P-lr$lr-adamw" $C --steps $S --lr $lr; done
  set -- $(best $P adamw)
  [ "$2" = lo ] && run "$P-lr$(mul $1 0.5)-adamw" $C --steps $S --lr $(mul $1 0.5)
  [ "$2" = hi ] && run "$P-lr$(mul $1 2)-adamw" $C --steps $S --lr $(mul $1 2)
  A=$(best $P adamw | cut -d' ' -f1); echo "$P best AdamW lr $A" | tee -a $OUT/BEST.txt
  # 2. baseline curve
  run "$P-base-0.5x" $C --steps $((S / 2)) --lr $A
  run "$P-base-2x" $C --steps $((S * 2)) --lr $A
  for s in 1 2; do run "$P-lr$A-adamw@s$s" $C --steps $S --lr $A --seed $s; done
  # 3. Muon, tst, muon+tst
  for m in 0.0025 0.005 0.01; do run "$P-lr$m-muon" $C --steps $S --muon --muon-lr $m; done
  set -- $(best $P muon)
  [ "$2" = lo ] && run "$P-lr$(mul $1 0.5)-muon" $C --steps $S --muon --muon-lr $(mul $1 0.5)
  [ "$2" = hi ] && run "$P-lr$(mul $1 2)-muon" $C --steps $S --muon --muon-lr $(mul $1 2)
  M=$(best $P muon | cut -d' ' -f1); echo "$P best Muon lr $M" | tee -a $OUT/BEST.txt
  run "$P-lr$A-tst" $C --steps $S --lr $A --tst 4,0.25
  for m in $M $(mul $M 2); do run "$P-lr$m-muon+tst" $C --steps $S --muon --muon-lr $m --tst 4,0.25; done
  MT=$(best $P muon+tst | cut -d' ' -f1); echo "$P best Muon+tst lr $MT" | tee -a $OUT/BEST.txt
  # 4. seeds
  for s in 1 2; do
    run "$P-lr$M-muon@s$s" $C --steps $S --muon --muon-lr $M --seed $s
    run "$P-lr$A-tst@s$s" $C --steps $S --lr $A --tst 4,0.25 --seed $s
    run "$P-lr$MT-muon+tst@s$s" $C --steps $S --muon --muon-lr $MT --tst 4,0.25 --seed $s
  done
  $PY harness/analyze_015.py || true
done
echo "015 done"
