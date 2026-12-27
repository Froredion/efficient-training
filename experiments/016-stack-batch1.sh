#!/bin/sh
# Experiment 016: stacking batch 1, cheap fixes on top of the current stack (Muon+tst, 1.47x).
# Inventory and ceilings: notes/frontier/stacking-inventory.md. Each lever is added alone to the
# stack at d=384 (6 layers, 50M tokens, setup as 013), single seed, as a screen:
#   muon-wd  Muon has had no weight decay (AdamW baseline has 0.1). Sweep W so lr*W*steps at peak
#            LR spans ~0.3-5: 0.0025, 0.01, 0.04; extended one step at an edge. Then cautious decay
#            at the best W and at 2x it (it decays fewer coordinates).
#   qk-gain  learnable per-head query scale (QK-norm caps attention logits at +-8)
#   softcap  logit softcap 30 and 15 (speedrun)
#   mom-warmup  Muon momentum 0.85 -> 0.95 over 300 steps (speedrun)
#   ngram    hashed bigram table at 1x, 4x and 16x vocab rows (speedrun #62 used 5x)
# Bars: screen keeps a lever at >= 1.02x over the stack; kept levers then get 3 seeds (keep at
# >= 1.05x) and are combined, with muon-lr re-tuned (batch 1b, separate script).
# Stack reference: 009/013 mlr0.01-muon+tst, 3 seeds, 3.7259 +- 0.0063.
# Analysis: harness/analyze_016.py
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/016
mkdir -p $OUT
C="--d 384 --layers 6 --seq 256 --batch 16 --eval-every 1000 --out $OUT --vocab 8192 --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k --steps 12200"
S="--muon --muon-lr 0.01 --tst 4,0.25"
run() { [ -f "$OUT/$1.jsonl" ] && grep -q summary "$OUT/$1.jsonl" || $PY harness/train2.py --name "$@"; }
fin() { $PY -c "import json,sys; print([json.loads(l) for l in open('$OUT/$1.jsonl') if 'summary' in l][0]['final_val_loss'])"; }
best_wd() { $PY - <<'PY'
import json, glob
loss = {}
for p in glob.glob("runs/016/wd*-stack.jsonl"):
    s = [json.loads(l) for l in open(p) if '"summary"' in l]
    if s: loss[p.split("/wd")[1].split("-")[0]] = s[0]["final_val_loss"]
w = sorted(loss, key=float); b = min(loss, key=loss.get)
print(b, "lo" if b == w[0] else "hi" if b == w[-1] else "in")
PY
}
mul() { $PY -c "print(f'{$1*$2:.4g}')"; }

for w in 0.0025 0.01 0.04; do run "wd$w-stack" $C $S --muon-wd $w; done
set -- $(best_wd)
[ "$2" = lo ] && run "wd$(mul $1 0.25)-stack" $C $S --muon-wd $(mul $1 0.25)
[ "$2" = hi ] && run "wd$(mul $1 4)-stack" $C $S --muon-wd $(mul $1 4)
W=$(best_wd | cut -d' ' -f1); echo "best muon-wd $W" | tee $OUT/BEST.txt
for w in $W $(mul $W 2); do run "cwd$w-stack" $C $S --muon-wd $w --cwd; done
run "qkgain-stack"     $C $S --qk-gain
run "softcap30-stack"  $C $S --softcap 30
run "softcap15-stack"  $C $S --softcap 15
run "momwarm300-stack" $C $S --muon-mom-warmup 300
for r in 1 4 16; do run "ngram${r}x-stack" $C $S --ngram --ngram-rows $r; done
echo "016 done"
