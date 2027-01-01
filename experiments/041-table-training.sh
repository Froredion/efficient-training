#!/bin/sh
# Experiment 041 (MacBook Pro): how the oe tables are trained, on the 024 recipe (d=384, 4M rows, 8-shard set).
# From notes/novelty/own-levers-2027-01.md (ranks 1-2) and notes/frontier/new-levers-2027-01.md (table fixes).
#  E  rare-row step size. Both table optimizers bias-correct with the global step, so a row first touched
#     late takes ~4.5x lr (rowrms). Rows get ~9 touches per run at 4M rows, so most live in that regime.
#     bc-row      per-row bias correction (removes the boost)
#     b2-0.99     table beta2 0.99 (first-touch boost ~10x)
#     b2-0.9      table beta2 0.9 (~3.2x)
#     lr-0.005    table LR x0.5 (dense embedding LR unchanged)
#     lr-0.02     table LR x2
#  C2 tables trained during token superposition (today they are off for 57% of the raw tokens)
#     tst-on        rows mean-pooled over each group, same FLOPs per position
#     tst-on-ramp   table share ramped 0 -> 8/9 over the first half of the tst phase
#     tst-on-40     tst phase 40% (028 found 40% worse with the tables off; should recover if that was the cause)
#     tst-on-8m     8M rows: if saturation is an occurrences-per-row limit, the gap to 4M should widen
# References (same machine, same data): runs/033/repro-4m (3.5344), runs/036/recipe-4m@s1,@s2; runs/033/rows-8m.
# Screen at seed 0; cells <= -0.006 vs 3.5344 get seeds 1-2. Loss-per-FLOP only. Analysis: harness/analyze_041.py
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/041
mkdir -p $OUT
DATA_DIR=${DATA_DIR:-data/finewebedu-bpe8k-big}
C="--d 384 --layers 6 --seq 256 --batch 16 --eval-every 1000 --vocab 8192 --data-dir $DATA_DIR --steps 12200 --out $OUT"
S="--muon --muon-lr 0.01 --value-res --pko --x0-shortcut --normuon --ve 2 --oe-opt rowrms"
# wait while the machine already runs MAXJOBS trainings (it is shared with other experiments)
MAXJOBS=${MAXJOBS:-4}
gate() { while [ "$(pgrep -f 'harness/train2.py' | wc -l)" -ge "$MAXJOBS" ]; do sleep 60; done; }
run() { _rn=$1; shift; [ -f "$OUT/$_rn.jsonl" ] && grep -q summary "$OUT/$_rn.jsonl" && return 0; gate
        $PY harness/train2.py --name "$_rn" $C $S "$@"; }
loss() { grep -h summary "$OUT/$1.jsonl" | sed 's/.*"final_val_loss": \([0-9.]*\).*/\1/'; }
T="--tst 4,0.25 --oe 4194304,3,4"
run bc-row      $T --oe-bc row
run tst-on      $T --oe-in-tst
run b2-0.99     $T --oe-beta2 0.99
run b2-0.9      $T --oe-beta2 0.9
run lr-0.005    $T --oe-lr 0.005
run lr-0.02     $T --oe-lr 0.02
run tst-on-ramp $T --oe-in-tst --oe-mix-ramp 0.5
run tst-on-40   --tst 4,0.4 --oe 4194304,3,4 --oe-in-tst
run tst-on-8m   --tst 4,0.25 --oe 8388608,3,4 --oe-in-tst
for c in bc-row tst-on b2-0.99 b2-0.9 lr-0.005 lr-0.02 tst-on-ramp tst-on-40; do
  if awk -v l="$(loss $c)" 'BEGIN{exit !(l < 3.5344 - 0.006)}'; then
    args=$(grep -h '"type": "config"' "$OUT/$c.jsonl" | $PY -c '
import json, sys; c = json.loads(sys.stdin.read())
a = ["--tst", c["tst"], "--oe", c["oe"]]
if c.get("oe_bc", "global") != "global": a += ["--oe-bc", c["oe_bc"]]
if c.get("oe_beta2", 0.95) != 0.95: a += ["--oe-beta2", str(c["oe_beta2"])]
if c.get("oe_lr"): a += ["--oe-lr", str(c["oe_lr"])]
if c.get("oe_in_tst"): a += ["--oe-in-tst"]
if c.get("oe_mix_ramp"): a += ["--oe-mix-ramp", str(c["oe_mix_ramp"])]
print(" ".join(a))')
    for s in 1 2; do run "$c@s$s" $args --seed $s; done
  fi
done
echo "041 done"
