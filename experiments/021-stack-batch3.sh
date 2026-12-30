#!/bin/sh
# Experiment 021: stacking batch 3 on the four-lever stack (019: Muon 0.01 + tst + oe 262144,3,4 +
# value residual + PKO + x0 shortcut + NorMuon = 3.5875 +- 0.0058 over 3 seeds, 2.65x at d=384).
#   ve2      two value-embedding tables, U-net patterned (layers 0,5 and 1,4); speedrun #14/#15
#   unet     gated U-net skips between mirrored blocks, zero init; speedrun #11
#   tail5, tail10  final model = uniform weight average over the last 5% / 10% of steps (inside the decay);
#            averages parameters only, so the over-encoding tables (buffers) stay at their final values
#   mlr0.005, mlr0.02  Muon LR retune: the stack has changed a lot since 0.01 was picked (009)
# One seed each; cells >= 0.011 nats better than the stack get seeds 1 and 2.
# Analysis: harness/analyze_021.py
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/021
mkdir -p $OUT
C="--d 384 --layers 6 --seq 256 --batch 16 --eval-every 1000 --vocab 8192 --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k --steps 12200 --out $OUT"
S="--tst 4,0.25 --oe 262144,3,4 --muon --value-res --pko --x0-shortcut --normuon"
run() { _rn=$1; shift; [ -f "$OUT/$_rn.jsonl" ] && grep -q summary "$OUT/$_rn.jsonl" || $PY harness/train2.py --name "$_rn" $C $S "$@"; }
loss() { grep -h summary "$OUT/$1.jsonl" | sed 's/.*"final_val_loss": \([0-9.]*\).*/\1/'; }
CELLS="ve2:--muon-lr_0.01_--ve_2 unet:--muon-lr_0.01_--unet tail5:--muon-lr_0.01_--tail-avg_0.05 tail10:--muon-lr_0.01_--tail-avg_0.1 mlr0.005:--muon-lr_0.005 mlr0.02:--muon-lr_0.02"
for c in $CELLS; do run ${c%%:*} $(echo ${c#*:} | tr _ ' '); done
for c in $CELLS; do
  nm=${c%%:*}
  if awk -v l="$(loss $nm)" 'BEGIN{exit !(l < 3.5875 - 0.011)}'; then
    for s in 1 2; do run "$nm@s$s" $(echo ${c#*:} | tr _ ' ') --seed $s; done
  fi
done
$PY harness/analyze_021.py
echo "021 done"
