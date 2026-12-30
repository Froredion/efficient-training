#!/bin/sh
# Experiment 020: what carries 019's all-four gain, and does it hold with size?
# 019 (d=384): Muon+tst+oe + value residual + PKO + x0 shortcut + NorMuon = 3.5875 +- 0.0058 (3 seeds),
# 1.33x on the Muon+tst+oe stack, more than the ~1.23x product of the single-lever cells.
#   A. leave-one-out at d=384: all four minus each one (1 seed each; all-four sd is 0.006)
#   B. all four at d=256 and d=576, 3 seeds each, on each size's tuned stack (015 muon-lr; 018 oe stack)
# Analysis: harness/analyze_020.py
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/020
mkdir -p $OUT
DATA="--layers 6 --seq 256 --batch 16 --eval-every 1000 --vocab 8192 --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k --out $OUT"
run() { _rn=$1; shift; [ -f "$OUT/$_rn.jsonl" ] && grep -q summary "$OUT/$_rn.jsonl" || $PY harness/train2.py --name "$_rn" $DATA "$@"; }
S384="--d 384 --steps 12200 --muon --muon-lr 0.01 --tst 4,0.25 --oe 262144,3,4"
run loo-no-vres    $S384 --pko --x0-shortcut --normuon
run loo-no-pko     $S384 --value-res --x0-shortcut --normuon
run loo-no-x0      $S384 --value-res --pko --normuon
run loo-no-normuon $S384 --value-res --pko --x0-shortcut
$PY harness/analyze_020.py || true
for spec in 256:5422:0.005 576:27450:0.01; do
  D=${spec%%:*}; R=${spec#*:}; St=${R%%:*}; M=${R#*:}
  for s in 0 1 2; do
    sfx=""; [ $s -gt 0 ] && sfx="@s$s"
    run "d$D-all4$sfx" --d $D --steps $St --muon --muon-lr $M --tst 4,0.25 --oe 262144,3,4 \
      --value-res --pko --x0-shortcut --normuon --seed $s
  done
  $PY harness/analyze_020.py || true
done
echo "020 done"
