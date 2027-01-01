#!/bin/sh
# Experiment 038 (MacBook Pro): CPLM copy-paste head on the 024 recipe (d=384, 4M rows, 8-shard set).
# arXiv 2610.19247; speedrun PRs #379/#416: 1.14x on a stack that already had n-gram tables, VEs and key offset.
# --copy MODE: a d_cp=128 pointer on the final hidden state (RMS-normed q/k, learnable query gain, learned sink),
# mixed into p_LM by the softmax mass of an extra <copy> logit; off during the tst phase.
#   copy-next   pointer copies the token after the matched position (induction style)
#   copy-self   pointer copies the token at the matched position
# References (same machine, same data): runs/033/repro-4m (3.5344) and runs/036/recipe-4m@s1,@s2.
# Cells <= -0.006 vs the reference mean get seeds 1-2. Loss-per-FLOP only. Analysis: harness/analyze_038.py
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/038
mkdir -p $OUT
DATA_DIR=${DATA_DIR:-data/finewebedu-bpe8k-big}
C="--d 384 --layers 6 --seq 256 --batch 16 --eval-every 1000 --vocab 8192 --data-dir $DATA_DIR --steps 12200 --out $OUT"
S="--tst 4,0.25 --muon --muon-lr 0.01 --value-res --pko --x0-shortcut --normuon --ve 2 --oe-opt rowrms --oe 4194304,3,4"
run() { _rn=$1; shift; [ -f "$OUT/$_rn.jsonl" ] && grep -q summary "$OUT/$_rn.jsonl" || $PY harness/train2.py --name "$_rn" $C $S "$@"; }
loss() { grep -h summary "$OUT/$1.jsonl" | sed 's/.*"final_val_loss": \([0-9.]*\).*/\1/'; }
run copy-next --copy next
run copy-self --copy self
for m in next self; do
  if awk -v l="$(loss copy-$m)" 'BEGIN{exit !(l < 3.5344 - 0.006)}'; then
    for s in 1 2; do run "copy-$m@s$s" --copy $m --seed $s; done
  fi
done
echo "038 done"
