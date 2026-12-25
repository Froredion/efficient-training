#!/bin/sh
# Experiment 013: settle the two open results.
#  (a) Muon x tst: +9% over the product at single seeds (gap 0.019, seed sd 0.003-0.009).
#      Two more seeds of each part at its tuned LR (AdamW baseline already has 3 at 7.5e-4).
#  (b) RELEX: CIs too wide at 250 test problems. Rescore the real curve and the val-chosen RELEX
#      predictions on 2000 MATH problems (a superset of the first 500, so those are reused).
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/013
C="--d 384 --layers 6 --seq 256 --batch 16 --eval-every 1000 --out $OUT --vocab 8192 --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k --steps 12200"
run() { [ -f "$OUT/$1.jsonl" ] && grep -q summary "$OUT/$1.jsonl" || $PY harness/train2.py --name "$@"; }
for s in 1 2; do
  run "mlr0.005-muon@s$s"     $C --seed $s --muon --muon-lr 0.005
  run "mlr0.01-muon+tst@s$s"  $C --seed $s --muon --muon-lr 0.01 --tst 4,0.25
  run "lr7.5e-4-tst@s$s"      $C --seed $s --lr 7.5e-4 --tst 4,0.25
done
RPY=/Volumes/KINGSTON/caches/venvs/relex/bin/python
export HF_HOME=/Volumes/KINGSTON/caches/hf
BASE=$(ls -d $HF_HOME/hub/models--Qwen--Qwen2.5-Math-1.5B/snapshots/*/ | head -1)
CK=/Volumes/KINGSTON/caches/relex-1.5b; PRED=/Volumes/KINGSTON/caches/relex-pred
ev() { $RPY harness/rl/eval_math_mlx.py --ckpt "$2" --n 2000 --batch 32 --out runs/011/$1.jsonl | tail -1; }
ev step_0 "$BASE"
for s in 10 50 100 200 300 500 20 30 75; do ev step_$s $CK/step_$s; done
for m in c10-step200 c50-step300 c30-step200 c20-step200 c75-step200 c100-step500; do ev relex-$m $PRED/${m%-*}/${m#*-}; done
echo "013 done"
