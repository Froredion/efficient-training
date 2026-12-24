#!/bin/sh
# Experiment 011: how much RL compute does RELEX actually save?
# RELEX (weizhepei/RELEX) fits a rank-1 + linear model to the first T_cut RL checkpoints and
# extrapolates the weights to a later step. The paper compares the prediction with the real run's
# final checkpoint; we instead ask: how many real RL steps does it take to match the prediction,
# divided by T_cut (the steps actually paid for)? And does it beat simply stopping at T_cut?
#
# Uses the released RLVR trajectory of Qwen2.5-Math-1.5B (steps 1-100, then every 50 to 500),
# RELEX's own code (scratch copy, one change: chunk/matrix memory caps for a 16 GB Mac), and the
# RELEX MATH protocol on MLX (harness/rl/eval_math_mlx.py).
#
#   phase svd : predicted checkpoints for T_cut in {10,20,30,50,75,100} x target {100,200,300,500}  (CPU)
#   phase eval: MATH on the real curve and every prediction                                        (GPU)
set -e
cd "$(dirname "$0")/.."
PY=/Volumes/KINGSTON/caches/venvs/relex/bin/python
export HF_HOME=/Volumes/KINGSTON/caches/hf
BASE=$(ls -d $HF_HOME/hub/models--Qwen--Qwen2.5-Math-1.5B/snapshots/*/ | head -1)
CODE=/Volumes/KINGSTON/scratch/relex-code/scripts
DELTAS=/Volumes/KINGSTON/caches/relex-deltas
PRED=/Volumes/KINGSTON/caches/relex-pred
CK=/Volumes/KINGSTON/caches/relex-1.5b
OUT=runs/011
N=${N:-500}
mkdir -p $OUT

if [ "${1:-all}" != eval ]; then
  for T in 75 10 20 30 50 100; do   # 75 first: it is the paper's setting, checked against the released prediction
    [ -f "$PRED/c$T/step500/model.safetensors" ] && continue
    $PY -I $CODE/svd_extrapolation.py --base_model "$BASE" --delta_dir $DELTAS \
      --output_dir $PRED/c$T --svd_cache_dir $PRED/svd_cache/c$T \
      --history_steps $T --rank 1 --fit_method linear --mode extrapolate \
      --target_steps 100,200,300,500 --num_workers 1
  done
fi
[ "${1:-all}" = svd ] && exit 0

ev() {  # ev NAME CKPT_DIR
  $PY harness/rl/eval_math_mlx.py --ckpt "$2" --n $N --batch ${BATCH:-32} --out $OUT/$1.jsonl | tail -1
}
ev step_0 "$BASE"
for s in 100 500 10 30 50 75 200 300 20 5 150 250 400 40 60 350 450; do ev step_$s $CK/step_$s; done
for T in 75 10 20 30 50 100; do for t in 500 300 200 100; do ev relex-c$T-step$t $PRED/c$T/step$t; done; done
echo "011 done"
