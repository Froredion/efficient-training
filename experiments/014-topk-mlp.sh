#!/bin/sh
# Experiment 014: does a top-k cap on MLP activations reach the tuned baseline's loss with less compute?
# Norm (Q-Sparse, arXiv 2407.10969): high activation sparsity costs loss, most at small sizes; ~40% sparsity
# is neutral. Counter-hypothesis: at d=384, forcing few active units per token (less superposition
# interference) lowers loss per token. top-k skips no matmul FLOPs here, so any gain is pure loss per token.
# Novelty check: notes/novelty/topk-activations.md. Bars (vs tuned AdamW 3.815): drop < 1.05x,
# pass >= 1.10x (<= ~3.793), strong >= 1.20x, > 1.30x = look for a bug. Must keep >= 1.05x on top of Muon.
#   A. tuned baseline rerun with the new mlp_active log (ReLU^2's natural sparsity; also a repro check)
#   B. kept fraction 5% / 10% / 25%, hard mask, at the tuned LR
#   C. best fraction: LR 3.75e-4 and 1.5e-3; then STE and 25%-anneal variants at the best LR
#   D. two more seeds of the best AdamW config
#   E. on Muon: best top-k config at muon-lr 0.005 and 0.01, then seeds; Muon's own seeds go to runs/013
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/014
C="--d 384 --layers 6 --seq 256 --batch 16 --eval-every 1000 --vocab 8192 --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k --steps 12200"
run() { o=$1; n=$2; shift 2; [ -f "$o/$n.jsonl" ] && grep -q summary "$o/$n.jsonl" || $PY harness/train2.py --name "$n" --out "$o" $C "$@"; }
best() {  # best() PATTERN -> name (without .jsonl) of the lowest final loss among $OUT/PATTERN.jsonl
  $PY - "$OUT" "$1" <<'EOF'
import json, glob, sys
d, pat = sys.argv[1:]
loss = {}
for p in glob.glob(f"{d}/{pat}.jsonl"):
    for l in open(p):
        r = json.loads(l)
        if r["type"] == "summary":
            loss[p.split("/")[-1][:-6]] = r["final_val_loss"]
print(min(loss, key=loss.get))
EOF
}
flags() {  # flags NAME -> train2 flags encoded in a run name like k0.1_lr7.5e-4[_ste|_anneal][@sN]
  n=${1%@*}; k=${n#k}; f="--topk ${k%%_*}"
  case $n in *_mlr*) m=${n#*_mlr}; f="$f --muon --muon-lr ${m%%_*}";; *_lr*) l=${n#*_lr}; f="$f --lr ${l%%_*}";; esac
  case $n in *_ste*) f="$f --topk-ste";; esac
  case $n in *_anneal*) f="$f --topk-anneal 0.25";; esac
  echo "$f"
}

run $OUT base_lr7.5e-4 --lr 7.5e-4                                        # A
for k in 0.05 0.1 0.25; do run $OUT k${k}_lr7.5e-4 $(flags k${k}_lr7.5e-4); done   # B
K=$(best 'k*_lr7.5e-4'); K=${K%%_*}
for lr in 3.75e-4 1.5e-3; do run $OUT ${K}_lr$lr $(flags ${K}_lr$lr); done  # C
L=$(best "${K}_lr*"); L=${L#*_lr}; L=${L%%_*}
for v in ste anneal; do run $OUT ${K}_lr${L}_$v $(flags ${K}_lr${L}_$v); done
B=$(best "${K}_lr${L}*")
echo "best AdamW top-k: $B" | tee $OUT/BEST.txt
for s in 1 2; do run $OUT "$B@s$s" $(flags $B) --seed $s; done              # D
V=${B#${K}_lr$L}                                                            # "", _ste or _anneal
for m in 0.005 0.01; do run $OUT ${K}_mlr$m$V $(flags ${K}_mlr$m$V); done    # E
M=$(best "${K}_mlr*")
echo "best Muon top-k: $M" | tee -a $OUT/BEST.txt
for s in 1 2; do
  run runs/013 "mlr0.005-muon@s$s" --seed $s --muon --muon-lr 0.005
  run $OUT "$M@s$s" $(flags $M) --seed $s
done
echo "014 done"
