#!/bin/sh
# Experiment 025: does the 024 recipe hold with size?
# Recipe: four-lever stack (Muon+tst + value residual + PKO + x0 + NorMuon) + value embeddings x2 +
# oe tables with --oe-opt rowrms. 024 (d=384, 4M rows): 3.5405 +- 0.0032, 3.27x vs tuned AdamW.
#   d=256 with 4M rows (~4.3 GB), d=576 with 2M rows (~4.8 GB; 4M would need ~9.7 GB), 3 seeds each,
#   each size on its tuned muon-lr (015). Compared with 020's four-lever stack at the same size.
# Analysis: harness/analyze_025.py
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/025
mkdir -p $OUT
DATA="--layers 6 --seq 256 --batch 16 --eval-every 1000 --vocab 8192 --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k --out $OUT"
L="--tst 4,0.25 --muon --value-res --pko --x0-shortcut --normuon --ve 2 --oe-opt rowrms"
run() { _rn=$1; shift; [ -f "$OUT/$_rn.jsonl" ] && grep -q summary "$OUT/$_rn.jsonl" || $PY harness/train2.py --name "$_rn" $DATA $L "$@"; }
for spec in 256:5422:0.005:4194304 576:27450:0.01:2097152; do
  D=${spec%%:*}; R=${spec#*:}; St=${R%%:*}; R=${R#*:}; M=${R%%:*}; ROWS=${R#*:}
  for s in 0 1 2; do
    sfx=""; [ $s -gt 0 ] && sfx="@s$s"
    run "d$D-best$sfx" --d $D --steps $St --muon-lr $M --oe $ROWS,3,4 --seed $s
  done
  $PY harness/analyze_025.py || true
done
echo "025 done"
