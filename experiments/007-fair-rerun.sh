#!/bin/sh
# Experiment 007: the 005/006 study at a fair model shape.
# An 8k BPE vocab with d=384 x 6 layers puts the output head at 23% of matmul FLOPs (it was 80% in 005),
# so levers that save block compute (growth, token superposition, seq warmup) get a fair test.
# Baseline and all-six are run with 3 seeds to measure seed noise.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/007
C="--d 384 --layers 6 --seq 256 --batch 16 --eval-every 1000 --out $OUT --vocab 8192 --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k"
S=12200   # 4096 positions/step -> 50M tokens
ALL="--muon --tst 4,0.25 --grow 0.25 --seqwarm 0.25 --ngram --merge 0.999"
$PY harness/train2.py --name base-12M $C --steps 3050
$PY harness/train2.py --name base-25M $C --steps 6100
for s in 0 1 2; do $PY harness/train2.py --name "base-50M@s$s" $C --steps $S --seed $s; done
for s in 0 1 2; do $PY harness/train2.py --name "muon+tst+grow+seqwarm+ngram+merge@s$s" $C --steps $S --seed $s $ALL; done
$PY harness/train2.py --name muon    $C --steps $S --muon
$PY harness/train2.py --name tst     $C --steps $S --tst 4,0.25
$PY harness/train2.py --name grow    $C --steps $S --grow 0.25
$PY harness/train2.py --name seqwarm $C --steps $S --seqwarm 0.25
$PY harness/train2.py --name ngram   $C --steps $S --ngram
$PY harness/train2.py --name merge   $C --steps $S --merge 0.999
$PY harness/train2.py --name muon+ngram $C --steps $S --muon --ngram
$PY harness/compare2.py $OUT --base base | tee $OUT/RESULTS.txt
