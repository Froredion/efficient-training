#!/bin/sh
# Experiment 008: which levers carry the all-six interaction (007: 2.12x vs 1.47x expected)?
# Leave-one-out from the all-six stack, plus a 100M-token baseline so speedups up to ~2x
# are interpolated rather than extrapolated. Same setup as 007.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/007   # same folder: compare2 uses 007's baselines and single-lever runs
C="--d 384 --layers 6 --seq 256 --batch 16 --eval-every 1000 --out $OUT --vocab 8192 --data-dir /Volumes/KINGSTON/caches/finewebedu-bpe8k"
S=12200
$PY harness/train2.py --name base-100M $C --steps 24400
$PY harness/train2.py --name "loo-muon"    $C --steps $S --tst 4,0.25 --grow 0.25 --seqwarm 0.25 --ngram --merge 0.999
$PY harness/train2.py --name "loo-tst"     $C --steps $S --muon --grow 0.25 --seqwarm 0.25 --ngram --merge 0.999
$PY harness/train2.py --name "loo-grow"    $C --steps $S --muon --tst 4,0.25 --seqwarm 0.25 --ngram --merge 0.999
$PY harness/train2.py --name "loo-seqwarm" $C --steps $S --muon --tst 4,0.25 --grow 0.25 --ngram --merge 0.999
$PY harness/train2.py --name "loo-ngram"   $C --steps $S --muon --tst 4,0.25 --grow 0.25 --seqwarm 0.25 --merge 0.999
$PY harness/train2.py --name "loo-merge"   $C --steps $S --muon --tst 4,0.25 --grow 0.25 --seqwarm 0.25 --ngram
$PY harness/compare2.py $OUT --base base | tee $OUT/RESULTS.txt
