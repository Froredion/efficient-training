#!/bin/sh
# Experiment 006: first look at compounding on the Mac, same setup as 005 (50M tokens, one seed, untuned).
# Names joined by "+" let compare2.py compute the interaction against 005's single-lever runs.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/005
C="--d 256 --layers 4 --seq 256 --batch 16 --eval-every 500 --out $OUT --steps 12200"
$PY harness/train2.py --name "muon+tst+grow+seqwarm+ngram+merge" $C --muon --tst 4,0.25 --grow 0.25 --seqwarm 0.25 --ngram --merge 0.999
$PY harness/train2.py --name "muon+ngram" $C --muon --ngram
$PY harness/train2.py --name "tst+grow"   $C --tst 4,0.25 --grow 0.25
$PY harness/compare2.py $OUT --base base | tee $OUT/RESULTS.txt
