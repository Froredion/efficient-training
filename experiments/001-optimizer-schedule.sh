#!/bin/sh
# Experiment 001: does Muon and/or a WSD schedule reach the target loss sooner than AdamW+cosine?
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/001
$PY harness/train.py --name baseline   --out $OUT
$PY harness/train.py --name adamw-wsd  --out $OUT --schedule wsd
$PY harness/train.py --name muon       --out $OUT --optimizer muon
$PY harness/train.py --name muon-wsd   --out $OUT --optimizer muon --schedule wsd
$PY harness/compare.py $OUT/*.jsonl | tee $OUT/RESULTS.txt
