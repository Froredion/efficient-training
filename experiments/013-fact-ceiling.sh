#!/bin/sh
# Experiment 013: what share of the pretraining loss drop is fact-like, rare content (f)?
# Three single-epoch models at 20 tokens/param on a fixed sequential 8k-BPE stream, so held-out
# 4-gram exposure counts are exact. Sets the ceiling of any "learn more per exposure" method
# (notes/frontier/fact-learning-ceiling.md, section 6). Checkpoints go to the external SSD.
set -e
cd "$(dirname "$0")/.."
P=".venv/bin/python harness/fact_ceiling.py"
$P train --name s2.7M --d 192
$P train --name m4.7M --d 256
$P train --name l10.6M --d 384
$P score
$P count
$P analyze
