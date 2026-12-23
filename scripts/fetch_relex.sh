#!/bin/sh
# Download RELEX's released GRPO trajectory for Qwen2.5-Math-1.5B (steps 1-100, then every 50) to the SSD.
# Each checkpoint is ~3.55 GB. Resumable: files already present are skipped by `hf download`.
DST=${DST:-/Volumes/KINGSTON/caches/relex-1.5b}
export HF_HOME=${HF_HOME:-/Volumes/KINGSTON/caches/hf}
REPO=relex-rlvr/RLVR-Qwen2.5-Math-1.5B
HF=.venv/bin/hf
$HF download $REPO --revision step_1 --local-dir "$DST/meta" --exclude model.safetensors >/dev/null
STEPS="$(seq 1 100) 150 200 250 300 350 400 450 500"
echo $STEPS | tr ' ' '\n' | xargs -P 4 -I{} sh -c "$HF download $REPO model.safetensors --revision step_{} --local-dir $DST/step_{} >/dev/null 2>&1 && echo done {}"
