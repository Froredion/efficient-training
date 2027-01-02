# efficient-training

Research into making neural-network training much more efficient: reaching the same model quality with far less compute.

**Status: small-scale study, December 2026.** Everything here ran on one 16 GB Apple Silicon laptop, on GPTs of 4.7M–24M non-embedding parameters trained on FineWeb-Edu. Main results use 3 seeds, a baseline tuned at every size, and compute measured at equal validation loss. Whether they hold at 100M+ parameters is the open question.

## Findings in brief

1. **A stack of published and new levers reaches the loss of the best tuned AdamW baseline with 4.2–4.8x fewer FLOPs**, at all three model sizes tested (d=256/384/576, 4.7M–24M non-embedding params, 3 seeds each, [details](#1-stacking-levers)). The baseline is AdamW with its LR swept at every size and a full decay at every budget; "best" means the fewest FLOPs any of the three AdamW sizes needs for that loss, measured out to 800M tokens. Wall-clock on this laptop: 3.1x (d=384).
2. **The speedup does not shrink with size and grows slightly with training length**: d=384 4.2x at 50M tokens, 4.4x at 100M (1 seed). Earlier readings of "flat" and "~5x" each came from a flawed baseline comparison (a repeated data set, and an AdamW curve interpolated across a wide gap); see method rules 3–4 and the log.
3. **Most of the gain comes from cheap memory, not compute.** Hashed n-gram input tables (over-encoding) and value embeddings cost no FLOPs, and their gain keeps growing with table size up to the 4M rows (1.6B values) that fit in this laptop's memory. A row-wise RMSprop for the tables beats lazy Adam and needs a third of the memory. The tables dwarf the model: 1.6B values vs 14M dense parameters, 97x the stored values of the AdamW model at equal loss and 6.9 GB of training state. Charging their memory traffic at an H100's FLOPs-per-byte ratio cuts the 4.07x to **3.37x** ([`harness/scoreboard.py`](harness/scoreboard.py)).
4. **Tuning the baseline changes the story.** An early pilot found the levers combining "21% better than multiplicatively"; with every cell's LR tuned that effect vanished: the default LR was too high for AdamW, and Muon tolerates high LRs better. Speedups here are all against the tuned baseline.
5. **Compressing the backward pass doesn't work at this scale** (capped at ~1.2x; the backpropagated error signal is not low rank, [details](#2-where-is-the-waste-in-the-backward-pass)).

## 1. Stacking levers

**Setup.** A modern small GPT (RoPE, RMSNorm, QK-norm, ReLU², 6 layers, untied head) on FineWeb-Edu re-tokenized to an 8k byte-level BPE (so the output head doesn't dominate a small model's FLOPs). Sequence 256, batch 16, 50M tokens (~4.7 tokens/param) unless stated. Every lever is a flag in [`harness/train2.py`](harness/train2.py), with tests in [`harness/test_levers.py`](harness/test_levers.py). **Speedup** = FLOPs the tuned AdamW curve needs to reach a run's mean final validation loss, divided by the run's FLOPs. Lookup tables are not counted as FLOPs; their projections are. **Wall-clock** speedups use the same curve timed with the laptop otherwise idle.

**The stack at d=384, built up in order** (each row adds to the one above; 3 seeds per row; [`notes/log.md`](notes/log.md) 009–029):

| Added | What it is | Loss | FLOPs speedup | Wall-clock |
|---|---|---|---|---|
| — | tuned AdamW, 50M tokens | 3.815 | 1.00x | 1.00x |
| Muon | orthogonalized-momentum optimizer for hidden matrices | 3.739 | 1.39x | |
| token superposition | first 25% of steps on 4-token groups (mean input, multi-hot target) | 3.726 | 1.47x | 1.37x |
| over-encoding | hashed 2- and 3-gram input embeddings, 262k rows ([arXiv 2501.16975](https://arxiv.org/abs/2501.16975)) | 3.652 | 2.04x | 1.82x |
| value residual, x₀ shortcut, NorMuon, partial RoPE + key offset | speedrun-style residual routing and optimizer tweaks | 3.588 | 3.03x | 2.54x |
| value embeddings + 1M rows | token-indexed tables added to attention values | 3.562 | 3.54x | 2.73x |
| **4M rows, row-wise RMSprop tables** | one second-moment scalar per row, no momentum | **3.541** | **4.04x** | **3.13x** |

This build-up ran on the original 2-shard data set against that set's AdamW curve, so every row shares one basis. Repeated data costs the tables a little (finding 3): on the 8-shard set the final row is 4.2x against the best AdamW of any size.

**Against size and training length** (3 seeds; the tuned AdamW baseline is re-swept at every size):

| Size | Table rows | Four-lever stack | Full stack |
|---|---|---|---|
| d=256, 4.7M | 4M | 2.74x | 4.8x |
| d=384, 10.6M | 4M | 3.03x | 4.2x |
| d=384, 100M tokens (1 seed) | 4M | | 4.4x |
| d=576, 23.9M | 4M (MacBook Pro, 64 GB) | | ≥4.5x |

All on the 8-shard data set; d=256 against AdamW measured to 176M tokens, d=576 against AdamW measured to 450M tokens (the recipe is slightly past that point). The d=576 run used a second machine (M5 Max, 64 GB) because 4M rows don't fit in 16 GB at that width; a same-data check on both machines agreed to 0.001 nats.

**What did not help** on top of the stack (each within noise or worse, 1–3 seeds): U-net skips, tail weight averaging, Engram-style re-injection of the n-gram memory, Muon weight decay and cautious decay, QK gain, logit softcap, Muon momentum warmup, top-k MLP activation caps, re-tuning the Muon LR or the superposition phase length. Removing token superposition costs 0.037 nats (it is worth ~1.18x inside the stack).

**Read these with care:**
- **Tiny models, short runs.** Muon's gain shrinks with size (1.57x → 1.35x from d=256 to d=576), as published work also finds; the table gain makes up for it at these sizes.
- **Parameters.** The FLOPs metric counts lookups as free. The best stack holds 1.6B table values; at scale that is memory and bandwidth, not FLOPs. [`harness/scoreboard.py`](harness/scoreboard.py) reports stored values, training memory and a bandwidth-charged speedup next to every FLOPs speedup: table traffic is ~81 KB per position at d=384, which costs 17% of the speedup at 295 FLOPs/byte (4.07x → 3.37x; 16M rows: 4.55x → 3.76x).
- **Wall-clock is MPS-specific.** The stack spends ~1.3x AdamW's seconds per token here (Muon's Newton–Schulz, embedding gradients); a GPU will differ.

## 2. Where is the waste in the backward pass?

The backward pass is 79% of step time on this machine and about 2/3 of FLOPs in theory. Two probes trained a small character-level GPT (4.8M params, 3 seeds), checkpointed it along the way, and scored each approximation by **noise inflation**: how much it adds to the minibatch-gradient noise SGD already tolerates. 1.00 means free.

- **Token-subsampled weight gradients** ([`probe_backward.py`](harness/probe_backward.py), [`runs/002`](runs/002/RESULTS.txt)):
  - The learning signal concentrates over training: half of Σ‖g_t‖·‖x_t‖ sits in ~45% of tokens at step 0 and ~25% by step 500.
  - Late in training, computing dW from the top 50% of tokens costs only 1.10–1.22x inflation.
  - dW is only a third of the step, so this caps the gain at ≈1.2x end to end.
- **Low-rank backward** ([`lowrank.py`](harness/lowrank.py), [`probe_lowrank.py`](harness/probe_lowrank.py), [`runs/003`](runs/003/RESULTS.txt)): every linear layer's backward was run through a rank-r projection of its error signal, so errors compound through attention, GELU and LayerNorm.
  - The error signal's rank grows with training. On the residual stream, the rank holding 90% of the energy goes from 29 to 94 of 256. Inside the MLP (before GELU) it goes from 68 to 416 of 1024.
  - The GELU derivative multiplies rank about 5x.
  - Even an exact-SVD oracle at rank 64 gives a gradient error larger than the gradient itself (relative error 1.13).
  - A bigger batch makes it worse, because there is less noise to hide in.

Prior art for both ideas: [`notes/backward-prior-art.md`](notes/backward-prior-art.md).

## 3. Map of efficiency directions

[`notes/directions/`](notes/directions/README.md) holds six literature surveys with a link for every claim: algorithmic progress, optimization, architecture, data, alternatives to backprop, and the hardware-utilization gap. Each gives a realistic ceiling against a tuned modern baseline:

| Family | Realistic ceiling at small scale |
|---|---|
| Kernels / utilization | 1.4–1.7x |
| Precision below standard FP4 | 0–15% |
| Backward-pass approximation (measured here) | ~1.2x |
| Token-routed compute | 1.3–1.5x |
| Optimizer | 1.5–2x |
| Architecture | 1.5–3x (MoE; grows with scale) |
| Data beyond FineWeb-Edu/DCLM | 1.3–3x |
| Replacing backprop | <1x |

Before any experiment was built, each candidate idea got a novelty check against the literature: [`notes/novelty/`](notes/novelty/).

## Reproduce

```sh
uv venv .venv && uv pip install --python .venv/bin/python torch numpy tiktoken
sh scripts/fetch_data.sh 4                     # FineWeb-Edu, GPT-2 tokens: val + 4×100M train
.venv/bin/python scripts/retokenize.py --src data/finewebedu10B-gpt2 \
    --dst /path/to/finewebedu-bpe8k --vocab 8192 --train-shards 2
.venv/bin/python harness/test_levers.py        # lever correctness tests (CPU, seconds)
./experiments/024-rowrms-tables.sh             # the best stack at d=384 (~30 min per run)
.venv/bin/python harness/analyze_024.py
```

Each `experiments/NNN-*.sh` has a matching `harness/analyze_NNN.py`. Scripts point at `/Volumes/KINGSTON/caches/finewebedu-bpe8k`; change `--data-dir`.

The backward-pass probes use character-level TinyShakespeare:

```sh
mkdir -p data/raw && curl -L https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o data/raw/tinyshakespeare.txt
.venv/bin/python harness/probe_backward.py --out runs/002 && .venv/bin/python harness/summarize_probe.py runs/002/*.jsonl
.venv/bin/python harness/probe_lowrank.py  --out runs/003 && .venv/bin/python harness/summarize_lowrank.py runs/003/*.jsonl
```

## Repo layout

| Path | What it is |
|---|---|
| `harness/train2.py` | Main harness: small modern GPT on FineWeb-Edu, every lever a flag, FLOPs counted per phase |
| `harness/test_levers.py` | Correctness tests for each lever |
| `harness/compare2.py` | Compute-at-equal-loss interpolation |
| `harness/analyze_NNN.py` | Analysis for experiment NNN |
| `harness/fact_ceiling.py` | 013: how much of the loss drop is fact-like |
| `harness/rl/` | RL early-extrapolation (RELEX) reproduction and scoring |
| `harness/probe_*.py`, `harness/lowrank.py` | Backward-pass waste probes |
| `experiments/NNN-*.sh` | One script per experiment |
| `notes/log.md` | Lab notebook: what each experiment found and what it means |
| `notes/frontier/stacking-inventory.md` | Ranked inventory of levers to stack, with published evidence |
| `notes/directions/`, `notes/novelty/` | Literature surveys and novelty checks |
| `runs/*/RESULTS.txt` | Result tables (raw logs are not committed) |

## Method rules

1. **Report compute-to-target, not final loss alone.** Speedup = baseline compute at equal loss / method compute, with a baseline fully decayed at each budget.
2. **Tune the baseline too,** at every size. A new method against an untuned baseline is the most common fake win in this field; it happened here (finding 4).
3. **Measure the baseline curve close to the method's loss, on both sides.** Extrapolating it underestimated a speedup by ~25% here (3.29x vs 4.04x); interpolating across a wide gap overstated one by ~15% (4.98x vs 4.37x).
4. **At long horizons, compare against the best baseline size, not one size.** A fixed-size baseline trained far past its compute-optimal length makes any method look better the longer it trains (here 4.9x vs a true ~4.1x).
5. **Same eval batches for every run**, so loss differences aren't sampling noise.
6. **Seeds before claims.** A gain under ~5% isn't believed until it holds across 3 seeds.
7. **Check novelty before building.** Search the literature first.

## Next

- Longer training: score the recipe at 200M tokens against larger AdamW models (d=576 at 450M tokens, d=768).
- A GPU stage at 50M–300M parameters: does the stack's speedup hold, and does the table gain keep growing with rows (16M+) and size?
