# efficient-training

Research into making neural-network training much more efficient: reaching the same model quality with far less compute.

**Status: pilot study, December 2026.** Everything here ran on one 16 GB Apple Silicon laptop. Results are small-scale, mostly single-seed, and labelled as such. A GPU stage with larger models and seed replication is planned.

## Findings in brief

1. **Do training-efficiency gains compound? First evidence says yes, possibly better than multiplicatively.** Six pretraining levers were tested alone and combined on a small GPT (FineWeb-Edu, 50M tokens): Muon, model growth, token superposition, sequence-length warmup, hashed bigram tables and weight averaging in place of LR decay. Muon and bigram tables multiply almost exactly: 1.47x × 1.08x = 1.58x expected, and 1.58x measured. All six together reach **1.86x, where multiplying their individual speedups predicts 1.54x**, so the combination did about 21% better than expected. That is single-seed and needs replication. No published study measures how these levers interact; see [the novelty checks](notes/novelty/).
2. **Compressing the backward pass doesn't work at this scale.** We measured how much of the backward pass is waste ([details](#2-where-is-the-waste-in-the-backward-pass)). Computing weight gradients from the most informative half of tokens is nearly free late in training, but that caps the end-to-end gain at about 1.2x. A low-rank backward fails outright, because the backpropagated error signal is not low rank and its rank *grows* during training.
3. **No single lever reaches 10x at small scale; compounding is the only route.** A survey of six directions ([map](notes/directions/README.md)) puts every individual lever at a ceiling of about 1.2–3x against a tuned baseline. Historically, large efficiency gains came from a few scale-dependent shifts plus many modest gains stacking. That makes "do gains multiply or overlap?" the central question.

## 1. Do efficiency gains compound?

**Setup.** A modern small GPT (RoPE, RMSNorm, QK-norm, ReLU²; d=256, 4 layers, GPT-2 tokenizer) trained on FineWeb-Edu for 50M tokens with 4096 positions per step. Each lever is a flag in [`harness/train2.py`](harness/train2.py). **Speedup** = the FLOPs the baseline needs to reach a run's final validation loss, divided by the FLOPs the run used. The baseline curve comes from three runs (12M/25M/50M tokens), each with its LR fully decayed. Speedups past the 50M-token baseline are extrapolated along its power law. **Expected** speedup of a combination = the individual speedups multiplied together, which is what you'd get if each lever removed a separate waste. For all six: 1.47 × 1.08 × 1.01 × 1.01 × 1.01 × 0.95 ≈ 1.54x (computed from the unrounded speedups). **Actual vs expected** = measured ÷ expected: about 1.0 means the gains multiply cleanly, below 1 means they overlap (they draw on the same slack), above 1 means they reinforce each other. (`compare2.py` also prints this as a log, the *interaction* = ln(actual/expected).)

| Run | Final val loss | Speedup | Expected if gains multiply | Actual vs expected |
|---|---|---|---|---|
| Baseline (50M tokens) | 4.797 | 1.00x | | |
| Muon | 4.693 | **1.47x** | | |
| Hashed bigram table | 4.777 | 1.08x | | |
| Sequence-length warmup | 4.797 | 1.01x | | |
| Token superposition (s=4, first 25%) | 4.793 | 1.01x | | |
| Model growth (half depth for first 25%) | 4.803 | 1.01x | | |
| Weight EMA instead of LR decay | 4.810 | 0.95x | | |
| Muon + bigram | 4.672 | **1.58x** | 1.58x | 1.00 (multiply cleanly) |
| Token superposition + growth | 4.793 | 1.04x | 1.02x | 1.02 |
| **All six** | **4.637** | **1.86x** | 1.54x | **1.21 (21% better than expected)** |

Full table: [`runs/005/RESULTS.txt`](runs/005/RESULTS.txt). Lab notes: [`notes/log.md`](notes/log.md).

**Read these with care:**
- **One seed, no per-lever tuning.** Seed-to-seed noise in final loss has not been measured yet. The all-six vs Muon+bigram gap is 0.035 nats.
- **The output head dominates this model.** With a 50k vocabulary and width 256, the output projection holds 80% of the matmul FLOPs. Levers that save compute inside the transformer blocks (growth, sequence-length warmup, token superposition) can show little here. At GPT-2-small size the head's share falls to 31%. The four levers that did nothing alone are therefore untested at a fair size. That they still add ~1.2x on top of Muon+bigram is the most interesting signal in this pilot.
- **Short runs:** about 2 tokens per parameter. Several levers act on early training, so their gains may change at realistic training lengths.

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
uv venv .venv && uv pip install --python .venv/bin/python torch numpy
sh scripts/fetch_data.sh 4                     # FineWeb-Edu, GPT-2 tokens: val + 4×100M train
.venv/bin/python harness/test_levers.py        # lever correctness tests (CPU, seconds)
./experiments/005-mac-long.sh                  # levers alone (~8 h on an M-series laptop)
./experiments/006-mac-combos.sh                # combinations (~3 h)
.venv/bin/python harness/compare2.py runs/005  # speedups and interactions
```

The backward-pass probes use character-level TinyShakespeare:

```sh
mkdir -p data/raw && curl -L https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o data/raw/tinyshakespeare.txt
.venv/bin/python harness/probe_backward.py --out runs/002 && .venv/bin/python harness/summarize_probe.py runs/002/*.jsonl
.venv/bin/python harness/probe_lowrank.py  --out runs/003 && .venv/bin/python harness/summarize_lowrank.py runs/003/*.jsonl
```

## Repo layout

| Path | What it is |
|---|---|
| `harness/train2.py` | Compounding-study harness: small modern GPT on FineWeb-Edu, six levers as flags, FLOPs counted per phase |
| `harness/compare2.py` | Compute-at-equal-loss speedups and pairwise interactions |
| `harness/test_levers.py` | Correctness tests for each lever |
| `harness/probe_*.py`, `harness/lowrank.py` | Backward-pass waste probes |
| `harness/train.py`, `harness/compare.py` | Original char-level harness |
| `experiments/NNN-*.sh` | One script per experiment |
| `notes/log.md` | Lab notebook: what each experiment found and what it means |
| `notes/directions/`, `notes/novelty/` | Literature surveys and novelty checks |
| `reports/`, `research_notes/` | Earlier survey of efficient post-training |
| `runs/*/RESULTS.txt` | Result tables (raw logs are not committed) |

## Method rules

1. **Report compute-to-target, not final loss alone.** Speedup = baseline compute at equal loss / method compute, with a baseline fully decayed at each budget.
2. **Same eval batches for every run**, so loss differences aren't sampling noise.
3. **Seeds before claims.** A speedup under ~10% isn't believed until it holds across 3 seeds. The compounding result above has not yet met this bar.
4. **Tune the baseline too.** A new method against an untuned baseline is the most common fake win in this field.
5. **Check novelty before building.** Search the literature first, and build only what's unclaimed.

## Next

A GPU stage:
- block-dominated models (GPT-2-small size and up);
- seed noise measured first;
- per-lever LR tuning;
- each lever alone, all pairs, and all six together;
- the trend of each interaction with model size.
