# Lab notebook

Newest first. Each entry: what we ran, what it showed, what it means, what next.

## 2026-12-20 — 002/003: how much of the backward pass is waste?

**Setup.** Baseline small GPT (4.8M params, char-level TinyShakespeare, AdamW + cosine, batch 32×256), 3 seeds, probed at checkpoints up to step 2000. Every approximation is scored as *noise inflation* against the minibatch noise SGD already has: sqrt(1 + (err/eps_batch)²), where 1.00 means free. Prior art: `notes/backward-prior-art.md`.

**002: weight gradients from a subset of tokens** (`harness/probe_backward.py`, `runs/002/RESULTS.txt`)
- Backward is 79% of step time on MPS (47 ms forward, 183 ms backward).
- The learning signal concentrates as training goes on. Half of sum ||g_t||·||x_t|| sits in ~45% of tokens at step 0 and ~25% by step 500.
- Late in training (step 2000), keeping the top 50% of tokens for dW costs 1.10–1.22 inflation, and the top 25% costs 1.24–1.35. Importance sampling (unbiased) is worse than top-k late, and uniform sampling is worst.
- "dW is rank 1–4" was an artifact. By step 2000 the single-batch noise is as large as the gradient itself, so any truncation passes.
- **Ceiling.** dW is ~1/3 of step FLOPs, so halving it saves ≤1/6 of a step. That is ≤1.2x end to end before the extra noise is paid for.

**003: whole backward in low rank** (`harness/lowrank.py`, `harness/probe_lowrank.py`, `runs/003/RESULTS.txt`)
- The error signal G is **not** low rank, and its rank **grows** with training. On the residual-stream gradient, r90 goes from 29 to 94 of 256 by step 2000. At MLP pre-GELU it goes from 68 to 416 of 1024.
- GELU's derivative multiplies rank. Post-GELU r99 is 140, pre-GELU r99 is 780 of 1024. That is the known failure mode, confirmed.
- End to end (all Linear backward via rank-r projection, errors compounding through the net), even the *oracle* (exact SVD) at r=64 gives relative gradient error 1.13 and inflation 1.60 at 4x batch. At smaller r it is worse. A bigger batch makes it worse, since there is less noise to hide in.
- **Verdict: dead at this scale.** Compressing the error signal destroys the gradient.

**What it means.** A backward-only approach is capped at around 1.2x here: top-k token dW late in training. That is incremental. The waste that exists is real but small relative to the 2–3x bar.

**Caveats.** A 4.8M-param char model with a small batch. Width, vocab and data could change the ranks. The trend (rank grows with training) argues against rescue at scale, but it is unverified.

## 2026-12-21 — compounding study: harness built, levers sanity-checked (004)

**Novelty.** `notes/novelty/compounding-*.md`. The study is unclaimed: no one has measured a complete 2×2 for any pair of the six levers in decoder pretraining. The general question has been measured only for architecture components (Gundlach et al.: combined 7.9x vs 21.7x predicted).

**Harness.** `harness/train2.py`: a modern small GPT (RoPE, RMSNorm, QK-norm, ReLU², zero-init projections) on FineWeb-Edu (GPT-2 tokens; data on the external SSD). FLOPs are counted per phase. Levers are flags: `--muon`, `--grow F`, `--tst S,R`, `--seqwarm F` (doubling stages), `--ngram`, `--merge BETA`. `harness/compare2.py` gives speedup = baseline FLOPs at equal loss / run FLOPs, plus pair interaction log S_AB − log S_A − log S_B.

**Mac limits.** 7–14k tok/s at 3–25M non-embedding params. The 50k-vocab logits at 8192 positions/step swap the 16 GB machine, so Mac runs use 4096 positions/step. Short-sequence stages cost a one-off recompile per shape on MPS.

**004 sanity** (d=256, 4 layers, 6M tokens, 1 seed, untuned): final loss base 5.449, muon 5.317, ngram 5.437, seqwarm 5.452, merge (EMA 0.995, no decay) 5.458, grow 5.477, tst 5.556. Every lever runs and none is broken. Only Muon shows a clear gain at this budget. The model is barely past unigram/bigram statistics (loss 5.45), too early for the other levers. Real measurement needs ≥100M-token runs, which means hours each on the Mac, so it moves to a rented GPU.

## 2026-12-22 — 005/006: levers alone and combined on the Mac (50M tokens)

**Setup.** d=256, 4 layers, seq 256, 4096 positions/step, 50M tokens. One seed, untuned. Baseline curve from 3 fully decayed runs (12M/25M/50M tokens). Speedup = baseline FLOPs at equal loss / run FLOPs. Results beyond 50M are extrapolated (*). Table: `runs/005/RESULTS.txt`.

| run | final loss | speedup |
|---|---|---|
| baseline 50M | 4.797 | 1.00x |
| muon | 4.693 | 1.47x* |
| ngram | 4.777 | 1.08x* |
| seqwarm / tst / grow | 4.797 / 4.793 / 4.803 | ~1.01x |
| merge (EMA, no decay) | 4.810 | 0.95x |
| muon+ngram | 4.672 | 1.58x* (product 1.58x, interaction +0.003) |
| tst+grow | 4.793 | 1.04x* (product 1.02x) |
| all six | 4.637 | **1.86x*** (product 1.54x, interaction **+0.19**) |

**What it shows.**
- Muon and n-gram multiply exactly.
- All six together beat the product of their individual gains (1.86x vs 1.54x). Levers that do nothing alone (seqwarm, tst, grow, merge) add ~1.2x on top of muon+ngram. That is super-multiplicative, the opposite of the overlap hypothesis. One seed, so tentative: seed noise in final loss is not yet measured, and the all-six vs muon+ngram gap is 0.035.
- tst, grow and seqwarm show nothing alone.

**Confound found: the output head dominates this model.** With a 50k vocab and d=256, the head is 12.9M of 16M matmul params, so 80% of FLOPs. Levers that save block compute (grow halves the blocks for 25% of the run, so only 3% FLOPs saved; seqwarm saves attention only) cannot show much when the blocks are 20% of the cost. Published gains come from models where blocks dominate. At d=768/12 layers (GPT-2 small) the head is 31%. **The GPU stage must use block-dominated models (≥d=768) and measure seed noise first.**

## 2026-12-24 — 007: fair rerun (8k vocab, d=384×6, 50M tokens, seeds)

The output head is now 23% of FLOPs (was 80%). The baseline and all-six runs each have 3 seeds. Table: `runs/007/RESULTS.txt`.

- **Seed noise:** baseline final loss sd 0.0086; all-six sd 0.0031. Single-lever differences below ~0.015 are noise.
- **Alone:** muon 1.58x; grow 1.15x (borderline); seqwarm and ngram ~1.0x (noise); tst 0.91x and merge 0.85x (both worse).
- **Muon + ngram:** 1.64x vs 1.60x expected (multiply).
- **All six: 2.12x vs 1.47x expected (actual/expected 1.45).** The loss gap to the baseline is 0.178, about 20 baseline-sd. The super-multiplicative effect seen in 005/006 holds and grows under a fair model shape and seeds.
- Two levers that hurt alone (tst, merge) sit inside a combination that beats its expectation. Next: leave-one-out ablations to find which levers carry the interaction.
- **Caveat:** speedups above 1x are extrapolated beyond the 50M-token baseline. Experiment 008 adds a 100M-token baseline.

## 2026-12-24 — 008: 100M-token baseline and leave-one-out

- **Measured, not extrapolated:** all six reach 3.709 with 4.0e15 FLOPs. The baseline at 8.96e15 FLOPs (100M tokens) reaches 3.750, so the speedup exceeds 2.2x (≈2.8x by extrapolation). With the longer baseline, muon alone is 1.90x (the 1.58x estimate was too low) and muon+ngram is 2.01x.
- **Leave-one-out** (all six = 3.709, sd 0.003): removing muon gives 3.897 (+0.188; the other five together ≈ baseline 3.888), tst 3.735 (+0.025), seqwarm 3.731 (+0.022), ngram 3.720 (+0.010), merge 3.711 (+0.002), grow 3.704 (−0.005).
- **Reading:** Muon is what makes the stack work. Token superposition and seq warmup add ~0.02 each *with* Muon, though alone they are ~1.0x or worse, so the super-multiplicative effect is Muon × {tst, seqwarm}. Growth and merge add nothing here.
- **Caveat:** no per-cell LR tuning. tst/seqwarm may simply need a different LR, and Muon may be more LR-robust. Next: LR sweeps on tst, seqwarm, muon+tst, muon+seqwarm to separate synergy from robustness.

## 2026-12-24 — 009: LR sweep (is Muon × {tst, seqwarm} real?)

Every cell swept: AdamW cells at lr 1.5e-3 / 3e-3 / 6e-3, Muon cells at muon-lr 0.01 / 0.02 / 0.04. Analysis: `harness/analyze_009.py`.

| cell | best LR | final loss |
|---|---|---|
| adamw | 1.5e-3 (7.5e-4 in 010: 3.815) | 3.827 |
| tst | 1.5e-3 | 3.850 |
| seqwarm | 1.5e-3 | 3.819 |
| muon | 0.01 | 3.745 |
| muon+tst | 0.01 | 3.720 |
| muon+seqwarm | 0.01 | 3.739 |

- **The default baseline was mistuned.** Halving the LR alone is worth 1.35x against the old baseline curve (1.44x at 7.5e-4). Every speedup reported in 005–008 is inflated by roughly that factor. Muon at its best is ~1.4x over tuned AdamW, not 1.9x.
- **Muon × tst survives tuning:** tst alone is 0.84x even at its best LR, yet muon+tst beats the product of its parts by 1.35x (1.62x vs 1.20x expected).
- **Muon × seqwarm was mistuning:** 1.49x vs 1.42x expected (1.05).
- **Caveat:** the best LR was the lowest tried in every cell. 010 extends AdamW down (7.5e-4, 3.75e-4) and rebuilds the baseline curve at the best LR. 012 extends tst/seqwarm down to 7.5e-4/3.75e-4 and the Muon cells down to 0.005/0.0025. The interaction is not established until those are in.

## 2026-12-24 — 011 setup: RELEX reproduction check

Our scratch copy of RELEX's code (only change: memory caps for a 16 GB Mac), run on the released Qwen2.5-Math-1.5B trajectory with T_cut=75, gives a step-500 prediction within 0.42% of the released `RELEX-Qwen2.5-Math-1.5B` (relative to the predicted update; worst tensor 1.2%). This is rounding from fp16 deltas, so the pipeline reproduces the paper's method. Note: their code maps target step N to fit-axis 2N for this model (`_infer_scaling`), so "step 500" extrapolates the linear trend to 1000 checkpoint indices. That is a tuned choice; 011 picks targets on a validation split.

## 2026-12-26 — 010 + 012: tuned baseline, full LR sweep

Tuned AdamW lr = 7.5e-4 (3 seeds at 50M: 3.815 / 3.820 / 3.814); baseline curve rebuilt at 12M/25M/50M/100M. Sweeps extended to 3.75e-4 (AdamW cells) and muon-lr 0.0025 (Muon cells); every cell now has an interior optimum. Speedups vs the tuned curve:

| cell | best LR | loss | speedup | expected | actual/expected |
|---|---|---|---|---|---|
| adamw | 7.5e-4 | 3.815 | 1.01x | | |
| tst | 7.5e-4 | 3.818 | 0.99x | | |
| seqwarm | 7.5e-4 | 3.810 | 1.04x | | |
| muon | 0.005 | 3.739 | 1.39x | | |
| muon+tst | 0.01 | 3.720 | 1.50x | 1.38x | 1.09 |
| muon+seqwarm | 0.005 | 3.728 | 1.47x | 1.44x | 1.02 |

- **With every cell tuned, the levers roughly multiply.** The large super-multiplicative effect of 007/008 (1.45) was mostly mistuning: the default LR was too high for AdamW and for tst/seqwarm, and Muon tolerates a high LR better.
- **Muon × tst keeps a small residual (+9%),** from a 0.019 loss gap at single seeds where seed sd is 0.003–0.009. Not established; needs seeds.
- Muon over tuned AdamW: 1.39x at 50M tokens.

## 2026-12-26 — 011: honest RELEX speedup (Qwen2.5-Math-1.5B, MATH 500, greedy)

Real RL curve: 0.598 (step 0) → 0.666 (10) → 0.684 (100) → 0.724 (500); after the first 10 steps it rises ~0.01 per doubling of steps. Analysis: `harness/rl/analyze_011.py` (target picked on even ids, reported on odd ids, paired bootstrap).

- RELEX beat stopping early at every T_cut, by +0.004 to +0.048 on test. No single gain is significant (all 95% CIs include 0).
- Converted to real RL steps, point speedups are 1.2x–10x, but the CIs span ~0.2x–80x. Because the curve is so flat, a 1-point accuracy error moves the step-equivalent by ~2x. 250 test problems cannot resolve it.
- The released T_cut=75 → step-500 prediction scored 0.702 vs real step 500 at 0.724 (all 500 problems): RELEX's own setting falls short of the real final checkpoint by ~2 points, matching roughly step 250–300.
- **Next:** many more problems on a few models (full MATH test, 5000) to shrink the CI ~3x.

## 2026-12-26 — 013: how much of the loss drop is fact-like? (ceiling for "learn more per exposure")

**Question.** If a method made facts stick in far fewer exposures, how much compute would it save at equal loss? That depends on f, the fact-like share of the loss drop (`notes/frontier/fact-learning-ceiling.md` §4.2: 2x needs f ≥ 0.35 with a 10x effective multiplier). Novelty: `notes/novelty/fact-exposures.md` (partly claimed; nobody has measured f).

**Setup** (`harness/fact_ceiling.py`, `experiments/013-fact-ceiling.sh`, table `runs/013/RESULTS.txt`). AdamW models of 2.65M / 4.72M / 10.6M non-embedding params (d 192/256/384, 6 layers, LR 1.5e-3·384/d), 20 tokens/param (53M / 94M / 212M tokens), one pass over a fixed sequential 8k-BPE FineWeb-Edu stream, so every held-out 4-gram's exposure count is exact. The 25% and 50% checkpoints are WSD decay branches, each equal to a standalone shorter run. 4M held-out val tokens are scored per token and labelled:
- 4-gram training count;
- in-context copyable (the bigram appeared earlier in the window);
- fact-like (a capitalized word not at sentence start, its continuation pieces, or digits). A hand check of 60 random samples gave about 85% precision; the misses are title-case headings and all-caps lines.

**Share of the loss drop** (doubling compute within a run, 50% → 100%; and across sizes at the final checkpoint):

| step | fact-like, rare (<100), not copyable | fact-like, any count | copyable | rare, not copyable |
|---|---|---|---|---|
| 2.7M: 50% → 100% | 0.08 | 0.29 | 0.54 | 0.45 |
| 4.7M: 50% → 100% | 0.15 | 0.22 | 0.23 | 0.73 |
| 10.6M: 50% → 100% | 0.15 | 0.20 | 0.14 | 0.81 |
| 2.7M → 4.7M | 0.14 | 0.22 | 0.23 | 0.74 |
| 4.7M → 10.6M | 0.15 | 0.20 | 0.13 | 0.81 |

Level share at 10.6M: fact-like rare non-copyable tokens are 12% of tokens and 15.5% of loss.

**What it shows.**
- **f ≈ 0.15 (narrow) to 0.20 (any count), flat with size** after the smallest model. Under the decision rule (drop if f < 0.25), this direction is **dropped for the loss bar**. Reading §4.2 at f = 0.15–0.20, the ceiling is about 1.1x (r = 2, clean-data capacity) to about 1.4–1.5x (r = 10). It does not reach 2x.
- "Rare, not copyable" carries 80% of the drop, but at this data size almost every 4-gram is rare (46% of held-out 4-grams were never seen). That category is generalization to new contexts, not fact storage, so it is not a fact-specific target.
- **Exposure curve:** loss falls steadily with 4-gram count, to half its count-0 value at about 16–32 exposures. At a *fixed* exposure count the three sizes are within ~0.05 nats. Bigger models gain mostly on never-seen 4-grams (5.28 → 5.03), not by acquiring seen ones faster. At this scale, scale does not speed up acquisition.
- Copying (induction) is learned early: its share of the drop falls from 0.54 to 0.14 with size.

**Caveats.**
- These are tiny models; f at the frontier could differ. The note predicted Mac scale would *under*-estimate f, but f here is flat from 4.7M to 10.6M.
- The fact heuristic has unknown recall and misses long-range facts (a name tied to an attribute 50 tokens back).
- 4-gram counts proxy exposures only for local facts.
- One seed. The LR is slightly off the tuned optimum (010: 7.5e-4 beats 1.5e-3 at d=384 by about 0.012 nats).

## 2026-12-26 — 014: top-k cap on MLP activations (interpretability-style disentangling)

**Question.** Does keeping only the top k% of each token's MLP activations (after ReLU²) reach the tuned baseline's loss with less compute? Norm (Q-Sparse): high activation sparsity costs loss, most at small sizes. Counter-hypothesis: less superposition interference speeds learning at small width. Novelty: `notes/novelty/topk-activations.md` (unclaimed as a training-efficiency claim). Bars set in advance: drop < 1.05x, pass ≥ 1.10x, and ≥ 1.05x kept on top of Muon. Setup as 010 (d=384×6, 50M tokens). top-k skips no matmul FLOPs here, so a gain could only be loss per token. Script `experiments/014-topk-mlp.sh`, analysis `harness/analyze_014.py`, table `runs/014/RESULTS.txt`.

| run | seeds | loss | speedup vs tuned AdamW | MLP units active at end |
|---|---|---|---|---|
| AdamW 7.5e-4 (010 + rerun) | 4 | 3.8159 ± 0.0028 | 1.00x | 11.9% (natural ReLU²) |
| keep 5% | 1 | 3.8358 | 0.94x | 4.5% |
| keep 10% | 1 | 3.8170 | 1.00x | 7.5% |
| keep 25% | 3 | 3.8147 ± 0.0062 | 1.01x | 11.4% |
| keep 25%, annealed / STE | 1 / 1 | 3.8125 / 3.8195 | 1.02x / 0.99x | 11.2% / 11.3% |
| keep 25%, LR 3.75e-4 / 1.5e-3 | 1 / 1 | 3.8569 / 3.8317 | 0.88x / 0.95x | |
| Muon 0.005 | 3 | 3.7389 | 1.39x | |
| Muon + keep 25% | 3 | 3.7363 ± 0.0068 | 1.40x (1.01x over Muon) | 16.5% |

- **Dropped: no speedup.** The best cell gains 0.001 nats over AdamW and 0.003 over Muon, both inside seed noise (sd 0.003–0.007).
- **ReLU² already disentangles on its own.** The baseline ends with only ~12% of MLP units active (50% at init, 13.5% by step 2000). So a 25% cap almost never binds, which is why it equals the baseline. The single-seed k selection picked 25% by noise; the LR, STE and anneal sweeps at that k test a nearly inactive cap.
- **Forcing sparser than natural is free down to ~7.5% active, then costs.** Keep-10% (7.5% active, ~40% fewer active units than natural) matches the baseline; keep-5% (4.5%) loses 0.02 nats (0.94x). That is milder than Q-Sparse predicts for a small model, but it is an inference/kernel saving, not a training-loss one.
- Takeaway for "interpretable training is more efficient": at this scale the model already finds a sparse code with ReLU², and pushing it further neither helps nor (moderately) hurts loss per token. A training-time win would have to come from skipping the zeroed compute (sparse kernels for the ~88% inactive units), which this harness does not measure.

## 2026-12-26 — 013a: Muon × tst with 3 seeds

Two more seeds per cell at its tuned LR (AdamW baseline already had 3). Final loss at 50M tokens, mean ± sd over 3 seeds, speedup vs the tuned AdamW curve:

| cell | losses | mean ± sd | speedup |
|---|---|---|---|
| adamw (7.5e-4) | 3.8151 / 3.8200 / 3.8141 | 3.8164 ± 0.0032 | 1.00x |
| muon (0.005) | 3.7387 / 3.7390 / 3.7391 | 3.7389 ± 0.0002 | 1.39x |
| tst (7.5e-4) | 3.8181 / 3.8220 / 3.8151 | 3.8184 ± 0.0035 | 0.99x |
| muon+tst (0.01) | 3.7202 / 3.7247 / 3.7327 | 3.7259 ± 0.0063 | 1.47x |

- **actual/expected = 1.06** (seed bootstrap 95% CI 1.04–1.09). The interaction is real but small: tst does nothing alone and adds ~6% on top of Muon. The single-seed +9% was partly seed luck; seed 0 of muon+tst was its best seed (LR picked on it).
- Bootstrap over 3 seeds understates uncertainty; treat the lower bound loosely.
- The 2000-problem RELEX rescoring (013b) never ran the first time (no output, cause unknown, likely memory pressure from concurrent 014 runs). Relaunched 2026-12-26 15:30; log in `runs/013/rescore.log`.

## 2026-12-29 — 015: Muon, tst and Muon × tst against model size

Widths 256 / 384 / 576 at 6 layers (4.7M / 10.6M / 23.9M non-embedding params), ~4.7 tokens/param each, every cell tuned per size, 3 seeds per cell. d=384 reuses 010/012/013. Script `experiments/015-scaling.sh`, analysis `harness/analyze_015.py`.

Best LRs: AdamW 2.25e-3 / 7.5e-4 / 5e-4; Muon 0.005 at all three; Muon+tst 0.005 / 0.01 / 0.01.

| size | muon | tst | muon+tst | actual/expected | 95% CI (seed bootstrap) |
|---|---|---|---|---|---|
| d=256, 4.7M | 1.57x | 0.89x | 1.57x | 1.12 | 1.09–1.14 |
| d=384, 10.6M | 1.39x | 0.99x | 1.47x | 1.06 | 1.04–1.09 |
| d=576, 23.9M | 1.35x | 1.15x | 1.39x | 0.90 | 0.84–1.00 |

- **Muon holds across a 5x size range**, shrinking slowly: 1.57x → 1.39x → 1.35x. That matches the published direction (Wen et al. 2025: 1.4x at 130M → 1.1x at 1.2B).
- **The Muon × tst interaction shrinks with size and is gone by d=576** (1.12 → 1.06 → 0.90). At d=576 tst helps AdamW on its own (1.15x) but adds almost nothing on top of Muon (1.39x vs 1.35x). The stack's gain at d=576 is essentially Muon.
- d=256 AdamW seeds are noisy (4.151 / 4.176 / 4.214, sd 0.03), so the d=256 numbers are the least precise.
- **Bug fixed 2026-12-29:** the first version of `analyze_015.py` swapped loss and FLOPs for the 0.5x/2x baseline points at d=256/576, and reported Muon as 1.04x / 1.02x there. Numbers above are from the fixed script.

## 2026-12-29 — 016: stacking batch 1 on Muon+tst (d=384)

Six cheap levers from `notes/frontier/stacking-inventory.md` on the stack (Muon 0.01 + tst, 3.7259 ± 0.0063 over 3 seeds, 1.47x). One seed each; seed sd 0.006, so anything under ~0.013 nats is noise. Script `experiments/016-stack-batch1.sh`, analysis `harness/analyze_016.py`.

| cell | loss | vs AdamW | on stack | params |
|---|---|---|---|---|
| bigram table 16x vocab rows | 3.6818 | 1.77x | 1.21x | 67.2M |
| bigram table 4x | 3.6958 | 1.67x | 1.14x | 29.5M |
| bigram table 1x | 3.7182 | 1.52x | 1.03x | 20.1M |
| Muon wd 0.0025 | 3.7188 | 1.51x | 1.03x | 16.9M |
| momentum warmup 300 / QK gain / Muon wd 6.25e-4 / cautious wd / softcap 30 | 3.725–3.728 | 1.46–1.47x | 0.99–1.01x | 16.9M |
| softcap 15 | 3.7367 | 1.40x | 0.96x | 16.9M |
| Muon wd 0.04 | 3.7669 | 1.23x | 0.84x | 16.9M |

- **Only the bigram table size matters**, and it grows with rows (1x → 4x → 16x: 1.03x → 1.14x → 1.21x). The 8k-row table that 007 called ~1.0x was collision-limited, as the inventory suspected.
- The speedrun's cheap tweaks (momentum warmup, QK gain, softcap, cautious wd) add nothing measurable here. Muon wd 0.0025 is +0.007 nats, inside noise.

## 2026-12-29 — 017: over-encoding on the stack (d=384)

Hashed 2- and 3-gram input tables, sliced k=4, lazy Adam (`--oe ROWS,3,4`; arXiv 2501.16975), on the stack. Script `experiments/017-over-encoding.sh`, analysis `harness/analyze_018.py`.

| cell | seeds | loss | vs AdamW | on stack | table params |
|---|---|---|---|---|---|
| stack (Muon+tst) | 3 | 3.7259 ± 0.0063 | 1.47x | 1.00x | 0 |
| + oe 65,536 rows | 1 | 3.6715 | 1.84x | 1.25x | 25M |
| **+ oe 262,144 rows** | 3 | **3.6523 ± 0.0043** | **2.00x** | **1.36x** (CI 1.32–1.40) | 101M |

- **Passes both bars** (≥1.05x on the stack with 3 seeds; beats 016's best bigram cell, 1.21x with fewer params than over-encoding's 101M at 67M, so part of the margin is size). **First stack to reach 2x over tuned AdamW.**
- 4x more rows gives +0.019 nats (≈0.032 per 10x rows), close to the paper's 0.0256 per 10x, and it has not saturated. Bigger tables are capped by Mac memory (256k rows ≈ 1.2 GB).
- **Caveat: FLOPs-only accounting.** The tables are 6x the model's 17M params and cost no FLOPs, but they cost memory and optimizer bandwidth. A parameter-aware scoreboard is still owed.
- Next: 018 runs the same table at d=256 and d=576 to see whether the gain holds with size.

## 2026-12-29 — 018: over-encoding against model size

Same table as 017 (`--oe 262144,3,4`) on each size's tuned stack from 015, 3 seeds per cell. Script `experiments/018-oe-scaling.sh`, analysis `harness/analyze_018.py`.

| size | stack loss | + oe loss | stack vs AdamW | + oe vs AdamW | oe on stack (95% CI) | table params |
|---|---|---|---|---|---|---|
| d=256, 4.7M | 4.0363 | 3.9592 | 1.57x | 2.00x | 1.27x (1.25–1.29) | 67M |
| d=384, 10.6M | 3.7259 | 3.6523 | 1.47x | 2.00x | 1.36x (1.32–1.40) | 101M |
| d=576, 23.9M | 3.4725 | 3.4190 | 1.39x | 1.86x | 1.34x (1.30–1.37) | 151M |

- **Over-encoding's gain holds with size** (1.27x → 1.36x → 1.34x, no downward trend over 5x params). The full stack slips only through Muon: 2.00x → 2.00x → 1.86x.
- Table rows are fixed at 262k while the model grows; the paper's law says more rows keep paying, so the d=576 cell is if anything under-provisioned.
- Same caveat as 017: FLOPs-only scoreboard; the tables are 6–14x the model's own params.

## 2026-12-30 — 019: stacking batch 2 on Muon+tst+over-encoding (d=384)

Four levers from the inventory, new in `train2.py` (flags off by default; tests in `harness/test_levers.py`), on the 017 stack (3.6523 ± 0.0052, 2.00x). Cells ≥ 0.011 nats better than the stack got seeds 1 and 2. Script `experiments/019-stack-batch2.sh`, analysis `harness/analyze_019.py`.

| cell | seeds | loss | vs AdamW | on stack |
|---|---|---|---|---|
| **all four together** | 3 | **3.5875 ± 0.0058** | **2.65x** | **1.33x** |
| value residual (`--value-res`, layer-1 V mixed in by learnable λ) | 3 | 3.6176 ± 0.0031 | 2.32x | 1.16x |
| NorMuon (`--normuon`) | 3 | 3.6425 ± 0.0024 | 2.08x | 1.04x |
| x₀ shortcut (`--x0-shortcut`) | 1 | 3.6446 | 2.06x | 1.03x |
| partial RoPE + key offset (`--pko`) | 1 | 3.6586 | 1.94x | 0.97x |

- **The value residual passes clearly** (−0.035 nats, ~7 seed sd), close to the speedrun's fixed-step ~1.15x.
- **The four together beat the product of their parts** (1.33x vs ~1.23x expected from the single cells), so at least one of the weak levers (PKO, x₀, NorMuon) helps only alongside another. 020 runs leave-one-out to find which.
- NorMuon misses the 1.05x bar on its own (1.044x, 3 seeds); its LR was not retuned.
- Script bug, fixed: `run()` overwrote the loop variable `n`, so seed-2 runs were saved as `*@s1@s2` (renamed to `*@s2` after checking their config seed = 2).

## 2026-12-30 — 020A: leave-one-out of 019's four levers (d=384)

All four = 3.5875 ± 0.0058 (3 seeds). Remove one at a time, 1 seed each (`experiments/020-batch2-loo-scaling.sh`, `harness/analyze_020.py`).

| removed | loss | Δ vs all four | on oe stack | the lever alone (019) |
|---|---|---|---|---|
| value residual | 3.6375 | +0.050 | 1.07x | −0.035 |
| x₀ shortcut | 3.6010 | +0.014 | 1.25x | −0.008 |
| PKO | 3.5959 | +0.008 | 1.28x | +0.006 |
| NorMuon | 3.5931 | +0.006 | 1.30x | −0.010 |

- **The value residual carries the stack, and it is worth more in company** (0.050 when removed vs 0.035 added alone). The x₀ shortcut is the same (0.014 vs 0.008). Both route early-layer signals (layer-1 values, the input embedding) forward, which is the likely source of the super-multiplicative effect.
- PKO and NorMuon are each within ~1 seed sd of zero in the stack. Keep them only if seeds confirm; otherwise the lean stack is Muon+tst+oe+vres+x0.

## 2026-12-31 — 020B: the four-lever stack against size

Muon+tst+oe + value residual + PKO + x₀ shortcut + NorMuon, each size on its tuned muon-lr (015), 3 seeds.

| size | oe stack | + four levers | oe stack vs AdamW | + four vs AdamW | four on oe stack |
|---|---|---|---|---|---|
| d=256, 4.7M | 3.9592 | 3.8626 | 2.00x | **2.74x** | 1.37x |
| d=384, 10.6M | 3.6523 | 3.5875 | 2.00x | **2.65x** | 1.33x |
| d=576, 23.9M | 3.4190 | 3.3615 | 1.86x | **2.58x** | 1.39x |

- **The batch-2 gain holds with size** (1.37 → 1.33 → 1.39x, no trend). The full stack slips slowly, 2.74x → 2.58x over 5x params, all from Muon's decline (015).
- Fitted crudely, the stack loses ~0.1x per doubling of params here. Not a basis for extrapolating to 100M+; the next size step needs the GPU stage.

## 2026-12-31 — 021: stacking batch 3 on the four-lever stack (d=384)

On 019's four-lever stack (3.5875 ± 0.0058, 2.65x). Script `experiments/021-stack-batch3.sh`, analysis `harness/analyze_021.py`. New flags in `train2.py`: `--ve N` (value-embedding tables, U-net patterned: table j feeds layers j and L−1−j, embedding LR, not counted as FLOPs), `--unet` (gated skips between mirrored blocks, zero init), `--tail-avg F` (final eval uses the uniform weight average over the last F of steps; parameters only, the oe tables stay final).

| cell | seeds | loss | vs AdamW | on stack |
|---|---|---|---|---|
| value embeddings ×2 | 3 | 3.5779 ± 0.0047 | 2.77x | 1.044x |
| tail average, last 10% | 1 | 3.5800 | 2.74x | 1.034x |
| U-net skips | 1 | 3.5806 | 2.74x | 1.031x |
| tail average, last 5% | 1 | 3.5826 | 2.71x | 1.022x |
| Muon LR 0.005 | 1 | 3.5872 | 2.66x | 1.00x |
| Muon LR 0.02 | 1 | 3.5881 | 2.65x | 1.00x |

- Nothing clears 1.05x alone. Value embeddings are a real but small 1.04x (3 seeds); U-net and tail averaging are 1.02–1.03x, inside single-seed noise.
- **Muon LR 0.01 is still optimal** on the current stack, so the earlier cells were not held back by a stale LR.
- The run() name-clobbering bug recurred (the loop variable was renamed to the one run() used); seed 2 was saved as `ve2@s1@s2` and renamed after checking its config. run() in 019–021 now uses `_rn`.
- Next (022): the three small ones together, since batch 2 showed weak levers compounding; and a 512k-row oe table.

## 2026-12-31 — 022: batch-3 levers combined; 512k-row oe table (d=384)

On 019's four-lever stack (3.5875 ± 0.0058, 2.65x). Script `experiments/022-batch3-combo.sh`, analysis `harness/analyze_022.py`.

| cell | seeds | loss | vs AdamW | on stack |
|---|---|---|---|---|
| oe table 262k → 524k rows | 3 | 3.5752 ± 0.0051 | **2.80x** | 1.056x |
| + value embeddings ×2 + U-net + tail average 10% | 3 | 3.5764 ± 0.0049 | 2.79x | 1.051x |

- **No compounding in batch 3:** the three together (1.051x) are barely above value embeddings alone (1.044x), so U-net and tail averaging add ~0 here. Keep value embeddings, drop the other two.
- **The oe table still pays:** doubling rows gives −0.012 nats, on 017's log-linear trend (~0.03–0.04 per 10x rows). Next: value embeddings + 512k table together, and a 1M-row table (~4.8 GB).

## 2026-12-31 — 023: value embeddings + bigger oe tables (d=384)

On 019's four-lever stack (3.5875 ± 0.0058, 2.65x) plus `--ve 2`. Script `experiments/023-ve-bigtable.sh`, analysis `harness/analyze_023.py`.

| cell | seeds | loss | vs AdamW | on four-lever stack | oe table params |
|---|---|---|---|---|---|
| ve + oe 524k rows | 3 | 3.5718 ± 0.0040 | 2.85x | 1.072x | 201M |
| **ve + oe 1M rows** | 3 | **3.5621 ± 0.0036** | **2.97x** | **1.120x** | 403M |

- **New best: 2.97x vs tuned AdamW.** ve and the bigger table overlap (1.072x together vs 1.044 × 1.056 = 1.10x expected), as the inventory predicted for two token-identity channels.
- Table doubling keeps paying ~0.010–0.012 nats per 2x rows (262k → 524k → 1M), no sign of saturation at 50M tokens. Wall-clock per run is unchanged (~1,850 s) thanks to lazy updates.
- **Memory is now the limit:** lazy Adam is 12 bytes × d per row (1M rows ≈ 4.8 GB). 2M rows would need ~9.6 GB. Next (024): row-wise Adagrad for the tables (no first moment, one second-moment scalar per row; ~4 bytes × d per row), checked against Adam at 1M before scaling to 2M/4M.
- Parameter-aware caveat grows: the tables are now 24x the model's own params.

## 2026-12-31 — 024: row-wise RMSprop for the oe tables; 2M and 4M rows (d=384)

On the four-lever stack + `--ve 2`. New `--oe-opt rowrms`: lazy row-wise RMSprop (no first moment, one second-moment scalar per row, β2 0.95), ~4 bytes per table value instead of lazy Adam's 12. Script `experiments/024-rowrms-tables.sh`, analysis `harness/analyze_024.py`, test in `harness/test_levers.py`.

| table | optimizer | seeds | loss | vs AdamW | on four-lever stack | table memory |
|---|---|---|---|---|---|---|
| 1M | lazy Adam (023) | 3 | 3.5621 ± 0.0036 | 2.97x | 1.120x | ~4.8 GB |
| 1M | rowrms | 1 | 3.5512 | 3.12x | 1.176x | ~1.6 GB |
| 2M | rowrms | 1 | 3.5486 | 3.16x | 1.190x | ~3.2 GB |
| **4M** | rowrms | 3 | **3.5405 ± 0.0032** | **3.27x** | **1.234x** | ~6.4 GB |

- **rowrms is better than lazy Adam, not just leaner:** −0.011 nats at 1M rows (1 seed vs 3). Likely cause: with lazy updates a rarely-touched row's Adam momentum is stale, and per-element second moments are noisy on sparse rows. Not separately seeded; the 4M result does not depend on it.
- **New best: 3.27x vs tuned AdamW at d=384, 3 seeds.** Wall-clock unchanged (~1,850 s per run).
- The 1M → 2M step (−0.003, single seeds) is smaller than 2M → 4M (−0.008); per-doubling gains are ~0.005–0.01 and noisy at one seed.
- 8M rows would need ~13 GB in fp32: out of reach on this Mac. The tables are now 1.6B values vs the model's 17M; a parameter/memory-aware scoreboard is overdue.

## 2026-12-31 — 025: the 024 recipe against size

Four-lever stack + `--ve 2` + oe tables with `--oe-opt rowrms`, each size on its tuned muon-lr, 3 seeds. d=576 uses 2M rows (4M would need ~9.7 GB). Script `experiments/025-best-scaling.sh`, analysis `harness/analyze_025.py`.

| size | rows | four-lever | recipe | four vs AdamW | recipe vs AdamW | on four |
|---|---|---|---|---|---|---|
| d=256, 4.7M | 4M | 3.8626 | 3.7986 | 2.74x | **3.40x** | 1.24x |
| d=384, 10.6M | 4M | 3.5875 | 3.5405 | 2.65x | **3.27x** | 1.23x |
| d=576, 23.9M | 2M | 3.3615 | 3.3440 | 2.58x | **2.86x** | 1.11x |

- The table + ve gain holds from d=256 to d=384 but **drops at d=576** (1.11x). Half of that is the smaller table (d=384 with 2M rows: 1.19x, 1 seed); the rest may be a real decline with width. Not resolvable on the Mac: d=576 at 4M rows does not fit.
- Seeds agree tightly at d=576 (3.3437 / 3.3435 / 3.3448).

## 2026-12-31 — 026: wall-clock speedups, baseline re-timed alone

010's AdamW curve was timed with other runs sharing the Mac (50M tokens: 3,324 s). Re-timed alone (same configs): 358 / 714 / 1,434 / 2,860 s for 12M / 25M / 50M / 100M tokens, losses within 0.003 of 010. Script `experiments/026-wallclock-baseline.sh`, analysis `harness/analyze_026.py`. Only cells timed with the Mac idle are listed.

| cell (d=384) | loss | FLOP speedup | **wall-clock speedup** | seconds | dense params | table values |
|---|---|---|---|---|---|---|
| Muon+tst (re-timed) | 3.7243 | 1.48x | 1.37x | 1,555 | 16.9M | 0 |
| + oe 262k | 3.6523 | 2.03x | 1.80x | 1,622 | 17.1M | 101M |
| four-lever | 3.5875 | 2.72x | 2.30x | 1,703 | 17.1M | 101M |
| + ve + oe 1M (Adam) | 3.5621 | 3.06x | 2.38x | 1,850 | 23.3M | 403M |
| + ve + oe 4M (rowrms) | 3.5405 | 3.38x | **2.65x** | 1,842 | 23.3M | 1,611M |

- **Honest wall-clock on this Mac: 2.65x.** Each stack run costs ~1.2–1.3x the seconds of an AdamW run with the same tokens (Newton–Schulz, table gathers and lazy updates), so wall-clock trails FLOPs by ~20%.
- FLOP speedups here are ~3% higher than in 017–025 because the re-timed 100M baseline point landed 0.003 higher (3.6573 vs 3.654); within seed noise of the curve. The 010 curve stays the reference for FLOP numbers.

## 2026-12-31 — 027: stacking batch 4 on the 024 recipe (d=384)

Base: 024 recipe (3.5405 ± 0.0032, 3.27x). New flag `--inject I,J`: Engram-style re-injection of the oe memory at blocks I, J (context gate sigmoid(⟨norm x, norm Km⟩/√d), value Vm, V zero-init, K/V trained by Muon, +2d² matmul params per block counted). Script `experiments/027-stack-batch4.sh`, analysis `harness/analyze_027.py`. One seed each.

| cell | loss | Δ | vs AdamW | on recipe |
|---|---|---|---|---|
| tst phase 25% → 15% | 3.5362 | −0.004 | 3.34x | 1.02x |
| inject at blocks 1, 3 | 3.5406 | +0.000 | 3.15x | 0.96x |
| inject at block 1 | 3.5419 | +0.001 | 3.19x | 0.98x |
| tst phase 25% → 40% | 3.5533 | +0.013 | 3.09x | 0.94x |

- **Injection adds nothing:** the layer-0 input already extracts what the tables hold at this depth; its extra FLOPs make it a net loss. Dropped.
- **tst wants a shorter phase with the tables** (40% clearly worse; 15% slightly better, inside noise). The tables only train after the phase, so tst now competes with them. Next: 10% and no tst.

**Wall-clock overhead breakdown (d=384, 150 steps, Mac idle, no tst phase):** AdamW 17.4 s; + Muon 18.9 (+8.6%); + NorMuon 19.1; + value residual/PKO/x₀ 20.0; + ve ×2 21.5 (+8.6%); + oe 262k rowrms 22.2; + oe 4M 22.8 (1.31x AdamW). Value embeddings cost ~8.6% wall-clock on MPS for a 1.044x loss gain, so on this Mac they are about break-even in wall-clock (dense 8192×384 grads + Adam; GPU cost likely lower). Table size is cheap in wall-clock (4M rows only +3% over 262k).

## 2026-12-31 — 028: tst phase length with the tables (d=384)

Base: 024 recipe (tst 25%; 3.5405 ± 0.0032). Script `experiments/028-tst-short.sh`, analysis `harness/analyze_028.py`.

| tst phase | seeds | loss | Δ | on recipe |
|---|---|---|---|---|
| 10% | 1 | 3.5390 | −0.002 | 1.01x |
| 15% | 2 (+1 running at write-up) | 3.5410 ± 0.0067 | +0.001 | 1.00x |
| 25% (recipe) | 3 | 3.5405 | | 1.00x |
| none | 1 | 3.5772 | +0.037 | **0.85x** |

- **tst is worth ~1.18x in the full stack**, up from 1.06x on Muon alone (013a): it interacts positively with the levers added since. The phase length is flat from 10% to 25%; keep 25%. 027's 15% edge was seed noise.

## 2026-12-31 — 029 (part 1): AdamW at 200M tokens — earlier speedups above 2x were underestimated

Tuned AdamW d=384 at 200M tokens: 3.5438 (5,642 s, timed alone). 028's tst 15% cell finished at 3 seeds: 3.5412 ± 0.0048 (= recipe).

**The 024 recipe at 50M tokens (3.5405) beats AdamW at 200M.** Every d=384 speedup above ~2x had been extrapolated past the curve's last point (100M) with a power law through the last two points, which overestimated how fast AdamW keeps improving. Recomputed against the measured curve (026 + 029, 12M–200M):

| cell (d=384, 3 seeds) | loss | old (010 curve, extrapolated) | **measured curve** | wall-clock (timed alone) |
|---|---|---|---|---|
| Muon | 3.7389 | 1.38x | 1.39x | |
| Muon+tst | 3.7259 | 1.46x | 1.47x | |
| + oe 262k (017) | 3.6523 | 2.00x | 2.04x | 1.82x |
| + value residual (019) | 3.6176 | 2.33x | 2.52x | |
| four-lever (019) | 3.5875 | 2.66x | 3.03x | 2.54x |
| + ve + oe 1M (023) | 3.5621 | 2.98x | 3.54x | 2.73x |
| **+ ve + oe 4M rowrms (024)** | 3.5405 | 3.29x | **4.04x** | **3.13x** |

- Headline at d=384, 50M tokens: **4.0x fewer FLOPs, 3.1x less wall-clock on this Mac** than tuned AdamW.
- The d=256 / d=576 numbers (015, 018, 020, 025) use curves that stop at 2x budget, so their large speedups are also extrapolated and likely underestimated the same way.
- Within-experiment comparisons ("on stack" ratios) were all computed against the same curve, so the lever rankings stand.

## 2026-12-31 — 029 (part 2): the recipe at 100M tokens

024 recipe at 100M tokens (24,400 steps, 1 seed): **3.4387**, below AdamW's 200M point (3.5438). Against the curve extrapolated past 200M: **3.84x FLOPs, 2.96x wall-clock** (50M: 4.04x / 3.13x). Part 1 showed this extrapolation underestimates speedups, so 3.84x is closer to a floor: **the speedup roughly holds at 2x longer training** (~9.4 tokens/param). 030 runs AdamW at 400M tokens to measure it.

## 2027-01-01 — 030: AdamW at 400M tokens — the speedup grows with training length

Tuned AdamW d=384 at 400M tokens: 3.4659 (11,740 s, timed alone). The 024 recipe at 100M tokens (029: 3.4387, 3,650 s) **still beats it**, so the recipe needs <1/4 of AdamW's tokens.

| recipe trained on | loss | measured floor (AdamW at 4x tokens is still worse) | estimate (curve 12M–400M) |
|---|---|---|---|
| 50M tokens (3 seeds) | 3.5405 | | **4.08x FLOPs, 3.16x wall-clock** (interpolated, 200M point) |
| 100M tokens (1 seed) | 3.4387 | ≥3.96x FLOPs, ≥3.22x wall-clock | **5.06x FLOPs, 4.17x wall-clock** (extrapolated past 400M) |

- **The speedup grows with training length** (4.1x → ~5.1x from 4.7 to 9.4 tokens/param), as the over-encoding paper predicts for large tables ("the larger vocabulary size requires longer training until the gains converge"). Muon's gain is known to shrink with longer training, so the tables are carrying the growth; not separated here.
- The 5.06x is extrapolated past AdamW's last point; on this curve extrapolation has come in low every time (029 part 1). Next: the recipe at 200M tokens, and AdamW at 800M to bracket it.

**Data caveat found 2027-01-01:** the 8k-BPE training set (`finewebedu-bpe8k`) is only 2 shards, ~237M tokens, sampled as random windows. Runs up to 200M tokens stay under one pass; 030's AdamW at 400M saw the data ~1.7 times, which could make AdamW look worse and inflate the 100M-token speedup. Built `finewebedu-bpe8k-big`: same tokenizer (reused via the new `--tokenizer` flag in `scripts/retokenize.py`, checked token for token on shard 1) and the same val shard, 8 train shards (~950M tokens). 031 reruns AdamW at 400M on it to measure the repetition cost.

## 2027-01-01 — 031: longer horizons, and why the baseline must be compute-optimal

8-shard data set (same tokenizer). AdamW d=384 at 400M: 3.4567 (vs 3.4659 on the 2-shard set, so repetition cost AdamW only 0.009 nats); at 800M: 3.3998. The recipe at 200M tokens: **3.2957**.

**Correction to 030.** Against the fixed d=384 AdamW curve the recipe's speedup *looks* like it grows with training (4.07x at 50M tokens, 4.93x at 100M, "14.5x" at 200M by extrapolation). But at 400M–800M tokens (24–47 tokens/param) the d=384 baseline is overtrained: **d=576 AdamW at 225M tokens (4.1e16 FLOPs, 3.4083) beats d=384 at 800M (7.2e16, 3.3998)**. The fair baseline is the best AdamW of *any* size at each FLOP budget (the envelope over d=256/384/576):

| recipe trained on | recipe FLOPs | loss | AdamW envelope reaches it at | **speedup vs envelope** | vs fixed d=384 |
|---|---|---|---|---|---|
| 50M tokens (3 seeds) | 4.5e15 | 3.5405 | ~1.85e16 (d=384 200M and d=576 112M agree) | **~4.1x** | 4.07x |
| 100M tokens | 9.0e15 | 3.4387 | ~3.75e16 (d=576, between 112M and 225M) | **~4.1x** | 4.93x |
| 200M tokens | 1.8e16 | 3.2957 | beyond every AdamW run (best: d=576 at 4.1e16, 3.408) | not measured | |

- **The speedup is ~4x and flat with training length**, not growing. The apparent growth was the fixed-size baseline falling off the compute-optimal frontier. At 50M tokens the fixed-size and envelope numbers agree, so the headline 4.0x stands.
- Scoring the 200M point needs larger AdamW models trained longer (d=576 at 450M tokens, d=768) — ~7+ h each here.
- Method rule added: at long horizons, compare against the compute-optimal envelope over baseline sizes, not one size.

## 2027-01-01 — 033 (MacBook Pro, M5 Max 64 GB): tables past 4M rows; 4M rows at d=576

Set up a second machine: `ericksons-macbook-pro` over Tailscale, repo in `~/github/efficient-training`, same torch (2.16), 8-shard data copied (val shard checksum matches). ~3x faster per step than the Mac mini; shared with other work, so loss-per-FLOP only (no wall-clock). Script `experiments/033-mbp-big-tables.sh`, analysis `harness/analyze_033.py`. One seed each.

| cell | loss | Δ vs same-machine repro | vs AdamW |
|---|---|---|---|
| d=384 4M rows, repro of 024 | 3.5344 | | 4.27x |
| d=384 8M rows (~13 GB) | 3.5281 | −0.006 | 4.48x |
| d=384 16M rows (~26 GB) | 3.5263 | −0.008 | 4.55x |
| d=576 4M rows (~10 GB) | 3.2921 | −0.052 vs 025's 2M (Mac mini, 3 seeds) | 3.88x (extrapolated past AdamW's last d=576 point) |

- **Machine/data offset:** the repro is 0.006 below 024's 3-seed mean (3.5405 ± 0.0032), ~2 seed sd. Cause not separated (8-shard data, chip, or seed). MBP cells are compared with MBP references.
- **d=384 tables are saturating:** 4M → 8M −0.006, 8M → 16M −0.002.
- **d=576 gains much more from 4M rows** (−0.052 vs 2M) than d=384 did from the same doubling (~−0.008). 025's lower gain at d=576 was mostly the memory cap. One seed; 034 adds seeds, an MBP 2M reference and 8M rows.

## 2027-01-01 — Parameter- and memory-aware scoreboard

`harness/scoreboard.py` rebuilds each run's model on the meta device from its logged config and adds, next to the FLOPs speedup: dense (matmul) params, table values, training-state memory, bytes of table traffic per position, a **bandwidth-charged speedup** (each byte charged 295 FLOPs, an H100 SXM's bf16 peak / HBM bandwidth, for the run *and* the baseline curve, with the baseline's token embedding charged as sparse rows too), and stored values relative to the AdamW model reaching the same loss.

| cell | loss | dense | tables | train GB | B/pos | FLOPs x | +bw x | params x |
|---|---|---|---|---|---|---|---|---|
| d=384 Muon+tst | 3.7243 | 13.8M | 3M | 0.2 | 24k | 1.48x | 1.44x | 1x |
| d=384 4M rows (024, 3 seeds) | 3.5405 | 13.9M | 1620M | 6.9 | 81k | 4.07x | 3.37x | 97x |
| d=384 16M rows (033) | 3.5263 | 13.9M | 6452M | 26.6 | 81k | 4.55x | 3.76x | 382x |
| d=576 4M rows (033, 3 seeds) | 3.2948 | 28.9M | 2430M | 10.4 | 121k | 4.42x* | 3.82x* | beyond all baseline sizes |

- **Bandwidth costs ~17% of the speedup**, and the cost doesn't depend on table size (traffic is per row used, not per row stored), so the gain from more rows carries over in full. What grows with rows is memory: 16M rows is 26.6 GB of training state for a 14M-param model.
- The bandwidth charge is a lower bound: random row gathers run well below peak HBM bandwidth, and tables bigger than one GPU's memory need sharding and all-to-all traffic. Both belong in the GPU stage.
- params x is not a speedup. It says this recipe is a compute lever that buys loss with memory, like MoE, and at scale it should be compared at equal memory too.

## 2027-01-02 — 034 + 2-shard check (MacBook Pro): the machine gap is data repetition

| d=576 recipe cell | machine | data | seeds | loss |
|---|---|---|---|---|
| 2M rows (025) | Mac mini | 2 shards (~237M tokens) | 3 | 3.3440 |
| 2M rows | MBP | **2 shards** | 1 | **3.3450** |
| 2M rows | MBP | 8 shards | 1 | 3.3031 |
| 4M rows | MBP | 8 shards | 3 | 3.2948 |
| 8M rows | MBP | 8 shards | 1 | 3.2974 |

- **Same data, same loss across machines** (3.3450 vs 3.3440). The 0.042 gap is the 2-shard set: a d=576 run draws 197M tokens from 237M, and the recipe's 1.6B-value tables memorize repeated n-grams. Eval curves separate late (step 16k: 3.585 on 8 shards vs 3.601 on 2). AdamW is far less sensitive (030/031: 0.009 at 1.7 passes, d=384).
- So 033's "0.052 gain from 4M rows at d=576" was mostly data: **same-machine 2M → 4M is −0.008**, as at d=384, and 8M adds nothing. The d=576 results from the Mac mini (020, 025) are depressed by repetition.
- The 8-shard set also helps at d=384 (033 repro 3.5344 vs 024's 3.5405). Next: rebuild the AdamW curves and the recipe seeds on the 8-shard set (036, MBP) so every comparison shares data.

## 2027-01-02 — 034/035 (MacBook Pro): the d=576 gap was data repetition, not the machine

| d=576 recipe cell | machine | data | loss | seeds |
|---|---|---|---|---|
| 2M rows (025) | Mac mini | 2-shard (~237M tokens) | 3.3440 | 3 |
| **2M rows** | MBP | **2-shard** (symlinks to the same shards) | **3.3450** | 1 |
| 2M rows | MBP | 8-shard (~950M) | 3.3031 | 1 |
| 4M rows | MBP | 8-shard | 3.2948 ± (3 seeds) | 3 |
| 8M rows | MBP | 8-shard | 3.2974 | 1 |

AdamW d=576 at 450M tokens (032, 8-shard): 3.3101.

- **Machine effect: none** (3.3450 vs 3.3440). **Repetition cost the recipe 0.042 nats** at d=576 with 197M tokens drawn from a 237M-token set (random windows, ~0.83 nominal passes), vs 0.009 for AdamW at 1.7 passes (031). The 1.6B-value tables memorize training n-grams, so repeated data erodes them far faster than it erodes a dense model. **Caveat for the recipe: it needs plentiful unique data.**
- **Corrected d=576 result: ~4.4x vs AdamW** (4M rows, 3 seeds, 8-shard; slightly past AdamW's last d=576 point). 025's 2.86x and 020's d=576 numbers were deflated by repetition. With this, the speedup does **not** shrink with size: ~3.4x (d=256, 2-shard, 22M tokens, little repetition), ~4.1–4.3x (d=384), ~4.4x (d=576).
- Same-machine 2M → 4M at d=576 is −0.008, like d=384; 8M adds nothing. Table size saturates at ~4M rows at both widths for these token budgets.
- d=384 at 50M tokens on the 2-shard set likely lost a little too (033's 8-shard repro was 0.006 lower). 036 reruns the main d=384 and d=256 cells on the 8-shard set.

## 2027-01-02 — 040 + 042: headline cells on the 8-shard set — the speedup does grow with training length

040 (MacBook Pro): d=256 recipe seeds 0–2 and the d=384 recipe at 100M tokens, 8-shard set. 042 (Mac mini): d=256 AdamW at 88M (3.8303) and 176M (3.7414) tokens, 8-shard. AdamW curves now come from 8-shard runs wherever they exist (036 d=384 12M–200M and d=576 56M/112M; 031 400M/800M; 032 d=576 450M; 042); AdamW itself is 0.002–0.010 nats better on the 8-shard set. Analysis `harness/analyze_040.py`; "envelope" = the fewest FLOPs any measured AdamW size (d=256/384/576) needs for that loss.

| recipe cell | loss | **vs best-size AdamW** | vs same-size AdamW | seeds |
|---|---|---|---|---|
| d=256 | 3.7910 ± 0.0092 | **4.79x** | 5.38x | 3 |
| d=384, 50M tokens | 3.5344 | **3.94x** | 3.94x | 1 (036 adds 2) |
| d=384, 100M tokens | 3.3991 | **4.98x** | 7.99x | 1 |
| d=384, 100M tokens, 2-shard set (029) | 3.4387 | 3.84x | 4.93x | 1 |
| d=576 | 3.2948 ± 0.0024 | beyond all AdamW runs | 4.39x | 3 |

- **Correction to 031:** the "flat ~4.1x with training length" conclusion rested on 029's 100M-token recipe run, which used the 2-shard set; repetition cost it 0.040 nats (3.4387 vs 3.3991). On unrepeated data the speedup against the best-size AdamW **grows from ~3.9x at 50M tokens to ~5.0x at 100M**. The fixed-size overtraining effect from 031 is real too: same-size numbers (8.0x) still overstate.
- d=384 at 50M is one seed (3.5344, vs 3.5405 ± 0.0032 on the 2-shard set); 036's seeds 1–2 will settle it.

## 2027-01-02 — 035: fine-grained MoE with a working router — about parity with dense at this scale

d=384 × 6, 25M tokens, AdamW only, 2-shard set (same as the 026 curve it is scored against; ~0.1 passes, no repetition issue). `--moe X,G`: routed FFN params X = 4x dense in 4G experts of width 4d/G, top-G token-choice routing, so active FLOPs match dense (+ router, +1%). 1 seed per cell. Analysis `harness/analyze_035.py`, results `runs/035/RESULTS.txt`.

| cell | LR | loss | vs tuned dense AdamW | max/mean load |
|---|---|---|---|---|
| dense (026) | 7.5e-4 | 4.0518 | 1.00x | |
| G=1 (4 experts, top-1) | 7.5e-4 | 4.1886 | 0.75x | 1.01 |
| G=4 | 7.5e-4 | 4.0408 | 1.03x | 1.02 |
| G=16 | 7.5e-4 | 4.0390 | 1.03x | 1.03 |
| G=64 (256 experts) | 7.5e-4 | 4.0548 | 0.96x | 1.05 |
| G=16 | 1.5e-3 | **4.0246** | **1.07x** | 1.04 |
| G=16 | 3.75e-4 | 4.1262 | 0.85x | 1.03 |

- **Router bugs, fixed.** The first pilot (branch `moe-expert-sweep`) renormalised sigmoid gates over the chosen experts, so at G=1 the gate was identically 1 and the router got no gradient (G=1 lost 0.43 nats); its 1e-3 balancing step also left experts unused early. A first fix divided by a *detached* gate sum: its biased gradient grew the router logits without bound, and with a 0.03 balancing step the bias spread reached ~9 and churned routing; gradient norm went 0.6 → 5,600 at ~2.4k steps and G=1/G=4 diverged (logs in `/Volumes/KINGSTON/scratch/035-detached-gate`). Now: true gradients (DeepSeek-V3 sigmoid renormalised for G≥2, Switch E·softmax for G=1), bias re-centred each step at 0.01. Gradient norms match dense (~0.46 vs 0.52) and every cell balances to max/mean ≤1.05 with no dead experts.
- **MoE is about parity with dense here**: 1.03x at G=4/16 at the dense LR, 1.07x with 2x the LR. Seed sd is ~0.009 nats (log 007), so only G=1 (worse) and the LR effect are clearly outside noise. This is at the bottom of Ling's predicted 1.1–1.5x at ~2e15 FLOPs (`notes/frontier/sparsity.md`), and consistent with Abnar et al. (dense near-optimal below ~500M total params).
- **MoE wants a higher LR than dense** (loss still falling at 1.5e-3; dense's optimum is 7.5e-4), as Tian et al. 2609.08690 predict. The optimum may be above 1.5e-3.
- Granularity: G=4 ≈ G=16 > G=64 ≫ G=1. Too fine (experts of width 24) hurts at this size.
- Wall-clock is not comparable: experts are computed dense-then-masked (~2.2x dense seconds per step on MPS).
- **Next:** a frontier-like baseline for the stack is MoE (G=4–16, probably plus a shared expert) + Muon, LR swept per cell with more than one seed. At this scale MoE itself adds little, so the question it answers is whether the table levers keep their gain on top of it.

## 2027-01-02 — 036 seeds + d=576 AdamW at 225M: headline settled, and a correction to 040

036 (other session) finished: d=384 recipe seeds 1–2 on the 8-shard set (3.5285, 3.5167) and AdamW d=576 at 225M tokens (3.3926). Re-scored with `harness/analyze_040.py`:

| recipe cell (8-shard set) | loss | vs best-size AdamW | seeds |
|---|---|---|---|
| d=256 | 3.7910 ± 0.0092 | **4.79x** | 3 |
| d=384, 50M tokens | 3.5265 ± 0.0090 | **4.22x** | 3 |
| d=384, 100M tokens | 3.3991 | **4.37x** | 1 |
| d=576 | 3.2948 ± 0.0024 | ≥4.51x (same-size; beyond the largest AdamW run) | 3 |

- **Correction to 040:** its 4.98x at 100M tokens interpolated the d=576 AdamW curve across a 112M → 450M gap, which overstated AdamW's cost there. With the 225M point the 100M-token speedup is 4.37x. The speedup grows only slightly with training length (4.22x → 4.37x), not to ~5x.
- **Headline: 4.2–4.8x fewer FLOPs than the best AdamW of any tested size, at all three sizes, 3 seeds each**, on unrepeated data.
- Lesson: an envelope interpolated across a wide gap can be as misleading as an extrapolated one. Score only against AdamW points that bracket the method's loss closely.

## 2027-01-03 — 044: fine-grained MoE inside the full recipe hurts at d=384

The recipe (d=384, 50M tokens, 4M-row tables, 8-shard set) with its dense FFN swapped for `--moe 4,G` (4x routed FFN params, active FLOPs matched, +1% router). Mac mini, one job at a time, 1 seed per cell. Analysis `harness/analyze_044.py`, results `runs/044/RESULTS.txt`.

| cell | Muon LR | loss | Δ vs recipe | vs best d=384 AdamW (8-shard) |
|---|---|---|---|---|
| recipe-ref | 0.01 | 3.5311 | | 4.05x |
| + MoE G=4 | 0.01 | 3.5482 | +0.017 | 3.62x |
| + MoE G=16 | 0.01 | 3.5515 | +0.020 | 3.52x |
| + MoE G=16 | 0.02 | 3.5643 | +0.033 | 3.26x |

- recipe-ref reproduces 033's MBP run (3.5344) and 036's seeds (recipe sd ~0.003), so the MoE costs of 0.017–0.033 nats are well outside seed noise even at one seed.
- **MoE does not stack with the recipe here.** Alone (035, AdamW, 25M tokens) it was ~parity to 1.07x; inside the recipe it costs ~0.12–0.2x of the speedup. Routing balanced fine (max/mean load ≤1.06).
- **Higher Muon LR makes it worse,** the opposite of 035's AdamW finding. Per-expert orthogonalisation already gives each expert a full-size update on its small slice of tokens; a lower expert LR (or Muon's update scaled to expert width) is the untested direction.
- Candidate explanations, none tested: (a) overlap with the tables: both add cheap parameters at near-zero FLOPs, and Over-tokenized's gain shrank on an MoE base (`notes/frontier/sparsity.md`); (b) experts see 1/X of the tokens in a 50M-token run, so each is undertrained; (c) the tst phase routes 4-token mean embeddings, whose routing may not transfer to single tokens (recipe-ref and the MoE cells diverge after the tst phase ends: 4.10 vs 4.14–4.16 at step 4000).
- Consequence for the 10x goal: at this scale MoE is not a lever to add. The frontier question (do the tables survive an MoE base) needs MoE to win on its own first, i.e. larger compute; at Mac budgets the honest answer is "MoE ≈ dense, and it interferes with the stack".
