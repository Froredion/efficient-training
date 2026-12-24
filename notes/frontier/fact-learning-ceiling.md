# Ceiling for faster fact learning: what 10x fewer exposures per fact buys in pretraining compute

Written 2026-12-24. Builds on [`sparsity.md`](sparsity.md) §2 (memory and lookup layers) and [`data.md`](data.md) (fact learning is exposure-bound, rephrasing). It does not repeat them. Low-precision methods are excluded.

**Question.** A method makes an LM retain a fact in k-fold fewer exposures (k ≈ 10; today about 100–1000 exposures per fact). At equal validation loss, in the compute-bound regime (about 20+ tokens/param, single epoch), how many times fewer training FLOPs does it need? The repo's bar is 2x or more, preferably holding or growing with scale.

**Tags.** **[V]** means read in the paper body this session (full HTML or PDF text, sometimes through a fetch tool's extraction). **[S]** means abstract, search snippet or secondary summary only. **[R]** means recalled, or my own inference, labelled "my reading". **(calc)** means my arithmetic, shown in §4. Numbers marked "[V per sparsity.md]" were verified in that note, not re-read here.

---

## 0. Bottom line

- **Best-estimate ceiling: about 1.2–1.8x compute-to-equal-loss, with a central value of about 1.4x.** Reaching 2x needs both of these at once: (a) at least about 35% of the reducible loss sits in fact-like, exposure-bound tail items, and (b) the method's full 10x reaches that loss, unblocked by the parameter-capacity limit on storage. The evidence points to under 25% for (a) and to capacity blocking much of (b) at compute-optimal allocation. (calc, §4)
- **Why it is not 10x.** A 10x acquisition gain that applied to *every* token would be worth exactly 10x compute (§4.1). It is not "less than m"; that only happens at a frozen allocation (7.1x) or under partial coverage. The discount comes entirely from coverage: what share of the loss is fact-like, and how much of the speed-up survives the 1–2 bits/param storage ceiling.
- **The empirical bracket agrees.** Methods that make fact storage *cheaper* (memory layers, n-gram tables, COUNT) get about 1.5–2.3x on loss-matched compute, and Memory+ about 2–4x on a QA-heavy reading [V per sparsity.md]. Read through the same formula, those results imply a "storage-relievable" share of only about 7–19% of reducible loss (§4.3).
- **Scale trend: flat to mildly rising (my reading).** A uniform data multiplier is scale-invariant under Chinchilla (§4.1), so the trend comes from how the fact share f changes with compute. Rare-tail loss is where scale helps at small sizes [V]. The remaining reducible loss of large models is plausibly tail-heavy, and the frequency needed to learn a fact rises with tokens/param [S], so the lever is worth more in over-trained runs. The memory-layer analogues are split: RETRO constant, Memory+ shrinking in relative terms, N-gram PLE rising [V / V per sparsity.md].
- **The cheap test (§6):** measure **f**, the share of the loss drop between two compute-optimal Mac checkpoints that comes from tokens whose (context → target) pattern was rare in training and is not copyable from context. If f < 0.25, the ceiling is below 1.6x and the direction fails the 2x bar on loss. If f > 0.35 and rising from 5M to 25M, it is worth building.

---

## 1. Fact-learning and capacity numbers

| Source | Finding | Tag |
|---|---|---|
| Allen-Zhu & Li, Physics of LMs 3.3 ([2404.05405](https://arxiv.org/html/2404.05405)) | About **2 bits/param at 1000 exposures**, also at int8. At **100 exposures, about 1 bit/param**: "a capacity loss of no more than 2x." Capacity is linear in params (P ≥ B/1.8 suffices for B bits) | [V] |
| same, Result 10 | With **7/8 junk data** and useful data at 100 exposures, capacity falls **20x**. At 300 / 600 / 1000 exposures the loss is 3x / 1.5x / 1.3x. A domain-name prefix token (Result 12) cuts the 100-exposure loss to 2x | [V] |
| same, Results 6, 9 | Gated MLP (LLaMA/Mistral) up to 1.3x worse than GPT-2 at 100 exposures. MoE with 32 experts loses 1.3x (1000 exp.) and 1.5x (100 exp.) | [V] |
| Lu et al., fact-memorization scaling ([2406.15720](https://arxiv.org/html/2406.15720)) | Fact capacity is linear in model size and saturates in epochs as C* − α·exp(−β·epoch). Almost nothing is memorized below about 35 epochs; it saturates near 1000. Memorizing all ~15B Wikidata triples needs about 1000B non-embedding params for 100 epochs | [V] |
| Injected-knowledge law ([2612.10204](https://arxiv.org/abs/2612.10204)) | Accuracy is a Gompertz sigmoid in log(occurrence frequency). The **threshold frequency grows with tokens/param**. Fit up to 8B / 500B tokens, validated at 14B / 1T | [S] |
| Kandpal et al. ([2211.08411](https://arxiv.org/abs/2211.08411)) | QA accuracy tracks relevant-document count, causally. Matching common-question accuracy on rare questions needs models "many orders of magnitude" larger | [S] |
| Roberts et al., knowledge vs reasoning ([2503.10061](https://arxiv.org/abs/2503.10061)) | Knowledge QA is **capacity-hungry**: its compute-optimal parameter count is larger than code's, which is data-hungry. Validation-set skill mix moves the optimal N by about 50% | [S] |

**What this implies (my reading) [R].**
1. A "10x fewer exposures" method moves a fact from the 100-exposure regime to the 1000-exposure regime. On clean data that is worth only **about 2x in stored bits per parameter**, because 2 bits/param is a hard ceiling. That is a 2x *parameter-efficiency* multiplier on the fact component, not 10x.
2. Real web text resembles Allen-Zhu's junk-heavy setting: any given fact is a sliver of the stream. There, 100 → 1000 exposures moves capacity from 1/20 to 1/1.3 of the ceiling, **about 15x**. So the effective multiplier r on the fact component lies **between about 2 (capacity-bound) and about k = 10 (exposure-bound)**, depending on how close a compute-optimal model is to its storage ceiling. Roberts' "capacity-hungry" result suggests the loss-optimal allocation leaves knowledge capacity-limited, which pulls r toward the low end.
3. Exposure thresholds rising with tokens/param [S] means the lever is worth more for over-trained models (frontier runs at 100+ tokens/param) than at Chinchilla's 20.

## 2. How much of the loss is fact-like? Loss decomposition evidence

| Source | Finding | Tag |
|---|---|---|
| Michaud et al., quantization model ([2303.13506](https://arxiv.org/abs/2303.13506)) | Quanta used with Zipf frequency p_k ∝ k^−(α+1). α_N = α, and α_D = α_S = α/(α+1). Pythia α_N ≈ **0.083** (first six models; 0.076 in Kaplan). Expected quanta rank-frequency slope −1.08; measured QDG cluster slope ≈ −1.24, ±0.2 or worse. Near-zero-loss tokens are "by far the most common" but "do not contribute much mass to the mean loss", which is dominated by tokens at 5–10 bits. Most natural-language tokens are **polygenic** (gradual scaling); a few are monogenic (a sharp drop at one scale). The data law assumes τ examples are needed to learn a quantum: n ∝ (D/τ)^(1/(α+1)) | [V] |
| Vocabulary frequency imbalance, Pythia on Paloma ([2508.15390](https://arxiv.org/html/2508.15390v2)) | Top-2,500 frequent words' share of total loss: **about 48% at 160M, about 70% at 1B and 6.9B**. Global CE 4.32 / 2.51 / 2.26 nats. Rare-token loss share shrinks with scale. Bigger vocabularies cut loss almost only on frequent words (rare-tail loss rises 11.18 → 13.40 nats from 24K to 196K vocab) | [V] (approximate "~" shares in text; figure not read) |
| same, (calc) | Splitting total loss by those shares: frequent 2.07 → 1.76 → 1.58 nats, rare 2.25 → 0.75 → 0.68. **160M → 1B: about 83% of the loss drop is on rare words. 1B → 6.9B: about 70% on frequent words.** The second split is fragile: it rests on two "~70%" values | (calc) |
| Rho-1 ([2404.07965](https://arxiv.org/html/2404.07965)), TinyLlama-1B continued pretraining on math | Only **26%** of tokens show notable loss reduction (H→L); 51% L→L, 11% H→H, 12% L→H | [V] |
| Chang et al., learning curves ([2308.15419](https://arxiv.org/abs/2308.15419)) | Frequent tokens are learned earlier, reach lower final surprisal, vary less across runs, and are forgotten less | [S] |
| Oh & Schuler ([2402.02255](https://arxiv.org/abs/2402.02255)) | All Pythia sizes first learn frequent tokens (≤256 steps), then rare ones; larger models predict rare words better, partly through context use | [S] |
| Belrose et al. ([2402.04362](https://arxiv.org/abs/2402.04362)) | Networks learn low-order statistics (unigram/bigram) first | [S] |

**What this implies (my reading) [R].**
- "Rare tokens" are not "facts". Most rare-word loss is content words predictable from context and structure (morphology, topic, in-context copying). Fact recall, the part a better memorizer would fix, is the subset that is predictable neither from local structure nor from context: entity attributes, dates, numbers, names that follow a cue. A guess: **a third to a half of rare-token reducible loss is fact-like**.
- The level of reducible loss matters, not total loss. With Chinchilla's E ≈ 1.69 nats [R], a 1B model's reducible loss is about 0.6–0.8 nats. If rare words carry about 30% of total loss at 1B–7B and a large part of that is irreducible (genuinely unpredictable names), the fact-like share of *reducible* loss comes out at **roughly 10–30%**. That is my central range for f, and the quantity §6 measures.
- The quanta model allows a more aggressive reading: *all* reducible loss is tail quanta waiting for τ exposures. If the method cut τ for every quantum, skills included, the gain would be k-fold (§4.1). But the question is about facts, and Rho-1 / Michaud show the loss mass is spread over many polygenic tokens, not concentrated in single-fact lookups.

## 3. Memory-augmented models: what cheaper fact storage bought

From [`sparsity.md`](sparsity.md) §2, not repeated in full:

| Method | Compute-to-equal-loss / equivalence | Scale trend | Tag |
|---|---|---|---|
| Memory Layers at Scale (Memory+) | "between dense models with 2x to 4x more compute" (QA-weighted). TriviaQA gap about 10–12 F1 from 134M to 1.3B. 8B MMLU gain +8.8 at 200B tokens, **+3.4 at 1T** | relative shrinks; absolute holds | [V per sparsity.md] |
| N-gram PLE | 1.53x → 1.62x (2x params), 1.97x → 2.31x (larger tables), 299M → 1B | **rises** | [V per sparsity.md] |
| COUNT (n-gram counts, no learned params) | ≈ 57% more compute, at 1B | one size | [V per sparsity.md] |
| Engram | loss 1.7248 → 1.7109 at 6e20 (−0.8%) | none measured | [V per sparsity.md] |
| This repo, run 007 (hashed bigram table, ~50M scale) | **1.01x** alone; 1.64x with Muon (Muon alone 1.58x) | n/a | [V] (`runs/007/RESULTS.txt`) |
| RETRO ([2112.04426](https://arxiv.org/html/2112.04426)) | Gain "comparable to multiplying the parametric model size by ~10x", "remains constant with model scale" 172M → 7.5B. Grows with retrieval DB size (Wikitext103 test ppl 22.96 → 18.97 with 4B-token Wikipedia DB; → 3.92 with 1.8T MassiveText, "partly due to leakage"). Wins at all leakage levels down to 12.5% overlap; "only a modest fraction" of gains is leakage | **constant** | [V] |

**Translating RETRO (calc).** At RETRO's 7B / 419B-token allocation, 10x params at fixed tokens is worth **about 6x** compute against a same-allocation baseline (§4.2). RETRO is the closest real thing to "facts free at zero exposures with unlimited storage". But its gains are inflated by leakage, depend on a 1.7T-token retrieval store, and count retrieval as free. So **about 6x is an upper bracket for fact-related loss**, and the 1.5–2.3x learned-memory results are the realistic bracket.

## 4. Arithmetic

Chinchilla Approach-3 fit [R]: L(N, D) = E + A·N^−a + B·D^−b, with E = 1.69, A = 406.4, B = 410.7, a = 0.34, b = 0.28, and C = 6ND. (This fit's optimal D/N drifts from 20 at 1e17 FLOPs to 120 at 1e25; Epoch's refit stays near 20. None of the ratios below depend on that.)

### 4.1 A data multiplier m is exactly m in compute when allocation is re-optimized

If every token counts as m tokens:
L_method(C) = min_N [A·N^−a + B·(m·C/6N)^−b] = L_baseline(m·C).
So the method at compute C equals the baseline at mC: **c = m exactly**, at every scale, by substitution.

The same holds for a parameter-efficiency multiplier p (N_eff = pN): c = p.

Closed form: L* − E ∝ A^(b/(a+b)) · B^(a/(a+b)) · C^(−ab/(a+b)). Replacing B by B·m^−b scales the reducible loss by m^(−ab/(a+b)), which is what compute mC gives. The compute exponent is **γ_C = ab/(a+b) = 0.1535**. At the optimum the data term is **a/(a+b) = 55%** of reducible loss (from a·A·N^−a = b·B·D^−b).

The brief's "a data multiplier m translates to less than m in compute" is true only in two cases:
- **Frozen allocation.** Train at the baseline's (N₀, D₀) and count tokens as m·D₀. Computed numerically at 1e17, 1e21 and 1e25 FLOPs (scale-invariant): **m = 2 → c = 1.94; m = 10 → c = 7.14** (calc). The method should re-optimize: it wants a bigger N, since it saturates data faster.
- **Partial coverage.** The multiplier applies to only part of the loss (§4.2). This is the binding case.

In the quanta model the same holds: N = C_q·n and D = τ·n^(α+1), so C ∝ τ·n^(α+2), and cutting τ k-fold for all quanta is exactly a k-fold compute gain.

### 4.2 Partial coverage: fact share f, effective multiplier r

Model the reducible loss as (1 − f) structure + f fact-like. The fact component gets an effective resource multiplier r, in data or in capacity, whichever binds (§1: r between about 2 and k). Assume the component's compute exponent is γ_f:

**c = [(1 − f) + f·r^(−γ_f)]^(−1/γ_C)**

With γ_f = γ_C = 0.1535 (calc):

| f \ r | 2 | 4 | 10 | ∞ |
|---|---|---|---|---|
| 0.10 | 1.07 | 1.13 | 1.22 | 1.93 |
| 0.20 | 1.14 | 1.29 | 1.49 | 4.0 |
| 0.30 | 1.22 | 1.47 | 1.84 | 9.1 |
| 0.35 | 1.26 | 1.57 | **2.05** | 14 |
| 0.50 | 1.40 | 1.93 | 2.86 | 70 |

Two worked examples:
- f = 0.3, r = 10: 10^−0.1535 = 0.702, so 0.7 + 0.3 × 0.702 = 0.911, and c = 0.911^(−6.51) = e^(6.51 × 0.0935) = 1.84.
- f = 0.3, r = 10, with the fact tail scaling more slowly (γ_f = α/(α+1) ≈ 0.077, Michaud's single-epoch data exponent): 10^−0.077 = 0.838, so 0.7 + 0.251 = 0.951, and c = e^(6.51 × 0.050) = **1.39**. A heavier, slower tail cuts the gain further.

The ∞ column is the "facts are free" limit: (1 − f)^(−1/γ_C).

### 4.3 Inverting the memory-layer results

If a memory method fully relieved the fact component, its c would satisfy c = (1 − f)^(−1/γ_C), so f = 1 − c^(−γ_C):

| Observed c | Implied f |
|---|---|
| COUNT 1.57x | 0.067 |
| 2.0x | 0.101 |
| N-gram PLE 2.31x | 0.121 |
| Memory+ 4x (upper, QA-weighted) | 0.192 |

These memories do not fully relieve storage, since they are still learned by gradient and still exposure-limited. That makes these values *lower bounds* on the storage-relievable share. But n-gram tables also capture local syntax, not just facts, which pushes the other way. Taken together with §2, **f ≈ 0.1–0.25** is my central range.

### 4.4 Putting it together

- f ≈ 0.1–0.25 and r ≈ 2–10 give **c ≈ 1.07–1.6**.
- The plausible core (f ≈ 0.2, r ≈ 4–10, γ_f ≈ 0.08–0.15) gives **about 1.2–1.5x**.
- An optimistic corner (f = 0.35, r = 10, equal exponents) gives 2.05x.

## 5. Ceiling, assumptions, scale

**Ceiling: 1.2–1.8x compute-to-equal-validation-loss (central about 1.4x). 2x or more only in the optimistic corner. Under 1.1x if facts are capacity-bound (r ≈ 2) and f ≈ 0.1.**

The gain on knowledge benchmarks (TriviaQA, SimpleQA-style probes) would be much larger than on loss. Memory+ and Kimi's rephrasing [V per sparsity.md / data.md] show large QA gains alongside modest loss gains. If the repo's bar is loss-matched FLOPs, this direction is marginal. If it is knowledge-matched FLOPs, it could clear 2x.

**Hinges on:**
1. **f**, the fact-like share of reducible loss, and of its *decrease* near the target. This is the dominant uncertainty.
2. **r**, whether faster acquisition is blocked by storage capacity. Allen-Zhu's 2 bits/param ceiling caps r at about 2 for clean, capacity-saturated data. Junk-diluted web data could allow up to about k.
3. **γ_f**, the fact tail's own scaling exponent. A heavier Zipf tail (Michaud α ≈ 0.08) gives less per unit r.
4. That the method's 10x applies only to facts. If it also cut exposures-to-learn for skill quanta, c → k (§4.1).
5. That the Chinchilla separable form holds and the method re-optimizes allocation. A frozen allocation costs about 30% at m = 10.

**Scale trend: flat to mildly growing (my reading) [R].**
- *For growth.* A uniform multiplier is scale-invariant (§4.1), so only f(C) and r(C) move it. As frequent structure saturates, the remaining reducible loss shifts to the tail: 160M → 1B, about 83% of the drop was rare words (calc from [V]), and Kandpal finds the long tail needs "orders of magnitude" more scale [S]. The occurrence threshold rises with tokens/param [S], which helps over-trained frontier runs.
- *Against.* The 1B → 6.9B split leans to frequent words (fragile), Memory+'s relative gain shrinks with size and training length, and RETRO is constant.
- *Net.* f probably holds or rises slowly. That is not enough to turn about 1.4x into 2x before the frontier.

## 6. Cheap Mac-scale measurement that pins down f

**Goal.** Measure f directly as a share of the loss *drop* between compute-optimal checkpoints, split by whether each target is (i) frequent-pattern structure, (ii) in-context copyable, or (iii) a rare, non-copyable, fact-like continuation. Also measure the exposures-to-learn curve, which gives r and τ.

**Setup.** Uses the existing harness (`harness/train2.py`, FineWeb-Edu shards in `data/finewebedu10B-gpt2`) and the 8k BPE retokenization from commit b4b679b, so the head does not dominate FLOPs.
- Three dense models at about 5M, 12M and 25M non-embedding params, each at 20 tokens/param (≈ 100M / 240M / 500M tokens). The largest is ≈ 6 × 25M × 500M = 7.5e16 FLOPs, a few hours on 16 GB Apple silicon; checkpoint memory is trivial.
- Save checkpoints at 25%, 50% and 100% of tokens.
- Score a fixed held-out set of about 5M tokens from `finewebedu_val_000000.bin`, storing per-token loss for every checkpoint.

**Labels per held-out target position.** All are cheap, built from count tables over the training tokens each model actually saw.
1. **Training count of the (last-3-tokens → target) 4-gram**, and of the target unigram. A hashed count table over 500M tokens fits easily in RAM. This gives an exposure count per prediction.
2. **In-context copyable**: the target bigram (prev, target) occurs earlier in the same 1024-token window (induction-style).
3. **Fact-like**: the target is inside a span that starts with a capitalized non-sentence-initial token, or is a digit/number token, or follows a cue (`born in`, `capital of`, `founded`, `is a`), and the 4-gram count is below about 100. Keep the heuristic simple; report its precision on 200 hand-checked samples.

**Quantities.**
- **f̂ = Δloss(fact-like, non-copyable, count < 100) / Δloss(all)**, between the 50% and 100% checkpoints (a local compute doubling), and between the 12M and 25M models at their final checkpoints (a doubling at compute-optimal).
- Also report the level share of reducible loss, estimating E from a fit across the three sizes.
- **Exposure curve**: mean loss versus training count of the 4-gram, bucketed in log₂ counts, at each size. Where it crosses half its count-0 loss gives the empirical exposures-to-learn τ. Whether τ falls with model size answers the question "does scale already make acquisition faster?"
- Plug f̂ and the measured curve slope (as γ_f) into §4.2 with r ∈ {2, 10} to read off the ceiling.

**Decision rule.**
- **f̂ < 0.25 at both sizes:** the loss-matched ceiling is under about 1.6x. Drop this direction for the loss bar, or reframe it to a knowledge-probe bar.
- **f̂ > 0.35, or rising from 5M → 12M → 25M:** the 2x ceiling is in reach and grows with scale. That justifies building a fast-acquisition method and testing it against N-gram PLE / memory layers on the same backbone (sparsity.md Q2).

**Confounds to state.** At 5–25M params, a lot of "rare" loss is still structure that larger models learn, so f̂ at Mac scale probably *underestimates* the frontier f; the slope across the three sizes matters more than the level. 4-gram counts proxy exposures only for local facts; long-range facts (a name tied to an attribute 50 tokens back) are missed. Reporting the in-context-copyable split separately keeps induction gains from being counted as memorization.
