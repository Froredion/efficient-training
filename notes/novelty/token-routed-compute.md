# Novelty check: learning-signal-routed compute in pretraining

Date: 2026-12-21. Question: is "route easy tokens past the expensive layers in forward and backward during pretraining, with routing set by a training-time learning-signal estimate rather than a learned router, gathered into dense smaller matmuls, full model at inference" already published?

Evidence tags, as in `notes/backward-prior-art.md`:
- **[V]**: I opened the source page (arXiv abstract, ar5iv/HTML full text) during this check and the claim is on it.
- **[S]**: from a search-result extract of the source, not opened.
- **[R]**: recalled, not re-checked.

Coverage: web search (standard and extended) over arXiv, OpenReview, ICLR/ACL/ICCV pages and blogs, plus the Semantic Scholar citation list of Hou et al. 2022 (2024–26 citers). The Semantic Scholar citation lists for random-LTD and MoD, and the arXiv API, were rate-limited, so those two citation trees were covered only through search. A paper that cites them, and that search did not surface, could still exist.

## 1. Verdict: PARTLY CLAIMED

The core mechanism is published. Its first instance was in 2022, for BERT:

- **Hou et al. 2022, "Token Dropping"** already does what this idea describes, for masked-LM BERT. It routes "unimportant" tokens past the middle layers in both forward and backward. Importance is a running-average **loss** (no learned router). The full model is used at fine-tuning and test time.
- **random-LTD (Yao et al. 2022)** brought the same gather/compute/combine scheme to **GPT pretraining**. It measured wall-clock: 25.6% saved at 1.3B. But its selection is random, and the paper argues *against* loss-based selection for causal LMs.
- **MoD (2024)** and its follow-ups cover learned routing.
- **Centrifuge/Collider (2025–26)** and **ESLM (2025)** cover signal-based token selection for the backward pass only.

**What remains unclaimed** is this specific combination:

> Per-position learning-signal routing (an online loss/confidence probe or a stale per-example loss, not per-vocabulary-type loss and not random) for **decoder-only causal-LM pretraining**, skipping middle blocks in forward and backward, full dense model at inference, shown to beat **random-LTD at equal wall-clock** against a tuned, fully decayed baseline.

No paper I found does that. The nearest evidence points the other way:
- random-LTD reports that "directly applying TokenBypass [Hou et al.] to causal-LM leads to severe accuracy degradation" [V].
- Learned or deterministic MoD-style skipping in causal pretraining has produced weak or negative compute-quality results:
  - 2506.21103 found no improvement over dense baselines [V];
  - NAG (2606.16112) matches the baseline only at 20–25% skip [V].

So the open question is real, but the prior on it is unfavorable. The headline goal of 2x+ fewer FLOPs per step at matched quality is beyond every result found. The best measured wall-clock gains for any training-time token skipping in LMs are about 25–35%.

## 2. Closest papers

| # | Paper | What it does | Routing signal | Measured gain | Scale | Quality vs baseline | How it differs from this idea |
|---|---|---|---|---|---|---|---|
| 1 | **Token Dropping for Efficient BERT Pretraining**, Hou et al., ACL 2022 ([arXiv 2203.13240](https://arxiv.org/abs/2203.13240), [ar5iv](https://ar5iv.labs.arxiv.org/html/2203.13240)) | BERT-base: layers 1–5 and 12 see all tokens; layers 6–11 see only "important" tokens; dropped tokens rejoin at the last layer [V] | Running-average MLM loss **keyed by vocabulary item** (token type), not by position; special tokens always kept [V] | 25% pretraining cost. This is an **analytic FLOPs** estimate (50% of tokens dropped in 50% of layers); no separate wall-clock measurement is described [V] | BERT-base/large, TPUv3, 1M steps [V] | Similar GLUE/SQuAD; +0.3% average. Dropping more than 62.5% of tokens hurts [V] | **This is the idea, for MLM encoders.** The differences: loss is per token type rather than per position; encoder, not causal; FLOPs, not wall-clock. Full model at fine-tuning and test [V] |
| 2 | **Revisiting Token Dropping (ScTD)**, Zhong et al. 2023 ([arXiv 2305.15273](https://arxiv.org/abs/2305.15273)) | Adds a semantic-consistency loss to fix the "semantic loss problem" that dropped tokens cause [V] | Same as Hou et al. | "Up to 57%" pretraining time saved [V] | BERT (sizes [R]) | +1.56% over vanilla token dropping on 12 tasks [V]; says vanilla gains are "limited and unstable" [S] | Shows the train-time representation drift is the main failure mode. Still encoder-only |
| 3 | **random-LTD**, Yao et al. 2022 ([arXiv 2211.11586](https://arxiv.org/abs/2211.11586), [ar5iv](https://ar5iv.labs.arxiv.org/html/2211.11586)); part of DeepSpeed Data Efficiency ([arXiv 2212.03597](https://arxiv.org/abs/2212.03597)) | Every middle layer processes a random subset of tokens via `gather` → layer on a shorter dense sequence → `combine` [V]. The kept length grows linearly (MSLG) to full by 210B of 300B tokens [V] | **Random**, re-drawn per layer. Rejects loss/frequency metrics: they make "the dropped token ... the same for different layers"; and "directly applying TokenBypass to causal-LM leads to severe accuracy degradation" [V] | GPT-3 1.3B: 33.3% LayerToken saving, **25.6% wall-clock**. 350M: 14.3% wall-clock [V] | 350M, 1.3B; 300B Pile tokens; 64 A100 [V] | 1.3B zero-shot 42.5 vs 42.7; 350M 38.9 vs 38.6 [V] | **Closest causal-LM precedent, with real wall-clock.** Already has the dense-gather implementation. Differs only in using random selection rather than learning-signal routing. **It is the baseline this idea must beat** |
| 4 | **Mixture-of-Depths**, Raposo et al. 2024 ([arXiv 2404.02258](https://arxiv.org/abs/2404.02258)) | Top-k routing per block; 12.5% capacity, every other block [V] | **Learned** router (plus an auxiliary predictor for causal sampling) | Best config "steps 66% faster" than the isoFLOP-optimal baseline at 220M; "upwards of 50% faster" sampling [V] | 60M–3B [V] | Matches or slightly beats isoFLOP baseline [V]. **Random routing performs "drastically worse"** [V] | Learned router; routing kept at inference. Independent reproductions are unresolved (open repro issues, no official code) [S] |
| 5 | **TREAD**, Krause et al., ICCV 2025 ([arXiv 2501.04765](https://arxiv.org/abs/2501.04765)) | Randomly selected tokens skip intermediate layers and re-enter deeper; no extra parameters [V] | Random | 14x faster convergence than DiT at 400K iterations; 37x vs DiT's best at 7M [V] | DiT / SSM image diffusion | FID 2.09 (guided) [V] | Diffusion, not LM; random. Shows train-only routing with dense inference can give large convergence gains in a different regime |
| 6 | **Centrifuge** (earlier "Collider"), ICLR 2026 ([arXiv 2502.00340](https://arxiv.org/abs/2502.00340), [ICLR page](https://iclr.cc/virtual/2026/poster/10008281)) | Filters inconsequential tokens' activations through all layers' **backward**, including the attention backward kernel; turns sparse GEMM into smaller dense GEMM [V] | Token-filtering score (Rho-1-style) [R] | 50% filtered: backward −49.9%, **end-to-end −34.7%** [V]. Collider at 40%: end-to-end −22.0% [S] | 1.1B–40B [V] | "Up to 26.6%" better than standard training (filtering's data-selection benefit) [V] | Backward only; the forward still runs on all tokens. This idea extends it into the forward pass |
| 7 | **ESLM**, Bal, Cevher, Muehlebach 2025 ([arXiv 2505.19893](https://arxiv.org/abs/2505.19893)) | Online per-batch token selection with a VaR/CVaR threshold on self-supervised loss or entropy [V] | Loss or entropy; no reference model [V] | "Significantly reduces training FLOPs"; no number or wall-clock in the abstract [V] | GPT-2 sizes [V] | Matches or beats perplexity and downstream [V] | Same signal as this idea, but it saves only gradient work: the full forward is still paid |
| 8 | **Don't Drop Dropout**, 2026 ([arXiv 2609.05275](https://arxiv.org/abs/2609.05275)) | Layer dropout (stochastic depth) during pretraining, then early exit / self-speculative decoding [V] | Per-layer, schedule-based (not per-token) [V] | Up to 25% training FLOPs at equal steps; no wall-clock in abstract [V]; up to 1.5x inference speedup [V] | 271M–8.2B, ≤160B tokens, Cerebras [V] | Lower or similar val loss [V] | Not token-adaptive. Shows about 25% depth skipping is roughly the free regime at scale |
| 9 | **A-MoD**, Gadhikar et al., ICLR 2025 workshop ([arXiv 2412.20875](https://arxiv.org/abs/2412.20875)) | MoD routing from the previous layer's attention map; no router parameters [S] | Non-learned heuristic (attention received) | Up to 2x faster transfer-learning convergence [S] | ViT / ImageNet [S] | +2% vs standard MoD routing [S] | Non-learned routing exists, but the signal is attention, not learning signal; vision; routing kept at inference |
| 10 | Negative and limiting evidence for causal-LM depth skipping: **Learning to Skip the Middle Layers** ([arXiv 2506.21103](https://arxiv.org/abs/2506.21103)); **NAG / norm-agnostic MoD** ([arXiv 2606.16112](https://arxiv.org/abs/2606.16112)); **Kaddour et al., No Train No Gain** ([arXiv 2307.06440](https://arxiv.org/abs/2307.06440)) | Learned gate that skips a symmetric middle span; NAG residuals make MoD viable in pretraining | Learned | 2506.21103: "does not achieve improvements" in CE-vs-FLOPs over dense [V]. NAG: 20–25% MoD matches full depth at equal compute [V]. Kaddour: layer dropping, selective backprop and RHO-loss gains vanish against a fully decayed LR [V] | small to mid | n/a | These set the bar: the gain must hold against a tuned, decayed baseline in wall-clock |

Also relevant, less close:
- **MoR** ([arXiv 2507.10524](https://arxiv.org/abs/2507.10524)): learned per-token recursion depth at 135M–1.7B; better perplexity at equal FLOPs; higher throughput [V].
- **Learning to Skip for LM** ([arXiv 2311.15436](https://arxiv.org/abs/2311.15436)): learned binary per-token router [V].
- **LayerSkip** (ACL 2024): layer dropout plus early-exit loss [R].
- **Rho-1** ([arXiv 2404.07965](https://arxiv.org/abs/2404.07965)): reference-model token selection for the loss only [V].
- **SPRINT** ([arXiv 2510.21986](https://arxiv.org/abs/2510.21986)): 75% token dropping for DiT training, then a short full-token fine-tune to close the train/inference gap [S].

## 3. Realistic ceiling

**FLOP arithmetic.**
- Suppose a fraction `f` of the depth (excluding the first and last few layers) processes only a fraction `k` of tokens. The saving is then roughly `f·(1−k)` of layer FLOPs. The LM head and embeddings are unchanged.
- Hou-style settings (f≈0.5, k=0.5) give 25%.
- random-LTD's average over its schedule gives 33% of LayerTokens, which became 25.6% wall-clock at 1.3B.
- **2x (50% saved) needs about f≈0.8, k≈0.35 throughout training.** That is past Hou's 62.5%-drop cliff and past the ~25% depth-skip range where NAG and Don't Drop Dropout find quality free.
- Realistic target: **1.3–1.5x wall-clock** at matched quality.

**Why learning-signal routing could still add something.** Our measurement says that by mid-training ~25% of tokens carry half the weight-gradient signal. Applied to the middle layers, signal-based top-k keeps more gradient signal than random-LTD at the same `k`. The most plausible novel contribution is therefore "same savings as random-LTD with less quality loss", or "a higher drop rate at equal quality". 2x per step is not a plausible result.

**Main risks, in order of severity:**
1. **Context starvation in causal attention.** In a decoder, an easy token that skips a layer also disappears as a key/value for every later hard token in that layer. random-LTD drops tokens from attention too, and it says Hou-style fixed-token bypass severely degraded causal LMs [V]. Loss-based routing makes this worse than random: the same easy tokens (function words, copies) get dropped in every middle layer and every step, so those layers never learn to use them as context. Mitigations:
   - keep K/V for skipped tokens from their last computed layer (a "carry" representation);
   - re-randomize part of the selection per layer.
2. **Train/inference mismatch.** The middle layers are trained on partial, non-contiguous sequences but run at inference on full ones. ScTD calls this the "semantic loss problem" [V]. random-LTD needs MSLG, which returns to full length by 70% of training [V], and that schedule eats into the savings. Hou sees no need for a second stage only in the MLM setting [V].
3. **Signal availability.** LLM pretraining is about one epoch, so there is no "previous epoch loss" per position. The options are each costly or weak:
   - Per-type loss (Hou) is a weak proxy.
   - An early-layer probe costs a full `d×V` unembedding on every token at that layer. At small scale that is comparable to a whole MLP block, and it can erase the saving unless the probe uses a sampled or low-rank vocabulary.
   - Confidence from the previous step's forward is stale by one step but free. It is worth testing first.
4. **Low loss is not low signal for middle layers.** Our ~25%/50% figure is for weight-gradient norm in aggregate. A token can have low output loss and still carry useful gradient for intermediate features, for example as an attention source. Measure per-layer gradient concentration before committing.
5. **Weak baseline.** Kaddour et al. showed that gains of this kind vanish against a fully decayed LR [V]. The comparison must be wall-clock-to-target against a tuned dense run **and against random-LTD**. Beating dense alone is already published.
6. **Systems overhead.** Gather/scatter, top-k and variable-length attention add overhead: random-LTD's 33% FLOPs became 25.6% wall-clock at 1.3B and 14.3% at 350M [V]. At small GPT scale the overhead share is largest, so expect worse FLOP-to-time conversion in this repo's harness than at 1B+.

## 4. What a publishable result would need

- Causal-LM pretraining, ≥350M parameters, wall-clock to a target loss.
- Three-way comparison at equal drop schedule: dense (tuned, decayed) vs random-LTD vs signal-routed.
- An ablation on how skipped tokens are handled in attention (dropped vs carried K/V).
- Downstream evaluation with the full model, so the train/inference gap is measured, not assumed.
