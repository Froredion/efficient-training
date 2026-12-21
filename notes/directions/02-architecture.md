# Direction 02: architecture as an efficiency lever

Question: how much less training compute can architecture buy to reach a given quality, which gains hold up at scale, which ones stack, and where could a small-scale researcher (16 GB Mac, an occasional rented GPU) still find a large unclaimed gain?

Written 2026-12-21.

## Evidence tags

- **[V]**: I opened the source page (arXiv abstract or HTML, the GitHub README) during this review and the number is on it.
- **[R]**: from a search-result snippet or from memory. Probably right, but check it before quoting.

"CEG" means compute-equivalent gain: the factor by which a baseline would need more training compute to match the method's quality. Most papers report something narrower: tokens to equal loss (ignoring any change in FLOPs per token), parameters to equal loss (ignoring FLOPs), or a benchmark delta at fixed tokens. The table says which one each paper reports, because it changes the meaning.

---

## 0. Bottom line

1. **The only established architecture lever above about 2x is sparse MoE, and it is scale-dependent.** Its leverage grows with the compute budget: about 3x at 1e20 FLOPs and 7x or more at 1e22 (the Ling law, and the fine-grained MoE scaling law). At Mac-scale budgets (1e17 to 1e19) it is small, and memory-bound.
2. **Everything else is about 1.1 to 2x each**: hybrid linear attention, Canon/local mixing, gated attention, value residuals, model growth, MTP, superword tokenization. Several of them grow with scale (hybrids, MTP, Canon). Several shrink (growth, n-gram tables). Several are compute-neutral once you count FLOPs rather than parameters (looped/recursive models).
3. **Compounding is mostly assumed, not measured.** The best stacked public record, the modded-nanogpt speedrun, cut tokens to a fixed loss from 10B to under 330M (about 30x) [V]. But that mixes optimizer, schedule, systems and architecture, at one tiny scale. The one controlled study of scale-dependence finds that small-scale innovations other than the Transformer itself and Chinchilla rebalancing add up to **under 10x** at small compute [V].
4. **Headroom.** Realistic from architecture alone, against a modern dense baseline (RoPE, QK-norm, SwiGLU or ReLU², Muon): about **1.5 to 3x at 100M to 1B scale**, and about **5 to 15x at frontier scale**, where most of that is MoE leverage that labs already use (DeepSeek-V3: MoE plus MLA plus MTP). A 10x architecture-only gain at small scale is not supported by anything I found. The plausible routes to "10x" go through methods whose gains *grow* with scale, which a small-scale researcher can measure the slope of but can't demonstrate directly.

---

## 1. Mixture-of-experts

| Source | Claim | Scale | Measure | Tag |
|---|---|---|---|---|
| Krajewski, Ludziejewski et al., "Scaling Laws for Fine-Grained MoE", ICML 2024 ([arXiv 2402.07871](https://arxiv.org/html/2402.07871v1)) | Compute-optimal MoE at 1e20 FLOPs matches a dense model trained with **20x** the compute. Savings exceed **40x** past 1e25. Optimal granularity G (d_ff / d_expert) rises with budget: G = 8 at about 3e18 to G = 64 at about 5e25. G = 1 (experts the size of the FFN) is suboptimal almost everywhere | Trained **129M to 3.7B**. The 1e25 figure is an extrapolation | Loss-matched CEG, extrapolated | [V] |
| Tian et al. (Ant Ling team), "Towards Greater Leverage", ICLR 2026 ([arXiv 2507.17702](https://arxiv.org/abs/2507.17702)) | Defines **efficiency leverage (EL)**. EL is driven mainly by activation ratio and compute budget (power laws). Granularity is a non-linear modifier with an optimum around 8 to 12. Ling-mini-beta (0.85B active) matched a 6.1B dense model on the same 1T tokens with **over 7x** less compute. Optimal shared-expert share falls from 16.7% (≤1e20) to 8.3% (>1e20) | 300+ models up to 28B total | Loss/benchmark-matched CEG, validated at about 1e22 | [V] |
| My rough evaluation of their EL formula at 3.1% activation, G = 12 (done by the fetch tool, log base uncertain) | About **3.4x at 1e20**, about 5.4x at 1e22 | — | Approximate | [R] |
| DeepSeekMoE, ACL 2024 ([arXiv 2401.06066](https://arxiv.org/abs/2401.06066)) | 16B MoE matches LLaMA2-7B / DeepSeek-7B with about **40%** of the compute (fine-grained experts plus shared experts) | 2T tokens | Benchmark-matched | [R] |
| Abnar et al. (Apple), "Parameters vs FLOPs", ICML 2025 ([arXiv 2501.12370](https://arxiv.org/abs/2501.12370)) | At fixed training compute, more sparsity lowers pretraining loss; compute-optimal active params *fall* as budget grows | — | Qualitative | [R] |
| Ludziejewski et al., "Joint MoE Scaling Laws", ICML 2025 ([arXiv 2502.05172](https://arxiv.org/abs/2502.05172)) | MoE can beat dense on memory too at equal loss and budget; optimal tokens/param depends on expert count | 280+ runs, ≤2.7B active, ≤5B total | — | [R] |

**Skeptic's read.** The direction is about as solid as anything in the field: every lab's frontier model is a fine-grained MoE. The large multipliers are **compute-dependent**. At the 1e17 to 1e19 FLOPs a Mac or one rented GPU can spend, expect about 2 to 3x at best. You also pay in memory, which is the binding constraint on 16 GB, and in router instability. Cerebras's modded-nanogpt routing experiments at 124M found the router "learned to load balance, not how to route" ([Cerebras blog](https://cerebras.ai/blog/moe-guide-debug) [R]). The speedrun, which takes anything that helps, does not use MoE at 124M.

**Compounds?** Yes, mostly. Ling 2.0, DeepSeek-V3 and Kimi Linear all stack MoE with attention and MTP changes. MoE acts on the FFN, which most other levers leave alone.

## 2. Sparsity beyond MoE

| Source | Claim | Measure | Tag |
|---|---|---|---|
| Frantar et al., "Scaling Laws for Sparsely-Connected Foundation Models", ICLR 2024 ([arXiv 2309.08520](https://arxiv.org/abs/2309.08520)) | Weight sparsity acts as a multiplicative constant on effective model size; optimal sparsity rises with training length. Pruning a dense checkpoint beats sparse-from-scratch, which is "significantly slower" if no checkpoint exists | Effective params at fixed *non-zero* params | [R] |
| "The Journey Matters" ([arXiv 2501.12486](https://arxiv.org/abs/2501.12486)) | 80 pruning schedules. Prune from 25% to 75% of compute. Sparse pretraining reaches **the same** final quality as dense **at equal compute**; the benefit is a smaller model for inference | Compute-matched: **CEG about 1x** | [V] |
| RigL, Evci et al. 2020 ([arXiv 1911.11134](https://arxiv.org/abs/1911.11134)) | Dynamic sparse training at cost proportional to density; vision and small NLP | Never shown to beat dense at LLM scale | [R] |
| 2:4 sparse pretraining, Hu et al., ICML 2024 | End-to-end 1.18 to 1.21x wall-clock, validation loss worse (see [backward-prior-art.md](../backward-prior-art.md)) | Wall-clock | [V, from earlier note] |
| Lottery tickets | Finding tickets needs iterative prune-and-retrain, "prohibitively expensive" at LLM scale ([2501.12486](https://arxiv.org/abs/2501.12486)) | No training saving | [V] |

**Read.** Unstructured or semi-structured weight sparsity is an **inference** lever. For training it is at best compute-neutral (Journey Matters), and the one real-hardware result is 1.2x with a loss penalty. MoE is the form of sparsity that works for training because it is coarse-grained, so it runs as dense GEMMs. Lottery tickets at scale: no evidence of a training-compute win.

## 3. Attention alternatives and hybrids

| Source | Claim | Scale | Measure | Tag |
|---|---|---|---|---|
| **Olmo Hybrid**, AI2, Apr 2026 ([arXiv 2604.03444](https://arxiv.org/abs/2604.03444), [HTML](https://arxiv.org/html/2604.03444)) | 3:1 Gated DeltaNet : attention. At 7B / 6T tokens: same CC loss with **35%** fewer tokens, same MMLU with **49%** fewer. Scaling-law fit: equal exponents, lower data coefficient; projected token savings **1.3x at 1B, 1.68x at 7B, 1.89x at 70B**. **Pure GDN needs more data at 1B (0.82x)**. Compute-matched at 1e22: loss 2.267 vs 2.308, **95% CI [-0.14, +0.06] includes zero** | 7 sizes, 0.5x to 8x Chinchilla, one 7B run | Tokens-to-target; compute gap not significant | [V] |
| **Kimi Linear**, Moonshot, Oct 2025 ([arXiv 2510.26692](https://arxiv.org/html/2510.26692v2)) | KDA (channel-wise gated delta) : MLA at 3:1. **About 1.16x** compute efficiency vs MLA under compute-optimal training. Fits: MLA 2.3092·C^-0.0536, Kimi Linear 2.2879·C^-0.0527 | 653M to 1.7B active MoE, 39B to 128B tokens; 48B-A3B at 1.4T | Compute-matched CEG | [V] |
| NVIDIA, "Empirical Study of Mamba-based LMs" ([arXiv 2406.07887](https://arxiv.org/abs/2406.07887)) | 8B Mamba-2-Hybrid (43% Mamba-2, 7% attention, 50% MLP) beats an 8B Transformer on all 12 tasks (+2.65 average) at 3.5T. Pure SSMs lag on copying and in-context learning (5-shot MMLU) | 8B, 3.5T | Benchmark at fixed tokens | [R] |
| Gated DeltaNet, ICLR 2025 ([arXiv 2412.06464](https://arxiv.org/abs/2412.06464)) | Beats Mamba2 and DeltaNet; hybrids with SWA or Mamba2 | ≤1.3B | — | [R] |
| Gated attention, Qwen, NeurIPS 2025 ([NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2025/hash/904e89bb4e632e75fb47f093b620b257-Abstract-Conference.html)) | Head-specific sigmoid gate after SDPA consistently helps, allows larger LR, removes attention sinks; 30 variants of 15B MoE and 1.7B dense on 3.5T tokens. Used in Qwen3-Next | 15B MoE | Loss/benchmark at fixed tokens | [R] |
| **Canon layers**, Allen-Zhu, Physics of LMs 4.1 ([arXiv 2512.17351](https://arxiv.org/abs/2512.17351)) and **4.2** ([arXiv 2611.24963](https://arxiv.org/abs/2611.24963), Nov 2026) | Cheap local token mixing between neighbours. 4.1 (synthetic): lifts NoPE to RoPE, linear attention near GDN [R]. 4.2: **about 30% fewer pretraining tokens for the same MMLU at 8B**; 64 runs, 1.3B to 8B on 1 to 2T tokens; also proposes GLA5 and GDN2 | 1.3B to 8B | Tokens-to-target | [V] (4.2) |

**Read.** Hybrids are the best-supported non-MoE architecture gain of 2025 and 2026. The honest number is **about 1.2 to 1.9x in tokens, growing with scale**, and **about 1.16x in compute** where someone measured compute (Kimi). Olmo's own compute-matched gap at 1e22 is not statistically distinguishable from zero. Pure linear models are *worse* than transformers at small scale. One plausible mechanism for part of the hybrid gain is local mixing (the short convolutions in GDN/Mamba). Canon layers add exactly that to a plain transformer and recover about 1.3x, and the speedrun's "smear" module (one-token lookback, record 34 [V]) is the same idea.

**Compounds?** With MoE, yes (Kimi Linear and Qwen3-Next are both). With Canon, likely **partially overlapping**, since GDN already has a short conv. That overlap is untested as far as I found.

## 4. Depth, width, recurrence

| Source | Claim | Measure | Tag |
|---|---|---|---|
| **Mixture-of-Recursions**, NeurIPS 2025 ([arXiv 2507.10524](https://arxiv.org/html/2507.10524v3)) | At matched 16.5e18 FLOPs: vanilla 315M → NLL 2.7824 / 42.3% few-shot. MoR Nr=2 (167M) → **2.7511 / 43.1%**. MoR Nr=3 with KV sharing (118M) → 2.7983 / 41.9%, **worse**. IsoFLOP: underperforms at 135M, matches or beats above 360M | Compute-matched, but a small gain | [V] |
| **Ouro** looped LM, ByteDance ([arXiv 2510.25741](https://arxiv.org/abs/2510.25741)) | 1.4B and 2.6B models, 7.7T tokens, 4 recurrent steps, match standard models "up to 12B" | **Parameter** efficiency. Each token costs about 4x the FLOPs of a model with the same parameter count, so in compute terms this is roughly neutral | [V] |
| Huginn recurrent depth ([arXiv 2502.05171](https://arxiv.org/abs/2502.05171)) | 3.5B, 800B tokens. A later paper notes the original reports no compute-matched comparison and that training is much slower than fixed depth ([arXiv 2511.07384](https://arxiv.org/abs/2511.07384)) | — | [R] |
| Mixture-of-Depths, Raposo et al. 2024 ([arXiv 2404.02258](https://arxiv.org/abs/2404.02258)) | Matches baseline "for equivalent FLOPS and wall-clock times to train", with a fraction of the FLOPs per forward pass and up to 50% faster sampling | **Training CEG about 1x**; the gain is at inference | [V] |
| Value residual (ResFormer), ACL 2025 ([arXiv 2410.17897](https://arxiv.org/abs/2410.17897)) | Same loss with about 16% fewer params and 20% less data | Tokens and params | [R] |
| nGPT, ICLR 2025 ([arXiv 2410.01131](https://arxiv.org/abs/2410.01131)) | 4 to 20x fewer steps. NVIDIA's own repo says the speedups are larger than they should be, because bf16 hurts the baseline GPT more than nGPT ([github.com/NVIDIA/ngpt](https://github.com/NVIDIA/ngpt)) | **Cautionary**: a broken baseline | [R] |

**Read.** Recurrence buys **parameters**, not training compute. At matched FLOPs the best published gain (MoR Nr=2) is about 1% in NLL, which is a few tens of percent of compute at most, and the more aggressive setting loses. Looping is a test-time-compute and memory story. nGPT is the textbook case of a large multiplier that came from a weak baseline.

## 5. Model growth

| Source | Claim | Scale | Tag |
|---|---|---|---|
| **G_stack**, Du et al., NeurIPS 2024 ([arXiv 2405.15319](https://arxiv.org/abs/2405.15319)) | Depthwise stacking reaches the loss of a 7B / 300B-token model with 194B tokens: **54.6% speedup** (about 1.55x) | 7B / 300B; 410M / 750B | [V] |
| HyperCloning, Apple 2024 ([arXiv 2409.12903](https://arxiv.org/abs/2409.12903)) | Function-preserving width growth, **2 to 4x** faster | 1.3B to 2.9B targets. The count excludes the small model's own training cost, I believe | [R] |
| Liew & Kato, "Reusing Overtrained LMs Saturates Scaling" ([arXiv 2510.06548](https://arxiv.org/abs/2510.06548)) | 450+ runs. The second-stage scaling exponent **falls logarithmically** with base-model pretraining tokens. The more the base model is trained, the less growth helps | Up to small LMs | [V] |
| "When is Warmstarting Effective?" May 2026 ([arXiv 2605.13405](https://arxiv.org/abs/2605.13405)) | 2x growth is most reliable. Gains are largest under **20 tokens/param** and shrink as the budget grows. Past some growth factor, scratch wins, a limit that "also appears, unreported, in prior published results". Preserving function at growth is unnecessary | Dense MLPs and LMs | [V] |

**Read.** Growth is real but **about 1.3 to 1.6x**, and it shrinks in the over-trained regime that modern models live in (hundreds of tokens per parameter). Headline 2 to 4x numbers usually leave out the small model's cost or use short budgets.

## 6. Tokenization, bytes, multi-token objectives

| Source | Claim | Measure | Tag |
|---|---|---|---|
| **BLT**, Meta 2024 ([arXiv 2412.09871](https://arxiv.org/abs/2412.09871)) | Byte patches match Llama 3 at equal training FLOPs, with up to 50% fewer inference FLOPs; up to 8B / 4T bytes | Training: **parity**, not a gain | [R] |
| "The Efficiency Gap in Byte Modeling", ICML 2026 ([arXiv 2605.12928](https://arxiv.org/abs/2605.12928)) | AR byte models cost **7.9x** BPE compute at BPB 1.0, narrowing to **2.3x** at BPB 0.8; masked diffusion about 34x | Compute-matched; bytes are a **penalty** at small scale | [R] (abstract has no numbers; these come from snippets) |
| SuperBPE, 2025 ([arXiv 2503.13423](https://arxiv.org/abs/2503.13423)) | Superword tokens: 8B from scratch, +4.0% average over 30 tasks, +8.2 MMLU, 27% less inference compute, up to 33% fewer tokens per text | Fixed training budget | [R] |
| Over-Tokenized Transformer, ICML 2025 ([arXiv 2501.16975](https://arxiv.org/abs/2501.16975)) | Hierarchical n-gram **input** vocab. Loss log-linear in input vocab size; "comparable to double-sized baselines with no additional cost". Output-vocab scaling hurts small models | Params-matched | [V] (abstract), [R] (400M ≈ 1B detail) |
| **Engram**, DeepSeek, Jan 2026 ([arXiv 2601.07372](https://arxiv.org/abs/2601.07372)) | Hashed n-gram lookup memory, 27B. Against an iso-param, iso-FLOP MoE: MMLU +3.4, BBH +5.0, ARC-C +3.7, HumanEval +3.0, MATH +2.4. U-shaped law for splitting sparse params between MoE and memory | Iso-FLOP | [V] |
| **Chorus n-gram**, Kocur, Nov 2026 ([arXiv 2611.34725](https://arxiv.org/abs/2611.34725)) | Single author, 16M to 550M, 1.34B tokens of Polish text. Table about as large as the backbone ≈ a plain model **1.34x** larger at 16M, **1.16 to 1.20x** at 107M to 349M. **Per-model LR tuning cuts the gain by 34 to 54%.** Each table parameter replaces at most a third of a backbone parameter | Params-matched; shrinks with scale | [V] |
| MTP, Gloeckle et al., ICML 2024 ([arXiv 2404.19737](https://arxiv.org/abs/2404.19737)) | 13B: +12% HumanEval, +17% MBPP; up to 3x faster inference; benefit grows with model size | Fixed tokens | [V] |
| MTP at small scale | Hurts or is neutral below about 1 to 3B (KORMo: 41.35 vs 43.38 NTP ([arXiv 2510.09426](https://arxiv.org/abs/2510.09426)); TOP authors put the threshold at about 1 to 3B) | — | [R] |
| Token Order Prediction, ICML 2026 ([arXiv 2508.19228](https://arxiv.org/abs/2508.19228)) | Ranking loss over upcoming tokens with one extra unembedding; beats NTP, MTP and DS-MTP at 340M, 1.8B, 7B | Fixed tokens | [R] |
| **Token-Superposition Training (TST)**, Nous Research, May 2026, NeurIPS 2026 ([arXiv 2605.06546](https://arxiv.org/abs/2605.06546), [blog](https://nousresearch.com/token-superposition)) | Phase 1 merges neighbouring tokens into one input unit with a multi-hot CE target; phase 2 is normal training. **Up to 2.5x less total pretraining time at equal loss** (10B-A1B MoE); main experiments 270M and 600M; also 3B | Wall-clock-to-loss | [V] |

**Read.** Bytes cost compute at the scales anyone small can afford. Bigger *input* vocabularies and n-gram tables are cheap capacity, but in the only clean small-scale study (Chorus) they are worth about 1.2x, and the gain shrinks with scale and with fair LR tuning. MTP is a large-model lever. TST is the most interesting 2026 entry for this repo: one paper, a 2.5x wall-clock claim, early-phase-only. It needs replication.

## 7. modded-nanogpt as the record of what stacks

Source: [README](https://github.com/KellerJordan/modded-nanogpt) [V]. The target is 3.28 FineWeb val loss on 8×H100. **Tokens to target went from 10B (llm.c) to under 330M** [V], about 30x, with optimizer, schedule, systems and architecture all mixed together.

Architecture-attributable steps (wall-clock deltas include other changes in the same record):

| # | Change | Time before → after | Tag |
|---|---|---|---|
| 5 | ReLU², zero-init projections, QK-norm, padded embeddings | 22.3 → 15.2 min | [V] |
| 8 | Untied embed and head | 12.0 → 10.8 | [V] |
| 9 | Value and embedding skip connections, momentum warmup, logit softcap | 10.8 → 8.2 | [V] |
| 11 | U-net skips plus 2x LR | 7.8 → 7.2 | [V] |
| 12, 13 | FlexAttention 64K docs, attention-window warmup | 7.2 → 4.66 | [V] |
| 14, 15 | Value embeddings, U-net-patterned value embeddings | 4.66 → 3.95 | [V] |
| 34 | Smear: token embedding shifted one position (Canon-like) | 2.565 → 2.547 | [V] |
| 53 | Multi-token prediction | 2.037 → 1.988 | [V] |
| 62 | Bigram hash embedding | 1.748 → 1.655 (about 5.6%) | [V] |
| 81, 85 | MUDD skip connections; MUDD gates plus dynamically composable MHA | 1.406 → 1.363; 1.320 → 1.271 | [V] |
| 92 | Sampled softmax early, full FP8 MLP, **84.6M-row hashed n-gram table**, ANVIL optimizer, depth reduction, mixed-width QK, CUDA graphs | 1.126 → **0.665 min** | [V] (listed in the README table, 2026-08-30) |

Caveats:
- Record 92 is a single 41% drop that bundles at least six changes. A LinkedIn post by its author called it "pending official verification" ([search snippet](https://fr.linkedin.com/in/marin-luet), [R]); the README now lists it. Its parts are not ablated publicly.
- The speedrun does **not** use MoE, linear attention or hybrids. At 124M and 3 minutes, they don't pay.
- Track 2 (GPT-2 medium, target 2.92) went from 5.8 h to 17.35 min (about 20x) by porting track-1 features [V]. So the stack transfers 124M → 350M. Nobody has tested whether it keeps its value further up.
- Sandhu & Thompson ([arXiv 2511.21622](https://arxiv.org/html/2511.21622)) [V]: at small scale (Transformers of 1.6M to 29M params), ablated post-2017 innovations give **under 10x total**, and most give under 2x each. The LSTM→Transformer switch and Kaplan→Chinchilla rebalancing account for **88%** of extrapolated log-efficiency gains. The "LLM-e Guess" paper ([arXiv 2505.04075](https://arxiv.org/abs/2505.04075)) finds a **combined CEG up to 3.5x** for compute-independent innovations in nanoGPT experiments [V].

---

## 8. Compounding: what is known

| Pair | Evidence | Verdict |
|---|---|---|
| MoE × attention changes (MLA, hybrids, gated attention) | Kimi Linear, Qwen3-Next, DeepSeek-V3 ship them together; Kimi's 1.16x is measured on MoE | **Compounds**, measured at scale |
| MoE × n-gram memory | Engram's U-shaped law: memory beats more experts up to about 20 to 25% of sparse params [R], with gains over iso-FLOP MoE [V] | Compounds up to an allocation optimum |
| Hybrid × Canon/local conv | GDN already contains a short conv; Canon 4.2 tested both families but I didn't see a stacked number | **Unknown, probably overlapping** |
| Growth × long training | Gains shrink with tokens/param [V] | **Does not compound with over-training** |
| Speedrun architecture × optimizer (Muon) | Developed together at one scale | Compounds at 124M to 350M; transfer above that unknown |
| Early-phase accelerators: growth, TST, sequence-length and window warmup, sampled softmax early, batch-size schedule | No joint study found (search 2026-12-21). A 2022 staged-training paper lists "combining batch-size warmup and sequence-length growth with growth operators" as future work ([arXiv 2203.06211](https://arxiv.org/abs/2203.06211)) [R] | **Unmeasured.** See opening A |

---

## 9. Where a small-scale researcher could plausibly find a large gain

Filter: measurable at 30M to 350M on a Mac or a few GPU-hours; a positive result would matter at scale; not already settled. Ordered by expected value.

### A. Do early-phase accelerators overlap? A compounding audit. Novelty: unclaimed as far as I can find.

Several 2024 to 2026 methods each claim 1.5 to 2.5x by making **the early part of training** cheaper: G_stack and HyperCloning growth, TST (2.5x), sequence-length and window warmup, sampled softmax "over the early stages" (speedrun #92), batch-size schedules, and n-gram tables. All of them plausibly exploit the same fact: early training mostly learns local, low-order (n-gram-like) statistics, which a cheaper model or input can learn just as well. If so, they **overlap**, and stacking two gives about the larger of the two. If not, they multiply, and three of them could give 3 to 5x.

- Experiment: a 2^k factorial over {growth, TST, sequence-length warmup, n-gram table}, at 2 or 3 scales (30M, 124M, 350M), with tokens-to-target and FLOPs-to-target. Fits on a Mac at 30 to 124M; 350M needs about 1 GPU-day.
- Either result is publishable. Overlap gives a ceiling ("early-phase methods share one budget of about 2x"). Multiplication gives a recipe.
- Novelty check: searched for joint studies of growth, warmup, MTP and superposition on 2026-12-21. Found none. TST's paper compares only to its own baseline [V], and the warmstarting paper studies growth alone [V]. **Before building, check TST's related-work section and the NeurIPS 2026 proceedings for follow-ups.**
- Risk: each method's gain shrinks at higher tokens/param, so measure at 20 and at 100+ tokens/param.

### B. Measure the *slope* of CEG with scale, cheaply, for gains that should grow. Novelty: partly claimed.

The levers that could reach 10x together are the ones whose gain *grows* with scale: MoE, hybrids (1.3x → 1.9x [V]), MTP, Canon. A small lab can't show the large-scale gain, but it can measure d(log CEG)/d(log C) across 1e16 to 1e19 FLOPs with tight error bars, and check it against published large-scale points (Olmo Hybrid, Kimi Linear, Ling). A validated "slope predictor" would let small labs screen architectures for scale-up.

- Prior art: Sandhu & Thompson did this for historical innovations at 1.6M to 29M [V]. LLM-e Guess did nanoGPT CEGs [V]. Neither targets *current* architecture candidates or validates against 2025 to 2026 lab-scale numbers. Olmo Hybrid's own fits come with wide CIs at 1e22 [V], so the slope is genuinely unknown.
- Novelty status: **partly claimed** (method), **unclaimed** (applied to hybrids, Canon and MoE granularity with a check against lab-scale results).
- Risk: small-scale slopes can be noise. Allen-Zhu argues that 1.3B / 100B-token comparisons are already swamped by noise ([2512.17351](https://arxiv.org/abs/2512.17351) [R]). This needs many seeds, which tiny models make affordable.

### C. Is the hybrid advantage just local mixing plus gating? Decompose it at small scale. Novelty: partly claimed.

Olmo Hybrid (GDN : attention 3:1) gives 1.3 to 1.9x in tokens. Canon gives about 1.3x. The speedrun's smear, value embeddings and gates give an unknown amount. If the hybrid gain decomposes into (short conv / local mixing) + (output gating) + (genuine recurrent state), then a plain transformer with Canon and gated attention might capture most of it with standard kernels, or else the recurrent state carries a separate gain that stacks with them.

- Prior art: Canon 4.2 introduced GLA5 and GDN2 with output gates and tested Canon on both families at 1.3 to 8B [V]. It may already contain this decomposition; **read it in full before starting.** Olmo Hybrid ablates layer ratio, not Canon.
- Feasible at 50 to 350M with flash-linear-attention kernels on a rented GPU (MPS support for those kernels is weak).
- Status: **partly claimed**. The size of the remaining gap is the open part.

### Not recommended as primary bets

- **Looped/recursive models for training compute.** At matched FLOPs the gain is about 1%, and it reverses at small sizes [V].
- **Sparse-from-scratch or lottery tickets.** Compute-neutral at best [V].
- **Bytes.** A 2.3 to 7.9x penalty at small scale [R].
- **n-gram tables as a headline.** Crowded (Engram, SCONE, Over-tokenized, LongCat, X-GRAM, Chorus, speedrun), and the clean small-scale gain is about 1.2x, shrinking with scale and LR tuning [V].
- **Any single trick claiming 4x or more at small scale.** Check the baseline's precision, LR tuning and schedule first (nGPT; Chorus's 34 to 54% shrinkage under fair LR tuning; Kaddour et al. on efficient-training baselines in [backward-prior-art.md](../backward-prior-art.md)).

## 10. Sources to read in full before any experiment

1. TST ([2605.06546](https://arxiv.org/abs/2605.06546)): exact baseline, whether the gain holds at 100+ tokens/param, related work for prior compounding tests.
2. Physics of LMs 4.2 ([2611.24963](https://arxiv.org/abs/2611.24963)): whether Canon-on-GDN vs Canon-on-Transformer already answers opening C.
3. Olmo Hybrid ([2604.03444](https://arxiv.org/html/2604.03444)), Table 19: the compute-matched gap across 1e18 to 1e23.
4. Speedrun record #92 PR and log: the ablation of its six parts, if one exists.
5. Ling EL paper, Fig. 1 and Fig. 8: EL at 1e18 to 1e20, the regime this repo can reach.
