# Cheaper backward passes: prior art (to Dec 2026)

Question: what has been tried to make the backward pass of transformer/LLM training cheaper in real GPU arithmetic and wall-clock, without losing quality, and what is still open?

## How to read the evidence tags

- **[V]** I opened the source page (arXiv abstract or HTML, conference page, or the vendor's blog) during this review and the number is on it.
- **[S]** The number came from a search-result extract of the source, not from opening the page. Probably right, but check before quoting.
- **[R]** Recalled from memory of the literature, not re-checked here.

"FLOPs" means the arithmetic the paper counts. "Wall-clock" means a measured time or throughput. They often disagree, and the difference is most of the story.

## 0. Where the backward cost lives

For a linear layer `Y = X W` (X is tokens × d_in), the forward pass is one GEMM. The backward pass is two GEMMs of the same size:

- **Dgrad** `dX = dY Wᵀ`, which carries the gradient to earlier layers;
- **Wgrad** `dW = Xᵀ dY`, which is a sum over tokens of outer products.

So backward is about 2/3 of a dense training step's matmul FLOPs (the usual 6N-per-token rule, Kaplan et al. 2020 [R]). The two halves behave differently:

- Dgrad sits on the critical path. Errors in it compound through depth. HLQ reports activation gradients are "highly sensitive to low-rank approximation" ([arXiv 2406.15102](https://arxiv.org/pdf/2406.15102) [S]).
- Wgrad is a leaf. Nothing downstream consumes it except the optimizer. It tolerates noise, and it can be deferred: Zero Bubble pipeline parallelism splits backward into the input-gradient and weight-gradient parts and schedules them separately, for up to 23% throughput over 1F1B ([arXiv 2401.10241](https://arxiv.org/abs/2401.10241) [V]).
- Wgrad's inner (contraction) dimension is the **token** dimension. So "backward on a subset of tokens" and "sampled/low-rank dW" are the same operation seen from two sides. Restricting Wgrad to k tokens gives an exact sum over those k tokens, a dW of rank ≤ k, and a GEMM that stays dense with its K dimension shrunk from T to k. This ties families 1 and 2 together and comes back in the synthesis.

---

## 1. Per-example and per-token backward skipping

| Method | What is skipped | Claimed saving | Scale | Quality vs a tuned baseline | Why it's not standard |
|---|---|---|---|---|---|
| **Importance sampling with a gradient-norm upper bound**, Katharopoulos & Fleuret, ICML 2018 ([arXiv 1803.00942](https://arxiv.org/abs/1803.00942v3)) | Backward for examples not sampled; the bound comes from a forward pass at the last layer | Fixed wall-clock budget: train loss down "up to an order of magnitude", test error 5–17% better relative [S] | CIFAR-scale CNNs, fine-tuning, RNNs | Better at a fixed time budget; no better asymptotically [S] | Needs a forward on a large pool; the gain shrinks when forward is a large share of cost; never shown on LM pretraining |
| **Selective Backprop**, Jiang et al. 2019 ([arXiv 1910.00762](https://arxiv.org/abs/1910.00762v1)) | Backward for low-loss examples | Up to 3.5x wall-clock to target error vs SGD; 1.02–1.8x vs importance sampling; stale-loss variant +26% [S] | CIFAR-10/100, SVHN | Same target error; degrades more under label noise [S] | Afterwards over half the time is forward on examples that get thrown away [S]. Kaddour et al. find the gains **vanish on BERT/T5 pretraining against a fully decayed LR baseline** ([NeurIPS 2023, arXiv 2307.06440](https://arxiv.org/abs/2307.06440) [V]). Gradient matching for SB gave a negative result ([arXiv 2312.05021](https://arxiv.org/pdf/2312.05021) [S]) |
| **Token Dropping**, Hou et al., ACL 2022 ([ACL 2022.acl-long.262](https://aclanthology.org/2022.acl-long.262)) | Forward and backward of "unimportant" tokens in the middle layers | 25% pretraining cost reduction [S] | BERT | "Similar overall fine-tuning performance" [S] | Encoder/MLM only. A causal decoder can't drop positions from the middle layers without changing what later tokens attend to. A follow-up revisits the strategy ([arXiv 2305.15273](https://arxiv.org/pdf/2305.15273) [S]) |
| **random-LTD**, Yao et al. 2022 ([arXiv 2211.11586](https://arxiv.org/pdf/2211.11586)) | Forward and backward of a random token subset in the middle layers, early in training | 33.3% theoretical compute, **25.6% wall-clock**, similar zero-shot [S] | GPT-3 1.3B, 300B tokens | Similar zero-shot [S] | Shipped in DeepSpeed. It isn't backward-only, it's curriculum-shaped (full length after 210B tokens), and the headline 12.5x is for the combined data-efficiency stack at 95% quality [S] |
| **Rho-1 / Selective Language Modeling**, Lin et al., NeurIPS 2024 oral ([arXiv 2404.07965](https://arxiv.org/abs/2404.07965)) | The *loss* on low excess-loss tokens (a reference model scores them) | Up to 30% absolute few-shot math gain from 15B tokens; matches DeepSeekMath with 3% of its tokens [V]. **No per-step backward saving** | 1B, 7B, continual pretraining | Better than the baseline on the same tokens | Masking the loss doesn't shrink any GEMM: in a causal transformer, the kept tokens' gradients still flow through every position's K/V [R, follows from the math]. Also pays for a reference-model forward. The gain is data efficiency, not cheaper backward |
| **High-entropy minority tokens**, Wang et al., NeurIPS 2025 ([arXiv 2506.01939](https://arxiv.org/abs/2506.01939)) | Policy-gradient loss on the 80% lowest-entropy tokens (RLVR) | Same as full on Qwen3-8B; +11.04 AIME'25 on Qwen3-32B [S] | 8B–32B RL | Equal or better | Gradient masking again, so no compute saved. Worth noting as evidence that a ~20% token subset carries the signal |
| **TokenTune**, Simoulin et al., EMNLP 2024 ([arXiv 2501.18824](https://arxiv.org/html/2501.18824v1); [EMNLP](https://aclanthology.org/2024.emnlp-main.1202.pdf)) | Full forward; unselected positions run under `no_grad`, so their activations aren't stored and no gradient flows into them | Memory: Llama-2-7B 89→64 GiB going from 2046 to 256 tuned positions [V]. **No FLOP or time numbers** [V] | BERT-base/large, Llama-2-7B | GLUE 82.1 vs 82.8 full fine-tuning [V] | Pitched as a memory method. Uniformly random selection. Fine-tuning only. The gradient is **biased**: unselected tokens' K/V become constants |
| **TokenSeek**, Zeng et al., ICLR 2026 ([arXiv 2601.19739](https://arxiv.org/abs/2601.19739)) | Same mechanism as TokenTune, but tokens are scored by attention column-sums plus gradient magnitude | 14.8% of full fine-tuning memory under QLoRA on Llama-3.2-1B [S] | ≤ ~1–3B fine-tuning | Reported above full-token fine-tuning (52.61 vs 40.82) [S] | Scoring needs "a forward and partial backward pass over the entire training set" plus a per-backbone grid search (as described by the Token Hypothesis paper) [S]. Memory only |
| **TokenDrop**, Kim, Namkung & Jeon, ICML 2026 ([ICML poster 65486](https://icml.cc/virtual/2026/poster/65486); [code](https://github.com/kimbss470/tokendrop_official)) | Backward for tokens with small residual-update magnitude; selection is cumulative across layers and lazily scheduled | Up to **1.50x training speedup**, −42.9% memory [V] | Fine-tuning (sizes not on the page) | "Accuracy preserved" [V] | New in 2026, fine-tuning only. Closest published match to "full forward, backward on high-signal tokens" **with a measured speedup** |
| **Token Hypothesis**, Kowsher & Chen, NeurIPS 2026, 29 Nov 2026 ([arXiv 2611.40111](https://arxiv.org/abs/2611.40111)) | Full forward, backward through a small position subset ("last-M" in causal models), chosen from an NTK analysis | ~19% lower total GPU memory (~31 GB) on VQA [V] | 5 backbones, 6 task families, fine-tuning | "Matches or exceeds full-sequence fine-tuning in nearly all settings" [V] | A month old. Memory framing; I saw no FLOP or time claim in the abstract |
| **ESLM**, Bal, Cevher & Muehlebach, TMLR (v2 Sep 2026) ([arXiv 2505.19893](https://arxiv.org/html/2505.19893v2)) | Online VaR/CVaR token selection by loss or entropy during **pretraining**. Dropped instances skip forward and backward; masked tokens skip only the **last-block/head** backward | −22.5% training FLOPs to target loss at 350M; −34% with KD [V] | GPT-2 124M–1.5B, SlimPajama-6B | Downstream average 0.3935 vs 0.3852 for CLM at 124M [V] | **Wall-clock is worse**: 9.9–11.7 h vs 5.3 h for CLM at 124M. The authors blame "irregular backpropagation that current accelerators handle poorly" [V]. **This is the central cautionary data point** |
| **NAT** ("Not All Tokens are Needed"), arXiv 2603.06619, Mar 2026 ([HTML](https://arxiv.org/html/2603.06619v1)) | RL: a Horvitz–Thompson-weighted token subset (unbiased). URS = random masking; RPC = random prefix cut | RPC: training time (excluding rollout) −26.8% / −29.3%, peak memory −18–20%. URS: about 11.5% faster on one model and **no faster on the other** [V] | Qwen2.5-Math-7B, Qwen3-8B | Within overlapping CIs of GRPO; AIME24 point estimates lower for RPC [V] | Shows that **only truncating the sequence (prefix) saves real time**; random masking barely does |
| **PS-PPO**, Hwang & Kim, ICML 2026 ([arXiv 2606.29758](https://arxiv.org/abs/2606.29758); [HTML v2](https://arxiv.org/html/2606.29758v2)) | Backward only through a sampled prefix, with importance weights (unbiased for the full objective) | Update-stage time 1.77 s vs 2.66 s (S-GRPO) and 3.23 s (DAPO); peak memory −15–17% [V] | Llama-3.1-8B, Qwen2.5-Math-7B, Qwen2.5-3B | Beats GRPO/RLOO, slightly below DAPO on some [V] | RL post-training only. States outright that gradient masking "can yield limited computational savings when forward and backward passes are still executed over the full sequence" [V] |

**What family 1 shows.** Selecting *what* to learn from is well established. Turning that selection into *cheaper backward arithmetic* works only when the kept set is a **contiguous prefix** (causal structure makes the truncation exact), or when gradient flow into dropped positions is **cut** (biased, so far only validated in fine-tuning). Loss masking saves nothing. Irregular per-token skipping has lost wall-clock in pretraining (ESLM).

## 2. Approximate and sparse backward

| Method | Mechanism | Claimed saving | Scale | Quality | Why not adopted |
|---|---|---|---|---|---|
| **meProp**, Sun et al., ICML 2017 ([arXiv 1706.06197](https://arxiv.org/abs/1706.06197v5); [PMLR](https://proceedings.mlr.press/v70/sun17c.html)) | Top-k of the output gradient per example; the rest set to zero | Updates only 1–4% of weights per step [S]; large FLOP cut on MLP/LSTM [R] | Small MLP/LSTM (POS tagging, parsing, MNIST) [R] | "Improved", meaning a regularization effect [S] | Unstructured per-row sparsity can't use tensor cores. ssProp notes meProp was limited to MLPs ([arXiv 2408.12561](https://arxiv.org/html/2408.12561v2) [S]). Never shown on transformers at scale |
| **Approximate tensor operations**, Adelman et al., NeurIPS 2021 ([arXiv 1805.08079](https://arxiv.org/abs/1805.08079)) | Column-row sampling in matmuls/convolutions | Up to 66% less compute and communication; **up to 1.37x faster** [V] | MLP/CNN, MNIST, CIFAR-10, ImageNet | Negligible loss [V] | Shows sampling in forward *and* backward biases dW, so sample in one place only [S, via [2306.09293](https://arxiv.org/pdf/2306.09293)]. No transformer/LLM results |
| **Randomized AD (RAD)**, Oktay et al., ICLR 2021 ([arXiv 2007.10412](https://arxiv.org/abs/2007.10412)) | Randomly sparsify the computation graph; unbiased | **Memory**, traded for variance; no FLOP or time claim [V] | Small FF/RNN, a PDE problem | At a fixed memory budget, converges in fewer iterations than a small batch (FF) [V] | A memory tool, not a FLOP tool. Variance costs extra steps |
| **WTA-CRS**, Liu et al., NeurIPS 2023 ([arXiv 2305.15265](https://arxiv.org/abs/2305.15265); [code](https://github.com/zirui-ray-liu/WTACRS)) | Unbiased, lower-variance column-row sampling of the **Wgrad** matmul only; keeps sub-sampled activations. In `Xᵀ dY` the sampled column-row pairs are **tokens** | Up to 2.7x peak memory, 6.4x batch [V]; **throughput only 1.08x** (T5-Large, keep 0.1) [S] | T5, BERT fine-tuning | "Almost no accuracy drop" [V] | Touches only Wgrad (1/3 of FLOPs), and the gather and sampling overhead eats most of it. Effectively a **prior claim on "Wgrad on a high-norm token subset"**, though for memory |
| **ssProp**, Zhong et al. 2024 ([arXiv 2408.12561](https://arxiv.org/html/2408.12561v2)) | Channel-wise top-k gradient sparsity (structured), scheduled | ~40% fewer computations [S] | CNNs | "Potentially improving" [S] | CNN only; reported FLOPs, not wall-clock |
| **2:4 sparse pretraining**, Hu et al., ICML 2024 ([arXiv 2404.01847](https://arxiv.org/html/2404.01847v3)) | Transposable 2:4 masks for Fprop and Dgrad; minimum-variance unbiased (MVUE) 2:4 pruning of dY for Wgrad | FFN ~1.7x, block ~1.3x, **end-to-end 1.18–1.21x** (RTX 3090) [V] | GPT-2 124M–1.5B | GLUE on par, **validation loss consistently worse** (2.489 vs 2.399 at 1.5B) [V] | The only structured-sparse backward with real wall-clock in LM pretraining. Small win, loss gap, and Hopper/Blackwell FP8/FP4 give more for less risk. S-STE improves the recipe ([arXiv 2409.09099](https://arxiv.org/html/2409.09099v3) [S]) |
| **Unbiased approximate VJPs**, Bakong et al., Feb 2026, rev. Nov 2026 ([arXiv 2602.14701](https://arxiv.org/abs/2602.14701)) | Minimum-variance unbiased sparse/sketched VJPs; analyzes the trade between more epochs and cheaper epochs | **No numbers** on the abstract page [V] | MLP, BagNet, ViT | "Limited degradation", diagonal sketching [S] | Theory-first; no LLM, no wall-clock |
| **INSTANT**, Doan et al., ICLR 2026 ([proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d368aba36f74776cc7a1079332a31973-Abstract-Conference.html)) | Forward unchanged; backward projects gradients and activations into a low-rank subspace (periodic SVD calibration) | **"15x reduction in computational cost"**, 32x activation memory [V] | Not stated in the abstract [V] | "Negligible impact" [V] | Too new to judge; the abstract doesn't say whether 15x is FLOPs or time, or the scale. **Highest-priority paper to read in full** for the "low-rank dW directly" idea |

### 2b. "Compute low-rank dW directly" vs "compute dW, then compress it"

- **GaLore** (Zhao et al. 2024) forms the full dW and *then* projects it for the optimizer, so it saves optimizer memory but no backward FLOPs [R]. SubTrack-Grad reports GaLore at +157% wall-time vs full rank on 3B pretraining, against +31% for itself ([arXiv 2502.01586 v1](https://arxiv.org/abs/2502.01586v1) [S]).
- **GRASS**, Muhamed et al., EMNLP 2024 ([arXiv 2406.17660](https://arxiv.org/abs/2406.17660)) uses *row-selection* (structured sparse) projections. Because selecting rows of dW only needs the matching columns of dY, it "directly compute[s] … the r × n projected gradient without materializing the full gradient" [S, via [EMNLP PDF](https://aclanthology.org/2024.emnlp-main.835.pdf)]. Up to 2x throughput on 8 GPUs [V]. **This avoids the full dW**, but by subsetting *output features*, not tokens, and the full Dgrad still runs.
- **CompAct**, Shamshoum et al., NAACL 2025 ([arXiv 2410.15352](https://arxiv.org/html/2410.15352v2)) stores randomly projected activations, so Wgrad runs in the compressed space and comes out low-rank directly. Reported as 25–30% peak memory in pretraining and 50% in fine-tuning [S]. No FLOP claim.
- **LoRA and frozen-weight PEFT** are the trivial, fully adopted version: the frozen W's Wgrad GEMM is skipped, so only Dgrad remains (backward drops from ~2/3 to ~1/3 of step FLOPs for those layers) [R, from the math]. This is the one "skip Wgrad" saving everyone actually uses.
- **Factorized-weight pretraining** (CoLA, [arXiv 2502.10940](https://arxiv.org/abs/2502.10940): ~2x compute, **1.86x throughput**, 60M–7B, full-rank quality [V]; LORO, ICLR 2025 [S]; SLTrain, NeurIPS 2024 [S]; truncated-SVD pretraining, [arXiv 2605.28573](https://arxiv.org/html/2605.28573) [S]). These save backward FLOPs by making the *model* low-rank, which is a different bet (capacity) from an exact model with an approximate gradient.
- **Low-rank gradient estimators** (Li et al., Mar 2026, [arXiv 2603.20632](https://arxiv.org/abs/2603.20632) [S]; GrassWalk/GrassJump, [arXiv 2510.01878](https://arxiv.org/html/2510.01878v1) [S]) are all framed around memory, tested at ≤100M pretraining or RoBERTa.

**Verdict on "compute low-rank dW directly":** claimed in pieces. GRASS avoids the full dW via output rows. WTA-CRS and CompAct avoid the full Wgrad contraction via tokens or random projection. INSTANT claims a 15x backward cost cut. **None I found shows measured end-to-end wall-clock gains in LLM pretraining at ≥1B against a tuned baseline.**

## 3. Skipping or truncating backward through layers

| Method | Claimed saving | Scale | Quality | Status |
|---|---|---|---|---|
| **FreezeOut**, Brock et al. 2017 ([arXiv 1706.04983](https://arxiv.org/pdf/1706.04983)) | ~20% wall-clock [S] | CIFAR ResNet/DenseNet | Equal for ResNet, −3% for DenseNet [S] | Vision; never stuck |
| **AutoFreeze**, Liu et al. 2021 ([arXiv 2102.01386](https://www.arxiv.org/pdf/2102.01386)) | 2.55x single GPU (with caching), 4.38x on 64 GPUs [S] | BERT fine-tuning | Comparable [S] | Fine-tuning only; gains rely on caching frozen-prefix outputs across epochs |
| **SlimFit** ([arXiv 2305.18513](https://arxiv.org/pdf/2305.18513)) | Speedup only beats overhead at high freeze rates [S] | Fine-tuning | — | Memory-oriented |
| **DropBP**, Woo et al. 2024 (v4 Feb 2025) ([arXiv 2402.17812](https://arxiv.org/abs/2402.17812)) | Training time −44%; 1.5x faster to the same perplexity; +79% throughput on A100, +117% on Gaudi2 [V]; −57% for full fine-tuning of Llama-2-7B [S] | Llama-2/3 7–8B fine-tuning [S] | "Comparable" [V] | The strongest "backward-only stochastic depth" result. Full forward, backward dropped per layer with sensitivity-set rates. **Fine-tuning only; not shown in pretraining** |
| **LCSB**, Park et al., Feb 2026 ([arXiv 2602.13073](https://arxiv.org/abs/2602.13073)) | Up to 1.40x, <2% quality loss [V] | On-device LoRA fine-tuning, 5 models | Stabilizes 4-bit training [V] | Block-coordinate view of DropBP for LoRA |
| **Greedy local learning for LM pretraining**, Moon et al., Oct 2026 ([arXiv 2610.04867](https://arxiv.org/abs/2610.04867)) | No backward between blocks; activation memory up to 2.2x lower [V] | 125M–400M, Chinchilla budgets | **Loss gap remains**: +0.062 nats at K=4 blocks, 400M (best config) [V] | Local learning is still not quality-neutral for LM pretraining |
| Zeroth-order (MeZO, Malladi et al. 2023) and forward gradients (Baydin et al. 2022) [R] | Remove backward entirely | Fine-tuning | Far more steps; fine-tuning only | Not competitive in FLOPs-to-quality for pretraining [R] |

**What family 3 shows.** Dropping backward through layers is a robust 1.4–2x in **fine-tuning**, where most layers barely need to move. In pretraining every layer must learn, and the evidence is local learning's persistent loss gap. Nobody has published DropBP-style stochastic backward depth for pretraining against a tuned baseline.

## 4. Low-precision backward

| Work | What's low precision | Saving | Scale | Quality | Status |
|---|---|---|---|---|---|
| **DeepSeek-V3 FP8**, Dec 2024 ([arXiv 2412.19437](https://arxiv.org/pdf/2412.19437)) | Fprop, Dgrad and Wgrad GEMMs in FP8 E4M3, tile/block scaling, FP32 accumulation promoted every N_c [S] | No clean BF16-vs-FP8 speedup published by DeepSeek [S]. torchao reports +13.4% on Llama3-8B FP8 vs BF16 ([PyTorch blog](https://pytorch.org/?p=154222) [S]) | 671B MoE, 14.8T tokens [R] | Relative loss error < 0.25% [S] | **Adopted**; FP8 backward is now standard practice |
| **Training LLMs with MXFP4**, Tseng et al., AISTATS 2025 ([PMLR](https://proceedings.mlr.press/v258/tseng25a.html)) | Backward GEMMs in MXFP4, stochastic rounding plus random Hadamard transform | **Estimated** >1.3x over FP8 and >1.7x over BF16 for backprop [S] | GPT up to 6.7B | "Minimal degradation" vs BF16 [S]. Naive MXFP4 in backward "significantly degrades" [S] | Estimate, not measured |
| **Quartet**, Castro, Panferov et al. 2025 (v4 Jan 2026) ([arXiv 2505.14669](https://arxiv.org/abs/2505.14669)) | All linear GEMMs in MXFP4; backward uses RHT | Backward up to 1.6x over FP8, 2.3x over BF16; overall ~1.8x / 2.6x on RTX 5090 [S, numbers vary by version] | Llama-type, small to ~1B scale [R] | "Near-lossless in the large-data regime" [S] | Measured kernels on a consumer GPU |
| **FP4 All the Way**, Chmiel et al., NeurIPS 2025 ([arXiv 2505.19115](https://arxiv.org/abs/2505.19115)) | NVFP4 weights, activations and gradients; stochastic rounding in backward and update | Gaudi2 (no FP4 hardware speedup) [R] | 7B, up to 200B tokens [S] | Comparable downstream; a small loss gap closed by short QAF [S]. FP4 stops helping once the gradient norm falls below ~√3 × quantization noise [S] | That threshold is a useful **failure mode** for any noisy-backward method |
| **NVIDIA NVFP4 pretraining**, Sep 2025 ([arXiv 2509.25149](https://arxiv.org/html/2509.25149v2)) | Fprop, Dgrad and Wgrad all NVFP4; **RHT only on Wgrad inputs**; stochastic rounding only on gradients; ~16% of linear layers kept BF16 [V] | Hardware FP4 math 2x (GB200) / 3x (GB300) vs FP8; **paper reports no measured wall-clock** [V] | 12B hybrid Mamba-Transformer, 10T tokens | Loss gap <1% stable phase, ~1.5% late; MMLU-Pro 62.58 vs 62.62; **code 56.67 vs 59.52** [V] | In Transformer Engine. Measured NVFP4 vs FP8 in MaxText: 1.35x (8B) to 1.44–1.73x (405B) ([NVIDIA blog](https://developer.nvidia.com/blog/train-models-faster-with-jax-and-maxtext-using-nvfp4-on-nvidia-blackwell/) [S]). MLPerf v5.1: up to 1.4x vs the prior round's FP8 [S] |
| **Quartet II**, Panferov et al., Jan 2026 ([arXiv 2601.22813](https://arxiv.org/abs/2601.22813)) | NVFP4 with MS-EDEN unbiased rounding (>2x lower error than stochastic rounding) | Kernels up to 4.2x over BF16 [V] | Up to 1.9B params, 38B tokens [V] | Better than SR-based NVFP4 recipes [V] | Active line |
| **What Matters for NVFP4 Training?**, Agrusa et al., Oct 2026 ([arXiv 2610.24343](https://arxiv.org/abs/2610.24343)) | Recipe comparison | — | 8B dense, 30B-A3B MoE, ≤1T tokens [V] | "Strongest FP4 result at this scale" in loss gap to BF16; selective high-precision layers necessary; **not all backward tensors benefit equally from de-biasing** [V] | Current state of the art for recipes |
| **MXFP4 MoE**, Wang et al. (AMD), Oct 2026 ([arXiv 2610.32229](https://arxiv.org/abs/2610.32229)) | MXFP4 + RHT + SR + de-oscillation | **Simulated, no speedup** [V] | GPT-OSS-20B MLPerf small-MoE | Loss 3.3350 vs 3.3283 BF16; steps-to-target overhead +5% (from +20%) [V] | A 5% step overhead eats part of any FP4 gain |

**What family 4 shows.** Low precision is the **only backward-cost reduction that has been widely adopted** (FP8), and FP4 is going the same way on Blackwell. It wins because it keeps the GEMMs **dense and regular**, and it multiplies with everything else. Measured end-to-end gains for FP4 over FP8 are about 1.3–1.7x, at a small persistent loss gap (~1–1.5%, wider on code) and with ~15% of layers kept in high precision. The lesson for backward specifically: **Wgrad tolerates more aggressive treatment** (RHT and stochastic rounding are applied to it) than Fprop does.

## 5. Other claims of backward savings in LLM training

- **Sequence truncation in RL** (NAT-RPC, PS-PPO above) gives real, measured 25–45% update-stage savings. It is the cleanest "backward on fewer tokens" win, but it relies on rollouts being long and on prefix-heavy credit.
- **Mixture-of-Depths / early exit** skip forward *and* backward per token. They are architecture changes, not backward approximations [R].
- **Pipeline Wgrad deferral** (Zero Bubble [V]) gets wall-clock from backward *structure* without changing arithmetic.
- **LM-head gradient bottleneck** (Godey & Artzi, Mar 2026, [arXiv 2603.10145](https://arxiv.org/html/2603.10145v1)): the output layer suppresses 95–99% of the logit-gradient norm [V]. Relevant here because the backward signal entering the trunk is already low-dimensional per token, which supports cheap per-token importance scores taken at the head.

---

## Synthesis

### (a) What is genuinely open

1. **Dense, token-gathered backward in LLM *pretraining*, measured in wall-clock against a tuned baseline.** Every token-subset backward method with a measured speedup is fine-tuning (TokenDrop 1.5x) or RL (NAT, PS-PPO). The one pretraining attempt (ESLM) only skips the last block and ran **~2x slower in wall-clock**. The gap is an implementation that:
   - scores tokens cheaply (head-level loss/entropy, or Katharopoulos-style last-layer gradient bounds, which come almost free given the LM-head bottleneck);
   - **gathers the kept tokens into contiguous dense tensors** per layer, so Dgrad and Wgrad are ordinary GEMMs with M (or K) = k instead of T;
   - handles attention backward for kept queries against all keys (a FlashAttention-backward variant over a query subset), deciding explicitly whether gradient flows into dropped tokens' K/V.

   At a 25–50% keep rate this could cut backward cost 2–4x on the linear layers, which is 1.5–2x per step. That is in the same range as the FP8→FP4 move, and the two multiply.
2. **Wgrad-only token subsampling at pretraining scale.** Wgrad is the noise-tolerant third (NVFP4 already treats it specially). Computing `dW ≈ Σ_{t∈S} w_t x_t dy_tᵀ` over a high-norm token subset S, while keeping Dgrad exact, keeps the gradient path to earlier layers intact. It cuts up to 1/3 of step FLOPs and needs no new kernels beyond a gather. WTA-CRS is the prior claim, but only in fine-tuning, only for memory, and only 1.08x in throughput. Nobody has paired it with a dense gather and FP8/FP4, or run it in pretraining.
3. **Prefix-truncated backward in pretraining.** RL showed random prefix cuts are unbiased with importance weights and save real time. In pretraining, sampling a per-sequence cut point L and running backward only on positions < L is exact for those positions' losses (causal masking), dense, and free of kernel work. Variance and the curriculum effect are untested. The closest relative is random-LTD's short-sequence-first schedule.
4. **Backward-only stochastic depth for pretraining** (DropBP-style). It has a strong record in fine-tuning and is untested in pretraining, where local learning's residual loss gap suggests caution.
5. **Low-rank Wgrad with measured time at ≥1B.** INSTANT's 15x claim and GRASS's row-select are the candidates; none has measured wall-clock in pretraining against a tuned baseline.

### (b) Failure modes any new attempt must avoid

1. **Loss masking instead of compute removal.** Masking the loss (Rho-1, 80/20 entropy) or using `requires_grad` masks leaves every GEMM full size. NAT measured random masking as 0–11.5% faster at best [V].
2. **Irregular sparsity on tensor-core hardware.** meProp-style per-row top-k and ESLM's irregular skipping lose wall-clock (ESLM: 9.9–11.7 h vs 5.3 h [V]). Only gather-to-dense, 2:4, or whole-sequence/prefix structure has delivered measured speedups.
3. **Selection overhead.** Selective Backprop's remaining time is dominated by forward passes [S]. TokenSeek needs a pre-pass over the whole dataset [S]. Rho-1 needs a reference model. Selection has to reuse the training forward.
4. **Comparing against a weak baseline.** Kaddour et al. found that selective backprop, RHO loss and layer dropping lose their gains against a fully decayed LR at equal compute [V]. Report compute- or time-to-target against a tuned, decayed baseline, in wall-clock.
5. **Hiding the cost in step count.** Unbiased but noisy gradients need more steps (Bakong et al.'s epochs-vs-cost-per-epoch trade; MXFP4 MoE's +5–20% steps [V]; FP4 All the Way's √3 noise threshold late in training [S]). Measure steps-to-target, not per-step speed. Expect the method to need switching off late in training, the way NVFP4 benefits from switching to BF16 near the end [V].
6. **Silent bias from cutting gradient into dropped tokens' K/V.** TokenTune, TokenSeek and TokenDrop are biased. That is fine for fine-tuning, but unproven for pretraining, where attention patterns must be *learned* from all positions.
7. **Optimizing the wrong third.** Approximating Dgrad compounds error with depth (HLQ [S]); 2:4 sparse Dgrad gave a persistent validation-loss gap [V]. Start with Wgrad.
8. **Validating only at toy scale or on CIFAR.** meProp, RAD, Adelman, FreezeOut, ssProp and Bakong et al. are all vision/MLP-scale. ESLM stops at 1.5B on 6B tokens.
9. **Missing the interaction with FP8/FP4.** A token-subset backward has to show its gain *on top of* low-precision GEMMs, where the GEMMs are already cheap and gather, quantize and scale overheads are proportionally larger.

### (c) 2025–26 papers that could already have claimed the idea

**"Full forward, backward only on high-signal tokens, with dense structured matmuls":**
- **TokenDrop** (ICML 2026): closest; full forward, importance-scored token backward-skipping, measured 1.5x. Fine-tuning only, and the page doesn't say whether the GEMMs are gathered dense. **Read the code first.**
- **Token Hypothesis** (NeurIPS 2026, 29 Nov 2026): full forward, backward on a small position subset, causal "later positions" rule. Fine-tuning and memory framing.
- **TokenSeek** (ICLR 2026) and **TokenTune** (EMNLP 2024): same mechanism; memory claims only.
- **ESLM** (TMLR 2026): the only *pretraining* one. FLOPs saved, wall-clock lost.
- **NAT** (Mar 2026) and **PS-PPO** (ICML 2026): unbiased token subsets plus prefix truncation, measured time savings. RL only.

**"Compute low-rank dW directly":**
- **INSTANT** (ICLR 2026): low-rank projected gradients and activations in backward only, a "15x" cost claim. Read in full.
- **GRASS** (EMNLP 2024): projected gradient without materializing the full dW (row-select).
- **WTA-CRS** (NeurIPS 2023): token-sampled Wgrad, unbiased.
- **CompAct** (NAACL 2025): Wgrad from randomly projected activations.
- **Bakong et al.** (2026): optimal unbiased sparse VJPs, theory plus ViT.

**Bottom line.** Both ideas are claimed *for memory, fine-tuning, or RL*. Neither is claimed as a **measured wall-clock reduction in LLM pretraining at ≥1B against a tuned, fully decayed baseline, composed with FP8/FP4**. That combination remains open, and the main risk is the one ESLM ran into: irregular execution turns FLOP savings into wall-clock losses.
