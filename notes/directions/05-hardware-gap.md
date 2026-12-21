# 05 — The hardware gap: how far real training runs are from the GPU's limits

Survey date: 2026-12-21. Question: how much of the hardware's peak do real training runs use, where does the rest go, and is there 2x+ to win at *small* scale (under 1B params, one GPU)?

Tags: **[V]** = number read on the linked source page during this survey. **[R]** = from a search snippet, secondary source, or memory; check before quoting. **[C]** = computed here from cited inputs (arithmetic shown).

---

## 0. Bottom line

1. **Big dense runs sit at roughly 38–55% MFU**, and that number has barely moved in three years. FP8 raises tokens/s but makes MFU ill-defined. Fleet-wide, the typical production H100 job is at about 25% MFU.
2. **Small models are not automatically worse.** A tuned 125M–1B run on A100 reaches 43–61% MFU, as good as the big runs. **On H100 they lose ground**: the same 760M model drops from 57% MFU on A100 to 35% on H100. The faster GPU exposes everything that isn't a GEMM.
3. **On a tuned small stack, the remaining time goes to** (a) memory-bound elementwise ops (norm, residual, activations, casts, cross-entropy): about 40–50% of GPU time in eager mode, and about a third after fusion and compile; (b) GEMMs at d≈768 sitting near the H100's roofline ridge, so they can't reach the 70–80% that big GEMMs do; (c) host and launch overhead, which only matters at small batch; (d) the optimizer step, which is large if left unfused.
4. **Realistic hardware headroom for a well-tuned single-GPU sub-1B run is about 1.3–1.7x, not 2x+.** You can see 2x+ only against a naive baseline (eager, fp32, small batch, unfused AdamW), or by moving to a lower precision. FP8 mostly doesn't pay off at d=768 (see §4). This matches the earlier finding in `MEMORY.md` that backward compression is capped at about 1.2x. **Systems work at this scale is worth roughly 1.5x. It is not a path to an order of magnitude.**

---

## 1. Reported MFU, 2022–2026

MFU (model FLOPs utilization) = useful model FLOPs per second ÷ the hardware's peak dense FLOPs. It excludes recomputation (counting that gives HFU, hardware FLOPs utilization). H100 SXM peak dense BF16 is 989 TFLOP/s ([NVIDIA NGC recipe](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/dgxc-benchmarking/resources/llama31-405b-dgxc-benchmarking-e) [R]).

| Run | Hardware | MFU | Tag / source |
|---|---|---|---|
| Llama 3 405B, 8K GPUs, TP8 PP16 DP64, seq 8K | H100 | **43%** (430 TFLOP/s/GPU) | [V] [Llama 3 paper, Table 4](https://arxiv.org/html/2407.21783) |
| Llama 3 405B, 16K GPUs, seq 8K | H100 | **41%** (400 TFLOP/s) | [V] same |
| Llama 3 405B, 16K GPUs, seq 131K, CP16 | H100 | **38%** (380 TFLOP/s) | [V] same |
| MegaScale 175B, 12,288 GPUs | A100 | **55.2%** (1.34x Megatron-LM) | [R] [MegaScale, NSDI'24](https://arxiv.org/abs/2402.15627v1) |
| Megatron 530B, selective recompute + seq-parallel, 2240 GPUs | A100 | **54.2%** (vs 42.1% with full recompute) | [R] [Korthikanti et al.](https://arxiv.org/abs/2205.05198v1) |
| DeepSeek-V3 (37B active MoE), 2048 GPUs, FP8 | H800 | **≈35% of BF16 peak, ≈17% of FP8 peak** | [C] see below |
| TorchTitan Llama 3.1 8B, 8–128 GPUs, BF16 | H100 | **33–42%** | [V] [TorchTitan](https://arxiv.org/html/2410.06511v3) |
| Lambda: Llama 3.1 405B BF16, 128 GPUs | GB200 NVL72 | 28.6% baseline → **52.7%** tuned; 8B on HGX B200: 55.3% | [R] [Lambda MFU white paper](https://lambda.ai/hubfs/4.%20Resources/White%20Papers/Lambda%20MFU.pdf) |
| Qwen3-1.7B / 4B continued pretraining | H100 | **~20% / 18.7%** median | [R] [Mecellem report](https://arxiv.org/pdf/2601.16018) |
| 608 production training jobs (8–5,888 GPUs) | H100 | **mean 25.1% ± 10.9%** | [R] snippet of [Pedersen et al., "Instant GPU Efficiency Visibility at Fleet Scale"](https://arxiv.org/abs/2605.20799) (the abstract I read confirms 608 jobs and TFU↔MFU r=0.78; the mean itself is from the snippet) |
| Meta GEM ads model | — | 20–25% | [R] [Meta eng. blog](https://engineering.fb.com/2026/08/03/ml-applications/training-gem-at-llm-scale-meta-ads-recommendation-foundation-model/) |

**DeepSeek-V3 [C]:** the report gives 180K H800 GPU-hours per trillion tokens ([DeepSeek-V3 report](https://arxiv.org/html/2412.19437) [R], read from search results, not the page). Model FLOPs ≈ 6 × 37e9 = 2.22e11 per token. Per trillion tokens that is 2.22e23 FLOPs ÷ (180e3 × 3600 s) = **343 TFLOP/s per GPU**, which is 35% of 989 BF16 and 17% of 1979 FP8 dense. This leaves out attention and MTP FLOPs, so it is a slight underestimate. MoE all-to-all is a large part of the rest; DualPipe exists to hide it.

**An unverified claim to ignore for now.** A May 2026 X post says Meta Superintelligence Labs reached "90% MFU on H100/H200" ([post](https://x.com/isskoro/status/2054592756777922892), not fetchable). I found no paper or blog behind it. Meta's public figures are *goodput* above 85–90% on GB200 ([Unite.ai](https://www.unite.ai/meta-details-prometheus-supercluster-scaling-toward-1-million-gpus/) [R]), and goodput is a different metric. Treat it as unverified.

**Effective-time losses on top of MFU** (Llama 3, [V], [paper](https://arxiv.org/html/2407.21783)): above 90% effective training time; 419 unexpected interruptions in 54 days; a diurnal throughput swing of 1–2% from temperature-driven DVFS; power swings of "tens of megawatts" across the datacenter. Pipeline bubble fraction = (PP−1)/(V·M).

### Small runs, single node / single GPU

| Run | Hardware | MFU | Tag / source |
|---|---|---|---|
| MosaicML 125M, seq 2048, 8 GPUs | A100 80GB | **44.8%** (42.6% at seq 512, 54.1% at 64K) | [V] [llm-foundry benchmarks](https://github.com/mosaicml/llm-foundry/blob/main/scripts/train/benchmarking/README.md) |
| MosaicML 350M / 760M / 1B, seq 2048 | A100 | **51.6% / 56.9% / 59.9%** | [V] same |
| MosaicML 760M / 1B, seq 2048 | **H100** | **34.9% / 41.8%** | [V] same (no 125M or 350M H100 rows) |
| MosaicML 7B, seq 2048 | A100 / H100 | 64.2% / 46.4% | [V] same |
| llm.c GPT-2 124M, 8×A100 80GB | A100 | "up to ~60%" | [V] [llm.c #481](https://github.com/karpathy/llm.c/discussions/481) |
| llm.c GPT-2 124M, 1×A100 40GB PCIe | A100 | ~49% at 178K tok/s | [V] same |
| llm.c GPT-2 124M, 8×H100, ~4M tok/s (community report) | H100 | **≈38% (6ND), ≈43% with attention** | [C] 6×124e6×4e6/8 = 372 TFLOP/s |
| PyTorch GPT-2 124M, 1×H100, 65K-token batch, bf16+FA+compile+fused AdamW | H100 | **~30%** (~350K tok/s); 8×H100 DDP ~33% | [V] [jjschwartz](https://jjschwartz.github.io/blog/scaling-gpt2.html) |
| Same, GPT-2 1.5B, 8×H100 | H100 | 41.9% | [V] same |
| Same 124M, 1024-token batch | H100 | **4.8% → 6.8%** after fused AdamW | [V] same |

**The key pattern:** going A100 → H100 costs a small model 15–22 MFU points (760M: 56.9 → 34.9; 1B: 59.9 → 41.8) [V]. The H100 has about 3.2x the A100's BF16 FLOPs but only about 1.6–2x its HBM bandwidth, so non-GEMM work takes a bigger share of each step. Uber saw the same with Llama 2 70B on H100 vs A100 ([Uber blog](https://www.uber.com/us/en/blog/open-source-and-in-house-how-uber-optimizes-llm-training/) [R]). On Blackwell (BF16 doubled again; FA4 reports exp units and shared memory falling behind tensor cores) this gets worse.

---

## 2. Where the time goes

### 2.1 Roofline view of each transformer op (H100 BF16)

Ridge point = 989 TFLOP/s ÷ 3.35 TB/s ≈ **295 FLOP/byte** ([scaling-book roofline chapter](https://jax-ml.github.io/scaling-book/roofline) [R]; same figure in [Modal GPU glossary](https://modal.com/gpu-glossary/perf/arithmetic-intensity) [R]). A matmul [M×K]·[K×N] with large M has intensity ≈ KN/(K+N) FLOP/byte in bf16 [C].

| Op (GPT-2 small, d=768, T=1024) | Intensity | Regime |
|---|---|---|
| QKV / attn-out proj (768×768 per head group) | ≈384 [C] | **Just above the ridge.** Tile and wave quantization make it hard to exceed ~70% of peak |
| MLP up/down (768↔3072) | ≈614 [C] | Compute-bound |
| LM head (768×50257) + cross-entropy | ≈756 for the GEMM [C]; CE itself ~0 | GEMM compute-bound; CE and the softmax over 50K logits are memory-bound unless fused ([Liger](https://arxiv.org/abs/2410.10989v3) / Cut-Cross-Entropy) |
| Attention core | FA3 reaches 75% of peak forward ([FA3](https://arxiv.org/html/2407.08608v2) [R]; NeurIPS version 840 TFLOP/s [R]); backward is lower | Near compute-bound at T≥1K; poor at small T/head dim |
| LayerNorm/RMSNorm, residual add, GELU/SwiGLU, dropout, casts | ~0.5–2 | **Memory-bound.** Their whole cost is bytes |
| AdamW step | ~1 (reads and writes ~16 B/param) | Memory-bound. Unfused, it is thousands of tiny kernels |

At d=768 the projection GEMMs sit within about 1.3x of the ridge. That is the basic reason small models can't reach the 60–75% big-GEMM MFU even with perfect fusion. At d≥2048 the problem goes away, which is why 1B models do better than 125M ones on H100.

### 2.2 Measured breakdowns

- **BERT, 2020 (classic):** tensor contractions are over 99% of FLOPs but only **61% of runtime**; **37%** is memory-bound normalization and elementwise ops. Fusion gave 1.30x per layer and 1.19x end-to-end ([Ivanov et al., "Data Movement Is All You Need"](https://arxiv.org/abs/2007.00072v3) [R]).
- **nanoGPT 124M, RTX A4500, bf16, B=12, T=1024** ([vlad777442/nanogpt-cuda-fusion](https://github.com/vlad777442/nanogpt-cuda-fusion) [V]):
  - GEMM is **53% of GPU time** in eager mode: 121.6 of 228.7 ms per step.
  - LN plus residual is 23.0 ms, dtype casts and copies 25.6 ms, GELU plus bias-grad 11.7 ms, cross-entropy 15.7 ms.
  - Fused + `torch.compile` cuts the non-GEMM total from 107 to 66 ms. Step time goes 234 → 195 ms (**1.20x**). GEMM is then about 66% of GPU time.
  - Fused kernels reach 86–92% of peak DRAM bandwidth, so the non-GEMM ops are already at *their own* roofline. The only further win is not doing them, by fusing them into GEMM prologues and epilogues.
  - The GPU is **99.6% busy** at this batch. In the small shakespeare config (B=64, T=256) the GPU is **idle about 25% of the fused step**, and CPU enqueue takes 31–33 ms per step, so that config is launch-bound.
- **Incremental single-H100 ladder, GPT-2 124M** ([jjschwartz](https://jjschwartz.github.io/blog/scaling-gpt2.html) [V], 1024-token batch):

  | Step | Gain |
  |---|---|
  | bf16 | +59% |
  | FlashAttention | +12% |
  | `torch.compile` | +15% |
  | **fused AdamW** | **+42%** |
  | TF32 | ~0 |
  | Batch raised to 65K tokens | **4.5x** more tokens/s (MFU ~7% → ~30%) |

  At small batch the **optimizer step and launch overhead dominate**.
- **Llama 3 8B FSDP on 8×MI300X** ([Chopper](https://arxiv.org/html/2512.08242v1) [V]):
  - GEMMs are about 60% of forward and backward time.
  - Launch overhead matters at small batch and sequence.
  - **DVFS / frequency throttling is the single largest loss term**, larger than utilization, overlap, or launch loss. FSDPv2 runs about 20–25% higher clocks at the same power.
  - FlashAttention backward at batch 1 is slower than at batch 2.
- **Distributed Muon (Motif):** 78% GEMM, 7% sharded param update, 15% non-overlapped communication ([Motif docs](https://huggingface.co/Motif-Technologies/optimizer/blob/64757cb1934a9fbba1b51fc8fc8f59a0abe2a7bd/docs/muon/main.tex) [R]).

### 2.3 By category

| Loss | Large multi-node runs | Small single-GPU runs |
|---|---|---|
| **Memory-bound elementwise ops** | ~10–20% after fusion (TE/Megatron fuse aggressively) | **~35–47% eager, ~30–35% after fusion+compile** [V, A4500] |
| **GEMM below peak** | Big GEMMs reach ~70–80% of peak | d=768 GEMMs near the ridge; FA backward lags |
| **Communication** | MegaScale and DualPipe exist because of this. ~10% gap in [PyTorch FSDP traces](https://pytorch.org/blog/maximizing-training/) [R]; 15% in the Motif Muon breakdown [R] | 0 on 1 GPU; ~3 MFU points for 8×H100 DDP [V jjschwartz] |
| **Pipeline bubbles** | (PP−1)/(V·M) [V Llama 3]; DualPipe reduces them [R] | n/a |
| **Kernel launch / host** | Hidden at large batch; CUDA graphs give 16–24% on GPT-OSS-20B and 22% on Qwen3-30B-A3B ([Megatron Bridge docs](https://docs.nvidia.com/nemo/megatron-bridge/nightly/training/cuda-graphs.html) [R]) | **Dominant at small batch** (25% idle [V]). ~2.1 µs per launch on H100, 1.3 µs with CUDA graphs ([Hazy](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles) [V]) |
| **Optimizer step** | Muon FLOP overhead ≤ Tm/B: 0.7% for the speedrun, 0.5% for 405B ([Keller Jordan](https://kellerjordan.github.io/posts/muon/) [V]). Newton–Schulz is 8.8% of wall time on a 1B single GPU ([Spectral Allocation](https://arxiv.org/pdf/2608.25990) [R]). Distributed Shampoo ≤10% per iteration ([Shi et al.](https://ar5iv.arxiv.org/html/2309.06497) [R]); DASH gives 4.83x faster Shampoo steps ([DASH](https://arxiv.org/html/2602.02016v1) [R]) | **Unfused AdamW costs 30%** of step time at small batch (+42% when fused) [V]. Muon's FLOP overhead is tiny, but its wall time is larger than its FLOPs because NS on 768×768 matrices runs at low utilization |
| **Recomputation** | Full recompute costs 30–40% time; selective costs 2.7% FLOPs and saves 70% of activation memory [R Korthikanti] | Usually unnecessary under 1B on 80 GB; matters on a 16 GB Mac |
| **Data loading** | Normally overlapped; shows up as stragglers | Negligible with pre-tokenized memmap (nanoGPT style) [R] |
| **Frequency / power (DVFS)** | Diurnal 1–2% [V Llama 3]; MI300X: the largest term [V Chopper] | Unmeasured for small runs (see opening C) |

---

## 3. Kernel fusion, compilers, megakernels

- **FlashAttention:**
  - FA2 used ~35% of H100 peak.
  - FA3 reaches 740 TFLOP/s fp16 (75%), and ~1.2 PFLOP/s in FP8; NeurIPS version: 840 TFLOP/s BF16, 1.3 PFLOP/s FP8 ([FA3](https://arxiv.org/html/2407.08608v2) [R]).
  - FA4 on B200: ~1605–1613 TFLOP/s, **~71%** of peak; 1.3x over cuDNN 9.13 and 2.7x over Triton. Argues that the exp units and shared-memory bandwidth haven't kept up with tensor cores ([FA4, MLSys'26](https://arxiv.org/html/2603.05451) [R]).
- **ThunderKittens:** matches cuBLAS GEMM and FA3 forward, and is **10–40% faster on attention backward** ([TK, ICLR'25](https://arxiv.org/html/2410.20399) [R]).
- **Liger Kernel:** +20% throughput and −60% memory on average vs HF Transformers ([Liger](https://arxiv.org/abs/2410.10989v3) [R]); the torchtune 1B integration gave −47% peak memory and only a "marginal" throughput gain ([PyTorch blog](https://pytorch.org/blog/peak-performance-minimized-memory/) [R]). **Mostly a memory win, and it only beats a weak (HF eager) baseline.**
- **TorchTitan, Llama 3.1 8B, H100** ([V](https://arxiv.org/html/2410.06511v3)):
  - `torch.compile`: +6.6% on 8 GPUs, +14.8% on 128 GPUs.
  - Adding Float8: +50% and +65% cumulative (FP8 alone ≈ +41–44% [C]).
- **Megakernels / "no bubbles":**
  - The Hazy Llama-1B decode megakernel reaches 78% of H100 bandwidth vs ≤50% for vLLM/SGLang. It is 2.5x faster than vLLM on H100 and 3.5x on B200 ([V](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)).
  - Mirage MPK: up to 1.7x lower latency ([MPK](https://arxiv.org/html/2512.22219v1) [R]).
  - **All of these are inference / decode.** No published persistent kernel covers a full training backward pass. Olmo-core's MegaMoE training prototype was dropped before production ([Olmo-core MoE](https://arxiv.org/pdf/2611.18956) [R]). Cohere argues training GEMMs are large enough that ordinary kernels suffice ([Cohere](https://cohere.com/blog/megakernels) [R]). AutoMegaKernel trails cuBLAS on A100/H100 because of cross-SM sync ([R](https://arxiv.org/abs/2606.09682)).
- **CUDA graphs / `reduce-overhead` for small training:**
  - No published nanoGPT-training number found.
  - Vendor claims: 30–35% for GNNs ([Kumo](https://kumo.ai/pyg/production/torch-compile/) [R]).
  - Reported NaNs with reduce-overhead at scale ([PyTorch forum](https://discuss.pytorch.org/t/nans-with-torch-compile-inductor-mode-reduce-overhead-oom-with-backend-cudagraphs/224248) [R]).

**Takeaway:** fusion recovers the memory-bound slice, which is up to ~1.2–1.3x on a small model ([V] A4500: 1.20x). Graphs and megakernels recover the launch slice, which is only large at small batch. Neither moves the GEMM ceiling.

---

## 4. Precision

FP8 gives about 1.4x over bf16 at 8B ([V] TorchTitan). For d=768 models the GEMMs are too small: FP8 scaling and casting overhead and the near-ridge intensity eat most of the gain. torchao's guidance is that float8 pays off for large M, K, N ([R], unverified page). DeepSeek-V3's FP8 run still used only ~17% of FP8 peak [C]. **Treat FP8 as ≤1.1–1.2x below 350M unless measured otherwise.** It is worth one cheap measurement (opening A).

---

## 5. Energy (joules per token)

- **Rough GPU-only figures [C]:**
  - H100 at 700 W TDP running GPT-2 124M at ~350K tok/s: **~2 mJ/token**.
  - Llama 3 405B at 430 TFLOP/s/GPU: 6×405e9 = 2.4e12 FLOP/token → ~177 tok/s/GPU → **~4 J/token** at 700 W, before cooling, network and host.

  These are upper bounds on board power.
- **Perseus (SOSP'24):** removes "energy bloat" from pipeline imbalance and stragglers. Up to 28.5% energy saved on real GPUs (30% emulated) with no throughput loss ([Perseus](https://arxiv.org/html/2312.06902v3) [R]). Zeus, its predecessor, does single-GPU power-limit and batch-size tuning, but Perseus notes Zeus ignores intrinsic bloat ([R]).
- **TokenJoule:** runs with runtimes within 10% of each other can differ by up to **6.6x in energy per GPU**, so runtime is a poor proxy for energy ([TokenJoule](https://arxiv.org/pdf/2611.31509) [R]; unusual arXiv ID, so verify).
- **Chopper (MI300X):** DVFS is the largest loss term, and FSDPv2 gets 20–25% higher clocks at equal power ([V](https://arxiv.org/html/2512.08242v1)). Memory-bound phases run below the power cap, and compute-bound phases hit it.
- **Implication:** in memory-bound phases, lowering the SM clock costs little time and saves power. A small-model step is ~35% memory-bound (§2.2), so that is the slice to target.

---

## 6. Apple Silicon (MPS / MLX) vs NVIDIA

- **Peak and measured:**
  - Base M4 GPU: measured GEMM ~2.9 TFLOP/s FP32 via MPS, 63% of theoretical ([Apple vs Oranges](https://arxiv.org/pdf/2502.05317) [R]).
  - ~2.78 TFLOP/s bf16 in MLX on a fanless M4 Air ([dev.to](https://dev.to/tinyalg/278-tflops-on-a-fanless-macbook-air-benchmarking-apples-m4-with-mlx-38n4) [R]).
  - PyTorch MPS fp16 on M4: 2.83 TFLOP/s, *slower* than M3 at 3.20 ([Apple forums](https://developer.apple.com/forums/thread/778692) [R]).
  - That is about **1/350 of an H100's BF16 peak**. Bandwidth is ~120 GB/s on base M4 [R], about 1/28 of an H100. The ridge point is therefore ~25 FLOP/byte [C], so *more* ops are compute-bound on the Mac than on the H100.
- **Training measurements:**
  - [Feng et al. 2025](https://arxiv.org/abs/2501.14925v1) (M2 Pro/Max/Ultra vs four NVIDIA GPUs) finds a large, consistent gap when both have enough memory, and attributes it to BLAS throughput and memory management [R].
  - GPT-2 124M on an M3 via MPS: 1,499 tok/s at a 1024-token batch, vs 27,026 tok/s on H100 at the same config (fp32) ([V jjschwartz](https://jjschwartz.github.io/blog/scaling-gpt2.html); the post also says 1,149 in one table). At a tuned H100 batch (350K tok/s) the gap is ~200x.
- **MLX vs MPS:** the evidence is thin and dated. One small-model M1 benchmark shows MLX at about 2x PyTorch-MPS on GPU training ([mlx-benchmarks](https://github.com/richiksc/mlx-benchmarks) [R]). A GCN study found MLX 2.34x faster on M1 Pro but no difference on M3 Max ([TDS 2023](https://towardsdatascience.com/mlx-vs-mps-vs-cuda-a-benchmark-c5737ca6efc9) [R]).
- **What this means for prototyping on a 16 GB Mac:**
  - Algorithmic results (tokens-to-target, loss per step) transfer to NVIDIA.
  - **Systems results don't.** The bottleneck mix is different: ridge ~25 vs ~295 FLOP/byte, no FlashAttention-class kernels, different launch costs.
  - A fused-kernel speedup on MPS says almost nothing about H100. Measure systems ideas only on rented NVIDIA hardware.

---

## 7. Where the largest gap is at small scale (under 1B, one GPU)

A tuned single-H100 124M–350M run is around 30–45% MFU (§1). An estimated ceiling [C, Amdahl over §2.2]:

- GEMMs: ~55–60% of step time, at ≤70–75% of peak for d=768 shapes.
- Attention: FA3-class, ~60–70%.
- Elementwise ops: fused into GEMM epilogues, nearly free.
- Optimizer: fused and overlapped.
- Launch: zero with graphs or a persistent kernel.

That puts the achievable ceiling at **~60–65% MFU**, so **~1.4–1.7x headroom** over a good PyTorch baseline. The breakdown:

| Gap | Size on H100, 124M, large batch | Size at small batch |
|---|---|---|
| Memory-bound elementwise not fused into GEMMs | **~1.2–1.3x** (largest) | same |
| Small-GEMM inefficiency at d=768 (tile/wave quantization, near the ridge) | ~1.1–1.2x | larger |
| Launch / host idle | ~1.0x (GPU 99.6% busy) | **up to 1.3x+** (25% idle measured) |
| Optimizer step | ~1.05x if fused | up to 1.4x if unfused |
| FP8 | ≤1.1–1.2x (unmeasured at this size) | — |

**2x+ only exists relative to a bad baseline, or through algorithmic levers** (fewer tokens to target), which are outside this note. That is consistent with the goal in `efficient-training-goal.md`: GPU-level work at this scale is a ~1.5x multiplier on top of any algorithmic gain, not a substitute for one.

---

## 8. Unclaimed openings a small researcher can test

Novelty was checked with web searches on 2026-12-21. "Open" means the searches found no paper or blog doing it, not that none exists.

### A. Roofline attribution of a sub-1B step across GPU generations, explaining the A100→H100 MFU drop. **Partially open.**

- **Prior work:**
  - Single-GPU category breakdowns exist on an A4500 ([vlad777442](https://github.com/vlad777442/nanogpt-cuda-fusion)) and as an incremental ladder on H100 ([jjschwartz](https://jjschwartz.github.io/blog/scaling-gpt2.html)).
  - MFU tables exist ([llm-foundry](https://github.com/mosaicml/llm-foundry/blob/main/scripts/train/benchmarking/README.md)).
  - A profiling tutorial exists ([underfit](https://blog.underfit.ai/profiling-101-nanogpt)), with no numbers.
  - **No published nanoGPT-scale roofline plot** and no per-op attribution of why the same 760M model loses 22 MFU points on H100.
- **Test:**
  - Models: GPT-2 124M and 350M, plus a 760M, on A100, H100, and if possible B200.
  - Capture a `torch.profiler` / nsys trace, run ncu on the top ~20 kernels, and put each kernel on the roofline (achieved FLOP/s and bytes vs analytic minimum).
  - Report the share of step time per category and each category's distance to its own roof.
  - Then measure the cheap fixes: CUDA graphs (`reduce-overhead`), fused AdamW, Liger CE, FP8 via torchao.
- **Cost:** a few hours of 1×H100 at ~$2–3/h, so **$10–30**.
- **Expected result:** a quantified ~1.4–1.7x ceiling, and the answer to whether FP8 helps at d=768. Useful as a map; modest as a paper.

### B. A persistent training megakernel (forward + backward + optimizer) for a small model. **Open, but expensive.**

- **Prior work:** every published megakernel is for inference. The one training prototype (Olmo-core MegaMoE) was dropped.
- **Payoff** comes only where the step is launch- or bubble-bound: small batch, short sequence, many small layers. There the measured 25% idle plus kernel-boundary drain (Hazy's argument) could give 1.3–1.5x. At large batch the gain falls to roughly the fusion slice, ~1.2x.
- **Cheap first test (an afternoon):** CUDA-graph the whole nanoGPT training step on 1×H100 at batch sizes 1K–64K tokens, and plot speedup vs batch. If graphs alone recover most of it, the megakernel isn't worth building.
- **Headroom:** ≤1.3x at batch sizes people actually use. Only worth it if your algorithm *needs* small batches; some sample-efficiency results favor them.

### C. Energy per token vs clock and power cap for small-model training. **Partially open.**

- **Prior work:**
  - Zeus did single-GPU power-limit tuning for older DNN workloads.
  - Perseus covers pipeline imbalance.
  - Chopper shows DVFS dominates losses on MI300X.
  - None found that measures J/token vs MFU for sub-1B LM training on H100, split by phase (memory-bound elementwise and optimizer vs GEMM).
- **Test:**
  - Sweep `nvidia-smi -pl` and locked clocks for a 124M run.
  - Log NVML energy per step, and use Zeus for per-phase energy.
  - Try per-phase clock switching: low clocks during memory-bound kernels.
- **Cost:** ~$10.
- **Expected:** **10–30% fewer joules per token at under 5% time cost** (speculative, based on the ~35% memory-bound share). That is an energy win, not a time win.

### D. (Low priority) How well do Mac results transfer? MLX vs MPS training MFU on M-series for nanoGPT. **Open-ish but low value.**

The literature is thin and dated (2023 GCN tests, M2-era profiling). It is useful only to decide how much prototyping to do on the Mac. Prediction: algorithmic deltas transfer and systems deltas don't.

**Recommendation:** run A first. It is the cheapest, it calibrates every later systems claim, and it tells you whether B or C is worth doing. Don't expect a 2x systems win at under 1B on one GPU. The literature and the arithmetic both put the ceiling at about 1.5x over a tuned PyTorch baseline.
