# Novelty check: noise-budgeted precision (checked 2026-12-21)

**Idea under test.** Pick the numeric precision of each training matmul (forward, input-gradient/dgrad, weight-gradient/wgrad; per layer; per training phase) so that the quantization error it injects into the gradient stays below the gradient's own minibatch (SGD) noise, measured online. Motivation: on our 4.8M char-GPT the relative minibatch noise grows from ~0.1 (step 0) to ~1.8 (step 2000), so tolerable precision should fall over training, possibly to FP4 or lower for most matmuls, giving a 2x+ arithmetic gain over FP8, with precision set by a measured noise budget instead of a fixed recipe.

## Evidence tags

- **[V]** I opened the source page (arXiv abstract/HTML, patent page, vendor blog) during this check and the claim is on it.
- **[S]** From a search-result extract, not the page itself. Probably right; check before quoting.
- **[R]** Recalled, not re-checked.

---

## 1. Verdict: PARTLY CLAIMED

Every ingredient is published. The specific combination is not.

**Claimed:**
- *Changing precision during LLM training, per layer, with a periodic data-driven re-allocation:* SNIP (ASPLOS 2026) and Q-PACE (Oct 2026).
- *Comparing quantization noise to the gradient online and switching precision when it gets too large:* FP4 All the Way (NeurIPS 2025). It compares against the **gradient norm**, not the minibatch noise, and switches **up**, once.
- *Monitoring gradient noise, with quantization noise as one input, and adjusting precision to keep it in a target range:* a granted Microsoft patent (US 12,190,235 B2, filed 2021). The independent claims are broad: monitor training statistics, keep one in a predetermined range, precision higher near the input than near the output.
- *Trading bits against batch size because stochastic-rounding noise averages over the batch like SGD noise:* Liu et al., EMNLP Findings 2025. Their rule of thumb is that 1 bit fewer is roughly offset by 2x batch.
- *Precision schedules that change over time:* FracTrain, CPT, MuPPET and AdaPT (CNN era), and the NVFP4 late-BF16 switch.

**Unclaimed, as far as this search reaches:**
1. An **online controller whose budget is the measured minibatch gradient variance** (the McCandlish noise term), not the gradient norm (FP4 All the Way), a curvature-weighted loss proxy (Q-PACE), or loss and weight divergence (SNIP).
2. Applied **separately to dgrad and wgrad** per layer. SNIP and Q-PACE give a layer's three GEMMs one precision, or keep backward uniformly FP4.
3. Allowed to move precision **down** as the noise grows, not only up at the end.

A defensible framing that I found nowhere stated as a method: the noise budget is the right criterion for the **backward** GEMMs only, because backward precision acts like lost data/batch (Quartet's eff_D), while forward precision acts like lost parameters (eff_N) and needs a different criterion.

**Caveats on novelty.**
- Q-PACE and SNIP are the nearest published *systems*. A reviewer will see the idea as "SNIP/Q-PACE with a different sensitivity score".
- The Microsoft patent covers the *control-loop* framing broadly. Read its claims before building a product on this; it is no bar to publishing research.
- The search could miss a 2026 workshop paper or an internal lab recipe (e.g. Nemotron or TML internals).

---

## 2. Closest prior work

Ordered by closeness to the idea.

### 2.1 FP4 All the Way: Chmiel, Fishman, Banner, Soudry. NeurIPS 2025 spotlight ([arXiv 2505.19115](https://arxiv.org/abs/2505.19115), [HTML v2](https://arxiv.org/html/2505.19115v2))
- **What it does.** Fully quantized training with NVFP4 (block 16, E4M3 scales). Round-to-nearest in the forward pass, stochastic rounding on neural gradients in backward and update [V]. It derives a threshold: **quantized training stops helping when the gradient norm falls below ≈ √3 × the quantization noise** [V, abstract]; per coordinate, σ_crit = ‖∇L‖/√(3d) [V].
  - In a 60M Llama they monitor ‖∇L‖/(σ_q√d) online and switch the backward and update GEMMs to higher precision at iteration 1000 [V].
  - At 7B it is not ratio-triggered. Instead a fixed **QAF** phase runs: 40B tokens with BF16 backward/update and NVFP4 forward, after 1T FP4 tokens [V].
- **Gain.** No measured speedup; Gaudi2 has no FP4 hardware. The authors *estimate* 35–40% time-to-train over FP8 [V]. Quality: zero-shot avg 44.46 (FP4) → 45.75 (+QAF) vs 45.63 BF16 [V]. Scale: 7B, 1T tokens, 256 Gaudi2 [V].
- **Difference.**
  - It compares quantization noise to the **full gradient signal**, not to minibatch noise. The derivation does not model SGD sampling noise [V].
  - Its conclusion goes the *opposite* way: late in training the gradient shrinks, so it raises precision.
  - It makes one global switch, not per-GEMM/per-layer control.
- **Why it matters most.** It is the published counter-argument to the idea; see §3.

### 2.2 Q-PACE: Volkova, Ansaripour, Schultheis, Lampert, Alistarh. Oct 2026 ([arXiv 2610.09183](https://arxiv.org/abs/2610.09183), [HTML](https://arxiv.org/html/2610.09183v1))
- **What it does.** Periodic per-layer precision allocation during pretraining and SFT. Formats: NVFP4, MXFP6, MXFP8, BF16 [V]. A second-order loss model (per-layer curvature α_i × quantization MSE) is fit with forward-only noise injection and solved as a knapsack [V].
  - It re-calibrates every τ steps. More than about 5 reallocations per run gave no gain at 350M [V].
  - The allocation moves mostly early to mid training, then stabilises: K/V get promoted to BF16, MLP share grows [V].
- **Gain.** Recovers up to **81% of the FP4→FP8 loss gap** (500M, 6.5-bit budget) and saves ≈1 bit/param at matched loss with AdamW [V]. **Reports memory and loss, not throughput** [V]. Scale: 350M–4B, up to 105B tokens, WSD schedule [V].
- **Difference.**
  - Its criterion is loss sensitivity (curvature), with **no model of SGD noise** [V].
  - Forward and backward share one precision. An ablation keeps backward uniformly FP4 and finds forward error alone predicts loss impact (r = 0.98) [V].
- **What it implies for us.** It *undercuts* the idea's emphasis on backward. In Q-PACE's data, backward error barely predicts loss.

### 2.3 SNIP: Pan, Yang, Yang, Mahlke. ASPLOS 2026 ([arXiv 2602.01410](https://arxiv.org/abs/2602.01410), [HTML](https://arxiv.org/html/2602.01410))
- **What it does.** A per-linear-layer choice of FP8 or FP4 for inputs, weights and gradients, re-solved periodically with an ILP under an FP4-FLOPs budget [V]. Criteria: forward loss divergence ΔL plus weight divergence ΔW after an optimizer step, both estimated by Gaussian perturbation [V].
  - Recommended re-solve interval is about 100k steps. Assignments were stable from 5k to 50k steps; at 240k steps more layers moved to FP8 [V].
- **Gain.** "Up to 80% FLOPs reduction" counted as the **FP4 FLOP fraction**, with **fake quantization and no wall-clock** [V]. Quality at TinyLlama 50k steps, 75% FP4: 44.21 vs 44.22 BF16 [V]. Scale: 1B–70B, but short **resumed** runs on about 1% of the data [V].
- **Difference.**
  - No comparison against SGD noise [V].
  - Granularity is per layer, not per GEMM [V].
  - Its observed drift goes toward *more* precision late, again against the idea's premise.

### 2.4 Microsoft patent: "System for training an artificial neural network", US 12,190,235 B2. Golub, Zhao, Chung, Burger, Darvish Rouhani, Yang, Fusi; filed 2021-01-29, granted ([Google Patents](https://patents.google.com/patent/US12190235B2/en))
- **What it covers.**
  - Monitor gradient noise, "expressed as the signal-to-noise ratio of the gradient", which "may be a function of a quantization noise to signal ratio (QNSR)" [V].
  - Adjust training parameters, including precision, "to maintain the gradient noise within a predetermined range" [V].
  - It notes smaller batches add gradient noise and fewer bits add quantization noise [V], and cites McCandlish et al. [V].
  - Independent claims: keep a monitored statistic in range, with precision **higher near the input than near the output** [V].
- **Gain.** None reported (patent).
- **Difference.**
  - It does not explicitly compare quantization noise against the minibatch noise as a budget [V].
  - It does not describe lowering precision over training time [V].
  - There is no LLM-scale evidence.
- **What it implies for us.** Conceptually the closest. It matters for IP, not for publication.
- A related, abandoned Microsoft application, "Scaled learning for training DNN" ([US20200202213A1](https://patents.google.com/patent/US20200202213A1/en)), has a per-layer quantization noise-to-signal metric and suggests "increasing the SGD batch size as the noise-to-signal ratio increases" [V].

### 2.5 NVIDIA, Pretraining LLMs with NVFP4. 2025 ([arXiv 2509.25149](https://arxiv.org/abs/2509.25149), [HTML v2](https://arxiv.org/html/2509.25149v2))
- **What it does.** A fixed recipe: NVFP4 for Fprop/Dgrad/Wgrad in most layers, with the first 2 and last 8 blocks (16% of linears) kept in BF16 [V]. A 16×16 random Hadamard transform is applied on **Wgrad only** (it hurt Fprop/Dgrad) [V]. Stochastic rounding on gradients; round-to-nearest-even elsewhere [V].
- **Precision switching.**
  - Switching to BF16 at 8.2T of 10T tokens makes the loss match FP8 [V].
  - **Forward-only** switching recovers most of the gap (relative loss error 1.5% → 0.5%) for about 6% extra BF16 compute [V].
  - **Backward-only switching gave no comparable improvement** [V].
  - The loss gap stays <1% in the stable phase and widens to >1.5% during LR decay [V].
- **Gain.** Quality comparable to FP8: MMLU 76.57 vs 77.36 [V]. Hardware: FP4 is 2x FP8 math on GB200 and 3x on GB300 [V]. No end-to-end speedup is stated in what I read. Scale: 12B hybrid Mamba-Transformer, 10T tokens [V].
- **Difference.** The schedule is hand-set and global.
- **What it implies for us.**
  - It supports the **backward half** of the idea: backward precision can stay low to the end.
  - It contradicts the **forward half**: the forward pass needs *more* precision late.

### 2.6 Quartet: Castro, Panferov, …, Alistarh. NeurIPS 2025 ([arXiv 2505.14669](https://arxiv.org/abs/2505.14669), [HTML v4](https://arxiv.org/html/2505.14669v4)), and Quartet II ([arXiv 2601.22813](https://arxiv.org/abs/2601.22813))
- **What it does.** MXFP4 for all three GEMMs, all through training, with **no schedule** [V]. Its scaling law is L(N, D, P_fwd, P_bwd) with **forward precision → eff_N** (effective parameters) and **backward precision → eff_D** (effective data) [V].
- **Gain.**
  - On RTX 5090, kernel-level: forward up to 2x over FP8, backward up to 1.5x, a transformer block up to ~1.6x over FP8 and 2.9x over BF16 [V].
  - Scale: 30M–200M for the law, 7B stability check [V].
  - Quartet II (NVFP4, an unbiased MS-EDEN rounding with ">2x lower error than SR") reports up to 4.2x over BF16 on Blackwell kernels, at up to 1.9B params / 38B tokens [V].
- **Difference.** Static precision throughout.
- **What it implies for us.** Its eff_D formalises the idea's premise. Backward quantization costs *data*, which is what extra gradient noise does. That points to a noise budget on backward only.

### 2.7 Liu, Andronic, Gündüz, Constantinides: Training with Fewer Bits. EMNLP Findings 2025 ([ACL Anthology](https://aclanthology.org/2025.findings-emnlp.784), [arXiv 2511.00874](https://arxiv.org/abs/2511.00874))
- **What it does.** An analysis of minibatch SGD with stochastic rounding [S]:
  - Variance from rounding per-sample activations and gradients **decays as 1/b**, like sampling noise.
  - Weight-quantization bias does not.
  - Rule of thumb: 1 bit fewer ≈ 2x batch.
- **Gain.** Image classification and LLM fine-tuning; no pretraining speedup [S].
- **Difference.** A static batch-for-bits trade-off, with no online per-GEMM control.
- **What it implies for us.** It is the theory piece the idea would cite. Because rounding noise scales like 1/b, the ratio ρ = σ²_quant / σ²_SGD is roughly **batch-independent**, so a noise budget is a well-posed, stable control target.

### 2.8 What the Loss Curve Misses: Lu & Zhang. Nov 2026 ([arXiv 2611.12832](https://arxiv.org/abs/2611.12832))
- **What it does.** Measures how fast models acquire rare facts under NVFP4 vs BF16 [V]:
  - NVFP4 needs 1.32x (synthetic data) and 1.52x (mixed) the exposures to reach the same recall, while validation loss differs by only 0.5–2%.
  - "**Zero-mean gradient noise reproduces the cost of quantizing only the backward pass, which barely moves the loss.**"
  - Raising the LR does not recover it.
- **Gain.** None (a cost paper).
- **What it implies for us.** This is the main **risk paper**. A controller that keeps gradient-noise inflation small, judged by loss, can still slow knowledge acquisition by 1.2–1.5x.

### 2.9 Older dynamic and progressive precision (CNN era)
- **FracTrain**, Fu et al., NeurIPS 2020 ([paper](https://proceedings.neurips.cc/paper/2020/file/8dc5983b8c4ef1d8fcd5f325f9a65511-Paper.pdf)).
  - Progressive precision that **rises** over training, plus input-dependent per-layer precision [S].
  - Gain: 77.6% compute and 53.5% latency savings, ResNet-74/CIFAR-10 [S].
- **CPT**, cyclic precision training, ICLR 2021 spotlight ([arXiv 2101.09868](https://arxiv.org/abs/2101.09868)). Cycles precision between two bounds found by a range test [V]. Claims wider minima [V].
- **MuPPET**, Rajagopal et al., ICML 2020 ([PMLR](https://proceedings.mlr.press/v119/rajagopal20a.html)).
  - Switches fixed-point precision **up** at run time using inter-epoch **gradient diversity**; word length is global [S].
  - Gain: up to 1.84x (avg 1.58x) wall-clock on Turing, ImageNet CNNs [S].
  - This is the oldest "a gradient statistic decides precision" method.
- **AdaPT** ([arXiv 2107.13490](https://arxiv.org/abs/2107.13490)). Per-layer fixed-point precision switched between epochs on information-theoretic criteria. 1.27x, from a modelled speedup [V].
- **APT** ([arXiv 2012.12775](https://arxiv.org/abs/2012.12775)). Layer-wise dynamic precision by "training progress"; >50% energy and memory savings [V].
- **Shared direction.** All of them go **low → high** precision over training, the *reverse* of this idea. None measures SGD noise as the budget.
- **One descending schedule exists.** Continual QAT, 16-bit → 1.58-bit ([arXiv 2502.11895](https://arxiv.org/abs/2502.11895)): starting in 16-bit and switching to ternary beats ternary-from-scratch [V]. It is motivated by inference quantization, not noise.

### 2.10 Others worth knowing (each checked once)
- **Kumar et al., Scaling Laws for Precision**, ICLR 2025 oral ([arXiv 2411.04330](https://arxiv.org/abs/2411.04330)).
  - Low-precision training shrinks the *effective parameter count*; the law covers mixed precisions across model parts [V].
  - "Training larger models in lower precision may be compute optimal" [V].
  - Up to 1.7B / 26B tokens [V].
  - It models no schedule and no noise.
- **Full-Stack FP4** ([arXiv 2607.04422](https://arxiv.org/html/2607.04422)).
  - It repeats FP4-All-the-Way's "gradient signal weakens while quantization noise stays constant" and proposes per-module/per-stage enabling as **future work, untested** [V].
  - 3B / 64B tokens, 0.84% loss gap. 2.5–2.83x vs BF16, measured on 4 blocks on one RTX 5090, not end to end [V].
- **Thinking Machines, End-to-end 4-bit training** ([blog, 2026-11-13](https://thinkingmachines.ai/blog/end-to-end-4-bit-training/)).
  - NVFP4 forward, **MXFP8 backward**, last ~16.6% of layers in MXFP8; fixed for the whole run [V].
  - Measured **8% wall-clock** gain in pretraining (20% in RL) over all-MXFP8 at production scale, at ~2% compute-efficiency cost [V].
  - Note: they put the *backward* in higher precision, citing bias compounding [V].
- **Zhou et al.**, FP4 for pretraining ([arXiv 2502.11458](https://arxiv.org/abs/2502.11458)). Module- and stage-specific precision with a "target precision training schedule"; theoretical cost only [V].
- **What Matters for NVFP4 Training?** ([arXiv 2610.24343](https://arxiv.org/abs/2610.24343)). 8B and 30B-A3B MoE, up to 1T tokens. Finds "not all backward-pass tensors benefit equally from de-biasing" [V].
- **DPQuant** (ICLR 2026, [arXiv 2509.03472](https://arxiv.org/abs/2509.03472)). In DP-SGD, the injected noise *amplifies* quantization variance rather than masking it [V]. It is a counterpoint to "noise hides quantization".

---

## 3. Realistic ceiling and main risk

### 3.1 What the hardware rewards
| Hardware | Fastest training-usable format | Dense rate vs FP8 | Source |
|---|---|---|---|
| H100 / H200 (Hopper) | FP8 | no FP4 tensor cores, so FP4 gains nothing | [R] |
| B200 / GB200 | NVFP4 / MXFP4 | 2x (9 vs 4.5 PF dense) | [S]; 2x on GB200 [V] (NVFP4 paper) |
| B300 / GB300 | NVFP4 | ~3x (13.5–15 PF FP4; FP8 figure disputed) | 3x [V] (NVFP4 paper); spec numbers conflict [S] |
| RTX 5090 (consumer Blackwell) | NVFP4 / MXFP4 | ~2x on Quartet's kernels at block level (1.6x training block) | [V] Quartet; spec FP8 accumulate modes ambiguous [S] |
| AMD MI355X | MXFP4 **and MXFP6 at the same rate** | 2x (10.1 vs 5 PF) | [S] (AMD product page) |
| This Mac (MPS) | none below BF16/FP16 | none, so everything here is simulated | — |

Consequences:
- **There is no tensor-core format below 4 bits** on any of these. "FP4 or lower" has a hard floor at FP4. Below that you can only save on memory or communication.
- **The menu is two or three rungs, not a continuum:** BF16 → FP8 → FP4. FP6 runs at the FP4 rate on AMD MI355X [S], but only at the FP8 rate on Blackwell (MXFP6 = MXFP8 = 2x BF16 in the NVFP4 paper's table [V]).
- **The baseline already exists.** The "2x over FP8" arithmetic gain is what *static* NVFP4 recipes already take (NVFP4, Quartet, TML). The idea's extra gain over them is **quality at fixed precision mix, or a safer, larger FP4 share**, not a new speed tier.

### 3.2 Arithmetic ceiling (back of envelope)
Assumptions: matmuls are ~70–85% of step time at scale [R], and backward GEMMs are 2/3 of matmul FLOPs.
- **All backward GEMMs FP8 → FP4 at 2x, forward kept FP8:** matmul time ×(1/3 + 1/3) = 0.67, so ≤1.5x on matmuls and ~**1.3–1.4x end to end** before quantization overhead (RHT, SR, scale computation, extra weight copies).
- **Everything FP4 (B200):** ≤2x matmul, ~1.6–1.8x end to end at best. Measured reality is well below this:
  - Quartet: 1.6x over FP8 for a transformer block on a 5090 [V].
  - TML: **8%** end to end at production scale [V].
- **The noise budget costs steps.** With quantization variance a fraction ρ of minibatch variance, the effective batch is B/(1+ρ). From McCandlish's S = S_min(1 + B_noise/B), at B ≈ B_crit the step count rises by ≈ (1 + ρ/2).
  - ρ = 1 ("quantization noise equal to SGD noise", the idea's stated budget) gives **1.5x more steps**. That cancels the FP4 gain on the GEMMs it touches.
  - "Below the SGD noise" is **not free**. It is equivalent to halving the batch. It is free only when B ≫ B_noise, and a tuned run avoids that region.
  - A usable budget is ρ ≈ 0.1–0.25, giving 5–12% more steps.
- **Net plausible gain over a well-tuned static NVFP4 recipe: about 0–15%,** mostly by safely moving the 16% BF16 layers and the dgrad/wgrad tensors to FP4 where the noise allows. Over an FP8 baseline it is ~1.2–1.4x, but most of that is what static FP4 already gives.

### 3.3 Main risks, in order
1. **The premise reverses at the end of training.**
   - The relative minibatch noise rising to ~1.8 is a *small-batch artifact* in part: batch 32×256 on a 4.8M model. At a production batch near B_crit, relative noise sits near 1 by construction.
   - More importantly, during **LR decay** loss falls *because* the noise is averaged out. NVFP4 sees its gap widen then [V], and FP4 All the Way needs higher precision late [V].
   - Rescue: the evidence says the late penalty is a **forward/capacity** effect (forward-only switch fixes it, backward-only does not [V]; Quartet eff_N vs eff_D [V]). So the noise budget is plausible **only for dgrad/wgrad**. The forward pass needs a capacity criterion à la Q-PACE.
2. **Loss is the wrong judge.**
   - Zero-mean backward noise "barely moves the loss" yet costs 1.2–1.5x exposures for rare facts [V].
   - A noise-budget controller tuned on loss could look free and still be harmful. Any experiment must also measure rare-fact or knowledge acquisition.
3. **Bias, not variance.** Noise is the easy part: stochastic rounding makes it zero-mean and it averages over the batch. Round-to-nearest and weight-quantization *bias* does not average out and compounds across layers and steps (the TML rationale [V]; Liu et al. [S]). A variance budget does not see bias.
4. **Systems overhead eats a 2-rung switch.**
   - Each switch needs requantized weight copies in two formats, recompiled or re-dispatched kernels, and an online noise estimate.
   - The noise estimate is cheap only with gradient accumulation or data-parallel replicas (variance across micro-batches). Per-layer per-GEMM noise needs per-layer statistics.
   - Q-PACE found more than about 5 reallocations per run useless [V]. Allocation is slow-moving, so the "online" part may add nothing over a 3-phase static schedule.
5. **Prior-art optics.** A reviewer reads this as "SNIP/Q-PACE with a gradient-noise sensitivity score". To be publishable, the result must show the SGD-noise criterion **beats** curvature (Q-PACE) and divergence (SNIP) scores at equal bit budget, and that it beats NVIDIA's last-layers heuristic plus a late forward switch.

### 3.4 If pursued, the narrow testable claim
"Per-layer dgrad/wgrad precision chosen online from ρ = σ²_q / σ²_SGD (measured across micro-batches) lets a larger share of backward GEMMs run FP4 than the NVFP4 recipe, at equal loss **and** equal rare-fact acquisition. Forward precision is governed separately (fixed recipe + late forward switch)." Compare against static NVFP4, Q-PACE allocation, and FP4 All the Way's ‖g‖ vs √3·σ_q switch. On this Mac it is simulation only, so the deliverable is a step-count and quality result; wall-clock needs a Blackwell GPU.
