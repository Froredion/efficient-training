# Parameter-efficient and memory-efficient fine-tuning of LLMs (state as of Dec 2026)

Scope note: written 2026-12-20 from about 15 search/fetch calls. Every claim below is linked. Where only an abstract was read, the note says so. Pre-2024 work (QLoRA, the original LoRA variants) is **background**. The weight of 2025–2026 evidence is (a) careful re-evaluations showing that tuned vanilla LoRA closes most variant gaps, and (b) a first theory of *when* LoRA matches full fine-tuning (capacity, layers, batch size, RL vs SFT).

## Q1. LoRA variants: which reliably beat plain LoRA once baselines are tuned?

### Takeaway
Very few, and only by small margins. The most careful 2026 re-evaluation tuned learning rate, batch size, rank and duration for vanilla LoRA and nine variants. Every method's peak landed within about 0.4–1.8% of the others, with no systematic winner. Most reported variant gains come from comparing at one shared learning rate, or at an untuned batch size, when the variants' optimal LRs differ by up to about 18x. A few rank-dependent effects survive: DoRA and MiLoRA help at low rank, PiSSA helps slightly at high rank. These effects are around 1% and setting-specific.

### Cited Findings
- **Lee, Ko, Chen, Yeh, "Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning"** (arXiv 2602.04998, Feb 2026, rev. May 2026; listed at ICML 2026). It re-evaluates nine variants against vanilla LoRA with broad sweeps over LR, batch size, rank and training length. Its conclusion: "all methods achieve similar peak performance (within 1-2%)", and vanilla LoRA "remains a competitive baseline" — [arXiv abs](https://arxiv.org/abs/2602.04998); [ICML listing](https://icml.cc/virtual/2026/75869)
  - Variants tested: OLoRA, PiSSA, MiLoRA, Init[AB], LoRA-GA (initialization); DoRA, GraLoRA, RandLoRA (architecture); LoFT (optimization). Models: Qwen3-0.6B, Gemma-3-1B, Llama-2-7B, Llama-2-13B. Tasks: math, commonsense, code, instruction following — [arXiv HTML v2](https://arxiv.org/html/2602.04998v2)
  - Peak gap across methods after tuning: 0.52% (Gemma-3-1B math); 0.43% math and 1.75% code (Llama-2-7B); 1.81% (Llama-2-13B math). On Qwen3-0.6B math, GraLoRA was top by 0.02% over LoRA-GA — [arXiv HTML v2](https://arxiv.org/html/2602.04998v2)
  - Optimal LR relative to LoRA: PiSSA about 10x lower in every model-task combination; OLoRA and LoRA-GA about 18.2x lower; MiLoRA about 3.2x lower; Init[AB] about 1.8x lower. The others are within the same order of magnitude — [arXiv HTML v2](https://arxiv.org/html/2602.04998v2)
  - Mechanism: initialization variants start at a higher top Hessian eigenvalue (OLoRA and LoRA-GA up to about 100x, PiSSA about 10x, Init[AB] and MiLoRA about 2x), and the optimal LR is inversely related to it. A shared LR therefore systematically favours or penalises particular methods — [arXiv HTML v2](https://arxiv.org/html/2602.04998v2)
  - Rank-dependent residual effects on Gemma-3-1B: PiSSA trails LoRA by up to 1.67% at r≤32, ties at r=64, and leads by +0.22% at r=128 and +0.33% at r=256. DoRA's gains peak at r=8 (+1.1% math, +0.95% code). MiLoRA helps at low rank only. Init[AB] gains up to +1.26% on code at r=128 — [arXiv HTML v2](https://arxiv.org/html/2602.04998v2)
  - Limitations the authors state themselves: models only up to 13B; scheduler, warmup and adapter placement held fixed; not every variant tested (they note LoRA-One reported about 2% gains elsewhere); forgetting not compared — [arXiv HTML v2](https://arxiv.org/html/2602.04998v2)
- **Lee & Lee, "Beware of the Batch Size: Hyperparameter Bias in Evaluating LoRA"** (arXiv 2602.09492, Feb 2026, rev. Jun 2026). It argues that the contradictory variant results "arise from a single overlooked factor: the batch size". With batch size tuned, vanilla LoRA often matches the complex variants. The optimal batch size depends on rank, dataset size and model capacity. The paper also proposes a cheaper proxy-based batch-size tuning method. Only the abstract was read; no numbers are given there — [arXiv abs](https://arxiv.org/abs/2602.09492)
- Thinking Machines (Schulman et al.) list "how PiSSA and other LoRA variants perform under this methodology" as an open question. Their own results use plain LoRA — [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)
- Background, original variant papers (claimed gains not re-verified in this pass): QLoRA [2305.14314](https://arxiv.org/abs/2305.14314), LoRA+ [2402.12354](https://arxiv.org/abs/2402.12354), rsLoRA [2312.03732](https://arxiv.org/abs/2312.03732), DoRA [2402.09353](https://arxiv.org/abs/2402.09353), PiSSA [2404.02948](https://arxiv.org/abs/2404.02948), VeRA [2310.11454](https://arxiv.org/abs/2310.11454), LoRA-GA [2407.05000](https://arxiv.org/abs/2407.05000).
- **QLoRA** (Dettmers, Pagnoni, Holtzman, Zettlemoyer, 2023, background). It backpropagates through a frozen 4-bit NF4 base model into LoRA adapters, adding double quantization and paged optimizers. It claims to fine-tune 65B on a single 48 GB GPU "preserving full 16-bit finetuning task performance". Guanaco reached 99.3% of ChatGPT on the Vicuna benchmark after 24 h on one GPU. The parity claim is relative to 16-bit *LoRA/finetuning* in their setups, judged partly by GPT-4 evaluation — [arXiv abs](https://arxiv.org/abs/2305.14314)

### Inferences
- The safe default for an independent researcher is vanilla LoRA with tuned LR and batch size. Applying it to all layers including the MLPs (Q2) matters more than choosing a variant.
- Initialization variants (PiSSA, OLoRA, LoRA-GA) mostly change *where the optimal LR sits*. Benchmarks that compare at a single LR are close to uninformative. Any new variant paper should be required to report per-method LR sweeps.
- LoRA+, rsLoRA and VeRA were **not** in the 2602.04998 set. Whether their gains survive tuned baselines is not settled by this evidence. LoRA+ and rsLoRA are themselves LR and scaling reparametrisations, so they plausibly overlap with "just tune the LR" (inference, not tested here).

### Gaps
- I did not verify the headline numbers of the original variant papers (DoRA, PiSSA, LoRA+, rsLoRA, VeRA, LoRA-GA), so none are quoted.
- No OpenReview reviews were read for these papers. 2602.04998 is listed at both ICML 2026 and NeurIPS 2026, which is unusual; the search showed both listings, and I did not check which listing is authoritative.
- I found no tuned-baseline re-evaluation above 13B, and none on MoE models.
- I did not check whether the variant–LoRA gap differs on forgetting rather than target accuracy.

## Q2. When does LoRA match full fine-tuning (FullFT), and when not?

### Takeaway
LoRA matches FullFT when four conditions hold: (1) the adapter's capacity exceeds the information in the dataset; (2) LoRA is applied to all layers, especially the MLP/MoE layers; (3) the LR is about 10x the FullFT LR; (4) the batch size is not large. RL is the most favourable case: even rank 1 matches. LoRA falls behind on large SFT or continued-pretraining corpora, where FullFT learns perturbations of much higher rank. In those regimes it "learns less but forgets less".

### Cited Findings
- **Thinking Machines, "LoRA Without Regret"** (John Schulman and others, 29 Sep 2025) — [blog](https://thinkingmachines.ai/blog/lora/)
  - On small-to-medium SFT datasets (Tulu3, an OpenThoughts3 subset), LoRA performs the same as FullFT if it is applied to all layers (especially MLP/MoE) and is not capacity-constrained.
  - Ranks 1–512 were swept. High ranks track the FullFT loss curve, while lower ranks fall off once they run out of capacity. Loss does not hit a hard floor; efficiency degrades with the ratio of dataset size to adapter capacity. Rank-1 LoRA on Llama-3.1-8B has about 3M parameters.
  - Attention-only LoRA significantly underperforms MLP-only LoRA, and this is not because of parameter count: attention-only r=256 (0.25B params) is worse than MLP-only r=128 (0.24B). Adding attention to MLP-only gives nothing extra.
  - RL (policy gradient): LoRA matches FullFT even at rank 1. The argument is information-theoretic: about 1 bit per episode in RL versus about 1 bit per token in SFT. This was validated on Qwen3-8B-Base with DeepMath, including AIME 2024/2025 curves.
  - LoRA is less tolerant of large batches. The gap to FullFT grows with batch size independently of rank, which the authors attribute to the product-of-matrices parametrisation.
  - Compute: LoRA costs slightly more than 2/3 of FullFT's FLOPs per forward-backward pass (2N²+6NR vs 3N²), with attention FLOPs excluded.
- **Biderman et al., "LoRA Learns Less and Forgets Less"** (Databricks/Columbia; TMLR Aug 2024, background-to-current). On code and math, under instruction fine-tuning (about 100K pairs) and continued pretraining (20B tokens), standard low-rank LoRA "substantially underperforms" FullFT in-domain. It preserves out-of-domain performance better than weight decay or dropout do, and keeps generations more diverse. FullFT perturbations have rank 10–100x greater than typical LoRA configurations — [arXiv 2405.09673](https://arxiv.org/abs/2405.09673)
- Muon + LoRA interaction: constraining updates with LoRA narrows the Adam–Muon gap seen under full FT, because the size of the mismatch scales with "update strength" — [Qu, Huang, Horvath, arXiv 2605.10468](https://arxiv.org/abs/2605.10468)

### Inferences
- The two sources are mostly compatible rather than contradictory. Biderman et al. used "typical" low ranks and much larger data (20B CPT tokens), which is the capacity-limited regime Thinking Machines describes. The 2023–24 belief that "LoRA underperforms" is largely explained by attention-only adapters, low rank and untuned LR.
- On a 16 GB Mac, two kinds of work are the sweet spot where LoRA should be at parity: RL/RLVR at low rank, and SFT on small to moderate data with all-layer LoRA at small batch.

### Gaps
- Thinking Machines is a blog with no peer review. I found no independent replication of the rank-1 RL claim or of the about-10x LR rule; it may exist but did not come up.
- There is no quantitative capacity law (bits per parameter for LoRA vs. dataset size). Thinking Machines names it as open.

## Q3. Memory-efficient full fine-tuning: GaLore and successors, low-bit optimizer states, quantized training

### Takeaway
The memory savings are real and well documented: GaLore cuts optimizer state by up to 65.5%, and 8-bit GaLore cuts total training memory by up to 63.3% vs BF16 Adam. APOLLO reduces optimizer state to near-SGD levels. Most of the quality evidence comes from *pretraining*, though. For fine-tuning, the advantage of GaLore-family methods over a tuned LoRA is contested, and the projection methods add runtime overhead. For fine-tuning, the practical default remains LoRA/QLoRA, with gradient checkpointing and 8-bit or paged optimizers.

### Cited Findings
- **GaLore** (Zhao et al., ICML 2024, background) — [arXiv 2403.03507](https://arxiv.org/pdf/2403.03507)
  - Optimizer-state memory down by up to 65.5%. 8-bit GaLore cuts optimizer memory by up to 82.5% and total memory by 63.3% vs BF16 Adam (37.92G saved), and by 52.3% vs 8-bit Adam (24.5G saved).
  - The fine-tuning comparison with LoRA covered only RoBERTa on GLUE. The 7B pretraining comparison against 8-bit Adam was "a single trial without tuning the hyperparameters".
- The fine-tuning advantage is contested. The GaLore 2 paper, as indexed, says GaLore offers "minimal improvements in accuracy and efficiency compared to LoRA in more accessible fine-tuning scenarios". I saw only the indexed snippet, not the paper — [ResearchGate: GaLore 2](https://www.researchgate.net/publication/391282580_GaLore_2_Large-Scale_LLM_Pre-Training_by_Gradient_Low-Rank_Projection)
- A convergence critique (arXiv 2410.11289, rev. Jun 2025) argues GaLore need not converge to the optimum, and that its guarantees rely on isotropic-noise-type assumptions. Seen via search snippet only — [arXiv 2410.11289](https://arxiv.org/pdf/2410.11289)
- An anecdotal student reproduction on a T4 found about 60% runtime overhead from SVD subspace recomputation — [GitHub reproduction](https://github.com/Scenic644/Galore_training_reproduction_project)
- **Q-GaLore** adds INT4 projection matrices and layer-adaptive low-rank gradients. I found no fine-tuning benchmark numbers in this pass — [arXiv 2407.08296](https://arxiv.org/abs/2407.08296)
- **APOLLO** (Zhu et al., MLSys 2025) approximates AdamW's per-channel LR scaling with a low-rank auxiliary state from random projection, with no SVD — [project page](https://zhuhanqing.github.io/APOLLO); [arXiv 2412.05270](https://arxiv.org/pdf/2412.05270)
  - LLaMA-7B on C4 after 150K steps: APOLLO reaches 13.02 perplexity vs 14.61 for 8-bit Adam, and APOLLO-Mini 13.09. Optimizer memory: 8-bit Adam 13G, 8-bit GaLore 4.9G, APOLLO 1.6G, APOLLO-Mini about 0G.
  - About 3x throughput on 8xA100-80GB by spending the freed memory on 4x larger batches. It is integrated into LLaMA-Factory for full-parameter fine-tuning. These are pretraining results.
- Survey: Ranganath, "Navigating LLM Valley" (arXiv 2605.09176, May 2026). It argues that "AdamW-level" claims need scale-aware, hyperparameter-fair comparisons that report wall-clock time, tokens, memory and downstream evaluation. It notes Adam "remains the dominant optimizer for … pretraining and fine-tuning". Abstract only — [arXiv abs](https://arxiv.org/abs/2605.09176)
- QLoRA's paged optimizers and NF4 (background) remain the standard way to fit large-model fine-tuning on a single GPU — [arXiv 2305.14314](https://arxiv.org/abs/2305.14314)

### Inferences
- For fine-tuning, GaLore-style methods compete with LoRA rather than with full Adam. Q2 showed that tuned all-layer LoRA is at parity in most SFT regimes. That leaves memory-efficient full FT a clear role only in the capacity-limited regime: large SFT or CPT corpora, where Biderman et al. show LoRA falls short.
- Because LoRA, GaLore and APOLLO are all tuned at different optimal LRs, the 2026 critique of LoRA variant comparisons (Q1) very likely applies to this family as well. No tuned head-to-head study for fine-tuning was found.

### Gaps
- I found no rigorous, tuned head-to-head benchmark of GaLore, APOLLO, 8-bit Adam, LoRA and QLoRA on LLM *fine-tuning*, with both memory and quality reported. This is a major gap.
- Not covered with sources in this pass: gradient checkpointing cost (typically about one extra forward pass, unverified here), layer freezing and sparse-update methods (e.g. LISA, sparse FT), FP8/4-bit quantized training, and Apple-silicon/MLX specifics (memory use of LoRA on 16 GB unified memory). The report writer should not state numbers for these from these notes.

## Q4. Optimizer and hyperparameter choices: Muon for fine-tuning; LR scaling with LoRA rank

### Takeaway
LR rules for LoRA are now fairly concrete. The optimal LoRA LR is about 10x the FullFT LR (fit 9.8x across 14 Llama/Qwen models). With 1/r (α/r) scaling, the optimal LR is roughly rank-invariant, varying less than 2x from r=4 to r=512. Whether Muon helps fine-tuning of AdamW-pretrained models is **actively contested** as of late 2026. Three 2026 papers reach three different conclusions: there is a mismatch penalty (LoRA mitigates it); there is little mismatch penalty and Muon SFT generally helps; or AdamW wins once pretraining data is large.

### Cited Findings
- LR rules from Thinking Machines: the optimal LoRA LR is about 10x FullFT's; a fit across 14 Llama and Qwen models gave 9.8x; short runs (under about 100 steps) favour about 15x. With α/r scaling, the optimal LR varies under 2x between r=4 and r=512 (r=1 somewhat lower), and early learning curves are identical across ranks — [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)
- The per-variant LR shifts (PiSSA about 10x lower, LoRA-GA about 18x lower) follow initial Hessian sharpness, which suggests a curvature-based LR transfer rule — [arXiv 2602.04998](https://arxiv.org/html/2602.04998v2)
- Batch size is a first-order hyperparameter for LoRA: the optimal batch depends on rank, data size and model capacity — [arXiv 2602.09492](https://arxiv.org/abs/2602.09492); [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)
- **Muon for fine-tuning: three conflicting 2026 results**
  - Qu, Huang, Horvath, "Can Muon Fine-tune Adam-Pretrained Models?" (arXiv 2605.10468, May 2026; ICML 2026 poster). Fine-tuning Adam-pretrained models with Muon degrades performance, which the authors attribute to differing implicit biases. The disruption scales with update strength, and LoRA shrinks the gap. Abstract only; no numbers read — [arXiv](https://arxiv.org/abs/2605.10468)
  - Zhao, Wertheimer, Sharma, Panda, Liang, "The Ephemeral Cost of Switching Optimizers Across LLM Training Stages" (arXiv 2610.22650, Oct/Nov 2026; NeurIPS 2026 workshop). They find "little evidence of a meaningful optimizer mismatch penalty". Muon SFT generally helps downstream, and Muon is competitive with AdamW on open-weight Llama and Qwen up to 14B and on math RLVR (Qwen3-1.7B/4B). Matching the pretraining optimizer can reduce forgetting but does not improve final benchmarks — [arXiv](https://arxiv.org/abs/2610.22650)
  - Li, Gai, Risteski, Springer, Raghunathan, "Pretraining Data Scale Reverses the Muon-AdamW Fine-Tuning Gap" (arXiv 2611.03633, Nov 2026). Past a large enough pretraining data budget, AdamW-pretrained models fine-tune better than Muon-pretrained ones, and larger models reach this crossover at smaller tokens-per-parameter ratios. The proposed explanation is a "margin-to-spread ratio" of logits — [arXiv](https://arxiv.org/abs/2611.03633)
  - Earlier: the Moonshot "Muon is Scalable" report (arXiv 2502.16982) suggested it is more effective to use Muon in pretraining than only in SFT, and that matching update RMS lets AdamW hyperparameters be reused. Seen via search snippet; the paper was not opened — [arXiv 2502.16982](https://arxiv.org/pdf/2502.16982)

### Inferences
- The Muon results can be partly reconciled, though this is inference. 2611.03633 asks a different question: which *pretraining* optimizer yields a better base model for fine-tuning. 2605.10468 and 2610.22650 ask about the *fine-tuning* optimizer on a fixed AdamW base. Their disagreement may come from update strength (LR, full FT vs LoRA) and the forgetting metric used. That makes the question cheap to settle at small scale.
- No source makes a muP-style rule for LoRA (width or rank transfer) operational beyond "α/r + 10x LR". The theory behind the 10x ratio is listed as open.

### Gaps
- No numeric effect sizes for the Muon papers (abstracts only).
- I found no source testing muP-like width transfer specifically for LoRA hyperparameters in 2025–2026. LoRA+ (2402.12354) gives asymptotic A/B LR-ratio theory, but it was not re-read.
- Conflict to flag: rsLoRA argues for α/√r scaling to stabilise high-rank learning, while Thinking Machines reports rank-invariant optimal LR under α/r. I did not test how these reconcile, beyond noting that Thinking Machines measured the *optimal* LR early in training.

## Q5. Open problems explicitly named in recent work

### Takeaway
The named open problems cluster around four themes: predicting LoRA capacity, explaining LR and batch rules, extending tuned evaluation beyond accuracy (to forgetting) and beyond 13B, and settling optimizer mismatch.

### Cited Findings
- Thinking Machines: sharper predictions of when LoRA matches FullFT, and the required capacity in tokens or episodes; a theory of the about-10x LR ratio; how PiSSA and other variants fare under their methodology; which MoE-LoRA schemes work and how they combine with tensor and expert parallelism; measuring the information capacity SFT needs — [blog](https://thinkingmachines.ai/blog/lora/)
- Lee et al. 2026: scaling beyond 13B; effects of scheduler, warmup and placement; untested variants (LoRA-One); comparison on forgetting rather than only accuracy; Hessian analysis for architecture and optimizer variants; representation fine-tuning and nonlinear adaptation — [arXiv 2602.04998](https://arxiv.org/html/2602.04998v2)
- Lee & Lee 2026: how the optimal batch size scales with rank, dataset size and capacity; cheap proxies for tuning it — [arXiv 2602.09492](https://arxiv.org/abs/2602.09492)
- Optimizer mismatch: whether it exists, what drives it, and its dependence on pretraining data scale — [2605.10468](https://arxiv.org/abs/2605.10468), [2610.22650](https://arxiv.org/abs/2610.22650), [2611.03633](https://arxiv.org/abs/2611.03633)
- Benchmarking methodology for memory-efficient optimizers (hyperparameter fairness, wall-clock, memory accounting) — [arXiv 2605.09176](https://arxiv.org/abs/2605.09176)

### Inferences — Open questions tractable on modest compute (16 GB Apple-silicon Mac plus occasional single rented GPU)
1. **Batch-size × LR joint law for LoRA at small scale.** On 0.5–1.5B models (Qwen3-0.6B, Gemma-3-1B, both used in 2602.04998), map the optimal (LR, batch) surface across ranks and dataset sizes. Test whether a cheap proxy predicts it, and whether the about-10x FullFT ratio holds at small batch.
2. **Forgetting-aware re-evaluation of variants.** Repeat the tuned 2602.04998 protocol, but score the in-domain/out-of-domain trade-off (the Biderman "learns less, forgets less" frontier) instead of peak accuracy alone. The authors name this as open.
3. **Capacity law for LoRA SFT.** Vary dataset size against rank on a 0.5–1B model, find where LoRA falls off the FullFT curve, and fit a bits-per-parameter capacity estimate. This is the explicit Thinking Machines question.
4. **Do LoRA+, rsLoRA and VeRA survive tuned baselines?** None was in the 2026 tuned study.
5. **Muon vs AdamW for LoRA/SFT on an AdamW-pretrained base.** Run a controlled study that varies update strength (LR, rank, full FT on a 0.5B model), measures both forgetting and target accuracy, and reconciles 2605.10468 with 2610.22650.
6. **Curvature-based LR transfer.** Does the initial top Hessian eigenvalue predict the optimal LR across adapter variants and ranks well enough to skip sweeps? It is cheap to measure on small models.
7. **Rank-1 RL claim at small scale.** Replicate LoRA r=1 vs FullFT on RLVR (e.g. GSM8K/MATH-like) with a 0.5–1.5B model. It is unreplicated outside Thinking Machines.
8. **Memory-efficient full FT vs tuned LoRA for fine-tuning specifically.** Run GaLore, APOLLO, 8-bit Adam and all-layer LoRA with matched tuning budgets, reporting memory, wall-clock and quality. There is no such benchmark, and APOLLO's evidence is mostly from pretraining.
9. **Attention vs MLP placement beyond dense Llama/Qwen.** Check whether the MLP-dominance result holds for small MoE or hybrid models, an MoE-LoRA question Thinking Machines names.

### Gaps
- None of these was checked against a 2026 paper that might already answer it, beyond the sources above. A literature check is needed before committing to any one.
- I gathered no MLX or Apple-silicon benchmarks, so the feasibility of items 1–7 on 16 GB rests on general expectations that 0.5–1.5B LoRA fits, not on sources.
