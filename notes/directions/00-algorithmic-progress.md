# 00 — Measuring and decomposing algorithmic progress in training efficiency

Survey written 2026-12-21. Every number carries a tag:

- **[V]** verified on the linked source page (abstract, README or article text was read).
- **[R]** recalled, or taken from a search snippet or secondary summary and not checked against the primary text. Check before quoting.
- **(calc)** my own arithmetic from tagged numbers.

The goal is to find where a 10x gain could come from. The short version: measured "algorithmic progress" is real but mostly **scale-dependent**, so it comes from a few large structural changes rather than many small tricks. Small-scale tricks stack to roughly 5–30x at 100M-parameter scale, and the evidence says much of that **shrinks** as models grow.

---

## 1. Headline estimates of algorithmic efficiency gains

### 1.1 Hernandez & Brown 2020 (OpenAI), vision

[arXiv 2005.04305](https://arxiv.org/abs/2005.04305), [OpenAI blog](https://openai.com/index/ai-and-efficiency/)

- Compute to reach AlexNet-level ImageNet accuracy fell **44x** from 2012 to 2019 [V], a **16-month** doubling time [V]. Moore's law gave **11x** over the same period [V].
- ResNet-50-level: **17-month** doubling [V].
- Translation: the Transformer needed **61x** less training compute than seq2seq to pass it on WMT'14 En-Fr, three years later [V].
- Go: AlphaZero needed **8x** less compute than AlphaGo Zero, one year later [V].
- Caveat: these are "time to a fixed old target" measurements. A fixed, old target is the setting most favourable to tricks, because a lot of the gain is removing the waste of an untuned first attempt. The same point applies to the nanoGPT speedrun (section 2.4).

### 1.2 Ho et al. 2024 (Epoch), language models

[arXiv 2403.05812](https://arxiv.org/abs/2403.05812), [Epoch page](https://epoch.ai/publications/algorithmic-progress-in-language-models)

- Compute to reach a fixed perplexity halved about every **8 months**, 95% CI **5–14 months** [V]. Data: 200+ evaluations on WikiText and Penn Treebank, 2012–2023 [V].
- Shapley decomposition: **60–95%** of performance gains came from more compute and data, **5–40%** from algorithms [V].
- The Transformer is worth about **two years** of algorithmic progress [V]. Chinchilla scaling is worth **8–16 months** [V].
- Cumulative total as quoted by later work: **~22,000x** from 2012 to 2023 [V, as cited in Gundlach et al.]. Anson Ho later restates this as **3x/year** (95% CI 1.5x–64x) [V, in the Ho 2026 table].
- The authors already warn that each innovation's benefit depends on scale, so the fit should not be used for small budgets [V].

### 1.3 Updates and critiques, 2025–2026

**Gundlach et al., "On the Origin of Algorithmic Progress in AI"** (MIT FutureTech; [arXiv 2511.21622](https://arxiv.org/html/2511.21622v1), v1 Nov 2025). This is the most important paper for this project.

- Ablations at a tiny scale (3.6M parameters, ~10^15 FLOP) put *all* tested scale-invariant innovations together at **6.28x** over an LSTM [V]. Adding literature estimates for MoE, data and tokenizers gives **60.3x**, "well under 100x" [V], against the 22,000x headline.
- Per-innovation ablations [V]:
  - RoPE vs sinusoidal: **1.44x**. Sanderson et al. estimate 1.70x.
  - SwiGLU vs GeLU: **1.17x**.
  - AdamW vs SGD with momentum: **1.87x**. Adam vs AdamW: negligible.
  - Post-RMSNorm to pre-RMSNorm: **1.87x**. Pre-LayerNorm to pre-RMSNorm: **1.09x**.
  - LR schedules: under **5%** apart.
  - MoE (literature): **~2x**. Data (literature): **~3x**. Tokenizer (literature): **~1.6x**.
- Scale-dependent gains dominate:
  - LSTM to Kaplan-style Transformer: **6.28x at 10^15 FLOP**, **>100x at 10^23**, and **846x** extrapolated to the 2025 frontier (~2x10^23 FLOP) [V].
  - Kaplan to Chinchilla rebalancing: "nearly **10x**" [V].
  - Those two together account for **91%** of relative gains [V].
- Total extrapolated gain is **6,930x**, of which **89%** is scale-dependent. That is **~2.23x/year**, against Ho et al.'s 2.83x/year [V].
- Measured progress depends on the reference. Against an LSTM, the MoE-Transformer sequence grows ~63%/year; against a dense Transformer it is a constant 2x with 0% growth [V].
- Conclusion: progress at small compute has been "far slower than previously assumed", and algorithmic progress mostly benefits whoever has the most compute [V].

**Whitfill, "Note on Selection Bias in Observational Estimates of Algorithmic Progress"** ([arXiv 2508.11033](https://arxiv.org/html/2508.11033v1), Aug 2025).

- Labs pick their compute budget knowing how good their algorithms are, and that choice biases the Ho et al. regression. A first-pass correction says progress is overstated by about **9x** [R, from a search snippet; the Ho 2026 post confirms "as much as 9x slower" [V]].

**Anson Ho, "The least understood driver of AI progress"** (Epoch Gradient Updates, [2026-02-25](https://epoch.ai/gradient-updates/the-least-understood-driver-of-ai-progress); the author says these are personal views).

- Published estimates span **1.1x to 300x per year** [V].
- His best guess including post-training is **~10x/year**, with an 80% CI of **2x–50x** [V]. That is up from 3x/year.
- Cited estimates [V]:
  - Scher 2025: median 16x/year.
  - Ho et al. 2025: 6x/year (main), 20x/year (OLS), 10x/year (direct observation, range 2x–400x).
  - Whitfill, Snodin & Becker 2025: 3x/year.
  - Reasoning-model post-training: "roughly 10x" on GPQA and MATH.
- gpt-oss-20b vs GPT-3 on MMLU: **2–5x/year** [V].
- He quotes Gundlach et al. as **6.3x at 10^15 FLOP**, **26x at 3x10^16**, and **>20,000x** extrapolated to 10^23 (≈2.23x/year) [V]. The ">20,000x" does not match the 6,930x on the arXiv page; the two figures probably use different reference points. Use the arXiv number.
- Data may be the hidden driver. Millidge argues "most algorithmic progress is data progress" [V, as summarised]. Distillation numbers such as DistilBERT's ~30–40x leave out the teacher's training compute [V].

**Other estimates.** Ho, Denain et al., "A Rosetta Stone for AI Benchmarks" ([arXiv 2512.00193](https://arxiv.org/abs/2512.00193), Nov 2025) put frontier models at about **9x/year, range 3x–40x** [R, snippet; the abstract only says "higher but broadly consistent with prior work" [V]]. A late-2025 price-performance paper ([arXiv 2511.23455](https://arxiv.org/pdf/2511.23455)) gives **~3x/year** [R].

### 1.4 What to take from the estimates

1. For pre-training at frontier scale, the defensible range is **~2–6x/year**. Observational and selection-bias problems push the lower end below 2x; post-training and data push the upper end up.
2. **At small scale, cumulative gains are about 6–60x, not 22,000x** (Gundlach). An independent researcher working at 10^17–10^19 FLOP lives in the regime where the old tricks are worth the least.
3. The big historical multipliers (Transformer, Chinchilla, MoE) grow with compute. **A new 10x is more likely to come from something whose gain grows with scale than from stacking constant-factor tricks.** That is also hard to show at small scale: a scale-increasing change looks modest at 10^17 FLOP.

---

## 2. Decomposition by category

### 2.1 Summary table

| Category | Representative gain | Scale behaviour | Source |
|---|---|---|---|
| Architecture: LSTM to Transformer | 6.3x at 1e15 FLOP; 26x at 3e16; >100x at 1e23 | Grows strongly with scale | [Gundlach](https://arxiv.org/html/2511.21622v1) [V] |
| Architecture: MoE | Switch: "up to **7x**" pre-training speed vs T5-Base/Large at equal compute [V]; Ling "efficiency leverage" **>7x** at a ~3% activation ratio [R]; ~2x in Gundlach's literature tally [V] | Grows with sparsity; Ling reports ~3x rising to >3.5x at 1e24 [R] | [Switch 2101.03961](https://arxiv.org/abs/2101.03961), [Ling 2507.17702](https://arxiv.org/abs/2507.17702) |
| Scaling recipe: Kaplan to Chinchilla | ~10x at frontier, 3.7x at 2023 frontier [V]; worth 8–16 months of progress [V]; Chinchilla 70B beats Gopher 280B at equal compute [V] | Grows with scale | [Hoffmann 2203.15556](https://arxiv.org/abs/2203.15556) |
| Transformer component tweaks (RoPE, SwiGLU, pre-norm, RMSNorm) | Each 1.1–1.9x; combined well under 10x | Roughly scale-invariant | Gundlach [V]; Narang et al.: "most modifications do not meaningfully improve performance" [V] ([2102.11972](https://arxiv.org/abs/2102.11972)) |
| Optimizers | AdamW vs SGD 1.87x [V]; Muon ~**2x** vs AdamW, compute-optimal [V] ([2502.16982](https://arxiv.org/abs/2502.16982)); independently tuned, matrix optimizers give **1.4x at 0.1B, falling to 1.1x at 1.2B** [V] ([Wen et al. 2509.02046](https://arxiv.org/abs/2509.02046)) | **Shrinks** with scale (Wen) | — |
| LR schedules | <5% between schedules [V] | Invariant | Gundlach |
| Data quality | DCLM-Baseline 7B matches Llama 3 8B MMLU (64% vs 66%) with **6.6x** less compute, and beats MAP-Neo by +6.6 pts with 40% less compute [V]; ~3x in Gundlach's literature tally [V] | Unclear; probably grows as the filter gets better | [DCLM 2406.11794](https://arxiv.org/abs/2406.11794) |
| Data reuse | Up to **4 epochs** ≈ unique data [V] | — | [Muennighoff 2305.16264](https://arxiv.org/abs/2305.16264) |
| Data-limited regime (infinite compute) | Regularisation (optimal weight decay **30x** standard) plus ensembling gives **5.17x** data efficiency; distilled to an 8x smaller student keeping 83% of the gain [R] | Grows with how tight the data limit is | [Kim et al. 2509.14786](https://arxiv.org/abs/2509.14786) |
| Tokenizer | ~1.6x (inefficient tokenisation costs up to 68% more training) [V, as cited by Gundlach] | — | Gundlach |
| Precision and hardware tricks (bf16, FP8, kernels) | DeepSeek-V3: 671B total / 37B active, 14.8T tokens, **2.788M H800 hours** [V]; FP8 mixed precision [R] (not on the abstract page). FP8 over bf16 is ~1.3–1.5x per step [R] | Bounded by peak FLOPs and MFU; one-time | [2412.19437](https://arxiv.org/abs/2412.19437) |
| Distillation and synthetic data | DistilBERT ~30–40x less compute, *not* counting the teacher [V, via Ho 2026] | Measurement artefact unless the teacher is free | Ho 2026 |

**Rough frontier-scale attribution.** Gundlach attributes **91%** of relative gains to the Transformer switch plus Chinchilla rebalancing, and 89% of the 6,930x to scale-dependent changes [V]. The quoted factors do not multiply cleanly: 846x × ~10x is more than 6,930x. The shares are probably computed in log space or against different reference points, so check the paper's Table/Section 7 before quoting a product. Either way, **architecture plus the compute-allocation rule account for about 90%**. Optimizer, normalisation, positional encoding and activation choices together are a single-digit factor (6.28x combined at 1e15 FLOP [V]).

### 2.2 Precision and hardware tricks

These cut the cost of each FLOP rather than the number of FLOPs. bf16 and FP8 are one-time steps of 2x and roughly 1.3–1.5x [R]. Systems work (FlashAttention, overlap, kernels) raises model-FLOP utilisation, which is capped near 100%, so at most about 2x is left from typical 40–50% MFU [R]. **None of this compounds to 10x on its own.** The project memory already records that backward compression is capped at about 1.2x.

### 2.3 Optimizers

The speedrun produced Muon (record #3) [V], and the claims for it have shrunk: about 2x at Moonshot's compute-optimal scale [V], and about 1.1x at 1.2B under careful independent tuning [V]. A December 2026 theory paper ([Benhaim, Bach, Kunstner, arXiv 2612.02334](https://arxiv.org/abs/2612.02334)) explains part of the Adam/sign-descent advantage. On a Zipfian bigram model, gradient descent needs about **d²** iterations against **log d** for sign descent, where d is the vocabulary size [V]. That is an asymptotic gap, not a measured speedup.

### 2.4 modded-nanogpt speedrun: a full ablation-style history

Source: the [README record table](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/master/README.md) [V, all rows below], plus [Epoch's data page](https://epoch.ai/data/nanogpt-speedrun-record-time) [V].

Task: a GPT-2-small-class model on FineWeb, trained to ≤3.28 validation loss on 8xH100. The baseline is Karpathy's llm.c run at **45 minutes** (05/28/2024) [V].

- Epoch: 2,700 s down to **114 s** by the end of 2025, then **40 s** by August 2026. The 08/30/2026 record alone cut 41% [V].
- The current README record is **#92, 0.665 min (39.9 s), 08/30/2026, @DevenPzak** [V]. That is **~68x** over the baseline (calc).
- Note: a LessWrong post refers to "record #360 (Sept 2026)" ([link](https://lesswrong.com/posts/9gqjdRyJxSM6kS7zi/i-trained-gpt-2-with-full-batch-gradient-descent-so-you-don)) [V], which conflicts with the README numbering. It may count PRs or another track. A LinkedIn post called #92 "pending official verification" [R].
- Tokens: the llm.c baseline used about 10B tokens [R]. The README has stated "under 400M" and later "under 330M" tokens [R/V-snippet]. **Most of the 68x is therefore sample efficiency (~25–30x fewer tokens), not throughput (~2–3x)** (calc, rough).

Biggest jumps, grouped by phase (factors are calc from the [V] times):

| Phase | Time | Factor | What drove it |
|---|---|---|---|
| #1 to #2 | 45 → 31.4 min | 1.43x | Tuned LR and rotary embeddings (hyperparameters, positional encoding) |
| #2 to #4 | 31.4 → 22.3 | 1.41x | **Muon optimizer** (Keller Jordan, Jeremy Bernstein) |
| #4 to #5 | 22.3 → 15.2 | 1.47x | ReLU², QK-norm, zero-init projections, padded embeddings (architecture) |
| #5 to #7 | 15.2 → 12.0 | 1.27x | Distributed Muon overhead, PyTorch upgrade (systems) |
| #7 to #11 | 12.0 → 7.2 | 1.67x | Untied head, value and embedding skip connections, U-Net skips, logit softcap, bf16 activations |
| #11 to #12 | 7.2 → 5.03 | **1.43x in one record** | FlexAttention with 64K context and document masking instead of dense 1024-context attention |
| #12 to #21 | 5.03 → 2.93 | 1.72x | Value embeddings, sliding-window and attention-window schedules, FP8 head, smaller batch |
| #22 to #51 (2025) | ~3.0 → 2.075 | ~1.44x | Many small items: FA3, document alignment, dynamic windows, Polar Express, NorMuon, cautious weight decay, batch-size schedule. A detailed [larry-dial writeup](https://www.lesswrong.com/posts/j3gp8tebQiFJqzBgg/how-the-nanogpt-speedrun-wr-dropped-by-20-in-3-months) [V] puts the largest single items at about 4 s each (dynamic attention window, heterogeneous batch sizes) |
| #52 to #91 (2026) | 2.075 → 1.126 | 1.84x | Multi-token prediction (#53), **bigram hash embedding (#62, 1.748 → 1.655, 5.6%)**, fused FP8 and Triton kernels, MUDD skip connections (#81, #85), prefix-token auxiliary loss, FP8 MLP forward and backward, 96-dim QK (#90, 1.23 → 1.13, 8.8%) |
| #91 to #92 | 1.126 → 0.665 | **1.69x in one record** | Sampled softmax early in training, full FP8 MLP, **84.6M-row hashed n-gram table**, ANVIL optimizer, depth reduction, CUDA-graph capture [V] |

How the 68x splits by category (my judgement, about ±30%):

- Architecture and attention patterns: ~4–5x.
- Optimizer, LR and batch schedule: ~2.5x.
- Sparse lookup parameters (value embeddings, bigram and n-gram hash tables): ~1.5–2x, and growing in recent records.
- Precision and systems: ~2.5–3x.
- Objective changes (multi-token prediction, sampled softmax): ~1.3x.

Caveats that matter for this project:

1. The **target is fixed and small** (3.28 loss at 124M). Tricks are tuned to this point. Wen et al. show optimizer gains of 1.4x at 0.1B that fall to 1.1x at 1.2B [V].
2. The **Medium track** (350M parameters, ≤2.92 loss) is the only in-repo transfer test. It went from 5.8 h (llm.c) to 29.3 min by porting the small-track recipe, then to **17.35 min** (12/31/2025). Bulk-porting short-track features gave only **22.98 → 17.35 (1.32x)** [V], after the 2025 short track had gained about 1.44x over the same months. That is weak but direct evidence that the gains survive partly.
3. Later records add **parameters that do almost no FLOPs** (hash tables of up to 84.6M rows). The FLOPs-per-target number improves less than the wall-clock number suggests.
4. Several 2026 records were made with AI systems (hiverge.ai #32, Locus #60, Aster #69, Station #72, Recursive #87) [V]. Meta's Automated LLM Speedrunning Benchmark nonetheless found that frontier agents "struggle to reimplement already-known innovations… even when given detailed hints" ([2506.22419](https://arxiv.org/abs/2506.22419)) [V].

### 2.5 "What matters in transformers" replications

- Narang et al. 2021: most Transformer modifications do not transfer across codebases and tasks. The ones that do are small or came from the authors' own codebase [V].
- Gundlach et al. 2025: the per-component ablations above [V].
- Wen et al. 2025: optimizer claims shrink once baselines are tuned fairly [V].

All three point the same way: **claimed constant-factor gains usually shrink under fair baselines and larger scale.**

---

## 3. Bounds on the remaining headroom

### 3.1 Humans compared with LLMs

- Children hear fewer than **100M words** [V, [BabyLM findings 2504.08165](https://arxiv.org/abs/2504.08165)]; about 2–7M words a year [R]; about 30–110M by age 10 [R]. LLMs need **1,000–10,000x** more [V, BabyLM]. Frank (2023, *Trends in Cognitive Sciences*, [ResearchGate](https://www.researchgate.net/publication/373573294_Bridging_the_data_gap_between_children_and_large_language_models)) puts the gap at 3–5 orders of magnitude for children and at least 3 for literate adults [R]. Frontier pre-training sets are 10^12–10^13 words [R].
- Compute is a different story. Carlsmith's median brain estimate is about **10^15 FLOP/s**, with a 10^13–10^17 range [R, [Open Phil](https://www.openphilanthropy.org/research/how-much-computational-power-does-it-take-to-match-the-human-brain/)]. Over about 30 years (~10^9 s) that is about **10^24 FLOP** (calc), the same order as frontier training runs. **The human gap is in data (10^3–10^5x), not compute.** That supports research on *data* efficiency, where the gap is large, over *FLOP* efficiency, where it is not.
- Caveat: children learn from grounded, interactive, multimodal input with strong priors from evolution. The data gap is an upper bound on what a better algorithm could close, not a target.

### 3.2 BabyLM findings (10M and 100M-word budgets)

- 2023 round: LTG-BERT-style architectures won. Curriculum learning was the most common approach and **mostly did not help**. Shorter sequences and distillation from a teacher helped [V].
- 2024 round: 31 submissions. A hybrid causal plus masked objective (GPT-BERT) won. Training FLOPs correlated strongly with score. No multimodal entry beat the baselines [V] ([2412.05149](https://arxiv.org/abs/2412.05149)).
- 2025 round: new objectives and architectures did best. Interaction with a teacher can produce high-quality models. A compute cap was added, and FLOPs did not fully predict performance [V] ([ACL 2025.babylm-main.28](https://aclanthology.org/2025.babylm-main.28/)). Workshop papers report Muon beating AdamW and linear plus sliding-window attention helping [R].
- Takeaway: after three years of a dedicated challenge, the field has **not** found a data-efficiency method that is many-fold better at a fixed word budget. Gains are modest and mostly from objective and architecture changes.

### 3.3 How far SGD and backprop are from optimal

- No accepted lower bound exists for compute-to-loss in language modelling. The search found none (checked 2026-12-21).
- Partial evidence:
  - In a toy weak-recovery setting, full-batch GD reaches linear-in-d sample complexity where one-pass SGD needs about d log d, which is a logarithmic gap ([2602.02431](https://arxiv.org/pdf/2602.02431)) [R].
  - Sign descent against GD on Zipfian data: log d against d² iterations ([2612.02334](https://arxiv.org/abs/2612.02334)) [V].
  - Under infinite compute, regularisation plus ensembling is worth 5.17x in data ([Kim et al.](https://arxiv.org/abs/2509.14786)) [R]. Standard recipes therefore leave at least about 5x of data efficiency unused when data, not compute, is the limit.
  - Full-batch GD on GPT-2 with 800M fixed tokens reached lower training loss but about 0.2 nats *worse* validation loss than minibatch, so SGD noise is doing useful work ([shawnghu, LessWrong, 2026-10-14](https://lesswrong.com/posts/9gqjdRyJxSM6kS7zi/i-trained-gpt-2-with-full-batch-gradient-descent-so-you-don)) [V]. Hyperparameters were not retuned [V].

---

## 4. Where the next 10x is most likely to come from

Ranked by the evidence above:

1. **Scale-dependent structural changes**, meaning sparsity and conditional computation: MoE at 2–7x [V/R], and possibly lookup-table parameters. Historically about 90% of the gain came from changes of this kind (Gundlach [V]). It is the only category known to *compound with compute*.
2. **Data**: selection, synthesis and teacher signal. DCLM shows 6.6x compute at matched MMLU [V]. Under data limits, regularisation plus ensembling gives 5.17x [R]. The human gap is 10^3–10^5x [V/R]. Data and distillation gains are hard to account for properly because teacher compute is excluded [V].
3. **Post-training efficiency**: about 10x for reasoning-model gains, by Ho's estimate [V]. This is the subject of `reports/Efficient post-training research directions.md`.
4. Optimizers, precision and systems tricks: real but bounded at about 1.1–2x each, and shrinking with scale [V]. Useful to stack, but not the source of a 10x.

### Where independent researchers have contributed

- **modded-nanogpt**: nearly every record came from individuals, many of them pseudonymous (@Grad62304977, @KoszarskyB, @YouJiacheng, @classiclarryd, @varunneal, @DevenPzak) [V]. Muon came out of the speedrun and was later scaled up by Moonshot [V]. Both 1.4–1.7x single-record jumps (#12, #92) were by individuals [V].
- **RoPE** came from Jianlin Su at a small company and was first written up on his blog [R]. **FlashAttention** came from a PhD student, Tri Dao [R].
- Pattern: individuals win where the **iteration loop is fast and the target is fixed** (the speedrun, BabyLM). They rarely produce the scale-dependent changes, because those need large-compute evidence. The gap worth exploiting is *testing which small-scale wins scale up*.

### Openings that look unclaimed

Run a novelty check before building any of these. These are search-level judgements, not exhaustive.

1. **Measure how speedrun gains change with scale.** Take the modded-nanogpt stack component by component and measure each gain at 3–4 compute scales (for example 20M → 124M → 350M → 1B), fitting how gain changes with compute.
   - Gundlach did this only for classic components. Wen et al. did it only for optimizers. The Medium track is one lumped data point (1.32x).
   - Payoff: it sorts the ~68x into *scale-increasing* gains (worth pursuing) and *scale-decreasing* ones (benchmark overfitting). Nobody has published this for the speedrun stack. It costs about 10^19–10^20 FLOP, which an individual can afford.
2. **Hashed n-gram and lookup-table parameters as a scale-dependent lever.** The bigram hash embedding (#62) and the 84.6M-row n-gram table (#92) add capacity at almost no FLOPs, much like MoE's decoupling of parameters from compute, which is the property behind the historical scale-dependent wins.
   - Open question: does their gain *grow* with scale, as MoE's does? Related prior work to check first: over-tokenized and embedding-scaling papers, memory layers, DeepSeek's "Engram" conditional memory [R; not verified in this pass].
3. **The speedrun stack in a data-limited regime.** Combine the stack with Kim et al.'s data-limited recipe (heavy weight decay, ensembling then distillation, multi-epoch). Compare against BabyLM's 100M-word budget and modded-nanogpt's fixed-token Track 3 [V].
   - Nobody appears to have measured tokens-to-target for the full speedrun stack under a hard unique-token cap. The human data gap (10^3–10^5x) says data efficiency has more room than FLOP efficiency.

---

## Source list

- Hernandez & Brown 2020: https://arxiv.org/abs/2005.04305 ; https://openai.com/index/ai-and-efficiency/
- Ho et al. 2024: https://arxiv.org/abs/2403.05812 ; https://epoch.ai/publications/algorithmic-progress-in-language-models
- Gundlach et al. 2025: https://arxiv.org/html/2511.21622v1
- Whitfill 2025: https://arxiv.org/html/2508.11033v1
- Anson Ho 2026: https://epoch.ai/gradient-updates/the-least-understood-driver-of-ai-progress
- Rosetta Stone: https://arxiv.org/abs/2512.00193
- modded-nanogpt: https://github.com/KellerJordan/modded-nanogpt ; Epoch data: https://epoch.ai/data/nanogpt-speedrun-record-time ; larry-dial: https://www.lesswrong.com/posts/j3gp8tebQiFJqzBgg/how-the-nanogpt-speedrun-wr-dropped-by-20-in-3-months
- Automated LLM Speedrunning Benchmark: https://arxiv.org/abs/2506.22419
- Wen et al. 2025: https://arxiv.org/abs/2509.02046 ; Muon is Scalable: https://arxiv.org/abs/2502.16982
- Narang et al. 2021: https://arxiv.org/abs/2102.11972
- Switch Transformer: https://arxiv.org/abs/2101.03961 ; Ling EL: https://arxiv.org/abs/2507.17702
- Chinchilla: https://arxiv.org/abs/2203.15556 ; DCLM: https://arxiv.org/abs/2406.11794 ; Muennighoff: https://arxiv.org/abs/2305.16264 ; Kim et al.: https://arxiv.org/abs/2509.14786
- DeepSeek-V3: https://arxiv.org/abs/2412.19437
- BabyLM: https://arxiv.org/abs/2504.08165 ; https://arxiv.org/abs/2412.05149 ; https://aclanthology.org/2025.babylm-main.28/
- Frank 2023: https://www.researchgate.net/publication/373573294_Bridging_the_data_gap_between_children_and_large_language_models
- Carlsmith 2020: https://www.openphilanthropy.org/research/how-much-computational-power-does-it-take-to-match-the-human-brain/
- Benhaim, Bach, Kunstner 2026: https://arxiv.org/abs/2612.02334
- Full-batch GD post: https://lesswrong.com/posts/9gqjdRyJxSM6kS7zi/i-trained-gpt-2-with-full-batch-gradient-descent-so-you-don
