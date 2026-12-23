# Sparsity as the lever that scales: capacity per FLOP at the frontier

Written 2026-12-23. Builds on [`../directions/02-architecture.md`](../directions/02-architecture.md) §1–2 and §6, and does not repeat it. Low-precision training is out of scope.

The lens: a lever matters for the frontier (1e25–1e26 FLOPs, trillion-parameter MoEs) only if its compute multiplier **grows or at least holds** with scale. Labs decide by measuring 3–4 small sizes and extrapolating, so the useful small-scale contribution is a **slope**, not a headline number.

Tags: **[V]** = number seen on the source page during this review (abstract, HTML or README). **[R]** = search snippet, secondary source or memory; check before quoting. **[C]** = my own calculation from a published fit.

"EL" (efficiency leverage) = dense compute needed to match a sparse model's loss ÷ the sparse model's compute. It is the same thing as the repo's "speedup".

---

## 0. Bottom line

1. **MoE leverage grows with compute, and no published fit shows it saturating below 1e26.** Ling's law gives about **1.26x more leverage per decade of compute** at 3% activation [C], with 7x or more measured near 1e22 [V]. Krajewski's fine-grained law gives 20x at 1e20 and over 40x past 1e25 [V], but that rests on small exponent differences fitted at 129M–3.7B. What does saturate is **the return on more sparsity at fixed compute**: Kimi K2's sparsity-48 saves only 1.15x over sparsity-32 [V], and the benefit keeps diminishing as expert count passes about 256 [R]. The working frontier band is 1.6–6% activation [R]: DeepSeek-V3 is 37B/671B, Kimi K2 is 32B/1.04T, Ling 2.0 is 1/32.
2. **The trend for memory and lookup layers depends on the design.** Input-only n-gram or vocabulary tables lose value with scale: Chorus 1.34x → 1.16–1.20x [V], and Over-tokenized's gain on MoE shrinks downstream from 1.3B to 7B [V]. PEER's margin shrinks between two budgets [V]. Per-layer gated n-gram tables (N-gram PLE, Dec 2026) are the one design whose compute multiplier **rises** across 299M → 1B (1.53x → 1.62x at 2x params, 1.97x → 2.31x with bigger tables), and whose advantage over trading experts for tables grows from 1B to 7B [V]. Engram has no scale trend at all, only two budgets with a stable optimum [V].
3. **Memory and MoE mostly compound, but only up to an allocation optimum.** Engram does best with about 20–25% of sparse params in memory [V]. N-gram PLE does best at ρ = 0.75 at both 1B and 2B [V]. LongCat finds embeddings beat more experts only once MoE sparsity passes its "sweet spot", a total/active ratio a bit above 20 at 280M active, and the crossover moves out as models get wider [V]. One 2026 law (PKM vs MoE vs dense) finds memory wins only when parameter capacity is abundant relative to compute [V].
4. **Three interactions that matter at the frontier are open or barely touched.** (a) Muon × MoE: frontier MoEs train with Muon, but the only dense-vs-MoE-under-both-optimizers comparison found is for image generators [R]. (b) Data repetition × sparsity: MoEs overfit repeated data sooner than dense models and lose their advantage by about 32 epochs (80M–1B active) [V], and n-gram memories overfit at epoch boundaries [V], but MoE and memory have never been compared on one backbone. (c) Whether memory gains grow or shrink with scale, by design, under fair LR tuning: nobody has run the controlled comparison.

---

## 1. MoE efficiency leverage: what is established

| Source | What it finds about scale | Numbers | Tag |
|---|---|---|---|
| Ling team, "Towards Greater Leverage" ([2507.17702](https://arxiv.org/html/2507.17702v4)) | EL is a power law in activation ratio A and compute C. Granularity G acts as a modifier with an optimum "between 8 and 12" ("around 12"). "The efficiency advantage of MoE over dense models is amplified by the compute budget" | Unified law EL = Â^(α + γ(log G)² + β log G), α = a + d·log C; a = 1.23, d = −0.0761, γ = 0.0167, β = −0.117, A_start = 0.0163, A_max = 5.28e16. Predicts **over 7x at 1e22** for A = 3.1%, G = 12. Ling-mini-beta (0.85B active) matched a 6.1B dense model on 1T tokens with over 7x less compute | [V] |
| Same fit, evaluated by me (log base 10; A counts shared experts, (Ea+Es)/(E+Es) [V]) | My evaluation gives 5.4x at 1e22 where the paper says over 7x, so my reconstruction runs about 25% low. Read the **ratios** below, not the levels | A = 1/32: 1.13x at 3e15, 1.5x at 5e16, 2.0x at 1e18, 3.2x at 1e20, **8.1x at 1e24, 12.9x at 1e26**. A = 1/8: 1.08, 1.3, 1.6, 2.1, 3.9, 5.2. **Growth per decade ≈ Â^(−0.076): 1.26x at A = 3%, 1.3x at A = 0.5%.** The fitted G optimum doesn't reproduce 8–12 either (another sign the base or definitions differ) | [C] |
| Krajewski et al., fine-grained MoE ([2402.07871](https://arxiv.org/html/2402.07871v1)) | L = c + (g/G^γ + a)/N^α + b/D^β. MoE α = 0.115 and β = 0.147, against dense α = 0.126 and β = 0.127. The gap "widens as we scale up" | 20x at 1e20, **over 40x past 1e25**. Compute-optimal G rises from 8 (3e18) to 64 (5e25), at E = 64. Trained 129M–3.7B; the 1T-active rows are extrapolated with wide bootstrap CIs. Routing cost can dominate at G = 64 | [V] |
| Clark et al. 2022, routed LMs ([2202.01169](https://arxiv.org/abs/2202.01169)) | Routing helps only up to some model size | Krajewski says this came from a fixed token count and fixed expert size, and is reversed once those are relaxed ([2402.07871](https://arxiv.org/html/2402.07871v1)) | [R] (Clark's numbers), [V] (the rebuttal) |
| Abnar et al., "Parameters vs FLOPs" ([2501.12370](https://arxiv.org/html/2501.12370)) | Loss is a parabola in sparsity at fixed total params. The optimal sparsity "converges to 1" as models grow. The slope of loss against sparsity "shows no significant change" across budgets, so no diminishing benefit when total params are unconstrained | 3e19–1e21 FLOPs, sparsity 0–98%. **Up to about 500M total params, dense is optimal at fixed total size** for most budgets | [V] |
| Kimi K2 ([2507.20534](https://arxiv.org/html/2507.20534v2)) | Returns on extra sparsity diminish at fixed active params | At loss 1.5, sparsity 48 cuts FLOPs **1.69x / 1.39x / 1.15x** against sparsity 8 / 16 / 32. Chose 384 experts, top-8, plus 1 shared; 32.6B active of 1.04T; Muon/MuonClip; 15.5T tokens | [V] |
| DeepSeek-V3 ([2412.19437](https://arxiv.org/abs/2412.19437)) | Frontier reference design | 671B total, 37B active (5.5%), 14.8T tokens, MTP [V]. 256 routed experts + 1 shared, top-8, aux-loss-free balancing [R] | [V]/[R] |
| Ling 2.0 ([2510.22115](https://arxiv.org/abs/2510.22115)) | The EL law applied from 16B up to 1T | 1/32 activation; "up to 7-fold active-compute efficiency" against dense. Ling-flash-2.0 (6.1B active) ≈ 40B dense | [R] |
| Zhao et al., comprehensive MoE law ([2509.23678](https://arxiv.org/abs/2509.23678)) | 446 experiments | The optimal number of active experts and the shared ratio don't depend on architecture or data size. **The optimal activation ratio gets sparser as N grows** | [V] |
| Tian et al., hyperparameters across sparsity ([2609.08690](https://arxiv.org/abs/2609.08690)) | Optimal LR and batch size shift with activation ratio by an extra power-law factor | 1,800 runs, 6 active sizes, ≤6B total, about 20T tokens; held-out 12B at 1/64 activation | [V] |
| Ludziejewski et al., joint MoE laws ([2502.05172](https://arxiv.org/abs/2502.05172)) | At equal loss, MoE can beat dense on memory too | 280+ runs, ≤2.7B active, ≤5B total | [V] |
| Saturation in expert count | Gains from more sparsity "quickly diminish" past about 256 experts (attributed to earlier work in an ICLR 2026 paper) | — | [R] |

**Read.** Every fit agrees on direction: EL rises with compute, and the compute-optimal design gets sparser and finer-grained as budgets grow. They disagree on size. Ling's law gives about 8–13x at 1e24–1e26 [C]. Krajewski's gives over 40x [V], but that comes from extrapolating a 0.011 difference in exponents across six decades, so take it as an upper bound. **No source shows EL saturating with compute.** What saturates is the marginal value of more sparsity at a fixed budget (K2's 1.15x from 32 → 48), and the systems cost (all-to-all, memory) sets the practical ceiling before the loss curve does. Frontier labs already sit at 1/32–1/48, so **MoE as such is claimed**. What is still open is how MoE interacts with everything else.

**Implication for small experiments.** At Mac budgets (1e15–1e17 FLOPs), Ling's law predicts EL of only **1.1–1.5x** [C]. Abnar says dense wins at fixed total params below about 500M [V]. So a MoE comparison at 5–30M active must (i) let total params grow (EL is defined at matched compute, not matched size), (ii) tune LR per sparsity level (Tian 2609.08690), and (iii) resolve differences of about 0.01–0.03 nats, which needs seeds.

## 2. Memory and lookup layers: parameters at about 0 FLOPs

| Method | Scale-trend evidence | Numbers | Tag |
|---|---|---|---|
| **Memory Layers at Scale** (Meta, [2412.09764](https://arxiv.org/html/2412.09764)): product-key memory, shared pool, 3 layers, SiLU gate | Mixed. In relative terms the gain **shrinks** with base size; in absolute terms it holds or grows | Memory+ beats dense with 2x the params on QA; sits "between dense models with 2x to 4x more compute"; beats compute- and param-matched MoE "by large margins". TriviaQA gap over dense stays at about 10–12 F1 from 134M to 1.3B, so the ratio falls from about 2.4x to 1.3x. NQ gap goes 2.3 → 5.9. At 8B the MMLU gain is +8.8 at 200B tokens and **+3.4 at 1T tokens** (the gain shrinks with training length) | [V] |
| **PEER**, a million experts ([2407.04153](https://arxiv.org/html/2407.04153)) | **Shrinks** between its two budgets | C4 perplexity reduction vs dense is 13.5% at 6e18 and 10.2% at 2e19. Margin over MoE 0.78 → 0.67, over PKM 1.29 → 0.91 | [V] |
| **UltraMem / UltraMemV2** (ByteDance, [2411.12364](https://arxiv.org/html/2411.12364v2), [2508.18756](https://arxiv.org/html/2508.18756v1)) | V1 matched only 2-expert MoE. V2 matches 8-expert MoE at equal compute and params, up to 2.5B active / 120B total. "Activation density has greater impact … than total sparse parameter count" | An inference-memory-bandwidth win, roughly loss parity | [R] |
| **Over-tokenized Transformer** ([2501.16975](https://arxiv.org/html/2501.16975)) | On MoE, the loss gain holds and the downstream gain **shrinks** with scale; the authors suspect overlap with MoE's sparse params | L = 2.6754 − 0.0256·log10(m) on OLMoE-1.3B. Loss −0.082 (OLMoE-1.3B) vs −0.076 (7B); downstream +0.014 → +0.007. 400M with OE ≈ a 1B baseline. Throughput cost 4.6–8.3% | [V] |
| **Engram** (DeepSeek, [2601.07372](https://arxiv.org/html/2601.07372v1)): hashed 2- and 3-grams, multi-head hash, context gate | No size trend, only 2 budgets. The optimal allocation is stable (ρ ≈ 75–80% MoE) at 2e20 and 6e20. Loss falls log-linearly with slots, with no exponent given. The gap to MoE "continues to widen" late in training | Loss 1.7248 → 1.7109 at 6e20. Engram-27B vs iso-param, iso-FLOP MoE-27B: MMLU +3.0, BBH +5.0, ARC-C +3.7, HumanEval +3.0. 100B-param table offloaded to host memory for under 3% overhead | [V] |
| **LongCat** "Scaling Embeddings Outperforms Scaling Experts" ([2601.21204](https://arxiv.org/html/2601.21204v2)) | NE beats more experts **only past the MoE sweet spot**. The advantage grows with **width** and shrinks with **depth** | At 280M active the crossover is at total/active a bit above 20, and NE loses once the ratio passes 30. At 1.3B active NE stays ahead even at 50:1. Keep NE at no more than 50% of params. Past 20 layers the NE advantage contracts sharply. LongCat-Flash-Lite: 68.5B total, 31.4B NE | [V] |
| **N-gram PLE**, "Many Sites, Rich Gates" (Tarjan, Dec 2026, [2612.13575](https://arxiv.org/html/2612.13575)): per-layer, channel-gated n-gram tables | **Grows.** The multiplier rises at every size tested | Dense 299M → 1B: loss gain −0.067 → −0.047, but the **compute multiplier rises 1.53x → 1.62x** (2x params) and **1.97x → 2.31x** (tables taking total to 1.5–5.1B). On MoE, swapping 25% of experts for tables gains 0.26% / 0.37% / 0.46% of loss at 1B / 2B / 7B. Engram never beats the all-expert MoE in this setup. Site ablations only at 299M (11 of 22 sites: +0.0095 loss). Single author | [V] |
| **SCONE** (Google, [2502.01637](https://arxiv.org/abs/2502.01637v1)): f-gram embeddings from a jointly trained f-gram model, offloaded | Beats a 1.9B baseline with half the inference FLOPs | Inference-side; not training-compute matched | [R] |
| **COUNT** ([2610.20456](https://arxiv.org/abs/2610.20456)): n-gram counts in host memory, no learned params | One size (1B) | As good as **57% more compute**. When GPU memory is the limit, giving it to backbone params beats learned n-gram tables | [V] |
| **Chorus** (Kocur, [2611.34725](https://arxiv.org/abs/2611.34725)): input-side n-gram table | **Shrinks**, and shrinks more under fair LR tuning | 1.34x at 16M → 1.16–1.20x at 107–349M; per-size LR tuning cuts the gain by 34–54% | [V] (via 02) |
| **PKM vs MoE vs dense law** (Stefaniak et al., Nov 2026, [2611.37471](https://arxiv.org/abs/2611.37471)) | Regime-dependent. PKM wins when capacity is abundant relative to compute, MoE in the middle, dense when compute is abundant. No combined architecture tested | 421 runs, ≤21.9B total, ≤128B tokens | [V] |
| modded-nanogpt bigram hash ([README](https://github.com/KellerJordan/modded-nanogpt)) | One scale (124M) | Record 62: 1.748 → 1.655 min (about 5.6%); record 92 adds an 84.6M-row n-gram table bundled with 5 other changes (see 02 §7) | [V] (via 02) |
| This repo's pilot ([`../../runs/005/RESULTS.txt`](../../runs/005/RESULTS.txt)) | One scale (d = 256, head-dominated) | Bigram table 1.08x; Muon × bigram multiplies exactly (1.58x) | measured |

**Read.** The pattern across studies: **tables read once at the input act like a fixed n-gram prior that larger backbones learn for themselves, so their value falls with scale** (Chorus, Over-tokenized on MoE, LongCat's depth effect, and Memory+ in relative terms at longer training). **Memory read at many layers through a hidden-state gate behaves like capacity, and its multiplier holds or rises** (N-gram PLE; Memory+ in absolute terms). That pattern is my synthesis across papers with different data, tokenizers and tuning. No one has tested it in one controlled study, which makes it a candidate (§4 Q2).

## 3. Other conditional compute

| Method | Scale evidence | Tag |
|---|---|---|
| Expert-choice routing ([2202.09368](https://arxiv.org/abs/2202.09368)) | Over 2x faster convergence than top-1/top-2 at 8B/64E (one scale). It leaks future-token information in causal LMs, and frontier MoEs use token-choice with aux-loss-free balancing instead. A 2026 diffusion-LM paper: EC 2.0x faster than TC ([2604.01622](https://arxiv.org/html/2604.01622v1)) | [R] |
| Mixture-of-Depths ([2404.02258](https://arxiv.org/abs/2404.02258)) | Training at parity with an isoFLOP-optimal transformer; the gain is per-forward FLOPs at inference. RankMoD (ICML 2026) says MoD "scales more slowly than dense FFN" ([listing](https://icml.cc/virtual/2026/75866)). No 2025–26 large-scale MoD law found | [V] (MoD), [R] (RankMoD) |
| Mixture-of-Recursions ([2507.10524](https://arxiv.org/abs/2507.10524)) | Matched-FLOP gain of about 1% NLL; loses at 135M, matches or wins above 360M (see 02 §4) | [V] (via 02) |
| Looped MoE scaling laws ([2609.40316](https://arxiv.org/abs/2609.40316)) | Sparsity about 3x in active-param efficiency; recurrence about 2x in total-param efficiency on reasoning | [R] |

**Read.** Nothing outside MoE and memory has scale-growing evidence for training compute. PEER is the fine-grained limit of MoE, and its margin shrank across its two budgets.

## 4. Unclaimed questions a small-scale slope experiment could answer

Shared protocol for all three:
- **3–4 sizes** at about 5M, 12M, 30M and 70–100M active non-embedding params. The first three run on the Mac; the top size goes on a rented GPU. A 100M model at 20 tokens/param is about 1.2e18 FLOPs, roughly an hour on one H100 at 40% MFU, a few dollars [C].
- **Speedup is FLOPs-to-target against a per-optimizer dense compute curve**, the same metric as `harness/compare2.py`, with the output head counted. The current d = 256 / 50k-vocab model puts 80% of FLOPs in the head (README), which would hide any FFN-side lever. Use a smaller vocabulary (the untracked `scripts/retokenize.py` may already do this) or start at d ≥ 384, so the head is under about 35% of FLOPs.
- **Tune LR per cell** (3-point sweep). Chorus lost 34–54% of its gain under fair tuning, and MoE's optimal LR shifts with sparsity (2609.08690).
- **2–3 seeds at the two smallest sizes**, to measure the noise floor first. The effects are 0.01–0.03 nats.
- Report **d log(speedup) / d log C** with a CI. That slope is the frontier-relevant output.

### Q1. Does Muon's gain hold up better on MoE than on dense models? (optimizer × sparsity slope)

**Why it matters.** Frontier MoEs now train with Muon: Kimi K2 [V], and a 2026 survey says most open frontier MoEs since 2025 do [R]. On dense models, Muon's tuned gain falls from about 1.4x at 0.1B to 1.1x at 1.2B ([01](../directions/01-optimization.md) [V]). Moonlight's "about 2x" was measured on MoE ([2502.16982](https://arxiv.org/abs/2502.16982) [V via 01]). If Muon's gain holds on MoE while it fades on dense models, optimizer gains at the frontier are larger than the dense benchmarks say, and MoE leverage measured under AdamW (Ling, Krajewski) understates frontier EL. If the two overlap, it runs the other way.

**Experiment.** {dense, MoE} × {AdamW, Muon} × 4 sizes.
- MoE: 16 routed experts + 1 shared, top-2, fine-grained (G = 4); A ≈ 3/17 at the small sizes and 1/16 at the top size.
- Router on AdamW, with a batch-mean-subtracted router input (cheap insurance from [2610.37914](https://arxiv.org/abs/2610.37914) [V]).
- 20 tokens/param, plus one 80 tokens/param check at 12M.
- Fit dense loss-vs-compute curves per optimizer, then compute EL_AdamW and EL_Muon at each size.
- Output: the interaction I = EL_Muon / EL_AdamW and its slope over C. About 16 cells × 3 LRs, plus seeds.
- Mac memory: at 30M active, total ≈ 120–150M, comfortable. The 70–100M rung needs the GPU.

**Novelty (searched 2026-12-23).** No language-model study found that compares the MoE-over-dense advantage under Muon vs AdamW.
- The only direct test is for image generators: the MoE gain goes from 12–20% under AdamW to 24–40% under Muon-family optimizers, at a single LR per pair ([2611.41781](https://arxiv.org/pdf/2611.41781) [R]; the abstract itself has no such numbers).
- Muon-on-MoE papers study balancing ([2610.37914](https://arxiv.org/abs/2610.37914) [V]) or loss spikes ([2610.37062](https://arxiv.org/pdf/2610.37062) [R]), not leverage.
- A LoopTitan result shows an MoE architecture gain vanishing under Muon ([2611.34821](https://arxiv.org/pdf/2611.34821) [R]), so the interaction is plausibly large in either direction.
- Status: **unclaimed for LMs, with a positive pointer from vision.** Read Moonlight's scaling section and 2611.41781 in full first.

**Expected effect.** At these budgets EL is about 1.2–1.5x [C] and Muon about 1.3–1.5x, so I is likely 0.9–1.2x. The slope is what matters. A slope of +0.05 per decade compounds to about 1.4x by 1e24.

**Risks.**
- The interaction is a ratio of ratios, so the noise compounds. Seeds are mandatory.
- MPS MoE kernels are slow. That is fine, because the metric is FLOPs.
- Results at 5–100M may not transfer: Abnar's dense-optimal region sits below about 500M total.

### Q2. Which memory designs gain with scale? A controlled slope comparison

**Why it matters.** §2 contradicts itself depending on where the memory is read: input-only tables shrink with scale (Chorus, Over-tokenized on MoE, LongCat with depth), per-layer gated tables grow (N-gram PLE). If the read-site and gate pattern decides the sign of the slope, labs get a cheap design rule, and the field gets a lever at about 0 FLOPs that holds at scale and compounds with MoE (Engram, PLE).

**Experiment.**
- Backbones: dense and MoE (A = 1/8) at 4 sizes.
- Memory variants at a matched table budget (1x and 4x backbone params):
  - (a) input-only hashed 2–3-gram embedding (speedrun/LongCat style)
  - (b) the same tables read at every layer through a channel gate (PLE style)
  - (c) PKM / Memory+ at 3 layers, sharing one pool
  - (d) a control: the same extra params spent on more experts
- Muon on the backbone; Adam or Lion at 5x LR on the tables, as both Engram and PLE do.
- Output: the speedup of each variant and its slope over C, plus the interaction with MoE: is speedup(MoE + memory) / (speedup(MoE) × speedup(memory)) above or below 1, and does that change with size?
- Mac: tables up to about 50M rows × 64 dims fit comfortably (with dense Adam states, 3–4x the table).

**Novelty (searched 2026-12-23).** **Partly claimed.**
- PLE fits a size law for its own design from 299M to 1B and runs its site ablations at one size (299M) [V].
- LongCat varies width and depth for input NE [V]. Stefaniak compares PKM vs MoE regimes but does not combine them [V]. Chorus covers input-only on dense [V].
- Not found: one study measuring the **scale slope of input-only vs per-layer vs PKM** under per-size LR tuning, with the MoE interaction.

**Expected effect.** Input-only 1.1–1.3x, shrinking by about 0.05x per doubling of model size (Chorus). Per-layer gated 1.3–1.6x, flat or slowly rising. PKM in between. The repo's pilot bigram (1.08x) gives the scale of the effect at the smallest size.

**Risks.**
- PLE's single-author claims need replication, and this experiment is partly that.
- Slopes over 5–100M may reflect a "small models lack n-gram capacity" regime that ends well before 1B.
- Table optimizer details (Lion vs Adam, untouched rows) move results by about 0.001–0.01 [V], which is the size of the effect being measured.

### Q3. Under repeated data, which kind of sparse capacity holds up, and does the epoch where it breaks move with scale?

**Why it matters.** Frontier pretraining is heading into data-constrained, multi-epoch territory. MoEs overfit repeated data faster than dense models, in proportion to **total** params, and lose their advantage by about 32 epochs (80M–1B active) ([Jha et al. 2609.11917](https://arxiv.org/abs/2609.11917) [V]). n-gram memories "fork" at epoch boundaries, and "larger training budgets and heavily crowded tables suppress it" ([2610.00394](https://arxiv.org/abs/2610.00394) [V]). If the frontier has to repeat data, the optimal sparsity and the share given to memory could both fall. That is the main open question about whether 1/32–1/48 activation is still right at the frontier.

**Experiment.**
- Fixed unique pool U = 25–100M tokens of FineWeb-Edu (already on disk); epochs 1, 4, 16, 32.
- Arms at 3 sizes, all at matched total params: dense, MoE (A = 1/8), dense + input table, dense + gated per-layer table.
- Optionally an expert-dropout arm, since Jha found masking-based regularization lets MoE win past 64 epochs [V].
- Output: EL(epochs, size) for each kind of sparse capacity, and whether the breakeven epoch count scales with active or total params.

**Novelty.** **Partly claimed.** Jha et al. covers the MoE arm at 80M–1B [V], and the Forking paper covers n-gram memory qualitatively [V]. Not found: MoE and memory compared on one backbone, or how the breakeven epoch count moves with scale for memory. **Read Jha et al. in full before building. It may already contain the size trend for MoE.**

**Expected effect.**
- EL drops from about 1.3x (1 epoch) to ≤1x by 16–32 epochs for MoE.
- Tables likely break earlier: every row is memorization capacity, and rare rows overfit first (as in recommender systems, [2505.05605](https://arxiv.org/abs/2505.05605) [R]).
- A gated per-layer table might degrade more gracefully than an input table.

**Risks.**
- The most claimed of the three.
- Small U at small sizes may sit in a regime with no frontier analogue, since frontier data repetition is closer to 2–8 epochs.

## 5. Other open questions (not ranked as projects)

- **Optimal sparsity at the frontier.** The laws say sparser (Abnar: "converges to 1"; Zhao: sparser with N [V]), but frontier labs stop at 1/32–1/48 because of systems cost and K2's 1.15x diminishing return [V]. Whether memory layers are the cheaper way to keep adding inactive params past that point (offloadable: Engram under 3% overhead for a 100B table [V]) is the real frontier question. Q2 and Q3 feed it.
- **Hyperparameter confounds in every MoE-vs-dense number.** Optimal LR and batch size shift with A (2609.08690 [V]). Leverage reported at a single LR across sparsities (including the image-gen Muon result) may be biased in either direction.
- **Training length.** Memory+'s gain falls from +8.8 to +3.4 MMLU between 200B and 1T tokens at 8B [V], while Engram's loss gap widens late [V]. Which way memory gains go with tokens per param is unresolved, and it matters because frontier models are heavily over-trained.

## 6. Sources to read in full before building

1. Moonlight ([2502.16982](https://arxiv.org/abs/2502.16982)), scaling section, and 2611.41781's optimizer ablation: before Q1.
2. N-gram PLE ([2612.13575](https://arxiv.org/html/2612.13575)), §4.4–4.6 and Table 22, plus LongCat's width and depth sections: before Q2.
3. Jha et al. ([2609.11917](https://arxiv.org/abs/2609.11917)) full results: before Q3.
4. Ling EL paper Fig. 1 / Table 2 with its exact log base: needed to report absolute EL numbers rather than my [C] reconstruction.
