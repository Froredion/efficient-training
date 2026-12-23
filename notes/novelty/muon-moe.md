# Novelty check: does Muon's speedup over AdamW hold up better on MoE than on dense LMs as scale grows?

Date: 2026-12-23. Candidate study: a {dense, MoE} × {AdamW, Muon} grid at several sizes, LR tuned per cell, 3 seeds, measuring whether the Muon/AdamW compute ratio decays more slowly with size for MoE than for dense (a positive scale interaction of the two levers).

Evidence tags, as in `notes/backward-prior-art.md`:
- **[V]**: I opened the source (arXiv HTML full text, abstract via the arXiv API, or a GitHub page) during this check and the claim is in it. Most numbers below were checked by grepping the full HTML text, not only read from a summary.
- **[S]**: from a search-result extract or conference listing, not opened.
- **[R]**: recalled, not re-checked.
- **[local]**: checked on this machine.

Coverage: web search (standard and extended) for Muon/MoE/optimizer-interaction terms; the arXiv API for every abstract containing "Muon" with "MoE", "mixture of experts" or "experts" (about 50 ML hits, each screened by title, about 25 by abstract); full-text reads of Moonlight, Wen et al. 2025, Essential AI, Dion, Kimi K2, GLM-4.5, DeepSeek-V4, Qwen3.8-Next, Khona et al. (NVIDIA), HyperP, MSSP, Spectral Sphere, Hernanz 2026, Sengupta 2026, Repr-MoE, TABS, Xin 2026, Mehta et al., "Muon can fail silently on small blocks", Abnar et al., and Ling's EL scaling law. **Gaps:** the Semantic Scholar API was rate-limited, so Moonlight's citation tree (hundreds of citers) was covered only through search and the arXiv abstract query. The OpenReview page of the HiLD workshop paper (Wang, Hayou, Nalisnick) was blocked; it is described from its ICML listing [S] and from Hernanz's account of it [V]. Marin / Open Athena MoE optimizer experiments: none found.

## 1. Verdict: PARTLY CLAIMED

**The single-scale 2×2 (MoE × Muon) has been measured, and both measurements found a positive interaction. Nobody has measured how the interaction changes with model size in LMs, under per-cell tuning, in token-equivalent units.**

What is claimed:
- **LM, one size, untuned per cell, aliased:** Sengupta 2026 ([arXiv 2611.24540](https://arxiv.org/abs/2611.24540)) ran a replicated 2^(5−1) factorial that includes MoE (E) and Muon (M) at about 51.5M active / 161.3M total params, 300M tokens, 2 seeds. The ME contrast is **−0.0092 nats** (seeds −0.0094 / −0.0090), above the paper's ±0.0043 simultaneous margin, so the two **combine slightly better than additively**. Two caveats: ME is aliased with the three-way GSH interaction, and "We do not tune each architecture separately" [V]. On the usual ±1 contrast coding, this makes Muon worth about −0.060 nats with MoE on versus −0.041 without (my arithmetic from the paper's M and ME contrasts).
- **Images, one size, single shared LR:** Repr-MoE (NVIDIA, [arXiv 2611.41781](https://arxiv.org/abs/2611.41781), Nov 2026), Table 3: "Muon-family optimizers consistently widen MoE's gain over dense models from 12–20% under AdamW to 24–40%" (unguided FID, 4 settings) [V]. The Muon LR was tuned on the dense models, which if anything favours dense [V].
- **Spectral hint, LM:** Moonlight says that "mixture-of-expert models can benefit more from Muon", but only on the evidence of higher SVD entropy in router weights, not of loss [V].

What is **not** claimed (the open angle):

> A per-cell-tuned, multi-seed {dense, active-matched MoE} × {AdamW, Muon} LM grid across ≥3 sizes, which reports the **Muon/AdamW token-equivalent ratio for each architecture as a function of size**. Concretely: does MoE change the slope of the decay that Wen et al. measured for dense models (1.4x at 0.1B → 1.1x at 1.2B)? Add a decomposition of the effect into experts-on-Muon versus backbone-on-Muon.

Every LM paper that has both a dense and an MoE Muon-vs-AdamW number (Moonlight, Khona/NVIDIA, Spectral Sphere, TABS, Monarch-Muon, Mehta et al.) puts them at different sizes, budgets or architectures, or reports a single size. None fits a size trend for both architectures on one setup.

Two pieces of evidence point the same way (MoE ≥ dense gain), but neither is clean:
- TABS: Muon's loss gap is about 3x larger on a 30B-A3B MoE than on a 1.7B dense model. The MoE number is not at a decayed endpoint.
- Monarch-Muon: the gap is 0.09 nats on a 1B MoE versus 0.03 on a 257M dense model, with structured weights and different sizes.

One small, low-quality LM study finds **no** amplification: Mehta et al. measure FLOPs-to-target Muon/AdamW of 0.52 for MHA and 0.48/0.90 = 0.53 for MoE-MLA at a single size.

## 2. Closest works

| # | Work | Setup | Sizes | Dense and MoE on the same setup, Muon gain vs size? | Muon vs AdamW result | Tag |
|---|---|---|---|---|---|---|
| 1 | **Sengupta, "Do Frontier Model Ingredients Add Up? A Replicated Factorial Study"** ([2611.24540](https://arxiv.org/abs/2611.24540), Nov 2026) | 8-layer decoder, FineWeb, 1024 ctx, 300M tokens, 65,536 tok/step; 16-config resolution-V fractional factorial × 2 seeds over {gate G, Muon M, extra norm S, MoE E (32 routed experts, top-3, 1 shared; sigmoid + bias balancing + seq-wise loss 1e-4), Gated DeltaNet H}. Routers stay on AdamW; Moonlight update scale; one LR per optimizer family | 51.5M active; MoE 161.3M total | **2×2 at one size only**; no size variation ("do not establish… behaviour at larger scales") | M main effect −0.0506 nats, E −0.0983, **ME/GSH −0.0092** (σ per run ≈ 0.0036; ±0.0043 margin) | [V] |
| 2 | **Repr-MoE, "Scaling MoE Image Generators with Better Representations"** ([2611.41781](https://arxiv.org/abs/2611.41781), NVIDIA, Nov 2026) | Diffusion (PixelDiT-B/16 pixel, SiT-B/2 latent), ImageNet 256, 400K steps; MoE N=128 vs dense at matched activated params; router on AdamW; one LR per optimizer for both archs | 131–185M dense total; MoE ~430–520M | 2×2 at one size; the text-to-image scaling study (S–XL) uses MuonH only | Pixel + REPA: dense 46.4→35.9 FID (−23%), MoE 40.3→24.2 (−40%). MoE gain over dense: −12/−20% (AdamW) vs −24…−40% (Muon family) | [V] |
| 3 | **Moonlight, "Muon is Scalable for LLM Training"** ([2502.16982](https://arxiv.org/abs/2502.16982), Moonshot, Feb 2025). This is the same paper as "Muon is scalable" | Scaling law: **dense** Llama-style, 5 sizes 399M–1.5B, 8.9B–38.9B tokens, AdamW grid-searched, Muon reuses AdamW HPs; "Muon only requires about 52% training FLOPs". MoE: Moonlight (Muon) vs Moonlight-A (AdamW), 2.24B active / 15.29B total, 1.2T tokens | dense 0.4–1.5B; MoE one size | **No.** The scaling law is dense-only; the MoE is one point at another scale. Wen et al. note the MoE comparison used "not fully decayed" LR, which "may significantly favor Muon" [V] | MoE @1.2T: MMLU 60.4 vs 60.2, HumanEval 37.2 vs 29.3, BBH 43.2 vs 45.3. Router SVD-entropy gap read as "MoE can benefit more from Muon" | [V] |
| 4 | **Wen et al., "Fantastic Pretraining Optimizers"** ([2509.02046](https://arxiv.org/abs/2509.02046), ICLR 2026) | Tuned benchmark, 11 optimizers, 1–8x Chinchilla | 130M–1.2B dense | **Dense only** (the only MoE mention is the critique of Moonlight) | Matrix-optimizer speedup 1.4x (0.1B) → 1.1x (1.2B) | [V] |
| 5 | **Essential AI, "Practical Efficiency of Muon for Pretraining"** ([2505.02222](https://arxiv.org/abs/2505.02222)) | Compute–time Pareto, batch size | up to 4B dense | **Dense only** (no MoE in text) | Muon keeps data efficiency at large batch | [V] |
| 6 | **Dion** ([2504.05295](https://arxiv.org/abs/2504.05295), Microsoft) | Low-rank orthonormal updates vs Muon/AdamW, FineWeb | 160M–3B dense | **Dense only** (no MoE in text) | Dion ≈ Muon at full rank | [V] |
| 7 | **Khona et al. (NVIDIA)** ([2607.20548](https://arxiv.org/abs/2607.20548), 2026) | Muon/SOAP vs AdamW via update-RMS matching; Nemotron-3 data, 1–3T tokens | 30B-A3B, 72B-A8B MoE; 8B dense (SOAP stability) | **No** dense-vs-MoE Muon gain. Muon advantage shown at 2–3x batch on MoE; experts see effective batch B·k/N | Muon matches/beats AdamW at baseline batch; keeps improving with batch where AdamW doesn't | [V] |
| 8 | **Spectral Sphere (Xie et al.)** ([2601.08393](https://arxiv.org/abs/2601.08393), ICML 2026) | AdamW / Muon / MuonSphere / SSO; LR set for AdamW | Dense 1.7B (100B tok); MoE 8B-A1B (64 experts top-4 + 1 shared) | Both archs, **one size each, different sizes**; MoE numbers only in a figure (not extracted) | Dense: Muon reaches AdamW loss in **12% fewer steps** at AdamW-tuned LR | [V] |
| 9 | **TABS benchmark** ([2612.34407](https://arxiv.org/abs/2612.34407), Huawei, Dec 2026) | Ascend NPUs; shared base LR; Muon vs AdamW | Qwen3 0.6B, 1.7B dense; 30B-A3B MoE; Qwen2-MoE 7B-A1.5B | Both, different sizes and budgets; MoE at a non-decayed step | 1.7B dense final val: 2.603 vs 2.650 (Δ −0.047). 30B-A3B train loss @2,921 steps: 2.429 vs 2.562 (Δ −0.132) | [V] |
| 10 | **Monarch-Muon** ([2610.17429](https://arxiv.org/abs/2610.17429), OPT 2026) | Monarch-factored weights; Monarch-Muon vs Monarch-AdamW | 257M dense; 1B MoE | Both, different sizes, structured weights | Dense 3.06 vs 3.09; MoE 2.68 vs 2.77 | [V] abstract |
| 11 | **Mehta et al., "Muon: Training and Trade-offs with Latent Attention and MoE"** ([2509.24406](https://arxiv.org/abs/2509.24406), NeurIPS 2025 workshop) | Table 3: {MHA, MLA, MoE-MLA} × {AdamW, Muon} at the XL size; MoE confounded with MLA; expert count, LR tuning, seeds and tokens not reported; abstract numbers disagree with the tables | XL 202.7M dense; MoE unspecified | One size; dense-only scaling (Fig. 1) | FLOPs-to-target Muon/AdamW: MHA 0.52, MoE-MLA 0.48/0.90 = 0.53 (**no amplification**) | [V] |
| 12 | **Hernanz, "Muon Makes the First MoE Layer Harder to Balance"** ([2610.37914](https://arxiv.org/abs/2610.37914), Oct 2026; [code](https://github.com/marcoshernanz/muon-moe-routing)) | DeepSeek-style MoE (32 experts top-4, shared expert, dense block 0, bias balancing), FineWeb-Edu, 16k BPE; LR tuned per optimizer at 0.5B tokens; 3 seeds; per-group optimizer partitions | 55M active / 303M total (1B tok); 108M active (3B tok) | **MoE only, no dense arm** | Small model, 1B tok: val loss 3.255 (AdamW) vs **3.177 (Muon), Δ −0.078** (paired range −0.086…−0.062) | [V] |
| 13 | **HyperP (Ren et al., Microsoft)** ([2603.28743](https://arxiv.org/abs/2603.28743)) | MuonH + transfer law; dense ladder d=8…24 (208M–3.8B) with Muon, MuonH, MuonH+HyperP; MoE (S=8) **only with HyperP** | 208M–3.8B active | No AdamW arm; no Muon-baseline MoE arm | HyperP 1.58x CEL over Muon (dense); HyperP-MoE 3.38x over dense | [V] |
| 14 | **Xin, "Tune the Baseline First"** ([2611.02529](https://arxiv.org/abs/2611.02529), Nov 2026; [code](https://github.com/ethxin0011/weight_decay_ladder)) | Muon-SW vs Muon, jointly tuned LR·WD, MoE ladder, one T4 | 1.9M–15M active | MoE only; no AdamW | ~90% of the untuned gain was a tuning gap; the tuned gap grows with size. **Methodological warning for this study** | [V] |
| 15 | MoE-only Muon reports: **MONA** ([2605.26842](https://arxiv.org/abs/2605.26842)): 3 MoE scales 1B–68B, Muon > AdamW [V abstract]. **ExpertMuon-Compass** ([2610.04140](https://arxiv.org/abs/2610.04140)): 330.6M-param MoE at 8.2M tokens, AdamW 6.04 vs Muon ~5.47 [V]. **LoopTitan** ([2611.34821](https://arxiv.org/abs/2611.34821)): Muon removes residual-scale gains seen under AdamW [V abstract]. **LIFT** ([2612.20176](https://arxiv.org/abs/2612.20176)): dense 130M–1.3B and a 1.1B-active MoE, Muon base only [V abstract] | — | — | No dense × optimizer cross | — | [V] |
| 16 | Production MoE reports using Muon: **Kimi K2** ([2507.20534](https://arxiv.org/abs/2507.20534)), **GLM-4.5** ([2508.06471](https://arxiv.org/abs/2508.06471)), **DeepSeek-V4** ([2606.19348](https://arxiv.org/abs/2606.19348)), **Arcee Trinity** ([2602.17004](https://arxiv.org/abs/2602.17004)), **Laguna** ([2605.27605](https://arxiv.org/abs/2605.27605)), **Motif 3** ([2608.09119](https://arxiv.org/abs/2608.09119)), **Qwen3.8-Next** ([2608.30320](https://arxiv.org/abs/2608.30320)), **Kimi K3** ([2607.24653](https://arxiv.org/abs/2607.24653)) | Muon chosen; no AdamW ablation with numbers. K2 points to Moonlight for the gain and reports logit explosion in a 9B-A53B vanilla-Muon run. GLM-4.5: Muon "can accelerate convergence and tolerate larger batch sizes", no numbers. Kimi K3 text has no AdamW mention | frontier | No | — | [V] |

## 3. How experts and routers are handled, and whether it matters

- **Per-expert orthogonalization is the norm.**
  - Motif 3: "Each expert is an independent Muon orthogonalization unit", batched Newton-Schulz over stacked experts [V].
  - Hernanz: "each of the three matrices of every routed expert as a separate matrix", as in DeepSeek-V4 [V].
  - xtuner switched from joint to per-expert orthogonalization in [PR #1582](https://github.com/InternLM/xtuner/pull/1582) (merged Mar 2026) [V via 2612.08388].
  - Moonlight does not say explicitly; it treats experts as separate matrices for SVD-entropy analysis [V].
  - Joint orthogonalization (all of a layer's experts as one matrix) is "a different optimizer, not a fix" ([2612.08388](https://arxiv.org/abs/2612.08388)) [V].
- **Small expert blocks can silently break Newton-Schulz in bf16.** Rounding can exceed the iteration's margin on small blocks. Unguarded runs failed in 6 of 8 pre-registered runs; whole-matrix Muon fixes attention heads "but not experts, which stay small"; a fp16 iteration or a slightly wider margin removed the failures [V, 2612.08388]. **Our harness's `newton_schulz` casts to bf16** (`harness/train2.py` line 162) [local]. At Mac scale the experts are tiny (384×768), so run NS in fp32 for experts. This raises precision; it is not a low-precision method.
- **Router on Muon or AdamW: recipes disagree, and it matters a little.**
  - On AdamW: Qwen3.8-Next ("Muon exacerbates early-training fluctuations and destabilizes the router… no significant performance gains" later) [V]; Repr-MoE; MiMo; Sengupta [V].
  - Not excluded from Muon: GLM-4.5 (Muon for everything except embedding, bias and RMSNorm) [V]; DeepSeek-V4 and Kimi K3 (per Hernanz's Table 1) [V].
  - Hernanz, at 55M/108M: Muon on the backbone doubles the bias span of the **first** MoE layer (router inputs share a direction, cosine about 0.4 vs 0.07). Moving only the router to AdamW "slightly raised the loss at every seed", so "favor keeping the router on Muon at this scale" [V].
- **Load balance interacts with the optimizer, in both directions:**
  - Muon keeps usage more even across layers without a balancer ([Wang, Hayou, Nalisnick, HiLD @ ICML 2026](https://icml.cc/virtual/2026/72451) [S]; confirmed on average by Hernanz [V]).
  - It worsens the first MoE layer (Hernanz [V]).
  - Laguna: Muon without Moonlight LR scaling and with standard WD made experts collapse from ~450B tokens [V via Hernanz, [2605.27605](https://arxiv.org/abs/2605.27605)].
  - EnergyCal ([2610.37062](https://arxiv.org/abs/2610.37062)) and Spectral Control for LatentMoE ([2612.01316](https://arxiv.org/abs/2612.01316)) target Muon loss spikes driven by expert updates [V abstracts].
- **A plausible mechanism for a positive interaction:** under Muon the update size of an expert no longer tracks its load. Hernanz: update–load correlation 0.38 → 0.02 [V]. ExpertMuon-Compass's premise is that Muon gives same-shaped experts similar-sized steps whatever their alignment [V].
- **Counter-mechanism:** each expert sees an effective batch of B·k/N (Khona [V]), and Muon's edge over AdamW is known to grow with batch size. That predicts a smaller Muon gain on the experts.
- The study should therefore include the **experts-only-Muon vs backbone-only-Muon** partition (Hernanz's partitions make this easy).

## 4. Risks

1. **The Mac size range is below the regime where the decay is established.**
   - Wen et al.'s 1.4x→1.1x decay runs from 130M to 1.2B [V]. The Mac can do ~2–10M active (maybe 25M; Section 5).
   - At 2–15M, Xin found the tuned Muon-family advantage *growing* with size [V], so the dense baseline trend may not even point downward there.
   - The Mac can measure whether the interaction exists and its sign; it **cannot answer the scaling question as posed**. That needs ≥3 sizes in 50M–1B on a rented GPU.
2. **The effect size is small, but likely detectable at one size with paired seeds.**
   - Sengupta's interaction makes Muon about 0.018 nats better in MoE than in dense, with per-run σ ≈ 0.0036 [V]. Hernanz's paired Muon−AdamW spread across 3 seeds is ±0.012 [V].
   - With 3 seeds per cell and σ ≈ 0.005, the SE of a 2×2 interaction (difference of differences) is ≈ 2σ/√3 ≈ 0.006, so a 0.018 effect is about 3 SE.
   - A *change of the interaction with size* needs about 2x the precision, or more sizes.
   - Seed noise for our own harness is being measured right now (`runs/007`, 3 seeds of base-50M).
3. **Tuning gaps can create or erase the effect.**
   - Sengupta did not tune per architecture [V]. Xin showed ~90% of a Muon-variant gain was a tuning gap [V]. MoE and dense may prefer different AdamW LRs.
   - Per-cell LR (and ideally LR·WD) tuning is mandatory, and the claim has to survive it.
4. **Abnar et al.** ([2501.12370](https://arxiv.org/abs/2501.12370)): "For smaller models (up to about 500M parameters), the optimal sparsity remains at 0 (i.e., dense) for most compute budgets" [V]. That result is at **fixed total parameters**.
   - This design fixes **active** parameters, so the MoE has 3–6x the total parameters. Small MoEs still beat dense there (Sengupta E = −0.098 nats at 51.5M active [V]; Ling: EL > 1 and growing with compute [V]).
   - The confound is that the "MoE" effect partly reflects more total capacity (Sengupta says so [V]). A Muon×MoE interaction could be a Muon × total-parameters interaction.
   - **Mitigation:** add an arm with a dense model of matched total params at the smallest size. It costs about 6x the FLOPs of the active-matched model, so only at size A.
5. **MoE leverage at Mac compute is small.** Ling's EL "scales with the training compute budget, also following a power law" [V]. At ~1e16 FLOPs the MoE advantage, and with it any Muon amplification, is near its minimum.
6. **Implementation confounds.** There are four:
   - Token dropping with fixed-capacity kernels.
   - The bias-balancing rate.
   - Router optimizer choice (Section 3).
   - bf16 Newton-Schulz on tiny experts (Section 3).

   Each one can produce a fake "interaction". Fix them identically across arms and log per-layer max-violation (MaxVio) and the drop rate.
7. **Wall-clock vs tokens.** The question is about compute ratio (tokens/FLOPs at matched loss); wall clock is a separate measurement. On MPS there is no grouped-GEMM MoE kernel. Also, Muon's Newton-Schulz cost scales with **total** params, so an E=16 MoE pays ~6x dense NS cost. At 4,096 tok/step that exceeds the training FLOPs for size B (~540 vs ~365 GFLOP/step, my estimate), so use 16k-token steps.
8. **Already-shipped practice.** Every frontier MoE now uses Muon (§2 row 16). A positive result is "nice to know"; a negative result (MoE does not slow the decay) is arguably more informative. The goal (2x+ gains) is not served by either outcome on its own. This study characterizes an interaction; it does not produce a new speedup.

## 5. Mac pilot design

**Fixed recipe (all cells):**
- **Harness:** `harness/train2.py` (RoPE, RMSNorm, QK-norm, ReLU²), 8k BPE FineWeb-Edu (`/Volumes/KINGSTON/caches/finewebedu-bpe8k`), seq 256.
- **Batch:** **16,384 tokens/step** (64×256, or 16×256 with 4x accumulation), to amortize Newton-Schulz on the MoE.
- **Schedule:** WSD with 20% linear decay to zero.
- **AdamW:** β=(0.9, 0.95), WD 0.1.
- **Muon:**
  - Applies to attention plus all FFN/expert matrices, **per expert**, NS in **fp32**, Nesterov 0.95, 5 steps.
  - Moonlight RMS-matched scaling 0.2·√max(m,n), so LR and WD are shared per cell.
  - Embeddings, head, norms and router on AdamW in both arms (the router does not exist in dense, so it stays out of the optimizer contrast). Add a router-on-Muon ablation once.
- **MoE (active-matched):**
  - Every FFN except block 0 becomes **E=16 experts, top-2, expert width 2d**, so the active FFN width equals the dense 4d. No shared expert.
  - Softmax gate with top-k renormalization; DeepSeek aux-free bias balancing (u=1e-3) plus seq-wise aux 1e-4 (as Sengupta and Hernanz).
  - Fixed-capacity bmm (capacity factor 1.5) for static shapes on MPS; log the drop rate.
  - **Cheaper fallback:** E=8.

**Sizes (non-embedding active params; 8k-vocab head extra):**

| Size | Shape | Dense active | MoE total (E=16) | Tokens @ 20 TPP | Dense AdamW run | MoE AdamW run |
|---|---|---|---|---|---|---|
| A0 | d=192, L=4 | 1.8M | 10M | 35M | 0.16 h | 0.27 h |
| A | d=256, L=4 | 3.1M | 18M | 63M | 0.29 h | 0.49 h |
| **B** | d=384, L=6 | **10.6M** | 60M | 212M | **1.75 h** | 2.9 h |
| C | d=512, L=8 | 25.2M | 143M | 503M | 8.7 h | 14.6 h |

**Throughput assumptions:**
- Dense B at **33.7k tok/s**, measured: `runs/007/base-50M@s0`, 49.97M tokens in 1,482 s [local].
- Other dense sizes are scaled by FLOPs/token and capped at 60k tok/s.
- MoE runs at **0.6x** the throughput of the active-matched dense model. This is an assumption, so benchmark it for 10 minutes first.
- Muon adds about 8% on dense and 35% on MoE at 16k tok/step (estimated NS FLOPs).

**Stage 0: go/no-go at size B, about 21 h.**
- Grid: 4 cells × 3 seeds at 10 TPP (106M tokens). Same data order and seeds across cells.
- LR sweep: 4 LRs (×2 spacing) per cell at 25M tokens, 1 seed.
- Hours: main runs ≈ 3·(0.87 + 0.94 + 1.46 + 1.97) ≈ 15.7 h; sweeps ≈ 5 h.
- AdamW seed 0 of each arch gets extra WSD cooldown branches at 25% and 50% of the horizon (+0.15 unit). These give a local loss-vs-tokens curve, so the equal-token loss gaps can be converted to AdamW-equivalent token ratios.
- Report Δ_dense = L_Muon − L_AdamW, Δ_MoE likewise, and the interaction I = Δ_MoE − Δ_dense with a paired-seed CI. Also per-layer MaxVio.
- **Go** if |I| > 2 SE, or if the token-ratio difference exceeds 0.1x.

**Stage 1: scaling on the Mac, sizes A0, A, B at 20 TPP, about 74 h (3 days continuous).**
Per (arch, size):
- AdamW: 3 seeds, stable phase to 1.6x the horizon with cooldown branches at 0.4/0.8/1.2/1.6. This gives an AdamW L(D) curve that brackets Muon's endpoint without extrapolation; 2.08 units.
- Muon: 3 seeds with branches at 0.5 and 1.0 (1.1 units).
- LR sweep: 4 LRs × 2 optimizers at 0.25 units.
- Totals: ≈ 11.9 units (dense) and 13.1 (MoE, including the Muon overhead).
- Hours: A0 ≈ 5 h, A ≈ 10 h, B ≈ 59 h.
- Deliverable: S_arch(N) = AdamW-equivalent tokens / Muon tokens, and the slope d log(S_MoE/S_dense) / d log N over a 6x range. This range is too narrow to settle the question (Risk 1).
- Add at size A: a total-param-matched dense arm (Risk 4), and the experts-only vs backbone-only Muon partitions (+4 runs, ~2 h).

**Stage 2: the real test, on a rented GPU.** Run C (25M), 50M, 100M and ideally 300M with the same protocol. On the Mac, C alone would cost about 300 h; at 100M active a single 2B-token run would take more than 100 h.

**Total Mac cost to a go/no-go: about 1 day. Full Mac stage: about 4 days.**

## 6. Reference implementations (PyTorch)

| What | Where | Notes |
|---|---|---|
| **MoE + Muon, per-group optimizer partitions, bias balancing, MaxVio/span metrics** | [marcoshernanz/muon-moe-routing](https://github.com/marcoshernanz/muon-moe-routing) (package `tfg`, 213 tests, `code/RUNBOOK.md`; runs on HF `marcoshernanz/tfg-runs`) [V] | Closest to this study's needs. DeepSeek-style MoE, Moonlight-scaled Muon, per-expert matrices, router on either optimizer. Written for CUDA (RTX 5090); port to MPS |
| Tiny MoE ladder with Muon (1.9M–15M active) on one T4 | [ethxin0011/weight_decay_ladder](https://github.com/ethxin0011/weight_decay_ladder) [V] | Same size range as the Mac; joint LR·WD tuning protocol (MAI-Base-2 style) |
| Muon reference | [KellerJordan/Muon](https://github.com/KellerJordan/Muon) [V]; [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) [V] | 2-D only |
| `torch.optim.Muon` | PyTorch 2.16 in `.venv` [local] | Signature has `adjust_lr_fn`, Nesterov, `ns_steps`. **Rejects 3-D params** ("Muon only supports 2D parameters") [local], so stacked `(E, d, f)` expert tensors need a batched NS (`torch.bmm` over E, fp32), or store experts as separate `nn.Linear` |
| Moonlight RMS-matched Muon | [MoonshotAI/Moonlight](https://github.com/MoonshotAI/Moonlight) [V exists]; scaling 0.2·√max(A,B), Eq. 4 of the paper [V] | Lets one LR/WD serve both optimizer groups |
| Per-expert orthogonalization fix | [InternLM/xtuner PR #1582](https://github.com/InternLM/xtuner/pull/1582) [V exists] | Joint → per-expert |
| Distributed Muon/Dion | [microsoft/dion](https://github.com/microsoft/dion) [V exists] | Not needed on one Mac |
| OLMoE (AdamW MoE reference, configs) | [allenai/OLMoE](https://github.com/allenai/OLMoE) [V exists] | AdamW-only baseline recipe |
| Harness | `harness/train2.py` already has `Muon` and `newton_schulz` [local] | Needs: an MoE FFN module, a per-expert batched NS in fp32, a router param group, MaxVio logging, and WSD cooldown branching |

## 7. Bottom line

- The interaction question is live, and the two direct measurements so far (LM at 51.5M, aliased and untuned; images at ~150M) both say **MoE amplifies Muon**. Neither measured scale.
- The unclaimed piece is the **size trend under per-cell tuning**. That is a GPU-scale question: the Mac can deliver a clean, tuned, non-aliased single-size 2×2 in about a day, which would by itself improve on Sengupta.
- It does not by itself advance the 2x+ goal (`efficient-training-goal`). Its value is diagnostic: whether Muon's shrinking gain is a dense-specific effect.
