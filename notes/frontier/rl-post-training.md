# RL post-training at frontier scale: which efficiency levers survive scale?

Date: 2026-12-23. Builds on (does not repeat) `reports/Efficient post-training research directions.md` and `research_notes/Efficient post-training research directions/rl_post_training.md`. Low-precision methods (FP8/FP4 rollouts, FP16-vs-BF16 fixes, etc.) are excluded on purpose.

Tags: **[V]** = I opened the primary page (abstract, HTML full text or official post) this session and the number is there. **[R]** = from a search snippet, a secondary write-up or recall; check before citing. "[V prior]" = verified in the earlier report.

The test used throughout: a lever matters for the frontier only if its gain **grows or holds** as the model gets bigger.

---

## 1. How much frontier compute RL now takes

| Source | Claim | Tag |
|---|---|---|
| xAI, Grok 4 (Jul 2025) | RL "at pretraining scale" on the 200k-GPU Colossus, using "over an order of magnitude more compute than had been used previously", plus a 6x compute-efficiency gain from infrastructure and algorithm work ([xAI](https://spacexsi.com/news/grok-4), redirected from x.ai/news/grok-4) | [V] |
| Reuters / The Information | Grok 4 RL compute was 10x Grok 3's and about equal to its pretraining compute ([Investing.com](https://ng.investing.com/news/stock-market-news/grok-4-is-here-and-analyst-says-dont-bet-against-elon-2001377); [The Information](https://feature.theinformation.com/newsletters/ai-agenda/xai-spent-reinforcement-learning)) | [R] |
| OpenAI, o3 (Apr 2025) | "an additional order of magnitude" in RL training compute over o1 ([OpenAI](https://openai.com/index/introducing-o3-and-o4-mini/)). Epoch reads this as about 10x reasoning-training compute ([Epoch](https://epoch.ai/gradient-updates/how-far-can-reasoning-models-scale)) | OpenAI [R], Epoch reading [V] |
| OpenAI (Dan Roberts, May 2025) | Expects RL compute to "significantly exceed" past pretraining spend ([summary](https://charlottexia.substack.com/p/scaling-rl-2025-roundup-and-2026)) | [R] |
| DeepSeek-R1 (Jan 2025) | About 0.14M H800 GPU-hours of RL against 2.66M for pretraining, roughly 5% ([rlhfbook RL systems 2026](https://rlhfbook.com/teach/rl-systems-2026/)). Epoch's earlier estimate was about 6e23 FLOP, roughly 20% of pretraining ([Epoch](https://epoch.ai/gradient-updates/how-far-can-reasoning-models-scale)). A reanalysis puts R1-Zero at about 2e22 FLOP ([LessWrong](https://www.lesswrong.com/posts/CWzx4dbgdc4AbT664/deepseek-r1-zero-s-rl-training-used-30-less-compute-than-2)) | table [V]; reanalysis [R] |
| DeepSeek-V3.2 (Dec 2025) | "allocates a post-training computational budget exceeding 10% of the pre-training cost", with "consistent performance improvements correlating with extended RL training budget" ([arXiv 2512.02556 HTML](https://arxiv.org/html/2512.02556v1)) | [V] |
| Kimi K2 / K2 Thinking / K2.5 | Large joint agentic RL stage, but no compute figure disclosed ([K2](https://arxiv.org/abs/2507.20534); [K2.5](https://arxiv.org/html/2602.02276)) | gap |
| Reflection Beam, 501B MoE (Oct–Nov 2026) | RL on 10.5K GB300 for about 4 weeks (about 7.1M GPU-hours) against pretraining on 6,144 GPUs for under 4 weeks (under 4.1M), so RL is more than 1.7x pretraining in GPU-hours ([rlhfbook table](https://rlhfbook.com/teach/rl-systems-2026/); [FourWeekMBA](https://fourweekmba.com/ai-reflection-ceo-beams-rl-used-more-gpus-than-pretraining/); [arXiv 2611.26358](https://arxiv.org/pdf/2611.26358)) | table [V]; underlying [R] |
| MiMo-V2.6 (Oct 2026) | Async RL at 1,568 samples and 2.7–3.7B tokens per step, contexts up to 1M ([arXiv 2610.11959](https://arxiv.org/abs/2610.11959)) | [V] |
| SemiAnalysis (lab-wide, OpenAI + Anthropic) | Pretraining's share fell from 67% (1Q24) to 7% (4Q26, estimated), while post-training/RL rose from 5% to 55%. Methodology is not public and the figure covers lab-wide compute, not per-model compute ([rlhfbook](https://rlhfbook.com/teach/rl-systems-2026/); [OfficeChai](https://officechai.com/ai/while-share-of-inference-has-held-steady-over-the-last-2-years-pre-training-compute-has-moved-to-post-training-semi-analysis/)) | [V] that it is reported; data [R] |
| Epoch | Reasoning-training compute grew about 10x every 3–5 months against about 4–5x per year overall, with convergence to the frontier projected "by 2026" ([Epoch](https://epoch.ai/gradient-updates/how-far-can-reasoning-models-scale)). Epoch assumes 5–20% MFU for RL ([Epoch R&D](https://epoch.ai/gradient-updates/r-and-d-vs-training-compute)). A "42% of frontier training compute in Q1 2026" figure attributed to Epoch could not be traced to Epoch ([Startup Fortune](https://startupfortune.com/ai-labs-are-now-spending-more-compute-teaching-models-to-think-than-to-learn/)) | growth [V]; MFU [R]; 42% unverified |

**Reading.** By late 2026 RL post-training is plausibly **comparable to or larger than pretraining in GPU-hours** at the frontier: Grok 4 is said to match it, Beam exceeded it by more than 1.7x, and the lab-wide chart has RL above 50%. Open-model disclosures run from 5% to over 10%. Two caveats matter:
- **GPU-hours overstate the FLOP share.** RL runs at low MFU because it is inference-bound ([rlhfbook](https://rlhfbook.com/teach/rl-systems-2026/) [V]). For RL, wall-clock and GPU-hours are the right efficiency currency, not FLOPs.
- **RL's returns are poor.** Toby Ord reads OpenAI's charts as needing about **10,000x RL compute for the gain of 100x inference compute**. The o1 chart shows 100x RL taking AIME from about 33% to 66% ([Ord](https://www.tobyord.com/writing/how-well-does-rl-scale) [V]). Poor returns on a large and growing compute bucket are exactly what makes a multiplicative efficiency gain valuable.

---

## 2. RL scaling laws: exponent versus asymptote, and what model size does

**ScaleRL** ([arXiv 2510.13786 HTML](https://arxiv.org/html/2510.13786), ICLR 2026) [V]:
- It fits a sigmoid of pass rate against compute, with A (ceiling), B (efficiency) and C_mid.
- Loss aggregation, normalization, curriculum and the off-policy algorithm "primarily modulate compute efficiency without materially shifting the asymptote."
- What moves A: loss type, larger batch, and longer generation. Going from 14k to 32k tokens lowers B but raises A.
- **Model size moves A most.** The 17Bx16 Llama-4 Scout MoE "exhibits much higher asymptotic RL performance than the 8B dense model, outperforming the 8B's performance using only 1/6 of its RL training compute."
- **Gap:** every lever ablation was run at 8B only. The Scout run tested the *whole recipe* for predictability, not each lever's effect on B at a larger size. No paper I found fits a lever's effect on B as a function of model size.

**2026 follow-ups**
- **Tan et al.** (Qwen2.5 0.5B–72B, ACL 2026): "Larger models consistently exhibit superior learning efficiency on both compute and data metrics", with a "latent saturation trend" in the efficiency term k(N). With limited data, reusing it works, because performance depends mainly on total optimization steps ([arXiv 2509.25300](https://arxiv.org/abs/2509.25300)) [V].
- **Cai, Roberts, Malladi, "How to Fit End-to-End Scaling Laws"** (16 Dec 2026, Delphi/Marin models, 3e18–3e20 FLOP fits, held-out test at 1e21) ([blog](https://sadhikamalladi.github.io/blog/2026/12/16/end-to-end-scaling/)) [V]:
  - The optimal RL share is **about 15–23% of total compute**; 1% of D "is strongly under-allocated to RL."
  - Post-RL, the compute-optimal model is **about 3x smaller** than the pretraining optimum (about 1.1B versus 3.4B at 1e21). Models of 1–1.6B beat the 3.4B by 6–8 points of pass@1.
  - Moving compute from pretraining to RL reaches the same accuracy with "roughly a third less total compute."
  - **Search** (sampling until enough mixed-reward groups are found) takes **about 90% of RL compute in the smallest models and drops below half at large scale**. Learning FLOPs scale linearly with pretraining compute.
- **Hawkins & Blankevoort**, "End-to-End Scaling Ladders" (22 Dec 2026, 470M–8B): "SFT+GRPO acts as a **1.84x compute multiplier** over SFT alone", reported as roughly constant across sizes ([arXiv 2612.36051](https://arxiv.org/abs/2612.36051)) [V abstract]. A snippet says 8 rollouts per prompt gave the most consistent gain across 470M–4B [R].
- **IsoCompute Playbook** (ICML 2026): the compute-optimal number of rollouts per problem rises with budget, then saturates. Problems per batch mainly affects stability ([arXiv 2603.12151](https://arxiv.org/abs/2603.12151)) [V]. The saturation point is model-dependent: about n=512 (easy) and 128 (hard) on Qwen2.5-7B-Instruct, but about 16–64 on Qwen3-4B and Llama-3.1-8B, confounded by overfitting ([project page](https://compute-optimal-rl-llm-scaling.github.io/)) [V].
- **Shen et al.** (chess, 5M–1B parameters): post-RL performance is predicted by pretraining loss, and the RL slope rises roughly linearly with pretraining tokens ([arXiv 2607.16097](https://arxiv.org/abs/2607.16097)) [V].
- **RACE** (Wilhelm & Kao): the best split among model size, search, learning and feedback changes with model size and reward type ([arXiv 2607.13389](https://arxiv.org/abs/2607.13389)) [V, qualitative only].
- **oxRL** (0.5B–7B): a "complete ranking inversion driven by model scale". Online SGRPO is best at 1.5B, while SimPO is worst at small scale and best at 7B ([arXiv 2603.19335](https://arxiv.org/abs/2603.19335)) [V]. Algorithm rankings measured at small scale therefore **cannot** be assumed to hold at larger scale.

**Takeaway.** Model scale is the biggest lever on A and also improves B, with saturating returns. Recipe levers change B. Whether a lever's B-gain grows with N is essentially unmeasured, and that is the frontier-relevant question.

---

## 3. The efficiency levers and their scale trends

| Lever | Best measured gain | Scale evidence | Verdict for the frontier |
|---|---|---|---|
| **On-policy distillation (OPD)** | About 10x fewer GPU-hours than RL for a Qwen3-8B-class student (1,800 vs 17,920 GPU-h; 74.4 vs 67.6 AIME'24) ([TM](https://thinkingmachines.ai/blog/on-policy-distillation/)) [V prior] | Gains from a bigger teacher saturate at about the student's own size, and at a matched teacher score smaller teachers transfer better ([arXiv 2609.32722](https://arxiv.org/abs/2609.32722)) [V]. Frontier use is **consolidating RL-trained domain experts**: DeepSeek-V4, MiMo-V2-Flash (MOPD), Nemotron 3 Ultra (more than 10 teachers), and GLM-5 for cross-stage recovery ([HF blog, Jul 2026](https://huggingface.co/blog/sergiopaniego/distillation-2026)) [V]. SemiAnalysis: "distillation is better than RL for small models" ([SemiAnalysis](https://newsletter.semianalysis.com/i/174558642/distillation-is-better-than-rl-for-small-models)) [R] | **Does not scale as a substitute for RL.** The frontier model has no stronger teacher, so the 10x is a small-model result. It survives at the frontier as expert merging (cheaper than joint multi-domain RL) and as self-distillation |
| **Prompt/rollout selection** (zero-variance, difficulty, pre-rollout prediction, PODS) | GRESO: up to 2.4x rollout and 2.0x total wall-clock speedup at 1.5B–7B ([arXiv 2506.02177](https://arxiv.org/abs/2506.02177)) [V]. PODS 1.7x; difficulty filtering under half the steps [V prior]. HIVE (pre-rollout plus online verification) gives no number in its abstract ([arXiv 2603.25184](https://arxiv.org/abs/2603.25184)) [V]. In agentic tool RL only about 20% of prompts were effective ([arXiv 2606.00135](https://arxiv.org/pdf/2606.00135)) [R] | LEEPS (pre-rollout, representation neighbours): +2.6% at 1.5B and +3.7% at 7B ([arXiv 2607.28077](https://arxiv.org/abs/2607.28077)) [V]. FADE: +2.1 to +2.8 points at both 3B and 7B ([arXiv 2611.03625](https://arxiv.org/html/2611.03625)) [R]. **Against:** search share falls from about 90% to under 50% with scale on a fixed task distribution ([Malladi blog](https://sadhikamalladi.github.io/blog/2026/12/16/end-to-end-scaling/)) [V], so the waste that filtering removes shrinks. Olmo 3 reused 7B filtering for its 32B model ([Wolfe](https://cameronrwolfe.substack.com/p/olmo-3)) [R] | **Unknown, and it hinges on the data regime.** On a fixed pool, gains plausibly shrink with N. Frontier labs keep the pool at the model's difficulty edge, and the right test is difficulty-matched. **Not measured → Q1** |
| **Dense credit via self-distillation** (SDPO and successors) | SDPO on Qwen3-8B, LCBv6: 48.8% vs 41.2%, and reaches GRPO's final accuracy with **4x fewer generations**. Science and tool use: 70.2 vs 66.6 ([arXiv 2601.20802 HTML](https://arxiv.org/html/2601.20802v2)) [V] | "**SDPO's gains grow with model scale**". It beats GRPO clearly on larger Qwen3 and only slightly on 0.6B, with the paper's reading that self-teaching emerges with in-context ability [V]. **Contested:** an independent 1.7B–14B + OLMo-3-7B study finds gains "do not consistently carry over to unseen problems" ([arXiv 2610.18613](https://arxiv.org/abs/2610.18613)) [V]. A snippet says GRPO is ahead at 14B after 200 steps (54.1 vs 51.9), meaning the SDPO lead was measured at step 80 before convergence [R]. ROSD: wins at 8B, loses at 4B/3B [R] | **The only lever with a claimed positive scale trend**, and the claim is disputed exactly on the efficiency-versus-ceiling (B vs A) question → **Q2** |
| **Process rewards / PRMs** | Mixed. PRMs alone can collapse; hybrids help at 1.5B ([arXiv 2601.07182](https://arxiv.org/html/2601.07182v3)) [R]. PRM inference takes a visible share of compute ([arXiv 2607.13389](https://arxiv.org/abs/2607.13389)) [V] | No scale study found | Low priority. Self-distillation is the cheaper route to dense credit |
| **Rollout reuse / off-policy correction** | M2PO stays stable with data stale by **at least 256 updates** and "matches on-policy performance" across **1.7B–32B** ([arXiv 2510.01161](https://arxiv.org/abs/2510.01161), ICLR 2026) [V]. In ScaleRL, PipelineRL k=8 improves B, not A [V prior] | Holds up to 32B in one paper, with no explicit trend | **Holds.** It is what makes async systems possible, and it is a decent fit for small-scale study (how staleness tolerance scales with N) but less novel |
| **Async / disaggregated systems** | Laminar: up to **5.48x** throughput on 1,024 GPUs ([arXiv 2510.12633](https://arxiv.org/abs/2510.12633)) [V]. RollArt (OSDI'26): 1.31–2.05x on more than 3,000 GPUs ([PDF](https://www.usenix.org/system/files/osdi26-gao.pdf)) [R]. Agentic RL adds heavy-tailed env.reset/step latency and API rate limits ([RollArt](https://arxiv.org/pdf/2512.22560); [DR Tulu 2](https://arxiv.org/pdf/2612.02821)) [R] | Gains **grow** with context length, cluster size and agentic latency, all of which grow at the frontier. Beam and MiMo-V2.6 run fully async at scale [R/V] | **Grows with scale, but it is an engineering problem that needs a cluster.** Not a fit for a small independent study |
| **Model size itself** | 17Bx16 MoE beats 8B at 1/6 of the RL compute (ScaleRL) [V]. Larger models have better compute and data efficiency, saturating (Tan et al.) [V] | — | It is the biggest multiplier, which is why any lever's gain has to be judged *relative to* scale |

---

## 4. Does "RL barely changes the model" hold for large models, and what follows for compute?

**It holds, and it gets stronger with size.**
- **TinyLoRA** (Morris et al., FAIR, Feb 2026) trains Qwen2.5-8B to 91% GSM8K with **13 parameters** (26 bytes) and recovers 90% of gains on AIME/AMC/MATH500 with about 1000x fewer parameters. Its Figure 3 shows "Larger models require smaller updates to reach e.g. 95% of peak performance" across the Qwen2.5-Instruct family. SFT needs 100–1000x larger updates for the same result ([arXiv 2602.04118 HTML](https://arxiv.org/html/2602.04118v1)) [V].
- **Mukherjee et al.**: "within the same model family, larger models tend to show higher sparsity." Tulu-3 DPO leaves 81.4% of parameters unchanged at 8B and **95.2% at 70B**. DeepSeek-V3→R1-Zero (671B, more than 8K steps) leaves **86.0%** unchanged ([arXiv 2505.11711 HTML](https://arxiv.org/html/2505.11711v2)) [V]. Caveat: Zhu et al. show much of the apparent sparsity is bf16 sub-ULP updates not showing up in stored weights, and it largely disappears at a higher learning rate ([arXiv 2511.08567 HTML](https://arxiv.org/html/2511.08567v1)) [V]. Smaller learning rates at larger N could inflate the trend. This is a measurement caveat, not a precision lever.
- **Rank-1 dominance**: AlphaRL says the top singular subspace of ΔW recovers more than 99% of gains and evolves linearly, and extrapolating it gives up to a **2.5x** speedup ([arXiv 2510.00553](https://arxiv.org/abs/2510.00553)) [V]. **RELEX** extrapolates from the first 50 steps out to 1000 and matches full RLVR with **as few as 15% of the steps**, on Qwen 1.5B–8B, with no scale trend reported ([arXiv 2605.21468](https://arxiv.org/abs/2605.21468)) [V].
- **Frontier practice**: Mind Lab reports LoRA RL on the 1T-parameter Kimi K2 on 64 H800s, about 10% of the GPUs full-parameter RL would need, with results close to full training. This is self-reported ([Mind Lab summary](https://www.besthub.dev/articles/how-mind-lab-trained-a-trillion-parameter-agentic-memory-with-only-10-gpu-power-816af98ab89b); [arXiv 2606.02437](https://arxiv.org/pdf/2606.02437)) [R].
- **Dissent**: Rank-1 and VeRA "severely bottleneck" reasoning on DeepSeek-R1-Distill models ([arXiv 2512.23165](https://arxiv.org/abs/2512.23165)) [V abstract]. A rank × batch stability cliff appears on Qwen3-8B, between r=64 and r=128 at batch 64 ([arXiv 2611.27148](https://arxiv.org/pdf/2611.27148)) [R].

**What it implies for compute.**
- LoRA, sparse and tiny updates save **memory, optimizer state, weight sync and GPU count**, which is a real 10x at trillion scale. They do **not** save rollout FLOPs, and the backward pass still runs through every activation.
- The frontier-relevant implication is different. If the useful update is nearly rank-1 and moves linearly, most *steps*, and with them most rollouts, are spent confirming a direction that could be estimated early.
- If the update gets *smaller* with N, the early-estimation horizon may get *shorter* with N. That is a candidate lever whose gain grows with scale, and it has a ceiling well above 2x (RELEX: 15% of steps, about 6.7x). → **Q3**

---

## 5. The 2–3 most promising unclaimed questions

All three are "lever × scale" questions. Each has a clear small-scale experiment whose output is a **slope** (how the gain changes with N), which is what a frontier lab would want to extrapolate. Common protocol, carried over from the earlier report:
- At least two families (Qwen3 0.6/1.7/4/8B plus Qwen2.5-Instruct 0.5/1.5/3/7B, or OLMo/Llama for the non-Qwen check).
- Procedurally generated, contamination-free tasks (Reasoning-Gym style, with tunable difficulty) plus one held-out benchmark.
- At least 3 seeds per cell; compute measured as GPU-hours with generation split out, and generated tokens.
- ScaleRL-style A/B/C_mid fits; report the **compute multiplier at a fixed target**, M(N) = C_base/C_lever, and its log-log slope.

### Q1. Does the gain from rollout selection grow, hold or shrink with model size, at matched difficulty?

- **Why it matters.** Selection is the cheapest lever to deploy (GRESO: 2x end to end). But the Malladi result (search falls from about 90% to under 50% of RL compute as models grow, on fixed data) predicts its gain *shrinks* with scale. Frontier labs, though, keep refreshing pools to stay at the difficulty edge. Which regime holds decides whether the field's most-published efficiency lever is frontier-relevant.
- **Design.**
  - Sizes: 4 per family. Two pool conditions: (a) a **fixed pool** shared by all sizes; (b) a **difficulty-matched pool**, regenerated per size so the initial pass-rate histogram matches.
  - Arms: plain GRPO without dynamic sampling; zero-variance filtering (resample); GRESO-style history-based pre-rollout skipping; PODS (generate 2G, train on G).
  - Short generations (1–2K tokens) so 8B fits on 1–2 rented A100/H100s.
  - Log per-prompt pass rates and **the zero-variance fraction against N**. That curve is itself a missing data point.
  - Output: M(N) for each arm under each pool condition.
  - Mac role: build the predictor and pools, and run the 0.5–0.6B rung with MLX GRPO; the fits can be done offline.
- **Novelty: medium-high.** Selection methods are crowded: GRESO, HIVE, LEEPS, FADE, PODS. But none fits the gain against N under a difficulty control. LEEPS's 1.5B→7B (+2.6%→+3.7%) and FADE's 3B/7B are two-point anecdotes. Malladi's search-share trend is a *base-RL* measurement, not a lever comparison.
- **Expected effect and risk.** My prior is that M is about 1.5–2.5x at 0.6B. Under the fixed pool, the slope is likely negative (M falls toward about 1.2x by 8B). Under the matched pool it is likely about flat. A flat matched-pool slope is the publishable "holds with scale" result. A negative one is still useful: it would tell labs the gain is a data-curation artifact. Risks: 0.6–8B is only 13x in N, so slope error bars will be wide; difficulty matching is imperfect; and GPU cost is about $300–800 for 2 families × 4 sizes × 4 arms × 3 seeds × 2 pools at short generation lengths. Cut to 1 family plus a 2-size check on the second to save money.

### Q2. Does self-distillation from successful rollouts improve efficiency (B) more with scale, even if it does not raise the ceiling (A)?

- **Why it matters.** SDPO is the only lever with a *published positive scale trend* (gains grow from 0.6B to 8B, 4x fewer generations at 8B). The 2610.18613 rebuttal and the 14B snippet say the gain disappears at convergence. Those two claims are compatible if SDPO raises **B, not A**: faster to a target, with the same ceiling. For the frontier, a B-multiplier that grows with N is worth a lot even with no change in A. Nobody has framed or fitted it this way.
- **Design.**
  - Qwen3 1.7/4/8B (plus 14B if one H100-80GB allows), and OLMo-3-7B or a Qwen2.5 ladder as the second family.
  - Arms: tuned GRPO against SDPO (successful rollout as feedback), with the self-teacher's re-prefill **charged as compute**. It is a second forward pass over the response, roughly +30–50% of learning FLOPs but small next to generation.
  - Run each to saturation (well past step 80), fit A and B separately, and evaluate on held-out procedural problems so the overfitting critique is addressed.
  - Add a cheap predictor: at initialization, measure the self-teacher's "retrospection gain", the log-prob uplift on correct tokens of failed attempts when a successful sibling is shown. Test whether it predicts M(N). If it does, labs could forecast the benefit at their scale from one forward pass.
- **Novelty: medium.** Many SDPO variants exist (SelfSCRIBE, APSD, TESD, RESD, ROSD, SKALD) and a rebuttal exists. The **A-versus-B decomposition across scale**, with honest teacher cost accounting and a convergence-length horizon, was not found. Scoop risk is real; the space is moving monthly.
- **Expected effect and risk.** If SDPO's paper is right on B: M of about 1.3x at 1.7B rising to about 3–4x at 8B, with ΔA close to 0. If the rebuttal is right: M close to 1 at every size after held-out evaluation. Either answer settles a live dispute. Risks: code and science tasks need execution sandboxes; the effect may depend on task family; compute is about $400–1,000 for 2 families × 3–4 sizes × 2 arms × 3 seeds, because runs must reach saturation.

### Q3. Does the early-extrapolation horizon of RL updates shrink with model size? (A candidate lever whose gain grows with scale)

- **Why it matters.** Three findings point the same way: RL updates shrink with N (TinyLoRA Fig. 3; Tulu 8B vs 70B sparsity), they are nearly rank-1, and they move linearly (AlphaRL, RELEX). If the fraction of steps k\*/K needed before rank-1 extrapolation matches full RL **decreases with N**, step savings, and so rollout savings, grow with scale. RELEX already reports about 6.7x (15% of steps) at 8B. This is the only candidate here with a plausible ceiling above 2x that *improves* toward the frontier.
- **Design.**
  - Qwen2.5-Instruct 0.5/1.5/3/7B (the TinyLoRA ladder, so results can be cross-checked) and Qwen3-Base 0.6–8B.
  - Full-parameter GRPO (fp32 master weights, so sub-ULP updates are not lost) for K = 500–1000 steps on a math+procedural mix. Save ΔW every 10 steps; storing only per-matrix top-r SVD factors keeps this small.
  - Offline: for each k, run RELEX/AlphaRL-style rank-1 extrapolation to step K, evaluate, and find the smallest k\* that matches the full run within seed noise. Plot k\*/K against N.
  - Also log the energy fraction in the top-1/top-8 singular directions and the TinyLoRA-style minimal update size against N, to tie the mechanism to the payoff.
  - A **long-horizon check** at the smallest two sizes (K about 3000, with a difficulty-refreshed curriculum) tests whether linearity breaks in the regime frontier runs actually live in.
  - Mac role: the 0.5B rung end to end in MLX, plus all extrapolation and evaluation tooling.
- **Novelty: medium-high.** AlphaRL and RELEX introduced extrapolation, and NExt ([arXiv 2604.11446](https://arxiv.org/pdf/2604.11446)) uses LoRA deltas. None reports the horizon against model size; RELEX covers 1.5–8B Qwen with no trend stated. TinyLoRA's size trend concerns *parameter count*, not *steps*. The combination is unclaimed as far as these searches found. Needs a final check of RELEX v2, AlphaRL v3 full text and "Linear Dynamics in RLVR" ([arXiv 2601.04537](https://arxiv.org/pdf/2601.04537)) for appendix scale tables.
- **Expected effect and risk.** Optimistic: k\*/K goes from about 25% at 0.5B to about 10% at 7B, a slope implying more than 10x at 70B+. Pessimistic: k\*/K is flat at about 15–30%, which is still a useful 3–6x "holds with scale" result. Main risks:
  - (i) Linearity is a short-run artifact. Frontier RL runs are long, multi-stage and curriculum-driven, and extrapolation may break when new behaviours appear (length growth, tool use).
  - (ii) An extrapolated checkpoint skips exploration, which may hurt pass@k and coverage even when pass@1 matches. Report both.
  - (iii) Qwen-family dependence. The second family is mandatory.
  - Cost is the lowest of the three, because extrapolation is offline: about $200–500 of GPU time for the training runs, and the Mac handles the rest.

**Ranking for this user's 2x+ bar:** Q3 > Q2 > Q1. Q3 has the highest ceiling and the cleanest frontier story. Q2 has a measured positive scale trend, but the dispute may resolve to "B only, modest". Q1 is the most certain to produce a clean answer, but its likely answer is "≤2x and shrinking on fixed data".

---

## 6. What is deliberately left out, and why

- **Low-precision rollouts and training** (FP8/FP4, FP16 fixes, FP32 heads): excluded at the user's request.
- **Async systems design**: its gain grows with scale but needs clusters, and it is an engineering result.
- **OPD as an RL replacement**: the frontier has no bigger teacher. OPD's frontier role (merging RL experts) is already standard practice in DeepSeek-V4, MiMo and Nemotron 3 Ultra.
- **The SemiAnalysis and "42%" share figures**: directional only, with non-public methodology.
