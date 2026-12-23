# Novelty check: does RL weight-trajectory extrapolation save more compute as models get bigger?

Date: 2026-12-23. Candidate study: run GRPO on two model ladders (Qwen and one non-Qwen family, about 0.5B to 8B), save dense checkpoints, extrapolate offline from early checkpoints (RELEX/AlphaRL style), and measure how the fraction of RL steps needed to match the full run changes with model size. If the fraction shrinks with N, the saving grows toward the frontier.

Evidence tags:
- **[V]**: I read the paper body (arXiv HTML full text, including appendices) during this check and the claim is there. For RELEX, AlphaRL v3, "Linear Dynamics in RLVR" v3 and NExt I read the whole text, tables and appendices.
- **[S]**: from a search-result extract or a fetched summary, not checked in the paper body.
- **[R]**: recalled, or inferred by me from numbers in a paper (inferences are labeled "my reading").

Low-precision methods are out of scope. Numerical precision appears below only as a **measurement** caveat (bf16-stored checkpoints hide small updates), not as a lever.

Coverage:
- Full-text reads: RELEX, AlphaRL, Linear Dynamics, NExt.
- Targeted reads: SURGE, PrePO, Meta's code-RL extrapolation, Khalil et al. on spectral rank, Ye et al. on implicit reward overfitting.
- Spot checks: TinyLoRA, Mukherjee et al. and Zhu et al.
- Semantic Scholar citation lists for RELEX (7 citers), AlphaRL (25), Linear Dynamics (10) and NExt (3), all as of 2026-12-23.
- Web searches (standard and extended), the RELEX code repo and blog, and the RELEX Hugging Face organisation.

## 1. Verdict: PARTLY CLAIMED

**Already claimed:**
- The method: rank-1 / linear extrapolation of RLVR weights from an early prefix.
- Its per-model savings: RELEX about 15–20% of steps; AlphaRL up to 2.5x; Linear Dynamics up to 6.1x with re-grounding; NExt 37.5%.
- Its rough generality across 1.5B–14B Qwen, GLM and Llama.

**Not claimed by anyone:** a *controlled measurement of how the extrapolation horizon k\*/K changes with model size*. No paper states a scale trend for the horizon, and no paper runs a within-family size ladder with seeds and a fixed protocol. The closest statements:
- PrePO: endpoint error "depends on the horizon and not on model size", at 1.5B vs 3B. This is for *same-batch inner-loop* prediction, not trajectory extrapolation [V].
- Linear Dynamics: weight-trajectory linearity (R²) is roughly flat from 1.5B to 32B. This is linearity, not savings [V].

**The unclaimed angle, stated precisely:**
> The slope of k\*/K (equivalently the honest speedup) against log N, within at least two families (one non-Qwen), with ≥3 seeds per cell. Tcut and the target step are chosen on a **held-out validation split**. The speedup is measured against the **early-stopped RL baseline** (how many plain-RL steps reach the extrapolated model's score), with end-to-end compute that includes checkpointing and selection evaluations. A long-horizon check covers runs beyond 1000 steps.

**Caution on the prior: the evidence already published leans against the hypothesis.** My reading of the existing tables:
- **RELEX:** the fraction *grows* with size. It needs about 10% → 15% → 20% of steps at 1.5B → 4B → 8B to land within 1 point of full RLVR on MATH, and it used 15%, 15% and 20% in its main table.
- **AlphaRL:** about 40% at 8B, 40–50% at 9B (GLM) and about 50% at 14B to reach ≥98–99% of the full run.

Both comparisons are confounded (different families, decoding and stopping rules) and run with a single seed. So the question is open, but "the saving grows with scale" is not the default expectation; a flat or slightly worse trend is.

## 2. Closest works

| # | Paper | Method | Models and sizes | Step fraction / saving reported | Scale trend reported? | Benchmarks | Failure cases noted | Code |
|---|---|---|---|---|---|---|---|---|
| 1 | **RELEX**, Wei et al., UVA/WUSTL, May 2026; NeurIPS 2026 poster [S] ([arXiv 2605.21468 HTML](https://arxiv.org/html/2605.21468v1)) | Per-tensor SVD of the stacked prefix deltas θ_t−θ_0 (t ≤ Tcut); keep the top right singular vector v1; least-squares line on the coefficient c_t; Ŵ_T = W_0 + (aT+b)·v1. No training [V] | Qwen2.5-Math-1.5B, Qwen3-4B-Base, Qwen3-8B-Base. GRPO on MATH, 500 steps, every-step checkpoints, LR 1e-6, G=8, batch 256, 8×H200; one run each [V] | Table 1: matches RLVR on MATH using **15% (1.5B, 4B) and 20% (8B)** of steps: 71.6 vs 71.5, 85.6 vs 85.5, 87.4 vs 88.5. 6-benchmark average 30.0/43.0/46.2 vs RLVR 28.4/42.3/47.1 [V] | **No.** It says only that the best Tcut "differs by model" [V]. My reading of Table 3 (within 1 pt of RLVR@500 on MATH): 1.5B needs Tcut 50 (10%), 4B Tcut 75 (15%), 8B Tcut 100 (20%), so the fraction **rises** with N (confounded) [R] | MATH (in-domain; greedy 4K for 1.5B, sampled 16K for Qwen3), plus AIME25/26, HMMT25, OlympiadBench, AMC23 avg@8 [V] | Tcut-sensitive; Qwen3-4B cannot hold beyond step 750 for any Tcut; 8B with Tcut 50 collapses to 22.7% at step 1000. Weight-space drift at step 500: cosine 0.35, norm ratio 2.70. Rank-5/10 and polynomial fits are worse. Only Qwen, GRPO and math [V] | [github.com/weizhepei/RELEX](https://github.com/weizhepei/RELEX) [V]. **Per-step trajectories on HF** ([relex-rlvr](https://huggingface.co/relex-rlvr)): 1.5B all 501 steps (bf16); 4B 76 branches (bf16); 8B 101 branches (fp32) [V] |
| 2 | **AlphaRL** ("On Predictability of RL Dynamics for LLMs"), Cai, Cao et al., USTC/NUS, v3 Feb 2026 ([arXiv 2510.00553v3 HTML](https://arxiv.org/html/2510.00553v3)) | Per-checkpoint rank-1 SVD of ΔW, rescaled to the full update norm. Single-component PLS from the scaled rank-1 vectors to checkpoint accuracy, inverted at target y\*=1. **The fit uses MATH-500 test accuracy** [V] | Property analysis on 8 models; DAPO at 7B (R1-Distill-Qwen), 8B (Qwen3-Base), 8B (Llama-3.1 after cold-start SFT), 9B (GLM-4-0414), 14B (Qwen3-Base), 32B (public DAPO-Qwen-32B). Runs stop when reward fails to improve for 5 steps [V] | "Up to 2.5x" while retaining >96% [V]. Tables 1/3: at 40% of training + AlphaRL, Qwen3-8B DAPO reaches 53.31 vs 53.38 full; 14B 59.18 vs 60.87; GLM-9B 58.89 vs 59.98 [V] | No trend stated. It says predictability "continues to hold as model scale increases" (9B, 14B) [V]. My reading: the fraction for ≥98–99% is about 40% at 8B, 40–50% at 9B and about 50% at 14B, so **flat or slightly rising** [R] | AIME24/25, MATH-500, Minerva, GPQA, GSM8K (32 samples, T=0.6); Kuhn Poker self-play [V] | Early-stage rank-1 is weaker than the full update; attention modules are less linear. Under RELEX's protocol, AlphaRL at 15% gives only 67.3 vs 71.5 (1.5B) [V] | Repo promised; `caiyuchenustc/Alpha-RL` returns 404 on 2026-12-23 [V] |
| 3 | **Linear Dynamics in the RLVR Training of LLMs** (v1 title "Not All Steps are Informative"; called "RL-Extra" by NExt), Wang et al., CityU HK, v3 May 2026 ([arXiv 2601.04537v3 HTML](https://arxiv.org/html/2601.04537v3)) | Two-anchor raw-weight extrapolation W_t0 + β(W_t1 − W_t0); logit-space extrapolation; **periodic re-grounding** (m real RL steps, then n extrapolated steps) [V] | Linearity measured on 1.5B (R1-Distill, Nemotron), 7B, Llama-8B distill, Qwen3-8B zero-RL, Qwen2.5-32B (IFEval), Qwen3-30B-A3B MoE. **Extrapolation experiments only on DeepScaleR 1.5B** [V] | Re-grounding (20,100): AIME24 >0.38 with 180 RL steps vs 1100, **6.1x**; (100,100): 1.6x for the 0.40 target. Logit extrapolation +4.2% average [V] | Linearity vs size: median weight R² 0.845 (1.5B), 0.862 (7B), 0.868 (8B), 0.811 (32B, different data). **No savings-vs-size data** [V] | AIME24/25 avg@64, MATH500, LiveCodeBench, 32K tokens [V] | Inverted-U in β: too far degrades. LR 1e-5 hurts AIME24 by about 30%. Linearity breaks near entropy collapse; curriculum expected to give piecewise linearity. About 2,000 GPU-h per post-training run [V] | [github.com/Miaow-Lab/RLVR-Linearity](https://github.com/Miaow-Lab/RLVR-Linearity) [V] |
| 4 | **NExt** (Low-rank Optimization Trajectories Modeling for LLM RLVR Acceleration), Chen et al., RUC, Apr 2026 ([arXiv 2604.11446 HTML](https://arxiv.org/html/2604.11446v1)) | LoRA (r=64) GRPO; rank-1 SVD of global/local deltas; MLP encoder–decoder predictor of the delta 50 steps ahead; extend ×1.5; then more RL [V] | Qwen2.5-Instruct 1.5B, 3B, 7B, 14B; DAPO-Math-17k [V] | Fixed protocol: 150 observed + 100 post-extrapolation steps (250) beat 400 plain steps at all four sizes, i.e. **37.5% fewer steps**. Wall-clock 18.7 → 11.7 h (3B) and 12 → 7.4 h (1.5B) on 4×A800 [V] | No: one fixed fraction at all sizes, so no horizon-vs-size measurement [V] | AIME24/25, AMC23, Minerva, OlymMATH-easy; MMLU-Pro, GPQA [V] | **More than 50% of parameters have R² < 0 when linearly predicting the next 5 checkpoints from the first 10**, i.e. rank-1 dynamics are not linear. Full-parameter extrapolation is worse than LoRA [V] | [github.com/RUCAIBox/NExt](https://github.com/RUCAIBox/NExt) [V] |
| 5 | **PrePO** ("Skip What You Can Predict"), May 2026 ([arXiv 2605.06755](https://arxiv.org/html/2605.06755v2)) | Two probe updates on the *same rollout batch*, predict the K-step endpoint, move partway, one corrective step [V] | Qwen2.5-Math-1.5B, Qwen2.5-3B, Llama-3.2-3B, Qwen2.5-7B [V] | Fixed 3 backward passes for any K; "a third of the rollout batches or fewer" [V] | **Yes, for its own error:** going from 1.5B to 3B, the real move is 1.4–1.7x longer and the error share is unchanged, "depends on the horizon and not on model size" [V] | Math RLVR, plus SFT [V] | Inner-loop only, not cross-step trajectory extrapolation [V] | Promised [V] |
| 6 | **SURGE** ("Does Scaling RL Really Require More Training?"), UIUC, Oct 2026 ([arXiv 2610.01133](https://arxiv.org/html/2610.01133v2)) | Spectral fusion of two checkpoints from one RL run (anchor's protected SVD block plus donor's complement) [V] | DeepSeek-R1-Distill-Qwen-1.5B, OpenMath-Nemotron-1.5B (JustRL), Olmo-3-7B RL-Zero-Code [V] | Exceeds the best native checkpoint: AIME24 54.17 vs 50.83; +2.08 / +1.78 points average with 5–13% fewer tokens [V] | No [V] | 9 math benchmarks; HumanEval+, MBPP+ [V] | It uses a *completed* run, so it saves no training steps [V] | Not checked |
| 7 | **Correctness vs Efficiency: weight-space extrapolation in code RL**, Zheng et al., Meta FAIR, 2026 ([arXiv 2605.28751](https://arxiv.org/html/2605.28751v2)) | Extrapolate along the difference between loose-reward and strict-reward RL models (cross-run, not along a trajectory) [V] | 7B and 32B [V] | n/a (behaviour control) | **Weak scale signal:** "the stable range for extrapolation is narrower for 7B" than for 32B [V] | LiveCodeBench [V] | Weight differences are high-rank [V] | Not checked |
| 8 | **ExPO**, Zheng et al., ICML 2024 ([arXiv 2404.16792](https://arxiv.org/abs/2404.16792)) | θ_aligned + α(θ_aligned − θ_SFT), α tuned on a dev set [S] | 1.8B–70B DPO/RLHF models [S] | 10–20% of preference data plus ExPO reaches the full-data model [S] | Gains larger at 70B (LC win rate 21.2 → 25.7) than at 1.8B (4.0 → 4.3) [S]. Preference alignment, not RLVR, and off-the-shelf models | AlpacaEval 2.0, MT-Bench [S] | — | [chujiezheng/LLM-Extrapolation](https://github.com/chujiezheng/LLM-Extrapolation) [S] |

Background facts used by the hypothesis, re-checked:
- **TinyLoRA** (Morris et al., [arXiv 2602.04118](https://arxiv.org/html/2602.04118v1)): "Larger models require smaller updates to reach e.g. 95% of peak performance"; "low-parameter adaptation works better with larger models" [V]. This is about **parameter count of the update**, not about **steps**.
- **Mukherjee et al.** ([arXiv 2505.11711](https://arxiv.org/html/2505.11711v2)): 81.4% of weights unchanged at Tulu-3-8B vs 95.2% at 70B [V]. Note that **these are the DPO checkpoints, not RL**. DeepSeek-R1-Zero: 86.0% [V].
- **Zhu et al.** ([arXiv 2511.08567](https://arxiv.org/html/2511.08567v1)): "bfloat16 precision further accentuates the apparent sparsity by attenuating micro-updates" [V]. So the 8B-vs-70B sparsity gap may partly be a storage artifact.
- **Khalil et al.** ([arXiv 2611.11752](https://arxiv.org/html/2611.11752v1)), on **non-Qwen public RLVR trajectories** (OLMo-2 1B/7B/13B/32B, OLMoE, Olmo-3 7B):
  - All 131 adjacent checkpoint displacements have **negative** cosine (about −0.19 to −0.26), even 20–200 release steps apart [V].
  - OLMo-2-7B PPO attention updates have stable rank 9.6–18.3 but need **532–1,222 components for 80% of their energy** [V].
  - The drift is weak relative to oscillation at those grids. That is a warning for raw-weight extrapolation outside Qwen; the rank-1-projected coefficient has not been tested there.
- **Ye et al.** ([arXiv 2605.06523](https://arxiv.org/html/2605.06523v1)): the effective rank-1 component "don't maintain other model knowledge except mathematical reasoning" [V]. Extrapolated rank-1 models may match the target benchmark and still lose elsewhere.

Searched and not found:
- No paper, blog or lab post that plots extrapolation horizon or savings against model size.
- None of the RELEX citers (Koopman acceleration, SURGE, RISE, Majority-vote rewards, Separating base-model contributions, SFT activation geometry, TruthRL) measures it. The same holds for the 25 AlphaRL citers.
- The nearest is PrePO's inner-loop claim above.

## 3. Are the savings real end to end?

**What counts in their favour.**
- The step saving is real against a *longer* plain run: AlphaRL's own early-stopped rows show it. At 40% of training, Qwen3-8B DAPO scores 46.30 without and 53.31 with AlphaRL; 14B scores 54.56 vs 59.18 [V].
- The fitting cost is negligible: one truncated SVD per tensor, computed via the T×T Gram matrix, plus a 2-parameter fit [V]. On Qwen, OOD averages match or beat RLVR at 1.5B/4B and are within 0.9 points at 8B [V].
- Steps late in RL are usually *more* expensive, because response length grows, so 15% of steps can be under 15% of rollout compute [R].

**What the headline numbers leave out.**
1. **The early-stopped baseline is missing in RELEX.** RELEX reports RLVR only at step 500 and never shows RLVR at Tcut. So "15% of steps" is measured against a 500-step "until plateau" run, not against plain RL stopped at the same score. The honest speedup is the number of plain-RL steps needed to reach the extrapolated score, divided by Tcut. AlphaRL's rows suggest that ratio is about 1.5–2.5x, not 6.7x [R from Table 3].
2. **Hyperparameters were selected on the test set.**
   - RELEX picks Tcut and the target step per model from a MATH sweep (Table 3): Tcut 75 suits 4B but 100–125 suits 8B, and a wrong choice drops 8B to 50.4–57.4 at long targets [V].
   - AlphaRL fits PLS on MATH-500 *test* accuracies [V].
   - Linear Dynamics says β "should be carefully tuned on a validation set" [V].
   - Validation-based selection costs evaluations: each candidate checkpoint is one full benchmark pass at 4K–32K tokens. It will also shrink the savings by an unknown amount.
3. **Checkpoint cost.**
   - RELEX needs dense (every-step) checkpoints in the prefix. At 8B in fp32, 100 checkpoints is about 3.2 TB written; the deltas or a streaming Gram matrix cut that [R].
   - This storage is real cost, but small next to rollouts. The bigger risk is precision: bf16-stored weights at LR 1e-6 lose sub-ULP updates (Zhu et al.). The RELEX 1.5B and 4B trajectories are bf16 [V].
4. **The weights do not match; only the benchmark does.** At step 500, extrapolated weights have cosine 0.35 to the true delta and 2.7x its norm [V]. RELEX reports no pass@k; nobody reports non-math capabilities except NExt's MMLU-Pro (roughly matched).
5. **Long runs.**
   - RELEX holds out to about 2x the original horizon at best and collapses beyond it for some Tcut [V].
   - Linear Dynamics needs periodic re-grounding for long runs and expects curriculum changes to break global linearity [V].
   - NExt finds the rank-1 trajectory non-linear for most parameters [V].
   - The longest tested runs are about 1,200 steps (Linear Dynamics) [V]. Frontier RL is multi-stage, curriculum-driven and often many thousands of steps.
6. **Non-Qwen models.**
   - The only non-Qwen extrapolation results are AlphaRL on GLM-4-9B and on Llama-3.1-8B after SFT [V], plus Linear Dynamics' linearity (not extrapolation) on R1-Distill-Llama-8B [V].
   - The OLMo public trajectories show anti-aligned displacements and high energy rank (Khalil et al.) [V].
   - RELEX itself lists Llama as open [V].

## 4. Strongest reasons the study may fail (or return a null)

1. **The published trend already points the wrong way.** RELEX (10 → 15 → 20%) and AlphaRL (about 40 → 50% from 8B to 14B) both suggest a flat or *rising* horizon. A plausible mechanism [R]: at a fixed LR (1e-6 everywhere), larger models move less per step and take longer for the rank-1 direction to rise above gradient noise, so the direction is identifiable later.
2. **k\*/K has no clean definition across sizes.** K ("the full run") is set by a plateau rule that differs by N. Bigger models start higher and saturate on MATH sooner, which can make the fraction move for reasons unrelated to extrapolation. The study needs capability-matched task difficulty and a fixed-score target, not a fixed-step one.
3. **Selection noise exceeds the effect.** The step-fraction differences between sizes are about 5 points of 100. With one seed, AIME-sized test sets (30 problems) and a coarse Tcut grid (25-step spacing), a slope of that size cannot be resolved. At least 3 seeds and dense Tcut grids are needed, which multiplies evaluation cost.
4. **The baseline may be under-tuned.** If a tuned plain-RL baseline (LR, batch, early stopping) reaches the plateau in 30–40% of the steps anyway, the honest extrapolation gain falls to 1.5–2x at every size. Linear Dynamics' LR test (1e-5 is unstable) partly guards against this [V].
5. **Short-horizon artifact.** Every positive result is from runs of 1,200 steps or fewer on a fixed prompt pool. A trend measured at 500 steps may not transfer to the frontier regime, which is long, curriculum-refreshed and length-growing.
6. **Qwen dependence.** Qwen math RL is famously easy to move (even weak or spurious rewards help) [R]. The non-Qwen trajectories that are public (OLMo) look much less drift-dominated [V]. The second family may simply not extrapolate.
7. **Measurement artifacts.** bf16 storage can fake low rank and sparsity (Zhu et al.) [V]. The study must save fp32 deltas (θ_t − θ_0 computed from fp32 master weights).

## 5. Minimal pilot on a 16 GB Mac

Goal: decide cheaply whether there is any sign of k\*/K falling with N, using the honest speedup metric, before spending on GPUs. All artefacts go on `/Volumes/KINGSTON` (checkpoints in `caches/`, scratch in `scratch/`).

**Phase 0: re-analyse the released RELEX trajectory (no training, about 1–2 days).**
- Download Qwen2.5-Math-1.5B `relex-rlvr/RLVR-Qwen2.5-Math-1.5B` branches `step_0…step_100` (about 3.5 GB each, about 360 GB), plus `step_150…step_499` every 50.
- Recompute RELEX for Tcut ∈ {10, 20, 30, 50, 75, 100}, streaming the per-tensor Gram matrix.
- Evaluate in MLX with greedy decoding at 4K on MATH-500, split 250 validation / 250 test. Choose Tcut and the target on validation, report on test.
- Outputs:
  - the true RLVR curve at every Tcut, which RELEX never shows;
  - the honest speedup: plain-RL steps to reach the RELEX test score, divided by Tcut;
  - how much the 15% claim shrinks under validation selection.
- This tests reasons 2 and 4 directly, at zero training cost.

**Phase 1: a tiny two-family ladder with GRPO in MLX (about 3–5 days of Mac time).**
- **Models.** SmolLM2-135M-Instruct, SmolLM2-360M-Instruct (non-Qwen, Llama architecture), Qwen2.5-0.5B-Instruct and Qwen3-0.6B, all full-parameter.
- **Memory.**
  - 360M: fp32 weights plus AdamW take about 6 GB.
  - 0.5–0.6B: about 8–10 GB with gradient checkpointing and micro-batch 4. If that runs out of memory, run the whole ladder with LoRA r=16 as one consistent arm; do not mix LoRA and full.
- **Task.** A procedural, verifiable task with tunable difficulty: Countdown, or a Reasoning-Gym arithmetic/logic task. Difficulty is set per model so the initial pass@1 is about 20–40%. Answers up to 256 tokens; held-out instances drawn from the same generator.
- **RL settings.** GRPO, G=8, 32 prompts per step, LR 1e-6 (full) or 1e-5 (LoRA), K=300 steps. Save fp32 deltas every step for steps 0–100 (360M: about 1.4 GB each, about 145 GB) and every 25 after. Seeds: 3 for the two smallest models, 2 for the 0.5–0.6B models.
- **Measure.** For each run and each Tcut (5 to 100 in steps of 5), RELEX-extrapolate to targets {150, 200, 300}. Choose on the validation split and score on the test split. Record:
  - k\* = smallest Tcut whose extrapolated test score is within seed noise of the full run;
  - the honest speedup;
  - rank-1 energy fraction and coefficient R² against N.
- **Kill rule.** Stop before the GPU stage if both hold:
  - the honest speedup is under 2x at every size, in both the Phase 0 reanalysis and the ladder;
  - the fitted slope d(k\*/K)/d log N is not negative beyond seed noise.
- **Limits.** The Mac ladder spans only about 4x in N (135M to 0.6B). It is a sign check, not a slope estimate.

## 6. GPU design and cost

- **Ladders.**
  - Qwen3-Base 0.6B / 1.7B / 4B / 8B.
  - A non-Qwen family with RL-responsive bases: OLMo-2 1B / 7B / 13B, or Gemma-3-it 1B / 4B / 12B.
  - Llama bases respond poorly to RL from scratch [R]; use instruct or mid-trained variants.
- **Training.**
  - Full-parameter GRPO in verl, LR 1e-6, G=8, batch 256, 4K max response.
  - A math+procedural mix with capability-matched difficulty, 500 steps.
  - fp32 deltas saved every step through step 200, then every 25 steps (about 3 TB at 8B).
  - 3 seeds at the two smallest sizes, 2 at the larger ones.
- **Free extra data.**
  - RELEX's released 4B and 8B prefixes [V].
  - The OLMo-2 public RLVR checkpoint grids (1B width 200, 7B/13B width 60, 32B width 20 release steps) [V per Khalil et al.]. These give a coarse but free non-Qwen 1B–32B probe of RELEX-style extrapolation.
- **Analysis.** As in Phase 1, plus:
  - a long-horizon arm (1,500–3,000 steps with a refreshed curriculum) at the two smallest sizes;
  - pass@k (k up to 64) and one non-math held-out check, such as MMLU-Pro or IFEval.
- **Output.** M(N) = the honest speedup, with its log-log slope and a confidence interval from seeds.
- **Cost estimate** [R: my arithmetic; Linear Dynamics reports about 2,000 GPU-h per 16K-token run, so a 4K budget is far cheaper].
  - About 15–25 / 25–40 / 50–80 / 80–150 H100-hours per 500-step run at 0.6B / 1.7B / 4B / 8B.
  - Training: 2 families × (3+3+2+2) runs, about 1,200–2,200 H100-h.
  - Evaluation: about 6 Tcut × 3 targets × 20 runs plus baselines, about 300–600 H100-h.
  - Long-horizon arm: about 200 H100-h.
  - **Total: about 1,700–3,000 H100-hours, about $4k–8k at $2.5/h.**
  - A reduced version (1 seed at 4B/8B, one long run) costs about $2k–3k.
  - This replaces the "$200–500" in `notes/frontier/rl-post-training.md` Q3, which assumed far fewer runs and no evaluation sweep.

## 7. Bottom line for the 2x+ goal

- **Per model:** extrapolation is a real but modest lever. The honest speedup against an early-stopped baseline is probably 1.5–2.5x; the "6.7x" reading of RELEX is against a long plateau run, with test-set selection.
- **Across sizes:** the scale question is genuinely unmeasured, and a clean answer either way would be publishable. A result of "the horizon is flat or grows with N" is still useful, because it would retire the frontier story. But the prior from the existing tables is against "the saving grows with scale".
- **Next step:** run Phase 0 first. It costs nothing but disk and Mac time, and it settles the honest-baseline question.
