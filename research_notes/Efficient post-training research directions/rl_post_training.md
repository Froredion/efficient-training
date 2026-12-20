# Efficiency of RL Post-Training for LLMs (RLHF / RLVR / GRPO and successors), state as of late 2026

Scope note: all arXiv numbers below were checked against the arXiv abstract pages (or the HTML full text where stated) during this research pass (Dec 2026). Where a number comes only from the paper body or my prior knowledge and was not re-opened, it is flagged as such or put under Gaps.

## 1. Cost breakdown: where the compute goes (rollout vs training, long tails)

### Takeaway
Rollout generation, not the gradient update, dominates RL post-training wall-clock: published systems papers put it at roughly 65% to over 90% of step time. The main reason is the heavy-tailed distribution of response lengths. In synchronous RL a few very long generations hold up the whole batch while most GPUs sit idle.

### Cited Findings
- APRIL (Zhou et al., AMD and others, Sep 2025): rollout generation takes **more than 90%** of total RL training runtime. A few long responses stall whole batches. — [arXiv 2509.18521](https://arxiv.org/abs/2509.18521)
- Rollout-share estimates from other systems papers (taken from a search summary of their PDFs and not re-opened individually, so treat them as approximate): about 70% (the tail-batching/RollPacker NSDI'26 paper, and DAS citing veRL), about 65% averaged over four algorithms (SRT), about 80% (Seer, OSDI'26), about 85% (TLT). — [RollPacker NSDI'26](https://cse.hkust.edu.hk/~weiwa/papers/rollpacker-nsdi26.pdf); [DAS 2511.13841](https://arxiv.org/pdf/2511.13841); [Seer OSDI'26](https://www.usenix.org/system/files/osdi26-qin.pdf); [2601.09083](https://arxiv.org/html/2601.09083v1)
- Seer (Qin et al., Nov 2025): says the rollout phase "dominates end-to-end iteration time" and that heavy-tailed output lengths cause load imbalance. It reports **up to 2.04x** end-to-end rollout throughput and a **72–94%** cut in long-tail latency over state-of-the-art *synchronous* systems. — [arXiv 2511.14617](https://arxiv.org/abs/2511.14617)
- TLT / "Taming the Long-Tail" (Hu et al., Song Han's group, Nov 2025): "a few very long responses dominate execution time". It reports over 1.7x end-to-end RL training speedup and describes this as lossless. — [arXiv 2511.16665](https://arxiv.org/abs/2511.16665)
- AReaL (Fu et al., May 2025): in synchronous systems, generation must wait for the longest output in the batch, which leaves GPUs underused. This is the motivation for a fully asynchronous design. — [arXiv 2505.24298](https://arxiv.org/abs/2505.24298)
- Length trades against compute in a predictable way. ScaleRL (Meta, Oct 2025) found that raising the generation budget from 14k to 32k tokens slows early progress but raises the fitted asymptote. Smaller batches look better at low compute but are overtaken at higher compute. — [arXiv 2510.13786 (HTML)](https://arxiv.org/html/2510.13786)
- Critic cost: PPO's value network adds "substantial compute and memory cost", which is the main motivation for critic-free methods (GRPO, RLOO, REINFORCE++). — [REINFORCE++ 2501.03262](https://arxiv.org/abs/2501.03262)

### Inferences
- With rollout at about 70–90% of time, an X% gain in rollout throughput is worth nearly X% end-to-end. A 2x faster optimizer step is worth at most about 10–30%. Research on the inference side (scheduling, speculation, quantization, partial rollouts) and on the sampling side (fewer or better rollouts) therefore has the most leverage.
- Rollout's share is setup-dependent. It grows with max generation length and group size, and shrinks when training uses a big critic or reference model. For small models on one GPU the split differs: colocated generation and training on the same device share memory, and HF `generate` without vLLM makes rollout far worse.

### Gaps
- I found no single standardized measurement of rollout share across frameworks (verl, OpenRLHF, TRL, prime-rl) at matched settings. The 2026 survey on rollout efficiency ([arXiv 2609.25463](https://arxiv.org/abs/2609.25463)) itself names "gaps in how efficiency gains are evaluated and reported" as a problem.
- I found no breakdown for small models (0.5B–1.5B) on consumer or single-GPU hardware.

## 2. Methods that reduce cost, with measured gains

### Takeaway
The gains come from four layers. (a) Algorithms drop the critic and waste fewer samples: GRPO, RLOO, REINFORCE++, DAPO, Dr. GRPO, GSPO, CISPO. (b) Systems overlap generation with training, through asynchronous or pipelined RL and partial rollouts. (c) Inference tricks shorten the tail: speculative decoding and FP8 rollouts. (d) Data selection drops prompts and rollouts that carry no gradient. Reported gains are typically 1.5–2.8x each. They are measured against different baselines and are not additive by default.

### Cited Findings
**Critic-free and loss-level algorithms**
- REINFORCE++ (Hu et al., Jan 2025; v9 Nov 2025): critic-free. It normalizes advantages over the *global batch* rather than per prompt group, arguing that GRPO/RLOO-style local normalization is biased and overfits, with the bias vanishing as batch size grows. It has a "w/ baseline" variant that uses group sampling for reasoning. The abstract gives no quantitative efficiency benchmarks. — [arXiv 2501.03262](https://arxiv.org/abs/2501.03262)
- DAPO (Yu et al., ByteDance Seed/Tsinghua, Mar 2025): 50 points on AIME 2024 with Qwen2.5-32B base, open-sourced on verl. The four techniques named in the paper body are Clip-Higher, Dynamic Sampling (drop groups that are all-correct or all-wrong and resample), token-level policy-gradient loss, and overlong reward shaping. I did not re-verify these names or the "50% of the steps of DeepSeek-R1-Zero-Qwen-32B" claim from the abstract. — [arXiv 2503.14476](https://arxiv.org/abs/2503.14476)
- Dr. GRPO (Liu et al., Sea AI Lab, Mar 2025): identifies an optimization bias in GRPO's length and std normalization. The bias "artificially increases response length … especially for incorrect outputs". Removing it improves token efficiency (shorter wrong answers, so cheaper rollouts) at equal accuracy. The minimalist recipe reached 43.3% AIME24 with a 7B base. — [arXiv 2503.20783](https://arxiv.org/abs/2503.20783)
- GSPO (Zheng et al., Qwen team, Jul 2025): replaces token-level importance ratios with sequence-likelihood ratios and clips at sequence level. It claims better training efficiency than GRPO, stabilizes MoE RL, "could simplify RL infrastructure", and was used for Qwen3. The abstract has no numbers. — [arXiv 2507.18071](https://arxiv.org/abs/2507.18071)
- CISPO (a truncated-IS REINFORCE loss) beat DAPO on compute efficiency in Meta's leave-one-out fits: B = 2.01 vs 1.77, where B is the fitted efficiency exponent. — [ScaleRL HTML](https://arxiv.org/html/2510.13786)

**Asynchronous, off-policy and pipelined RL; partial rollouts**
- AReaL: fully decoupled generation and training, with a staleness-aware PPO variant. **Up to 2.77x** speedup over synchronous systems on the same GPUs, with matched or better accuracy on math and code. — [arXiv 2505.24298](https://arxiv.org/abs/2505.24298)
- ScaleRL (Khatri, Madaan et al., Meta, Oct 2025; >400k GPU-hours of ablations, one run scaled to 100k GPU-hours): PipelineRL with max off-policyness k=8 reaches the same asymptote as PPO-off-policy but with substantially better compute efficiency, by cutting trainer idle time. Other recipe choices: CISPO loss, **FP32 computation at the LM head for both generator and trainer** (asymptotic reward rose from about 0.52 to 0.61 in the forward ablation), prompt-level loss averaging, batch-level advantage normalization, zero-variance prompt filtering, "No-Positive-Resampling" (permanently drop prompts with historical pass rate ≥0.9), and forced interruption of overlong thinking. A key framing: loss aggregation, normalization, curriculum and the off-policy algorithm mostly change *efficiency* (B), not the *ceiling* (A). — [arXiv 2510.13786](https://arxiv.org/abs/2510.13786); [HTML](https://arxiv.org/html/2510.13786)
- APRIL (active partial rollouts): over-provisions rollout requests, stops once enough complete, and recycles unfinished responses into later steps. **+22.5% average (up to 44%)** rollout throughput across GRPO, DAPO and GSPO, and +2.1% average (up to 8%) final accuracy. — [arXiv 2509.18521](https://arxiv.org/abs/2509.18521)
- Seer, which stays synchronous (on-policy) and uses online context learning and scheduling: up to 2.04x rollout throughput and 72–94% lower tail latency. This shows a large share of the async gains can be had without off-policy staleness. — [arXiv 2511.14617](https://arxiv.org/abs/2511.14617)

**Speculative decoding for rollouts**
- DAS (Shao et al., Together AI and Stanford, Nov 2025): distribution-aware speculative decoding. Rollout time cut by **up to 50%**. Because speculative decoding is exact, model outputs are unchanged and training curves are identical. — [arXiv 2511.13841](https://arxiv.org/abs/2511.13841)
- TLT (Hu et al., MIT, Nov 2025): an adaptive drafter that is trained on the fly as the policy changes. Over 1.7x end-to-end speedup, described as lossless. — [arXiv 2511.16665](https://arxiv.org/abs/2511.16665)

**Quantized (FP8/INT8) rollouts and the training–inference mismatch**
- Yao, Liu, Zhang, Dong, Shang, Gao (MSR and UCSD; blog Aug 2025, then NeurIPS 2025): with the *same weights*, vLLM (rollout) and FSDP (training) produce noticeably different token probabilities, which silently turns "on-policy" RL off-policy. Their fix is truncated importance sampling (TIS). TIS improves standard BF16 hybrid-engine RL and keeps 8-bit rollouts close to BF16 downstream performance. — [NeurIPS 2025 page](https://neurips.cc/virtual/2025/126728); [blog listing](https://liyuanlucasliu.github.io/publication/feng-off-2025)
- Qi et al. (Sea AI Lab, Oct 2025), "Defeating the Training-Inference Mismatch via FP16": argues BF16's rounding error is the root cause of the mismatch and that switching to FP16 removes it, giving "more stable optimization, faster convergence, and stronger performance". The abstract gives no numbers. — [arXiv 2510.26788](https://arxiv.org/abs/2510.26788)
- "Towards Full Pipeline FP8 RL for LLMs" (Chen et al., ByteDance and UW–Madison, Sep 2026): FP8 across the whole RL pipeline. Their "Calibrated Clipping" aligns the FP8 clipping bounds with the BF16 distribution and restores BF16-comparable performance for GRPO and DAPO at 8B–32B. The abstract gives no speedup number. — [arXiv 2609.22870](https://arxiv.org/abs/2609.22870)

**Prompt and rollout selection, curricula, fewer samples**
- PODS (Xu, Savani, Fang, Kolter; TMLR 2026): generate many rollouts but train on a max-reward-variance subset, selected in O(n log n). GRPO+PODS reaches vanilla GRPO's peak test accuracy **at least 1.7x faster**. — [arXiv 2504.13818](https://arxiv.org/abs/2504.13818)
- Online Difficulty Filtering (Bae et al., EACL 2026): proves expected policy improvement is lower-bounded by the variance of task success probability, so intermediate-difficulty prompts are most useful. "Balanced filtering" gives up to +12% on math benchmarks and reaches results in **less than half the steps** of standard GRPO. — [arXiv 2504.03380](https://arxiv.org/abs/2504.03380)
- Zero-variance filtering (DAPO's dynamic sampling) and dropping prompts the model has mastered (ScaleRL's No-Positive-Resampling at pass rate ≥0.9) are now standard recipe items. — [ScaleRL HTML](https://arxiv.org/html/2510.13786)

**LoRA for RL**
- Thinking Machines, "LoRA Without Regret" (Schulman et al., 29 Sep 2025): in policy-gradient RL, LoRA "fully matches" full fine-tuning even at **rank 1**, including DeepMath runs on Qwen3-8B-base. The optimal LoRA learning rate is about **10x** the full-FT rate (fitted 9.8; about 15x for runs under 100 steps). Apply LoRA to all layers, especially MLP/MoE; attention-only underperforms. LoRA costs about 2/3 of full-FT FLOPs per forward-backward pass, but this is a FLOP estimate, not a measured RL wall-clock result. — [Thinking Machines blog](https://thinkingmachines.ai/blog/lora/)
- Tina (Wang et al., USC, Apr 2025): LoRA RL on a 1.5B model (DeepSeek-R1-Distill-Qwen-1.5B per paper body) reached 43.33% AIME24 Pass@1 for about **$9** of post-training plus evaluation, an estimated 260x cost cut. — [arXiv 2504.15777](https://arxiv.org/abs/2504.15777)

**On-policy distillation as a cheaper substitute for RL**
- Thinking Machines (Kevin Lu et al., 27 Oct 2025): the student samples, and a teacher gives a per-token reverse-KL reward. Using numbers from the Qwen3 report, AIME'24 went from 55.0% (off-policy distillation) to 67.6% with RL at **17,920 GPU-hours**, versus 74.4% with on-policy distillation at **1,800 GPU-hours** (about 10x cheaper; the post says direct comparison is hard). It is about 9–30x cheaper than extrapolated SFT, and reaches an RL teacher's level in 7–10x fewer steps (about 50–100x less compute). It needs a teacher, and works best when the teacher's behavior is within the student's support. A June 2026 note says the Qwen3 models used have been retired and the recipes moved to Qwen3.5. — [Thinking Machines blog](https://thinkingmachines.ai/blog/on-policy-distillation/)

### Inferences
- The speedups stack only partly. Async/pipelined (about 2–2.8x), synchronous scheduling (about 2x), speculative decoding (up to 2x on rollout) and partial rollouts (+22–44%) all attack the same long tail. Once one is in place, the marginal value of the next falls. No source I found measures a full stack against a common baseline.
- Several gains are *sample-efficiency* (steps to target: PODS 1.7x, difficulty filtering under 0.5x steps), not throughput. They compose with systems gains more cleanly than systems gains compose with each other.
- Every off-policy or quantized speedup (async, FP8, even BF16 engine mismatch) reintroduces an importance-ratio problem. Converging fixes are TIS/CISPO-style truncated IS, sequence-level ratios (GSPO), FP32 LM heads and FP16 precision. Numerical consistency between sampler and trainer is now a first-class efficiency concern.

### Gaps
- I did not verify Kimi k1.5's "partial rollouts" details. The arXiv abstract does not describe them. — [arXiv 2501.12599](https://arxiv.org/abs/2501.12599)
- I found no verified speedup number for FP8 rollouts in the 2026 FP8 paper's abstract, or in Yao et al.'s abstract.
- RLOO, prime-rl (PRIME Intellect), TRL and OpenRLHF documentation were not opened in this pass, so their specific async and LoRA features are unverified here.
- Evidence on "fewer samples per prompt" (group size G) as a direct cost lever is thin beyond PODS's generate-many/train-few result. I found no clean G-sweep in a verified source.

## 3. How little RL actually changes

### Takeaway
Several independent lines of evidence point the same way. RLVR updates a small, model-determined subset of parameters, with little spectral change. It can be done at LoRA rank 1. It works from a single training example. It mostly re-weights behaviors the base model already has: pass@k at large k does not exceed the base model's. Together these suggest the "information content" of RL post-training is tiny, so most of its cost is search (sampling), not learning.

### Cited Findings
- Mukherjee, Yuan, Hakkani-Tür, Peng (May 2025): RL updates only **5–30% of parameters**, across 7 algorithms (PPO, GRPO, DPO, …) and 10 LLMs. Fine-tuning only that subnetwork recovers full-FT accuracy and a nearly identical model. The cause is conjectured to be training on in-distribution (near-policy) data; KL and clipping have limited effect. — [arXiv 2505.11711](https://arxiv.org/abs/2505.11711)
- Zhu et al. (Meta and UT Austin, Nov 2025), "The Path Not Taken": the sparsity is a "surface artifact" of a model-conditioned bias. Updates land in the same regions across runs, datasets and recipes. Their "Three-Gate Theory": a KL anchor; geometry steering updates off principal directions into low-curvature subspaces; and limited precision hiding small updates. RLVR shows minimal spectral drift. SFT instead hits principal weights. They warn that SFT-era PEFT (including sparse FT and LoRA variants) may not transfer to RLVR. — [arXiv 2511.08567](https://arxiv.org/abs/2511.08567)
- 1-shot RLVR (Wang et al., Apr 2025): one example takes Qwen2.5-Math-1.5B from 36.0% to **73.6%** on MATH500, and the 6-benchmark average from 17.6% to 35.7%. A 1.2k-example set gets 73.6% / 35.9%; 2 examples get 74.8% / 36.6%. "Similar" gains are reported for Qwen2.5-Math-7B, Llama3.2-3B-Instruct and R1-Distill-Qwen-1.5B (no numbers in abstract). Only **8.6 points** of the MATH500 gain are beyond format correction. — [arXiv 2504.20571](https://arxiv.org/abs/2504.20571)
- Spurious rewards (Shao et al., Jun 2025; v2 Feb 2026; ICML 2026): with GRPO on Qwen2.5-Math-7B, *random* rewards give **+21.4** points on MATH-500 versus **+29.1** for ground truth. Code-reasoning frequency rises from 65% to over 90%. The same spurious rewards often fail on Llama3 and OLMo2. — [arXiv 2506.10947](https://arxiv.org/abs/2506.10947); [ICML 2026 poster](https://icml.cc/virtual/2026/poster/61082)
- Low-rank sufficiency: rank-1 LoRA matches full FT for policy-gradient RL. Thinking Machines' information argument: about O(1) bits per *episode*, so roughly 320k bits for 10k problems × 32 samples. Even R1-Zero's 5.3M episodes are about 5.3M bits, below a low-rank LoRA's parameter count. They note this bound is specific to policy gradient. — [Thinking Machines](https://thinkingmachines.ai/blog/lora/)
- Yue et al. (NeurIPS 2025 oral): RLVR models beat their base at small k, but **base models win at large k**. Reasoning ability elicited by RLVR is bounded by the base model, and six RLVR algorithms perform similarly. Distillation, by contrast, can add new reasoning patterns. — [arXiv 2504.13837](https://arxiv.org/abs/2504.13837)
- On-policy distillation reaching or beating RL at about 1/10 the GPU-hours (see section 2) is consistent with RL's signal being information-poor per sample. — [Thinking Machines](https://thinkingmachines.ai/blog/on-policy-distillation/)

### Inferences
- If RL mainly sharpens an existing distribution, much of today's compute (thousands of rollouts, many with zero advantage) is overhead. That makes sampling efficiency (which prompts, how many samples, when to stop a rollout) a better research target than update efficiency.
- The rank-1/LoRA result and the "Path Not Taken" warning are in mild tension. Thinking Machines found plain LoRA works. Zhu et al. say SFT-style PEFT *variants* (e.g. principal-component-initialized ones like PiSSA) may be mis-targeted for RL. These are reconcilable: plain random-init LoRA is fine, but SVD-principal-targeted variants are not. That reading is plausible but not something either source states outright.

### Gaps
- No verified source measures sparsity or low-rank sufficiency for non-math, preference-based RLHF at scale. Mukherjee et al. include DPO, but details were not opened.
- Whether "1 example suffices" survives on non-Qwen bases with uncontaminated evaluations is not settled. The abstract names Llama3.2-3B-Instruct but gives no number.

## 4. What is contested or model-specific

### Takeaway
The striking "RL changes little" results (spurious rewards, and to a lesser extent 1-shot RLVR) come mostly from Qwen2.5-Math models evaluated on MATH-500, AMC and AIME, benchmarks Qwen2.5 is plausibly contaminated on. Whether the effect is a Qwen/contamination artifact or a general exploration-exploitation phenomenon is openly disputed as of late 2026. Efficiency claims from systems papers are mostly uncontested but measured against different baselines.

### Cited Findings
- Wu et al., "Reasoning or Memorization?" (AAAI 2026): Qwen2.5's web-scale pretraining makes MATH-500, AMC and AIME unreliable. On their clean, generated RandomCalculation benchmark, **only accurate rewards** improve beyond the base ceiling; random or incorrect rewards do not. They recommend uncontaminated benchmarks and testing several model families. — [arXiv 2507.10532](https://arxiv.org/abs/2507.10532)
- Shao et al. themselves report the spurious-reward gains are Qwen-specific, often failing on Llama3 and OLMo2, and attribute them to GRPO clipping amplifying pre-existing behaviors such as code reasoning. — [arXiv 2506.10947](https://arxiv.org/abs/2506.10947)
- Chen et al., "Exploration vs Exploitation: Rethinking RLVR through Clipping, Entropy, and Spurious Reward" (ICLR 2026): disputes the clipping-as-signal explanation. Under random reward, clipping gives no learning signal but reduces entropy. Entropy reduction alone doesn't guarantee gains. They propose a reward-misalignment model and report similar effects in **Llama and QwQ** families (7B/8B/32B). This **contradicts** the Qwen-only reading of Shao et al. (summarized from a search result, not opened in full). — [arXiv 2512.16912](https://arxiv.org/abs/2512.16912)
- A 2026 synthesis of verifier noise in RLVR covers this debate (not opened). — [arXiv 2610.17824](https://arxiv.org/pdf/2610.17824)
- Yue et al.'s "RL doesn't expand reasoning" (pass@k) is widely cited. Its scope is the RLVR setups tested; the authors themselves point to continual scaling and multi-turn agent interaction as ways out. — [arXiv 2504.13837](https://arxiv.org/abs/2504.13837)
- Precision as a confound: the same weights give different probabilities in vLLM and FSDP. Some "instability" or "algorithm X is better" findings may be numerics artifacts. The precision fixes (FP16, FP32 head) are still competing proposals. — [NeurIPS 2025](https://neurips.cc/virtual/2025/126728); [arXiv 2510.26788](https://arxiv.org/abs/2510.26788); [ScaleRL](https://arxiv.org/html/2510.13786)
- 1-shot RLVR: most of the headline MATH500 jump (36.0 to 73.6) is format correction. Only 8.6 points are "non-format". — [arXiv 2504.20571](https://arxiv.org/abs/2504.20571)
- On-policy distillation cost ratios rest on assumptions: FLOP accounting, and an extrapolated rather than measured SFT baseline. They were shown on Qwen3 families only. — [Thinking Machines](https://thinkingmachines.ai/blog/on-policy-distillation/)

### Inferences
- Treat any efficiency or sample-efficiency claim measured only on Qwen2.5(-Math) with MATH-500, AIME or AMC as provisional. A credible small-scale study should include at least one non-Qwen base (Llama-3.2-1B/3B, OLMo-2-1B, SmolLM) and a contamination-free eval (procedurally generated tasks such as RandomCalculation, or post-cutoff problems).
- "Format correction" is a large hidden component of small-model RLVR gains. Report results with and without it.

### Gaps
- I found no independent replication that resolves Shao et al. vs Chen et al. on non-Qwen models.
- Whether algorithm comparisons (GRPO vs DAPO vs GSPO vs CISPO) hold on non-Qwen bases at small scale is largely untested in the sources found.

## 5. Open problems named in recent papers

### Takeaway
Named open problems cluster around five themes. How to combine and fairly evaluate efficiency techniques. How to control off-policyness and numerical mismatch. Whether RL can expand capability rather than sharpen it. Designing RL-native (not SFT-borrowed) parameter-efficient methods. Predicting the RL scaling asymptote early.

### Cited Findings
- The 2026 rollout-efficiency survey names: possible conflicts when combining technique families, and gaps in how efficiency gains are evaluated and reported. — [arXiv 2609.25463](https://arxiv.org/abs/2609.25463)
- Zhu et al. call for "geometry-aware, RLVR-native learning algorithms" rather than SFT-era PEFT heuristics. — [arXiv 2511.08567](https://arxiv.org/abs/2511.08567)
- Yue et al. say current RLVR is "far from" using the base model's potential, and point to continual scaling and multi-turn agent-environment interaction. — [arXiv 2504.13837](https://arxiv.org/abs/2504.13837)
- Thinking Machines (LoRA): no theory for the about-10x LoRA/full-FT learning-rate ratio. The bits-per-episode bound covers only policy gradient. — [blog](https://thinkingmachines.ai/blog/lora/)
- Thinking Machines (on-policy distillation): untested are logit (top-k) distillation, combining per-token and sequence-level rewards, teachers outside the student's support, and continual learning. — [blog](https://thinkingmachines.ai/blog/on-policy-distillation/)
- ScaleRL: recipes differ in their asymptote, and some choices only change efficiency. It is not settled which choices move the ceiling, beyond larger batch, longer generation and FP32 heads. — [arXiv 2510.13786](https://arxiv.org/html/2510.13786)
- Wu et al.: there is a need for uncontaminated benchmarks and multi-family testing. — [arXiv 2507.10532](https://arxiv.org/abs/2507.10532)
- FP8 RL: clipping bounds and IS corrections under low-precision rollouts are still being designed (Calibrated Clipping, TIS, FP16). — [arXiv 2609.22870](https://arxiv.org/abs/2609.22870); [arXiv 2510.26788](https://arxiv.org/abs/2510.26788)

### Inferences
- A recurring unstated gap: almost all efficiency results are reported at 7B–32B on multi-GPU clusters. Whether rankings of methods transfer down to 0.5B–1.5B, where rollout is cheap and models are weak, is open.

### Gaps
- I did not read the "future work" sections of the DAPO, GSPO, AReaL or Seer bodies. More named problems likely exist there.

## 6. Open questions tractable on modest compute (Qwen/Llama 0.5B–1.5B, one rented GPU, or a 16 GB Apple-silicon Mac)

### Takeaway
The best small-compute directions sit on the *sampling and data* side: which prompts and rollouts to spend compute on, plus the "how little RL changes" science (rank, sparsity, few-shot, spurious rewards on non-Qwen and clean evals). Both are cheap because they need small models and short generations, and they are under-tested off Qwen2.5-Math. Systems work (async, speculative decoding, FP8) needs multi-GPU vLLM setups and is a poor fit for a 16 GB Mac.

### Cited Findings (anchors that make these tractable)
- RL on a 1.5B model with LoRA cost about $9 end to end (Tina). — [arXiv 2504.15777](https://arxiv.org/abs/2504.15777)
- 1-shot and few-shot RLVR shows large effects on Qwen2.5-Math-1.5B, so experiments can use tiny datasets. — [arXiv 2504.20571](https://arxiv.org/abs/2504.20571)
- Rank-1 LoRA suffices for policy-gradient RL (at 8B), which suggests a small trainable footprint, useful for memory-limited hardware. — [Thinking Machines](https://thinkingmachines.ai/blog/lora/)
- Procedurally generated, contamination-free tasks (RandomCalculation) exist and need no large eval sets. — [arXiv 2507.10532](https://arxiv.org/abs/2507.10532)

### Inferences (candidate research questions, my synthesis)
1. **Do spurious, one-shot and rank-1 results hold off Qwen?** Replicate random-reward, 1-shot and rank-1-LoRA RLVR on Llama-3.2-1B, OLMo-2-1B and Qwen2.5-0.5B/1.5B, on a clean generated task plus MATH-500. Separate format-correction gains from the rest. This directly tests the Shao et al. vs Chen et al. dispute (section 4) at about $10–100 per run.
2. **Sample allocation under a fixed rollout budget.** Compare group size G, PODS-style max-variance down-sampling, online difficulty filtering and No-Positive-Resampling at *matched generated tokens* (not steps). Few sources compare these head to head at equal token budget.
3. **Predicting which prompts carry gradient before sampling.** Can a cheap signal (base-model loss, a small probe, a 1–2 sample pilot) predict zero-variance prompts and avoid generating 8–16 rollouts for them? This attacks the dominant cost (rollout) directly.
4. **Early truncation of long-tail rollouts.** Cutting off or partially recycling likely-wrong long generations (APRIL-style, or forced interruption as in ScaleRL) at small scale. Measure the accuracy-per-token trade-off, and whether Dr. GRPO-style bias removal already captures most of it.
5. **Where do RL updates go in small models, and can you pre-select them?** Measure update sparsity and subspace (Mukherjee et al., Zhu et al.) at 0.5B–1.5B. Then test whether training only a pre-identified subnetwork, or non-principal directions, matches LoRA or full FT. This is an RL-native PEFT probe, as Zhu et al. call for.
6. **On-policy distillation vs RLVR at small scale.** Use a 7B–8B teacher (served via API or a rented GPU) and a 0.5B–1.5B student, matched on GPU-hours. Does the about-10x advantage hold when the student is far weaker (the teacher-support limitation)?
7. **Numerics on small hardware.** Measure sampler-trainer probability mismatch (e.g. MLX or llama.cpp sampler vs PyTorch trainer, BF16 vs FP16 vs FP32 head) and whether TIS fixes it. This is directly relevant to Apple-silicon pipelines, where the generation and training backends differ by construction.
8. **The learning-rate ratio and rank for RL at tiny scale.** Is the about-10x LoRA LR rule, and rank-1 sufficiency, true at 0.5B? Thinking Machines leave the ratio unexplained.

### Gaps
- No verified source reports RLVR runs on Apple-silicon/MLX, or rollout-share numbers for single-GPU small-model setups. Feasibility on a 16 GB Mac (0.5B with LoRA seems plausible; 1.5B is tight with long generations) is my estimate, not a sourced fact.
- I found no verified benchmark of how cheaply TRL, verl or prime-rl run 0.5B–1.5B GRPO on one consumer GPU.
