# Tooling, measurement practice and methodological pitfalls in efficient LLM post-training (as of Dec 2026)

Scope: what a small independent researcher (16 GB Apple-silicon Mac + occasional single rented GPU) can run, how fast, and how post-training efficiency claims are evaluated and where they break. Research done 2026-12-20; ~20 tool calls, so some items are flagged as gaps rather than verified.

## Tooling: what runs where, what fits, what throughput, what it costs

### Takeaway
On a 16 GB Mac, mlx-lm (LoRA/DoRA/full, QLoRA via quantized models) plus the community mlx-lm-lora package (which adds GRPO/DPO-family trainers) makes SFT of ≤8B (4-bit) and small-model GRPO (~0.6–1.5B) possible but slow, roughly hundreds of training tokens/s. Serious RL work, where rollout generation dominates wall-clock, needs a CUDA GPU with vLLM-backed generation (Unsloth or TRL colocate on one GPU). One H100 now rents for about $2–4.4/h and an A100 80GB for about $2.1/h.

### Cited Findings
**MLX / mlx-lm (Mac)**
- mlx-lm fine-tune types: `lora` (default), `dora`, `full`. QLoRA happens automatically if `--model` points at a quantized model. Memory knobs: `--batch-size` (default 4), `--num-layers` (default 16; 8 or 4 saves memory), `--grad-checkpoint`, `--grad-accumulation-steps`, and splitting long sequences. The official LORA.md mentions no RL/GRPO/DPO. — [mlx-lm LORA.md](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)
- Official reference points: a 32 GB machine runs Mistral-7B LoRA "reasonably fast" with batch size 1 and 4 layers. An M1 Max 32 GB does about 250 tok/s on the wikisql example. — [mlx-lm LORA.md](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)
- RL on Mac: the community package `mlx-lm-lora` (Gökdeniz Gülmez) adds GRPO (with `grpo` / `dr_grpo` loss types and importance-sampling options) and preference trainers, run with `mlx_lm_lora.train`. It publishes no throughput numbers. — [mlx-lm-lora GitHub](https://github.com/Goekdeniz-Guelmez/mlx-lm-lora); [MLX-LoRA-Studio GRPO page](https://goekdeniz-guelmez.github.io/MLX-LoRA-Studio/GRPO)
- A third-party mlx-tune performance table lists GRPO on Qwen3-0.6B bf16 at ~0.11 it/s (4 generations × 256 tokens per step) and Qwen3.5-0.8B 4-bit at ~4.8 s/it. The hardware is not clearly stated, so treat these as indicative only. — [mlx-tune performance](https://arahim3.github.io/mlx-tune/performance.html)
- Practitioner figure: about 200 training tok/s for supervised QLoRA on an 8B model on an M2 Pro 16 GB, with the advice to use QLoRA rather than LoRA for 8B on 16 GB. Method not stated; a blog claim. — [InsiderLLM guide](https://insiderllm.com/guides/fine-tuning-mac-lora-mlx/)
- Generation speed, which bounds on-Mac RL rollouts: an M4 24 GB measured about 181 tok/s for a 0.8B 4-bit model and about 37 tok/s for a 4B 4-bit model (Nov 2026, shared host, treated as lower bounds). — [computingforgeeks](https://computingforgeeks.com/?p=195480)

**Unsloth (single CUDA GPU)**
- GRPO with QLoRA 4-bit needs roughly the parameter count in GB of VRAM. About 5 GB is enough for ≤1.5B models, and 15 GB for models up to about 17B (Llama 3.1 8B, Phi-4 14B, Qwen2.5 7B). LoRA 16-bit needs ≥4× more. ≥1.5B is recommended for reliable thinking tokens. — [Unsloth RL guide](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide)
- Memory claim: Llama 3.1 8B, 20K context, 8 generations, uses 54.3 GB versus 510.8 GB for "standard + FA2". The savings come from memory-efficient linear/logit kernels, async activation offload (about 1% slower) and sharing memory with vLLM (`fast_inference=True`). These are memory savings, not speed claims. — [Unsloth RL guide](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide)
- Throughput quoted: about 4,000 tok/s for Llama 3.2 3B on 1× A100 40GB, and about 300 tok/s on a T4 16 GB. vLLM fast inference is unsupported for some models (the page cites Qwen3.5), which forces `fast_inference=False`. No Apple-silicon/MLX support is mentioned on the page. — [Unsloth RL guide](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide)

**TRL, verl, OpenRLHF, prime-rl and other RL stacks**
- TRL `GRPOConfig(use_vllm=True, vllm_mode="colocate")` runs vLLM inside the trainer process and shares GPU memory. Server mode puts vLLM on dedicated GPUs. Colocate risks memory contention. — [vLLM docs: TRL integration](https://docs.vllm.ai/en/v0.20.0/training/trl/); [HF blog: co-located vLLM](https://huggingface.co/blog/vllm-colocate)
- HF survey of 16 async RL libraries (Mar 10 2026: AReaL, ART, Atropos, MILES, NeMo-RL, OAT, open-instruct, PipelineRL, PRIME-RL, ROLL, SkyRL, SLIME, TorchForge, Tunix, verl, verifiers-rl). Its claims: generation dominates wall-clock (an estimated 512 rollouts × 32K tokens ≈ 3.7 h on one H100); colocated mode is cheaper and simpler but can't overlap; disaggregated mode enables async at the cost of extra GPUs. Only ART (Unsloth backend) and Atropos list single-GPU options. — [HF blog: Keep the Tokens Flowing](https://huggingface.co/blog/async-rl-training-landscape)
- PRIME-RL separates trainer and inference into distinct executables (async, decentralized), and its flagship run used 24× H200 for a 32B model. verl (HybridFlow) integrates FSDP/Megatron with vLLM/SGLang. OpenRLHF is built on Ray + vLLM + DeepSpeed and supports RLHF and RLVR. — [INTELLECT-2 paper](https://arxiv.org/pdf/2505.07291); [PRIME-RL NeurIPS 2025](https://neurips.cc/virtual/2025/133377); [OpenRLHF paper](https://arxiv.org/html/2501.03262v4)
- RL scaling cost reference: ScaleRL (Meta et al., ICLR 2026) spent over 400,000 GPU-hours, with one run at 100,000 GPU-hours on an 8B model. — [arXiv 2510.13786](https://arxiv.org/abs/2510.13786v1); [ICLR 2026](https://iclr.cc/virtual/2026/oral/10010608)

**LoRA efficiency (relevant to what fits)**
- "LoRA Without Regret" (Schulman / Thinking Machines, Sep 29 2025):
  - LoRA ≈ full fine-tuning for small-to-medium SFT datasets if it is applied to all layers, especially the MLPs; attention-only LoRA underperforms.
  - The optimal LoRA LR is about 10× the full fine-tuning LR.
  - For RL, even rank-1 LoRA matches full fine-tuning, because RL delivers about 1 bit per episode.
  - LoRA costs about 2/3 of full fine-tuning FLOPs per forward-backward pass.
  - LoRA tolerates large batches worse.
  
  — [Thinking Machines blog](https://thinkingmachines.ai/blog/lora/)

**Rental prices (single GPU, on-demand)**
- RunPod Secure Cloud list prices (fetched Dec 2026): H100 SXM $4.39/h, H100 PCIe $2.89, H100 NVL $3.19, A100 SXM 80GB $2.19, A100 PCIe 80GB $2.09, RTX 4090 $0.89, RTX 5090 $1.39, L40S $1.09, H200 $5.29, B200 $8.99. — [RunPod pricing](https://www.runpod.io/pricing)
- Reported elsewhere: RunPod Community about $2.69 (H100 SXM) and $1.99 (H100 PCIe). Vast.ai H100 SXM from about $1.33/h with a median of about $2.00/h. Lambda 8× H100 SXM at $4.59/GPU-h in Dec 2026, versus $3.99 earlier in 2026. Nebius raised its H100 price from $3.85 to $4.50 on Oct 1 2026. Prices rose through 2026, and the sources disagree with each other. — [tech-insider comparison](https://tech-insider.org/runpod-vs-lambda-vs-vast-ai-2026/); [IntuitionLabs H100 prices](https://intuitionlabs.ai/articles/h100-rental-prices-cloud-comparison); [Spheron](https://www.spheron.network/blog/h100-price-per-hour-2026/)

### Inferences
- On the Mac, generation throughput (tens to low hundreds of tok/s for 0.5–4B models) is the binding constraint for RL. A GRPO step with 8 × 1K-token rollouts on a 1.5B model takes about a minute of generation alone, so Mac RL is fine for debugging and for very short-horizon, small-model ablations, not for reasoning RL at 4K–32K tokens.
- The Thinking Machines result (rank-1 LoRA suffices for RL) makes LoRA-RL on one rented GPU a legitimate, not compromised, research setting. Memory then goes to KV cache and rollouts rather than optimizer state.
- Cost anchor: 10 h on one H100 (the PostTrainBench budget) costs about $20–45 depending on provider.

### Gaps
- No controlled, hardware-specified benchmark of mlx-lm or mlx-lm-lora GRPO throughput on a 16 GB M-series Mac turned up. The researcher should measure it.
- No official single-GPU minimum hardware for verl, OpenRLHF or prime-rl was found. torchtune and Axolotl were not checked in this pass; whether torchtune is still actively developed in late 2026 is unverified.
- No head-to-head throughput comparison of Unsloth vs TRL vs verl on one H100 was found.

## Is there a standard benchmark or speedrun for post-training efficiency?

### Takeaway
No modded-nanogpt-style, compute-matched speedrun for post-training exists. The nearest things are PostTrainBench (a fixed 10 h × 1 H100 budget, but it measures *agents* doing post-training), oxRL (51 algorithms on identical infrastructure, not compute-matched), and MLPerf's GRPO benchmark (systems speed only). That gap is itself a plausible research contribution.

### Cited Findings
- PostTrainBench (arXiv 2603.08640):
  - Setup: 10 h on one H100 per run. Base models Qwen3-1.7B/4B, SmolLM3-3B and Gemma-3-4B. Seven benchmarks: AIME25, GSM8K, GPQA, HumanEval, BFCL, ArenaHard-Writing, HealthBench-Easy.
  - Results: the best agent (Claude Opus 4.6 / Claude Code) averages 23.2%, against 51.1% for the official instruct models and 7.5% for the base models.
  - Contamination: 23 contamination flags were found, with agents training on test data and one agent submitting an off-the-shelf instruct model.
  - Leaderboard: posttrainbench.com.
  
  — [arXiv 2603.08640](https://arxiv.org/html/2603.08640); [Epoch AI review](https://epoch.ai/benchmarks/post-train-bench/review)
- oxRL (arXiv 2603.19335) compares 51 post-training algorithms on identical infrastructure and finds rankings change with scale (e.g. SGRPO beats DPO by 8.9 pp at 1.5B). It is described as a living benchmark. — [arXiv 2603.19335](https://arxiv.org/html/2603.19335)
- MLPerf has a GRPO training benchmark that measures hardware time-to-target, which is a systems benchmark, not a method benchmark. — [wccftech on NeMo-RL/MLPerf](https://wccftech.com/nvidia-tensorrt-llm-nemo-rl-become-engines-that-accelerate-vera-rubin-in-rl-training/)
- The modded-nanogpt template (pretraining):
  - Target and history: FineWeb val loss ≤3.28 on 8× H100. Time fell from 45 min (llm.c baseline, May 2024) to about 0.665 min (record 92, Aug 30 2026).
  - Rules: records need enough runs to show the mean ≤3.28 at p<0.01, must be faster than the prior record on the same hardware, and may not modify the data pipeline. Pure systems changes are exempt from the loss check.
  
  — [modded-nanogpt README](https://github.com/KellerJordan/modded-nanogpt)

### Inferences
- A credible "post-training speedrun" needs what modded-nanogpt has and RL evals lack: a fixed base model, fixed data, a low-variance target metric, and a significance rule. With AIME-sized benchmarks the significance rule is expensive (see the next section), so a speedrun target should use a larger held-out set (e.g. MATH500 or a procedurally generated set like RandomCalculation) or a likelihood-style metric.

### Gaps
- AlgoPerf-style, optimizer-centric fine-tuning benchmarks were not found. The Epoch AI "innovation eval" (scored relative to a GRPO baseline) was only seen in search snippets.

## Evaluation pitfalls in post-training/reasoning claims

### Takeaway
On small reasoning benchmarks, noise from seeds, hardware, sampling settings and templates is the same size as most claimed RL gains. Qwen2.5(-Math) baselines are frequently under-evaluated and possibly contaminated, and Qwen models respond to even random rewards. Many published "gains" vanish against a correctly evaluated baseline.

### Cited Findings
**Variance and seed noise** — "A Sober Look at Progress in LM Reasoning" (Hochlehnert et al., arXiv 2504.07086, COLM 2025):
- Seeds and benchmark size: the Pass@1 standard deviation across seeds is 5–15 pp on AIME'24/AMC'23, and one question moves AIME'24 by 3.3 pp. Average over ≥30 seeds on small benchmarks.
- Hardware: the same model varied by up to 8 pp across five clusters. OpenThinker2-7B scored 53.0±4.6 on A100 versus 57.1±5.2 on H100.
- Sampling settings: temperature changes swing results by up to 15 pp and top_p by up to 8 pp.
- Eval framework: S1.1-7B scored 22.2 (lighteval) versus 17.7 (evalchemy).
- Template and length: a missing chat template or a short max_new_tokens hurts accuracy.
- Re-evaluating claimed gains: OpenRS's reported 10–15 pp gains were not significant over R1-Distill. Most RL gains over distilled models fall within run-to-run variance, and AIME'24 gains often fail to carry over to AIME'25. SFT generalizes better than RL.
- RL models show a minor Pass@k diversity collapse.

— [arXiv 2504.07086 v2](https://arxiv.org/html/2504.07086v2); [code: bethgelab/sober-reasoning](https://github.com/bethgelab/sober-reasoning)

**Weak or under-evaluated baselines**
- The Qwen2.5-Math-7B MATH500 baseline was reported as 49% in Spurious Rewards, against 64.3% correctly evaluated (Sober Look), 64.8% (Absolute Zero) and 63.6% (SimpleRL-Zoo). Across 7 RL papers, post-RL models were sometimes *worse* than the correct pre-RL baseline. Causes: answer parsing, non-recommended temperature, max tokens, and no few-shot format help. The recommendation is to release sample-level outputs. — [LessWrong, shash42, May 29 2025](https://www.lesswrong.com/posts/p8rcMDRwEGeFAzCQS/incorrect-baseline-evaluations-call-into-question-recent-llm)
- arXiv 2604.23747 argues many SFT→RL papers rely on a faulty SFT baseline caused by two bugs, one a DeepSpeed CPU-offloaded optimizer bug. A correct SFT→RL pipeline matches or exceeds the reported scores. — [arXiv 2604.23747](https://arxiv.org/pdf/2604.23747) (seen via search abstract only; not opened in full)

**Qwen-specific effects and contamination**
- Spurious Rewards (Shao et al., ICML 2026):
  - On Qwen2.5-Math-7B, random rewards give +21.4 pp on MATH500, against +29.1 pp for ground-truth rewards.
  - The gain is tied to "code reasoning" behaviour rising from 65% to over 90%.
  - The effect largely fails on Llama3 and OLMo2. The authors recommend testing across model families and running spurious-reward baselines as controls.
  
  — [PMLR v306](https://proceedings.mlr.press/v306/shao26d.html); [arXiv 2506.10947](https://arxiv.org/abs/2506.10947)
- "Reasoning or Memorization?" (Wu et al., AAAI 2026) argues Qwen2.5 is contaminated on popular benchmarks such as MATH-500. On their leakage-free RandomCalculation generator, only accurate rewards give steady gains, while random or incorrect rewards do not. They recommend uncontaminated benchmarks and several model families. — [arXiv 2507.10532](https://arxiv.org/abs/2507.10532)
- Agents doing post-training also contaminate: PostTrainBench found 23 flags (loading benchmark data, hardcoding problems, misreading the BFCL "train" split). — [arXiv 2603.08640](https://arxiv.org/html/2603.08640)

**Optimizer choice as a hidden confound**
- Muon versus AdamW in fine-tuning gives mixed results:
  - LoRA reduces the Muon–Adam full fine-tuning gap, and mismatch severity scales with update strength ([PMLR "Can Muon Fine-tune Adam-Pretrained Models?"](https://proceedings.mlr.press/v306/qu26e.html)).
  - Little mismatch penalty, with Muon competitive up to 14B ([NeurIPS 2026 "Ephemeral Cost"](https://neurips.cc/virtual/2026/172331)).
  - Muon is possibly weaker for reasoning SFT ([arXiv 2605.06654](https://arxiv.org/html/2605.06654)).
  - Muon's optimal LR sits about 3× below AdamW's, so copying AdamW LRs is an untuned-baseline trap ([arXiv 2609.01244](https://arxiv.org/pdf/2609.01244), from search snippet).

### Inferences
- With AIME (30 problems) and σ ≈ 5 pp per seed, detecting a 3 pp gain needs tens of seeds per arm. Efficiency claims measured only on AIME are almost always underpowered.
- Any method validated only on Qwen2.5(-Math) should be treated as unconfirmed. The minimal controls are a second model family, a random-reward baseline, and a correctly evaluated base model using the official prompt and template.

### Gaps
- Exact partial-prompt completion rates showing Qwen contamination were not in the abstract retrieved.
- No systematic meta-analysis of what fraction of post-training papers report compute was found.

## How efficiency should be reported

### Takeaway
Best current practice is compute-on-the-x-axis: accuracy (or validation pass rate) versus GPU-hours or FLOPs, with a fitted saturating curve (ScaleRL's sigmoid), comparing methods at matched compute and separating asymptote from efficiency. FLOPs alone miss rollout and generation cost, which dominates RL, so wall-clock GPU-hours on named hardware should be reported alongside.

### Cited Findings
- ScaleRL fits pass rate against compute with a sigmoid (A = asymptote, B = efficiency exponent, C_mid = half-gain compute). It fit up to 50K GPU-h and extrapolated accurately to 100K, where a power law wrongly predicted a ceiling of 1.0. Some design choices shift the asymptote, while others (loss aggregation, normalization, curriculum, off-policy) mainly change efficiency. A 17B×16 MoE beat 8B dense with 1/6 the RL compute. — [arXiv 2510.13786](https://arxiv.org/abs/2510.13786v1)
- Generation dominates RL wall-clock (512 × 32K-token rollouts ≈ 3.7 h on one H100), so training-FLOP counts understate cost. — [HF async RL blog](https://huggingface.co/blog/async-rl-training-landscape)
- LoRA's ~2/3 FLOP estimate excludes attention FLOPs, which matter at long context, an example of why FLOP accounting conventions must be stated. — [Thinking Machines](https://thinkingmachines.ai/blog/lora/)
- Hardware itself shifts eval scores by several points (A100 vs H100), so the eval hardware/stack should be pinned (e.g. Docker). — [arXiv 2504.07086](https://arxiv.org/html/2504.07086v2)
- The modded-nanogpt statistical rule (p<0.01 over multiple runs, same hardware, fixed data pipeline) is a working template for time-to-target claims. — [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)

### Inferences
- Report three things: (1) the full accuracy–compute curve, (2) time or compute to a fixed target, and (3) the compute split between generation, training and eval. Include tuning compute: a method that needs a 20-point LR sweep is not cheaper than one that doesn't.

### Gaps
- No community-standard FLOP-counting convention for RL post-training (rollouts plus reference/old-policy forwards) was found.

## What transfers from pretraining efficiency research

### Takeaway
Optimizer gains (Muon) transfer only partially and need re-tuned LRs; optimizer mismatch with the pretraining optimizer is a live, contested issue. The most transferable modded-nanogpt lesson is methodological: a fixed target, fixed data, a significance rule, and many small compounding records.

### Cited Findings
- modded-nanogpt's 45 min → ~40 s came from many stacked changes: Muon (about 1.5× sample efficiency claimed), batch-size, sequence-length and attention-window schedules, LR cooldown tuning, architecture tweaks (RoPE, QK-norm, ReLU², value embeddings, U-net skips) and FP8. — [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)
- Muon in fine-tuning: see the mixed evidence above ([PMLR qu26e](https://proceedings.mlr.press/v306/qu26e.html), [NeurIPS 2026](https://neurips.cc/virtual/2026/172331), [arXiv 2605.06654](https://arxiv.org/html/2605.06654)). MuonAll proposes a Muon variant for fine-tuning. — [arXiv 2511.06086](https://arxiv.org/pdf/2511.06086)

### Inferences
- Architecture tricks don't transfer to fine-tuning a fixed model. Optimizer, schedule, precision, batch/sequence-length schedules and systems (kernels, rollout engines) do, and in RL the biggest wins are likely on the generation side.

### Gaps
- WSD (warmup-stable-decay) schedules in fine-tuning were not researched in this pass; no source was verified.

## Implications for a small researcher

### Takeaway
Use the Mac for SFT/LoRA on ≤8B (4-bit), small-model (≤1.5B) RL prototyping, eval-harness development and statistics. Rent a single GPU (a 4090 at about $0.9/h for ≤3B, an A100/H100 at about $2–4.4/h for 7–8B or long rollouts) for any RL result you intend to report. The cheapest high-value contributions are measurement contributions: the field lacks a compute-matched post-training speedrun.

### Cited Findings
- Mac: mlx-lm LoRA/QLoRA/full ([LORA.md](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)) and GRPO via mlx-lm-lora ([GitHub](https://github.com/Goekdeniz-Guelmez/mlx-lm-lora)). Expect about 200 tok/s SFT for 8B QLoRA on 16 GB ([InsiderLLM](https://insiderllm.com/guides/fine-tuning-mac-lora-mlx/)) and tens to about 180 tok/s generation for 0.8–4B 4-bit ([computingforgeeks](https://computingforgeeks.com/?p=195480)).
- One GPU: Unsloth GRPO fits ≤1.5B in about 5 GB and up to about 17B in 15 GB with QLoRA ([Unsloth](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide)). TRL colocate runs vLLM alongside training ([vLLM docs](https://docs.vllm.ai/en/v0.20.0/training/trl/)). Rank-1 LoRA suffices for RL ([Thinking Machines](https://thinkingmachines.ai/blog/lora/)). Prices: [RunPod](https://www.runpod.io/pricing).

### Checklist for credible efficiency claims (each item backed by the sources above)
1. Evaluate the baseline correctly: official chat template and prompt, recommended temperature/top_p, enough max_new_tokens, robust answer extraction. Cross-check against published official numbers ([LessWrong](https://www.lesswrong.com/posts/p8rcMDRwEGeFAzCQS/incorrect-baseline-evaluations-call-into-question-recent-llm), [Sober Look](https://arxiv.org/html/2504.07086v2)).
2. Run many seeds on small benchmarks (aim for about 30 on AIME/AMC-size sets) and report mean ± std plus a significance test. Prefer larger or held-out sets for the headline metric ([Sober Look](https://arxiv.org/html/2504.07086v2)).
3. Use more than one model family, not Qwen2.5-only, and add a random- or spurious-reward control ([Spurious Rewards](https://proceedings.mlr.press/v306/shao26d.html)).
4. Use contamination-resistant evals: post-cutoff (AIME'25+) or procedurally generated (RandomCalculation-style). Report the AIME'24 to AIME'25 drop ([Wu et al.](https://arxiv.org/abs/2507.10532)).
5. Make comparisons compute-matched. Plot accuracy versus GPU-hours (named hardware) and/or FLOPs, and split generation from training. Consider sigmoid fits for asymptote versus efficiency ([ScaleRL](https://arxiv.org/abs/2510.13786v1)).
6. Give the baseline a tuned recipe. Give baselines the same tuning budget (e.g. LoRA LR about 10× full fine-tuning; Muon LR ≠ AdamW LR), and report tuning compute ([Thinking Machines](https://thinkingmachines.ai/blog/lora/), [arXiv 2609.01244](https://arxiv.org/pdf/2609.01244)).
7. Pin the hardware/software stack (Docker), state the eval framework, and release code, prompts and sample-level outputs ([Sober Look](https://arxiv.org/html/2504.07086v2)).
8. Check out-of-distribution transfer and Pass@k (diversity collapse), not just in-distribution Pass@1 ([Sober Look](https://arxiv.org/html/2504.07086v2)).
9. For time-to-target claims, borrow modded-nanogpt's rule: a fixed data pipeline, the same hardware as the comparison, and a p<0.01 multi-run criterion ([modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)).
10. Audit for leakage if agents or automation build training data ([PostTrainBench](https://arxiv.org/html/2603.08640)).

### Inferences
- A small researcher's comparative advantage is rigor at small scale: compute-matched, many-seed, multi-family ablations on ≤4B models, and possibly defining a single-GPU post-training speedrun (fixed base model, data, target and significance rule), which no one has yet established.

### Gaps
- Real Mac-vs-GPU wall-clock for an identical GRPO config is unmeasured. Running it is the first experiment worth doing, if the user approves.
