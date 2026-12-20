# Data efficiency and distillation in LLM post-training (SFT, instruction tuning, reasoning fine-tuning), as of late 2026

Scope note: about 16 tool calls of web research, December 2026. Each claim is tagged with how deeply its source was checked. "Verified" means the arXiv abstract page or the primary blog was opened. Claims taken from search-result summaries are marked "(search summary)". Anything not checked is listed under Gaps.

## 1. "Less is more" results (LIMA, s1, LIMO and later): do they replicate, and on which base models?

### Takeaway
The small-data results are real but conditional. Every headline result started from a strong, already-capable model: LLaMA-65B for LIMA, and Qwen2.5-32B-*Instruct* for both s1 and LIMO. The LIMO authors' own evidence is that the base model decides the outcome. Small models (3B or less) and base models gain much less from long-CoT distillation. At scale, data quantity still wins: OpenThoughts used 1.2M examples to reach the best open-data results. The best summary is that a curated ~1k set unlocks what pretraining already put in a strong model; it is not a general rule about data efficiency.

### Cited Findings
- **LIMA** (Zhou et al., 2023): 1,000 curated prompt–response pairs, SFT on LLaMA-65B with no RL and no preference modelling. In human preference tests LIMA was equivalent to or preferred over GPT-4 in 43% of cases, Bard in 58% and DaVinci003 in 65%. The abstract claims that "almost all knowledge in LLMs is learned during pretraining." Verified — [arXiv 2305.11206](https://arxiv.org/abs/2305.11206)
- **s1** (Muennighoff et al., 2025): 1,000 questions with reasoning traces (s1K), chosen by difficulty, diversity and quality, used to SFT Qwen2.5-32B-Instruct. With budget forcing, s1-32B rises from 50% to 57% on AIME24 and beats o1-preview by up to 27% on MATH and AIME24. Verified — [arXiv 2501.19393](https://arxiv.org/abs/2501.19393)
- In s1's own ablations, choosing the 1k at random, by longest trace, or by diversity alone did significantly worse, roughly a 30% drop on AIME24 (search summary of the s1 PDF) — [s1 PDF](https://arxiv.org/pdf/2501.19393)
- **LIMO** (2025): 817 curated examples on Qwen2.5-32B-Instruct gave 63.3% on AIME and 95.6% on MATH. The authors compared Qwen1.5-32B-Chat with Qwen2.5-32B-Instruct and found the pretrained model "dramatically" changes the result, which they read as support for the claim that pretrained knowledge is the precondition (search summary) — [arXiv 2502.03387](https://arxiv.org/abs/2502.03387)
- **Learnability gap** (Li et al., ACL Findings 2025): small models (3B parameters or less) do not reliably gain from long CoT or from distilling large teachers. They learn better from short CoT or from smaller teachers, and small *base* models show a bigger gap than instruct models. "Mix Distillation" of long and short CoT closes part of the gap. Tested on MATH with 10 Qwen and Llama students (search summary) — [arXiv 2502.12143](https://arxiv.org/abs/2502.12143), [ACL Anthology](https://aclanthology.org/2025.findings-acl.1301)
- **Quantity at scale:** OpenThoughts (Guha et al., 2025) ran more than 1,000 controlled pipeline experiments and scaled to 1.2M examples (OpenThoughts3) with QwQ-32B as teacher. OpenThoughts3-7B scored 53% on AIME25, 51% on LiveCodeBench and 54% on GPQA-D, which is +15.3, +17.2 and +20.5 points over DeepSeek-R1-Distill-Qwen-7B. OpenThinker2-32B, trained on 1M examples, matched R1-Distill-32B. Verified — [arXiv 2506.04178](https://arxiv.org/abs/2506.04178)
- Thinking Machines' SFT baseline scales log-linearly: 400K OpenThoughts-3 examples gave about 60% on AIME'24 for Qwen3-8B-Base, and the extrapolated 2M examples give about 70%. Verified — [Thinking Machines, On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)

### Inferences
- "1k is enough" and "1M is better" are compatible. The first measures how fast a strong instruct model is *elicited* into a format; the second measures *capability transfer* into a weaker or base model. When reading any less-is-more paper, check which base model it used before believing it generalises.
- For a 16 GB Mac (roughly 0.5–4B models at most), the learnability-gap result applies directly. Small-data long-CoT SFT is the regime where curated small sets are least reliable, and where trace length and complexity matching (Mix Distillation) matters more than raw curation.

### Gaps
- I found no independent replication of s1K or LIMO on a *base* (non-instruct) model of 7B or less with the full eval suite. A search for one turned up only a 3B-base study of "recoverability," which reported very high checkpoint-to-checkpoint variance for small-data runs (search summary, source not opened).
- I could not verify the LIMO-v2 dataset details or numbers.
- I did not check the paper that coined the "Superficial Alignment Hypothesis" (the LIMA abstract does not use the term), or critiques of LIMA's evaluation.

## 2. Data selection for SFT: quality, diversity and difficulty scoring, influence and gradient methods (LESS), perplexity and IFD, deduplication, versus random

### Takeaway
Under careful baselines and at scale, random selection is very hard to beat. Qwen-team authors found that "nearly all" self-scoring methods failed to clearly beat random sampling on 2M-scale pools, and that diversity matters more than per-example quality. Selection pays off mainly in two regimes: very small budgets (s1-style 1k) and *targeted* selection for a known downstream task (LESS). Gains reported in 2026 papers are small: about +1.5 points over random.

### Cited Findings
- **Random at scale** (Xia, Yu, Dang, Yang, …, Lin, Qwen/Alibaba, 2024): they replicated self-scoring selection methods on 2M-example pools and found that "nearly all methods struggled to significantly outperform random selection." Diversity mattered more than quality. Filtering by token length (keeping longer examples) gave stable gains, especially for long-text data and weaker bases such as Llama3. Verified — [arXiv 2410.09335](https://arxiv.org/abs/2410.09335)
- **LESS** (Xia, Malladi, Gururangan, Arora, Chen; ICML 2024): selects data by gradient similarity to a target task using low-dimensional gradient features stored in a reusable datastore. Training on a LESS-selected 5% "can often outperform training on the full dataset," and data selected with small models transfers to larger models and other families. The abstract gives no compute cost for selection. Verified — [arXiv 2402.04333](https://arxiv.org/abs/2402.04333)
- **NaturalThoughts** (2025): compared diversity- and difficulty-based selection of reasoning traces against random sampling and found random to be a strong baseline that improves steadily with scale (search summary) — [arXiv 2507.01921](https://arxiv.org/abs/2507.01921)
- **Skill-aware selection** (arXiv 2601.10109, listed as ACL 2026): 1,000 examples chosen from a 100K teacher-trace corpus beat random SFT by +1.6 points (Qwen3-4B) and +1.4 points (Qwen3-8B) averaged over five math benchmarks. Some per-setting gains are only about +0.5 (search summary) — [arXiv 2601.10109](https://arxiv.org/html/2601.10109)
- **Use negatives rather than discard them:** REDI (2025) reuses incorrect teacher traces as a negative signal in an offline setting and reports better data efficiency than positive-only SFT (search summary) — [arXiv 2505.24850](https://arxiv.org/abs/2505.24850)
- s1's 1k-scale ablation is the counterpoint: random 1k did about 30% worse on AIME24 than curated 1k (search summary) — [s1 PDF](https://arxiv.org/pdf/2501.19393)

### Inferences
- Rule of thumb: selection's advantage over random shrinks as the budget fraction grows. At 1k from 59k it is large; at large fractions of a 2M pool it is about zero.
- Selection cost is rarely reported against training cost. LESS needs per-example gradients, and IFD/perplexity methods need a forward pass over the full pool. When the subset is a large fraction of the pool, selection can cost as much as the training it saves. A compute-matched comparison ("selection FLOPs plus training FLOPs" versus "random plus more training") is mostly missing from the literature.

### Gaps
- I did not open the IFD ("From Quantity to Quality," arXiv 2308.12032) or deduplication / semantic-dedup papers, so I have no verified numbers for them.
- I found no verified figure for LESS's selection compute (GPU-hours for the gradient datastore).
- The broad claim that "diversity beats quality" rests mainly on 2410.09335. I did not verify whether Tulu 3 or OLMo reports confirm it.

## 3. Distillation: SFT on teacher traces vs logit distillation vs on-policy distillation; measured compute savings vs RL

### Takeaway
On-policy distillation (the student samples, the teacher scores each token by reverse KL) has the strongest compute-efficiency evidence of anything in this survey. The Qwen3 report (as cited by Thinking Machines) gets 74.4% on AIME'24 for about 1,800 GPU-hours, versus 67.6% for about 17,920 GPU-hours of RL, roughly one tenth of the cost. Thinking Machines measured a 9–30x saving over continued SFT. Off-policy SFT on teacher traces is still the standard cheap first stage, and on-policy distillation is a cheap second stage that replaces or reduces RL for students below a stronger teacher.

### Cited Findings
- **Thinking Machines, "On-Policy Distillation"** (Kevin Lu et al., 27 Oct 2025): per-token reverse KL(student‖teacher) on student samples, with discount 0. The teacher needs only one forward pass of log-probs and no reward model. They argue RL conveys about O(1) bits per episode while distillation conveys about O(N) bits for N tokens. Verified — [thinkingmachines.ai](https://thinkingmachines.ai/blog/on-policy-distillation/)
  - Qwen3 numbers as quoted in the post: off-policy distillation gave 55.0% on AIME'24; adding RL gave 67.6% at 17,920 GPU-hours; adding on-policy distillation instead gave 74.4% at about 1,800 GPU-hours. GPQA-D was 55.6%, 61.3% and 63.3% respectively.
  - Own runs (Qwen3-8B-Base student): starting from SFT-400K at about 60% on AIME'24, on-policy distillation reached about 70% in about 150 steps (about 77K prompts, 4 samples each). RL at similar compute reached 68%. Compared with extending SFT to 2M examples: 9x cheaper if the SFT data already exists, about 18x in GPU-hours, and about 30x counting teacher sampling. In FLOPs: on-policy distillation used 8.4e19 teacher FLOPs and 8.2e19 student FLOPs, against 3.4e21 and 1.5e21 for SFT-2M.
  - Self-distillation from an RL-trained LoRA teacher recovered the teacher's AIME score in under 10 gradient steps, against about 70 for RL. The post calls this 50–100x compute efficiency.
  - At LoRA rank 32, the gap to full fine-tuning was 13% after SFT but only 6% after on-policy distillation.
  - Update (June 2026): the post's Tinker recipes moved to Qwen3.5-9B-Base as student and Qwen3.5-9B as teacher.
- **Qwen3 technical report:** the abstract says that using flagship-model knowledge "significantly reduce[s] the computational resources required to build smaller-scale models." The 1/10 GPU-hour figure is in the report body, which I did not open; the figure above is as quoted by Thinking Machines. Partially verified — [arXiv 2505.09388](https://arxiv.org/abs/2505.09388)
- **DeepSeek-R1:** the supplementary material says strong reasoning "can be transferred to smaller models." The SFT set in Table 5 totals 804,745 samples (about 800K). Verified on the HTML page — [arXiv 2501.12948](https://arxiv.org/html/2501.12948)
- **Students can be over-taught:** small students learn better from smaller teachers or shorter CoT (the learnability gap above) — [arXiv 2502.12143](https://arxiv.org/abs/2502.12143)

### Inferences
- Rough cost ranking per unit of capability gained, for a student weaker than an available teacher: on-policy distillation is cheapest, then off-policy SFT on existing traces, then RL. RL keeps its place where no stronger teacher exists, or for pushing past the teacher.
- On-policy distillation needs teacher log-probs on student samples, so teacher and student must share a tokenizer (or need cross-tokenizer alignment), and you must be able to serve the teacher. On a 16 GB Mac this means a small teacher, such as a 4–9B model quantized, or teacher log-probs precomputed on a rented GPU. Precomputing breaks on-policyness unless it is redone every round.

### Gaps
- I did not open GKD (Agarwal et al., arXiv 2306.13649) or MiniLLM (reverse-KL distillation) to verify their numbers. The method lineage behind on-policy distillation is known, but its numbers are unchecked here.
- I could not extract DeepSeek-R1's "Distillation vs RL" comparison (RL-trained Qwen-32B vs Distill-Qwen-32B on AIME, MATH-500 and GPQA). That appendix was beyond the fetched page text.
- I found no verified head-to-head of logit-level (full-vocabulary KL) distillation against sequence-level SFT on traces for reasoning at matched compute.

## 4. Synthetic data generation pipelines, their efficiency, and model collapse

### Takeaway
Distillation-style pipelines are the main source of post-training data. Their efficiency gains come from per-step ablations (OpenThoughts' 1,000+ experiments), not from a single trick. Model collapse is a real risk when models train recursively on their own output with *replacement*. Accumulating synthetic data alongside the real data prevents divergence, and a modest amount of synthetic data helps when real data is scarce. Ordinary teacher-to-student distillation does not create the recursive-replacement loop the collapse papers study.

### Cited Findings
- OpenThoughts: more than 1,000 controlled experiments over the generation pipeline, ending at 1.2M examples with QwQ-32B as teacher. Verified — [arXiv 2506.04178](https://arxiv.org/abs/2506.04178)
- Gerstgrasser et al. (2024): replacing real data with each generation's synthetic output caused collapse for all models and datasets tested; accumulating data avoided it, with a finite bound on test error independent of the number of iterations (search summary) — [arXiv 2404.01413](https://arxiv.org/abs/2404.01413)
- Kazdan et al., "Collapse or Thrive?" (v4, March 2025): confirmed the replace-versus-accumulate contrast in three new settings. Under a fixed compute budget, loss is higher than with accumulation but plateaus. When real data is scarce, some synthetic data lowers test loss; when real data is plentiful it can raise it (search summary) — [arXiv 2410.16713](https://arxiv.org/abs/2410.16713)

### Inferences
- In practice the risk is narrower than "collapse": it is loss of diversity and errors inherited from a single teacher. This links back to the finding that diversity matters more than quality.

### Gaps
- I did not verify the Shumailov et al. Nature (2024) collapse paper or Tulu 3's synthetic persona-data pipeline. I have no verified cost-per-example figures for synthetic pipelines.

## 5. Catastrophic forgetting during fine-tuning and cheap mitigations

### Takeaway
The best-supported account of forgetting is now distributional. How much a model forgets tracks how far it moves from the base model, measured as KL on the new task's distribution. On-policy methods (RL, on-policy distillation, self-distillation) forget less because their updates are implicitly KL-minimal. The cheap mitigations with evidence are: on-policy (self-)distillation, mixing in about 30% general chat data, and a distillation pass afterwards to recover chat ability.

### Cited Findings
- **RL's Razor** (Shenfeld, Pari, Agrawal, MIT; NeurIPS 2025 workshops / ICLR 2026): at equal new-task accuracy, RL forgets less than SFT. Forgetting is predicted by KL(fine-tuned‖base) on the new task. An "oracle SFT" built to minimize KL at perfect accuracy forgot even less than RL, so the effect comes from KL minimization, not from RL itself (search summary) — [arXiv 2509.04259](https://arxiv.org/abs/2509.04259)
- **Self-Distillation Fine-Tuning (SDFT)** (Shenfeld, Damani, Hübotter, Agrawal; arXiv Jan 2026; ICML 2026, PMLR 306): the model conditioned in-context on a demonstration acts as its own teacher, which turns demonstrations into on-policy targets without a reward. It beats SFT on new-task accuracy while reducing forgetting, in both skill-learning and knowledge-acquisition settings (search summary) — [arXiv 2601.19897](https://arxiv.org/abs/2601.19897), [PMLR](https://proceedings.mlr.press/v306/shenfeld26a.html)
- **Thinking Machines personalization experiment** (Qwen3-8B), Internal-QA / IF-eval scores: baseline 18% / 85%; mid-training on 100% documents 43% / 45%; on 70% documents plus 30% chat 36% / 79%; then on-policy distillation 41% / 83%. No data mix fully kept IF-eval, and self-SFT on the model's own samples degraded IF-eval at every practical nonzero learning rate. Verified — [thinkingmachines.ai](https://thinkingmachines.ai/blog/on-policy-distillation/)

### Inferences
- A cheap, testable recipe for a small model: SFT for the new skill, then a short on-policy distillation from the pre-SFT checkpoint (or the model's own in-context self) on general prompts. This needs only forward passes from the teacher.
- KL-to-base on the new task is a cheap *predictor* of forgetting and could be used to stop early or choose hyperparameters without running full forgetting evals.

### Gaps
- I did not verify "LoRA Learns Less and Forgets Less" (Biderman et al., 2024, arXiv 2405.09673) or "SFT memorizes, RL generalizes" (2025). Both are relevant to whether LoRA is a forgetting mitigation, but I did not check them here.
- I did not check replay or regularization baselines (EWC-style, model merging or weight interpolation such as WiSE-FT) for numbers.

## 6. Open problems named in recent work

### Takeaway
The recurring open problems are: why random is so hard to beat at scale (and how to charge selection its full compute cost); how to match teacher and trace complexity to small students; whether on-policy distillation can replace RL beyond math and code; and turning the KL account of forgetting into a training rule.

### Cited Findings
- Selection methods fail to beat random at 2M scale, and diversity beats quality — [arXiv 2410.09335](https://arxiv.org/abs/2410.09335)
- The small-model learnability gap and teacher–student mismatch remain open; Mix Distillation is a partial fix — [arXiv 2502.12143](https://arxiv.org/abs/2502.12143)
- Forgetting is explained by KL shift; the paper proposes designing algorithms that explicitly minimize KL — [arXiv 2509.04259](https://arxiv.org/abs/2509.04259)
- No data mix fully preserved instruction following during knowledge mid-training; distillation recovered most of it but not all — [Thinking Machines](https://thinkingmachines.ai/blog/on-policy-distillation/)
- Synthetic data helps when real data is scarce and can hurt when it is plentiful; where the crossover lies is not characterized — [arXiv 2410.16713](https://arxiv.org/abs/2410.16713)

### Inferences — Open questions tractable on modest compute (16 GB Apple-silicon Mac plus occasional single rented GPU)
1. **Compute-matched selection versus random at small scale.** For 0.5–3B students, compare IFD, perplexity, LESS-lite and diversity selection against random with *selection FLOPs counted*. The literature rarely does this, and small models make full sweeps affordable.
2. **Teacher and trace-complexity matching for small students.** Sweep teacher size (for example a 1.5B/7B/32B family with a shared tokenizer) and CoT length against student size. This extends the learnability-gap result and needs only SFT on 1–10K examples.
3. **On-policy distillation on a budget.** Run reverse-KL distillation with a small teacher (3–9B, quantized or served on a single rented GPU) and a 0.5–1.5B student. Measure steps-to-target against SFT and GRPO, and test whether the ~10x figure holds at small scale and outside math.
4. **KL-to-base as a cheap forgetting predictor and early-stopping rule.** Log KL on new-task prompts during SFT and check how well it predicts drops on IFEval or MMLU across learning rates, LoRA ranks and data mixes.
5. **Small-scale replication of the less-is-more results on base models.** Run s1K and LIMO-style 1k SFT on small *base* versus *instruct* checkpoints from the same family, with multiple seeds. Checkpoint variance is reportedly high, so careful seeds and error bars are themselves a contribution.
6. **Negative traces (REDI-style) versus discarding them,** at matched example counts on a small model.

### Gaps
- I did not systematically collect each paper's own "limitations / future work" lists; the open problems above are drawn from the stated findings.
- Coverage of late-2026 work (July to December 2026) is thin. Searches surfaced few 2026 papers beyond SDFT and skill-aware selection, so recent developments may be missing.
