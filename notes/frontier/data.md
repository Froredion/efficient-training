# Frontier data efficiency: what holds with scale, and what a small lab can test

Date: 2026-12-23. This builds on `notes/directions/03-data.md` and `notes/directions/00-algorithmic-progress.md` and does not repeat them. Read those for the curation, distillation and "infinite compute" tables. This note asks a narrower question: **which data-efficiency levers keep or grow their gain as models scale, in the regime frontier labs are entering (unique high-quality text running out)?** It then names small-scale scale-trend experiments whose answer a frontier lab would act on.

Tags: **[V]** means I opened the source page this session (abstract, HTML full text or dataset card) and the number is there. **[R]** means it came from a search snippet, a secondary write-up or memory. **(calc)** means my own arithmetic. Low-precision training is out of scope.

---

## 0. Bottom line

1. **The frontier regime is not the Slowrun regime.** Frontier runs use about 15–36T tokens. K2 used 15.5T [V](https://arxiv.org/html/2507.20534v2). Epoch puts the usable public stock at about 300T tokens (90% CI 100T–1000T) [R](https://epoch.ai/blog/will-we-run-out-of-data). A data-constrained frontier run therefore means **roughly 2–16 epochs at tens of tokens per parameter**. The headline "infinite compute" results (Kim 5.17x, Slowrun 5.5x, q0 12.9x) are measured at **under 1 token per parameter and 16–256 epochs**. A 1.4B model trained on 200M tokens sees 0.14 tokens per parameter (calc). Whether those gains carry over to the frontier regime is mostly **unmeasured**. That gap is the main opening.
2. **Repetition gets worse with scale at fixed data, and holds at fixed tokens per parameter.** With the corpus held fixed, the number of epochs a model tolerates falls from about 15 at 127M parameters to about 4 at 2B [V](https://arxiv.org/abs/2610.05591). The overfitting penalty grows superlinearly in N/U (fitted κ ≈ 1.35) [V](https://arxiv.org/html/2605.01640). But the critical epoch count "grows with the training budget per parameter but hardly with model size" [V](https://arxiv.org/abs/2610.05591). So **the right small-scale design fixes unique tokens per parameter (U/N) and epochs, then varies N.** Most published small-scale work fixes U instead, which mixes up model size with how scarce the data is.
3. **The levers whose gains grow with scale are objective and diversity levers, not curation:**
   - Multi-token prediction hurts at 0.3–0.6B parameters and helps at 6.7–13B [V](https://ar5iv.labs.arxiv.org/html/2404.19737).
   - Rewriting (REWIRE) gains +1.0, +1.3 and +2.5 points at 1B, 3B and 7B [V](https://arxiv.org/abs/2506.04689).
   - The point where diffusion overtakes AR arrives **earlier for larger models** [V](https://arxiv.org/abs/2511.03276).
   - Masked-input regularization gains grow from 72M to 664M parameters, at fixed U [V](https://arxiv.org/html/2606.06888).
4. **The levers that shrink or saturate with scale:**
   - How much synthetic data a model tolerates in its mix: "larger models are not as tolerant to a higher ratio synthetic data" [V](https://arxiv.org/html/2510.01631v1).
   - Distillation's advantage, which holds only up to a compute level set by student size [V](https://arxiv.org/abs/2502.08606). Its in-context-learning gains reverse at 1T tokens [V](https://arxiv.org/html/2509.01649v1).
   - Model-collapse risk: "larger models can amplify model collapse" [V](https://arxiv.org/abs/2410.04840).
5. **The three most promising unclaimed questions (section 4):**
   - **Q1.** How much a rephrased token is worth compared with a repeated and a fresh token, as a function of model size. This needs no generation cost, because FinePhrase ships four rephrasings per FineWeb-Edu document.
   - **Q2.** How the effective-data multiplier of the dual AR + masked-diffusion objective changes with model size at frontier-like repetition. Its authors say outright that they did not test this.
   - **Q3.** Whether the two kinds of diversity, rephrasing (data side) and corruption objectives (objective side), multiply or overlap, and whether that changes with size.

---

## 1. Established scale trends, with numbers

### 1.1 Repetition and data-constrained scaling laws

| Result | Numbers | Scale behaviour | Tag |
|---|---|---|---|
| Muennighoff et al. 2023 / JMLR 2025 | Up to 4 epochs ≈ unique data. R_D\* ≈ 15.4, so returns decay to about zero near 16 epochs | Fit up to 9B params and 900B tokens | [V](https://arxiv.org/abs/2305.16264) (from the 03 note) |
| Chai & Xiong, "What Is a Repeated Token Worth?" (Oct 2026) | Epochs tolerated on a fixed corpus: about 15 at 127M, about 4 at 2B. A repeat's cost depends on one variable: extra epochs divided by unique tokens per parameter. The trend **reverses when unique data grows with the model** | 127M–2B | [V](https://arxiv.org/abs/2610.05591) |
| Lovelace et al., "Prescriptive Scaling Laws for Data Constrained Training" (May 2026) | Chinchilla plus an overfitting penalty P·R_D^δ·(N/U_D^γ)^κ. Fitted δ ≈ 1.68 and κ ≈ 1.35 at weight decay 0.1. Weight decay 1.0 cuts the penalty coefficient by about 70% (0.023 → 0.007) but adds a single-epoch loss premium. Its break-even is about 3.2e18 FLOPs at U = 250M. The authors traced the disagreement with Muennighoff to a misfit Chinchilla baseline in that paper. Their stated caveat: they "cannot confirm that the fitted exponents hold at the frontier" | 15M–1B, up to 16 epochs, validated to about 5B | [V](https://arxiv.org/html/2605.01640) |
| Xu et al., masked-input regularization (MIR) and the SoftQ law (Jun–Dec 2026) | Optimal weight decay **rises with N and falls with U**: 0.4 at 72M up to 3.2 at 1.4B with 100M tokens, and 0.8 at 1.4B with 400M tokens. MIR is worth about 1.3x unique data | 72M–1.4B, 100–400M tokens, 16–64 epochs | [V](https://arxiv.org/html/2606.06888) |
| Wu et al., sparse training under repetition (ICML 2026) | Sparsity delays data saturation. Loss-optimal sparsity at fixed data is about 50% | ≤1.92B, extrapolated to 7.68B | [V](https://arxiv.org/abs/2606.01155) |

**What this means for the frontier.** Suppose a lab has U ≈ 30T good unique tokens and runs a 1T-total / ~40B-active MoE for 100–300T tokens. That is about 3–10 epochs. Chai & Xiong's single variable, epochs per unique tokens per parameter, places that run where a Mac-scale model sits when it is given the same U/N and the same epoch count. **That equivalence is what lets small experiments speak to the frontier**, provided they fix U/N instead of U. (Inference from [V] sources; MoE total-vs-active parameters complicates which N to use, see Risks.)

### 1.2 The "infinite compute, finite data" results: do they grow with scale?

- **Kim, Kotha, Liang, Hashimoto, ICLR 2026** [V](https://arxiv.org/html/2509.14786v1):
  - Ensembles give about 5x over the standard recipe and about 2x over the regularized recipe "at all tested token counts", 200M to 1.6B tokens.
  - The fitted data exponents (0.23–0.24) and asymptotes (1.89–1.96) are almost equal across recipes, so the **ratio is predicted to stay constant** as data grows.
  - The parameter-scaling exponent under heavy regularization is 1.02, against Chinchilla's 0.34.
  - **Verdict: holds** with data. But every point sits below 10 tokens per parameter, so the result says nothing yet about 20–200 tokens per parameter.
- **NanoGPT Slowrun** (100M tokens, compute free): the official page still lists 5.5x (March 2026). Press reports a 10x result from an ensemble of 1.8B models trained with chain distillation [R](https://fooqux.com/article/3644). The page says nothing about data budgets beyond 100M tokens [V](https://qlabs.sh/slowrun). **Verdict: no scale-trend evidence.**
- **q0** (1.8B on 100M tokens, about 12.9x cumulative) [V, 03 note](https://arxiv.org/abs/2606.03938). Same regime, same lack of evidence.
- **Self-distillation for data-scarce pretraining** (Lakha, Nayak, Liu, Kakade, Alvarez-Melis; ICML 2026) [V](https://icml.cc/virtual/2026/72331):
  - Helps "when data are scarcer than what Chinchilla prescribes"; tested at 8 scarcity levels and 2 model scales.
  - Beats weight decay and EMA. The page gives no numbers.
  - The abstract suggests larger models are more data-efficient despite overfitting more.

**Net:** the 5x-plus results are robust within their regime and **untested in the frontier regime.** Their main ingredients (ensembles, 16–30x weight decay) are tuned for extreme overparameterization. Xu's table shows optimal weight decay falling as U/N rises, so expect the multiplier to **shrink toward the frontier ratio**. That is a prediction, not a measurement.

### 1.3 Synthetic data and rephrasing

| Result | Numbers | Scale behaviour | Tag |
|---|---|---|---|
| Kimi K2 knowledge rephrasing | SimpleQA: raw wiki × 10 epochs 23.76; 1 rephrasing × 10 epochs 27.39; **10 rephrasings × 1 epoch 28.94**. Ablated on "an early checkpoint of K2" (size not stated). K2 total: 15.5T tokens | Used in production at the frontier | [V](https://arxiv.org/html/2507.20534v2) |
| REWIRE, "Recycling the Web" (Nguyen et al. 2025) | Rewrites low-quality documents. +1.0 / +1.3 / **+2.5** points (22 DCLM tasks) at 1B / 3B / 7B. The mix beats "2x web data" | **Grows** (3 points) | [V](https://arxiv.org/abs/2506.04689) |
| Kang et al., "Demystifying synthetic data" (EMNLP 2025) | Mixing about 1/3 rephrased data reaches the same loss 5–10x faster at large data budgets; rephrased-only gives no speedup. Best QA-rephrase ratio falls from about 50% to about 30% at larger configurations. "Larger models are not as tolerant to a higher ratio synthetic data as larger data budgets." Generators larger than 8B are no better | **Tolerated ratio shrinks** with N | [V](https://arxiv.org/html/2510.01631v1) |
| Niklaus et al., FinePhrase (COLM 2026) | Over 1T tokens generated. Structured formats (FAQ, table, math, tutorial) beat curated web. **Generators larger than 1B add nothing.** Generation is up to 30x cheaper | Generator size saturates at 1B | [V](https://arxiv.org/abs/2604.13977) |
| FinePhrase dataset card | 486.4B tokens from FineWeb-Edu `sample-350BT`. SmolLM2-1.7B-Instruct generator. 4 configs (faq / math / table / tutorial), so **each source document has up to 4 rephrasings, with the source text in the same row** | Artifact that enables Q1 | [V](https://huggingface.co/datasets/HuggingFaceFW/finephrase) |
| Nemotron-CC | 6.3T tokens (4.4T real + 1.9T synthetic). 8B at 15T tokens beats Llama 3.1 8B by +5 MMLU. Rephrasing is not isolated from the rest of the pipeline | Frontier-ish horizon | [R, search snippet](https://arxiv.org/abs/2412.02595) |
| SynthLLM (Qin et al. 2025) | Synthetic data follows a rectified scaling law that plateaus near 300B tokens. An 8B model peaks at 1T synthetic tokens, a 3B at 4T (math) | **Bigger models saturate sooner** | [R, snippet](https://arxiv.org/abs/2503.19551) |
| Strong model collapse (Dohmatob et al., ICLR 2025) | Even 1 synthetic example per 1000 can degrade results if the synthetic share does not vanish. Larger models can amplify collapse; past the interpolation threshold they may mitigate it | Ambiguous | [V](https://arxiv.org/abs/2410.04840) |
| Accumulate vs replace (Gerstgrasser et al. 2024) | Accumulating real and synthetic data keeps test error bounded; replacing real data collapses | — | [R](https://arxiv.org/abs/2404.01413) |

**Verdict.** At fixed data, rephrasing beats repetition (Kimi) and its downstream gain grows from 1B to 7B (REWIRE). The *share* of synthetic data a model tolerates shrinks with size (Kang, SynthLLM). Nobody has fit **how much a rephrased token is worth relative to a fresh token as N grows**, the rephrasing counterpart of Muennighoff's R_D\*. Frontier labs make exactly this call (rephrase, repeat, or buy data).

### 1.4 Distillation in pretraining

- **Distillation Scaling Laws** (Busbridge et al., ICML 2025) [V](https://arxiv.org/abs/2502.08606):
  - Distillation beats supervised training "up to a compute level that scales predictably with student size".
  - It pays off only with an existing teacher or many students.
  - **Verdict: the gain is bounded**, and the bound sits at more compute for larger students.
- **Distilled pretraining** (Goyal, Lopez-Paz, Ahuja, Meta 2025) [V](https://arxiv.org/html/2509.01649v1):
  - Setup: 1B students and an 8B teacher, with 1T tokens.
  - Language-modelling gains persist, and diversity is "worth seeing 2× data" at pass@16.
  - The in-context-learning advantage reverses at 1T tokens, through weakened induction heads.
- **Production practice:**
  - Gemma 3 distills with 256 sampled logits per token, on 14T / 12T / 4T / 2T tokens for 27B / 12B / 4B / 1B [R, snippet](https://arxiv.org/html/2503.19786).
  - Llama 4 Maverick was codistilled from Behemoth with a dynamically weighted soft/hard loss [R](https://ai.meta.com/blog/llama-4-multimodal-intelligence/).
- **What this means for the frontier:** distillation helps the *small* models in a family. It cannot help the largest model, which has no bigger teacher, except through self- or ensemble-distillation (1.2 above). **It is not a lever for the trillion-parameter flagship itself.**

### 1.5 Objectives that extract more per token

| Objective | Evidence | Scale behaviour | Tag |
|---|---|---|---|
| Multi-token prediction (Gloeckle et al. 2024) | Code MBPP@1, next-token vs 4-token: 0.3B 1.8→1.0, 0.6B 4.7→3.0, 1.3B 6.8→7.4, 6.7B 23.9→26.0, 13B 26.0→30.5. At 7B on natural language, 2-token prediction is on par with next-token and 4-token is worse | **Grows**: hurts below about 1B | [V](https://ar5iv.labs.arxiv.org/html/2404.19737) |
| DeepSeek-V3 MTP ablation (Table 4) | Small MoE (2.4B active / 15.7B total, 1.33T tokens): Pile BPB 0.729→0.729, MMLU 50.0→53.3, HumanEval 20.7→26.8, GSM8K 25.4→31.4. Large MoE (20.9B / 228.7B, 540B tokens): BPB 0.658→0.657, MMLU 67.5→**66.6**, HumanEval 44.5→53.7, GSM8K 72.3→74.0 | Helps downstream at both sizes; **no change in LM loss** | [V](https://arxiv.org/html/2412.19437v1) |
| MTP at 1B / 60B tokens (KORMo) | MTP 41.35 vs next-token 43.38 average | Hurts small models | [R, snippet](https://arxiv.org/pdf/2510.09426) |
| NITP (ICML 2026) | 9B MoE: +5.7 MMLU-Pro for about 2% extra FLOPs. "Consistent" gains from 0.5B to 9B; no per-size numbers | Unknown trend | [V](https://arxiv.org/abs/2605.24956) |
| CoCoMix (ICLR 2026) | Predicts SAE concepts. **21.5% fewer tokens** at 1.38B (about 1.27x) | Million- to billion-scale; trend not quantified | [R, snippet](https://arxiv.org/abs/2502.08524) |
| Next Concept Prediction (Feb 2026) | 70M–1.5B, up to 300B tokens, plus 8B continued pretraining. "Consistent gains" on 13 benchmarks | Trend not stated | [V](https://arxiv.org/abs/2602.08984) |
| LLM-JEPA (ICLR 2026) | Adds a JEPA loss to next-token prediction. Mostly fine-tuning; claims resistance to overfitting | No pretraining scale trend | [R, snippet](https://arxiv.org/abs/2509.14252) |
| Latent-prediction theory (Korchinski, Favero, Wyart 2026) | On a PCFG of depth L: token-level supervised/SSL needs exp(L) samples, latent prediction needs O(1) in L. No LLM experiments | Theory: the gain grows with the depth of the data's hierarchy | [V](https://arxiv.org/abs/2605.27734) |
| Dual AR + masked-diffusion objective (Samuel & Charpentier, ICLR 2026) | 470M params, 32B total tokens, 1–128 repetitions. Best AR weight α: 63/64 at 1 repetition, 3/4 at 32, 1/8 at 128. Rule of thumb: give AR about 16 repetitions' worth of exposure. **Model-size dependence not tested**: "would require expensive experimentation" | **Untested** | [V](https://arxiv.org/html/2512.14549v2) |
| Diffusion vs AR crossover (Ni et al. 2025) | "Shifts later with more or higher-quality data, **earlier with larger models**." A 1.7B DLM on 10B unique Python tokens overtakes AR | **Grows** in favour of diffusion | [V](https://arxiv.org/abs/2511.03276) |
| Diffusion R_D\* (Prabhudesai et al.) | R_D\* about 500 vs about 15 for AR | — | [R](https://arxiv.org/abs/2507.15857) |
| Training-time augmentation (Chen et al. 2026) | Random token replacement is the best single augmentation; combining augmentations helps further | Not stated | [V, abstract only](https://arxiv.org/abs/2606.16246) |

**Verdict.** Two different things are being bought here:
- **MTP and latent objectives buy downstream capability, not lower loss.** DeepSeek's BPB is flat. Gloeckle's gains appear only at 6.7B and up. A Mac cannot see them: below 1B they are negative.
- **Corruption and any-order objectives (diffusion, dual objective, MIR, token noise) buy repetition tolerance.** That is exactly the frontier's data-constrained need, and the one scale datum (Ni) says the advantage *grows* with N. These are measurable in validation loss at small scale. This is the lever class to test.

## 2. Why humans need so little data, and the research handles

What the 2025–26 literature actually supports:

1. **The size of the gap.** LLMs see about 100,000x more words than a child learning language. Toddlers produce grammatical sentences after about 10M words (up to 30M). About 100M words by the preteen years, about 300M by age 20 with literacy [V, MIT Technology Review, Aug 2026](https://www.technologyreview.com/2026/08/24/1141740/kids-machines-language-learning/). GPT-BERT, trained on about 100M words, beat Llama 2 70B (about 15,000x more data) on one BabyLM benchmark [V, same article].
2. **The gap is not closed by known inductive biases.** Yang, Bisazza, Schneider and Wilcox (2026) find networks generalize above chance from about 10M words. They are "less efficient learners than children as input scale grows", and cognitively motivated biases improve syntax broadly but not the canonical poverty-of-the-stimulus cases [V](https://arxiv.org/abs/2602.09992).
3. **Input composition matters, not just quantity.**
   - Models trained on individual children's input scale acceptably on grammar but worse on semantics and world knowledge.
   - Performance tracks distributional and interactional features of the input [V](https://arxiv.org/abs/2603.29522).
   - A 5-gram model reproduces the cross-child specialization pattern (r = .91) [V](https://arxiv.org/abs/2610.36679).
4. **Commonly offered but untested explanations:** active data selection and play (Gopnik), metacognition and learning from a teacher (Bonawitz), embodied multimodal input [V, MIT TR, as views not results]. Curriculum learning did not work in BabyLM [V, MIT TR; 03 note].
5. **What wins at 10M–100M words:** hybrid masked + causal objectives (GPT-BERT, 2024 winner); in 2025, a masked diffusion LM with frequency-informed masking, an MoE, and an RL interactive approach were among the winners [R, snippet of findings](https://aclanthology.org/2025.babylm-main.28); many epochs, and distillation. See the 03 note.
6. **Fact learning is exposure-bound.** It takes about 1,000 exposures to reach about 2 bits per parameter, and diverse rephrasings make knowledge extractable (Allen-Zhu & Li) [R, 03 note](https://arxiv.org/abs/2404.05405).

**Research handles that lead to a frontier-relevant measurement.** Two of these mechanisms are testable as LLM training interventions:
- **Many views of the same content.** Children hear the same facts phrased many ways; an LLM can get the same through rephrasing (Q1).
- **Training targets that resist memorization.** Children cannot memorize surface strings at 10M words, so they must generalize. In an LLM, corruption and any-order objectives play that role (Q2).

Grounding, interaction and active selection are real candidates. They have no clean scale-trend test on FineWeb-Edu, so they are left out here.

## 3. Design principle for frontier-relevant small experiments

- **Fix U/N and the epoch count E, then vary N across at least 3 sizes.** Report each lever as an **effective-data multiplier**: the unique tokens the plain AR baseline would need to reach the lever's validation loss, at the same N and E. Fit it from a baseline sweep over U.
  - A multiplier that is flat or rising in N at fixed (U/N, E) is the evidence a lab would take seriously.
  - A multiplier that falls in N is a clean negative, also publishable.
- **Grid** (all FineWeb-Edu). Non-embedding N ≈ 10M, 30M, 90M (optionally 250M on a GPU). Use the repo's 8k-vocab retokenized shards (`scripts/retokenize.py`) so the output head does not dominate FLOPs (see the log entry for 005/006). U/N ∈ {2, 10}; E ∈ {4, 16}. Total tokens per run are 8–160 tokens per parameter.
  - The 90M size at U/N = 10 and E = 16 is 14.4B tokens. That is too big for a few dollars, so the largest cell drops to E = 8, or U/N = 2 is used at the top size. (calc)
- **Compute (calc).** 6·N·T at 90M params and 1.8B tokens ≈ 1e18 FLOP. On an H100 at about 150 TFLOP/s effective that is about 2 hours, about $4–5 per run at about $2.5/h. The 10M and 30M rows fit on the Mac at about 10k tokens/s: 30M × 20 tokens/param = 600M tokens ≈ 17 hours. The Mac is too slow for anything bigger. A full 3-size × 4-arm × 2-seed grid is about **$30–60 on a rented GPU**. That is "a few dollars" per run, not per study.
- **Seeds.** Measure seed noise in final loss first (the open item from 005/006). Effects below about 2x the seed SD are not reported.

## 4. The three most promising unclaimed questions

### Q1. How much is a rephrased token worth, compared with a repeated and a fresh token, as N grows?

- **Why the frontier cares.** At 30T unique tokens, a lab must choose: repeat, rephrase (paying generation cost), or source more data. Kimi rephrases in production on one ablation point. REWIRE says the gains grow from 1B to 7B. Kang says the tolerated synthetic share shrinks. **Nobody has fit the exchange rate as a function of N.** If one rephrasing is worth 0.7 of a fresh token at 10M parameters and 0.9 at 90M, that justifies spending trillions of tokens of generation at the frontier.
- **Design (zero generation cost).**
  - Take a fixed set of FineWeb-Edu source documents from FinePhrase, which has 4 rephrasings per document (faq, tutorial, table, math) with the source text in the same row [V](https://huggingface.co/datasets/HuggingFaceFW/finephrase).
  - Arms at matched total tokens, so E passes over the source content:
    - (a) the originals repeated E times;
    - (b) originals + k rephrasings, with k = E − 1, each seen once;
    - (c) fresh FineWeb-Edu documents (the unconstrained reference);
    - (d) originals + k copies of the *same* rephrasing (separates diversity from format shift).
  - E ∈ {2, 4, 5}; 5 is the maximum: originals + 4 rephrasings. Sizes 10M, 30M and 90M at fixed U/N.
  - **Metrics:**
    - Validation loss on *held-out original-format* FineWeb-Edu. This matters: rephrased formats shift the distribution.
    - A cloze/QA knowledge probe built from the training documents' facts, in the Kimi SimpleQA spirit.
  - Fit the effective-data value of each rephrasing r_k(N) = ΔD_eff / tokens.
- **Novelty: likely unclaimed** (searched 2026-12-23).
  - Kang varies N but only measures ratios and speedups, not exchange rates under repetition [V].
  - Kimi has one ablation of unstated size [V].
  - REWIRE reports downstream deltas at 3 sizes without repetition control [V].
  - Neither the repetition laws (Chai & Xiong, Lovelace) nor the searches found any rephrasing term [V/search].
  - Run a dedicated `notes/novelty/` check before building, especially on 2026 citers of FinePhrase.
- **Expected effect (calc from Muennighoff's form, R_D\* = 15.4).**
  - At E = 5, repeated data is worth about 1 + 15.4·(1 − e^(−4/15.4)) ≈ 4.5 unique-equivalents of 5, which is 90%.
  - Perfect rephrasings would add at most about 1.1x effective data at E = 5, more at higher E. Lovelace's κ > 1 says larger N loses more to repetition, so the *ceiling* rises with N.
  - Realistic: a 1.05–1.15x loss-equivalent at E = 5, possibly larger on the knowledge probe (Kimi: +5.2 SimpleQA points at 10 views).
  - The **scale slope** is the deliverable, not the level.
- **Risks.**
  - FinePhrase formats are *transformations* (FAQ, tables), not style-preserving paraphrases. Original-format validation loss may penalize them; the knowledge probe guards against that.
  - Only 4 rephrasings exist per document, which caps E at 5. Higher E needs own generation with a sub-1B generator, about $2–5 per 100M tokens with vLLM on a rented GPU (calc, rough).
  - At 10–90M parameters the models may be too weak to benefit from formats like math or tables. Use faq/tutorial as the primary arms.

### Q2. Does the dual AR + masked-diffusion objective's repetition tolerance grow with N at frontier-like E?

- **Why the frontier cares.** It deploys as a standard AR model with no inference overhead [V](https://arxiv.org/html/2512.14549v2). Its α rule is about 16 AR-equivalent repetitions. Diffusion's crossover comes earlier at larger N [V](https://arxiv.org/abs/2511.03276), and MIR's gain grows from 72M to 664M parameters [V](https://arxiv.org/html/2606.06888). If the effective-data multiplier at E = 8–16 rises with N at fixed U/N, this is a cheap drop-in for every data-constrained frontier run.
- **Design.**
  - Arms:
    - plain AR (tuned weight decay);
    - AR + strong weight decay (Lovelace/Xu);
    - AR + random-token-replacement noise (Chen);
    - dual objective at α ∈ {63/64, 3/4, 1/2}.
  - The masked branch reuses the same weights with bidirectional attention on a masked copy of the sequence, so it costs a second forward/backward pass on the same tokens. Count those FLOPs.
  - Grid: N ∈ {10M, 30M, 90M}, U/N ∈ {2, 10}, E ∈ {4, 16}. Metric: AR validation loss on held-out FineWeb-Edu, converted to an effective-data multiplier using the plain-AR U-sweep.
- **Novelty: unclaimed for the scale axis.** The authors state they did not test model size and call it expensive [V]. MIR's per-size table fixes U, so its "grows with N" result mixes size with data scarcity [V]. Ni varies N for pure diffusion, not for the hybrid [V]. The searches turned up no follow-up (2026-12-23) [search].
- **Expected effect.** MIR reports about 1.3x in the extreme regime [V]. At E = 4 the AR baseline barely overfits (Muennighoff), so expect about 1.0–1.05x. At E = 16, expect 1.1–1.4x. The question is whether the E = 16 number rises from 10M to 90M.
  - The FLOP overhead is honest here: the frontier regime is data-bound, so extra FLOPs per token are acceptable, but report both currencies.
- **Risks.**
  - Larger α optima may be scale-dependent; sweep α at every N.
  - Strong weight decay may absorb most of the gain (Lovelace: weight decay alone cuts the penalty by 70%).
  - MoE frontier models have a different N/U geometry. Wu et al. say sparsity itself delays saturation, so the dense result may overstate the gain for MoE.

### Q3. Do data-side and objective-side diversity multiply or overlap, and how does that change with N?

- **Why the frontier cares.** Rephrasing (Q1) and corruption objectives (Q2) both work by "showing the model more views". Labs will stack them. If they overlap, the frontier gets roughly the larger of the two; if they multiply, roughly the product. This is the data-constrained version of the repo's compounding study (`notes/novelty/compounding-*.md`, results 005/006), and it reuses that harness and its interaction metric log S_AB − log S_A − log S_B.
- **Design.** A 2×2 (rephrasing at E = 5 on/off × dual objective on/off) at each N ∈ {10M, 30M, 90M} at one U/N. That is 12 runs, plus shared baselines from Q1 and Q2.
- **Novelty: likely unclaimed.** No paper found crosses rephrasing with an any-order or masked objective under repetition. Chen et al. combine *augmentations* inside the objective only [V, abstract]. **Partly claimed nearby:** self-distillation as a regularizer for data-scarce pretraining at 2 scales (Lakha et al., ICML 2026) [V](https://icml.cc/virtual/2026/72331). If Q3 is dropped, a fixed-U/N scale sweep of self-distillation is the fallback, but its novelty margin is thin.
- **Expected effect.** The prior from the compounding study is mild super-multiplicativity (1.86x vs 1.54x product, one seed). The prior from mechanism is overlap. Both outcomes are informative. An interaction near 0 that stays flat across N is the most useful single number a lab could get from this.
- **Risk.** Small individual effects (about 1.1x) make the interaction hard to resolve against seed noise. It needs at least 3 seeds at the small sizes.

### Considered and set aside

- **MTP scale trend.** Its gains are real and grow with scale, but they appear in downstream metrics at 1B+ and are negative below that (Gloeckle, KORMo). Mac and few-dollar sizes would only reproduce "hurts small". Also, frontier labs already use it (DeepSeek-V3).
- **Porting Slowrun ensembles to the frontier regime.** Ensembles multiply inference cost or need distillation, and Kim's constant-ratio fits only cover <10 tokens per parameter. Worth one cheap probe inside Q2's grid (a K = 2 ensemble at the 30M size), not a study of its own.
- **Latent-prediction objectives (JEPA, NextLat, CoCoMix).** The theory is attractive (Korchinski et al.: a sample-complexity gap that grows with hierarchy depth), but there is no LLM scale-trend evidence and the gains are reported downstream. Revisit if a 2027 paper shows a validation-loss multiplier.
- **Distillation.** It can't help the flagship (no bigger teacher), and that is already covered in the 03 note.

## 5. Expected effect sizes and main risks (summary)

| Q | Lever | Likely effective-data multiplier in frontier-like cells | What would make it frontier-relevant | Main risk |
|---|---|---|---|---|
| Q1 | Rephrase vs repeat | 1.05–1.15x at E = 5 (loss); larger on the knowledge probe | r_k(N) flat or rising from 10M to 90M at fixed U/N | Format shift confounds loss; E capped at 5 without own generation |
| Q2 | Dual AR + MDM objective | ~1.0x at E = 4; 1.1–1.4x at E = 16 | Multiplier at E = 16 rising with N | Strong weight decay absorbs it; α optimum shifts with N; MoE geometry differs |
| Q3 | Q1 × Q2 interaction | Product to max(Q1, Q2) | Interaction stable across N | Effects too small to resolve the interaction against seed noise |

**Cross-cutting risks.**
1. **Three sizes spanning 10M–90M is about one order of magnitude.** A slope fit over one decade extrapolated over five (to 1T) is weak. Labs use about 3 decades. Use the GPU for a 250M point if any slope looks non-zero.
2. **Frontier N is ambiguous for MoE** (total or active parameters). Chai & Xiong and Lovelace are dense-only.
3. **Validation-loss gains vs capability gains.** DeepSeek's MTP shows they can diverge completely (flat BPB, +9 HumanEval). These experiments measure loss, which is the right currency for data-efficiency multipliers, but they could miss capability-only effects.
4. **The project's own currency.** These are *data-efficiency* gains bought with equal or more FLOPs. Per the memory note and the 03 note, the project goal was GPU-math efficiency. This note argues that at the frontier, data is becoming the binding constraint, so data efficiency *is* the frontier-relevant currency. The user should decide whether that reframing is acceptable.

## Sources (opened this session unless marked)

- Chai & Xiong 2026: https://arxiv.org/abs/2610.05591
- Lovelace et al. 2026: https://arxiv.org/html/2605.01640
- Xu et al. 2026 (MIR, SoftQ): https://arxiv.org/html/2606.06888
- Wu et al. 2026 (sparse, repeated): https://arxiv.org/abs/2606.01155
- Kim et al. 2025/ICLR 2026: https://arxiv.org/html/2509.14786v1
- Slowrun: https://qlabs.sh/slowrun ; 10x press [R]: https://fooqux.com/article/3644
- Lakha et al. ICML 2026: https://icml.cc/virtual/2026/72331
- Kimi K2: https://arxiv.org/html/2507.20534v2
- REWIRE: https://arxiv.org/abs/2506.04689
- Kang et al.: https://arxiv.org/html/2510.01631v1
- FinePhrase paper: https://arxiv.org/abs/2604.13977 ; dataset: https://huggingface.co/datasets/HuggingFaceFW/finephrase
- Strong model collapse: https://arxiv.org/abs/2410.04840 ; accumulate [R]: https://arxiv.org/abs/2404.01413 ; SynthLLM [R]: https://arxiv.org/abs/2503.19551 ; Nemotron-CC [R]: https://arxiv.org/abs/2412.02595
- Busbridge et al.: https://arxiv.org/abs/2502.08606 ; Goyal et al.: https://arxiv.org/html/2509.01649v1 ; Gemma 3 [R]: https://arxiv.org/html/2503.19786 ; Llama 4 [R]: https://ai.meta.com/blog/llama-4-multimodal-intelligence/
- Gloeckle et al.: https://ar5iv.labs.arxiv.org/html/2404.19737 ; DeepSeek-V3: https://arxiv.org/html/2412.19437v1 ; KORMo [R]: https://arxiv.org/pdf/2510.09426
- NITP: https://arxiv.org/abs/2605.24956 ; CoCoMix [R]: https://arxiv.org/abs/2502.08524 ; NCP: https://arxiv.org/abs/2602.08984 ; LLM-JEPA [R]: https://arxiv.org/abs/2509.14252 ; latent theory: https://arxiv.org/abs/2605.27734
- Dual objective: https://arxiv.org/html/2512.14549v2 ; Ni et al.: https://arxiv.org/abs/2511.03276 ; Prabhudesai [R]: https://arxiv.org/abs/2507.15857 ; Chen et al. augmentation: https://arxiv.org/abs/2606.16246
- Human gap: https://www.technologyreview.com/2026/08/24/1141740/kids-machines-language-learning/ ; https://arxiv.org/abs/2602.09992 ; https://arxiv.org/abs/2603.29522 ; https://arxiv.org/abs/2610.36679 ; BabyLM 2025 [R]: https://aclanthology.org/2025.babylm-main.28
- Epoch data stock [R]: https://epoch.ai/blog/will-we-run-out-of-data
