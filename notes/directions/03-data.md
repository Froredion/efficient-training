# Direction 03: data and sample efficiency in pretraining

Date: 2026-12-21. Question: how much of the "10x" could come from learning the same thing from fewer tokens, what is already established, and where could a researcher with a 16 GB Mac and occasional rented GPUs find a large, unclaimed gain?

Evidence tags:
- **[V]**: I opened the source page (arXiv abstract or HTML full text, project page) during this survey and the number is on it.
- **[R]**: from a search-result snippet or from memory, not confirmed on the page.

Coverage note: the shared web-search budget ran out near the end. The last planned check (whether anyone has done compute-inclusive accounting of synthetic-data generation) was **not run**. Opening A below is marked UNCHECKED for that reason.

---

## 0. Bottom line

1. **Two currencies, and they are easy to confuse.** "Data efficiency" (loss reached per *unique* token) and "compute efficiency" (loss reached per *FLOP*) are different. The most striking 2025–26 results are large data-efficiency gains bought with *more* compute:
   - 5.17x in Kim et al.
   - 5.5x on the Slowrun benchmark.
   - 12.9x in q0.

   They come from many epochs, models far past Chinchilla size, ensembles, and weight decay up to 30x normal. **They do not reduce GPU math; they raise it.** They matter only if unique data, not compute, is the binding constraint. Given this project's goal (2x+ GPU-math gains, see `notes/levers.md` and the memory note), most of this literature is the wrong currency.
2. **The data lever that does save compute is curation (filtering, mixing, rephrasing, distillation), and it is large.** The gains are:
   - FineWeb-Edu matches another dataset's MMLU with about 8–10x fewer tokens.
   - DCLM-Baseline matches Llama 3 8B MMLU with 6.6x less compute.
   - A Gemma 2 2B model distilled from a 7B teacher gains 7.4 points over the same model trained from scratch.

   These are almost all **already claimed and shipped as downloadable artifacts** (FineWeb-Edu, DCLM, Nemotron-CC, ClimbMix, open teachers). A small researcher should *take* them as the baseline, not try to rediscover them.
3. **The gains are benchmark-shaped.** About 84% of FineWeb-Edu's average gain comes back just by reproducing its implicit topic and format mix. So "quality" filters largely re-weight toward the domains that MMLU and ARC reward. A target-agnostic compute multiplier is much smaller than the headline numbers, and it is not well measured.
4. **Headroom estimate (compute-to-target, data-abundant regime):**
   - Against raw deduplicated web text: about 3–10x on knowledge and reasoning benchmarks, mostly from public datasets and distillation.
   - Against FineWeb-Edu/DCLM plus a tuned modern recipe (the right baseline today): I estimate **1.3–3x left on the data side**.
     - The most credible remaining piece is distilling from an existing, free teacher.
     - Second is cheap rephrasing, if its generation cost is counted honestly.

   Anything claiming 10x over a 2026 curated baseline in *compute* should be treated as suspect until its accounting is checked.

---

## 1. Data-quality filtering (model-based classifiers)

| Work | Measured gain | Scale | Robust? |
|---|---|---|---|
| **FineWeb-Edu** ([Penedo et al. 2024](https://arxiv.org/abs/2406.17557), [HTML](https://arxiv.org/html/2406.17557v2)) | Reaches 33.6% MMLU at 38B tokens; Matrix needs 300B for similar accuracy. The paper says it "can match the final performance of Matrix with almost 10x fewer tokens" [V]. Classifier trained on Llama-3-70B-Instruct annotations, threshold 3 [V]. | 1.71B-param ablation models, 350B tokens [V] | Strong on MMLU and ARC, weaker or neutral elsewhere. The "10x vs C4" form of the number is press paraphrase, not the paper ([the Decoder](https://the-decoder.com/?p=14820) [R]). |
| **DCLM-Baseline** ([Li et al. 2024](https://arxiv.org/abs/2406.11794)) | 7B, 2.6T tokens → 64% 5-shot MMLU. +6.6 pp over MAP-Neo with 40% less compute. Comparable to Llama 3 8B (66%) with **6.6x less compute** [V]. The choice of filter alone moves 7B MMLU between 35% and 44% at 280B tokens [R, snippet]. A fastText bigram classifier (OH-2.5 + ELI5 positives) beat fancier filters [R]. | 412M–7B [V] | The most rigorous controlled comparison available. Note that "6.6x vs Llama 3" compares whole pipelines, not filtering alone. |
| **Nemotron-CC** ([Su et al. 2024/ACL 2025](https://arxiv.org/abs/2412.02595)) | HQ subset +5.6 MMLU vs DCLM (59.0 vs 53.4) for 8B at 1T tokens. Uses an ensemble of three classifiers plus rephrasing. Full set has 4x more unique real tokens than DCLM [R]. | 8B, 1T–15T | Shows that aggressive filtering (discarding about 90%) costs unique tokens at long horizons. Rephrasing recovers them. |
| **Skeptic: domain effect** ([WebOrganizer, Wettig et al. 2025](https://arxiv.org/abs/2502.10341)) | Reproducing only FineWeb-Edu's implicit Topic × Format mix recovers **~84% of its average gain (73% on MMLU)**. DCLM's filter is less explained by domain [R]. | ~1B | Important: much of "quality" is benchmark-aligned domain re-weighting. |
| **Skeptic: compute-dependence** ([Goyal et al. CVPR 2024](https://arxiv.org/abs/2404.07177)) | The best filter aggressiveness depends on compute. Under repetition, filtered data loses value and eventually falls below unfiltered data (CLIP: unfiltered beats LAION-filtered after 40+ repetitions) [R]. | CLIP / DataComp | Robust as a principle. For LMs it means "best data" depends on budget. |
| **Proxy validity** ([DataDecide, Magnusson et al. ICML 2025](https://arxiv.org/abs/2504.11393)) | Ranking datasets at 150M picks the 1B winner in ~80% of pairs. Scaling-law extrapolation did no better [R]. | 25 corpora, up to 1B, 100B tokens | Good news for small-scale work: data comparisons transfer reasonably well from 150M to 1B. |

**Verdict:** this is the largest data-side compute lever, and it is real. It is claimed and productized, and its headline size is benchmark-specific.

## 2. Data-mixture optimization

| Work | Measured gain | Scale | Robust? |
|---|---|---|---|
| **DoReMi** ([Xie et al. 2023](https://arxiv.org/abs/2305.10429)) | 280M proxy sets domain weights for an 8B model. **+6.5 pp** few-shot accuracy and **2.6x fewer steps** to reach baseline accuracy, compared with The Pile's default weights [V]. | 8B, The Pile | The baseline (Pile defaults) is weak. Later reproductions found smaller and noisier gains [R]. |
| **RegMix** ([Liu et al. ICLR 2025](https://arxiv.org/abs/2407.01492)) | 512 × 1M-param models trained on 1B tokens each; fits a regression from mixture to performance. The chosen mixture is best among 64 candidates at 1B/25B. Matches or beats DoReMi with about 10% of the compute spent on the search [R]. | 1B / 25B tokens | A cheap and sensible method. Its gain over a hand-tuned mix is modest. |
| **AutoData** ([2609.19754](https://arxiv.org/abs/2609.19754)) | An LLM agent searches over executable selection programs, using feedback from a small proxy model. It beats human-designed curation pipelines and transfers to larger scale on CORE. The abstract gives no numbers [V]. | proxy → larger | New (Sept 2026) and unreplicated. |
| **MeCo**, metadata conditioning ([Gao et al. ICML 2025](https://arxiv.org/abs/2501.01956)) | Prepend the URL during training, then a 10% cooldown without it. 1.6B matches baseline downstream with **33% less data** (about 1.5x), at no extra compute [R]. | 600M–8B, C4/RefinedWeb/DCLM | Consistent across scales and sources. Small but cheap. |

**Verdict:** about 1.3–2.6x against weak defaults, and less against a curated mix. Claimed.

## 3. Repetition and data-constrained scaling

- **Muennighoff et al. 2023** ([abs](https://arxiv.org/abs/2305.16264), [HTML](https://arxiv.org/html/2305.16264v5)):
  - Up to **4 epochs ≈ unique data**. Gains run out around 16 epochs: fitted **R_D\* ≈ 15.39** and R_N\* ≈ 5.31 [V].
  - Mixing in code gives "a 2× increase in effective tokens even when evaluating only natural language tasks" [V].
  - Perplexity filtering is effective; deduplication did not help downstream [V].
  - Scale: up to 9B params and 900B tokens, about 400 runs [V].
- **What Is a Repeated Token Worth?** ([2610.05591](https://arxiv.org/abs/2610.05591)) [V]:
  - The tolerable number of epochs on a fixed corpus *shrinks* with model size: about 15 at 127M, 4 at 2B.
  - Replaying shards consecutively costs up to 0.46 bits/byte.
  - Re-tokenizing repeats helps only under heavy repetition.
- **Scaling Repeated-Data Pretraining** ([2610.15965](https://arxiv.org/abs/2610.15965)) [V]:
  - Repeated-data training favors *smaller* batches.
  - Repacking documents each epoch, weight tying, and embedding weight decay all help.
- **Robust?** Yes. This is the best-replicated area in this note. For a compute-bound researcher it mostly says: **repetition up to ~4 epochs is free, so unique data is rarely the binding constraint below about 1B params.**

## 4. Synthetic data and rephrasing

| Work | Measured gain | Scale | Robust? / caveat |
|---|---|---|---|
| **WRAP / Rephrasing the Web** ([Maini et al. 2024](https://arxiv.org/abs/2401.16380)) | About **3x faster pretraining** on C4. >10% lower perplexity across Pile subsets. >2% zero-shot accuracy on 13 tasks [V]. Preprint framing: "~5x less data or 3x less compute" [R]. | up to ~1.3B | Real on noisy C4. Generation cost is not in the 3x [R]. Part of the gain is that the style matches the evals. |
| **Kang et al., "Demystifying synthetic data"** ([EMNLP 2025](https://arxiv.org/abs/2510.01631)) | Mixing **1/3 rephrased with 2/3 natural** reaches the same loss **5–10x faster at larger data budgets**. Rephrased-only gives no speedup; textbook-only is *worse*. Generators larger than ~8B are no better [R]. | >1000 models, ≤3B, ≤200B tokens | The most systematic study. "Faster" counts training tokens, not generation FLOPs. |
| **BeyondWeb** ([DatologyAI 2025](https://arxiv.org/abs/2508.10975)) | "Up to 7.7x faster than open web" (vs RedPajama) and 2.7x vs Nemotron-Synth. 3B on 180B tokens beats 8B on Cosmopedia [R]. | up to 8B, trillion-token | Vendor claim, and the data is not released. |
| **SBP, Synthetic Bootstrapped Pretraining** ([Yang et al. ICLR 2026](https://arxiv.org/abs/2509.15248)) | Learns a doc→related-doc synthesizer from the corpus itself, compute-matched. Recovers "a significant fraction" of the gain from an oracle with **20x more unique data** [R]. | 3B/6B, up to 1T tokens | A self-contained route that needs no external teacher. |
| **phi-1** ([Gunasekar et al. 2023](https://arxiv.org/abs/2306.11644)) | 1.3B on ~7B tokens (6B filtered web + 1B GPT-3.5 synthetic) → 50.6% HumanEval [R]. | narrow (Python) | Dramatic in a narrow domain. Benchmark-contamination concerns hang over the phi line [R]. |
| **EntiGraph, synthetic continued pretraining** ([Yang et al. ICLR 2025](https://arxiv.org/abs/2409.07431)) | 1.3M source tokens → 455M synthetic tokens. QuALITY accuracy rises log-linearly in synthetic tokens. Recovers ~80% of the open-book gain. Plain paraphrasing saturates fast [R]. | Llama 3 8B CPT | Knowledge acquisition from tiny corpora, not general pretraining. |
| **BoLT, Reasoning to Learn from Latent Thoughts** ([Ruan et al. 2025](https://arxiv.org/abs/2503.18866)) | Infers "latent thoughts" behind web text and trains on text plus thoughts. Large data-efficiency gains on math CPT; a 1B model bootstraps over 3 iterations [R]. | 1.1B, FineMath CPT | Domain-limited, and generation is expensive. |
| **Synthetic pre-pretraining** (Dyck, cellular automata, code) ([2610.40051](https://arxiv.org/abs/2610.40051)) | **Never beat natural-language training compute-matched.** At 100M tokens, repeated epochs beat every synthetic curriculum. The gains disappear by 1B tokens [V]. | up to 881M / 50B | A useful negative result. |

**Back-of-envelope on generation cost (mine, not from a paper):**
- Rephrasing with an 8B generator costs about 2 × 8e9 FLOPs per output token, plus reading the input: roughly 30 GFLOP per synthetic token.
- Training a 1B student costs about 6 GFLOP per token.

So at Kang's 1/3 mix, generation is about 2x the student's whole training compute at 1B. A 5–10x token speedup then nets out to roughly **2–3x**, and less for smaller students. It is amortized if many runs reuse the corpus. **"Synthetic data gives 5–10x" is a token number, not a FLOP number.**

## 5. Curriculum learning in LLM pretraining

- **Zhang et al., "Beyond Random Sampling"** ([2506.11300](https://arxiv.org/abs/2506.11300)) [R]:
  - Over 200 models, up to 100B tokens.
  - Curricula cut the steps to reach baseline by **18–45% early and mid-run**.
  - Used as a warmup before random sampling, the gain is up to 3.5%.
  - The useful difficulty signals were compression ratio, lexical diversity, and readability.
- **Elgaar & Amiri** ([2601.21698](https://arxiv.org/abs/2601.21698)) [R]:
  - 14M–410M models on 300B tokens, plus 1B runs.
  - The gains are **scale-dependent and mostly stabilization**, not faster learning.
- **BabyLM:** curriculum was popular but "did not yield high scores on average"; its negative effect was not significant (p = 0.055) ([2nd findings](https://arxiv.org/html/2412.05149v1) [V]).
- **Verdict: mostly negative or small** (≤1.2–1.5x, front-loaded, shrinking by end of run). Interacts with the LR schedule, and WSD cooldowns capture similar effects.

## 6. Knowledge distillation in pretraining

| Work | Measured gain | Robust? |
|---|---|---|
| **Gemma 2** ([2408.00118](https://arxiv.org/abs/2408.00118), [HTML Table 6](https://arxiv.org/html/2408.00118v2)) | 2B on 500B tokens: **from scratch 60.3 → distilled from 7B 67.7** (average of 3 benchmarks) [V]. The shipped 2B/9B were distilled from 27B on 2T/8T tokens [R]. | A strong, controlled ablation at real scale. Tokens-to-match is not reported. My guess from the gap is that it is well above 2x. |
| **MiniPLM** ([Gu et al. ICLR 2025](https://arxiv.org/abs/2410.17215), [HTML](https://arxiv.org/html/2410.17215v3)) | Offline "difference sampling" (reweights data by teacher vs small-reference loss). **2.2x less compute than Vanilla KD** to the same accuracy on the 500M student. **2.4x less data** (extrapolated from a scaling-law fit). Teacher: Qwen-1.5 1.8B; students: 200M–1.2B; ≤50B tokens [V]. Its own Fig. 2: "**When the training FLOPs are controlled, all KD methods perform similar or worse than Pre-Train w/o KD**" (200M student) [V]. | Honest about the cost of online KD. Gains are modest and on the Pile. |
| **Distillation Scaling Laws** ([Busbridge et al. ICML 2025](https://arxiv.org/abs/2502.08606)) | Distillation beats supervised training up to a compute level that grows with student size, **when the teacher already exists or many students share it**. If you must also train the teacher for a single student, supervised training wins [V]. The slides cite recipes up to ~3x more efficient than supervised [R]. | The key principle: **for someone who doesn't pay for the teacher (open weights), distillation is a compute lever.** |
| **Sparse Logit Sampling** ([2503.16870](https://arxiv.org/abs/2503.16870)) | Caching top-K teacher probabilities biases the student. Random-sampled sparse logits give an unbiased estimate and store much less. 300M students, 3B teacher [R]. | Makes offline, one-pass teacher caching practical. |

**Verdict:** this is the one data-side lever that plausibly clears 2x in GPU math over a curated baseline, provided the teacher is free. The practice is claimed industrially. What I did *not* find is a clean, modern-baseline tokens-to-target multiplier at 100M–1B (see Opening B).

## 7. The human vs LLM data gap; BabyLM

- **The gap:** children get 10s–100s of millions of words; LLMs get 3–5 (sometimes 6) orders of magnitude more ([Frank 2023, TiCS](https://sites.socsci.uci.edu/~lpearl/colareadinggroup/readings/Frank2023_ChildrenLLMs.pdf) [R]).
- **BabyLM 1 (2023):** LTG-BERT winners outperformed models trained on trillions of words on the challenge's evals ([2504.08165](https://arxiv.org/abs/2504.08165) [R]).
- **BabyLM 2 (2024)** ([HTML](https://arxiv.org/html/2412.05149v1) [V]):
  - 31 submissions.
  - **The hybrid causal-masked GPT-BERT won both the 10M and 100M tracks.** Multi-objective training (e.g., AntLM alternating CLM and MLM) was "highly successful".
  - Building your own dataset helped significantly.
  - BPE beat phoneme and grapheme tokenizers on the core tasks.
  - **Training FLOPs correlated with score (β = 2.7, p < 0.01)**, and top entries trained for many epochs.
  - World knowledge (EWoK) stayed near chance; best 58.4%.
  - Curriculum: no help (above).
- **BabyLM 3 (2025)** ([findings](https://aclanthology.org/2025.babylm-main.28/) [V], abstract level):
  - Added an interaction track (learning from teacher feedback) and a cap on total compute.
  - "New training objectives and architectures tend to produce the best-performing approaches"; teacher interaction can yield high-quality models.
  - FLOPs and performance "not completely correlated".
  - I could not extract the PDF to name the winners.
- **Takeaway:** at 10M–100M words, what works is **objective design (masked + causal), many epochs, and distillation from teacher ensembles.** Mostly the same ingredients as the "infinite compute" papers. The human gap is not closed. Grammar (BLiMP) approaches human level; world knowledge does not.

## 8. Memorization vs generalization: how efficiently tokens become knowledge

- **Physics of LMs 3.3** ([Allen-Zhu & Li, ICLR 2025](https://arxiv.org/abs/2404.05405)) [R]:
  - About **2 bits of knowledge per parameter**, but only if each fact is seen **~1000 times**. At 100 exposures it drops to about 1 bit/param.
  - Prepending domain names (e.g., wikipedia.org) raises capacity; this is the same mechanism as MeCo.
  - Part 3.1 (recalled) found that knowledge becomes *extractable* only with rephrased or diverse occurrences. That is the mechanism behind rephrasing and EntiGraph.
- **Morris et al., "How much do LMs memorize?"** ([2505.24832](https://arxiv.org/abs/2505.24832), ICML 2026) [R]:
  - About **3.6 bits/param** of capacity.
  - Models memorize until capacity fills, then unintended memorization falls as generalization ("grokking") sets in.
- **Implication:** fact learning needs repeated, *varied* exposure. Some "data inefficiency" is irreducible exposure-count cost. Diversity (rephrasing, augmentation) substitutes for unique data more than quality filtering does.

## 9. The 2025–26 "infinite compute / hyper-epoch" results (data-efficiency currency)

| Work | Claim | Cost |
|---|---|---|
| **Pre-training under infinite compute** ([Kim, Kotha, Liang, Hashimoto; ICLR 2026](https://arxiv.org/abs/2509.14786), [HTML](https://arxiv.org/html/2509.14786v1)) | 200M-token DCLM seed; 150M–1.4B params. The baseline overfits, and 1.4B is worse than 600M. **Optimal weight decay is 30x standard** (0.8 / 1.6 / 3.2 vs 0.1). Regularized recipe: **2.29x**; ensembles plus parameter scaling: **5.17x** data efficiency (asymptotic). Without extrapolation, an ensemble of five 1.4B models gives **3.75x**. Holds from 200M to 1.6B tokens. Distilling an 8-model ensemble into one keeps 83% of the gain. Mixing self-generated synthetic data with real data beats the regularized model. +9% average on PIQA, SciQ and ARC-E. **17.5x** on math CPT (an ensemble on 4B tokens beats default CPT on 73B) [V]. | Ensembles of K models × 8–16 epochs × over-sized models: 1–3 orders of magnitude more compute than Chinchilla for the same data. |
| **NanoGPT Slowrun** ([Q Labs](https://qlabs.sh/slowrun)) | 100M FineWeb tokens, unlimited compute, lowest val loss wins. Went from ~2.4x → **5.5x** data efficiency vs modded-nanogpt within days (March 2026). Ingredients: per-epoch shuffling, learned value-embedding projections, SwiGLU, ensembles, Muon, weight decay up to 16x plus dropout [V]. | Same: compute is free by rule. |
| **q0, Hyper-Epoch Pretraining** ([2606.03938](https://arxiv.org/abs/2606.03938)) | 1.8B on 100M tokens. A cyclic LR/weight-decay schedule yields a population of models; chain distillation (each model trained against its predecessor); a learned prior weights members per inference budget. Matches a 256-epoch ensemble in ~56 epochs (4.6x fewer). **~12.9x cumulative** under Slowrun [V]. | Hundreds of epochs. Inference is an ensemble unless distilled. |
| **Diffusion beats AR when data-constrained** ([Prabhudesai et al. NeurIPS 2025](https://arxiv.org/abs/2507.15857)) | Masked diffusion keeps gaining up to ~100 epochs; **R_D\* ≈ 500 vs ≈15 for AR**. Explained as implicit augmentation over token orderings [R]. | Needs far more compute (earlier versions: up to 16x) before it overtakes AR. |
| **AR augmentation as a regularizer** ([2606.16246](https://arxiv.org/abs/2606.16246); [MIR, 2606.06888](https://arxiv.org/abs/2606.06888)) | Token noise (random replacement beats masking), permutations/FIM, and predicting further ahead each delay overfitting; combinations help more [V]. MIR is worth **~1.3x unique data** at 72M–1.4B [V]. | Many epochs. |

**Verdict:** robust in its own currency. About 5x is reproducible, and 10x+ is claimed by June 2026. It is **irrelevant to GPU-math efficiency**, and its gains shrink as tokens per parameter grow (2610.05591). The only part that touches compute is ensemble→distill. Busbridge's law says that loses to plain training at fixed compute when you pay for the teachers.

---

## 10. Headroom summary

| Regime | Established multiplier | Status |
|---|---|---|
| Compute-to-target, vs raw web | 3–10x (filter + mix + rephrase + distill), benchmark-dependent | Claimed; public artifacts |
| Compute-to-target, vs FineWeb-Edu/DCLM + modern recipe | **~1.3–3x plausible remaining**: free-teacher distillation (likely the largest), cheap rephrasing net of generation, metadata conditioning (~1.5x), small mix tweaks | Partly claimed; not well measured against modern baselines |
| Unique-data efficiency, compute free | 5–13x (2025–26), community expects more | Crowded and fast-moving (Slowrun leaderboard); costs much more compute |

The gains do **not stack multiplicatively**. Filtering, rephrasing and mixing all partly push toward the same benchmark-aligned distribution. MiniPLM-style selection and distillation both use teacher knowledge.

---

## 11. Unclaimed openings, judged skeptically

Earlier verdicts in this repo to keep in mind: sample selection was already rejected as "too incremental" (memory note, 2026-12-20). Only openings whose ceiling can plausibly reach 2x+ in GPU math are listed.

### A. Self-generated or tiny-generator rephrasing, with generation FLOPs counted. Novelty: **UNCHECKED** (search budget ran out)
- **The claim to test:** can a generator no bigger than the student (or the student itself mid-training) produce rephrasings that keep most of Kang's 5–10x token gain? If so, the *net* compute gain stays near the token gain.
- **Nearby work:**
  - Kim et al. already show self-generated synthetic data mixed with real data helps in the data-constrained regime [V].
  - Kang et al. find generators above ~8B add nothing, but I did not see sub-1B generators tested [R].
  - SBP trains its own synthesizer [R].
- **What looks unclaimed:** an explicit **FLOP-inclusive** compute-to-target curve, generation included, in the *data-abundant* regime, as a function of generator size.
- **Ceiling:** ~2–3x net if small generators work; ~1x if they don't.
- **Feasibility:** generation needs a rented GPU. The training side fits the 100M–300M harness.
- **Risk:** small generators may just inject their own errors; Kang found rephrase-only training gives no speedup.
- **Next step:** a dedicated novelty check before building.

### B. Free-teacher distillation as a measured compute multiplier vs a modern CE baseline. Novelty: **PARTLY CLAIMED**
- **Already established:**
  - The principle (Busbridge [V]).
  - Large-scale evidence (Gemma 2: +7.4 points at 500B tokens [V]).
  - Practical caching (Sparse Logit Sampling [R]).
- **What I did not find:** tokens- or FLOPs-to-target at 100M–1B against a *tuned* Muon + WSD + FineWeb-Edu/DCLM baseline, with the teacher pass counted as a one-time amortized cost and the KL-vs-CE mix and top-K size swept.
- **Why it matters here:** it is the only data-side item whose ceiling plausibly exceeds 2x in GPU math, because the user doesn't pay to train the teacher.
- **Constraints:**
  - The student must share the teacher's tokenizer (e.g., a Qwen3 or Llama 3 family teacher).
  - The teacher pass over the corpus is rented-GPU work.
  - It is a "use a bigger model's knowledge" gain, not a new learning algorithm. Judge whether that counts as the kind of discovery wanted.

### C. Benchmark-agnostic "learnability per FLOP" selection. Novelty: **PARTLY CLAIMED**, likely capped
- WebOrganizer's 84% domain-effect result means nobody has a good measure of how much of curation's multiplier survives on *target-agnostic* held-out loss.
- Measuring that is cheap at 150M, and DataDecide says 150M rankings transfer about 80% of the time.
- A selector trained on that signal overlaps with Rho-1, MiniPLM difference sampling, and AutoData's agentic search.
- **Ceiling:** probably 1.2–2x over FineWeb-Edu. This is the "sample selection" family already judged incremental; listed for completeness.

### Not recommended
- **Porting Slowrun/hyper-epoch tricks to the compute-bound regime:** heavy weight decay and ensembles hurt when underfitting, and q0 already claims the ensemble→distill path. Expect ≤1.2x.
- **Curriculum:** mostly negative.
- **Synthetic pre-pretraining:** negative (2610.40051).
- **Diffusion for compute efficiency:** wrong currency.
- **The human-gap question:** important, but there is no tractable GPU-math path from a Mac.
