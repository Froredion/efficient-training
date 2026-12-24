# Novelty check: can "learning more per exposure" cut pretraining compute to equal loss?

Date: 2026-12-24. Candidate direction: LMs need hundreds to thousands of exposures to retain a fact and forget between exposures. If a model learned more per exposure, it would reach a given loss with fewer tokens, so fewer FLOPs. The repo's question: could this be a **≥2x compute-to-equal-loss gain in the compute-bound regime** (about 20+ tokens/param, single epoch), and would the gain hold or grow with N?

Evidence tags:
- **[V]**: read in the paper body during this check (arXiv HTML full text; for long papers the first ~100k characters, plus the appendix where noted).
- **[S]**: from a search-result extract or abstract only.
- **[R]**: recalled, or my own inference (labeled "my reading").

Low-precision methods are out of scope. One FP4 paper appears below **only** because its measurement design (exposure-binned facts inserted into FineWeb-Edu) is the template this note borrows, and because it shows that validation loss hides rare-fact differences. It is not proposed as a lever.

Overlap with `notes/frontier/data.md`: that note already covers rephrasing (Kimi, REWIRE, FinePhrase, Q1), repetition laws and "2 bits/param at 1000 exposures" as a one-line background fact. None of that is repeated here; this note is about per-exposure learning efficiency and whether it converts to loss and FLOPs.

Coverage:
- Body reads: Physics of LMs 3.3 and 3.1, Chang et al. 2024 (incl. appendix x-intercept tables), Zucchet et al. 2025, Tirumala et al. 2022, Kandpal et al. 2023, Christoph et al. 2025 ("From Data to Knowledge"), Kyutai's "Year of News" (Dec 2026), Memory Layers at Scale, Engram, Apple hierarchical memories, LmLm, Rho-1, ESLM, LFR, EntiGraph, knowledge-entropy decay, "Cram Less to Fit More", Memorization Window, "When to Review" (SRT), O'Neill et al. on continual fact writing, the FP4 rare-facts paper (measurement only).
- Snippet-only: Hubble, SMI, MiLe/InfoEntropy, TF-IDF loss, Kotha & Liang replay, internal-repetition paper, meta-learning-in-pretraining papers.
- Web searches (standard and extended) on exposures-per-fact, forgetting in pretraining, spaced repetition, token reweighting at iso-FLOPs, fast weights / meta-learning for pretraining, and loss decomposition by token type.

## 1. Verdict: PARTLY CLAIMED

**Already claimed, thoroughly:**
- The phenomenon: facts need ~100–1000 exposures; capacity ~1 bit/param at 100 exposures, ~2 bits/param at 1000 (Allen-Zhu & Li 3.3) [V].
- Acquisition by small accumulating increments, then power-law forgetting; long-tail facts sit below a "learnability threshold" interval (Chang et al.) [V].
- Per-exposure efficiency rises with model size *natively* (Tirumala; Chang 1B→7B; Christoph et al.; Kyutai) [V].
- Many interventions that raise **fact recall per exposure or per parameter**: data diversity / augmentation (3.1; O'Neill et al.), frequency flattening / pruning (Cram Less), memory layers and lookup tables (Meta memory layers, Engram, Apple hierarchical memories, LmLm), spaced replay in continual pretraining (SRT), curriculum over the population (Zucchet), hard-token selection (Rho-1, ESLM).

**Not claimed by anyone found:** a measurement that turns per-exposure fact-learning gains into a **total-FLOPs-to-equal-validation-loss multiplier in the compute-bound single-epoch regime, and its slope in N.** No paper decomposes general-text validation loss into the part that is exposure-limited (would fall if the same content were retained better) versus the rest, so nobody has a ceiling on what any "learn more per exposure" intervention can buy in loss. The two FLOP-matched loss results that exist (Engram, ESLM) are small (≈8% fewer steps; 16–34% FLOPs) and neither attributes its gain to per-exposure retention.

**The unclaimed angle, stated precisely:**
> In single-epoch FineWeb-Edu training at ≥20 tokens/param, measure (a) the **exposure-limited share of held-out loss**: bucket held-out tokens by how many times their supporting content (entity / long n-gram) occurred earlier in training, fit loss-vs-exposure per bucket, and compute the loss drop if every bucket behaved as if it had k× more exposures; convert that drop to a compute multiplier with the baseline's own loss-vs-compute curve. That is an **upper bound** on any per-exposure intervention. Then (b) test the cheapest per-exposure intervention (spaced replay of forgotten-but-learnable documents at fixed total tokens) against that bound. Report both as a function of N over ≥3 sizes with seeds.

**Caution on the prior: the published evidence leans against ≥2x.** My reading:
- Per-exposure fact interventions show large **probe** gains (1.3x facts, +10 EM, 2–4x "compute-equivalent" on QA) but **no paper reports a general validation-loss gain of comparable size**, and the FP4 measurement paper shows rare-fact loss can move 0.67–0.85 nats while total loss moves ~0.5% [V]. Facts are a small share of token-averaged loss.
- Every intervention with a size series has a **relative gain that shrinks with N** (memory-layer QA, SRT, LFR, Cram Less) [V], consistent with bigger models already learning more per exposure.

## 2. Closest works

| # | Paper | Method | Model sizes | Data regime | What was measured | Exposures-per-fact numbers | Scale trend | Code |
|---|---|---|---|---|---|---|---|---|
| 1 | **Physics of LMs 3.3**, Allen-Zhu & Li, ICLR 2025 ([2404.05405](https://arxiv.org/html/2404.05405)) | Synthetic biographies (bioS/bioR/bioD), bit-complexity of stored knowledge [V] | GPT-2 ~1M–0.5B; LLaMA, Mistral, MLP-less, MoE variants [V] | Synthetic only; **each fact repeated 100 or 1000 times** (heavily multi-pass) [V] | Bits of knowledge stored per param [V] | **≥2 bits/param at 1000 exposures (≤2.3); ≥1 bit/param at 100** (≤2x loss). LLaMA/Mistral gated MLP "1.3x worse" than GPT-2 at 100 exposures; removing MLP costs >1.5x at 100. Junk data (7/8): capacity loss ~20x at 100 exposures, 3x/1.5x/1.3x at 300/600/1000; prepending a domain token cuts 20x → ~2x [V] | Ratio ~2 "irrespective of depth or width": **flat in N** [V] | Not checked |
| 2 | **Chang et al.**, NeurIPS 2024 ([2406.11813](https://arxiv.org/html/2406.11813)) | Inject 120 fictional passages into OLMo batches every 100 steps; duplicate ×10, paraphrase ×10, once [V] | OLMo 1B, 7B at 170B / 500B / 1.5T-token checkpoints [V] | Resumed real pretraining, 4M-token batches; single-epoch-like [V] | Effectivity (immediate log-prob jump), retainability (decay) [V] | Acquisition by "accumulating the small increase of probability"; retention linear in log t (decay constants 0.20–0.26 duplication, 0.14–0.19 compositional at 7B). x-intercepts (tokens until fully forgotten) ~10^10.1–10^11.1 at 1B vs ~10^10.9–10^12.1 at 7B; batch 128 vs 2048 cuts them by 1–2.5 decades. Effectivity does **not** improve with more pretraining tokens [V] | **Effectivity improves 1B→7B**, forgetting slower at 7B [V] | Not checked |
| 3 | **Zucchet et al.**, 2025 ([2503.21676](https://arxiv.org/html/2503.21676)) | Synthetic bios; vary population imbalance α and a warm-up curriculum [V] | Small 8-layer default, plus 163M and 400M [V] | Synthetic, many passes [V] | Plateau length, knowledge loss/accuracy [V] | Plateau length grows ~linearly with population; imbalance α≈0.6–0.8 shortens plateau but **uniform is best for final knowledge**; warm-up on a subset gives "significant gains" (no % in text) [V] | "Depends more on the data distribution than on model size" [V] | Not checked |
| 4 | **Tirumala et al.**, NeurIPS 2022 ([2205.10770](https://arxiv.org/html/2205.10770)) | Exact-token memorization dynamics [V] | 125M–13B [V] | WikiText-103 (multi-epoch, 100B tokens on 103M) and RoBERTa corpus (39B, 300B tokens) [V] | Epochs to memorization threshold, forgetting baseline [V] | Counts only in figures. Spaced repetition changes forgetting baseline ~10⁻³ (negligible); repeated injection ~10⁻² [V] | **Larger models memorize faster and forget less**, at fixed LR too [V] | fairseq-based (not checked) |
| 5 | **Christoph et al.**, "From Data to Knowledge", 2025 ([2506.16912](https://arxiv.org/html/2506.16912)) | Power-law fit of BEAR fact recall vs corpus co-occurrence count [V] | GPT-2, LLaMA, xLSTM, Mamba2 at ~170–250M and ~355–432M [V] | 5B tokens Wikipedia (~10–30 tok/param) [V] | Sample-efficiency slope α_m, frequency-weighted accuracy [V] | α_m: LLaMA 0.103 → 0.120 (small → medium), GPT-2 0.084 → 0.098. Low-frequency (<1024 occurrences) accuracy LLaMA 29.1 → 32.7% [V] | **Rises with N** (2 sizes); LLaMA best per param [V] | Not checked |
| 6 | **Kyutai, "Continual Learning from a Year of News"**, Dec 2026 ([2612.34737](https://arxiv.org/html/2612.34737)) | Weekly CPT on 13.2B tokens of 2025 news; 207k QA facts [V] | Helium 6B; Gemma 3 1B/4B; OLMo 2 1B/7B [V] | Continued pretraining, 3 epochs/week (plus a 1-epoch run) [V] | EM at last stating week, retention [V] | Median 12 stating docs/fact; EM 7.6–8.7% at 1–3 docs vs 25.2–29.6% at 44+. Retention ~60% at +1 week, ~30% at +20 regardless of doc count; later answer mentions drive retention (41.5% vs 8.3%). ~55k of 80k facts with 5–32 docs never learned [V] | 1B models reach **about half** the EM of 4B/7B; retention similar [V] | Not checked |
| 7 | **Memory Layers at Scale**, Berges et al., ICML 2025 ([2412.09764](https://arxiv.org/html/2412.09764v2)) | Replace some FFNs with product-key memory (1M–64M keys) [V] | 134M–1.3B base (1T tokens), 8B [V] | Compute-bound-ish, 1T tokens [V] | NQ/TQA EM; NLL of QA answers; downstream [V] | NQ 0.91 → 3.16 (134M), 7.76 → 13.68 (1.3B); claims match dense with ~2–4x compute **on QA** [V]. **No general validation loss reported** [V] | My reading of Table 1: relative NQ gain **falls** +247% → +76%, TQA +144% → +31%, 134M → 1.3B; 8B gains "more pronounced earlier in training" [V/R] | Meta lingua (not checked) |
| 8 | **Engram**, DeepSeek, Jan 2026 ([2601.07372](https://arxiv.org/html/2601.07372v1)) | N-gram hashed lookup memory, sparse budget split with MoE [V] | 9.9B/993M-active iso-FLOP sweep; 27B and 40B at 3.8B active [V] | 262B tokens (compute-bound for the active params) [V] | **Validation loss at iso-FLOPs**, benchmarks [V] | n/a. Loss 1.7248 → 1.7109 at 6e20 FLOPs; 27B: 1.634 → 1.622; same loss at 46k vs 50k steps (my reading: **~8% fewer steps, ~1.09x**) [V/R] | Not quantified; gap "widens toward end of training" for 40B [V] | [deepseek-ai/Engram](https://github.com/deepseek-ai/Engram) [S] |
| 9 | **Cram Less to Fit More**, Ye, Feldman, Talwar (Apple), Apr 2026 ([2604.08519](https://arxiv.org/html/2604.08519)) | Loss-based fact selection; flatten fact-frequency distribution [V] | 110M, 335M, 1.3B [V] | Synthetic phonebook; **Wikipedia 3B tokens × ~8 epochs** (multi-epoch; flag) [V] | Facts memorized; NLU [V] | 110M memorizes **1.3x more facts** (929 vs 696), "matching a 10x larger model"; brings synthetic facts close to 2 bits/param. **No loss/perplexity reported** [V] | Gains largest for small (capacity-limited) models [V] | Not checked |
| 10 | **LmLm**, ICLR 2026 ([2505.15962](https://arxiv.org/html/2505.15962v2)) | Offload fact values to an external DB; mask them from loss [V] | 124M–382M [V] | 3B Wikipedia × 8 epochs (multi-epoch; flag) [V] | FactScore, T-REx, perplexity [V] | FactScore +9.5 to +20.5; "average perplexity reduction of 1.98 points" (values in figures only) [V] | Not stated | Not checked |
| 11 | **Apple hierarchical memories**, 2025 ([2510.02375](https://arxiv.org/html/2510.02375)) | Per-cluster FFN memory blocks fetched by retrieval [V] | 160M / 410M / 1.4B anchors; 4.6–21.1B memory banks [V] | DCLM ~1.1T tokens + 1.1T for memories [V] | Knowledge benchmarks, Wiki-En perplexity [V] | 160M: Wiki ppl 17.2 → 14.2 (410M baseline 13.9). Memory pretraining <1.7x compute of the 160M; extra tokens confound [V] | Wiki ppl gain 17.2→14.2 (160M), 13.9→12.4 (410M), 10.8→10.2 (1.4B): **shrinks with N** (my reading) [V/R] | Not checked |
| 12 | **SRT, "When to Review"**, Aug 2026 ([2608.17530](https://arxiv.org/html/2608.17530)) | SuperMemo-2 per-example replay intervals [V] | TinyLlama 1.1B, Llama-3.2-3B [V] | **Continued pretraining** of instruct models, budget-matched replay [V] | Old/new QA accuracy [V] | Old-Wiki gain over uniform replay +23.8 pts (1.1B) vs +5.4 (3B); +3.5% wall-clock over uniform replay. No validation loss [V] | **Shrinks with N** ("larger at the smaller model scale") [V] | Not checked |
| 13 | **Memorization Window**, TII, Jul 2026 ([2607.04969](https://arxiv.org/html/2607.04969)) | Reuse a sample only after a "retention window" τ\* [V] | 100M [V] | FineWeb 500GT rollbacks; HQ math reused 30–190 epochs (data-starved; flag) [V] | Loss under reuse; MATH500 [V] | τ_ret ≈ 1–5B tokens; with enough spacing, repeated data's loss "decreases at the same rate as the full dataset" (figure only). No fact recall [V] | Model-size effect hypothesized, not measured [V] | Not checked |
| 14 | **ESLM**, 2025 ([2505.19893](https://arxiv.org/html/2505.19893)) | Entropy/loss-based token selection, scoring pass counted [V] | GPT-2 124M–1.5B [V] | SlimPajama-6B (≤50 tok/param; epochs not stated) [V] | **FLOPs to equal validation loss** [V] | n/a. −22.5% FLOPs at 350M; −16.5% (Ada-ESLM, 124M); −34% with KD at 774M [V] | No per-size series in text [V] | Not checked |
| 15 | **Rho-1**, NeurIPS 2024 ([2404.07965](https://arxiv.org/html/2404.07965)) | Reference-model excess-loss token selection [V] | 1.1B, 7B [V] | **Continued pretraining only** (15B math, 80B general) [V] | Downstream accuracy [V] | "Up to 10x faster" to baseline math accuracy; reference-model compute not counted; no from-scratch or general-loss result [V] | Not stated | Released (not checked) |
| 16 | **LFR pedagogy**, 2024 ([2409.06131](https://arxiv.org/html/2409.06131)) | Learn → focus on high-perplexity clusters → review [V] | Llama 120–500M; GPT-2 124M–1.5B [V] | Llama: single epoch, 9.8B tokens (~20–80 tok/param) [V] | Perplexity, downstream [V] | n/a. "5%–19% of the training tokens" but baselines at different token budgets; **no FLOPs** [V] | Perplexity gain 4.92 → 1.40 from 124M → 1.5B: **shrinks** [V] | Not checked |
| 17 | **EntiGraph** (synthetic CPT), ICLR 2025 ([2409.07431](https://arxiv.org/html/2409.07431)) | GPT-4 entity-graph synthetic data from a small corpus [V] | Llama 3 8B [V] | **1.3M-token source → 455M synthetic** (extremely data-starved; flag) [V] | QuALITY closed-book QA [V] | 39.5% → 56.2%; log-linear in synthetic tokens. Generation cost not reported [V] | n/a | Released (not checked) |
| 18 | **Physics of LMs 3.1** ([2309.14316](https://arxiv.org/html/2309.14316)) | Augmentation (multiplicity, permutation, full name), mixed training [V] | 124M–682M GPT-2 [V] | Synthetic, 540–1350 passes [V] | Extraction after finetuning [V] | 5 diverse bios/person: 9.7% → 96.6% extraction; "celebrity helps minority" 4.4% → 86.8% [V] | n/a | Not checked |
| 19 | FP4 rare facts (measurement template only), Nov 2026 ([2611.12832](https://arxiv.org/html/2611.12832)) | Bios in 9 exposure bins (2^0–2^8) inserted into FineWeb-Edu [V] | 12M, 40M, 100M [V] | Natural mix 1B tokens, ~24 tok/param; synthetic 0.7–5.1 [V] | Exposures to reach recall levels; loss [V] | Rare-fact (1–4 exposures) extra loss 0.67–0.85 nats while total loss moves ~0.5%; forgetting explicitly not modeled [V] | Mixed; seed noise dominates at 12M [V] | Not checked |

Background facts used, re-checked:
- **Kandpal et al.** ([2211.08411](https://arxiv.org/html/2211.08411)): BLOOM-176B TriviaQA accuracy 25% → >55% as relevant docs go 10^1 → 10^4; log-linear extrapolation needs >10^18 params to reach human/supervised level on rare NQ questions [V]. Scale alone is a terrible lever for the long tail.
- **Lu et al., fact-memorization scaling laws** ([2406.15720](https://arxiv.org/html/2406.15720)): capacity linear in N; below ~35 epochs models "almost can not accurately memorize facts"; saturation near 1000 epochs [V]. Atomic triples, not natural text.
- **Knowledge-entropy decay** ([2410.01380](https://arxiv.org/html/2410.01380)): OLMo-1B acquisition falls 25.2% → 18.8% and forgetting rises 10.5% → 19.5% from step 118k to 738k [V]. Per-exposure learning gets *worse* late in training.
- **O'Neill et al.** ([2607.11020](https://arxiv.org/html/2607.11020)): varied examples instead of repeated statements raise retention after 20 sequential writes by 37.6 pts (1% → 46% strict) [V]. Finetuning, Qwen3-4B.
- **Carlini et al. 2022 / Biderman et al. 2023**: extractability grows log-linearly with duplicates and with model size; memorization of a sequence is poorly predicted from small models [R].
- **Hubble** ([2510.19811](https://arxiv.org/abs/2510.19811)): memorization set by frequency relative to corpus size ("dilution"); early-inserted data is forgotten without re-exposure [S].

## 3. Does any intervention reduce total pretraining FLOPs to equal loss?

Separate the currencies: **fact recall on a probe** versus **validation loss on general text at counted FLOPs**.

**Fact recall gains (large, but not loss):** Memory layers (2–4x "compute" on QA, no general loss) [V]; Cram Less (1.3x facts, no loss, 8 epochs) [V]; LmLm (+10–20 FactScore, 8 epochs, perplexity only in figures) [V]; SRT (CPT only, no loss) [V]; EntiGraph (data-starved CPT) [V]; Rho-1 (CPT, downstream, reference model uncounted) [V]. **None of these shows a compute-to-equal-loss number in the compute-bound regime.**

**FLOP-counted loss results that exist:**
- **Engram:** iso-FLOP validation loss −0.0139 at 6e20 FLOPs; same loss in ~8% fewer steps at 27B (my reading of Table 2, ~1.09x) [V/R]. This is a memory/lookup architecture, i.e. more *capacity per FLOP*, not demonstrably more *learning per exposure*.
- **ESLM:** −16.5% to −22.5% FLOPs to equal validation loss (1.2–1.3x), scoring counted; −34% only with a distillation teacher [V]. Token selection, regime ≤50 tok/param, epochs unstated.
- **Apple hierarchical memories:** Wiki perplexity at 160M nearly matches a 410M baseline, but with up to 1.7x training compute and 2x tokens; gain shrinks with N [V].
- **LFR:** claims 5–19% of tokens but against baselines at different budgets and no FLOPs [V]. Not usable as a compute number.

**Ceiling argument (my reading, [R]):**
1. In a Chinchilla-form loss L = E + A/N^α + B/D^β, a uniform k× increase in the value of every token is exactly a k× compute gain. "Learn more per exposure" does not raise the value of every token: it only helps content that **recurs** within the run (an entity or fact seen r ≥ 2 times) and that the model has spare **capacity** to store (≤2 bits/param, [V] 3.3). At 20 tok/param a 25M model sees 500M tokens of FineWeb-Edu, whose knowledge content far exceeds 50 Mbit; the model is capacity-bound on knowledge, so better per-exposure retention mostly changes *which* facts are stored (Cram Less's mechanism), not how many.
2. Going from the 100-exposure to the 1000-exposure regime at most doubles bits stored per param ([V] 3.3). Even a perfect per-exposure learner therefore at most doubles knowledge stored at fixed N, and knowledge is a small share of token-averaged loss (FP4 paper: large rare-fact loss gaps move total loss ~0.5% [V]).
3. Bigger models already learn more per exposure and forget less (Tirumala, Chang, Christoph, Kyutai) [V], and every size series of an intervention shows a **shrinking relative gain** (memory-layer QA, SRT, LFR, Cram Less, Apple memories) [V]. So the gain is more likely to shrink than grow toward the frontier.
4. Net: my estimate of the ceiling for a pure per-exposure intervention in the compute-bound regime is **~1.05–1.3x** in compute-to-equal-loss, with the burden of proof on anything above that. The 2x+ number would need either most of the reducible loss to be exposure-limited (unmeasured, and the FP4 data point argues against it) or a capacity increase, which is a different lever (memory layers, Engram, which so far give ~1.1x at iso-FLOP in loss).

The one thing nobody has measured is the size of point 2's "share" directly, as a function of N. That is the publishable, cheap part.

## 4. Searched and not found

- A decomposition of general-text validation loss into exposure-limited (recurring-content) vs non-recurring tokens, or any estimate of the fraction of reducible loss that is "knowledge", at any scale.
- Any from-scratch, single-epoch, ≥20 tok/param study where a per-exposure intervention (spaced replay, forgetting-aware sampling, fact-token upweighting, fast weights, meta-learning) reports FLOPs to equal validation loss. SRT is CPT-only; Memorization Window is multi-epoch and loss-only; MiLe/InfoEntropy and TF-IDF-weighted CE report downstream deltas [S]; Clark et al.'s fast-weight layers (2022) report perplexity at near-equal compute, not a compute multiplier [S]; first-order MAML in pretraining (Africa et al. 2025) is exploratory, single seed, NER evaluation [S].
- Any intervention whose relative per-exposure gain **grows** with N. All size series found shrink.
- A spacing-effect measurement for fact recall inside pretraining (Tirumala found spacing changes the forgetting floor by ~10⁻³ [V]; SRT is CPT; Kyutai finds spreading docs over 2–4 weeks matters much less than their number [V]).
- A repo or blog reproducing Allen-Zhu & Li's 100 vs 1000 exposure capacity numbers on natural text at 20 tok/param.

## 5. Mac-scale experiment for the open angle

Goal: measure the **upper bound** on compute-to-equal-loss from better per-exposure retention, and its trend over N, before building any intervention. All runs on FineWeb-Edu with the repo's 8k BPE (`scripts/retokenize.py`), single epoch, 20 tokens/param; artefacts on `/Volumes/KINGSTON` (`scratch/`, `caches/`), check it is mounted first.

**Sizes and budget (calc).** Non-embedding N ≈ 3M, 8M, 25M; tokens 60M / 160M / 500M. At ~10k tok/s for the largest (per `notes/frontier/data.md`), the 25M run is ~14 h; the smaller ones 1–4 h. Seeds: 3 at 3M/8M, 2 at 25M. Plus a baseline token sweep at each N (0.5x, 1x, 2x tokens; the 2x at 25M is ~28 h) to build the loss-vs-compute curve. Total roughly 5–7 Mac-days.

**Probe.** Insert synthetic biographies into the stream as in the FP4 paper's natural regime: persons split into exposure bins 2^0…2^8, ~5–7% of tokens, held-out templates for recall [V design]. Validation loss is measured on held-out FineWeb-Edu documents **without** biographies.

**Phase A: the ceiling (no new method).**
1. Index the training stream (suffix array over token IDs; 500M tokens ≈ 1 GB, index a few GB on the SSD). For every held-out validation token, count how often its preceding 8–16-gram (and, separately, named entities via a cheap tagger) appeared in the training tokens seen before each checkpoint.
2. Fit per-bucket loss as a function of prior exposure count r, at each checkpoint and N.
3. Counterfactual: replace each bucket's loss with the fitted loss at k·r (k = 2, 4, 10), holding the never-seen bucket fixed. ΔL(k) is the most a k× per-exposure-efficiency intervention could buy.
4. Convert ΔL(k) to a compute multiplier through the baseline's own token sweep (tokens needed to reach L − ΔL(k)).
5. Report M_ceiling(k, N) with seed CIs, and the share of reducible loss in r ≥ 2 buckets.

**Phase B: the cheapest real intervention, only if Phase A allows ≥1.5x at k = 4.**
- Forgetting-aware spaced replay at **fixed total tokens**: 15% of each batch is replaced by documents seen 1–5% of the run earlier whose loss rose most since their last visit (cheap: reuse the stored per-document loss from the forward pass, no extra scoring FLOPs). Controls: uniform replay at the same 15%, and baseline.
- Metrics: held-out loss → compute multiplier via the token sweep; bio recall per exposure bin; fraction of Phase A's ceiling captured.

**What kills it:**
- Phase A: M_ceiling(k = 4) < 1.3x at every size, or a ceiling that falls from 3M to 25M. Either means no per-exposure method can reach 2x in this regime; stop and record the bound (itself a useful negative).
- Phase B: gain < 2 seed SDs or < 1.1x at 25M, or a gain that shrinks with N like every published series.

**Limits.** 3M–25M spans under one decade, so this is a sign check on the slope, not a frontier extrapolation. n-gram recurrence is a proxy for "the same fact"; paraphrased recurrences are missed, so the ceiling is biased low. Cross-check with the bio probe, where exposures are exact.

## Sources

- Physics 3.3: https://arxiv.org/html/2404.05405 ; Physics 3.1: https://arxiv.org/html/2309.14316
- Chang et al.: https://arxiv.org/html/2406.11813 ; Zucchet et al.: https://arxiv.org/html/2503.21676 ; Tirumala et al.: https://arxiv.org/html/2205.10770 ; Kandpal et al.: https://arxiv.org/html/2211.08411
- Christoph et al.: https://arxiv.org/html/2506.16912 ; Kyutai news: https://arxiv.org/html/2612.34737 ; Lu et al.: https://arxiv.org/html/2406.15720 ; knowledge entropy: https://arxiv.org/html/2410.01380
- Memory layers: https://arxiv.org/html/2412.09764v2 ; Engram: https://arxiv.org/html/2601.07372v1 ; Apple memories: https://arxiv.org/html/2510.02375 ; LmLm: https://arxiv.org/html/2505.15962v2
- Cram Less: https://arxiv.org/html/2604.08519 ; SRT: https://arxiv.org/html/2608.17530 ; Memorization Window: https://arxiv.org/html/2607.04969 ; O'Neill et al.: https://arxiv.org/html/2607.11020
- Rho-1: https://arxiv.org/html/2404.07965 ; ESLM: https://arxiv.org/html/2505.19893 ; LFR: https://arxiv.org/html/2409.06131 ; EntiGraph: https://arxiv.org/html/2409.07431
- FP4 rare facts (measurement only): https://arxiv.org/html/2611.12832
- Snippet-only [S]: Hubble https://arxiv.org/abs/2510.19811 ; SMI https://arxiv.org/abs/2502.04066 ; MiLe https://arxiv.org/abs/2310.19531 ; TF-IDF CE https://arxiv.org/abs/2609.11029 ; Kotha & Liang replay https://arxiv.org/abs/2603.04964 ; internal repetition https://arxiv.org/abs/2606.24998 ; meta-learning pretraining https://arxiv.org/abs/2508.02189 ; Clark et al. FWL https://aclweb.org/anthology/2022.emnlp-main.661.pdf
