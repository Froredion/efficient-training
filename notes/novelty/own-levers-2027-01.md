# Novelty check: our own levers on top of the 024 recipe (2027-01)

Checked 2027-01-01. Base: the 024 recipe at d=384 (Muon+tst, oe 4M rows with rowrms, value residual, PKO, x₀, NorMuon, ve×2), 3.5405 ± 0.0032 at 50M tokens, ~4.1x vs the best-size AdamW (log 029–031). The goal is levers that come from **our own observations**, checked against the literature. Tags: **[V]** I read the source (abstract page or full HTML) this session; **[R]** search snippet or secondhand; **[V per X]** verified in an earlier note. Exchange rate: 1.05x ≈ 0.011 nats, 1.10x ≈ 0.022 nats; seed sd 0.003–0.006 (inventory §0).

---

## 0. Bottom line

1. **The best-grounded idea is a new one: the tables sit idle for 57% of the stream they could learn from.** The switch at the end of the tst phase gates them off (`group == 1` in `GPT.forward`). Phase 1 runs 3,050 steps × 4,096 positions × 4 tokens = 50M raw tokens, and the tables see none of them. They train only on phase 2's 37.5M positions. That is **~9 touches per row on average at 4M rows, ~2 at 16M**. Three log entries point the same way: 033 (the d=384 tables saturate past 8M rows, while d=576, which trains on 2.25x more tokens, gains 0.052 from the same rows), 027/028 (a longer tst phase hurts *because* the tables start later), and the over-encoding paper ("larger vocabulary requires longer training"). Nobody has combined n-gram tables with token superposition (compounding-pairs §2) [V per compounding-pairs.md]. **UNCLAIMED. Run it first.**
2. **Row-wise RMSprop probably wins through a rare-row step boost, not through "stale momentum" as the log guesses.** Both lazy optimizers bias-correct with the *global* step count. On a row's first touch, rowrms therefore steps ~4.5·lr·g/rms(g) and lazy Adam ~0.45·lr, a **10x difference**, and at ~9 touches per row most rows never leave that regime (calc from `OverEncoder.step`). The table LR (`--embed-lr`, 1e-2) has never been swept with rowrms. The principle (rare rows want bigger steps) is published for recsys and word embeddings. Its use on hashed n-gram tables in LM pretraining is not. **PARTLY CLAIMED**, cheapest test of the lot.
3. **Count-based ideas (A, B) are now much closer to claimed than the driver session assumed.** **COUNT** (Magnusson, Smith, Koh, [arXiv 2610.20456](https://arxiv.org/abs/2610.20456), Oct 2026) [V] builds a *parameter-free* input n-gram embedding: the count-weighted sum of the model's own unembedding rows for the top-8 next tokens, over 6 backoff orders. It reports 46–89% compute-equivalent gains in LM loss at 60M–1B. It also ran our idea A at 190M in pretraining (output late fusion with a learned weight) and found **no gain over applying it at inference only**. What is still open: counts on top of *learned* tables (COUNT never combined the two), and counts used to *fill* learned rows at the tst switch.
4. **Realistic total.** Central estimates for the seven ideas multiply to ~1.20x; with the Gundlach-style discount (realized log-gain ≈ 0.67) that is ~1.13x, so **4.1x → ~4.6x**. That is not 10x. The ideas with real upside (C2, B3) all make the tables learn more per FLOP. That is the one axis this study has shown to scale (018, 024, 033), and it is also the axis where the FLOPs metric is most lenient: keep the scoreboard's memory and bandwidth columns (log, 2027-01-01) next to every result.

## Ranked list

| Rank | Idea | Verdict | Ceiling on the recipe | P(≥1.05x) | Effort |
|---|---|---|---|---|---|
| 1 | **C2. Tables trained through the tst phase** (group-mean of oe rows, pooled before projection) + continuous input mix at the switch | UNCLAIMED | 1.02–1.10x | 0.45 | S |
| 2 | **E (own). Rare-row step size for the tables** (global vs per-row bias correction, β2, table-LR sweep) | PARTLY CLAIMED | 1.02–1.08x | 0.35 | S |
| 3 | **B. Count-derived table content**: B3 COUNT-style feature on top of the learned tables; B2 fill rows from counts at the tst switch | B3 PARTLY CLAIMED (COUNT alone is claimed; the combination is not); B2 UNCLAIMED | 1.02–1.12x | 0.30 | M |
| 4 | **C1. Progressive superposition 4 → 2 → 1** | PARTLY CLAIMED (used, never measured) | 1.00–1.04x | 0.15 | S |
| 5 | **A. Count-based n-gram prior in the logits / early n-gram teacher** | PARTLY CLAIMED (Li et al. 2022; COUNT's late fusion is a negative result) | 1.00–1.04x | 0.10 | M |
| 6 | **D. Row-wise RMSprop for tok, ve and head** | PARTLY CLAIMED (Adam-mini, recsys row-wise Adagrad) | 1.00–1.03x FLOPs; up to ~1.05x wall-clock on MPS | 0.10 | S |
| 7 | **F (own). n-gram-indexed value embeddings** | PARTLY CLAIMED (per-layer n-gram tables, Engram) | 1.00–1.03x | 0.08 | S |

I added two ideas of my own (E and F), each tied to a log observation. I considered and dropped two more: an in-window induction lookup (013 shows copying is learned early, its share falls to 0.14 by 10.6M, and PKO adds ~0 in the stack) and exact-ID rows for frequent n-grams (033 says collisions no longer limit d=384 past 8M rows, so it is a memory lever, not a FLOP lever).

---

## 1. C2 — let the tables learn during token superposition (rank 1)

**Observation.** `GPT.forward` computes `mem` only when `group == 1`. In phase 1 the input is the group mean of the token embeddings, and ve is group-meaned too (ve does train in phase 1). So the tables get no gradient for the first 25% of steps, which carry 57% of the raw tokens (50M of 87.5M). At the switch the input jumps from `tok` at full weight to `(tok + 8·mem)/9` with random rows, so 8/9 of the input is suddenly noise. (The val curves show fast recovery: tst 25% is at 4.097 at step 4000 vs no-tst 4.009, `runs/024`, `runs/028`.) 028 found a 40% phase worse, and 027's reading was that "the tables only train after the phase, so tst now competes with them".

**Closest work.**
- TST (Peng et al., [2605.06546](https://arxiv.org/abs/2605.06546)) [V per compounding-pairs.md]: lists n-gram hashing only in its taxonomy and tests no combination. Re-initializing the embeddings at the switch erases the gain (3B: 2.938 vs TST 2.676). Our switch is a partial version of exactly that: 8/9 of the input is freshly random.
- Over-encoding ([2501.16975](https://arxiv.org/abs/2501.16975)) [V per over-encoding.md]: "the larger vocabulary size requires longer training until the gains converge". That predicts table gains grow with occurrences per row.
- No paper found trains hashed n-gram tables under token superposition or patch-level training (compounding-pairs §2, TST × n-gram: none [V]; my searches this session found nothing either).

**Setting difference.** None to port. This is our own combination.

**Design.** The oe ids are computed on the raw stream, so every in-group bigram and trigram is a real contiguous n-gram. Mean-pool the gathered rows over each group *before* the projections (the projections are linear, so this is exact), then mix as in phase 2. Rowrms normalizes each row by its own gradient rms, so the 1/4 dilution from pooling does not shrink the steps.

**Ceiling: 1.02–1.10x.** Occurrences per row go up 2.3x. In 033, d=576 (2.25x the tokens) gained far more from rows than d=384 did, but width is confounded. The size of one row doubling at d=384 (−0.005 to −0.01) is a floor on what 2.3x more occurrences could be worth, and the doubled training length in 029 (recipe at 100M) suggests more. The risk is that rows learned under bag-prediction targets are mis-shaped for next-token prediction, and that tst's benefit (a simpler pre-pre-training distribution) shrinks if the tables make phase 1 easier.

**Accounting.** Clean. Pooling before projection costs the same FLOPs per position as phase 2. `flops_per_position` already charges phase 1 for the oe projections it does not run (it is phase-independent), so the charged FLOPs do not change at all. Table traffic in phase 1 rises 4x per position, so report the scoreboard's bandwidth column.

**Cheap experiment.** train2.py: a flag `--oe-in-tst` that gathers rows on the raw ids, mean-pools them over groups and projects. Optional `--oe-mix-ramp F` ramps the table share from 0 to 8/9 over the first F of phase 1, so the switch is continuous.
- Cells (d=384, 12,200 steps, 4M rows): recipe; `--oe-in-tst`; `--oe-in-tst --oe-mix-ramp 0.5`; `--oe-in-tst` with tst 40%. If the phase-length penalty was the tables starting late, the 40% cell should now match or beat 25%.
- Seeds: 1, then seeds 1 and 2 for any cell ≤ −0.006. On the MBP, also run 8M rows with `--oe-in-tst`: if saturation is a per-row occurrence limit, the 4M → 8M gap should widen from −0.006.
- **Kill:** every cell within ±0.004 of the same-machine recipe at one seed, and the tst-40% cell still ≥ +0.010 worse.

## 2. E (own) — the rare-row step size is the real table optimizer lever (rank 2)

**Observation** (024, plus reading `OverEncoder.step`). Rowrms beat lazy Adam by 0.011 nats at 1M rows while using a third of the memory. The log's guess is that a rarely-touched row's momentum is stale. But both optimizers bias-correct with the **global** step `t`, so c1, c2 ≈ 1 after ~100 steps, and the per-row moments start at zero:
- rowrms, first touch: v = 0.05·mean(g²), so the step is lr·g/(0.224·rms(g)) ≈ **4.5·lr** per unit-rms gradient;
- lazy Adam, first touch: m = 0.1·g, v = 0.05·g², so the step is lr·0.1/0.224 ≈ **0.45·lr**.

The gap is 10x on the first touch. It shrinks as 1/√(1−0.95ⁿ) for rowrms (3.2x at n=2, 2x at ~n=5) and approaches 1 only after ~20–50 touches. The tables see 37.5M positions per run, **~9 touches per row at 4M rows and ~2 at 16M** (calc), heavily skewed, so most rows live in this boosted regime. That is a second candidate explanation for the 033 saturation: past 8M rows a typical row gets one or two large, noisy, sign-like steps.

**Closest work.**
- Frequency-aware SGD (Li et al., ICLR 2022, [2110.04844](https://arxiv.org/abs/2110.04844)) [R, abstract snippet]: token-dependent LR inversely proportional to frequency, provable speedup under imbalance, evaluated on recommendation.
- Pinterest, [2505.05605](https://arxiv.org/abs/2505.05605) [R]: frequency-adaptive row-wise LR for ads embedding tables.
- Sparse momentum dynamics, [2605.28961](https://arxiv.org/abs/2605.28961) [R]: momentum on rare features decays between active batches, or drifts on stale gradients if raised. That backs the log's guess as a second effect.
- Adagrad (Duchi 2011) [R]: rare features get larger effective LR. FBGEMM/DLRM row-wise Adagrad [R].
- Nothing found on bias correction in lazy optimizers for hashed LM tables, or on the table LR for over-encoding under rowrms. The OE paper uses Adam on its tables [V per over-encoding.md]. The speedrun's #92 used table Adam betas (0.75, 0.95) and LR ×75 [V per stacking-inventory.md]: a large table LR, consistent with this story.

**Setting difference.** The prior work is recsys or word embeddings with an SGD/Adagrad baseline. Ours are hashed n-gram tables feeding a transformer, with compute measured at equal loss.

**Ceiling: 1.02–1.08x.** The axis has already paid 0.011 nats (Adam → rowrms). The table LR has never been tuned, and the boost's schedule (how big, how fast it fades) is an accident of β2 = 0.95.

**Accounting.** Clean: an optimizer change with no FLOPs and no memory (a per-row touch counter is one int per row, if used).

**Cheap experiment.** train2.py: expose the table β2 and an optional per-row touch count (`--oe-bc row|global`).
- Cells at d=384, 4M rows: (i) per-row bias correction, which removes the boost; (ii) β2 0.99 (first touch ~10x); (iii) β2 0.9 (~3.2x); (iv) table LR ×0.5 and (v) ×2, with the dense embedding LR unchanged (this needs a separate `--oe-lr`). 1 seed each, 3 seeds for the best.
- Reading: if (i) is worse by ≥0.006, the boost is the mechanism and the log's stale-momentum story is secondary.
- **Kill:** (i) within ±0.004 of the recipe, and none of (ii)–(v) better by ≥0.006.

## 3. B — count-derived content for the learned tables (rank 3)

**Closest work.** **COUNT** (Magnusson, Smith, Koh, [2610.20456](https://arxiv.org/abs/2610.20456)) [V, HTML]:
- f_t = (1/J) Σ_j Σ_k S(w_k | h_{t,j}) · B[w_k], with stupid-backoff scores, top K=8 next tokens, J=6 orders, and B the model's own unembedding. It is added to the token embedding at the input only, with no learned parameters, and counts come from the pretraining corpus.
- "Standard transformers without COUNT would need 46–89% more compute to achieve the same language modeling loss", at 60M–1B, D/N 10–40, via fitted L(N,D).
- Compared with learned over-encoding only at equal *learned-parameter* budgets, where COUNT is on the Pareto frontier. No equal-FLOPs head-to-head, and **never combined with learned tables**.
- Table memory: 17 GB for 60–190M, 798 GB for 370M–1B.

Also a patent on SVD-of-co-occurrence embedding init [R], and classic GloVe/SVD embedding init [R]. No work found that initializes or refreshes *hashed n-gram tables* from counts.

**Setting difference.** COUNT runs at 60M–1B with a trillion-scale count table and no learned memory. We have a 14M backbone, learned tables that already carry most of the gain, and counts only over the run's own 87.5M raw tokens.

**Variants.**
- **B1, init at step 0:** fill rows with a projection of each n-gram's next-token distribution. With a random head there is no meaningful basis to project into, so I expect ~0. Skip it, or run it only as a control.
- **B2, fill at the tst switch (UNCLAIMED):** this combines with the observation behind C2. At step 3,050 the head and tok embedding are trained, and the rows are still random. Set row_t = P_t⁺ · Σ_w p̂(w | ngram) · B[w] (P_t is that slice's projection; rescale to the row-rms of trained rows), using top-K counts from the raw tokens seen so far.
- **B3, COUNT on top of oe (combination unclaimed):** add COUNT's f_t (bigram + trigram backoff, K=8, over the run's own stream) as one more input term beside the learned tables.

**Ceiling: 1.02–1.12x.** COUNT alone is worth ~1.5–1.9x compute-equivalent in its setting, but the learned tables already hold much of the same information (the 023 overlap between ve and tables is the precedent for token-identity channels overlapping). B2 gains only if learned rows are still far from converged, which the ~9 touches per row suggests.

**Accounting risk (high).**
- The count table is memory that the FLOPs metric treats as free, like the oe tables. Charge it on the scoreboard's memory and bandwidth columns.
- Counts must come only from tokens the run itself consumes (≤87.5M raw). Counting the 950M-token set at zero cost would exploit "data is free" and must be reported as a separate row.
- B2 fills from counts over the whole run: it reads future data early but no extra data. State it.
- The f_t sum (K·J·d multiply-adds per position, ~10⁴ vs ~10⁸ for the model) should be added to `flops_per_position` for honesty, though it is negligible.

**Cheap experiment.** A counting script outside train2 (bigram/trigram top-8 next tokens with backoff scores over the 8-shard stream, restricted to the first 87.5M raw tokens in run order), plus train2 flags `--count-feat PATH` (B3) and `--count-fill PATH` (B2, applied at the tst switch).
- Cells: recipe, B3, B2, at 1 seed each. 3 seeds for the best if ≤ −0.008.
- **Kill:** both within ±0.004.

## 4. C1 — progressive superposition 4 → 2 → 1 (rank 4)

**Observation.** 028: phase length is flat from 10% to 25%, 40% is worse, and no-tst costs 0.037 (tst is worth ~1.18x in the stack). 015: at d=576, tst alone helps AdamW (1.15x). The 4 → 1 switch is abrupt, in both the input and the target distribution.

**Closest work.**
- TST [V per compounding-pairs.md]: two phases only. Recommends s ∈ [4, 8] and r ∈ [0.2, 0.4], with the optimal s drifting up with size.
- Patch-Level Training (Shao et al., ICLR 2025, [2407.12665](https://arxiv.org/abs/2407.12665)) [R]: fixed K=4, λ=2/3. It cites an earlier work that randomizes patch size at training time [R].
- A community model, OdinNext-138M ([HF card](https://huggingface.co/SLM-Records/joelhenwang__OdinNext-138M-Base)) [V], "anneals 4 → 2 → 1 over training" with no ablation and no isolated gain.
- Patch Diffusion uses progressive patch sizes, in images [R].

So the idea is used but unmeasured: **PARTLY CLAIMED**.

**Ceiling: 1.00–1.04x.** The phase-length curve is flat, so the two-phase schedule is not on a sharp optimum that a smoother schedule would unlock. Any gain is mostly the smoother switch, which C2's mix ramp also addresses. Run C1 after C2, because the two interact through the tables.

**Accounting.** Clean. Tokens per FLOP rise (s=2 phase), so report raw tokens too (the TST paper's point that it spends data).

**Cheap experiment.** train2.py: `--tst` accepts a schedule `4:0.15,2:0.15`.
- Cells: recipe (4 @ 25%), 4 @ 15% → 2 @ 15%, 4 @ 25% → 2 @ 15%. 1 seed each.
- **Kill:** no cell better by ≥0.006.

## 5. A — a count-based n-gram prior in the output (rank 5)

**Closest work.**
- **Li, Cai, Xu, Watanabe, "Residual Learning of Neural Text Generation with n-gram Language Model"**, Findings EMNLP 2022 ([2210.14431](https://arxiv.org/abs/2210.14431)) [V, ar5iv]: logits = φ(h) + α·log P_KN5, with α tuned on val; KenLM modified-KN 5-gram.
  - WikiText-103 (~101M tokens): ADP 247M 18.9 → 18.2 ppl; GPT-2-base 185M 22.2 → 21.3 (≈ −0.04 nats); probability interpolation is much worse (60.2).
  - For MT, an annealed α (→0 over 10k steps) beat a fixed α; for summarization, fixed was better.
  - **No claim about convergence speed or training compute**, and gains at a fixed training length only.
- **COUNT** App. B.1 [V]: additive and multiplicative (Li-style) late fusion with a learned weight, pretrained at 190M. It found "pretraining with late fusion does not beat inference-time late fusion", and the input-side COUNT beat both.
- kNN-LM (Khandelwal 2020) and infini-gram (Liu 2024): inference-time interpolation only [R].
- n-gram teacher / soft targets in pretraining: nothing found in two searches. Related: data noising as smoothing (Xie 2017) [R]. Transformers fit n-gram statistics of increasing order early (Nguyen 2407.12034; Bigram Subnetworks 2504.15471) [R].

**Setting difference.** Li's baseline has no n-gram input memory. Ours already gets hashed bigram and trigram identity at the input, which COUNT's results suggest is the better place for count information.

**Ceiling: 1.00–1.04x.** The 0.04-nat gain in Li et al. is at a fixed training length on a model without tables, and COUNT's direct test in pretraining came out null. An early teacher (anneal to 0 by the tst switch) can only shift the cheap early part of the curve, which the equal-loss metric barely rewards unless the gain persists.

**Accounting.** The prior adds V adds per position (~8k FLOPs, negligible) but needs a dense 8192×8192 bigram log-prob matrix (268 MB) plus sparse trigram backoff: memory, charged as such. If α stays > 0, the count model is part of the final model and must be in the memory column. An anneal-to-0 variant is clean.

**Cheap experiment.** train2.py: `--ngram-prior PATH,ALPHA[,ANNEAL]`, logits += α·log p_KN3(·|ctx), with α learnable (init 0.1, as in COUNT), applied only after the tst switch. Counts come from the run's own stream.
- Cells: learnable α, α annealed to 0 over phase 2's first 25%. 1 seed each.
- **Kill:** both within ±0.004 of the recipe. COUNT's null result makes this the expected outcome.

## 6. D — row-wise RMSprop for tok, ve and head (rank 6)

**Observation.** 024: rowrms beat lazy Adam on the tables. 027: ve costs +8.6% wall-clock on MPS for dense 8192×384 gradients plus Adam state. The recipe trains tok and ve with dense AdamW (lr 1e-2) and the untied head with AdamW at 3e-3 (the `other` group).

**Closest work.**
- Adam-mini (Zhang et al., ICLR 2025, [2406.16793](https://arxiv.org/abs/2406.16793)) [R, snippets]: embedding and output layers partitioned **by token**, one second moment per row, matching AdamW. That is D minus the momentum removal.
- Row-wise Adagrad is standard for recsys tables (FBGEMM/DLRM) [R]. Adafactor with β1=0 drops momentum [R].

**Setting difference.** The rare-row boost in E applies only to sparse, lazily updated rows. The head gets a dense gradient on every row every step through the softmax, so nothing carries over to it. With 4,096 positions per step and an 8k vocab, most tok/ve rows are touched every step, so the lazy part matters only for the Zipf tail.

**Ceiling: 1.00–1.03x on FLOPs.** On MPS wall-clock, up to ~1.05x if lazy ve updates remove most of its 8.6% overhead. That is a wall-clock lever, not a loss lever.

**Accounting.** Clean. It also saves optimizer memory (2 states → one scalar per row).

**Cheap experiment.** train2.py: `--embed-opt rowrms` (lazy, for tok + ve), `--head-opt rowrms` (dense, per-row).
- Cells: each alone, 1 seed, with the wall-clock timed with the Mac idle.
- **Kill:** loss worse by ≥0.006 for both, or equal loss with <3% wall-clock saved.

## 7. F (own) — n-gram-indexed value embeddings (rank 7)

**Observation.** 019/020: the value residual and x₀ shortcut carry the batch-2 stack and are worth more in company, because they route token identity forward. 021: ve×2 is worth 1.044x. 023: ve and bigger tables overlap (1.072x together vs 1.10x expected). 027: Engram-style injection of the oe memory into the residual at blocks 1 and 3 adds nothing. Idea: index one ve table by a hashed bigram instead of the token, so the values carry pair identity. It would be a lazy rowrms table at d=384 width.

**Closest work.** Per-layer gated n-gram tables (N-gram PLE) rising 1.53x → 1.62x at 299M → 1B [R per sparsity.md / stacking-inventory §4]. Engram multi-layer injection [V per over-encoding.md]. Speedrun value embeddings are token-indexed [V per stacking-inventory.md]. Hashed-n-gram *value* embeddings specifically: not found, so **PARTLY CLAIMED** (the n-gram-per-layer idea exists, this wiring does not).

**Ceiling: 1.00–1.03x.** Both neighbouring results (the 023 overlap, the 027 null) say the layer-0 input already carries what the tables know at depth 6.

**Accounting.** Each row is d values instead of a 48-wide slice, so at equal memory it gets 8x fewer rows. Compare at equal table memory, not only at equal FLOPs.

**Cheap experiment.** `--ve-ngram ROWS` replaces ve table 1 with a hashed-bigram table (rowrms). 1 seed at 1M rows.
- **Kill:** within ±0.004 of the recipe.

---

## Order of work

1. **E (i)–(v) and C2's first two cells together**, one seed each, same machine. E tells us whether the table optimizer is mis-set, and C2's gain would be measured under the wrong LR if it is.
2. **C2 on 8M rows (MBP).** If saturation lifts, the table-scaling story changes from "saturated" to "starved of occurrences".
3. **B3, then B2** (needs the counting script).
4. C1, A, D, F only if budget remains. Each has a prior below 0.15 of reaching 1.05x.

Bars as elsewhere in this study: screen at 1 seed; a cell ≤ −0.006 gets seeds 1 and 2; keep at ≥ 1.05x (≥0.011 nats) over 3 seeds; re-tune the Muon LR only for kept levers.

## Sources

- COUNT, [arXiv 2610.20456](https://arxiv.org/abs/2610.20456) (abstract and full HTML, including App. B.1) [V]
- Li et al. 2022, [arXiv 2210.14431](https://arxiv.org/abs/2210.14431) via [ar5iv](https://ar5iv.labs.arxiv.org/html/2210.14431), [ACL Anthology](https://aclanthology.org/2022.findings-emnlp.109) [V]
- OdinNext-138M model card, [Hugging Face](https://huggingface.co/SLM-Records/joelhenwang__OdinNext-138M-Base) [V]
- Frequency-aware SGD, [arXiv 2110.04844](https://arxiv.org/abs/2110.04844); Pinterest embedding tables, [arXiv 2505.05605](https://arxiv.org/abs/2505.05605); sparse momentum dynamics, [arXiv 2605.28961](https://arxiv.org/abs/2605.28961); Adam-mini, [arXiv 2406.16793](https://arxiv.org/abs/2406.16793); Patch-Level Training, [arXiv 2407.12665](https://arxiv.org/abs/2407.12665); Understanding Transformers via N-gram Statistics, [arXiv 2407.12034](https://arxiv.org/abs/2407.12034); Bigram Subnetworks, [arXiv 2504.15471](https://arxiv.org/abs/2504.15471) [R, search snippets]
- TST, over-encoding, Engram, speedrun #92: via `notes/novelty/compounding-pairs.md`, `notes/novelty/over-encoding.md`, `notes/frontier/stacking-inventory.md` [V per those notes]
- Our data: `notes/log.md` 013, 019–033 and the scoreboard entry; `runs/024/rowrms-4m.jsonl` and `runs/028/{notst,tst0.1}.jsonl` val curves (read only); `harness/train2.py` (`OverEncoder.step`, `GPT.forward`, `flops_per_position`, `build_optimizers`; read only)
