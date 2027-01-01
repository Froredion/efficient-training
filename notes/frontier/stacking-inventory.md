# Stacking inventory: untested levers that could add ≥1.05x on top of Muon+tst

Written 2026-12-27. Goal: rank levers **not yet measured here** by expected compute-to-equal-loss gain on top of the current best stack (Muon+tst = 1.47x over tuned AdamW, d=384×6, ~4.7 tokens/param, seq 256, batch 16, 8k BPE), against a tuned baseline. Loss per FLOP only: throughput, kernel and precision levers are excluded. Already measured and not repeated: Muon, tst, seqwarm, hashed bigram (`--ngram`), EMA instead of decay, depth growth, top-k MLP, MoE branch, backward compression (`notes/log.md`, `notes/novelty/*`).

Tags: **[V]** read on the source page this session (speedrun README table, record READMEs and logs, arXiv abstracts, blog). **[V per X]** verified in an earlier note. **[R]** recalled or snippet only. **(calc)** my arithmetic.

---

## 0. Bottom line

1. **Our exchange rate.** Tuned AdamW at d=384 goes from 3.815 (50M tokens) to 3.654 (100M): 0.16 nats per doubling, so **1.05x ≈ 0.011 nats and 1.10x ≈ 0.022 nats** (calc, `runs/010`). Seed sd is 0.003–0.006, so a 1.05x lever needs 2–3 seeds per cell to resolve.
2. **The speedrun is the right prior.** It runs at about 6 tokens/param, close to our 4.7, and has used Muon, ReLU², QK-norm and untied heads since late 2024. So each record's gain is already "on top of" most of our stack. At its 2025–26 step counts (1,200–2,400), "−40 steps" is about 2%.
3. **Four things in `train2.py` look underpowered rather than tested:**
   - **(a)** The `--ngram` table has only `VOCAB` = 8,192 rows. That hashes ~67M possible bigrams into 8k rows, so the "~1.0x" n-gram result in 007 says little about n-gram tables. The speedrun's #62 used 5x vocab rows (1765 → 1600 steps); #92 used 84.6M rows.
   - **(b)** Muon runs with **wd = 0** (`build_optimizers` never passes `--wd`), while the AdamW baseline has 0.1.
   - **(c)** QK-norm has no learnable gain and uses the default 1/√64 scale, so attention logits are capped at ±8.
   - **(d)** Muon momentum is a constant 0.95, with no warmup.
4. **Central estimate: the top 12 levers give ~1.6x by multiplication and ~1.35x after a Gundlach-style discount** (realized log-gain ≈ 0.67 of predicted, 2511.21622 [V per compounding-general.md]) (calc). That takes the stack from 1.47x to roughly **2.0x, not 10x**. The levers that could take a big step need more parameters per FLOP (fixed MoE, per-layer n-gram tables, value embeddings) or more data per FLOP (§4). Under a FLOPs-only metric those parameters are free, so a second, parameter-aware column is needed to keep them honest.
5. **Accounting traps before building anything:**
   - `flops_per_position` counts every 2-D parameter whose name does not start with `tok`/`ngram`. New lookup tables (value embeddings) must be named so they are excluded, or they are wrongly charged as matmuls.
   - Optimizer FLOPs (Newton–Schulz, SOAP eigendecompositions) are not counted at all. That is fine for Muon variants but flatters SOAP/Shampoo.
   - In the tst phase the input is a mean of embeddings, so smear, value embeddings and n-gram inputs need a defined "group" version, or must be switched off until the switch.

---

## 1. What the speedrun records measured in loss per step

Step counts come from the record logs and READMEs ([README table](https://github.com/KellerJordan/modded-nanogpt) [V]). Only records that changed loss per step are listed. Window, YaRN, FlexAttention, FP8, kernel and communication records are skipped: at seq 256 and FLOP accounting they don't apply.

**Record #9 at fixed 3,200 steps** (2024-11-06 logs, each item added in sequence [V]). Shortening 4,578 → 3,200 steps cost +0.051 loss, so 0.14 nats per e-fold at that point (calc). Speedup equivalents below are (calc):

| Added item | Val loss | Δ | ≈ step equivalent |
|---|---|---|---|
| (3,200-step base) | 3.3274 | | |
| value residual (v ← ½v + ½v₁ from layer 1) | 3.3151 | −0.012 | 1.09x |
| learnable λ on the value residual | 3.3065 | −0.009 | 1.06x |
| embed shortcut (x ← λ₀x + λ₁x₀ per block) | 3.2972 | −0.009 | 1.07x |
| Muon momentum warmup (0.85 → 0.95) | 3.2844 | −0.013 | 1.09x |
| tanh logit softcap 30 | 3.2791 | −0.005 | 1.04x |

**Later records** ([V] READMEs unless marked):

| # | Change | Reported | ≈ gain |
|---|---|---|---|
| 8 | Untie embed and head | 5,100 → 4,578 steps | 1.11x (already have) |
| 11 | U-net skips + 2x LR | 3,242 → 3,000 steps | 1.08x (LR confounded) |
| 14, 15 | Value embeddings (463M params, 9,216 active per token), U-net-patterned VEs | 4.66 → 3.95 min | step count not given |
| 18 | Softcap 30 → 15 | 1,490 → 1,390 steps | 1.07x |
| 20 | Attention scale 0.12 instead of 1/√d; Adam eps 1e-10 | −20 steps; −10 steps (of ~1,400) | 1.014x; 1.007x |
| 26 | Batches aligned to EoS | 1,770 → 1,750 | 1.01x |
| 28 | Sparse attention-output gate (12 residual dims → per-head sigmoid) | 1,750 → 1,695 | 1.03x |
| 34 | Smear (x_t += λσ(gate)·x_{t−1}) | −15 steps, "closer to 5" when loss-controlled | ≤1.01x |
| 38 | Polar Express instead of Newton–Schulz | −10 steps | 1.006x |
| 40 | Backout (subtract λ·x at layer 8 before the head) + retune | 2,380 → 2,290 | 1.04x |
| 41, 42 | NorMuon (per-neuron second-moment normalization after orthogonalization) | 2.358 → 2.313 min | ~2% |
| 43, 50 | Cautious weight decay (decay only where sign(update) = sign(w)), scheduled with the LR; then on Adam params | −40 steps; −20 steps | 1.02x; 1.01x |
| 46 | Batch-size schedule | −65 steps | tokens, not relevant at batch 16 |
| 49 | Partial key offset (shift keys +1 position on the non-rotary dims) | −50 steps, with others | ~1.03x |
| 53 | MTP with no extra params: CE weights [1, .5, .25→0] → [1, .5→0] → [1] | −80 steps | ~1.04x |
| 54 | Asymmetric logit rescale 23σ((z+5)/7.5) | −40 steps | ~1.02x |
| 55 | Gates on value embeddings and skip | −35 steps | ~1.02x |
| 58 | Paired-head attention | −65 steps | ~1.035x |
| 62 | Bigram hash embedding (5x vocab rows) | 1,765 → 1,600 | 1.10x |
| 73, 77 | Partitioned hyperconnections → one saved activation | 1.496 → 1.435 min | small |
| 80 | Muon on Q/K per head pair | −10 steps | 1.007x |
| 81, 85 | MUDD dense dynamic skips; MUDD gates + DC-MHA | 1,480 → 1,430 at matched loss | 1.035x, then −4% time |
| 82 | Learnable XSA (remove the self-value component) | −30 steps | 1.02x |
| 88 | Prefix-token-prediction auxiliary loss | 1.256 → 1.243 min | ~1% |
| 92 | ANVIL2 ablation, removal Δ in millinats: 84.6M-row n-gram table **+35.8**; tail EMA/averaging endgame **+20.2**; ANVIL update rule vs Muon +4.9; sampled softmax + prefix CE −2.4 (removing it *improves* loss; its win is head FLOPs) | | |
| Medium track | SNOO lookahead −60 of 5,690 steps; EMA of Muon updates −80 of 5,690 | | ~1.01x each |

The medium track (350M) took a bulk port of the 2025 short-track features with zero tuning: −25% runtime [V]. That is weak evidence that these features transfer upward. Nothing tells us whether they transfer *downward* to 5–25M.

[METR's note](https://metr.org/notes/2026-04-21-ai-rd-nanogpt-progress/) classifies records by depth and provenance only: it gives no loss-per-token split [V]. The [LessWrong post](https://www.lesswrong.com/posts/j3gp8tebQiFJqzBgg/how-the-nanogpt-speedrun-wr-dropped-by-20-in-3-months) gives seconds only: dynamic window ~4 s, heterogeneous batch ~4 s, document alignment ~3 s, backout ~2 s, smear ~1.5 s, Polar Express ~1 s, sparse attention gate ~0.5 s [V].

---

## 2. Ranked inventory

Rank = central ceiling × my P(survives tuning at 5–25M, seq 256, on top of Muon+tst). Ceiling is on top of our stack. Effort: S < 1 day, M a few days, L a week or more.

| Rank | Lever | Mechanism | Claimed gain, scale | Overlap with our stack | Survives 5–25M / seq 256? | Effort | Ceiling on our stack |
|---|---|---|---|---|---|---|---|
| 1 | **Bigger hashed n-gram table** (rows ≫ vocab, e.g. 64–512k; separate Adam LR; optional trigram) | Zero-FLOP token-pair memory | #62: 1.10x at 5x vocab rows [V]; #92: +36 millinats from 377k → 84.6M rows [V]; Chorus 1.34x at 16M, 1.16–1.20x at 107–349M; tuning cuts it 34–54% [V per compounding-pairs.md] | Current `--ngram` is the same idea with 8k rows, so likely collision-bound. tst inputs are groups, so keep the table off in phase 1 | Yes: input tables are worth *more* at small scale [V per sparsity.md]. Memory: 256k × 384 fp32 + Adam ≈ 1.6 GB, fits | S | **1.05–1.15** |
| 2 | **Value residual / value embeddings** | Layer-1 values (or per-layer token-indexed V tables) mixed into later layers' V through a learnable λ or gate | Fixed-step +value residual + λ ≈ 1.15x (§1) [V]; ResFormer "16% fewer params, 20% less data" [V abstract]; IMU-1 normalized value residual −0.013 at 70M [V]; VEs −5–15% wall (#14, #15, #55, #63) [V] | None in our stack. VEs overlap partly with the n-gram table (both token-identity channels) | Yes: a 6-layer, 64-dim-head model is short on capacity for token identity. Value-embedding tables are cheap at 8k vocab (3.1M params each at d=384) | S | **1.04–1.10** |
| 3 | **Muon weight decay → cautious WD → Hyperball (MuonH)** | Control weight norm: decoupled WD, decay only sign-agreeing coordinates, or fix ‖W‖ and ‖ΔW‖ | CWD −40 / −20 steps (#43, #50) [V]; IMU-1 CWD −0.031 on NorMuon at 70M [V]; Hyperball 20–30% token-equivalent over WD baselines to 1.2B [V abstract]; MuonH 1.3x over AdamH, MoE 1e18–3e19 [V Open Athena] | Our Muon has **wd = 0**. Interacts with the LR, so re-sweep muon-lr | Probably. At 4.7 tok/param norms grow less, so the gain may shrink (Power Lines: optimal WD timescale scales with tokens/param [V per 01-optimization.md]) | S (WD, CWD); M (Hyperball) | **1.03–1.12** |
| 4 | **Partial RoPE + partial key offset (PKO)** | Rotate only half the head dims; shift keys +1 on the static dims so one layer can do induction | #49 −50 steps with others [V]; Open Athena PKO 1.2x (1.19–1.24x), "about half" from partial RoPE, MoE at 1e18–3e19 FLOPs [V] | None. tst's phase 1 shifts by one group, which is harmless | Yes: copying is 14–54% of the loss drop at our sizes (013). At seq 256 apply it to every layer, not only "long windows" | S | **1.02–1.08** |
| 5 | **NorMuon** | Adam-like per-row second moment after orthogonalization | +11.3% over Muon at 1.1B [V abstract]; #41–42 ~2% [V]; IMU-1 NorMuon −0.094 vs AdamW at 70M [V] (no Muon arm) | Direct upgrade of our Muon. Partly overlaps item 3 (both control the update scale) | Likely | S | **1.02–1.08** |
| 6 | **Sampled softmax early in training** | Train the head on a shared random subset of the vocab early; cut head FLOPs | #92: removing it costs 8.8 s, and its val Δ is −2.4 millinats, so the loss is unchanged [V] | FLOP lever only. The head is ~21% of FLOPs at d=384 (calc), 15% at d=576. tst multi-hot targets need to be inside the sample | Yes, but **shrinks with width** as the head share falls. 25% of vocab for the first half saves ~8% (calc) | M | **1.03–1.08** |
| 7 | **Residual-stream shortcuts: x₀ embed shortcut, U-net skips, backout** | Learnable λ mixes x₀ into each block; skips from block i to block L−i; subtract early residual before the head | Embed shortcut ≈ 1.07x fixed-step [V]; U-net 1.08x with LR change [V]; backout 1.04x with retune [V] | Mutually overlapping. With 6 layers there are only 3 U-net pairs | Partly. Depth 6 leaves less to route; expect half the speedrun values | S | **1.02–1.06** |
| 8 | **Logit softcap / rescale + attention temperature** | Cap logits (tanh/σ); learnable QK-norm gain or fixed scale above 1/√d | Softcap 1.04x, and 30→15 gave 1.07x [V]; asymmetric rescale ~1.02x [V]; attention scale 0.12 gives −20 steps [V] | Our QK-norm caps logits at ±8 with no gain, which may bind more at head dim 64 than at 128. Softcap may overlap with tst's smoothing of the early head | Likely. The softcap value needs a sweep at 8k vocab | S | **1.02–1.05** |
| 9 | **MUDD connections** (dynamic dense cross-layer aggregation, per-token weights for Q/K/V/residual) | Each layer reads a learned per-token mix of all earlier layers' outputs | MUDDFormer "matches 1.8–2.4x compute" at 405M–2.8B, +0.4% FLOPs [V abstract]; speedrun 1,480 → 1,430 steps at matched loss [V] | Overlaps items 2 and 7 (all are cross-layer routing) | Uncertain: the paper's gain grows with depth, and we have 6 layers | M | **1.02–1.06** |
| 10 | **Muon momentum warmup + per-cell decay fraction / LR floor** | Momentum 0.85 → 0.95 over the first ~300 steps; tune the cooldown length for the Muon cells | Momentum warmup ≈ 1.09x fixed-step (2024) [V]; speedrun Muon uses cooldown 0.45–0.8 [V]; IMU-1: 20% decay is best for AdamW at 70M (10%: +0.109, 30%: +0.047) [V] | Pure tuning. The baseline must get the same decay-fraction sweep, or it is a mistuned-baseline gain | Probably smaller than in 2024. We run ~12k steps, so warmup is a smaller share | S | **1.01–1.04** |
| 11 | **MTP with no extra params** (weighted CE over t+1..t+k from the same logits, k annealed to 1) | Output-side bag-of-future-tokens objective | #53 −80 steps (~1.04x) with other changes [V]; Gloeckle-style MTP heads hurt ≤0.6B [V per data.md] | **High overlap with tst** (tst's phase-1 target is already a multi-hot next bag). Test as "tst output loss continued after the switch" | Doubtful on top of tst | S | **1.00–1.03** |
| 12 | **Tail weight averaging on top of decay** | EMA or uniform average of the last ~250–300 steps, *in addition to* decay | ANVIL2 endgame +20 millinats (with LR floor 0.2) [V]; LAWA/EMA + annealing beat either alone on AlgoPerf [R per 01-optimization.md] | We tested EMA *instead of* decay (0.85x). This is different. The gain is smaller when decaying to zero | Likely small | S | **1.01–1.03** |
| 13 | **Attention-output gate / XSA / paired-head attention** | Per-head sigmoid gate on SDPA output; subtract the self-value component; interleave head pairs | Gate −55 steps (#28) [V]; IMU-1 per-head gating −0.002 at 70M [V]; Qwen gated attention "consistently improves" at 1.7B/15B MoE [V abstract]; XSA −30 [V]; paired heads −65 [V] | QK-norm already removes some of the gate's stability benefit | Mixed. IMU-1 at 70M found ~0 for the gate | S each | **1.00–1.03** |
| 14 | **Smear / Canon-style short conv** | Mix x_{t−1} into x_t before the blocks | ≤1.01x loss-controlled (#34) [V] | Overlaps the n-gram table, PKO and tst input means | Possibly larger at our size, but the overlap is heavy | S | 1.00–1.02 |
| 15 | **SNOO / Muon update EMA / ANVIL** | Lookahead outer Nesterov; EMA of orthogonalized updates; ANVIL's two-rail velocity | Medium track ~1% each [V]; SNOO paper 1.5–2.5x at up to 1e23 [V per 01-optimization.md]; ANVIL rule +4.9 millinats [V] | Variants of Muon momentum | Small | S | 1.00–1.04 |
| 16 | **Polar Express, Adam eps 1e-10, BOS-aligned windows, per-head-pair Muon on Q/K** | Better orthogonalization; numerics; data alignment | 0.6%, 0.7%, 1%, 0.7% [V] | eps is already 1e-10. BOS alignment changes the train/val mismatch, because val windows are random | Mostly | S | ~1.00–1.02 together |

**Product of central estimates, ranks 1–12:** ≈ 1.58x; Gundlach-discounted ≈ 1.36x (calc). On top of 1.47x that gives **~2.0x**.

### Not recommended at this scale or metric

| Lever | Why |
|---|---|
| SOAP / Shampoo / Kron instead of Muon | ≈ Muon at 130M under fair tuning (Wen 2509.02046) [V per 01-optimization.md]. Our metric doesn't count their extra optimizer FLOPs, so a win would be partly an accounting artifact |
| Schedule-free AdamW / Muon | Matches a tuned WSD at best; no token gain [V per 01-optimization.md]. Belongs on the tuning scoreboard (no horizon) |
| Batch-size warmup / critical batch | Saves steps, not tokens. 4,096 tokens/step is already far below the critical batch. Smaller batches are more token-efficient [V per 01-optimization.md] |
| Window schedules, YaRN, FlexAttention document masking, long context | seq 256 |
| Data pruning / selection (Sorscher-style; perplexity pruning) | Sorscher's beyond-power-law result is vision only; I found no LM replication on val loss [search, 2026-12-27]. Ankner 2405.20541: up to 1.45x fewer steps to equal **downstream** performance at 3B [V abstract], not held-out loss. Our val set *is* the unpruned distribution, so selection tends to hurt it |
| Rho-1 / token selection | Still pays forward and backward FLOPs for dropped tokens; gains reported on math downstream [V per 03-data.md] |
| Distillation | Busbridge 2502.08606: when the teacher must be trained for one student, supervised training is "generally preferable" [V abstract]. Only a free existing teacher helps, and none exists for our 8k tokenizer |
| FP8 / FP4 | Excluded by choice |

---

## 3. Levers whose value is mainly tuning compute (second scoreboard)

These may add ~1.0x on the loss/FLOP board but cut the 3–6 runs per cell we spend on LR sweeps (009–015 spent more compute on sweeps than on measurement).

| Lever | Claim | Note |
|---|---|---|
| µP / u-µP | Tune small, transfer the LR across width [R] | Our cells vary only width at 6 layers, so this is the right axis. Muon needs its own µP rules (Qiu 2512.05620: gains vanish under SP, persist under µP + WD ∝ 1/width [V per 01-optimization.md]) |
| CompleteP (depth α = 1) | 12–34% compute gain over prior SOTA parameterizations for deep models [V per 01-optimization.md] | Depth is fixed at 6 here, so mainly relevant if `--grow` returns |
| Hyperball (MuonH, AdamH) | Better LR transfer across width and depth than decoupled WD [V abstract] | Also on the main board (rank 3) |
| Moonlight-style Muon update-RMS matching (scale to 0.2·√max(m,n) so the AdamW LR is reused) | Reuses AdamW hyperparameters [R] | Would remove the separate muon-lr sweep |
| Schedule-free | Removes the horizon and decay-fraction sweep [V per 01-optimization.md] | |
| Power Lines (WD and batch as power laws in tokens/param) | Predicts optimal WD per run [V per 01-optimization.md] | Fixes the WD for rank 3 without a sweep |

---

## 4. Larger ceilings, larger effort

| Lever | Why it could be big | Ceiling | Effort |
|---|---|---|---|
| **Working fine-grained MoE** (router fixed in 035: ~1.03–1.07x at d=384, 25M tokens, AdamW, 1 seed) | Under FLOPs-only accounting, extra expert params are free. Fine-grained leverage is already >1 at tiny compute (Krajewski 2402.07871 [V per sparsity.md]). Our budget is ~3e15 FLOPs, so extrapolated leverage is modest | 1.1–1.5x | L |
| **Per-layer gated n-gram tables (N-gram PLE)** | The one table design whose multiplier rises with scale: 1.53x → 1.62x, 299M → 1B [V per sparsity.md]. A natural follow-on if rank 1 works | 1.1–1.3x | M |
| **Model shape** (depth vs width, head dim 64 vs 128) | We fixed 6 layers. Small models are often better deep and thin (MobileLLM [R]) | 1.0–1.1x, but a baseline fix, not a lever | S (sweep) |

Items 1 and 2, and value embeddings (rank 2), add parameters without FLOPs. Report total parameters and memory next to the FLOP speedup, or the scoreboard will reward unlimited tables.

---

## 5. Suggested order

1. **Cheap fixes to known gaps:** Muon WD/CWD (re-sweep muon-lr), learnable QK gain or temperature, momentum warmup, and an n-gram table at 32x vocab rows. One factorial batch, 3 seeds.
2. **Architecture bundle:** value residual + VEs, partial RoPE + PKO, x₀ shortcut, softcap. Each one-at-a-time on Muon+tst, then all together, to measure overlap.
3. **NorMuon, then Hyperball.**
4. **Sampled softmax** (needs care with tst targets and FLOP accounting).
5. MUDD, tail averaging, MTP-after-tst only if budget remains.

Bars as in 014: drop below 1.03x on top of Muon+tst; keep at ≥1.05x with 3 seeds. Re-tune the LR for each kept lever, because 009–012 showed mistuning can fake a ~1.35x gain.

## Sources

- modded-nanogpt [README](https://github.com/KellerJordan/modded-nanogpt) and `records/track_1_short/*/README.md`, logs for #4–#21 and the 2024-11-06 per-item logs, `records/track_2_medium/` (Snoo, UpdateSmoothing, BulkSmallTrackTransfer), [ANVIL2 README](https://github.com/KellerJordan/modded-nanogpt/tree/master/records/track_1_short/2026-08-30_ANVIL2) [V]
- [METR note 2026-04-21](https://metr.org/notes/2026-04-21-ai-rd-nanogpt-progress/) [V]; [LessWrong, "WR dropped 20% in 3 months"](https://www.lesswrong.com/posts/j3gp8tebQiFJqzBgg/how-the-nanogpt-speedrun-wr-dropped-by-20-in-3-months) [V]
- [Open Athena pretraining speedup](https://openathena.ai/blog/pretraining-speedup/) [V]; [IMU-1 2602.02522](https://arxiv.org/html/2602.02522v1) [V]
- [ResFormer 2410.17897](https://arxiv.org/abs/2410.17897), [NorMuon 2510.05491](https://arxiv.org/abs/2510.05491), [Cautious WD 2510.12402](https://arxiv.org/abs/2510.12402) (abstract gives no magnitudes), [Gated attention 2505.06708](https://arxiv.org/abs/2505.06708) (abstract gives no magnitudes), [MUDDFormer 2502.12170](https://arxiv.org/abs/2502.12170), [Hyperball 2606.16899](https://arxiv.org/abs/2606.16899), [Distillation scaling laws 2502.08606](https://arxiv.org/abs/2502.08606), [Perplexity pruning 2405.20541](https://arxiv.org/abs/2405.20541) [V abstracts]
- [Sorscher 2206.14486](https://arxiv.org/abs/2206.14486) [R: vision only per search]
- Earlier notes: `notes/directions/01-optimization.md`, `notes/frontier/sparsity.md`, `notes/frontier/data.md`, `notes/novelty/compounding-*.md`
