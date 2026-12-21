# Map of training-efficiency directions (2026-12-21)

The question: is there a 10x+ gain in training efficiency, and where? Six parallel surveys, each in this folder, with sources tagged [V] (verified on the source page) or [R] (recalled or a search snippet). Earlier work: backward-pass probes (`../log.md`, `runs/002`, `runs/003`) and novelty checks (`../novelty/`).

## Ceilings by family, against a tuned modern baseline at small scale

| Family | Realistic ceiling | Note |
|---|---|---|
| Per-step GPU math: kernels, utilization ([05](05-hardware-gap.md)) | 1.4–1.7x | Small single-GPU runs reach 30–45% MFU, against an achievable ~60–65% |
| Precision beyond standard FP4 ([novelty](../novelty/precision-schedule.md)) | 0–15% | No tensor cores below 4 bits; FP4 recipes already take the 2x |
| Backward-pass approximation (our probes; [novelty](../novelty/backward-layer-skip.md)) | ~1.2x | The error signal is not low rank, and its rank grows with training |
| Token-routed compute ([novelty](../novelty/token-routed-compute.md)) | 1.3–1.5x | random-LTD measured 25.6% at 1.3B |
| Optimizer ([01](01-optimization.md)) | 1.5–2x | Muon 1.4x at 0.1B falls to 1.1x at 1.2B; curvature buys steps only at huge batch |
| Architecture ([02](02-architecture.md)) | 1.5–3x (MoE 2–3x); grows with scale | MoE is the only lever above 2x, and it rises with compute |
| Data ([03](03-data.md)) | 1.3–3x beyond FineWeb-Edu/DCLM | Curation is large (6.6–10x) but already claimed; free-teacher distillation may exceed 2x |
| Beyond backprop ([04](04-beyond-backprop.md)) | <1x for replacements; 1.5–5x for growth/reuse | A free backward pass caps the gain at 3x, and replacements lose 20–180x in steps |

## What the history says ([00](00-algorithmic-progress.md))

- Algorithmic progress is real and large: compute to a fixed loss halves every ~8 months (Epoch 2024), or ~2.2x/year (Gundlach et al. 2025). Over ten years that is far beyond 10x.
- **No single trick delivered it.** About 91% came from two scale-dependent shifts, LSTM→Transformer and Kaplan→Chinchilla, plus MoE. The rest came from **many 1.2–2x gains compounding**. The nanoGPT speedrun's ~68x (45 min → 0.665 min) is that pattern, and it came mostly from needing fewer tokens.
- The human data gap (children learn language from 10^3–10^4x less data) points at sample efficiency, not at how gradients are computed.

## Conclusion

At small scale, every individual lever is capped at around 1.2–3x. A 10x at small scale can only come from **compounding** several levers. Whether gains compound (multiply) or overlap (exploit the same slack) is the central open question. Three surveys arrived at versions of it independently:

- [02](02-architecture.md) A: do the early-phase speedups (growth, token superposition, sequence-length warmup, n-gram tables) multiply to 3–5x or cap near 2x? No joint study found.
- [04](04-beyond-backprop.md) 1: optimizer × growth × merging factorial. Partly claimed.
- [00](00-algorithmic-progress.md) 1: how each speedrun gain changes with scale, 20M → 1B. Unclaimed for that stack.

The most "mathematics of learning" question: [01](01-optimization.md) 2, an oracle bound on how many tokens *any* update rule could save below the critical batch size. Unclaimed as found. It tells us whether optimizer research can pay off in tokens at all.

## Candidate projects

1. **The compounding study.** A factorial compute-to-target test of the strongest independent levers at 10–100M params, measuring multiply vs overlap and how each gain changes with scale. Needs a full novelty check first (the token-superposition paper's related work, and the 2025 growth+Muon paper).
2. **The oracle bound for update rules.** Tokens to target for AdamW / Muon / SOAP / exact Gauss-Newton / true-gradient oracle, against the measured noise ratio.
3. **Free-teacher distillation as a compute multiplier** at 100M–1B params with cached teacher logits. Partly claimed.
