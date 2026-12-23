# Frontier-relevant efficiency directions (2026-12-23)

Goal: gains that matter for trillion-parameter models. Labs adopt a method by measuring it at a few small sizes and extrapolating, so what counts is whether its gain **grows (or holds) with scale**. Precision is excluded by choice. Four surveys, all sources tagged [V]/[R]/[C]: [sparsity](sparsity.md), [data](data.md), [RL post-training](rl-post-training.md), [systems](systems.md).

## What grows with scale, what shrinks

| Direction | Grows with scale | Shrinks / saturates | Frontier status |
|---|---|---|---|
| Sparsity | MoE leverage (~1.26x per decade of compute; ~8–13x at 1e24–1e26 by extrapolating Ling's law); per-layer gated memory tables (1.53x → 1.62x, 299M → 1B) | Extra sparsity at a fixed budget (Kimi K2: 32 → 48 saves 1.15x); input-only n-gram tables (1.34x → 1.2x) | MoE already used; memory layers emerging (Engram) |
| Data | Multi-token prediction (hurts ≤0.6B, helps 6.7–13B); rephrasing (REWIRE +1.0/+1.3/+2.5 pts at 1/3/7B); diffusion-style objectives | Distillation (no bigger teacher at the top); tolerable synthetic share | Headline 5–13x data-efficiency results measured far outside the frontier regime (≤1 token/param, 16–256 epochs) |
| RL post-training | "RL barely changes the model" gets stronger with size (95% of weights untouched at 70B vs 81% at 8B); self-distillation from rollouts (disputed) | On-policy distillation as an RL replacement (no stronger teacher); probably prompt selection | RL is ~10–55% of frontier compute and rising |
| Systems (no precision) | Failures (MTTF 0.23 h at 131K GPUs); MoE all-to-all (13.5% → 44.8% of step time) | DiLoCo trades 6–26% compute for 100–400x less bandwidth | ~1.5x (dense) / 1.9x (MoE) headroom, mostly lab-internal engineering |

## Unclaimed questions, ranked by frontier ceiling

1. **RL early extrapolation vs model size.** RL weight updates are nearly rank-1 and move linearly, so extrapolating from early checkpoints reached the result with 15% of the steps (RELEX). If that fraction *shrinks* with model size, the saving grows with scale: 3–6x if flat, >10x if shrinking. Needs GRPO ladders from 0.5B to 8B, about $200–1,000; the Mac can run the 0.5B rung. Novelty medium-high. Read the RELEX, AlphaRL and "Linear Dynamics in RLVR" appendices first.
2. **Muon × MoE across sizes.** Does Muon's gain decay more slowly on MoE than on dense models? {dense, MoE} × {AdamW, Muon} × 4 sizes. Mac-testable. No LM study found. Effects at Mac scale are small (0.01–0.03 nats), so seeds and per-cell LR are needed.
3. **Which memory designs gain with scale.** Input-only vs per-layer gated tables vs product-key memory vs more experts, at 4 sizes. Partly claimed.
4. **Rephrased vs repeated vs fresh tokens, by size** (FinePhrase gives rephrasings at no cost). No fitted exchange rate found. This is a data gain, not a compute gain.
5. **DiLoCo sync-interval penalty vs size.** Two papers disagree. Exact simulation on one machine. This trades compute for bandwidth.

## Recommendation

- **RL early extrapolation (1)** has the highest ceiling and is the only candidate where >10x at the frontier is plausible. It is also the most expensive and least verified: only abstracts have been read.
- **Muon × MoE (2)** extends the compounding study with the lever that scales and runs on the Mac.

Next steps: a full novelty check on (1) and (2), reading the papers in full, then a Mac pilot of (2) and the 0.5B rung of (1).
