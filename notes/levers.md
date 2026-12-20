# Efficiency levers: the map

Known ways to cut the compute it takes to reach a given quality, grouped by where the saving comes from. "Claimed" is what the source reports at its own scale. "Here" is what we measured. Claims are from memory of the literature; check each source before relying on an exact number.

## 1. Optimizer: more progress per step

| Lever | Claimed | Here |
|---|---|---|
| **Muon** (orthogonalised momentum for hidden matrices; Keller Jordan 2024, scaled up by Moonshot's "Muon is Scalable", 2025) | ~1.3–2x fewer tokens than AdamW in speedruns and at 1B+ scale | exp 001 |
| Shampoo / SOAP (second-order preconditioning) | Fewer steps than AdamW; won the AlgoPerf benchmark's external-tuning track | — |
| Schedule-free AdamW (Defazio et al., 2024) | Matches tuned schedules without knowing the run length | — |
| Larger batch + LR scaling, up to the critical batch size | Fewer steps at the same tokens, until the critical batch size | — |

## 2. LR schedule: getting more from the same steps

| Lever | Claimed | Here |
|---|---|---|
| **Warmup-stable-decay (WSD)** (MiniCPM 2024; Hägele et al. 2024) | Matches cosine, and one run can be cut at any length by adding a short decay | exp 001 |
| Decay to zero instead of 10% | Small but consistent gains | — |

## 3. Numerics and systems: cheaper steps

| Lever | Claimed | Here |
|---|---|---|
| bf16 mixed precision | ~2x throughput on hardware with bf16 units | flag exists |
| FP8 training (DeepSeek-V3, 2024) | Further ~1.3–1.5x over bf16 on H100-class GPUs | needs a GPU box |
| Fused kernels / FlashAttention / `torch.compile` | Large wall-clock wins, no change in loss per step | — |

## 4. Architecture: more quality per FLOP

| Lever | Claimed | Here |
|---|---|---|
| QK-norm, RMSNorm, rotary embeddings, ReLU² / SwiGLU | Each a few %, used together in the modded-nanogpt speedrun | `--qk-norm` flag |
| Mixture-of-experts | Same quality at a fraction of the active FLOPs | — |
| Hyperparameter transfer with µP (Yang et al., 2022) | Tune on a small model, train the big one once | — |

## 5. Data: fewer, better tokens

| Lever | Claimed | Here |
|---|---|---|
| Quality filtering (FineWeb-Edu, DCLM, 2024) | Large gains in benchmark quality per token | needs a web-text setup |
| Data mixing / curricula | Mixed evidence | — |
| Skipping tokens the model already gets right (Rho-1, 2024) | Same quality with fewer trained tokens | — |
| Distillation from a bigger model | Big gains for small models | — |

## 6. Not training from scratch

Growing a small model into a big one, model merging, reusing a checkpoint. Outside the first phase of this repo.

## A benchmark to calibrate against

The **modded-nanogpt speedrun** (Keller Jordan and contributors) pushes GPT-2-small to a fixed FineWeb val loss of 3.28 on 8×H100. It went from about 45 minutes (llm.c baseline, 2024) to under 3 minutes by stacking many of the levers above. It is the best public record of how levers compound, and the commit history documents each step. Reading it lever by lever is a good early task.
