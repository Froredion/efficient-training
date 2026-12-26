# Novelty check: does a top-k cap on MLP activations reach a tuned dense baseline's loss with less training compute?

Date: 2026-12-26. Candidate study (experiment 014): keep only the top k% of each token's MLP activations (after ReLU²), at d=384 × 6 layers, 50M tokens, tuned LR, 3 seeds, measured as compute to reach equal loss against the tuned AdamW curve from 010, then repeated on top of Muon.

Motivation: the interpretability norm says that forcing monosemantic, sparse structure gives up superposition and costs capability per FLOP. The counter-hypothesis is that at small width, superposition interference is noise that slows learning, so disentangling could make learning faster per token.

Evidence tags as in `notes/backward-prior-art.md`: **[V]** opened and checked, **[S]** search-result extract only, **[R]** recalled.

## 1. Verdict: UNCLAIMED as a training-efficiency claim; the best evidence points against it

No paper found claims that top-k activations reach a target loss *faster* than dense. Every paper frames activation sparsity as "matches dense quality, saves inference compute." None measures compute to equal loss against a tuned dense baseline at our scale.

## 2. Closest work

- **Q-Sparse** (Wang et al., Microsoft, [arXiv 2407.10969](https://arxiv.org/abs/2407.10969)) [V, full HTML]. Top-K on the input of every linear projection, trained with a straight-through estimator (STE), squared ReLU in the FFN, 300M–7B on RedPajama, dense baselines with the same data and settings. Findings: "As the parameters N scales, the performance gap between the sparsely-activated models and the dense baselines decreases", and models at "around 40% sparsity ratio can match the performance of the dense baselines with the same model size and training tokens." Fitted law: L(N,S) = E + A(S)/N^α with A(S) = B + C·exp(β/(1−S)), so loss grows exponentially as sparsity S → 1. Without STE, "the gradient vanishes" in the bottom layers at 50% top-K. **This is the strongest prediction against us:** high sparsity costs loss, most at small N. Gaps: smallest model is 300M; long runs; nothing below ~2 tokens/param; no loss-vs-training-FLOPs comparison; top-k is on projection inputs, not just the MLP hidden layer.
- **The Lazy Neuron Phenomenon** (Li et al., Google, ICLR 2023, [arXiv 2210.06313](https://arxiv.org/abs/2210.06313)) [S]. Trained ReLU transformers are naturally sparse (~3% nonzero in T5-Base MLPs, sparser with size). A top-k cap in T5/ViT at k=64/256 "closely matches" dense, and adds robustness and calibration. Activations are dense early in training, so an explicit cap bites hardest then. No efficiency claim.
- **TopK Language Models** ([arXiv 2506.21468](https://arxiv.org/abs/2506.21468)) [V, abstract]. TopK activation at chosen layers so hidden states act like a TopK SAE; "maintain their original capabilities". Search extract [S] says annealing the sparsity during training "greatly improves convergence" — so hard top-k from step 0 trains worse.
- **Spark Transformer** (You et al., Google, NeurIPS 2025, [arXiv 2506.06644](https://arxiv.org/abs/2506.06644)) [S]. 8% of FFN neurons active with a statistical (sort-free) top-k on the Gemma-2 recipe; quality "near neutral"; 2.5× fewer FLOPs, decode speedups. Says sorting-based top-k can slow training up to 10× on TPUs. No training-efficiency claim.
- **Weight-sparse transformers have interpretable circuits** (Gao et al., OpenAI, [arXiv 2511.13653](https://arxiv.org/abs/2511.13653)) [S]. Weight sparsity, not activation sparsity: a capability–interpretability frontier, and much more training compute. This is the main evidence behind the "interpretability costs efficiency" norm, for a different mechanism.

## 3. The open angle

> Does a hard top-k cap on MLP activations lower loss per training token against a tuned dense ReLU² baseline at small width and short training (d=384, ~2 tokens/param), with and without Muon?

Two caveats for interpreting the result:
- Q-Sparse already uses ReLU² and finds that ~40% sparsity is neutral. Our baseline's natural ReLU² sparsity (logged by 014 as `mlp_active`) decides how much an explicit cap changes. In a 300-step smoke test it was 18% active and falling.
- In our harness top-k skips no matmul FLOPs, so any speedup is loss per token alone. Sparse-kernel FLOP savings would be extra and are not counted.

Prediction from Q-Sparse: < 1.0× at 5–10% kept. A result ≥ 1.10× would contradict it in a regime it did not test.

## 4. Result (experiment 014, `runs/014/RESULTS.txt`)

No speedup: best cell 1.01x over tuned AdamW and 1.01x over Muon, inside seed noise. ReLU² is already ~12% active at the end of training, so caps ≥ 12% barely bind. Capping at 10% (7.5% active) is neutral; at 5% (4.5% active) it costs 0.94x. Details in `notes/log.md`, 2026-12-26 — 014.
