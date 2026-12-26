# Novelty check: exact sparse MLP compute in training, from natural ReLU² activation sparsity

Date: 2026-12-26. Candidate: experiment 014 found ReLU² MLPs end training with ~12% of units active, and capping at 10% costs no loss. Since zeroed units contribute exactly nothing, 5 of the MLP's 6 matmul passes (out forward, both backward matmuls of out, and the backward of fc through the ReLU² mask) could run only on active units. That would be an exact (lossless) saving: on paper ~37% of training FLOPs at d=384, about 1.6x.

Evidence tags as in `notes/backward-prior-art.md`: **[V]** opened and checked, **[S]** search-result extract only.

## 1. Verdict: CLAIMED, and the measured gains are far below the FLOP estimate

- **Sparser, Faster, Lighter Transformer Language Models** (Cetin, Peluchetti, Castillo et al., Sakana AI + NVIDIA, [arXiv 2603.23198](https://arxiv.org/abs/2603.23198), v2 May 2026) [V, full HTML]. ReLU FFNs with mild L1 regularization; a hybrid sparse format (TwELL + dense backup rows) and CUDA kernels for both inference and **training**. In the backward pass they "backpropagate without performing any expensive dense computation", reusing the stored sparsity pattern for ∇h, ∇W_up, ∇W_gate, ∇W_down and ∇x — exactly our idea. Covers non-gated FFNs too (Appendix C.2). Measured on H100, Table 1, training step throughput vs dense: **0.5B −1.5%, 1B +7.1%, 1.5B +11.6%, 2B +21.9%**, at L1 levels with essentially no task-accuracy loss. Unregularized 1.5B already has only ~911 of 5632 units active (16%).
- **Accelerating Transformer Inference and Training with 2:4 Activation Sparsity** (Haziza et al., ICLR 2025 SLLM workshop, [arXiv 2503.16672](https://arxiv.org/abs/2503.16672)) [S]. Squared ReLU instead of SwiGLU keeps accuracy; FFN activations 84–98% sparse in training; 2:4 sparse GEMMs give up to 1.3x on the FFN forward and backward. Notes that backward sparse GEMMs are harder to accelerate because NVIDIA GPUs only exploit sparsity along the reduction dimension.
- **meProp** and successors [S]: top-k sparsified backward errors (approximate, not exact).

## 2. What is left

Very little that this project can add. The idea, the kernels and billion-scale wall-clock measurements are published. The lesson from their numbers: even with far higher sparsity than ours, real training speedups are 0–22%, because the first projection stays dense, attention and the output head are untouched, and unstructured sparse kernels run well below dense tensor-core throughput. A FLOP-count measurement on the Mac would only restate the 1.6x paper ceiling that their wall-clock results already show is not reached.

Decision: do not build.
