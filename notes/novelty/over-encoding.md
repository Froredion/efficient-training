# Stack-candidate check: hashed n-gram input embeddings (over-encoding, Engram)

Date: 2026-12-26. Not a novelty claim: the lever is published. The question is how much it adds to our stack (tuned AdamW, Muon, tst) at d=384 and 50M tokens. Tags: **[V]** opened and checked, **[S]** search extract only.

## Published evidence

- **Over-Tokenized Transformer** (Huang et al., ByteDance Seed, ICML 2025, [arXiv 2501.16975](https://arxiv.org/abs/2501.16975)) [V, full HTML]. Input embedding = mean of the token embedding and hashed 2..n-gram embeddings, with each table split into k slices of width d/(k(n−1)) and projected to d (Algorithm 1). OLMo2: OE-12.8M lets 400M match the 1B baseline. At 1B, **5.7x** faster convergence on training loss (horizontal gap at 1T tokens), 2.6–3.9x on downstream tasks. OLMoE-1.3B, 500B tokens: L = 2.6754 − 0.0256·log10(m), and "the larger vocabulary size requires longer training until the gains converge". Hashing: a 64V-row table gains 0.012 nats over baseline vs 0.036 for 3.2M rows (50B tokens). Ablations: 1-gram must stay, 3-grams and slicing (k=4) help. Throughput cost −4.6% (1.3B) to −8.3% (7B) on A100s.
- **Engram** (DeepSeek + PKU, [arXiv 2601.07372](https://arxiv.org/abs/2601.07372)) [V, abstract and sections]. Multi-head hashed n-gram memory with context-aware gating, inserted at layers 2 and 6. U-shaped law for splitting sparse parameters between MoE experts and memory; log-linear loss in memory slots; Engram-27B beats an iso-parameter, iso-FLOPs MoE.
- **MoME** (Li, Sigal, Liao, UBC, [arXiv 2609.15126](https://arxiv.org/abs/2609.15126)) [V, sections]. At nanochat scale, the modded-nanogpt bigram "achieves lower validation bpb and higher CORE-22 than our canonical Engram adaptation". That bigram is our `--ngram`.
- modded-nanogpt speedrun [S]: bigram hash embedding in the record stack; a pending record reportedly extends it to bigram + trigram tables.

## Expectation at our scale

Our `--ngram` has 8192 rows (= V), deep in the hash-collision regime. Moving to 256k rows (32V) is +1.5 decades: at the paper's slope that is ~0.04 nats, about 1.2x on our curve (speedup ≈ exp(Δloss/0.23)). It may be less, because 50M tokens is short and the paper says large tables need long training. Wall-clock: lazy Adam keeps the update cost to the rows used; the FLOP metric counts the projections, not the lookups.

Experiment: `experiments/017-over-encoding.sh`, on top of the stack (Muon+tst); 016 scans the plain bigram table size on the same stack.
