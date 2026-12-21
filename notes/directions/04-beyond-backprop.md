# Direction 04: is backprop + gradient descent the bottleneck?

Date: 2026-12-21. Question: could a different learning rule, rather than a better use of backprop, give a 10x or larger cut in the compute needed to reach a target quality? This covers alternatives to backprop/SGD, learning rules that are learned, weight generation, closed-form training, model merging, and theory on the efficiency gap.

Evidence tags:
- **[V]**: I opened the source page during this survey (arXiv abstract or HTML full text, or a conference page) and the claim is on it.
- **[R]**: from a search-result extract or from memory, and not checked on the page. Treat exact numbers tagged [R] as leads.

Coverage: about 45 web searches (standard and extended) plus about 15 page fetches, on 2026-12-21. Every family below has more papers than are cited here. I looked for each family's best result at the largest scale, and for any paper that compares compute to backprop directly.

---

## 0. Answer first

**The per-token cost of backprop is not where a 10x can come from.** A dense transformer step costs about 6N FLOPs per token: 2N forward, 4N backward (Kaplan et al. 2020, [arXiv 2001.08361](https://arxiv.org/abs/2001.08361) [R]). A rule that removed the backward pass entirely and kept the same progress per token would save at most **3x**. Every forward-only rule found here loses much more than that in progress per token:
- zeroth-order and evolution methods need 10–1000x more steps or forward passes;
- equilibrium propagation and predictive coding run several relaxation passes per example;
- local and greedy learning keeps the same FLOPs, or adds some (SOLO's auxiliary heads add 11–13% FLOPs per token [V]).

On digital hardware, computing an exact gradient costs a small constant multiple of the forward pass (the "cheap gradient principle" of reverse-mode differentiation [R]). That is hard to beat.

**The waste is in how many tokens and steps the learner needs, not in how each gradient is computed.** Children reach fluency on under 100M words, and LLMs use 3–4 orders of magnitude more ([BabyLM-related work, arXiv 2408.03617](https://arxiv.org/html/2408.03617v1) and [MIT Tech Review 2026](https://technologyreview.com/2026/08/24/1141740/kids-machines-language-learning/) [R]). That gap is real, but the comparison is confounded: humans start from evolved priors, get grounded multimodal input and interact with the world. It does not show that a different *update rule* would close it.

Theory gives one hard existence result. On some structured problems (sparse parities, high "leap" functions), learners based on gradient correlations need about d^k samples or time, where non-gradient algorithms need about d ([Abbe, Boix-Adserà, Misiakiewicz, COLT 2023](https://proceedings.mlr.press/v195/abbe23a.html) [R]; the general rate is a conjecture, with narrower parts proven). No such gap has been shown for natural-language data.

**Where 2x–5x has been demonstrated, it comes from reusing or amortizing compute, or from better optimizers, not from replacing backprop:**
- model growth: 1.5–5x [V/R];
- Muon: 1.1–2x, shrinking with scale [V/R];
- checkpoint merging that replaces LR decay [R];
- meta-learned learners (in-context learning, test-time training, hypernetworks) that turn a training run into a forward pass, but only after a large meta-training bill.

**Verdict on the user's question:** the mathematics of credit assignment (backprop) is not the bottleneck on GPUs. The plausible bottleneck is the learner's sample efficiency, meaning the optimizer, the parameterization and the prior or initialization. The credible routes to 10x are (a) amortizing compute across runs and (b) several independent 1.5–3x levers that multiply. Both are unproven at 10x.

---

## 1. Summary table

"Compute vs BP" means the compute to reach the same quality, on standard GPU hardware.

| Family | Best demonstrated result (largest scale) | Compute vs backprop | Why it hasn't displaced backprop |
|---|---|---|---|
| Zeroth-order (MeZO-style SPSA) | Fine-tuning up to OPT-30B/66B, close to fine-tuning quality on several tasks ([MeZO, 2305.17333](https://arxiv.org/abs/2305.17333) [V]) | 20x–100x more steps (20K vs 625; 100K vs 1K) [V]. Each step costs about 2 forward passes. It is a **memory** win (inference memory) | Pretraining from scratch: no competitive result (~20M params in [Allaire et al. 2025](https://scitepress.org/PublishedPapers/2025/132611) [R]) |
| Forward gradient (JVP) | ImageNet with local losses: 58.4% error vs BP 36.8% ([Ren et al. ICLR'23](https://ar5iv.labs.arxiv.org/html/2210.03310) [V]) | A JVP costs about as much as a backward pass, so there is no FLOP saving, plus variance | Variance grows with perturbation dimension [V] |
| Evolution strategies (EGGROLL, ES-at-scale) | Post-training up to 14B, competitive with GRPO ([2511.16652](https://arxiv.org/abs/2511.16652) [V], [2509.24372](https://arxiv.org/abs/2509.24372) [R], [2609.10980](https://arxiv.org/abs/2609.10980) [V]). Pretraining a 6-layer, 256-wide int8 RNN [V] | Pretraining: about **180x the GPU-hours** of the backprop baseline at the largest population [V] | Cost is dominated by population size. It is useful for non-differentiable rewards and integer hardware |
| Local / greedy / decoupled learning | **SOLO**: 340M–2B LMs on 15B tokens. WikiText perplexity 20.93 (BP) vs 21.57 (K=2) and 22.21 (K=4) at 2B [V]. Greedy-LM study at 125M/400M: +0.062 nats at K=4 [V] | Same FLOPs per token or **more** (+11–13%) [V]. The win is pipeline memory and throughput (up to 1.44x) [V] | Loss gap ("representation myopia" [R]), and no FLOP saving |
| Direct feedback alignment | Transformers and other modern tasks ([Launay et al. 2020](https://papers.nips.cc/paper/2020/hash/69d1fc78dbda242c43ad6590368912d4-Abstract.html) [R]) | Scaling-law study: "DFA fails to offer more efficient scaling than backpropagation" ([2210.14593](https://arxiv.org/abs/2210.14593) [V]) | Worse loss at every compute level |
| Target propagation, feedback alignment (2018-era) | Very poor on ImageNet ([Bartunov et al. 2018](https://arxiv.org/abs/1807.04587) [R]) | n/a | Does not scale |
| Synthetic gradients (DNI) | CIFAR-10 parity with every layer decoupled ([Jaderberg 2016](https://arxiv.org/abs/1608.05343) [R]) | Extra gradient-model compute | Unstable and lossy at depth [R]. Superseded by pipeline parallelism |
| Predictive coding | 128-layer residual nets on MNIST/CIFAR-10 (μPC, [2505.13124](https://arxiv.org/abs/2505.13124) [R]). Tiny-ImageNet comparable to BP ([PCX benchmark](https://arxiv.org/abs/2407.01163) [R]). Only toy transformer LMs [R] | Several inference iterations per example, so more FLOPs | Ill-conditioned inference that worsens with width, depth and training time [R]. Pitched at neuromorphic hardware |
| Equilibrium propagation | ImageNet 32x32 matching an equivalent BP network ([Laborieux & Zenke 2022](https://neurips.cc/virtual/2022/poster/53194) [R]) | Relaxation to equilibrium twice per example | Needs energy-based networks. Pitched at analog hardware |
| Forward-Forward | ImageNet 51.6% top-1 (preprint, [2509.12394](https://arxiv.org/html/2509.12394v2) [R]). Hinton: "somewhat slower" and generalizes worse on toy tasks ([2212.13345](https://arxiv.org/abs/2212.13345) [R]) | Worse | Same as above. Hinton's own pitch is low-power analog hardware [R] |
| Hebbian (SoftHebb) | ImageNet 27.3% with a linear probe ([2209.11883](https://arxiv.org/abs/2209.11883) [R]) | n/a | Far below BP |
| NoProp (diffusion-style per-block) | MNIST/CIFAR at or near BP ([2503.24322](https://arxiv.org/abs/2503.24322) [R]) | Still backprops within each block | Classification only. Representations must be fixed in advance |
| Learned optimizers | Celo2: 4.5 GPU-hours of meta-training, transfers to GPT-3 XL 1.3B ([2602.19142](https://arxiv.org/abs/2602.19142) [V]). VeLO: 4000 TPU-months, fails beyond about 600M ([R] via 2602.19142) | Claims to beat AdamW. A follow-up reports Muon still has the lowest loss at 1.3B ([2607.06772](https://arxiv.org/pdf/2607.06772) [R]) | Generalization outside the meta-training distribution, and meta-training cost |
| Meta-learned plasticity rules | Beat BP only in data-scarce small nets ([2408.08408](https://arxiv.org/abs/2408.08408) [R]) | n/a | Does not scale |
| Hypernetworks / weight generation | Text-to-LoRA, Drag-and-Drop: LoRAs from a prompt in one forward pass ([2506.06105](https://arxiv.org/abs/2506.06105), [2506.16406](https://arxiv.org/abs/2506.16406) [R]). GHN-3 ImageNet inits: 43.7% with no training vs 76.1% trained ([2303.04143](https://arxiv.org/abs/2303.04143) [R]) | Per-task cost about 0. Meta-training needs many trained adapters | Only adapts a pretrained base. Does not build one |
| Model growth (layer-wise, in spirit) | G_stack 7B: same loss at 194B vs 300B tokens ([2405.15319](https://arxiv.org/abs/2405.15319) [R]). Progressive depth from 0–1 layers: about 80% saved, "≈5x", GPT-2 up to 7B ([2511.04981](https://arxiv.org/html/2511.04981v1) [V]). LiGO: 22–45% FLOPs saved ([2303.00980](https://arxiv.org/abs/2303.00980) [R]) | **1.5–5x** | Adopted only partly. Gains are measured in the authors' own setups |
| Closed-form / kernels | Kernel reaches 90% on CIFAR-10 vs 96% for the matching net ([Shankar 2020](https://arxiv.org/abs/2003.02237) [R]). Forward Projection: closed-form local regression on biomedical data ([2501.16476](https://arxiv.org/abs/2501.16476) [R]) | The kernel matrix costs O(n²) to O(n³) | No feature learning. Worse data-scaling exponents than nets ([2206.10012](https://arxiv.org/abs/2206.10012) [R]) |
| Merging / composition | Branch-Train-Merge: same as an LM trained with 2.5x more compute ([2208.03306](https://arxiv.org/abs/2208.03306) [R]). Merging as a replacement for LR decay (WSM, [2507.17634](https://arxiv.org/abs/2507.17634) [R]). Pretraining-checkpoint merging at 100B+ ([2505.12082](https://arxiv.org/abs/2505.12082) [R]) | 1–2.5x | Needs a shared base or domain specialization. Random splits fail [R] |
| In-context learning / test-time training / fast weights | ICL implements gradient descent or least squares in its forward pass ([von Oswald 2023](https://proceedings.mlr.press/v202/von-oswald23a.html) [R]). Near-Bayes-optimal ICL on linear models ([Bai 2023](https://arxiv.org/abs/2306.04637) [R]). TTT layers at 125M–1.3B ([2407.04620](https://arxiv.org/abs/2407.04620) [R]) | Per new task: forward passes only. Meta-training: a full pretraining run | It is downstream of a backprop-trained base. It amortizes compute; it does not replace it |

---

## 2. Family by family

### 2.1 Zeroth-order and forward-gradient methods (and the dimension problem)

**Mechanism.** These methods estimate a gradient from function values. SPSA uses two forward passes along a random direction z. A forward gradient uses one JVP along z. The estimate is unbiased, but for an isotropic perturbation its variance grows with the dimension d. Ren et al. confirm that "the variance grows with the number of perturbation dimensions" [V].

**Why MeZO works in fine-tuning.** Malladi et al. prove that the ZO slowdown scales with the Hessian's *local effective rank* rather than with d: "the slowdown factor only depends on the effective rank of the Hessian" [V]. After pretraining, with a prompt, the loss landscape is low-effective-rank, so ZO is tolerable.

The cost is still large. MeZO runs **100K steps vs 1K** for RoBERTa-large and **20K steps vs 625** for OPT [V]. At about 2/3 of the FLOPs per step, that is roughly 20–70x the FLOPs of fine-tuning. The selling point is **memory**: a 30B model fits on one A100 [V]. The "half the GPU-hours" claim for 30B [V] comes from memory and parallelism, not FLOPs.

**Pretraining.** Nothing competitive exists. Allaire et al. call the curse of dimensionality the main obstacle at about 20M params [R]. EA4LLM claims ES "pretraining" at 0.5B–32B ([2510.10603](https://arxiv.org/abs/2510.10603) [R]), but I could not confirm a loss or compute comparison against BP, so treat it as unverified.

**Low-rank ES (EGGROLL).** This is the strongest recent push. It uses rank-r perturbations whose population average is full-rank, and reaches about 91% of inference throughput [V].

The pretraining result is a 6-layer, 256-wide int8 RNN that reaches 3.40 bits/byte vs **3.58 for a backprop transformer at the same data batch size** [V]. It used about **180x the GPU-hours** of the BP baseline [V]. The baseline is a different architecture and was trained with plain SGD, so the loss comparison is weak. The compute ratio is the informative number.

In post-training, low-rank ES is competitive with GRPO up to 14B ([EGGROLL Unrolled, 2609.10980](https://arxiv.org/abs/2609.10980) [V]). There a scalar reward makes backprop's per-token signal less of an advantage.

**Forward gradient with local losses.** Fournier et al. use local-loss gradients as the guess direction instead of random ones and report it is much better ([ICML'23](https://proceedings.mlr.press/v202/fournier23a.html) [R]). But computing those local gradients *is* backprop, within each block.

**Why not displaced.** Information per step. A backward pass gives d useful numbers for about 2x the forward cost. A perturbation gives one number per forward pass. No variance-reduction trick changes that ratio by orders of magnitude, except restricting to a low-effective-rank subspace, which needs a good model to already exist.

### 2.2 Local, greedy and decoupled training

- **Vision.** DGL and later work roughly match BP on CNNs ([Belilovsky et al.](https://ar5iv.labs.arxiv.org/html/1901.08164) [R]). Periodic global phases help ([2208.00821](https://arxiv.org/abs/2208.00821) [R]).
- **LM pretraining (new in 2026).**
  - **Greedy local learning for LM pretraining** ([2610.04867](https://arxiv.org/abs/2610.04867); NeurIPS'26 workshop [V]):
    - 125M and 400M models at Chinchilla budgets;
    - the gap to end-to-end training more than doubles from K=2 to K=4, but shrinks from 125M to 400M at K=4;
    - the best K=4 configuration at 400M is +0.062 nats [V];
    - attention-bearing auxiliary heads recover 22–41% of the gap [V];
    - up to 2.2x less activation memory [V].
  - **SOLO** ([2609.35440](https://arxiv.org/abs/2609.35440) [V]):
    - every module shares a read-only copy of the final readout;
    - 340M–2B on 15B tokens;
    - perplexity gap at K=4 falls from 11.2% to 6.1% between 340M and 2B, and at K=2 from 3.6% to 3.1%;
    - zero-shot accuracy within 0.9 points;
    - up to 1.44x pipeline throughput;
    - auxiliary heads add 11–13% FLOPs per token, and comparisons are at matched tokens, not matched compute [V].
- **Compute.** This is a systems win: no backward locking, O(1) activations per stage, async pipelines. It does not save FLOPs, and on FLOPs alone it is slightly worse than end-to-end training.
- **Why not displaced.** The gap is still 3–6% perplexity at 2B. Pipeline bubbles are already handled well by 1F1B and zero-bubble schedules. The one interesting signal is that **the gap shrinks with scale**. If that continues, local learning becomes a free systems win at frontier scale, but it is still not a 10x FLOP win.

### 2.3 Predictive coding and equilibrium propagation

- **PC.** μPC trains 128-layer residual PC networks stably using a Depth-μP parameterization, on MNIST, Fashion-MNIST and CIFAR-10 [R]. The diagnosis is that the inference landscape grows ill-conditioned with width, depth and training time [R]. The PCX benchmark matches BP on CIFAR-100 and Tiny-ImageNet [R]. Language results are toy-scale: a one-block transformer ([2211.03481](https://arxiv.org/abs/2211.03481) [R]) and unverified model cards [R].
- **EP.** Holomorphic EP matches BP on ImageNet 32x32 for convolutional Hopfield-type networks [R].
- **Compute.** Both need T relaxation or inference iterations per example. That costs more on GPUs, where exact backprop is cheap. Their case is **physical hardware**: analog, neuromorphic or optical, where the forward dynamics come free and weight transport is impossible. They are an energy story, not a FLOP story.

### 2.4 Feedback alignment, target propagation, synthetic gradients, Forward-Forward, Hebbian

- DFA scales to modern tasks with a gap [R]. The scaling-law study of causal decoder transformers finds **no regime where DFA's extra loss is worth its compute saving** [V]. This is the single most useful negative result here, and its method (compare compute frontiers, not accuracy at one size) is the right template for judging any alternative.
- TP and FA performed very poorly on ImageNet in 2018 [R]. No 2024–26 transformer-scale TP result turned up.
- Synthetic gradients: CIFAR parity in 2016 [R]. No modern LLM use found. Pipeline parallelism solved the locking problem they addressed.
- Forward-Forward: best claim is ImageNet 51.6% top-1 in a preprint [R]. Hinton himself framed it as for cortex models and low-power analog hardware, not as a replacement [R].
- Hebbian (SoftHebb): ImageNet 27.3% with a linear probe [R].

### 2.5 Learned optimizers and meta-learned learning rules

- **VeLO.** 4000 TPU-months of meta-training. An independent evaluation found it not faster than tuned baselines and sensitive to the step-count hyperparameter ([Rezk et al.](https://proceedings.mlr.press/v239/rezk23a.html) [R]). Reported to fail beyond about 600M [R].
- **Celo / Celo2.** About 4.5 GPU-hours of meta-training, transferring to a GPT-3 XL (1.3B) task "six orders of magnitude larger" [V]. It is compatible with orthogonalization (Muon-style updates) [V]. The abstract gives no speedup number [V]. A follow-up (ELO, [2607.06772](https://arxiv.org/pdf/2607.06772) [R]) reports **Muon still reaches the lowest loss at 1.3B** [R].
- **Context.** Hand-designed optimizer gains shrink with scale: 1.4x over AdamW at 0.1B, falling to 1.1x at 1.2B ([Fantastic Pretraining Optimizers, 2509.02046](https://arxiv.org/abs/2509.02046) [V]). Moonlight claims about 2x for Muon ([2502.16982](https://arxiv.org/abs/2502.16982) [R]). A late-2026 paper reports AdamW overtaking Muon at large data budgets ([2611.03633](https://arxiv.org/pdf/2611.03633) [R]). A learned optimizer is bounded by the same "what is the best update direction" ceiling. Nothing suggests 10x from this family.
- **Meta-learned plasticity rules.** These win only in data-scarce small networks [R], and lose performance on harder tasks ([Confavreux et al. 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12021293/) [R]).

### 2.6 Hypernetworks and weight generation

- **Text-to-LoRA** (ICML'25) builds LoRAs in one forward pass from a task description. It bridges "much of the gap" to oracle LoRAs zero-shot [R].
- **Drag-and-Drop LLMs** claims "up to 12,000x lower overhead than full fine-tuning" [R]. That counts only per-task cost, not meta-training on a library of trained LoRAs.
- **GHN-3** predicts ImageNet weights that reach 43.7% with no training (vs 76.1% trained), and serves as a faster-converging initialization [R].
- **Verdict.** This is amortization. It is a real 10x+ per task, but only for adapting an existing base, after a meta-training bill paid in backprop. No result predicts a strong *pretrained* model's weights.

### 2.7 Closed-form and analytic training

- Kernels: 90% on CIFAR-10 vs 96% for the equivalent net [R]. Infinite-width kernels lose to finite CNNs and have worse data-scaling exponents [R]. Exact kernel regression costs O(n²) memory and O(n³) time in the dataset size n, so it is a non-starter at LM scale.
- Closed-form local regression (Forward Projection, now in [Nature Communications 2026](https://www.nature.com/articles/s41467-026-69161-1) [R]): one forward pass, comparable to local-learning methods on small biomedical sets [R].
- Closed-form last layers are used as a component ([2510.04606](https://arxiv.org/abs/2510.04606) [R]).
- No closed-form layer-wise training of a transformer LM turned up.
- **Why not displaced.** Least squares solves a convex subproblem cheaply, but the expensive part of deep learning is learning features, which is nonconvex.

### 2.8 Model merging and composition

- **Branch-Train-Merge.** A 64-domain, 22.4B-total ensemble matches a transformer LM trained with 2.5x more compute [R]. Random data splits do not work [R]. Note that the comparison is a 22.4B-*total* ensemble against a dense model, so inference costs more.
- **Merging during pretraining.** Merging constant-LR checkpoints predicts the annealed model and can replace LR decay ([ByteDance 2505.12082](https://arxiv.org/abs/2505.12082); [WSM 2507.17634](https://arxiv.org/abs/2507.17634) [R]). The savings are in schedule flexibility and in evaluation cycles, not 10x.
- **Verdict.** This is reuse, worth 1–2.5x, and it needs a shared base.

### 2.9 Theory of the efficiency gap; ICL, fast weights and test-time training as more efficient learners

- **Lower bounds for gradient learners.** For leap-k targets (k-parity is leap k), online SGD on two-layer nets needs about d^(k−1) time and samples (conjectured; parts proven), matching CSQ lower bounds [R]. Gaussian elimination learns parity with O(d) samples. So gradient learners provably waste samples on some structured problems. It is unknown whether natural data has that structure.
- **ICL as a learner.**
  - Linear self-attention implements gradient-descent steps in its forward pass [R].
  - Transformers can implement ridge regression, Lasso and algorithm selection in context, near-Bayes-optimal on mixed-noise linear models [R].
  - Training an in-context learner with next-token loss is prequential coding, so it jointly minimizes training error and model complexity ([Occam's razor paper, 2410.14086](https://arxiv.org/abs/2410.14086) [V]).
  - So a meta-trained learner *can* be more sample-efficient than SGD on its task distribution, because it learns the prior.
- **Fast weights and TTT.** Linear attention is a fast-weight programmer ([Schlag et al. 2021](https://proceedings.mlr.press/v139/schlag21a.html) [R]). TTT layers make the hidden state a model updated by self-supervised steps (125M–1.3B) [R]. Titans, Hope and Nested Learning extend this (Google, NeurIPS'25, [blog](https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning) [R]; author claims only).
- **Synthesis.** The demonstrated way to beat SGD's sample efficiency is to **learn the learner**, which costs a pretraining run. That moves cost from each new task to a one-off bill. It is not a cheaper way to pay the first bill.

---

## 3. Which have credible paths to 10x?

Be strict about whose compute is counted.

1. **Growth and reuse of smaller models: credible at 2–5x, plausible toward 10x only if stacked.**
   - Progressive depth from 0–1 layers reports about 5x on GPT-2 and up to 7B [V].
   - G_stack reports 1.55x at 7B [R].
   - This is the one descendant of "layer-wise learning" that saves FLOPs. It works by doing most of the training on a smaller network, not by avoiding backprop.
2. **Amortization (ICL, TTT, hypernetworks, learned optimizers): 10x+ per task is established, but only given a base.** If the question is "cost of a new capability on top of an existing model", 10x–1000x is already routine (prompting, Text-to-LoRA, MeZO on memory). If the question is "cost of the first model", none of these help.
3. **Multiplying independent 1.2–2x levers:** optimizer (Muon), growth, merging instead of decay, data selection, and the user's earlier levers. Three independent 2x levers make 8x. Whether they actually multiply is the open empirical question, and the evidence is mixed: optimizer gains shrink with scale [V], and progressive-growth results already use Muon-NSGD [V].
4. **Not credible on GPUs:** ZO and ES pretraining (about 180x *worse* [V]), DFA (worse frontier [V]), FF, Hebbian, TP, closed-form layers. **PC and EP are credible only as energy wins on analog or neuromorphic hardware**, which a 16 GB Mac cannot test meaningfully.

---

## 4. Unclaimed questions a small-scale researcher can test cheaply

Novelty status is from search only, with no citation-tree crawl. "Unclaimed" means I did not find it. It does not mean it does not exist.

### Opening A: do the surviving levers multiply? A factorial compute-to-target study. **Status: PARTLY CLAIMED**

- **Question.** In a 2x2x2 factorial at 10–100M params, measure compute-to-target for:
  - optimizer: AdamW vs Muon;
  - growth: none vs progressive depth / G_stack;
  - schedule: WSD decay vs checkpoint-merge (WSM).

  Is the joint speedup the product of the individual speedups, or does one lever eat another's gain? Do the interactions change between 10M and 100M?
- **Prior art.** [2511.04981](https://arxiv.org/html/2511.04981v1) uses Muon-NSGD for growth runs and compares AdamW vs Muon under growth (Appendix C.5). It finds Muon best at all FLOPs, but does not report the growth speedup separately per optimizer [V]. No paper found reports a factorial. [2509.02046](https://arxiv.org/abs/2509.02046) shows optimizer gains shrinking with scale [V], which is the main risk.
- **Cost.** Fits the existing `harness/train.py` and exp 001. Each cell is a few GPU-hours at 50–100M, and 10–20M cells run on the Mac.
- **Why it matters.** It is the only route found where 10x is arithmetically reachable without new math. A clean negative (levers overlap heavily) is also publishable and decision-relevant.

### Opening B: full-cost break-even for meta-learned learners. **Status: UNCLAIMED as found**

- **Question.** For a task family (synthetic regression or modular arithmetic, then small char-LM domain shifts), what is the total compute, including meta-training, to reach target quality on n new tasks with each of these?
  - per-task backprop from scratch, or from a base;
  - an in-context learner;
  - a Text-to-LoRA-style hypernetwork;
  - a Celo2-style learned optimizer.

  At what n* does each break even, and how does n* scale with task difficulty?
- **Prior art.** Search found no break-even accounting in FLOPs. The closest is a single-author repo that defines a full-cost "learning amortization" metric and reports *no* positive amortization in its experiments ([github](https://github.com/jacksonjp0311-gif/learning-amortization) [R]; low authority). The Occam's-razor/prequential paper [V] gives the theory for why ICL can be more sample-efficient, but does no compute accounting.
- **Cost.** Mac-sized: models of 1–20M params, synthetic data.
- **Why it matters.** It tests directly whether "a more efficient learner exists". It does that by asking when learning the learner pays for itself, which is the only form of 10x that is already known to exist.

### Opening C: compute-frontier scaling for the 2025–26 backprop alternatives. **Status: UNCLAIMED as found**

- **Question.** Redo the DFA scaling-law method ([2210.14593](https://arxiv.org/abs/2210.14593) [V]) for:
  - SOLO-style shared-output local learning;
  - greedy local learning with attention auxiliaries;
  - low-rank ES (EGGROLL);
  - optionally μPC on a small transformer.

  Fit loss vs *FLOPs*, not loss vs tokens, at 1M–50M params. Does any alternative have a better exponent? Does the local-learning gap keep shrinking as a power law?
- **Prior art.** SOLO measures 3 sizes at matched *tokens*, and its FLOPs are 11–13% higher [V]. The greedy-LM study measures 2 sizes [V]. EGGROLL gives one size and one compute ratio (180x) [V]. No one has published FLOP frontiers for these.
- **Cost.** Mac for the 1–10M points, rented GPU for 50M.
- **Expected result.** No better exponent; that is the prior from DFA and the dimension argument in §2.1. The useful outputs are the slope of the local-learning gap against scale, which tells whether it is a systems win at frontier scale, and a definitive "ES costs X·d^α more" curve. This is lower upside than A or B. Do it only if the result feeds a decision.

### Smaller, cheaper checks

- **Effective rank of the pretraining Hessian over training.** MeZO's theory says ZO slowdown ∝ effective rank [V]. Measuring that rank (Hutchinson or Lanczos at 1–10M params) across a pretraining run would show *when* ZO or ES becomes viable: late in training, or never. About an hour on the Mac. Status: not checked for novelty. Hessian-spectrum papers exist, so likely partly claimed.
- **Growth plus local learning.** Train only the newly added layers locally right after each growth step, then finish end-to-end. It might combine the memory win of local learning with the FLOP win of growth. Not checked for novelty.

---

## 5. Not verified / caveats

- EA4LLM's 0.5B–32B ES "pretraining" claim: no loss or compute comparison was confirmed.
- The VeLO "fails beyond 600M" claim comes second-hand, via 2602.19142.
- Celo2's speedup over AdamW: the abstract gives no number. I did not read the tables.
- The G_stack, LiGO, BTM and Text-to-LoRA numbers are [R], from search extracts.
- The progressive-growth "5x" baseline is the full-depth model. Whether that baseline was tuned as hard is not established [V for the claim, unknown for fairness].
- The human-vs-LLM data gap figures are popular-press and abstract level, and do not control for priors or modality.
- No Semantic Scholar or citation-tree crawl was done for openings A–C.
