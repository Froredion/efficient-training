# Frontier systems efficiency, excluding precision

Survey date: 2026-12-23. Question: at frontier scale (trillion-parameter MoE, 10K–100K+ accelerators), where does time go besides the GEMMs? Which losses grow with scale? Do algorithmic communication cuts (DiLoCo and relatives) save or cost compute-to-target? And what can one person test cheaply?

Scope: this builds on [`../directions/05-hardware-gap.md`](../directions/05-hardware-gap.md), which covered single-GPU and small-model utilization and Llama 3's MFU table. That material is not repeated. **Low-precision training (FP8/FP4) is excluded.** Where a source reports FP8 throughput, it appears only as a reported number, never as a lever.

Tags: **[V]** = number read on the linked source page during this survey. **[R]** = search snippet or secondary source; check before quoting. **[C]** = computed here from cited inputs (arithmetic shown).

---

## 0. Bottom line

1. **Frontier dense runs sit at ~38–43% BF16 MFU. Frontier MoE runs sit at ~28–35%.** Effective-time ratio (goodput/ETTR) is 85–97%. Multiplying through, the end-to-end fraction of peak is roughly **25–40%**. Engineering headroom on top of that is perhaps **1.5–2x**, and most of it is overlap and kernel work on MoE all-to-all, which labs already do in-house (DualPipe, MegaScale-MoE, K2's overlap). It is not open research for an outsider.
2. **Three losses grow with scale**:
   - Failure/restart overhead grows linearly with GPU count unless restart time and checkpoint write time shrink with it.
   - MoE dispatch share grows with EP width.
   - Data-parallel sync grows once the global batch hits the critical batch size, so the per-GPU batch must shrink.

   **Stragglers did not grow with job size** in the one large trace study.
3. **DiLoCo-style low-communication training is no longer a fringe idea at frontier labs.** Google DeepMind (with Jeff Dean as an author) published *Decoupled DiLoCo* in April 2026: 88% vs 58% goodput at 1.2M simulated chips. **But its cost in compute-to-target is real and usually unstated:**
   - Converting the published loss gaps through the scaling law, M=4 replicas cost **~6%** more compute at 2.4B.
   - M=8 costs **~26%** [C, §3.1].
   - M=2 is about break-even or a small gain.

   DiLoCo is a win when communication or failures bind. On a healthy single cluster it is a tax.
4. **Cheapest frontier-relevant open questions** (§5), all algorithmic and so simulable on one machine:
   - (Q1) Does DiLoCo's H-penalty shrink or grow with model size? Published results conflict.
   - (Q2) Is the reported post-SFT collapse after DiLoCo pretraining real once loss is matched?
   - (Q3) Does the MoE-specific DiLoCo penalty change with expert granularity and scale? Measured only at 78M with 8 experts.

---

## 1. Established numbers: where frontier time goes

### 1.1 MFU and throughput

| Run | Scale | Utilization | Tag / source |
|---|---|---|---|
| Llama 3 405B (dense) | 8K–16K H100 | 38–43% BF16 MFU | [V] [Llama 3, Table 4](https://arxiv.org/html/2407.21783) |
| Llama 4 Behemoth (~2T total, 288B active MoE) | 32K GPUs | 390 TFLOP/s/GPU reported, in FP8. As a fraction of the BF16 dense peak (989) that is **≈39%** | [R] [Meta blog](https://ai.meta.com/blog/llama-4-multimodal-intelligence/); [C] 390/989. Third-party claim that Behemoth was abandoned: [R] [Klockwood](https://glennklockwood.com/garden/llama-4) |
| DeepSeek-V3 (671B / 37B active) | 2048 H800 | ≈35% of BF16-peak-equivalent | [C] in 05-hardware-gap (from 180K GPU-h per T tokens, [V] [report](https://arxiv.org/html/2412.19437)) |
| MegaScale-MoE 352B MoE | 1,440 Hopper | 1.41M tok/s. **MFU falls from 32.5% to 27.9%** under strong scaling. Up to 1.88x Megatron-LM | [V] MFU, [R] headline: [MegaScale-MoE, EuroSys'26](https://arxiv.org/html/2505.11432v3) |
| Kimi K2 (1.04T / 32B active) | H800, multiples of 32 nodes | **No MFU reported** | [V] [K2 report §2.4](https://arxiv.org/html/2507.20534v2) |
| Gemini 2.5 | multiple 8,960-chip TPUv5p pods, multi-datacenter, synchronous DP across pods | No MFU. **93.4% of time in TPU compute** | [V] [Gemini 2.5 report](https://arxiv.org/html/2507.06261v4) |

The pattern: **MoE costs roughly 5–15 MFU points against dense at equal scale**, and the gap goes to communication.

### 1.2 Communication: MoE all-to-all is the frontier-specific cost

- **DeepSeek-V3** [V] ([report](https://arxiv.org/html/2412.19437)):
  - Cross-node EP gives a computation-to-communication ratio of **"approximately 1:1"**.
  - NVLink is 160 GB/s and IB 50 GB/s, a 3.2x ratio. Node-limited routing sends each token to at most 4 nodes.
  - **20 of 132 SMs (15%) are dedicated to communication.**
  - Parallelism is PP16, EP64, ZeRO-1, with no tensor parallelism.
  - The DualPipe bubble is (PP/2−1)(F&B+B−3W), against (PP−1)(F+B) for 1F1B, at the cost of holding 2x the parameters.
  - **No rollbacks** in the whole run.
- **Kimi K2** [V] ([report](https://arxiv.org/html/2507.20534v2)):
  - PP16 with virtual stages, EP16, ZeRO-1, 8×400 Gbps RoCE per node.
  - EP=16 was chosen as "the smallest feasible" to keep EP overhead low. DualPipe was rejected because of its 2x parameter and gradient memory.
  - All-to-all is overlapped through interleaved 1F1B, and activations are offloaded to CPU.
- **MegaScale-MoE** [V] ([paper](https://arxiv.org/html/2505.11432v3)):
  - Unoptimized, communication is **43.6% of forward time and 32% of total training time** on Hopper.
  - Overlap recovers +9% (inter-operator) and +6% (intra-operator) throughput.
  - Multi-node TP can push communication **"beyond 50%"**.
- **The all-to-all share grows with EP width** [R] ([Expert Coupling, arXiv 2610.09372](https://arxiv.org/pdf/2610.09372), snippet only): going from EP8 to EP32 raised the share from **13.5% to 44.8% (top-2)** and from **24.0% to 60.4% (top-6)**.
  - Older survey range: 30–60% of MoE-layer time ([Parm](https://arxiv.org/html/2407.00599v2) [R]).
  - A secondary claim: "a frontier MoE training step spends roughly half of its forward-pass time inside two AlltoAll calls" ([2605.20982](https://arxiv.org/html/2605.20982) [V] quote, citing Bernadskiy et al., HOTI'25. Not independently measured).
- **Load imbalance is set by the router, not by placement** [V] ([2605.20982](https://arxiv.org/html/2605.20982)): the per-expert max/mean token ratio is 14–31 depending on architecture, and changes by ≤5% across EP 4→32. All-to-all finishes when the most-loaded rank does. Worst-case training slowdown from imbalance: up to 5.18x on V100 ([Hecate](https://arxiv.org/html/2502.02581v1) [R]).
- **Dense DP gradient compression mostly doesn't pay in a datacenter.** It beat optimized synchronous DP in only **6 of 200+** setups ([Agarwal et al., MLSys'22](https://arxiv.org/abs/2103.00543) [R]).

### 1.3 Failures, goodput, checkpointing

| Source | Number | Tag |
|---|---|---|
| Llama 3, 16K H100, 54 days | 466 interruptions, **419 unexpected (~7.8/day)**. ~78% hardware. Faulty GPU 30.1%, HBM3 17.2%, software 12.9%, network 8.4%, SDC 1.4%. **>90% effective training time**. Checkpoints 1 MB–4 GB per GPU; Tectonic 2 TB/s sustained | [V] [Llama 3](https://arxiv.org/html/2407.21783) |
| Meta RSC (A100, 11 months, 4M jobs) | 6.50 / 2.34 failures per 1000 node-days. **MTTF: 1024-GPU jobs 7.9 h; projected 16K 1.8 h, 131K 0.23 h** (MTTF ∝ 1/N). Largest jobs reach ETTR 0.85–0.9. Reaching ETTR 0.9 at ~12K GPUs needs **~10 s checkpoint writes** or a ~6.5x lower failure rate | [V] [Kokolis et al., HPCA'25](https://arxiv.org/html/2410.21680v2) |
| Gemini 2.5 | 93.4% of time in TPU compute; the rest is split about evenly between elastic reconfiguration and cases where elasticity failed. Slice-granular elasticity runs at ~97% throughput while a slice recovers, and costs "tens of seconds" per interruption (vs 10+ minutes without elasticity). **0.25% of steps replayed for suspected SDC, 6% of those genuine.** ~4.5% of steps were replays or rollbacks for debugging | [V] [Gemini 2.5](https://arxiv.org/html/2507.06261v4) |
| Gemini 1.0 | Goodput 85% → 97% | [R] [Gemini 1](https://arxiv.org/pdf/2312.11805) |
| ByteRobust | 97% ETTR, 9,600 GPUs, 3 months | [R] [SOSP'25](https://arxiv.org/html/2509.16293v4) |
| MegaScale (2024) | >100 recoveries in one run | [R] [MegaScale](https://arxiv.org/pdf/2402.15627) |
| Fast recovery systems | Recovery 1,000 s → 29 s at 128 GPUs ([FFTrainer](https://arxiv.org/html/2512.03644v1)); 88 s on 64 A100 ([Leto](https://arxiv.org/pdf/2610.00687)) | [R] |

**ETTR projected to 100K GPUs** [C], using the Meta formula ETTR ≈ (1 − N·r·(u₀ + Δt/2)) / (1 + w/Δt) with the optimal interval Δt = √(2w/(N·r)). Inputs: r = 5×10⁻³ failures per node-day and 12,500 nodes, so N·r = 62.5 failures/day and MTTF ≈ 23 min.

| Checkpoint write w | Restart u₀ | Optimal Δt | ETTR |
|---|---|---|---|
| 5 min | 10 min | 15 min | **0.18** |
| 10 s | 10 min | 2.8 min | **0.48** |
| 10 s | 1 min | 2.8 min | **0.85** |

So **restart time, not checkpoint cost, is what binds at 100K**. That is why Gemini-style elasticity, which loses tens of seconds per event and never restarts globally, and Decoupled DiLoCo, with zero global downtime, are the frontier answer. Llama 3's own rate (419 / 54 days / 2,000 nodes ≈ 3.9×10⁻³ per node-day [C]) is close to Meta RSC's.

### 1.4 Stragglers

The ByteDance trace (OSDI'25) ([paper](https://arxiv.org/html/2505.05713v2) [V]):

- **42.5% of jobs straggle** (more than 10% slowdown), and **10.4% of all GPU-hours are wasted**. 10% of jobs waste ≥21.3%, and 1% waste ≥45%.
- **No obvious correlation with job size.**
- Causes:
  - Pipeline-stage partition imbalance, mainly the last stage (39.3% of straggling jobs).
  - Sequence-length imbalance (21.4%, 1.34x average slowdown).
  - GC pauses (planned GC gave +12.6% on one job).
  - Faulty single workers only 1.7%.
- Computation, not communication, causes most of the waste.

**So stragglers are a large but scale-flat loss, mostly from software and load balance.**

### 1.5 The long-run wall

- Epoch estimates data-movement limits start cutting utilization above **~2e28 FLOP** for a 3-month run, with a hard latency wall at **~2e31** ([Epoch](https://epoch.ai/blog/data-movement-bottlenecks-scaling-past-1e28-flop) [R]; [paper](https://arxiv.org/html/2411.01137v2) [R]).
- The proposed escapes are larger batches, or a cheaper optimizer with less communication.
- The critical batch size scales mainly with **data size, not model size** (∝ D^~0.47) ([Zhang et al., ICLR'25](https://arxiv.org/html/2410.21676v4) [R]; exponent from [Kempner summary](https://kempnerinstitute.harvard.edu/research/deeper-learning/how-does-critical-batch-size-scale-in-pre-training-decoupling-data-and-model-size) [R]).
- DiLoCo raises the optimal batch size. The joint fit is B ∝ N^0.47·M^0.34 ([Charles et al.](https://arxiv.org/html/2503.09799v1) [V]), and MuLoCo's critical batch is 2–4x DiLoCo's at 3.1B ([MuLoCo](https://arxiv.org/html/2505.23725v2) [V]). That is a direct lever on the wall.

---

## 2. Which losses grow with scale

| Loss | Scale behaviour | Evidence | Frontier headroom |
|---|---|---|---|
| Failures / restarts | **Linear in GPU count** (MTTF ∝ 1/N) | [V] Meta RSC; [C] §1.3 | 3–15% at 16K now; **collapses to <50% at 100K without elasticity** [C]. Elastic systems already reach 93–97% |
| MoE all-to-all | **Grows with EP width and top-k** (13.5→44.8%) | [R] 2610.09372; [V] MegaScale-MoE 32% of total | 10–30% of step time even after overlap; the biggest single systems term for MoE |
| MoE load imbalance | Flat in EP, set by router (max/mean 14–31) | [V] 2605.20982 | Hidden by capacity and balancing; aux-loss-free balancing is standard |
| DP gradient sync | Grows once the global batch ≥ critical batch (per-GPU batch shrinks) | [R] Epoch; [V] Charles et al. Table 6: DP needs **105 / 222 / 391 Gbit/s** for 50/90/99% utilization at 10B, and 324 Gbit/s for 50% at 671B | Small inside one fast cluster; dominant across datacenters |
| Pipeline bubble | (PP−1)/(V·M) grows as microbatches per replica shrink | [V] Llama 3, DeepSeek-V3 | DualPipe roughly halves it; memory-limited |
| Stragglers | **Not size-correlated** | [V] OSDI'25 | ~10% GPU-hours, mostly software |
| Silent data corruption | ∝ chip count | [V] Gemini 2.5 (0.25% of steps replayed) | Small, but a correctness risk |

**The end-to-end ceiling** [C]:

- Dense: ~42% MFU × ~0.92 goodput ≈ 39% of peak, against a plausible ceiling of ~60% × 0.97 ≈ 58%. That is **~1.5x**.
- MoE: ~30% × 0.92 ≈ 28%, against ~55% × 0.97 ≈ 53%. That is **~1.9x**.

Most of this headroom is engineering that labs do privately (custom collectives, SM partitioning, tile-level fusion of communication and compute). None of it approaches an order of magnitude.

---

## 3. Algorithmic ways to cut communication

### 3.1 DiLoCo scaling laws: what they say, and what they cost in compute-to-target

[Charles et al., NeurIPS'25](https://arxiv.org/html/2503.09799v1) [V]. Setup: Chinchilla budget D=20N, 35M–2.4B swept, 4B and 10B extrapolated, H=30.

| N | DP loss | M=1 | M=2 | M=4 | M=8 |
|---|---|---|---|---|---|
| 35M | 3.485 | −0.1% | +0.7% | +2.0% | +3.9% |
| 335M | 2.784 | −0.3% | +0.1% | +0.9% | +2.0% |
| 1.3B | 2.460 | −0.4% | +0.2% | +0.5% | +1.3% |
| 2.4B | 2.326 | −0.4% | −0.1% | +0.3% | +1.1% |
| 10B (predicted) | 2.090 | −0.19% | −0.19% | +0.29% | — |

- **The gap shrinks with N.** The joint fit is L ≈ 19.23·N^−0.0985·M^0.0116. The best parametric form is A·N^(α+βM)+C.
- The optimal outer LR is roughly independent of N, but rises with M and H.
- **H sweep** (1–300): H=1 is worst. The loss rises with H at fixed N and M, "with the increase smaller for larger models". The paper's text gives no per-H numbers.
- **Communication:** at 10B and 90% utilization, DP needs 222 Gbit/s; DiLoCo needs 86.8 (H=10), 13.3 (H=100) or 4.3 (H=300).

**What it costs in compute-to-target [C].** The authors don't state this, and the field mostly doesn't either.

- The DP fit at D=20N is L = 18.13·N^−0.0953. Since C = 120N², L ∝ C^−0.0477, so a loss ratio r equals a compute multiplier of r^21.
- M=8 at 2.4B (+1.1%) → **1.26x compute**. This cross-checks against interpolating DP between 1.3B and 2.4B: equal loss at N≈2.14B, and (2.4/2.14)² = 1.26.
- M=4 at 2.4B (+0.3%) → **1.065x**. M=4 at 10B (+0.29%) → **1.06x**.
- M=2 at 2.4B (−0.1%) → **0.98x**, a small gain. M=1 (−0.4%) → **0.92x**. M=1 means "DP with a lookahead/Nesterov outer step"; it is an optimizer gain, not a distribution effect.
- Caveat: the pure power law has no irreducible term. With an irreducible term, the exponent on reducible loss is larger and the multipliers come out somewhat different. Treat these as ±30% of the multiplier's excess.

**Reading:** with several replicas, DiLoCo pays roughly 5–25% compute to cut communication by 100x or more. That is worth it only where communication or failures cost more than that: across datacenters, at 100K+ chips, or on slow links. **The M=1 "DiLoCo beats DP" result is real, but it is an optimizer effect.**

### 3.2 Follow-ups and conflicts

- **Streaming DiLoCo** ([Douillard et al. 2025](https://arxiv.org/html/2501.18512) [V]):
  - Syncs fragments of 3 layers each, so peak bandwidth falls by 8x on a 24-layer model. Overlap τ ≤ 5 steps, and outer gradients are sent in 4 bits.
  - **400x fewer bits than DP.**
  - At 1B it matches DP: loss 2.48 vs 2.49, HellaSwag 46.6 vs 46.6. On Dolma it matches DP up to 250B tokens.
  - Simulated ~95% utilization at 1–5 Gbit/s for 1B–100B, where DP needs 100–300 Gbit/s.
  - All of it at **M=2**.
  - (The 4-bit outer-gradient quantization is communication compression, not low-precision training. Note it, and decide separately whether it fits the precision exclusion.)
- **Decoupled DiLoCo** ([Douillard, …, Dean, Apr 2026](https://arxiv.org/html/2604.21428) [V]):
  - Independent learners and a central syncer with a quorum, an adaptive grace window and token-weighted merging.
  - At 1.2M simulated chips with 1-year per-chip MTBI (cluster MTBF under a minute): **88% goodput vs 58% for elastic DP**. At 2.4M chips (modelled): M=16 gives 86% vs 40%.
  - Quality: 5B dense text average 69.8 vs 70.1 for DP (no failures). MoE at 2.8B/3.8B active: parity (68.4 vs 68.4).
  - Two orders of magnitude less bandwidth.
  - **This is the frontier-lab claim on fault tolerance. The failure-tolerance question is no longer open.**
- **More replicas hurt, and the inner optimizer decides by how much**:
  - [MuLoCo](https://arxiv.org/html/2505.23725v2) [V]: a Muon inner optimizer beats AdamW-DiLoCo for K>2. At 15B with K=16, loss is 1.917 vs 1.887 for DP AdamW (+1.6%). Lossless at 4-bit.
  - [Belilovsky et al., Oct 2026](https://arxiv.org/html/2610.19064v1) [V], at R=96 and 512M, compares each optimizer with its own DP baseline: **AdamW +12%, Muon +7.7%, SOAP +4.4%, SPlus +2.1%**. Whitening inner optimizers scale well to 96 replicas, and the gap shrinks with scale.
  - [IsoLoCo](https://arxiv.org/abs/2607.03011) [V abstract]: merging-style aggregation beats averaging, and its advantage grows with more workers.
- **H tolerance vs scale: published results conflict.**
  - Charles et al.: the H-penalty is smaller for larger models (qualitative, H ≤ 300).
  - [Factored Gossip DiLoCo](https://arxiv.org/html/2606.22768v1) [V]: H=1000 has a "small effect at 160M" but is "noticeably worse at 600M and 1.5B", "indicating reduced tolerance to long local intervals as scale increases".
    - At 1.5B, M=8: ppl 18.65 / 22.67 / 28.17 for H = 100 / 500 / 1000, vs DP 17.53.
    - **But its 160M and 600M runs use different datasets** (WikiText vs FineWeb), so scale is confounded.
  - Nobody has swept H × N on one dataset with D/N fixed and H also counted in tokens. This is Q1.
- **Downstream conflict.**
  - Charles et al. report better downstream at scale.
  - [nanochat meets DiLoCo](https://arxiv.org/html/2511.13761v1) [V] (550M, M=8, H=100): pretraining loss is 0.15–0.20 higher, and after mid-training **ChatCORE is 0.019 vs 0.106 for DDP (more than 5x lower)**. SFT ChatCORE is 0.016 vs 0.119. The "Hybrid" (DiLoCo pretraining, then DDP mid-training and SFT) does not recover.
    - The authors call this "irreversible representation drift", but in the body it is a hypothesis. There is apparently one seed, and **the loss gap is not controlled for**.
  - A repeated-data paper finds DiLoCo improves HellaSwag by 1.7–3.1% ([2610.15965](https://arxiv.org/pdf/2610.15965) [R]).
  - This is Q2.
- **MoE under DiLoCo** ([Xin, Dec 2026](https://arxiv.org/html/2612.01273) [V]; an independent researcher, one T4):
  - Setup: 78M total / 17M active, 8 experts top-2, K=4, ~400M tokens.
  - The MoE-specific extra gap over dense is a flat **0.029–0.033 for H = 16–256**, while the dense gap grows 0.158 → 0.354.
  - Aux-loss-free bias balancing still works (imbalance 0.019–0.030 vs 0.095–0.136 with an aux loss), whether the bias is averaged or kept local.
  - Syncing the experts less often ("lagging experts") is harmful.
  - **Single size, coarse experts.** This is Q3.
- **Asynchrony:**
  - [Eager updates](https://arxiv.org/html/2502.12996v1) [R]: naively applying outer gradients one round late hurts, and local eager updates recover it.
  - Async local-SGD with delayed Nesterov matches the synchronous version per step up to 150M ([Liu et al.](https://arxiv.org/html/2401.09135v2) [R]).
  - [HeLoCo](https://arxiv.org/html/2606.00271v1) [R]: stale pseudo-gradients disagree in direction under heterogeneity.

### 3.3 DeMo and gradient compression

- **DeMo** ([Peng, Quesnelle, Kingma; ICLR'26](https://arxiv.org/html/2411.19870v2) [R]): local momentum, then DCT plus top-k of the fast components, then error feedback. **Up to 85x less data per GPU** at 300M/1B, with comparable loss. No independent compute-to-target study at scale was found.
- **Decentralized runs** (self-reported):
  - [INTELLECT-1](https://arxiv.org/html/2412.01152v1) [R]: 10B, 1T tokens, 83% utilization across continents, 96% within the US, 400x less bandwidth. Its loss vs a DP twin was not established.
  - [Covenant-72B](https://arxiv.org/pdf/2603.08163) [R]: ~94.5% utilization.
  - [DiLoCoX](https://arxiv.org/html/2506.21263v1) [R]: 107B over 1 Gbps.
  - None reports compute-to-target vs a matched DP run at that scale.
- **In-datacenter compression rarely wins** (6/200+, above). PowerSGD's orthogonalization cost eats its gains ([Han et al.](https://arxiv.org/pdf/2407.01378) [R]).

**Scale trend:** every DiLoCo family gap (M penalty, inner-optimizer penalty) **shrinks with model size** in two independent groups (Google; Mila). The H penalty is the exception, with conflicting evidence. The trend is favourable for frontier use, and that is why Google is productizing it.

---

## 4. What transfers from a Mac

DiLoCo with M replicas is **mathematically exact when simulated sequentially on one device**: run replica 1 for H steps, then replica 2, and so on, then do the outer step. Quality results (loss, H-penalty, downstream) transfer to a cluster. Wall-clock and bandwidth results do not, but those are modelled analytically anyway (Charles Table 6). This is the rare frontier-systems question where the 16 GB Mac is a valid instrument.

Memory: M replicas × (params + AdamW state) ≈ M × 16 B/param. With M=4 at 60M that is ~4 GB; at 150M it is ~10 GB. Inactive replicas can be kept in CPU RAM or on disk.

Mac throughput: ~2–3 TFLOP/s bf16 ([05](../directions/05-hardware-gap.md) §6), so ~1.5 TFLOP/s effective. A 20M model at D=20N (400M tokens) takes 6·2e7·4e8 = 4.8e16 FLOP, about **~9 h** [C]. That is too slow for big sweeps. **Use the Mac for ≤20M, and rented GPU for 60–150M.** On an H100 at ~350 TFLOP/s effective, a 150M model at 3B tokens is 2.7e18 FLOP ≈ 2.1 h ≈ $5 [C].

---

## 5. The three most promising unclaimed questions

### Q1. Does DiLoCo's sync-interval penalty shrink or grow with model size? Is the right unit steps or tokens?

- **Why it matters at frontier scale.** H sets bandwidth directly. Going from H=30 to H=300 is another 10x of communication saved (Charles Table 6: at 90% utilization, 13.3 → 4.3 Gbit/s). Frontier runs would choose H by extrapolating. If the penalty grows with N, as Factored Gossip suggests, extrapolating from small models picks an H that is too large. If it shrinks, as Charles suggests, frontier runs can use much larger H than they do now (H=24–100).
- **Novelty: partially open.**
  - Charles swept H with qualitative claims only, and at H ≤ 300.
  - Factored Gossip changed dataset with scale.
  - Belilovsky and MuLoCo fix H=30, or sweep H only at one size.
  - No study found fixes D/N and data, sweeps H × N, and fits a penalty law. No study tests whether tokens-per-round (H × B_local) or step count is the invariant. Charles shows the optimal batch moves with M, so step-H and token-H differ across their own grid.
  - Risk of being scooped: moderate. Google or Mila could add this to a follow-up.
- **Design.**
  - Models: GPT-2-style, N ∈ {6M, 20M, 60M, 150M}. Data: one corpus (FineWeb-Edu). D=20N. M=4 with an AdamW inner optimizer, plus a Muon arm at the two largest sizes.
  - H ∈ {30, 100, 300, 1000}. Outer Nesterov LR from {0.5, 0.7, 0.9}, tuned at H=100 and H=1000 for each N.
  - Batch-invariance arm: at 60M, halve B_local and double H (same tokens per round) vs halve B_local at the same H.
  - DP baseline per N, with LR tuned.
  - Metric: Δ(N,H) = L_DiLoCo/L_DP − 1. Fit Δ = c·H^a·N^b. **The sign of b is the result.** Convert to a compute multiplier through the DP fit (§3.1).
  - Two seeds at the 6M and 20M sizes, to size the noise. Δ differences of ~0.3% need a seed σ ≲ 0.1%.
- **Cost.** 6M and 20M on the Mac: ~25 runs, a few days in the background. 60M and 150M on a rented 4090/A100/H100: ~20 runs ≈ **$30–60**. A cheap version (≤60M only) costs about $10.
- **Expected effect.** Charles's numbers imply Δ at H=30, M=4 falls from ~2% at 35M to ~1% at 335M. At H=1000, expect 3–8% at 20M (Xin's 78M MoE dense gap is already 0.35 nats at H=256 with K=4, though at a different scale). Either sign of b is publishable as a trend. A clean "b<0 and token-H is the invariant" result would justify H≈1000 at frontier scale, about 3–10x less communication than current practice, for a fixed compute tax.
- **Risks.**
  - Four sizes up to 150M may not reveal a trend that turns only above 1B. Factored Gossip's turn was between 160M and 600M.
  - Outer-LR tuning interacts with H, and under-tuning at large H biases toward "penalty grows".
  - Small models at D=20N are noisy.

### Q2. Is the DiLoCo post-training collapse real once pretraining loss is matched?

- **Why it matters at frontier scale.** If DiLoCo-pretrained weights adapt worse in mid-training and SFT at equal pretraining loss, every frontier low-communication plan carries a hidden post-training cost that loss-based scaling laws can't see. If the collapse is just the 0.15–0.2 loss gap plus noise, the scary claim goes away.
- **Novelty: open.** The single nanochat report has, apparently, no seed variance and no loss matching. Charles reports better downstream, and a repeated-data paper reports +1.7–3.1% HellaSwag. No loss-matched replication was found.
- **Design.**
  - nanochat at reduced depth, d8–d12 (~50–150M), using the public nanochat DiLoCo fork. Pretrain:
    - (a) DDP;
    - (b) DiLoCo with M=8, H=100;
    - (c) DiLoCo with M=2, H=30, which has a near-zero loss gap.
  - Take a **DDP checkpoint saved earlier, at the same validation loss as (b)'s final checkpoint**.
  - Run identical mid-training and SFT on all four. Evaluate CORE, ChatCORE, MMLU and GSM8K with 3 seeds of mid-training and SFT.
  - Add a probe: CKA between the DDP and DiLoCo representations at matched loss, and the change in weight-spectrum anisotropy.
  - The decisive comparison is (b) against the loss-matched DDP checkpoint.
- **Cost.** A d12 nanochat speedrun-class pretrain is on the order of an hour on 8×H100 at full depth. At d8–d10 on 1×H100 the four pretrains plus SFTs should be **~$20–40** (estimate; nanochat's d20 reference costs ~$100 on 8×H100, [R]). The SFT stage alone fits on the Mac.
- **Expected effect.** Prior: most of the gap is the loss gap. A loss-matched DDP checkpoint will probably also score far below the final DDP on ChatCORE, because ChatCORE at this size is close to the floor and nonlinear in loss. Expect the matched difference to be ≤ the seed σ. If instead DiLoCo is still more than 2σ worse at matched loss, that is a genuine, frontier-relevant negative result.
- **Risks.** At these sizes chat metrics sit near chance, so any effect is hard to resolve. The original paper's mid-training recipe may be the cause (wrong outer LR at H=30 during SFT, for instance). Mitigate with base-model CORE plus perplexity on held-out SFT data, which are less floor-bound.

### Q3. Does the MoE-specific DiLoCo penalty change with expert granularity and scale?

- **Why it matters at frontier scale.** Every frontier model is a fine-grained MoE: DeepSeek-V3 has 256 routed experts with top-8, K2 has 384. Expert weights are about 95% of the parameters, so they dominate the outer-sync bytes. Xin measured a flat ~0.03-nat MoE extra gap at **8 coarse experts and 78M total**. With fine-grained experts, each expert sees fewer tokens per round, so its pseudo-gradient is noisier and routing can diverge more between replicas. The penalty may grow. If it doesn't, experts could be synced *less* often than the dense trunk, which would cut ~90% of outer-sync bytes. Xin's "lagging experts" did badly at coarse granularity, but tested only syncing every 4H.
- **Novelty: mostly open.**
  - Xin (Dec 2026) has a single size and 8 experts.
  - Decoupled DiLoCo shows MoE parity at 2.8B/3.8B active, but reports neither the granularity nor the H sensitivity.
  - No study found varies granularity under DiLoCo.
- **Design.**
  - Active ~10–20M (Mac-feasible; total parameters up to ~150M fits at M=4 if inactive replicas sit in CPU RAM).
  - Granularity at fixed active and total parameters: {8 experts top-2, 32 top-8, 64 top-8 plus 1 shared}, with aux-loss-free bias balancing.
  - K=4, H ∈ {30, 100, 300}. A dense control at equal active parameters.
  - Metrics:
    - The MoE extra gap.
    - Agreement in routing across replicas: the share of tokens assigned to the same experts before each merge.
    - Per-expert pseudo-gradient norm and its correlation with token count.
    - The imbalance spike after each merge.
  - Then the expert-sync-interval arm: experts synced every 2H and 4H with an expert-specific outer LR.
- **Cost.** Mac only: ~20 runs at ~4–10 h each. **$0**, or ~$15 to speed it up on GPU.
- **Expected effect.** The MoE extra gap grows from ~0.03 to ~0.05–0.08 nats at 64 experts (speculative, based on tokens per expert per round falling 4–8x). Routing agreement at merges should drop with granularity. A well-tuned expert-specific outer LR might make 2H expert sync roughly free, a ~45% cut in outer-sync bytes [C: 0.9 × 0.5].
- **Risks.**
  - At 10–20M active, fine-grained experts are tiny (d_ff of 64–128), which may not represent frontier behaviour.
  - Fixing the token budget at a small scale means each expert sees very few tokens. That confounds "granularity" with "undertrained experts".
  - Xin may publish a follow-up.

### Not recommended, or already claimed

- **Failure/straggler-tolerant DiLoCo:** Google's Decoupled DiLoCo has it at 1.2M simulated chips.
- **Inner-optimizer × replicas:** MuLoCo and Belilovsky et al. 2026 claim it.
- **MoE all-to-all kernels and overlap:** this needs multi-node hardware, and DeepSeek, ByteDance and Moonshot are far ahead.
- **Gradient compression inside a datacenter:** a known negative result.
- **ETTR modelling:** the Meta formula plus §1.3 already answers it.

---

## 6. Expected effect sizes and risks overall

- **Systems headroom at frontier scale is ~1.5x (dense) to ~2x (MoE)** in fraction of peak, and it is mostly closed by private engineering. An independent researcher can't move it.
- **The algorithmic communication levers are not compute savers.** At multi-replica settings they cost **~6–26% compute-to-target** [C], in exchange for 100–400x less bandwidth and much better goodput at 100K+ chips (88% vs 58%). The frontier-relevant research is about **shrinking that tax** (the effect of H, granularity and the optimizer on it), not about a 2x.
- The most valuable possible outcome of Q1–Q3 is a scale-trend law that lets frontier runs choose a sync interval or expert-sync policy 3–10x more aggressive at a known cost. That is a **bandwidth and goodput** gain. It counts as a compute gain only where the run is communication- or failure-bound.
- **Main shared risk:** sub-200M trends may not extrapolate. Factored Gossip suggests H tolerance may turn between 160M and 600M. Budget one 400–600M confirmation run (~$15–25 on an H100) for whichever question shows a clean trend.

### Unverified claims flagged

- The 2610.09372 EP-scaling numbers are from a snippet.
- The Llama 4 Behemoth status is a third-party claim.
- The Gemini 1 goodput figure is from a snippet.
- The INTELLECT-1, Covenant and DiLoCoX numbers are self-reported.
- There is an internal inconsistency in Charles et al. (text says 0.26%, Table 4 says +0.3% for M=4 at 2.4B).
- Factored Gossip's text and its M=16 table disagree.
