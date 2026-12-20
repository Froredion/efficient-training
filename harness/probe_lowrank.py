"""Can the whole backward pass run in low rank? Measured end to end, through the nonlinearities.

Trains the baseline small GPT (as train.py) and at checkpoints:

  1. Rank of the error signal. For each Linear, G = dL/d(output), an N x dout
     matrix over tokens: stable rank and the rank holding 90% / 99% of its
     energy. Also before vs after GELU (does an elementwise nonlinearity destroy
     low rank?) and for the residual stream at each block's output.

  2. End-to-end low-rank backward (harness/lowrank.py): every Linear's backward
     uses a rank-r projection of G for both dX and dW, so errors compound
     through attention, GELU and LayerNorm. Modes: oracle (exact top-r SVD) and
     sketch (cheap randomized). The resulting gradient of *every* parameter is
     compared to the exact one, relative to minibatch noise eps at the same
     batch size, as noise inflation sqrt(1 + (err/eps)^2).

Batch sizes: micro-batch = --batch sequences; noise and errors are reported at
1x and --big x micro-batch, since how much error is tolerable depends on how
noisy the gradient already is.

    .venv/bin/python harness/probe_lowrank.py --out runs/003
"""
import argparse, json, math, time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

import lowrank
from train import GPT, ROOT, build_optimizers, get_batch, load_data, lr_mult

RANKS = [4, 8, 16, 32, 64]
MODES = ["oracle", "sketch"]


def group_of(name):
    if name.startswith("blocks."):
        last = name.split(".")[-2]
        return last if last in ("qkv", "proj", "fc", "out") else "norms"
    if name.startswith("head"):
        return "head"
    if name.startswith(("tok", "pos")):
        return "embed"
    return "norms"


def grads(model, x, y):
    model.zero_grad(set_to_none=True)
    F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
    g = {n: p.grad.detach().clone() for n, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    return g


def energy_ranks(M):
    ev = torch.linalg.eigvalsh(M.T @ M).flip(0).clamp(min=0)
    cum = ev.cumsum(0) / ev.sum()
    return {"stable": round((ev.sum() / ev[0]).item(), 2),
            "r90": int((cum < 0.9).sum().item()) + 1,
            "r99": int((cum < 0.99).sum().item()) + 1,
            "full": M.size(1)}


def rank_probe(model, x, y):
    store, handles = {}, []
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear):
            def fwd(mod, inp, out, name=name):
                out.register_hook(lambda g: store.__setitem__(name, g.detach().flatten(0, -2).float()))
            handles.append(m.register_forward_hook(fwd))
    for i, b in enumerate(model.blocks):
        def bfwd(mod, inp, out, i=i):
            out.register_hook(lambda g: store.__setitem__(f"resid.{i}", g.detach().flatten(0, -2).float()))
        handles.append(b.register_forward_hook(bfwd))
    model.zero_grad(set_to_none=True)
    F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
    for h in handles:
        h.remove()
    model.zero_grad(set_to_none=True)
    rep = {k: energy_ranks(v) for k, v in store.items()}
    for i, b in enumerate(model.blocks):  # gradient w.r.t. GELU output = G_out @ W_out
        rep[f"blocks.{i}.gelu_out"] = energy_ranks(store[f"blocks.{i}.out"] @ b.out.weight.detach())
    return rep


def rel(err, ref):
    return math.sqrt(err / ref) if ref > 0 else float("nan")


def probe(model, batches, big):
    """batches: K*big micro-batches. Returns noise, approximation inflation and rank report."""
    names = [n for n, _ in model.named_parameters()]
    K = len(batches) // big
    # streaming stats of exact gradients at 1x and big x batch
    s1 = {n: 0 for n in names}; q1 = defaultdict(float)
    sB = {n: 0 for n in names}; qB = defaultdict(float)
    ref1 = refB = None
    for k in range(K):
        gsum = None
        for j in range(big):
            g = grads(model, *batches[k * big + j])
            if k == 0 and j == 0:
                ref1 = g
            for n in names:
                s1[n] = s1[n] + g[n]; q1[n] += g[n].pow(2).sum().item()
            gsum = g if gsum is None else {n: gsum[n] + g[n] for n in names}
        gmean = {n: gsum[n] / big for n in names}
        if k == 0:
            refB = gmean
        for n in names:
            sB[n] = sB[n] + gmean[n]; qB[n] += gmean[n].pow(2).sum().item()

    def noise(s, q, cnt):
        # per group: var of a single draw, and squared norm of the mean
        var, mean2 = defaultdict(float), defaultdict(float)
        for n in names:
            m = s[n] / cnt
            m2 = m.pow(2).sum().item()
            var[group_of(n)] += (q[n] / cnt - m2) * cnt / (cnt - 1)
            mean2[group_of(n)] += m2
            var["all"] += (q[n] / cnt - m2) * cnt / (cnt - 1)
            mean2["all"] += m2
        return var, mean2

    var1, m1 = noise(s1, q1, K * big)
    varB, mB = noise(sB, qB, K)
    out = {"eps_1x": {g: round(rel(var1[g], m1[g]), 4) for g in var1},
           f"eps_{big}x": {g: round(rel(varB[g], mB[g]), 4) for g in varB}}

    for mode in MODES:
        for r in RANKS:
            lowrank.CONFIG.update(mode=mode, rank=r)
            gsum = None
            e1 = defaultdict(float)
            for j in range(big):
                g = grads(model, *batches[j])
                if j == 0:
                    for n in names:
                        d = (g[n] - ref1[n]).pow(2).sum().item()
                        e1[group_of(n)] += d; e1["all"] += d
                gsum = g if gsum is None else {n: gsum[n] + g[n] for n in names}
            eB = defaultdict(float)
            for n in names:
                d = (gsum[n] / big - refB[n]).pow(2).sum().item()
                eB[group_of(n)] += d; eB["all"] += d
            lowrank.CONFIG.update(mode=None)
            row = {}
            for g in var1:
                i1 = math.sqrt(1 + e1[g] / var1[g])
                iB = math.sqrt(1 + eB[g] / varB[g])
                row[g] = {"err_1x": round(rel(e1[g], m1[g]), 4), "infl_1x": round(i1, 3),
                          f"err_{big}x": round(rel(eB[g], mB[g]), 4), f"infl_{big}x": round(iB, 3)}
            out[f"{mode}@r{r}"] = row
    out["ranks"] = rank_probe(model, *batches[0])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(ROOT / "data/raw/tinyshakespeare.txt"))
    p.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw")
    p.add_argument("--schedule", choices=["cosine", "wsd", "constant"], default="cosine")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--muon-lr", type=float, default=0.02)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--decay-frac", type=float, default=0.2)
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--block", type=int, default=256)
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--qk-norm", action="store_true")
    p.add_argument("--probe-steps", default="0,250,1000,2000")
    p.add_argument("--groups", type=int, default=6, help="independent big batches for noise estimates")
    p.add_argument("--big", type=int, default=4, help="big batch = this many micro-batches")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "runs/003"))
    args = p.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    probe_gen = torch.Generator().manual_seed(999)
    train, val, vocab = load_data(args.data, device)
    batches = [get_batch(train, args.block, args.batch, probe_gen) for _ in range(args.groups * args.big)]
    model = lowrank.patch(GPT(vocab, args.block, args.d, args.layers, args.heads, args.qk_norm).to(device))
    opts = build_optimizers(model, args)
    base_lrs = [[g["lr"] for g in o.param_groups] for o in opts]
    probe_steps = {int(s) for s in args.probe_steps.split(",")}

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    log = open(out / f"lowrank-seed{args.seed}.jsonl", "w")
    log.write(json.dumps({"type": "config", **vars(args), "device": device}) + "\n")
    t0 = time.perf_counter()
    for step in range(args.max_steps + 1):
        if step in probe_steps:
            rec = {"type": "probe", "step": step, **probe(model, batches, args.big)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(f"probe step {step:5d}  {time.perf_counter() - t0:6.1f}s", flush=True)
        if step == args.max_steps:
            break
        m = lr_mult(step, args)
        for o, lrs in zip(opts, base_lrs):
            for g, lr in zip(o.param_groups, lrs):
                g["lr"] = lr * m
        x, y = get_batch(train, args.block, args.batch, gen)
        F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step(); o.zero_grad(set_to_none=True)
    log.close()


if __name__ == "__main__":
    main()
