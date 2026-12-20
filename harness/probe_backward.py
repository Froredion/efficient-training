"""Measure how much of the backward pass is waste, over the course of a baseline run.

Trains the same small GPT as train.py (AdamW + cosine by default) and, at a few
checkpoints, runs probes on fixed held-out *training* batches. For every Linear
layer the weight gradient is dW = G^T X, summed over tokens t, where g_t is the
gradient at the layer's output and x_t its input. Every probe asks whether that
sum could be computed more cheaply without adding noise beyond what SGD already
has.

Calibration: each probe batch's dW differs from the mean over K batches by the
*minibatch noise* eps_batch. An approximation whose error is well below
eps_batch is nearly free; one whose error is comparable doubles the noise.

Probes, per layer:
  1. Token concentration: s_t = ||g_t|| * ||x_t|| bounds token t's contribution
     to dW. How few tokens hold half / 90% of sum s_t?
  2. Token subsampling of dW at fraction f of tokens:
       uniform  - random f*N tokens, scaled by 1/f        (= a smaller batch)
       imp      - Poisson sampling with p_t proportional to s_t, scaled by 1/p_t
                  (unbiased; this is column-row sampling)
       topk     - the f*N largest s_t, unscaled            (biased)
     reported as error relative to ||dW_mean||, and as noise inflation
     sqrt(1 + (eps_sub / eps_batch)^2).
  3. Low rank: energy of dW in its top r singular values, stable rank, and the
     smallest r whose truncation error is under eps_batch.
  4. Wall-clock split of forward / backward on this device.

    .venv/bin/python harness/probe_backward.py --out runs/002
"""
import argparse, json, math, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from train import GPT, ROOT, build_optimizers, get_batch, load_data, lr_mult

FRACS = [0.5, 0.25, 0.125, 0.0625]
RANKS = [1, 4, 16, 64]


def linear_layers(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]


def capture(model, x, y):
    """One forward/backward; returns per-layer (X, G) with X: N x din, G: N x dout."""
    store, handles = {}, []
    for name, m in linear_layers(model):
        def fwd(mod, inp, out, name=name):
            store[name] = [inp[0].detach().flatten(0, -2).float(), None]
            out.register_hook(lambda g: store[name].__setitem__(1, g.detach().flatten(0, -2).float()))
        handles.append(m.register_forward_hook(fwd))
    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    loss.backward()
    for h in handles:
        h.remove()
    # sanity: G^T X must equal the autograd weight gradient
    name0, m0 = linear_layers(model)[0]
    X0, G0 = store[name0]
    err = ((G0.T @ X0 - m0.weight.grad).norm() / m0.weight.grad.norm()).item()
    assert err < 1e-3, f"hook gradient mismatch {err}"
    model.zero_grad(set_to_none=True)
    return store, loss.item()


def sub_errors(X, G, dW_ref, f, gen, reps):
    """Mean squared Frobenius error of each subsampled dW estimator vs dW_ref."""
    N = X.size(0)
    s = G.norm(dim=1) * X.norm(dim=1)
    k = max(1, int(f * N))
    out = {}
    # uniform
    errs = []
    for _ in range(reps):
        idx = torch.randperm(N, generator=gen)[:k].to(X.device)
        est = G[idx].T @ X[idx] / f
        errs.append((est - dW_ref).pow(2).sum().item())
    out["uniform"] = sum(errs) / reps
    # importance (Poisson), p_t = min(1, c * s_t) with sum p = k
    c = k / s.sum()
    for _ in range(30):  # fixed point so that clipping at 1 keeps the budget
        p = (c * s).clamp(max=1.0)
        c = c * k / p.sum()
    p = (c * s).clamp(max=1.0).clamp(min=1e-12)
    errs = []
    for _ in range(reps):
        keep = torch.rand(N, generator=gen).to(X.device) < p
        w = (1.0 / p[keep])[:, None]
        est = (G[keep] * w).T @ X[keep]
        errs.append((est - dW_ref).pow(2).sum().item())
    out["imp"] = sum(errs) / reps
    # top-k
    idx = s.topk(k).indices
    out["topk"] = (G[idx].T @ X[idx] - dW_ref).pow(2).sum().item()
    return out


def concentration(s):
    v = s.sort(descending=True).values
    cum = v.cumsum(0) / v.sum()
    n = len(v)
    return {"frac_tokens_50": round(((cum < 0.5).sum().item() + 1) / n, 4),
            "frac_tokens_90": round(((cum < 0.9).sum().item() + 1) / n, 4),
            "max_over_mean": round((v[0] / v.mean()).item(), 1)}


def probe(model, batches, gen, reps):
    caps = [capture(model, x, y) for x, y in batches]
    losses = [l for _, l in caps]
    stores = [s for s, _ in caps]
    K = len(stores)
    report = {}
    for name, _ in linear_layers(model):
        dWs = [st[name][1].T @ st[name][0] for st in stores]
        dW_mean = sum(dWs) / K
        ref2 = dW_mean.pow(2).sum().item()
        batch_var = sum((d - dW_mean).pow(2).sum().item() for d in dWs) / (K - 1)
        eps_batch = math.sqrt(batch_var / ref2)
        r = {"eps_batch": round(eps_batch, 4)}
        X, G = stores[0][name]
        r.update(concentration(G.norm(dim=1) * X.norm(dim=1)))
        # subsampling, measured against batch 0's own full dW
        for f in FRACS:
            e = sub_errors(X, G, dWs[0], f, gen, reps)
            for meth, mse in e.items():
                eps = math.sqrt(mse / ref2)
                r[f"{meth}@{f}"] = {"err": round(eps, 4),
                                    "inflation": round(math.sqrt(1 + (eps / eps_batch) ** 2), 3)}
        # low rank of the single-batch gradient
        S = torch.linalg.svdvals(dWs[0].cpu())
        e2 = S.pow(2)
        tot = e2.sum()
        r["stable_rank"] = round((tot / e2[0]).item(), 2)
        for rk in RANKS:
            if rk < len(S):
                r[f"energy@r{rk}"] = round((e2[:rk].sum() / tot).item(), 4)
        tail = (tot - e2.cumsum(0)).clamp(min=0) / ref2  # truncation error^2 relative to ||dW_mean||^2
        r["rank_under_noise"] = int((tail.sqrt() > eps_batch).sum().item()) + 1
        r["full_rank"] = len(S)
        report[name] = r
    return {"loss": round(sum(losses) / K, 4), "layers": report}


def time_split(model, train, args, gen, device, n=20):
    sync = (lambda: torch.mps.synchronize()) if device == "mps" else (
        (lambda: torch.cuda.synchronize()) if device == "cuda" else (lambda: None))
    fw = bw = 0.0
    for i in range(n + 3):
        x, y = get_batch(train, args.block, args.batch, gen)
        sync(); t0 = time.perf_counter()
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        sync(); t1 = time.perf_counter()
        loss.backward()
        sync(); t2 = time.perf_counter()
        model.zero_grad(set_to_none=True)
        if i >= 3:
            fw += t1 - t0; bw += t2 - t1
    return {"forward_ms": round(1000 * fw / n, 2), "backward_ms": round(1000 * bw / n, 2),
            "backward_share": round(bw / (fw + bw), 3)}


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
    p.add_argument("--probe-steps", default="0,100,250,500,1000,2000")
    p.add_argument("--probe-batches", type=int, default=4)
    p.add_argument("--reps", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "runs/002"))
    args = p.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    probe_gen = torch.Generator().manual_seed(999)
    train, val, vocab = load_data(args.data, device)
    probe_batches = [get_batch(train, args.block, args.batch, probe_gen) for _ in range(args.probe_batches)]
    model = GPT(vocab, args.block, args.d, args.layers, args.heads, args.qk_norm).to(device)
    opts = build_optimizers(model, args)
    base_lrs = [[g["lr"] for g in o.param_groups] for o in opts]
    probe_steps = {int(s) for s in args.probe_steps.split(",")}

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    log = open(out / f"probe-seed{args.seed}.jsonl", "w")
    log.write(json.dumps({"type": "config", **vars(args), "device": device}) + "\n")
    log.write(json.dumps({"type": "timing", **time_split(model, train, args, torch.Generator().manual_seed(7), device)}) + "\n")

    t0 = time.perf_counter()
    for step in range(args.max_steps + 1):
        if step in probe_steps:
            rec = {"type": "probe", "step": step, **probe(model, probe_batches, probe_gen, args.reps)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(f"probe step {step:5d}  loss {rec['loss']:.3f}  {time.perf_counter() - t0:6.1f}s", flush=True)
        if step == args.max_steps:
            break
        m = lr_mult(step, args)
        for o, lrs in zip(opts, base_lrs):
            for g, lr in zip(o.param_groups, lrs):
                g["lr"] = lr * m
        x, y = get_batch(train, args.block, args.batch, gen)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step(); o.zero_grad(set_to_none=True)
    log.close()


if __name__ == "__main__":
    main()
