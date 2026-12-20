"""Small-GPT training harness for efficiency experiments.

The question every run answers: how much compute (steps, tokens, wall-clock,
FLOPs) did it take to reach a target validation loss? Each lever under test is a
flag, so an experiment is a set of runs that differ in one flag.

    .venv/bin/python harness/train.py --name baseline
    .venv/bin/python harness/train.py --name muon --optimizer muon
"""
import argparse, json, math, os, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- data
def load_data(path, device):
    text = Path(path).read_text()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    return data[:n].to(device), data[n:].to(device), len(chars)


def get_batch(data, block, batch, gen):
    ix = torch.randint(len(data) - block - 1, (batch,), generator=gen, device="cpu").to(data.device)
    offs = torch.arange(block, device=data.device)
    x = data[ix[:, None] + offs]
    y = data[ix[:, None] + offs + 1]
    return x, y


# ---------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, d, heads, qk_norm):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d, bias=False), nn.LayerNorm(d, bias=False)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.out = nn.Linear(4 * d, d, bias=False)
        self.qk_norm = qk_norm

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q, k, v = (t.view(B, T, self.heads, C // self.heads).transpose(1, 2) for t in (q, k, v))
        if self.qk_norm:
            q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, C))
        h = self.ln2(x)
        return x + self.out(F.gelu(self.fc(h)))


class GPT(nn.Module):
    def __init__(self, vocab, block, d, layers, heads, qk_norm):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(block, d)
        self.blocks = nn.ModuleList(Block(d, heads, qk_norm) for _ in range(layers))
        self.ln = nn.LayerNorm(d, bias=False)
        self.head = nn.Linear(d, vocab, bias=False)
        for p in self.parameters():
            if p.dim() == 2:
                nn.init.normal_(p, std=0.02)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.size(1), device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x))


# ---------------------------------------------------------------- optimizers
def newton_schulz(G, steps=5):
    """Approximately orthogonalise G (the core of Muon)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + 1e-7)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if transposed else X


class Muon(torch.optim.Optimizer):
    """Momentum + orthogonalised update, for 2-D hidden weight matrices only."""

    def __init__(self, params, lr=0.02, momentum=0.95):
        super().__init__(params, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                buf = self.state[p].setdefault("buf", torch.zeros_like(p))
                buf.mul_(g["momentum"]).add_(p.grad)
                upd = p.grad.add(buf, alpha=g["momentum"])  # nesterov
                upd = newton_schulz(upd)
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                p.add_(upd, alpha=-g["lr"] * scale)


def build_optimizers(model, args):
    if args.optimizer == "adamw":
        decay = [p for p in model.parameters() if p.dim() >= 2]
        no_decay = [p for p in model.parameters() if p.dim() < 2]
        return [torch.optim.AdamW(
            [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
            lr=args.lr, betas=(0.9, 0.95))]
    # muon: hidden matrices get Muon, embeddings/head/norms get AdamW
    hidden = [p for n, p in model.named_parameters() if p.dim() == 2 and n.startswith("blocks.")]
    other = [p for n, p in model.named_parameters() if not (p.dim() == 2 and n.startswith("blocks."))]
    return [Muon(hidden, lr=args.muon_lr), torch.optim.AdamW(other, lr=args.lr, betas=(0.9, 0.95))]


def lr_mult(step, args):
    if step < args.warmup:
        return (step + 1) / args.warmup
    if args.schedule == "constant":
        return 1.0
    if args.schedule == "cosine":
        t = (step - args.warmup) / max(1, args.max_steps - args.warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))
    # wsd: warmup-stable-decay, linear decay over the final `decay_frac` of steps
    decay_start = int(args.max_steps * (1 - args.decay_frac))
    if step < decay_start:
        return 1.0
    return max(0.0, 1 - (step - decay_start) / max(1, args.max_steps - decay_start))


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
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
    p.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--target-loss", type=float, default=1.60)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-iters", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "runs"))
    args = p.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    eval_gen = torch.Generator().manual_seed(1234)  # same eval batches for every run
    train, val, vocab = load_data(args.data, device)
    model = GPT(vocab, args.block, args.d, args.layers, args.heads, args.qk_norm).to(device)
    opts = build_optimizers(model, args)
    base_lrs = [[g["lr"] for g in o.param_groups] for o in opts]
    autocast = torch.autocast(device, dtype=torch.bfloat16, enabled=args.precision == "bf16")

    n_params = sum(p.numel() for p in model.parameters())
    flops_per_token = 6 * n_params + 12 * args.layers * args.d * args.block  # Kaplan-style estimate
    tokens_per_step = args.batch * args.block

    @torch.no_grad()
    def evaluate():
        model.eval()
        eval_gen.manual_seed(1234)
        losses = []
        for _ in range(args.eval_iters):
            x, y = get_batch(val, args.block, args.batch, eval_gen)
            with autocast:
                losses.append(F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item())
        model.train()
        return sum(losses) / len(losses)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    log_path = out / f"{args.name}.jsonl"
    log = open(log_path, "w")
    log.write(json.dumps({"type": "config", **vars(args), "device": device, "params": n_params}) + "\n")

    reached, t0, train_time = None, time.perf_counter(), 0.0
    for step in range(args.max_steps + 1):
        if step % args.eval_every == 0 or step == args.max_steps:
            if device == "mps": torch.mps.synchronize()
            train_time += time.perf_counter() - t0
            vl = evaluate()
            rec = {"type": "eval", "step": step, "val_loss": round(vl, 4),
                   "tokens": step * tokens_per_step, "seconds": round(train_time, 2),
                   "flops": step * tokens_per_step * flops_per_token}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(f"step {step:5d}  val {vl:.4f}  {train_time:6.1f}s", flush=True)
            if reached is None and vl <= args.target_loss:
                reached = rec
            t0 = time.perf_counter()
        if step == args.max_steps:
            break
        m = lr_mult(step, args)
        for o, lrs in zip(opts, base_lrs):
            for g, lr in zip(o.param_groups, lrs):
                g["lr"] = lr * m
        x, y = get_batch(train, args.block, args.batch, gen)
        with autocast:
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step(); o.zero_grad(set_to_none=True)

    summary = {"type": "summary", "name": args.name, "params": n_params,
               "target_loss": args.target_loss, "reached": reached,
               "final_val_loss": rec["val_loss"], "total_seconds": rec["seconds"]}
    log.write(json.dumps(summary) + "\n"); log.close()
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
