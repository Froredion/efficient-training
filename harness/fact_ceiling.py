"""Experiment 013: what share of the pretraining loss drop is fact-like, rare content?

Pins down f, the fact-like share of reducible loss, which sets the ceiling of any
"learn more per exposure" method (notes/frontier/fact-learning-ceiling.md, section 6).

Each model trains for one pass over a fixed sequential token stream (no sampling with
replacement), so the exposure count of every held-out 4-gram is exact: it is the count
in the stream prefix the model consumed. The 25% and 50% checkpoints are decay branches
off the shared constant-LR phase (WSD), so each is identical to a standalone shorter run.

    .venv/bin/python harness/fact_ceiling.py train --name s --d 192 --layers 6
    .venv/bin/python harness/fact_ceiling.py score          # per-token held-out loss, every checkpoint
    .venv/bin/python harness/fact_ceiling.py count          # exposure counts and labels
    .venv/bin/python harness/fact_ceiling.py analyze
"""
import argparse, copy, json, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train2  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = Path("/Volumes/KINGSTON/caches/finewebedu-bpe8k")
OUT = ROOT / "runs/013"
CKPT = Path("/Volumes/KINGSTON/scratch/efficient-training/013")
VOCAB, SEQ, BATCH = 8192, 512, 8
HELDOUT = 7813 * SEQ           # ~4M held-out tokens scored
FRACS = (0.25, 0.5, 1.0)     # checkpoints, as fractions of each model's token budget
train2.VOCAB = VOCAB


def stream(split):
    parts = [train2.load_shard(p) for p in sorted(DATA.glob(f"*_{split}_*.bin"))]
    return np.concatenate([np.asarray(p) for p in parts])


def nonembed(d, layers):
    return 12 * layers * d * d


def device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- train
def train(a):
    dev = device()
    torch.manual_seed(a.seed)
    toks = stream("train")
    pos = SEQ * BATCH
    steps = int(a.tpp * nonembed(a.d, a.layers)) // pos
    assert steps * pos + 1 <= len(toks), f"needs {steps * pos / 1e6:.0f}M tokens, have {len(toks) / 1e6:.0f}M"
    lr = a.lr if a.lr else 1.5e-3 * 384 / a.d   # 009's best AdamW LR at d=384, scaled ~1/d
    args = SimpleNamespace(muon=False, lr=lr, embed_lr=a.embed_lr, wd=0.1, warmup=100,
                           merge=None, decay_frac=0.2, steps=steps)
    heads = max(1, a.d // 64)
    model = train2.GPT(a.d, a.layers, heads).to(dev)
    opts = train2.build_optimizers(model, args)
    autocast = torch.autocast(dev, dtype=torch.bfloat16)
    OUT.mkdir(parents=True, exist_ok=True); CKPT.mkdir(parents=True, exist_ok=True)
    log = open(OUT / f"{a.name}.jsonl", "w")
    log.write(json.dumps({"type": "config", **vars(a), "lr": lr, "steps": steps, "seq": SEQ, "batch": BATCH,
                          "nonembed": nonembed(a.d, a.layers), "device": dev}) + "\n")
    val = stream("val")[HELDOUT:HELDOUT + 20 * pos + 1]  # quick val, disjoint from the scored held-out
    vx = torch.from_numpy(val[:-1].astype(np.int64)).view(-1, SEQ).to(dev)
    vy = torch.from_numpy(val[1:].astype(np.int64)).view(-1, SEQ).to(dev)

    def batch(step):
        w = torch.from_numpy(toks[step * pos: (step + 1) * pos + 1].astype(np.int64)).to(dev)
        return w[:-1].view(BATCH, SEQ), w[1:].view(BATCH, SEQ)

    @torch.no_grad()
    def evaluate(m):
        m.eval(); ls = []
        for i in range(0, len(vx), BATCH):
            with autocast:
                ls.append(F.cross_entropy(m(vx[i:i + BATCH]).float().flatten(0, 1), vy[i:i + BATCH].flatten()).item())
        m.train(); return sum(ls) / len(ls)

    def run(m, os_, s0, s1, schedule):
        for step in range(s0, s1):
            mult = schedule(step)
            for o in os_:
                for g in o.param_groups:
                    g.setdefault("base_lr", g["lr"]); g["lr"] = g["base_lr"] * mult
            x, y = batch(step)
            with autocast:
                loss = F.cross_entropy(m(x).float().flatten(0, 1), y.flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            for o in os_:
                o.step(); o.zero_grad(set_to_none=True)
            if step % 2000 == 0:
                print(f"{a.name} step {step}/{steps} loss {loss.item():.3f}", flush=True)

    def finish(m, frac, nsteps):
        vl = evaluate(m)
        torch.save(m.state_dict(), CKPT / f"{a.name}@{frac}.pt")
        rec = {"type": "ckpt", "frac": frac, "steps": nsteps, "tokens": nsteps * pos,
               "flops": m.flops_per_position(SEQ) * nsteps * pos, "val_loss": round(vl, 4),
               "seconds": round(time.perf_counter() - t0, 1)}
        log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)

    t0 = time.perf_counter()
    main_lr = lambda s: train2.lr_mult(s, args)
    done = 0
    for frac in FRACS[:-1]:  # decay branches, each a standalone WSD run of frac*steps
        n = int(frac * steps)
        fork = int(n * (1 - args.decay_frac))
        run(model, opts, done, fork, main_lr); done = fork
        bm = copy.deepcopy(model)
        bo = train2.build_optimizers(bm, args)
        for o_new, o_old in zip(bo, opts):
            o_new.load_state_dict(o_old.state_dict())
        decay = lambda s, fork=fork, n=n: min(1.0, (s + 1) / args.warmup) * max(0.0, 1 - (s - fork) / max(1, n - fork))
        run(bm, bo, fork, n, decay)
        finish(bm, frac, n); del bm, bo
    run(model, opts, done, steps, main_lr)
    finish(model, 1.0, steps)


# ---------------------------------------------------------------- score
@torch.no_grad()
def score(a):
    dev = device()
    ho = stream("val")[:HELDOUT + 1]
    x = torch.from_numpy(ho[:-1].astype(np.int64)).view(-1, SEQ)
    y = torch.from_numpy(ho[1:].astype(np.int64)).view(-1, SEQ)
    for cfg in sorted(OUT.glob("*.jsonl")):
        c = json.loads(open(cfg).readline())
        for frac in FRACS:
            ck, dst = CKPT / f"{c['name']}@{frac}.pt", OUT / f"loss-{c['name']}@{frac}.npy"
            if not ck.exists() or dst.exists():
                continue
            m = train2.GPT(c["d"], c["layers"], max(1, c["d"] // 64)).to(dev)
            m.load_state_dict(torch.load(ck, map_location=dev)); m.eval()
            out = []
            for i in range(0, len(x), 32):
                with torch.autocast(dev, dtype=torch.bfloat16):
                    lg = m(x[i:i + 32].to(dev)).float()
                out.append(F.cross_entropy(lg.flatten(0, 1), y[i:i + 32].flatten().to(dev), reduction="none").cpu())
            np.save(dst, torch.cat(out).numpy().astype(np.float32))
            print("scored", dst.name, float(torch.cat(out).mean()), flush=True)


# ---------------------------------------------------------------- count / labels
def key4(t, i):
    """Exact 52-bit key of the 4-gram ending at index i (13 bits per token; vocab 8192)."""
    t = t.astype(np.int64)
    return (t[i - 3] << 39) | (t[i - 2] << 26) | (t[i - 1] << 13) | t[i]


def count(a):
    val = stream("val")
    tgt = np.arange(1, HELDOUT + 1)                      # held-out target indices in the val stream
    hk = np.where(tgt >= 3, key4(val, np.maximum(tgt, 3)), -1)
    uk = np.unique(hk[hk >= 0])
    toks = stream("train")
    # snapshot points: tokens consumed by every checkpoint of every model
    snaps = set()
    for cfg in OUT.glob("*.jsonl"):
        for line in open(cfg):
            r = json.loads(line)
            if r["type"] == "config" and "tpp" in r:
                st = int(r["tpp"] * r["nonembed"]) // (SEQ * BATCH)
                snaps |= {int(f * st) * SEQ * BATCH + 1 for f in FRACS}
    snaps = sorted(snaps)
    counts, uni = np.zeros(len(uk), np.int64), np.zeros(VOCAB, np.int64)
    res, start, chunk = {}, 3, 20_000_000
    for s in snaps:
        while start < s:
            end = min(start + chunk, s)
            k = key4(toks, np.arange(start, end))
            j = np.searchsorted(uk, k); j[j >= len(uk)] = 0
            hit = uk[j] == k
            counts += np.bincount(j[hit], minlength=len(uk))
            uni += np.bincount(toks[start:end], minlength=VOCAB)
            start = end
        per = np.where(hk >= 0, counts[np.searchsorted(uk, np.maximum(hk, 0))], 0)
        res[f"c4@{s}"] = per
        res[f"uni@{s}"] = uni[val[tgt]]
        print("snapshot", s, "median 4-gram count", int(np.median(per)), flush=True)
    # in-context copyable: bigram (x_t, y_t) seen earlier in the same window
    copy_ = np.zeros(HELDOUT, bool)
    for w in range(HELDOUT // SEQ):
        seen, xs = set(), val[w * SEQ: (w + 1) * SEQ + 1].tolist()
        for t in range(SEQ):
            bg = (xs[t], xs[t + 1])
            copy_[w * SEQ + t] = bg in seen
            seen.add(bg)
    # fact-like spans: capitalized word not at sentence start (incl. its continuation pieces), or digits
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    s = [tok.id_to_token(i) or "" for i in range(VOCAB)]
    cap = np.array([len(t) > 1 and t[0] == "Ġ" and t[1].isupper() for t in s])
    cont = np.array([len(t) > 0 and t[0] != "Ġ" and t.isalpha() for t in s])
    dig = np.array([any(ch.isdigit() for ch in t) for t in s])
    endp = np.array([i == 0 or t.rstrip().endswith((".", "!", "?", ":", "Ċ")) or "Ċ" in t for i, t in enumerate(s)])
    v = val[: HELDOUT + 1]
    fact = np.zeros(HELDOUT, bool)
    span = False
    for t in range(1, HELDOUT + 1):
        cur, prev = v[t], v[t - 1]
        if cap[cur] and not endp[prev]:
            span = True
        elif not (span and cont[cur]):
            span = False
        fact[t - 1] = span or dig[cur]
    np.savez_compressed(OUT / "labels.npz", copy=copy_, fact=fact, target=v[1:], **res)
    print("copyable", copy_.mean(), "fact-like", fact.mean())


# ---------------------------------------------------------------- analyze
def analyze(a):
    L = np.load(OUT / "labels.npz")
    runs = {}
    for cfg in sorted(OUT.glob("*.jsonl")):
        lines = [json.loads(l) for l in open(cfg)]
        c = lines[0]
        st = int(c["tpp"] * c["nonembed"]) // (SEQ * BATCH)
        for r in lines[1:]:
            f = OUT / f"loss-{c['name']}@{r['frac']}.npy"
            if f.exists():
                runs[(c["nonembed"], r["frac"])] = dict(name=c["name"], flops=r["flops"], tokens=r["tokens"],
                                                         loss=np.load(f), snap=int(r["frac"] * st) * SEQ * BATCH + 1)
    keys = sorted(runs)
    out = []
    p = lambda *s: (print(*s), out.append(" ".join(map(str, s))))
    cats = lambda r: {
        "rare (c4<100), not copyable": (L[f"c4@{r['snap']}"] < 100) & ~L["copy"],
        "fact-like & rare & not copyable": L["fact"] & (L[f"c4@{r['snap']}"] < 100) & ~L["copy"],
        "fact-like (any count)": L["fact"],
        "copyable": L["copy"],
        "frequent (c4>=1000)": L[f"c4@{r['snap']}"] >= 1000,
    }
    p("== runs ==")
    for k in keys:
        r = runs[k]
        p(f"{r['name']}@{k[1]}: nonembed {k[0] / 1e6:.2f}M tokens {r['tokens'] / 1e6:.0f}M flops {r['flops']:.3e} loss {r['loss'].mean():.4f}")
    p("\n== token shares (labels at each model's final exposure counts) ==")
    r = runs[keys[-1]]
    for n, m in cats(r).items():
        p(f"  {n:34s} {m.mean():.3f} of tokens, {r['loss'][m].sum() / r['loss'].sum():.3f} of loss ({r['name']} final)")
    p("\n== share of the loss DROP by category (f-hat) ==")
    pairs = [((n, 0.5), (n, 1.0)) for n in sorted({k[0] for k in keys})]
    sizes = sorted({k[0] for k in keys})
    pairs += [((sizes[i], 1.0), (sizes[i + 1], 1.0)) for i in range(len(sizes) - 1)]
    for lo, hi in pairs:
        if lo not in runs or hi not in runs:
            continue
        a_, b_ = runs[lo], runs[hi]
        d = a_["loss"] - b_["loss"]
        tag = f"{a_['name']}@{lo[1]} -> {b_['name']}@{hi[1]} (compute x{b_['flops'] / a_['flops']:.2f}, drop {d.mean():.4f})"
        p(tag)
        for n, m in cats(b_).items():
            p(f"    {n:34s} {d[m].sum() / d.sum():+.3f}")
    p("\n== exposure curve: mean loss by 4-gram training count (log2 buckets), final checkpoints ==")
    edges = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096, 16384, 1 << 62]
    p("  count      " + "  ".join(f"{runs[(s, 1.0)]['name']:>8s}" for s in sizes if (s, 1.0) in runs) + "   tokens")
    for lo, hi in zip(edges[:-1], edges[1:]):
        row = []
        for s in sizes:
            if (s, 1.0) not in runs:
                continue
            r = runs[(s, 1.0)]
            m = (L[f"c4@{r['snap']}"] >= lo) & (L[f"c4@{r['snap']}"] < hi) & ~L["copy"]
            row.append(f"{r['loss'][m].mean():8.3f}" if m.any() else "       -")
        p(f"  [{lo:>5d},{hi if hi < 1 << 60 else 'inf':>5}) " + "  ".join(row) + f"   {m.mean():.3f}")
    (OUT / "RESULTS.txt").write_text("\n".join(out) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--name", required=True); t.add_argument("--d", type=int, required=True)
    t.add_argument("--layers", type=int, default=6); t.add_argument("--tpp", type=float, default=20.0)
    t.add_argument("--lr", type=float, default=None); t.add_argument("--embed-lr", type=float, default=1e-2)
    t.add_argument("--seed", type=int, default=0)
    for c in ("score", "count", "analyze"):
        sub.add_parser(c)
    a = ap.parse_args()
    {"train": train, "score": score, "count": count, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
