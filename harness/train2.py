"""Compounding-study harness: a modern small GPT on FineWeb-Edu with six efficiency levers as flags.

Every run logs validation loss against cumulative training FLOPs, counted per
phase (a lever may change FLOPs per step), so speedups are compute ratios at
equal loss.

Levers (each off by default):
  --muon               Muon on hidden 2-D matrices, AdamW elsewhere
  --grow F             train a half-depth model for the first F of steps, then stack it to full depth
  --tst S,R            token superposition: first R of steps feed S-token groups (mean of embeddings)
                       and predict the next group (uniform multi-hot CE)
  --seqwarm F          sequence length doubles in stages from 64 to --seq over the first F of steps,
                       positions per step held constant
  --ngram              hashed bigram embedding table added to every layer's input
  --merge BETA         no LR decay; evaluate an EMA of the weights instead (baseline decays to 0)
 --oe M,N,K           over-encoding (Huang et al. 2025, arXiv 2501.16975): the input embedding becomes the mean of
                       the token embedding and K*(N-1) hashed 2..N-gram embeddings (each table ~M rows x d/(K(N-1)),
                       projected to d). Lookups cost no FLOPs; the projections are counted.
  --topk FRAC          keep only the top FRAC of each token's MLP activations (after ReLU^2), zero the rest;
                       --topk-anneal F ramps the kept fraction from 1 down to FRAC over the first F of steps;
                       --topk-ste passes gradients through the zeroed units (Q-Sparse's straight-through estimator)

Stacking levers (016+; each off by default):
  --muon-wd W          decoupled weight decay on Muon's matrices (p *= 1 - lr*W); --cwd makes it cautious
                       (decay only coordinates where the update and the weight have the same sign)
  --muon-mom-warmup N  Muon momentum ramps 0.85 -> 0.95 over the first N steps
  --qk-gain            learnable per-head scale on the normalized queries (init 1)
  --softcap C          output logits -> C * tanh(logits / C)
  --ngram-rows M       hashed bigram table gets M x vocab rows (default 1)
  --moe X,G            fine-grained MoE FFN (035): X x the dense FFN params in X*G experts of width 4d/G, top-G
                       token-choice routing with aux-loss-free balancing (--moe-balance); active FLOPs match dense
  --oe-bc row          oe tables bias-correct from each row's touch count, not the global step (041); without it
                       a row first touched late takes a ~4.5x-lr rowrms step. --oe-beta2 B, --oe-lr LR set the table
                       optimizer's beta2 (0.95) and LR (default --embed-lr)
  --oe-in-tst          train the oe tables during token superposition: each group's rows are mean-pooled before
                       the projections (same FLOPs per position); --oe-mix-ramp F ramps their share 0 -> K/(1+K)
                       over the first F of the tst phase

    .venv/bin/python harness/train2.py --name base
"""
import argparse, copy, json, math, os, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("FINEWEB_DIR", ROOT / "data/finewebedu10B-gpt2"))
VOCAB = 50304  # GPT-2 vocab padded to a multiple of 64


# ---------------------------------------------------------------- data
def load_shard(path):
    header = np.fromfile(path, dtype=np.int32, count=256)
    assert header[0] == 20240520, f"bad shard {path}"
    return np.memmap(path, dtype=np.uint16, mode="r", offset=1024, shape=(int(header[2]),))


class Loader:
    def __init__(self, split, seed):
        self.shards = [load_shard(p) for p in sorted(DATA.glob(f"*_{split}_*.bin"))]
        assert self.shards, f"no {split} shards in {DATA}"
        self.rng = np.random.default_rng(seed)

    def batch(self, B, T, device):
        """B random windows of T+1 tokens -> (x, y) of shape (B, T)."""
        shard = self.shards[self.rng.integers(len(self.shards))]
        ix = self.rng.integers(0, len(shard) - T - 1, size=B)
        w = torch.from_numpy(np.stack([shard[i:i + T + 1].astype(np.int64) for i in ix])).to(device)
        return w[:, :-1], w[:, 1:]


# ---------------------------------------------------------------- model
def topk_act(h, frac, ste=False):
    """Keep each row's top round(frac*width) entries of h, zero the rest. h >= 0 (post-ReLU^2), so ties at 0
    keep zeros, which changes nothing. ste: the backward pass treats the mask as identity."""
    k = max(1, round(frac * h.size(-1)))
    if k >= h.size(-1):
        return h
    hd = h.detach()
    drop = hd < hd.topk(k, dim=-1).values[..., -1:]
    if ste:
        return h - (h * drop).detach()
    return h.masked_fill(drop, 0.0)


def rope(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class MoEFFN(nn.Module):
    """Fine-grained token-choice MoE FFN at matched active compute (Krajewski-style granularity).

    expand X = routed FFN params / dense FFN params; granularity G = routed experts active per token.
    E = X*G experts of hidden width 4d/G, top-G, so the active hidden width stays 4d.
    Selection: top-G of router logits plus a DeepSeek-V3 aux-loss-free balancing bias (selection only).
    Gates (true gradients throughout): G>=2, DeepSeek-V3 style, sigmoid scores renormalised over the chosen
    experts, times G, so they sum to G (mean 1, the dense FFN's output scale). G=1, Switch style, E * softmax
    prob of the chosen expert (about 1 at init): renormalising a single sigmoid makes the gate identically 1
    and the router dead, the bug in the first pilot (branch moe-expert-sweep). A detached-sum normalisation
    was tried and diverged at ~2.4k steps: its biased gradient grows the router logits without bound (log 035).
    The balancing bias is re-centred after each update, so only its spread moves.
    Experts are 3-D weights (E, w, d) so Muon orthogonalises each expert separately; the router stays on AdamW.
    Computed dense-then-masked: exact, but wall-clock pays for all E experts (the FLOP count does not)."""

    def __init__(self, d, expand, gran, balance_rate=1e-3):
        super().__init__()
        self.d, self.G, self.E = d, gran, expand * gran
        self.w = 4 * d // gran
        assert self.w * gran == 4 * d, "granularity must divide 4d"
        self.fc = nn.Parameter(torch.randn(self.E, self.w, d) * d ** -0.5)
        self.out = nn.Parameter(torch.zeros(self.E, d, self.w))
        self.gate = nn.Linear(d, self.E, bias=False)
        nn.init.normal_(self.gate.weight, std=0.02)
        self.register_buffer("bias", torch.zeros(self.E))
        self.register_buffer("load", torch.zeros(self.E))  # tokens per expert since the last reset
        self.balance_rate = balance_rate

    def route(self, x):
        """x: (N, d) -> idx (N, G) distinct experts, gates (N, G) summing to G."""
        logits = self.gate(x).float()
        _, idx = (logits.detach() + self.bias).topk(self.G, -1)
        if self.G == 1:
            g = logits.softmax(-1).gather(1, idx) * self.E
        else:
            s = torch.sigmoid(logits.gather(1, idx))
            g = s / s.sum(-1, keepdim=True) * self.G
        if self.training:
            with torch.no_grad():
                load = torch.zeros(self.E, device=x.device).scatter_add_(
                    0, idx.flatten(), torch.ones(idx.numel(), device=x.device))
                self.load += load
                self.bias += self.balance_rate * torch.sign(load.mean() - load)
                self.bias -= self.bias.mean()
        return idx, g.to(x.dtype)

    def forward(self, x):
        B, T, C = x.shape
        x = x.reshape(-1, C)
        idx, g = self.route(x)
        mask = torch.zeros(x.size(0), self.E, device=x.device, dtype=g.dtype).scatter(1, idx, g)
        h = F.relu(x @ self.fc.to(x.dtype).flatten(0, 1).T).square().view(-1, self.E, self.w) * mask[:, :, None]
        y = h.flatten(1) @ self.out.to(x.dtype).permute(1, 0, 2).flatten(1).T
        return y.view(B, T, C)

    def load_stats(self):
        """(max/mean load, share of experts under 10% of the mean) since the last call; resets the count."""
        m = self.load.mean().item()
        r = (self.load.max().item() / m, (self.load < 0.1 * m).float().mean().item()) if m > 0 else (None, None)
        self.load.zero_()
        return r


class Block(nn.Module):
    def __init__(self, d, heads, moe=None):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.moe = MoEFFN(d, *moe) if moe else None
        if self.moe is None:
            self.fc = nn.Linear(d, 4 * d, bias=False)
            self.out = nn.Linear(4 * d, d, bias=False)
            nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.proj.weight)
        self.topk, self.topk_ste, self.active = 1.0, False, None  # active: nonzero MLP share at last eval
        self.qk_gain = None
        self.vlam = None   # value residual: v <- lam*v + (1-lam)*v1 (layers after the first)
        self.pko = False   # partial RoPE (first half of head dims) + keys shifted +1 on the static half

    def enable_inject(self, d):
        """Engram-style memory injection: x += sigmoid(<norm(x), norm(K m)>/sqrt(d)) * V m, m = n-gram memory.
        V is zero-initialised, so the block is unchanged at init. K, V live in the block (trained by Muon)."""
        self.inj_k = nn.Linear(d, d, bias=False)
        self.inj_v = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.inj_k.weight, std=d ** -0.5)
        nn.init.zeros_(self.inj_v.weight)

    def enable_value_res(self):
        self.vlam = nn.Parameter(torch.tensor(0.5))

    def enable_qk_gain(self):
        self.qk_gain = nn.Parameter(torch.ones(self.heads, 1, 1))

    def forward(self, x, cos, sin, v1=None, ve=None, mem=None):
        B, T, C = x.shape
        if mem is not None and hasattr(self, "inj_k"):
            g = (F.rms_norm(x, (C,)) * F.rms_norm(self.inj_k(mem), (C,))).sum(-1, keepdim=True) / C ** 0.5
            x = x + torch.sigmoid(g) * self.inj_v(mem)
        q, k, v = self.qkv(F.rms_norm(x, (C,))).split(C, dim=2)
        q, k, v = (t.view(B, T, self.heads, C // self.heads).transpose(1, 2) for t in (q, k, v))
        if ve is not None:  # value embedding: token-indexed table added to V
            v = v + ve.view(B, T, self.heads, C // self.heads).transpose(1, 2)
        if self.vlam is not None and v1 is not None:
            lam = self.vlam.to(v.dtype)
            v = lam * v + (1 - lam) * v1
        v_out = v
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        if self.qk_gain is not None:
            q = q * self.qk_gain.to(q.dtype)
        if self.pko:
            r = q.size(-1) // 2
            q = torch.cat((rope(q[..., :r], cos, sin), q[..., r:]), -1)
            ks = F.pad(k[..., r:], (0, 0, 1, 0))[:, :, :-1]  # key at t carries static dims of t-1
            k = torch.cat((rope(k[..., :r], cos, sin), ks), -1)
        else:
            q, k = rope(q, cos, sin), rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, C))
        if self.moe is not None:
            return x + self.moe(F.rms_norm(x, (C,))), v_out
        h = F.relu(self.fc(F.rms_norm(x, (C,)))).square()
        h = topk_act(h, self.topk, self.topk_ste)
        if not self.training:
            self.active = (h > 0).float().mean().item()
        return x + self.out(h), v_out


class OverEncoder(nn.Module):
    """Hierarchical hashed n-gram input embeddings, as Algorithm 1 of arXiv 2501.16975.

    The tables are buffers trained with lazy Adam: each step gathers only the rows the batch uses into
    leaf tensors (`leaves`), and `step` updates just those rows (Adam moments of untouched rows are left
    alone, as in TF LazyAdam). Dense gradients over millions of rows made a step ~8x slower."""

    def __init__(self, d, m, n, k, opt="adam", bc="global"):
        """opt: "adam" (lazy Adam, 12 bytes per table value) or "rowrms" (lazy row-wise RMSprop: no first
        moment, one second-moment scalar per row, ~4 bytes per table value).
        bc: bias correction from the "global" step count (so a row first touched late takes a boosted step:
        ~4.5x lr for rowrms, ~0.45x for Adam) or from each "row"'s own touch count (no boost; 4 bytes/row)."""
        super().__init__()
        self.m, self.n, self.k, self.opt, self.bc = m, n, k, opt, bc
        w = d // (k * (n - 1))
        self.sizes = [m + 2 * j for j in range(k * (n - 1))]
        for j, sz in enumerate(self.sizes):
            self.register_buffer(f"table{j}", torch.randn(sz, w) * 0.02)
            if opt == "adam":
                self.register_buffer(f"exp_avg{j}", torch.zeros(sz, w))
                self.register_buffer(f"exp_sq{j}", torch.zeros(sz, w))
            else:
                self.register_buffer(f"exp_sq{j}", torch.zeros(sz, 1))
            if bc == "row":
                self.register_buffer(f"touch{j}", torch.zeros(sz, 1))
        self.projs = nn.ModuleList(nn.Linear(w, d, bias=False) for _ in self.sizes)
        for p in self.projs:
            nn.init.normal_(p.weight, std=w ** -0.5)
        self.stash, self.t = [], 0

    def ids(self, idx, i):
        """i-gram id ending at each position (zero-padded on the left), as an integer below VOCAB**i."""
        g = idx.clone()
        for s in range(1, i):
            g = g + F.pad(idx[:, :-s], (s, 0)) * VOCAB ** s
        return g

    def forward(self, idx, group=1):
        """idx: (B, T*group) raw tokens. With group > 1 (token superposition) each position's gathered rows
        are mean-pooled over its group before the projections, so the FLOPs per position are unchanged."""
        train = self.training and torch.is_grad_enabled()
        B = idx.size(0)
        self.stash = []
        out = 0
        for i in range(2, self.n + 1):
            g = self.ids(idx, i)
            for j in range(self.k):
                t = (i - 2) * self.k + j
                h = g % self.sizes[t]
                table = getattr(self, f"table{t}")
                if train:
                    u, inv = torch.unique(h, return_inverse=True)
                    rows = table[u].requires_grad_()
                    self.stash.append((t, u, rows))
                    e = rows[inv]
                else:
                    e = table[h]
                if group > 1:
                    e = e.view(B, -1, group, e.size(-1)).mean(2)
                out = out + self.projs[t](e)
        return out

    def leaves(self):
        return [r for _, _, r in self.stash]

    @torch.no_grad()
    def step(self, lr, betas=(0.9, 0.95), eps=1e-10):
        self.t += 1
        b1, b2 = betas
        c1, c2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        for t, u, rows in self.stash:
            if rows.grad is None:
                continue
            if self.bc == "row":  # per-row step counts
                n = getattr(self, f"touch{t}")
                nu = n[u] + 1
                n[u] = nu
                c1, c2 = 1 - b1 ** nu, 1 - b2 ** nu
            if self.opt == "rowrms":
                v = getattr(self, f"exp_sq{t}")
                vu = v[u].mul_(b2).add_(rows.grad.square().mean(1, keepdim=True), alpha=1 - b2)
                v[u] = vu
                getattr(self, f"table{t}")[u] = rows.detach() - lr * rows.grad / ((vu / c2).sqrt() + eps)
                continue
            m, v = getattr(self, f"exp_avg{t}"), getattr(self, f"exp_sq{t}")
            mu = m[u].mul_(b1).add_(rows.grad, alpha=1 - b1)
            vu = v[u].mul_(b2).addcmul_(rows.grad, rows.grad, value=1 - b2)
            m[u], v[u] = mu, vu
            getattr(self, f"table{t}")[u] = rows.detach() - lr * (mu / c1) / ((vu / c2).sqrt() + eps)
        self.stash = []


class GPT(nn.Module):
    def __init__(self, d, layers, heads, ngram=False, ngram_rows=1, qk_gain=False, softcap=None, oe=None,
                 value_res=False, pko=False, x0_shortcut=False, ve=0, unet=False, inject=(), moe=None,
                 copy=None, copy_dim=128):
        super().__init__()
        self.d, self.heads, self.softcap, self.pko = d, heads, softcap, pko
        self.ngram_n = VOCAB * ngram_rows
        self.tok = nn.Embedding(VOCAB, d)
        self.oe = OverEncoder(d, *oe) if oe else None
        self.oe_in_tst, self.oe_share = False, None  # tables on during token superposition; ramped mix share
        self.blocks = nn.ModuleList(Block(d, heads, moe) for _ in range(layers))
        self.copy = copy  # CPLM copy-paste head (arXiv 2610.19247): None, "self" or "next"
        self.head = nn.Linear(d, VOCAB + (1 if copy else 0), bias=False)  # extra row = <copy> logit
        if copy:
            self.cp_q = nn.Linear(d, copy_dim, bias=False)
            self.cp_k = nn.Linear(d, copy_dim, bias=False)
            nn.init.normal_(self.cp_q.weight, std=d ** -0.5)
            nn.init.normal_(self.cp_k.weight, std=d ** -0.5)
            self.cp_gain = nn.Parameter(torch.tensor(1.0))   # learnable query gain (speedrun: logit blow-ups without)
            self.cp_sink = nn.Parameter(torch.tensor(0.0))   # learned sink logit
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.head.weight, std=0.02)
        for b in self.blocks:
            nn.init.normal_(b.qkv.weight, std=d ** -0.5)
            if b.moe is None:
                nn.init.normal_(b.fc.weight, std=d ** -0.5)
            if qk_gain:
                b.enable_qk_gain()
            b.pko = pko
        for b in list(self.blocks)[1:]:
            if value_res:
                b.enable_value_res()
        self.x0_lam = nn.Parameter(torch.tensor([[1.0, 0.0]] * layers)) if x0_shortcut else None
        # value embeddings, U-net patterned: table j feeds layer j and layer layers-1-j
        self.ve = nn.ModuleList(nn.Embedding(VOCAB, d) for _ in range(ve)) if ve else None
        if ve:
            for e in self.ve:
                nn.init.normal_(e.weight, std=0.02)
            self.ve_lam = nn.Parameter(torch.full((layers,), 0.5))
        self.ve_of = {}
        for j in range(ve):
            self.ve_of[j] = j
            self.ve_of[layers - 1 - j] = j
        # U-net skips: output of block i (i < layers//2) is added, gated, before block layers-1-i
        self.skip_w = nn.Parameter(torch.zeros(layers // 2)) if unet else None
        for i in inject:
            self.blocks[i].enable_inject(d)
        self.ngram = None
        if ngram:  # modded-nanogpt record #62 style bigram hash, zero init, per-layer gates
            self.ngram = nn.Embedding(self.ngram_n, d)
            nn.init.zeros_(self.ngram.weight)
            self.ngram_gate = nn.Parameter(torch.full((layers,), 0.1))

    def rope_cache(self, T, device):
        hd = self.d // self.heads // (2 if self.pko else 1)
        inv = 1.0 / (10000 ** (torch.arange(0, hd, 2, device=device).float() / hd))
        f = torch.outer(torch.arange(T, device=device).float(), inv)
        return f.cos(), f.sin()

    def forward(self, idx, group=1):
        """idx: (B, T*group). With group>1 each position is the mean embedding of `group` tokens."""
        B = idx.size(0)
        x = self.tok(idx)
        if group > 1:
            x = x.view(B, -1, group, self.d).mean(2)
        oe_on = self.oe is not None and (group == 1 or self.oe_in_tst)
        if oe_on:  # x = (1-a)*tok + a*mem; a = K/(1+K) (K tables) unless oe_share ramps it
            K = self.oe.k * (self.oe.n - 1)
            mem = self.oe(idx, group) / K
            a = K / (1 + K) if self.oe_share is None else self.oe_share
            x = (1 - a) * x + a * mem
        T = x.size(1)
        cos, sin = self.rope_cache(T, idx.device)
        if not oe_on:
            mem = None
        bigram = None
        if self.ngram is not None and group == 1:
            prev = F.pad(idx[:, :-1], (1, 0))
            bigram = self.ngram((prev * 36313 ^ idx * 27191) % self.ngram_n)
        ves = None
        if self.ve is not None:
            ves = [e(idx) for e in self.ve]
            if group > 1:
                ves = [e.view(B, -1, group, self.d).mean(2) for e in ves]
        x0, v1, skips, L = x, None, [], len(self.blocks)
        for i, b in enumerate(self.blocks):
            if self.x0_lam is not None:
                lam = self.x0_lam[i].to(x.dtype)
                x = lam[0] * x + lam[1] * x0
            if self.skip_w is not None and i >= L - L // 2:
                x = x + self.skip_w[L - 1 - i].to(x.dtype) * skips[L - 1 - i]
            if bigram is not None:
                x = x + self.ngram_gate[i] * bigram
            ve = None
            if ves is not None and i in self.ve_of:
                ve = self.ve_lam[i].to(x.dtype) * ves[self.ve_of[i]]
            x, v = b(x, cos, sin, v1, ve, mem)
            if v1 is None:
                v1 = v
            if self.skip_w is not None and i < L // 2:
                skips.append(x)
        h = F.rms_norm(x, (self.d,))
        logits = self.head(h)
        if self.softcap:
            logits = self.softcap * torch.tanh(logits / self.softcap)
        if not self.copy:
            return logits
        if group > 1:  # tst phase: targets are token groups, the copy head is off
            return logits[..., :VOCAB]
        return self.copy_mix(h, logits, idx)

    def copy_mix(self, h, logits, idx):
        """Log of p = (1 - lam) p_LM + lam p_CP, lam = c (1 - s). c: softmax mass of the <copy> logit; p_LM: the
        other V logits renormalised; p_CP: a pointer over earlier positions (plus a sink with mass s) whose
        attention is scattered onto token ids. copy="self" copies the token at the position pointed to;
        copy="next" copies the token that followed it (induction style), so position tau < t is eligible."""
        B, T, _ = h.shape
        lp = F.log_softmax(logits.float(), -1)
        log_c, lp_lm = lp[..., VOCAB:], lp[..., :VOCAB] - torch.log1p(-lp[..., VOCAB:].exp().clamp(max=1 - 1e-6))
        q = F.rms_norm(self.cp_q(h), (self.cp_q.out_features,)) * self.cp_gain
        k = F.rms_norm(self.cp_k(h), (self.cp_k.out_features,))
        sc = (q @ k.transpose(1, 2)).float() / self.cp_q.out_features ** 0.5          # (B, T, T)
        tgt = idx
        allowed = torch.ones(T, T, dtype=torch.bool, device=h.device).tril()          # tau <= t
        if self.copy == "next":
            allowed = allowed.tril(-1)                                                  # tau < t
            tgt = torch.cat([idx[:, 1:], idx[:, -1:]], 1)                               # token after tau
        sc = sc.masked_fill(~allowed, float("-inf"))
        sink = self.cp_sink.float().expand(B, T, 1)
        a = torch.softmax(torch.cat([sc, sink], -1), -1)                                # (B, T, T+1)
        s = a[..., -1:]
        p_cp = torch.zeros(B, T, VOCAB, device=h.device).scatter_add_(
            2, tgt[:, None, :].expand(B, T, T), a[..., :T])                             # sums to 1 - s
        p_cp = p_cp / (1 - s).clamp(min=1e-6)
        log_lam = log_c + torch.log1p(-s.clamp(max=1 - 1e-6))
        log_1m_lam = torch.log1p(-log_lam.exp().clamp(max=1 - 1e-6))
        return torch.logaddexp(log_1m_lam + lp_lm, log_lam + torch.log(p_cp.clamp(min=1e-30)))

    def flops_per_position(self, T):
        """Training FLOPs (fwd+bwd) per position: 6 * matmul params + attention (Kaplan-style)."""
        n = sum(p.numel() for name, p in self.named_parameters()
                if p.dim() == 2 and not name.startswith(("tok", "ngram", "x0_lam", "ve.")))
        n += sum(2 * 4 * self.d * self.d for b in self.blocks if b.moe is not None)  # active experts
        att = 12 * len(self.blocks) * self.d * T
        if self.copy:
            att += 12 * self.cp_q.out_features * T  # pointer scores over T positions, fwd + bwd
        return 6 * n + att


def grow(small, layers):
    """G_stack-style depth growth: repeat the small model's blocks to reach `layers`."""
    big = copy.deepcopy(small)
    k = len(small.blocks)
    big.blocks = nn.ModuleList(copy.deepcopy(small.blocks[i % k]) for i in range(layers))
    if small.ngram is not None:
        g = small.ngram_gate.data
        big.ngram_gate = nn.Parameter(torch.stack([g[i % k] for i in range(layers)]))
    if small.x0_lam is not None:
        big.x0_lam = nn.Parameter(torch.stack([small.x0_lam.data[i % k] for i in range(layers)]))
    return big


# ---------------------------------------------------------------- lever helpers
def seq_len(step, seq, warm_steps):
    """Sequence-length warmup: doubling stages 64, 128, ... below `seq`, equal steps each."""
    if step >= warm_steps:
        return seq
    n = int(math.log2(seq // 64))
    return 64 * 2 ** (n * step // warm_steps)


def tst_loss(logits, x, group):
    """Token superposition: position i saw group i; predict every token of group i+1 (uniform multi-hot CE).
    logits: (B, T, V) over T groups; x: (B, T*group) raw tokens."""
    B, T, _ = logits.shape
    nxt = x.view(B, T, group)[:, 1:, :]
    logp = F.log_softmax(logits[:, :-1], -1)
    return -logp.gather(-1, nxt).mean()


# ---------------------------------------------------------------- optimizers
def newton_schulz(G, steps=5):
    """Orthogonalise the last two dims; a leading dim (MoE experts) is a batch of separate matrices."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16() / (G.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    tr = X.size(-2) > X.size(-1)
    if tr:
        X = X.mT
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    return (X.mT if tr else X).to(G.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, wd=0.0, cautious=False, normuon=False, beta2=0.95):
        super().__init__(params, dict(lr=lr, momentum=momentum, wd=wd, cautious=cautious,
                                      normuon=normuon, beta2=beta2))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                buf = self.state[p].setdefault("buf", torch.zeros_like(p))
                buf.mul_(g["momentum"]).add_(p.grad)
                upd = newton_schulz(p.grad.add(buf, alpha=g["momentum"]))
                if g["normuon"]:  # NorMuon: per-row (output neuron) second moment, same Frobenius norm
                    vr = self.state[p].setdefault("vrow", torch.zeros(*p.shape[:-1], 1, device=p.device))
                    vr.mul_(g["beta2"]).add_(upd.square().mean(-1, keepdim=True), alpha=1 - g["beta2"])
                    n = upd / (vr.sqrt() + 1e-8)
                    nd = (-2, -1)
                    upd = n * (upd.norm(dim=nd, keepdim=True) / (n.norm(dim=nd, keepdim=True) + 1e-12))
                if g["wd"] and g["cautious"]:
                    p.sub_(p * (upd * p > 0), alpha=g["lr"] * g["wd"])
                elif g["wd"]:
                    p.mul_(1 - g["lr"] * g["wd"])
                p.add_(upd, alpha=-g["lr"] * max(1.0, p.size(-2) / p.size(-1)) ** 0.5)


def build_optimizers(model, args):
    # hidden: block matrices and 3-D expert weights; MoE routers stay on AdamW (frontier practice)
    hidden = [p for n, p in model.named_parameters()
              if p.dim() in (2, 3) and n.startswith("blocks.") and ".moe.gate." not in n]
    embed = [model.tok.weight] + ([model.ngram.weight] if model.ngram is not None else []) + (
        [e.weight for e in model.ve] if model.ve is not None else [])
    hid = {id(p) for p in hidden}
    other = [p for n, p in model.named_parameters()
             if id(p) not in hid and not n.startswith(("tok", "ngram", "ve."))]
    adam = lambda groups: torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-10)
    if args.muon:
        return [Muon(hidden, lr=args.muon_lr, wd=args.muon_wd, cautious=args.cwd, normuon=args.normuon),
                adam([{"params": embed, "lr": args.embed_lr, "weight_decay": 0.0},
                      {"params": other, "lr": args.lr, "weight_decay": 0.0}])]
    return [adam([{"params": hidden, "lr": args.lr, "weight_decay": args.wd},
                  {"params": embed, "lr": args.embed_lr, "weight_decay": 0.0},
                  {"params": other, "lr": args.lr, "weight_decay": 0.0}])]


def lr_mult(step, args):
    if step < args.warmup:
        return (step + 1) / args.warmup
    if args.merge is not None:
        return 1.0  # merging replaces the decay
    decay_start = int(args.steps * (1 - args.decay_frac))
    return 1.0 if step < decay_start else max(0.0, 1 - (step - decay_start) / max(1, args.steps - decay_start))


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--out", default=str(ROOT / "runs/compound"))
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--seq", type=int, default=512)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--embed-lr", type=float, default=1e-2)
    p.add_argument("--muon-lr", type=float, default=0.02)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--decay-frac", type=float, default=0.2)
    p.add_argument("--muon", action="store_true")
    p.add_argument("--grow", type=float, default=None)
    p.add_argument("--tst", default=None, help="S,R")
    p.add_argument("--seqwarm", type=float, default=None)
    p.add_argument("--ngram", action="store_true")
    p.add_argument("--merge", type=float, default=None, help="EMA beta")
    p.add_argument("--oe", default=None, help="M,N,K over-encoding")
    p.add_argument("--oe-opt", default="adam", choices=("adam", "rowrms"), help="optimizer for the oe tables")
    p.add_argument("--oe-bc", default="global", choices=("global", "row"),
                   help="oe bias correction from the global step or from each row's own touch count")
    p.add_argument("--oe-beta2", type=float, default=0.95, help="second-moment beta of the oe table optimizer")
    p.add_argument("--oe-lr", type=float, default=None, help="oe table LR (default: --embed-lr)")
    p.add_argument("--oe-in-tst", action="store_true",
                   help="train the oe tables during token superposition (rows mean-pooled over each group)")
    p.add_argument("--oe-mix-ramp", type=float, default=0.0,
                   help="with --oe-in-tst: ramp the table share 0 -> K/(1+K) over this fraction of the tst phase")
    p.add_argument("--topk", type=float, default=None, help="kept fraction of MLP activations")
    p.add_argument("--topk-anneal", type=float, default=0.0, help="ramp kept fraction 1 -> topk over this share of steps")
    p.add_argument("--topk-ste", action="store_true")
    p.add_argument("--muon-wd", type=float, default=0.0)
    p.add_argument("--cwd", action="store_true", help="cautious Muon weight decay")
    p.add_argument("--muon-mom-warmup", type=int, default=0)
    p.add_argument("--qk-gain", action="store_true")
    p.add_argument("--softcap", type=float, default=None)
    p.add_argument("--ngram-rows", type=int, default=1)
    p.add_argument("--value-res", action="store_true", help="value residual from layer 1, learnable lambda")
    p.add_argument("--pko", action="store_true", help="partial RoPE (half the head dims) + partial key offset")
    p.add_argument("--x0-shortcut", action="store_true", help="x <- a*x + b*x0 before each block (a=1, b=0 init)")
    p.add_argument("--normuon", action="store_true", help="NorMuon per-row normalization after Newton-Schulz")
    p.add_argument("--ve", type=int, default=0, help="value-embedding tables (U-net patterned)")
    p.add_argument("--unet", action="store_true", help="gated U-net skips between mirrored blocks (zero init)")
    p.add_argument("--copy", default=None, choices=("self", "next"), help="CPLM copy-paste head (what the pointer copies)")
    p.add_argument("--copy-dim", type=int, default=128)
    p.add_argument("--inject", default="", help="comma list of block indices that re-inject the oe memory (Engram-style)")
    p.add_argument("--tail-avg", type=float, default=0.0, help="evaluate the final model as the uniform "
                   "average of weights over this last share of steps")
    p.add_argument("--moe", default=None, help="X,G: fine-grained MoE FFN, X x dense FFN params, G experts "
                   "of width 4d/G active per token (active compute matched to dense)")
    p.add_argument("--moe-balance", type=float, default=0.01, help="aux-loss-free balancing bias step per "
                   "optimizer step, on the logit scale (035: 1e-3 leaves experts dead early, 0.03 churns routing)")
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-batches", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--compile", action="store_true", help="torch.compile the model (CUDA)")
    p.add_argument("--data-dir", default=None, help="shard folder (default: $FINEWEB_DIR or data/finewebedu10B-gpt2)")
    p.add_argument("--vocab", type=int, default=None, help="vocab size (default 50304, GPT-2 padded)")
    args = p.parse_args()
    global DATA, VOCAB
    if args.data_dir:
        DATA = Path(args.data_dir)
    if args.vocab:
        VOCAB = args.vocab

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(args.seed)
    train = Loader("train", args.seed)
    val_loader = Loader("val", 1234)  # one loader: distinct, fixed eval batches
    val_batches = [val_loader.batch(args.batch, args.seq, device) for _ in range(args.eval_batches)]
    autocast = torch.autocast(device, dtype=torch.bfloat16)
    heads = max(1, args.d // 64)

    grow_step = int(args.steps * args.grow) if args.grow else 0
    oe = tuple(int(float(v)) for v in args.oe.split(",")) + (args.oe_opt, args.oe_bc) if args.oe else None
    model = GPT(args.d, args.layers // 2 if grow_step else args.layers, heads, args.ngram,
                args.ngram_rows, args.qk_gain, args.softcap, oe, args.value_res, args.pko,
                args.x0_shortcut, args.ve, args.unet,
                tuple(int(i) for i in args.inject.split(",") if i),
                tuple(int(v) for v in args.moe.split(",")) + (args.moe_balance,) if args.moe else None,
                args.copy, args.copy_dim).to(device)
    if args.oe_in_tst:
        assert args.oe and args.tst, "--oe-in-tst needs --oe and --tst"
        model.oe_in_tst = True
    opts = build_optimizers(model, args)
    tst_s, tst_steps = 1, 0
    if args.tst:
        s, r = args.tst.split(",")
        tst_s, tst_steps = int(s), int(args.steps * float(r))
    seqwarm_steps = int(args.steps * args.seqwarm) if args.seqwarm else 0
    positions = args.batch * args.seq  # positions per step, held constant by every lever
    ema = None
    tail, tail_n, tail_start = None, 0, int(args.steps * (1 - args.tail_avg)) if args.tail_avg else None

    @torch.no_grad()
    def evaluate():
        m = model
        if ema is not None:
            m = copy.deepcopy(model)
            for pm, pe in zip(m.parameters(), ema):
                pm.copy_(pe)
        m.eval()
        losses = []
        for x, y in val_batches:
            with autocast:
                losses.append(F.cross_entropy(m(x).float().flatten(0, 1), y.flatten()).item())
        model.train()
        act = [b.active for b in m.blocks if b.active is not None]
        return sum(losses) / len(losses), (round(sum(act) / len(act), 4) if act else None)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    log = open(out / f"{args.name}.jsonl", "w")
    log.write(json.dumps({"type": "config", **vars(args), "device": device,
                          "params": sum(p.numel() for p in model.parameters()),
                          "flops_per_position": model.flops_per_position(args.seq),
                          "oe_table_params": sum(model.oe.sizes) * model.oe.table0.size(1) if model.oe is not None else 0}) + "\n")
    flops = tokens = 0
    t0, train_time = time.perf_counter(), 0.0
    sync = (lambda: torch.mps.synchronize()) if device == "mps" else (
        (lambda: torch.cuda.synchronize()) if device == "cuda" else (lambda: None))

    for step in range(args.steps + 1):
        if step == grow_step and grow_step:
            model = grow(model, args.layers)
            opts = build_optimizers(model, args)
            if ema is not None:
                ema = [p.detach().clone() for p in model.parameters()]
            compiled = torch.compile(model) if args.compile else None
        if step == 0:
            compiled = torch.compile(model) if args.compile else None
        if step == args.steps and tail is not None:
            ema = [t / tail_n for t in tail]  # final eval uses the tail average
        if step % args.eval_every == 0 or step == args.steps:
            sync(); train_time += time.perf_counter() - t0
            vl, active = evaluate()
            rec = {"type": "eval", "step": step, "val_loss": round(vl, 4), "flops": flops,
                   "tokens": tokens, "seconds": round(train_time, 1), "layers": len(model.blocks),
                   "mlp_active": active}
            ls = [b.moe.load_stats() for b in model.blocks if b.moe is not None]
            if ls and ls[0][0] is not None:
                rec["moe_max_load"] = round(max(l[0] for l in ls), 3)   # worst layer, max/mean tokens per expert
                rec["moe_dead"] = round(sum(l[1] for l in ls) / len(ls), 4)  # experts under 10% of mean load
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(f"step {step:5d}  val {vl:.4f}  flops {flops:.3e}  {train_time:6.0f}s", flush=True)
            t0 = time.perf_counter()
        if step == args.steps:
            break
        m = lr_mult(step, args)
        for o in opts:
            for g in o.param_groups:
                g.setdefault("base_lr", g["lr"])
                g["lr"] = g["base_lr"] * m
                if args.muon_mom_warmup and "momentum" in g:
                    g["momentum"] = 0.85 + 0.10 * min(1.0, step / args.muon_mom_warmup)

        if args.topk is not None:
            anneal = int(args.steps * args.topk_anneal)
            frac = args.topk if step >= anneal else 1 - (1 - args.topk) * step / anneal
            for b in model.blocks:
                b.topk, b.topk_ste = frac, args.topk_ste
        group = tst_s if step < tst_steps else 1
        if args.oe_mix_ramp and model.oe is not None:
            K = model.oe.k * (model.oe.n - 1)
            ramp = max(1, int(tst_steps * args.oe_mix_ramp))
            model.oe_share = K / (1 + K) * min(1.0, step / ramp) if step < ramp else None
        T = seq_len(step, args.seq, seqwarm_steps)
        B = positions // T
        x, y = train.batch(B, T * group, device)
        fwd = compiled if args.compile else model
        with autocast:
            logits = fwd(x, group).float()
        loss = tst_loss(logits, x, group) if group > 1 else F.cross_entropy(logits.flatten(0, 1), y.flatten())
        loss.backward()
        oe_leaves = model.oe.leaves() if model.oe is not None else []
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + oe_leaves, 1.0)
        for o in opts:
            o.step(); o.zero_grad(set_to_none=True)
        if model.oe is not None:
            model.oe.step((args.oe_lr or args.embed_lr) * m, betas=(0.9, args.oe_beta2))
        if args.merge is not None:
            with torch.no_grad():
                if ema is None:
                    ema = [p.detach().clone() for p in model.parameters()]
                else:
                    for pe, pm in zip(ema, model.parameters()):
                        pe.lerp_(pm, 1 - args.merge)
        if tail_start is not None and step >= tail_start:
            with torch.no_grad():
                if tail is None:
                    tail = [p.detach().float().clone() for p in model.parameters()]
                else:
                    for t, pm in zip(tail, model.parameters()):
                        t.add_(pm.detach().float())
                tail_n += 1
        flops += model.flops_per_position(T) * B * T
        tokens += B * T * group

    summary = {"type": "summary", "name": args.name, "final_val_loss": rec["val_loss"],
               "flops": flops, "tokens": tokens, "seconds": rec["seconds"]}
    log.write(json.dumps(summary) + "\n"); log.close()
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
