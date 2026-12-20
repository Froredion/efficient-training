"""Low-rank backward for Linear layers.

Forward is unchanged. In backward, the error signal G (N x dout) arriving at a
Linear layer is projected onto an r-dimensional subspace of its output features,
G ~ G P P^T with P (dout x r) orthonormal, and both backward matmuls use the
factored form:

    dX = (G P) (P^T W)          instead of  G W
    dW = P ((G P)^T X)          instead of  G^T X

Modes for finding P:
    sketch  - randomized range finder with one power step: P = qr(G^T (G Omega)).
              Costs ~2*N*dout*r, so the whole backward of the layer is
              ~(6*dout + 4*din) * r * N FLOPs instead of 4 * N * din * dout.
    oracle  - top-r right singular vectors of G (exact SVD; a probe-only upper bound).

Everything else in backward (attention core, GELU, LayerNorm, residual adds) is
exact, so errors compound through the network the way they would in a real run.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

CONFIG = {"mode": None, "rank": 16, "skip_head": False}


def subspace(G, r, mode):
    if mode == "oracle":
        _, vecs = torch.linalg.eigh(G.T @ G)  # ascending eigenvalues
        return vecs[:, -r:]
    omega = torch.randn(G.size(1), r, device=G.device, dtype=G.dtype)
    Z = G.T @ (G @ omega)
    return torch.linalg.qr(Z).Q


class LowRankLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return F.linear(x, w)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        dout, din = w.shape
        r, mode = CONFIG["rank"], CONFIG["mode"]
        G = g.reshape(-1, dout)
        X = x.reshape(-1, din)
        if mode is None or r >= dout // 2:
            return (G @ w).view_as(x), G.T @ X
        P = subspace(G, r, mode)
        Gp = G @ P
        dX = Gp @ (P.T @ w)
        dW = P @ (Gp.T @ X)
        return dX.view_as(x), dW


def _forward(self, x):
    if CONFIG["mode"] is None or (CONFIG["skip_head"] and self._is_head):
        return F.linear(x, self.weight)
    return LowRankLinearFn.apply(x, self.weight)


def patch(model):
    """Route every bias-free Linear through LowRankLinearFn (a no-op while CONFIG['mode'] is None)."""
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            assert m.bias is None
            m._is_head = name == "head"
            m.forward = _forward.__get__(m)
    return model


def linear_bwd_flops(model, tokens, r, skip_head=False):
    """Matmul FLOPs of the Linear backward per step: (exact, low-rank)."""
    exact = low = 0
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            dout, din = m.weight.shape
            e = 4 * tokens * din * dout
            exact += e
            if r >= dout // 2 or (skip_head and name == "head"):
                low += e
            else:
                low += (6 * dout + 4 * din) * r * tokens + 4 * r * dout * din
    return exact, low
