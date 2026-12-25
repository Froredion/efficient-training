"""Correctness tests for train2.py's levers. CPU, seconds.

    .venv/bin/python harness/test_levers.py
"""
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from train2 import GPT, VOCAB, Loader, grow, seq_len, topk_act, tst_loss

torch.manual_seed(0)
D, L, H = 64, 4, 2


def test_tst_loss_matches_brute_force():
    B, T, S = 2, 5, 3
    logits = torch.randn(B, T, VOCAB)
    x = torch.randint(0, VOCAB, (B, T * S))
    want, n = 0.0, 0
    for b in range(B):
        for i in range(T - 1):
            logp = F.log_softmax(logits[b, i], -1)
            for j in range(S):
                want -= logp[x[b, (i + 1) * S + j]].item(); n += 1
    assert abs(tst_loss(logits, x, S).item() - want / n) < 1e-4


def test_tst_forward_is_group_mean():
    m = GPT(D, L, H).eval()
    x = torch.randint(0, VOCAB, (2, 12))
    out = m(x, group=4)
    assert out.shape == (2, 3, VOCAB)
    perm = x.view(2, 3, 4)[:, :, [2, 0, 3, 1]].reshape(2, 12)  # reorder within each group
    assert torch.allclose(out, m(perm, group=4), atol=1e-5), "group input must be order-invariant (a mean)"
    x2 = x.clone(); x2[0, 5] = (x2[0, 5] + 1) % VOCAB    # change one token in group 1
    o2 = m(x2, group=4)
    assert torch.allclose(out[:, 0], o2[:, 0], atol=1e-5), "causal: group 0 must not see group 1"
    assert not torch.allclose(out[0, 1], o2[0, 1]), "group 1 must see its tokens"


def test_seq_len_stages():
    assert [seq_len(s, 512, 30) for s in (0, 9, 10, 19, 20, 29, 30, 99)] == [64, 64, 128, 128, 256, 256, 512, 512]
    assert seq_len(0, 512, 0) == 512


def test_grow_copies_blocks():
    small = GPT(D, 2, H, ngram=True)
    big = grow(small, 4)
    assert len(big.blocks) == 4 and len(small.blocks) == 2
    for i in range(4):
        for pb, ps in zip(big.blocks[i].parameters(), small.blocks[i % 2].parameters()):
            assert torch.equal(pb, ps) and pb.data_ptr() != ps.data_ptr()
    assert torch.equal(big.tok.weight, small.tok.weight) and torch.equal(big.head.weight, small.head.weight)
    assert big.ngram_gate.shape == (4,)
    ids = {p.data_ptr() for p in big.parameters()}
    assert len(ids) == len(list(big.parameters())), "grown blocks must not share storage"


def test_ngram_is_noop_at_init():
    torch.manual_seed(1); a = GPT(D, L, H).eval()
    torch.manual_seed(1); b = GPT(D, L, H, ngram=True).eval()
    x = torch.randint(0, VOCAB, (2, 16))
    assert torch.allclose(a(x), b(x), atol=1e-6)


def test_flops_formula_matches_counter():
    m = GPT(D, L, H)
    B, T = 2, 64
    x = torch.randint(0, VOCAB, (B, T))
    with FlopCounterMode(display=False) as fc:
        F.cross_entropy(m(x).flatten(0, 1), x.flatten()).backward()
    counted, formula = fc.get_total_flops(), m.flops_per_position(T) * B * T
    assert abs(counted / formula - 1) < 0.05, (counted, formula)


def test_eval_batches_distinct():
    ld = Loader("val", 1234)
    a, _ = ld.batch(2, 16, "cpu"); b, _ = ld.batch(2, 16, "cpu")
    assert not torch.equal(a, b)


def test_topk_keeps_k_largest_per_row():
    h = torch.rand(3, 7, 40)
    y = topk_act(h, 0.25)
    assert ((y > 0).sum(-1) == 10).all()
    want = torch.zeros_like(h).scatter(-1, h.topk(10, -1).indices, h.topk(10, -1).values)
    assert torch.equal(y, want)
    assert torch.equal(topk_act(h, 1.0), h)


def test_topk_gradients_hard_vs_ste():
    h = torch.rand(2, 40, requires_grad=True)
    topk_act(h, 0.25).sum().backward()
    assert torch.equal(h.grad, (topk_act(h.detach(), 0.25) > 0).float()), "hard mask: grad only on kept units"
    h.grad = None
    y = topk_act(h, 0.25, ste=True)
    assert torch.equal(y, topk_act(h.detach(), 0.25))
    y.sum().backward()
    assert torch.equal(h.grad, torch.ones_like(h)), "STE: grad passes through every unit"


def test_topk_model_logs_active_share():
    m = GPT(D, L, H).eval()
    for b in m.blocks:
        b.topk = 0.1
    m(torch.randint(0, VOCAB, (2, 8)))
    assert all(0 < b.active <= round(0.1 * 4 * D) / (4 * D) + 1e-6 for b in m.blocks)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
