"""Correctness tests for train2.py's levers. CPU, seconds.

    .venv/bin/python harness/test_levers.py
"""
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from train2 import GPT, VOCAB, Loader, MoEFFN, Muon, OverEncoder, grow, newton_schulz, seq_len, topk_act, tst_loss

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


def test_stacking_flags_off_keep_the_baseline_model():
    torch.manual_seed(1); a = GPT(D, L, H, ngram=True)
    torch.manual_seed(1); b = GPT(D, L, H, ngram=True, ngram_rows=1, qk_gain=False, softcap=None)
    assert [n for n, _ in a.named_parameters()] == [n for n, _ in b.named_parameters()]
    x = torch.randint(0, VOCAB, (2, 8))
    assert torch.equal(a.eval()(x), b.eval()(x))


def test_softcap_bounds_logits():
    m = GPT(D, L, H, softcap=5.0).eval()
    with torch.no_grad():
        m.head.weight.mul_(1e3)
    assert m(torch.randint(0, VOCAB, (2, 8))).abs().max() <= 5.0


def test_qk_gain_and_ngram_rows_shapes():
    m = GPT(D, L, H, ngram=True, ngram_rows=4, qk_gain=True)
    assert m.ngram.weight.shape[0] == 4 * VOCAB
    assert all(b.qk_gain.shape == (H, 1, 1) for b in m.blocks)
    m(torch.randint(0, VOCAB, (2, 8))).sum().backward()
    assert all(b.qk_gain.grad is not None for b in m.blocks)


def test_cautious_wd_decays_only_aligned_coordinates():
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(8, 8)); w0 = w.detach().clone()
    w.grad = torch.randn(8, 8)
    Muon([w], lr=0.1, momentum=0.0, wd=0.5, cautious=True).step()
    from train2 import newton_schulz
    upd = newton_schulz(w.grad.clone())
    plain = w0 - 0.1 * upd
    aligned = (upd * w0) > 0
    want = torch.where(aligned, plain - 0.05 * w0, plain)
    assert torch.allclose(w.detach(), want, atol=1e-5)


def test_oe_ngram_ids_and_causality():
    oe = OverEncoder(D, 1000, 3, 2)
    idx = torch.randint(0, VOCAB, (2, 9))
    g3 = oe.ids(idx, 3)
    assert g3[0, 5].item() == idx[0, 5] + idx[0, 4] * VOCAB + idx[0, 3] * VOCAB ** 2
    assert g3[0, 0].item() == idx[0, 0], "left padding is zero"
    m = GPT(D, L, H, oe=(1000, 3, 2)).eval()
    out = m(idx)
    idx2 = idx.clone(); idx2[:, 6] = (idx2[:, 6] + 1) % VOCAB
    out2 = m(idx2)
    assert torch.allclose(out[:, :6], out2[:, :6], atol=1e-5), "causal: earlier positions unchanged"
    assert not torch.allclose(out[:, 6:9], out2[:, 6:9]), "positions 6..8 see token 6 through their n-grams"


def test_oe_flops_count_projections_not_tables():
    base, big = GPT(D, L, H), GPT(D, L, H, oe=(5000, 3, 2))
    proj = sum(p.numel() for p in big.oe.projs.parameters())
    assert big.flops_per_position(16) - base.flops_per_position(16) == 6 * proj


def test_oe_lazy_adam_matches_dense_adam_on_touched_rows():
    torch.manual_seed(1)
    oe = OverEncoder(D, 50, 2, 1).train()
    table0 = oe.table0.clone()
    dense = torch.nn.Parameter(table0.clone())
    opt = torch.optim.Adam([dense], lr=1e-2, betas=(0.9, 0.95), eps=1e-10)
    idx = torch.randint(0, VOCAB, (2, 6))
    h = oe.ids(idx, 2) % oe.sizes[0]
    for _ in range(3):
        oe(idx).square().sum().backward()
        oe.step(1e-2)
        oe.projs.zero_grad()
        oe.projs[0](dense[h]).square().sum().backward()
        opt.step(); opt.zero_grad()
    used = torch.unique(h)
    assert torch.allclose(oe.table0[used], dense.detach()[used], atol=1e-6)
    rest = torch.ones(oe.sizes[0], dtype=torch.bool); rest[used] = False
    assert torch.equal(oe.table0[rest], table0[rest]), "untouched rows unchanged"


def test_x0_shortcut_is_noop_at_init():
    torch.manual_seed(3); a = GPT(D, L, H).eval()
    torch.manual_seed(3); b = GPT(D, L, H, x0_shortcut=True).eval()
    x = torch.randint(0, VOCAB, (2, 10))
    assert torch.allclose(a(x), b(x), atol=1e-6)
    assert b.flops_per_position(16) == a.flops_per_position(16), "x0 lambdas are not matmuls"


def causal_ok(m):
    x = torch.randint(0, VOCAB, (2, 10))
    x2 = x.clone(); x2[:, 6] = (x2[:, 6] + 1) % VOCAB
    o, o2 = m(x), m(x2)
    return torch.allclose(o[:, :6], o2[:, :6], atol=1e-5) and not torch.allclose(o[:, 6:], o2[:, 6:])


def test_value_res_pko_x0_are_causal():
    for kw in (dict(value_res=True), dict(pko=True), dict(x0_shortcut=True),
               dict(value_res=True, pko=True, x0_shortcut=True)):
        m = GPT(D, L, H, **kw).eval()
        for b in m.blocks:
            torch.nn.init.normal_(b.proj.weight, std=0.1); torch.nn.init.normal_(b.out.weight, std=0.1)
        assert causal_ok(m), kw
    m = GPT(D, L, H, value_res=True)
    assert m.blocks[0].vlam is None and all(b.vlam is not None for b in m.blocks[1:])


def test_pko_key_offset_brute_force():
    """With pko, the static half of each key at t equals the plain (normed) key's static half at t-1."""
    m = GPT(D, 1, H, pko=True).eval()
    blk = m.blocks[0]
    x = torch.randn(1, 7, D)
    captured = {}
    orig = F.scaled_dot_product_attention
    def spy(q, k, v, is_causal):
        captured["k"] = k
        return orig(q, k, v, is_causal=is_causal)
    F.scaled_dot_product_attention = spy
    try:
        cos, sin = m.rope_cache(7, "cpu")
        blk(x, cos, sin)
    finally:
        F.scaled_dot_product_attention = orig
    k = blk.qkv(F.rms_norm(x, (D,))).split(D, 2)[1].view(1, 7, H, D // H).transpose(1, 2)
    k = F.rms_norm(k, (k.size(-1),))
    r = k.size(-1) // 2
    got = captured["k"][..., r:]
    assert torch.allclose(got[:, :, 1:], k[:, :, :-1, r:], atol=1e-6)
    assert torch.equal(got[:, :, 0], torch.zeros_like(got[:, :, 0]))


def test_normuon_keeps_norm_and_balances_rows():
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.zeros(8, 16))
    g = torch.randn(8, 16) * torch.linspace(0.1, 3, 8)[:, None]
    ref = torch.nn.Parameter(torch.zeros(8, 16))
    a, b = Muon([w], lr=1.0, normuon=True, beta2=0.0), Muon([ref], lr=1.0)
    w.grad, ref.grad = g.clone(), g.clone()
    a.step(); b.step()
    assert abs(w.norm().item() - ref.norm().item()) < 1e-3 * ref.norm().item()
    rows = w.detach().square().mean(1)
    assert rows.max() / rows.min() < 1.01, "beta2=0: every row ends with the same RMS"


def test_unet_is_noop_at_init_and_ve_not_flops():
    torch.manual_seed(4); a = GPT(D, L, H).eval()
    torch.manual_seed(4); b = GPT(D, L, H, unet=True).eval()
    x = torch.randint(0, VOCAB, (2, 10))
    assert torch.allclose(a(x), b(x), atol=1e-6)
    assert GPT(D, L, H, ve=2).flops_per_position(16) == a.flops_per_position(16), "VE tables are lookups"
    m = GPT(D, L, H, ve=2)
    assert m.ve_of == {0: 0, 3: 0, 1: 1, 2: 1}


def test_ve_unet_are_causal_and_ve_in_embed_group():
    import argparse
    from train2 import build_optimizers
    for kw in (dict(ve=2), dict(unet=True), dict(ve=2, unet=True, value_res=True, x0_shortcut=True)):
        m = GPT(D, L, H, **kw).eval()
        for blk in m.blocks:
            torch.nn.init.normal_(blk.proj.weight, std=0.1); torch.nn.init.normal_(blk.out.weight, std=0.1)
        if m.skip_w is not None:
            torch.nn.init.normal_(m.skip_w, std=0.5)
        assert causal_ok(m), kw
    m = GPT(D, L, H, ve=2)
    args = argparse.Namespace(muon=True, muon_lr=0.01, muon_wd=0.0, cwd=False, normuon=False, embed_lr=0.01, lr=0.003)
    adam = build_optimizers(m, args)[1]
    embed_ids = {id(p) for p in adam.param_groups[0]["params"]}
    assert all(id(e.weight) in embed_ids for e in m.ve)
    x = torch.randint(0, VOCAB, (2, 12))
    assert m.eval()(x, group=4).shape == (2, 3, VOCAB)


def test_oe_rowrms_matches_brute_force_and_saves_memory():
    torch.manual_seed(2)
    oe = OverEncoder(D, 50, 2, 1, opt="rowrms").train()
    assert oe.exp_sq0.shape == (oe.sizes[0], 1) and not hasattr(oe, "exp_avg0")
    t0 = oe.table0.clone()
    idx = torch.randint(0, VOCAB, (2, 6))
    oe(idx).square().sum().backward()
    g = oe.stash[0][2].grad.clone(); u = oe.stash[0][1]
    oe.step(1e-2)
    v = 0.05 * g.square().mean(1, keepdim=True)          # one step: (1 - b2) * mean(g^2)
    want = t0[u] - 1e-2 * g / ((v / 0.05).sqrt() + 1e-10)  # bias-corrected by 1 - b2^1
    assert torch.allclose(oe.table0[u], want, atol=1e-6)
    rest = torch.ones(oe.sizes[0], dtype=torch.bool); rest[u] = False
    assert torch.equal(oe.table0[rest], t0[rest])


def test_inject_noop_at_init_causal_flops_and_muon():
    import argparse
    from train2 import build_optimizers
    torch.manual_seed(5); a = GPT(D, L, H, oe=(1000, 3, 2)).eval()
    torch.manual_seed(5); b = GPT(D, L, H, oe=(1000, 3, 2), inject=(1, 2)).eval()
    b.oe.load_state_dict(a.oe.state_dict())
    x = torch.randint(0, VOCAB, (2, 10))
    assert torch.allclose(a(x), b(x), atol=1e-6), "V is zero-init: no-op at init"
    assert b.flops_per_position(16) - a.flops_per_position(16) == 6 * 2 * 2 * D * D
    for blk in b.blocks:
        torch.nn.init.normal_(blk.proj.weight, std=0.1); torch.nn.init.normal_(blk.out.weight, std=0.1)
        if hasattr(blk, "inj_v"):
            torch.nn.init.normal_(blk.inj_v.weight, std=0.1)
    assert causal_ok(b)
    assert b(torch.randint(0, VOCAB, (2, 12)), group=4).shape == (2, 3, VOCAB), "no memory in the tst phase"
    args = argparse.Namespace(muon=True, muon_lr=0.01, muon_wd=0.0, cwd=False, normuon=False, embed_lr=0.01, lr=0.003)
    muon_ids = {id(p) for p in build_optimizers(b, args)[0].param_groups[0]["params"]}
    assert id(b.blocks[1].inj_k.weight) in muon_ids and id(b.blocks[2].inj_v.weight) in muon_ids


def test_moe_x1_g1_equals_dense_ffn():
    dense = GPT(D, L, H).eval()
    moe = GPT(D, L, H, moe=(1, 1, 1e-3)).eval()
    sd = {k: v for k, v in dense.state_dict().items()}
    for i in range(L):
        sd[f"blocks.{i}.out.weight"] = torch.randn(D, 4 * D) * 0.02
    dense.load_state_dict(sd)
    m = moe.state_dict()
    for k in m:
        if k in sd:
            m[k] = sd[k]
    for i in range(L):
        m[f"blocks.{i}.moe.fc"] = sd[f"blocks.{i}.fc.weight"][None]
        m[f"blocks.{i}.moe.out"] = sd[f"blocks.{i}.out.weight"][None]
    moe.load_state_dict(m)
    x = torch.randint(0, VOCAB, (2, 16))
    assert torch.allclose(dense(x), moe(x), atol=1e-5), "one expert with gate 1 must be the dense FFN"
    assert moe.flops_per_position(16) == dense.flops_per_position(16) + 6 * L * D * 1  # + router d*E


def test_moe_router_gets_gradient_even_at_g1():
    """The first pilot renormalised gates over the chosen experts, so at G=1 the gate was exactly 1 and the
    router never learned. The detached-sum normalisation keeps the forward value and gives a gradient."""
    for X, G in ((4, 1), (4, 4), (2, 16)):
        m = MoEFFN(D, X, G)
        torch.nn.init.normal_(m.out, std=0.02)
        x = torch.randn(2, 8, D)
        idx, g = m.route(x.view(-1, D))
        assert torch.allclose(g.sum(-1), torch.full((16,), float(G))), "gates sum to G"
        assert all(len(set(r.tolist())) == G for r in idx), "distinct experts"
        m(x).square().sum().backward()
        assert m.gate.weight.grad.abs().sum() > 0, f"dead router at X={X} G={G}"


def test_moe_balancing_bias_evens_load():
    torch.manual_seed(1)
    m = MoEFFN(D, 8, 1, balance_rate=1e-2)
    with torch.no_grad():
        m.gate.weight[0] += 1.0  # skew: expert 0 wins far too often
    x = torch.randn(512, D)
    m.route(x); before, _ = m.load_stats()
    for _ in range(300):
        m.route(x)
    m.load_stats()
    m.route(x); after, _ = m.load_stats()
    assert after < before / 2 and after < 2.0, (before, after)


def test_moe_is_causal_and_muon_per_expert():
    m = GPT(D, L, H, moe=(4, 4, 1e-3)).eval()
    for b in m.blocks:
        torch.nn.init.normal_(b.moe.out, std=0.02)
    x = torch.randint(0, VOCAB, (1, 12)); x2 = x.clone(); x2[0, 7] = (x2[0, 7] + 1) % VOCAB
    assert torch.allclose(m(x)[:, :7], m(x2)[:, :7], atol=1e-5)
    Gm = torch.randn(5, 12, 7)
    batched = newton_schulz(Gm)
    assert torch.allclose(batched, torch.stack([newton_schulz(g) for g in Gm]), atol=1e-6)
    import argparse
    from train2 import build_optimizers
    a = argparse.Namespace(muon=True, muon_lr=0.02, muon_wd=0.0, cwd=False, normuon=True, embed_lr=1e-2, lr=1e-3, wd=0.1)
    mu, ad = build_optimizers(m, a)
    mids = {id(p) for g in mu.param_groups for p in g["params"]}
    assert id(m.blocks[0].moe.fc) in mids and id(m.blocks[0].moe.gate.weight) not in mids
    assert sum(len(g["params"]) for o in (mu, ad) for g in o.param_groups) == len(list(m.parameters()))
    m.train(); m(x).float().square().mean().backward()
    mu.step()  # batched Muon + NorMuon on 3-D experts runs


def test_copy_head_normalised_causal_and_off_in_tst():
    for mode in ("self", "next"):
        torch.manual_seed(6)
        m = GPT(D, L, H, copy=mode, copy_dim=16).eval()
        for blk in m.blocks:
            torch.nn.init.normal_(blk.proj.weight, std=0.1); torch.nn.init.normal_(blk.out.weight, std=0.1)
        x = torch.randint(0, VOCAB, (2, 10))
        lp = m(x)
        assert lp.shape == (2, 10, VOCAB)
        assert torch.allclose(lp.exp().sum(-1), torch.ones(2, 10), atol=1e-4), "mixture must be a distribution"
        assert causal_ok(m), mode
        assert m(torch.randint(0, VOCAB, (2, 12)), group=4).shape == (2, 3, VOCAB), "copy head off in tst"
    base = GPT(D, L, H)
    m = GPT(D, L, H, copy="next", copy_dim=16)
    extra = 6 * (D + 2 * D * 16) + 12 * 16 * 16
    assert m.flops_per_position(16) - base.flops_per_position(16) == extra


def test_copy_modes_put_mass_on_the_right_tokens():
    """A large <copy> logit and a muted sink: all mass goes to the pointer. "self" copies the tokens at
    positions <= t, "next" the tokens right after positions < t."""
    torch.manual_seed(7)
    m = GPT(D, 1, H, copy="next", copy_dim=16).eval()
    with torch.no_grad():
        m.cp_sink.fill_(-30.0)
    x = torch.tensor([[5, 9, 7, 5, 11]])
    h = torch.randn(1, 5, D)
    logits = torch.zeros(1, 5, VOCAB + 1); logits[..., VOCAB] = 30.0
    p = m.copy_mix(h, logits, x)[0, 4].exp()
    assert abs(p[[9, 7, 5, 11]].sum().item() - 1) < 1e-3, "next: followers of taus 0..3"
    m.copy = "self"
    p = m.copy_mix(h, logits, x)[0, 4].exp()
    assert abs(p[[5, 9, 7, 11]].sum().item() - 1) < 1e-3, "self: tokens at taus 0..4"
    p0 = m.copy_mix(h, logits, x)[0, 0].exp()
    assert p0[5].item() > 0.999, "self at t=0 can only copy x_0"


def test_oe_default_mix_unchanged():
    """The refactored mix (1-a)*tok + a*mem equals the original (tok + K*mem)/(1+K)."""
    torch.manual_seed(8)
    m = GPT(D, L, H, oe=(1000, 3, 2)).eval()
    x = torch.randint(0, VOCAB, (2, 10))
    K = m.oe.k * (m.oe.n - 1)
    want = (m.tok(x) + m.oe(x)) / (1 + K)
    got = []
    h = m.blocks[0].register_forward_pre_hook(lambda mod, args: got.append(args[0]))
    m(x); h.remove()
    assert torch.allclose(got[0], want, atol=1e-6)


def test_oe_in_tst_pools_rows_causal_and_trains_tables():
    torch.manual_seed(9)
    oe = OverEncoder(D, 1000, 3, 2).eval()
    x = torch.randint(0, VOCAB, (2, 12))
    assert torch.allclose(oe(x, 4), oe(x).view(2, 3, 4, D).mean(2), atol=1e-6), "pool before project is exact"
    m = GPT(D, L, H, oe=(1000, 3, 2)).eval()
    m.oe_in_tst = True
    x2 = x.clone(); x2[:, 9] = (x2[:, 9] + 1) % VOCAB  # token in group 2
    o, o2 = m(x, group=4), m(x2, group=4)
    assert torch.allclose(o[:, :2], o2[:, :2], atol=1e-5) and not torch.allclose(o[:, 2], o2[:, 2]), "causal over groups"
    m.oe_in_tst = False
    off = m(x, group=4)
    m.oe_in_tst, m.oe_share = True, 0.0
    assert torch.allclose(m(x, group=4), off, atol=1e-6), "share 0 = tables off"
    m.oe_share = None
    m.train()
    tst_loss(m(x, group=4), x, 4).backward()
    assert m.oe.stash and all(r.grad is not None and r.grad.abs().sum() > 0 for _, _, r in m.oe.stash)


def test_oe_row_bias_correction_removes_late_first_touch_boost():
    torch.manual_seed(10)
    idx = torch.randint(0, VOCAB, (2, 6))
    steps = {}
    for bc in ("global", "row"):
        torch.manual_seed(11)
        oe = OverEncoder(D, 50, 2, 1, opt="rowrms", bc=bc).train()
        oe.t = 99  # as if 99 steps went by without touching these rows
        t0 = oe.table0.clone()
        oe(idx).square().sum().backward()
        g, u = oe.stash[0][2].grad.clone(), oe.stash[0][1]
        oe.step(1e-2)
        steps[bc] = ((t0[u] - oe.table0[u]) / (1e-2 * g / g.square().mean(1, keepdim=True).sqrt())).mean().item()
    assert abs(steps["row"] - 1) < 1e-3, steps                 # first touch: a unit-rms step
    assert abs(steps["global"] - (0.05 / (1 - 0.95 ** 100)) ** -0.5) < 1e-3, steps  # ~4.46x boost
    # lazy Adam with per-row counts equals a fresh Adam step on a row first touched late
    torch.manual_seed(12)
    oe = OverEncoder(D, 50, 2, 1, bc="row").train()
    oe.t = 99
    t0 = oe.table0.clone()
    oe(idx).square().sum().backward()
    g, u = oe.stash[0][2].grad.clone(), oe.stash[0][1]
    oe.step(1e-2)
    assert torch.allclose(t0[u] - oe.table0[u], 1e-2 * g / (g.abs() + 1e-10), atol=1e-6), "Adam step 1 = lr*sign(g)"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
