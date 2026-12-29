"""Experiment 015 analysis: Muon, tst and their interaction against model size.

For each width (d=256 and d=576 from runs/015; d=384 from 010/012/013) take every cell at its
best LR, average its seeds, convert to a speedup against that size's tuned AdamW curve, and report
muon+tst / (muon * tst) with a seed bootstrap CI. Sizes missing runs are skipped.

    .venv/bin/python harness/analyze_015.py
"""
import json, random, statistics as st
from pathlib import Path

from compare2 import flops_to_reach

R = Path(__file__).resolve().parent.parent / "runs"


def fin(p):
    if not p.exists():
        return None
    for line in open(p):
        r = json.loads(line)
        if r["type"] == "summary":
            return r["final_val_loss"], r["flops"]
    return None


def best_lr(pre, cell):
    have = {p.name: fin(p) for p in (R / "015").glob(f"{pre}-lr*-{cell}.jsonl")}
    have = {k: v for k, v in have.items() if v}
    if not have:
        return None
    return min(have, key=lambda k: have[k][0]).split("-lr")[1].rsplit("-" + cell, 1)[0]


def cells_015(d):
    pre, out = f"d{d}", {}
    lrs = {c: best_lr(pre, c) for c in ("adamw", "muon", "tst", "muon+tst")}
    for c, lr in lrs.items():
        if lr:
            runs = [fin(R / "015" / f"{pre}-lr{lr}-{c}{s}.jsonl") for s in ("", "@s1", "@s2")]
            out[c] = [r for r in runs if r]
    if "adamw" not in out:
        return None, None
    pts = {f: l for l, f in (fin(R / "015" / f"{pre}-base-{b}.jsonl") or (None, None)
                             for b in ("0.5x", "2x")) if f}
    pts[out["adamw"][0][1]] = st.mean(x[0] for x in out["adamw"])
    return sorted(pts.items()), out


def cells_384():
    a = [fin(R / "010/lr7.5e-4-adamw.jsonl")] + [fin(R / f"010/tuned-base-50M@s{s}.jsonl") for s in (1, 2)]
    pts = {fin(R / f"010/tuned-base-{n}.jsonl")[1]: fin(R / f"010/tuned-base-{n}.jsonl")[0] for n in ("12M", "25M", "100M")}
    pts[a[0][1]] = st.mean(x[0] for x in a)
    out = {"adamw": a,
           "muon": [fin(R / "012/mlr0.005-muon.jsonl")] + [fin(R / f"013/mlr0.005-muon@s{s}.jsonl") for s in (1, 2)],
           "tst": [fin(R / "012/lr7.5e-4-tst.jsonl")] + [fin(R / f"013/lr7.5e-4-tst@s{s}.jsonl") for s in (1, 2)],
           "muon+tst": [fin(R / "009/mlr0.01-muon+tst.jsonl")] + [fin(R / f"013/mlr0.01-muon+tst@s{s}.jsonl") for s in (1, 2)]}
    return sorted(pts.items()), {k: [r for r in v if r] for k, v in out.items()}


def speedups(curve, cells):
    return {c: flops_to_reach(curve, st.mean(x[0] for x in v)) / v[0][1] for c, v in cells.items()}


print(f"{'size':<16}{'muon':>7}{'tst':>7}{'muon+tst':>10}{'act/exp':>9}   95% CI      seeds (m/t/mt)")
for d, (curve, cells) in [(256, cells_015(256)), (384, cells_384()), (576, cells_015(576))]:
    if not cells or not all(k in cells for k in ("muon", "tst", "muon+tst")) or len(curve) < 2:
        print(f"d={d}: incomplete")
        continue
    sp = speedups(curve, cells)
    ratio = lambda s: s["muon+tst"] / (s["muon"] * s["tst"])
    random.seed(0)
    bs = sorted(ratio(speedups(curve, {k: [random.choice(v) for _ in v] for k, v in cells.items()}))
                for _ in range(5000))
    print(f"d={d:<4}{d * d * 72 / 1e6:5.1f}M   {sp['muon']:6.2f}x{sp['tst']:6.2f}x{sp['muon+tst']:9.2f}x"
          f"{ratio(sp):9.3f}   {bs[125]:.3f}-{bs[4875]:.3f}   "
          + "/".join(str(len(cells[k])) for k in ("muon", "tst", "muon+tst")))
