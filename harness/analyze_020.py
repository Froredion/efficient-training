"""Experiment 020: leave-one-out of 019's four levers (d=384) and the all-four stack against size.

Speedups are against each size's tuned AdamW curve (010 for d=384, 015 for d=256/576).
"on oe stack" = over the Muon+tst+oe stack of the same size (017 / 018).

    .venv/bin/python harness/analyze_020.py
"""
import json, statistics as st
from pathlib import Path

from compare2 import flops_to_reach

R = Path(__file__).resolve().parent.parent / "runs"
SEEDS = ("", "@s1", "@s2")


def fin(p):
    if not p.exists():
        return None
    for line in open(p):
        r = json.loads(line)
        if r["type"] == "summary":
            return r["final_val_loss"], r["flops"]


def runs(paths):
    return [r for r in map(fin, paths) if r]


def curve(adamw, base):
    pts = {f: l for l, f in runs(base)}
    pts[adamw[0][1]] = st.mean(x[0] for x in adamw)
    return sorted(pts.items())


CURVES = {
    256: curve(runs(R / "015" / f"d256-lr0.00225-adamw{s}.jsonl" for s in SEEDS),
               [R / "015" / f"d256-base-{b}.jsonl" for b in ("0.5x", "2x")]),
    384: curve(runs([R / "010/lr7.5e-4-adamw.jsonl"] + [R / f"010/tuned-base-50M@s{s}.jsonl" for s in (1, 2)]),
               [R / f"010/tuned-base-{n}.jsonl" for n in ("12M", "25M", "100M")]),
    576: curve(runs(R / "015" / f"d576-lr0.0005-adamw{s}.jsonl" for s in SEEDS),
               [R / "015" / f"d576-base-{b}.jsonl" for b in ("0.5x", "2x")]),
}
OE = {256: runs(R / "018" / f"d256-oe262144-stack{s}.jsonl" for s in SEEDS),
      384: runs(R / "017" / f"oe262144-stack{s}.jsonl" for s in SEEDS),
      576: runs(R / "018" / f"d576-oe262144-stack{s}.jsonl" for s in SEEDS)}
ALL4 = {256: runs(R / "020" / f"d256-all4{s}.jsonl" for s in SEEDS),
        384: runs(R / "019" / f"all4{s}.jsonl" for s in SEEDS),
        576: runs(R / "020" / f"d576-all4{s}.jsonl" for s in SEEDS)}


def sp(d, rs):
    return flops_to_reach(CURVES[d], st.mean(x[0] for x in rs)) / rs[0][1]


def mean(rs):
    return st.mean(x[0] for x in rs)


print("A. leave-one-out at d=384 (all four = %.4f, %d seeds)" % (mean(ALL4[384]), len(ALL4[384])))
print(f"{'cell':<18}{'loss':>8}{'d vs all4':>11}{'vs AdamW':>10}{'on oe stack':>13}")
for n in ("no-vres", "no-pko", "no-x0", "no-normuon"):
    rs = runs([R / "020" / f"loo-{n}.jsonl"])
    if rs:
        print(f"{n:<18}{mean(rs):8.4f}{mean(rs) - mean(ALL4[384]):+11.4f}{sp(384, rs):9.2f}x"
              f"{sp(384, rs) / sp(384, OE[384]):12.3f}x")
print("\nB. against size")
print(f"{'size':<8}{'oe stack':>10}{'all four':>10}{'oe vs AdamW':>13}{'all4 vs AdamW':>15}{'on oe stack':>13}  seeds")
for d in (256, 384, 576):
    if OE[d] and ALL4[d]:
        print(f"d={d:<6}{mean(OE[d]):10.4f}{mean(ALL4[d]):10.4f}{sp(d, OE[d]):12.2f}x{sp(d, ALL4[d]):14.2f}x"
              f"{sp(d, ALL4[d]) / sp(d, OE[d]):12.3f}x  {len(ALL4[d])}")
    else:
        print(f"d={d}: pending")
