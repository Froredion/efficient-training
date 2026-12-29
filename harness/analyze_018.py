"""Experiments 017 + 018: over-encoding (--oe 262144,3,4) on top of Muon+tst, against model size.

d=384 from runs/017 (stack from 009/013), d=256 and d=576 from runs/018 (stack and tuned AdamW curve
from runs/015). Speedup is FLOPs for the tuned AdamW curve of that size to reach the cell's mean loss,
divided by the cell's FLOPs. "on stack" = speedup / Muon+tst speedup at the same size.

    .venv/bin/python harness/analyze_018.py
"""
import json, random, statistics as st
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
    return None


def runs(paths):
    return [r for r in map(fin, paths) if r]


def curve_015(d, lr):
    a = runs(R / "015" / f"d{d}-lr{lr}-adamw{s}.jsonl" for s in SEEDS)
    pts = {f: l for l, f in runs(R / "015" / f"d{d}-base-{b}.jsonl" for b in ("0.5x", "2x"))}
    pts[a[0][1]] = st.mean(x[0] for x in a)
    return sorted(pts.items())


def curve_384():
    a = runs([R / "010/lr7.5e-4-adamw.jsonl"] + [R / f"010/tuned-base-50M@s{s}.jsonl" for s in (1, 2)])
    pts = {f: l for l, f in runs(R / f"010/tuned-base-{n}.jsonl" for n in ("12M", "25M", "100M"))}
    pts[a[0][1]] = st.mean(x[0] for x in a)
    return sorted(pts.items())


SIZES = {
    256: (curve_015(256, "0.00225"),
          runs(R / "015" / f"d256-lr0.005-muon+tst{s}.jsonl" for s in SEEDS),
          runs(R / "018" / f"d256-oe262144-stack{s}.jsonl" for s in SEEDS)),
    384: (curve_384(),
          runs([R / "009/mlr0.01-muon+tst.jsonl"] + [R / f"013/mlr0.01-muon+tst@s{s}.jsonl" for s in (1, 2)]),
          runs(R / "017" / f"oe262144-stack{s}.jsonl" for s in SEEDS)),
    576: (curve_015(576, "0.0005"),
          runs(R / "015" / f"d576-lr0.01-muon+tst{s}.jsonl" for s in SEEDS),
          runs(R / "018" / f"d576-oe262144-stack{s}.jsonl" for s in SEEDS)),
}


def sp(curve, rs):
    return flops_to_reach(curve, st.mean(x[0] for x in rs)) / rs[0][1]


print(f"{'size':<7}{'stack loss':>11}{'+oe loss':>10}{'stack':>8}{'+oe':>8}{'on stack':>10}   95% CI     seeds")
for d, (curve, stack, oe) in SIZES.items():
    if not stack or not oe:
        print(f"d={d}: incomplete")
        continue
    random.seed(0)
    bs = sorted(sp(curve, [random.choice(oe) for _ in oe]) / sp(curve, [random.choice(stack) for _ in stack])
                for _ in range(5000))
    s0, s1 = sp(curve, stack), sp(curve, oe)
    print(f"d={d:<5}{st.mean(x[0] for x in stack):11.4f}{st.mean(x[0] for x in oe):10.4f}"
          f"{s0:7.2f}x{s1:7.2f}x{s1 / s0:9.2f}x   {bs[125]:.2f}-{bs[4875]:.2f}   {len(stack)}/{len(oe)}")
