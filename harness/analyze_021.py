"""Experiment 021: stacking batch 3 on the four-lever stack (d=384). Speedup vs the tuned AdamW curve (010).

    .venv/bin/python harness/analyze_021.py
"""
import json, statistics as st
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


a = [fin(R / "010/lr7.5e-4-adamw.jsonl")] + [fin(R / f"010/tuned-base-50M@s{s}.jsonl") for s in (1, 2)]
pts = {f: l for l, f in (fin(R / f"010/tuned-base-{n}.jsonl") for n in ("12M", "25M", "100M"))}
pts[a[0][1]] = st.mean(x[0] for x in a)
curve = sorted(pts.items())


def cell(paths):
    rs = [r for r in map(fin, paths) if r]
    if not rs:
        return None
    m = st.mean(x[0] for x in rs)
    return m, (st.stdev(x[0] for x in rs) if len(rs) > 1 else 0.0), flops_to_reach(curve, m) / rs[0][1], len(rs)


ref = cell(R / "019" / f"all4{s}.jsonl" for s in ("", "@s1", "@s2"))
print(f"four-lever stack: {ref[0]:.4f} +- {ref[1]:.4f} ({ref[3]} seeds), {ref[2]:.2f}x vs tuned AdamW\n")
print(f"{'cell':<10}{'loss':>8}{'sd':>8}{'d loss':>9}{'vs AdamW':>10}{'on stack':>10}  seeds")
rows = []
for n in ("ve2", "unet", "tail5", "tail10", "mlr0.005", "mlr0.02"):
    c = cell(R / "021" / f"{n}{s}.jsonl" for s in ("", "@s1", "@s2"))
    if c:
        rows.append((n, c))
for n, (m, sd, sp, k) in sorted(rows, key=lambda r: r[1][0]):
    print(f"{n:<10}{m:8.4f}{sd:8.4f}{m - ref[0]:+9.4f}{sp:9.2f}x{sp / ref[2]:9.3f}x  {k}")
print(f"\nstack seed sd {ref[1]:.4f}; single-seed differences under ~0.011 nats are noise")
