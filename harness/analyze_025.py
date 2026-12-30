"""Experiment 025: the 024 recipe (four levers + ve + rowrms oe tables) against size.

Speedups are against each size's tuned AdamW curve (010 for d=384, 015 for d=256/576).
"on four" = over the four-lever stack of the same size (019 / 020).

    .venv/bin/python harness/analyze_025.py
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


BEST = {256: runs(R / "025" / f"d256-best{s}.jsonl" for s in SEEDS),
        384: runs(R / "024" / f"rowrms-4m{s}.jsonl" for s in SEEDS),
        576: runs(R / "025" / f"d576-best{s}.jsonl" for s in SEEDS)}
ROWS = {256: "4M", 384: "4M", 576: "2M"}
print(f"{'size':<8}{'rows':>5}{'four-lever':>12}{'best':>9}{'four vs AdamW':>15}{'best vs AdamW':>15}{'on four':>9}  seeds")
for d in (256, 384, 576):
    if BEST[d]:
        print(f"d={d:<6}{ROWS[d]:>5}{mean(ALL4[d]):12.4f}{mean(BEST[d]):9.4f}{sp(d, ALL4[d]):14.2f}x"
              f"{sp(d, BEST[d]):14.2f}x{sp(d, BEST[d]) / sp(d, ALL4[d]):8.3f}x  {len(BEST[d])}")
    else:
        print(f"d={d}: pending")
