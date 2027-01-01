"""Experiment 041 (MacBook Pro): how the oe tables are trained (rare-row step size; tables during tst).

Deltas are against the same-machine, same-data recipe (runs/033/repro-4m, runs/036/recipe-4m@s1,@s2;
8M rows: runs/033/rows-8m). FLOP speedups use the d=384 AdamW curve, as in scoreboard.py.

    .venv/bin/python harness/analyze_041.py
"""
import json, statistics as st
from pathlib import Path

from compare2 import flops_to_reach
from scoreboard import C384, curve

R = Path(__file__).resolve().parent.parent / "runs"
CELLS = ["bc-row", "tst-on", "b2-0.99", "b2-0.9", "lr-0.005", "lr-0.02", "tst-on-ramp", "tst-on-40", "tst-on-8m"]


def fin(p):
    if p.exists():
        for line in open(p):
            r = json.loads(line)
            if r["type"] == "summary":
                return r


def seeds(base):
    return [r for r in (fin(base.with_name(base.name + s + ".jsonl")) for s in ("", "@s1", "@s2")) if r]


c384, _ = curve(C384, 0.0)
ref4 = [r for r in [fin(R / "033/repro-4m.jsonl"), fin(R / "036/recipe-4m@s1.jsonl"), fin(R / "036/recipe-4m@s2.jsonl")] if r]
ref8 = [r for r in [fin(R / "033/rows-8m.jsonl")] if r]
L4, L8 = (st.mean(r["final_val_loss"] for r in rs) if rs else None for rs in (ref4, ref8))
if L4 is None:
    raise SystemExit("reference runs not found (run this on the MacBook Pro, where runs/033 and runs/036 live)")
print(f"references: 4M {L4:.4f} ({len(ref4)} seeds)" + (f", 8M {L8:.4f} ({len(ref8)} seed)" if L8 else ""))
print(f"{'cell':<14}{'loss':>8}{'sd':>8}{'n':>3}{'delta':>9}{'vs AdamW':>10}")
for c in CELLS:
    rs = seeds(R / "041" / c)
    if not rs:
        print(f"{c:<14}{'pending':>8}"); continue
    L = st.mean(r["final_val_loss"] for r in rs)
    sd = f"{st.stdev(r['final_val_loss'] for r in rs):.4f}" if len(rs) > 1 else "-"
    ref = L8 if c.endswith("8m") else L4
    sp = flops_to_reach(c384, L) / st.mean(r["flops"] for r in rs)
    print(f"{c:<14}{L:8.4f}{sd:>8}{len(rs):>3}{L - ref:+9.4f}{sp:9.2f}x")
print("\ndelta <= -0.006 at one seed earns seeds 1-2; keep at >= 1.05x (about -0.011) over 3 seeds")
