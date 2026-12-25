"""Experiment 009 analysis: is Muon x {tst, seqwarm} synergy or mistuning?

For each cell (adamw, tst, seqwarm, muon, muon+tst, muon+seqwarm), take the best final loss
over its LR sweep (007's default-LR runs included), convert it to a speedup against the
007 baseline curve, and compare each combination with the product of its parts, each at
its own best LR.

    .venv/bin/python harness/analyze_009.py
"""
import json, math, statistics
from pathlib import Path

from compare2 import flops_to_reach

ROOT = Path(__file__).resolve().parent.parent
R7, R9 = ROOT / "runs/007", ROOT / "runs/009"


def final(path):
    for line in open(path):
        r = json.loads(line)
        if r["type"] == "summary":
            return r["final_val_loss"], r["flops"]
    return None


def seeds(stem):
    vals = [final(p) for p in sorted(R7.glob(stem + "@s*.jsonl"))]
    vals = [v for v in vals if v]
    return (statistics.mean(v[0] for v in vals), vals[0][1]) if vals else None


# cell -> {lr label: (loss, flops)}; defaults from 007, sweeps from 009/010/012
CELLS = {"adamw": {"3e-3": seeds("base-50M")}, "tst": {"3e-3": final(R7 / "tst.jsonl")},
         "seqwarm": {"3e-3": final(R7 / "seqwarm.jsonl")}, "muon": {"0.02": final(R7 / "muon.jsonl")},
         "muon+tst": {}, "muon+seqwarm": {}}
for d in ("009", "010", "012"):
    for p in sorted((ROOT / "runs" / d).glob("*lr*-*.jsonl")):
        lr, cell = p.stem.removeprefix("m").removeprefix("lr").split("-", 1) if p.stem.startswith("mlr") \
            else p.stem[2:].rsplit("-", 1)   # mlr0.01-muon+tst / lr1.5e-3-tst
        if cell in CELLS and (v := final(p)):
            CELLS[cell][lr] = v


# baseline curve [(flops, loss)]: the tuned-LR curve from 010 (lr 7.5e-4) if present, else 007's default-LR one
def curve_from(d, stem):
    pts = {final(p)[1]: final(p)[0] for p in d.glob(f"{stem}-*M.jsonl") if final(p)}
    vals = [final(p) for p in d.glob(f"{stem}-50M@s*.jsonl") if final(p)]
    if vals:
        pts[vals[0][1]] = statistics.mean(v[0] for v in vals)
    return sorted(pts.items())


R10 = ROOT / "runs/010"
curve = curve_from(R10, "tuned-base") if list(R10.glob("tuned-base-*")) else curve_from(R7, "base")
print("baseline curve:", ", ".join(f"{f:.2e}:{l:.4f}" for f, l in curve))


def speedup(loss, flops):
    fb = flops_to_reach(curve, loss)
    return fb / flops if fb else float("nan")


best = {}
for cell, runs in CELLS.items():
    have = sorted(((v[0], v[1], l) for l, v in runs.items() if v), key=lambda x: float(x[2]))
    if not have:
        continue
    loss, flops, lr = min(have)
    best[cell] = speedup(loss, flops)
    print(f"{cell:<14}" + "  ".join(f"{l}:{v:.4f}" for v, _, l in have) + f"   best {lr}  {best[cell]:.2f}x")

print("\nAt each cell's best LR (speedup vs the default-LR baseline curve):")
base = 1.0 if list(R10.glob("tuned-base-*")) else best.get("adamw", 1.0)
for combo, a, b in [("muon+tst", "muon", "tst"), ("muon+seqwarm", "muon", "seqwarm")]:
    if all(k in best for k in (combo, a, b)):
        # parts relative to the tuned AdamW baseline, so a mistuned default baseline doesn't inflate them
        sa, sb, sc = best[a] / base, best[b] / base, best[combo] / base
        print(f"  {combo:<14} expected {sa * sb:5.2f}x  actual {sc:5.2f}x  actual/expected {sc / (sa * sb):5.2f}"
              f"   ({b} alone at best LR: {sb:.2f}x vs tuned AdamW)")
print("\nSynergy is real if tst/seqwarm alone stay ~1.0x at their best LR but actual/expected stays well above 1.")
