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


CELLS = {  # cell -> {lr label: run}
    "adamw": {"3e-3": seeds("base-50M"), "1.5e-3": final(R9 / "lr1.5e-3-adamw.jsonl") if (R9 / "lr1.5e-3-adamw.jsonl").exists() else None,
              "6e-3": final(R9 / "lr6e-3-adamw.jsonl") if (R9 / "lr6e-3-adamw.jsonl").exists() else None},
}
for cell, default in [("tst", R7 / "tst.jsonl"), ("seqwarm", R7 / "seqwarm.jsonl")]:
    CELLS[cell] = {"3e-3": final(default)}
    for lr in ("1.5e-3", "6e-3"):
        p = R9 / f"lr{lr}-{cell}.jsonl"
        CELLS[cell][lr] = final(p) if p.exists() else None
CELLS["muon"] = {"0.02": final(R7 / "muon.jsonl")}
for m in ("0.01", "0.04"):
    p = R9 / f"mlr{m}-muon.jsonl"
    CELLS["muon"][m] = final(p) if p.exists() else None
for cell in ("muon+tst", "muon+seqwarm"):
    CELLS[cell] = {}
    for m in ("0.01", "0.02", "0.04"):
        p = R9 / f"mlr{m}-{cell}.jsonl"
        CELLS[cell][m] = final(p) if p.exists() else None

# baseline curve [(flops, loss)]: single-seed budgets plus the 3-seed mean at 50M
pts = {final(p)[1]: final(p)[0] for p in R7.glob("base-*M.jsonl") if final(p)}
b50 = seeds("base-50M")
pts[b50[1]] = b50[0]
curve = sorted(pts.items())


def speedup(loss, flops):
    fb = flops_to_reach(curve, loss)
    return fb / flops if fb else float("nan")


best = {}
print(f"{'cell':<14}" + "".join(f"{lr:>10}" for lr in ("1.5e-3/0.01", "3e-3/0.02", "6e-3/0.04")) + f"{'best':>9}{'speedup':>9}")
for cell, runs in CELLS.items():
    labels = ["1.5e-3", "3e-3", "6e-3"] if cell in ("adamw", "tst", "seqwarm") else ["0.01", "0.02", "0.04"]
    vals = [runs.get(l) for l in labels]
    have = [(v[0], v[1], l) for v, l in zip(vals, labels) if v]
    if not have:
        continue
    loss, flops, lr = min(have)
    best[cell] = speedup(loss, flops)
    cells = "".join(f"{v[0]:>10.4f}" if v else f"{'-':>10}" for v in vals)
    print(f"{cell:<14}{cells}{lr:>9}{best[cell]:>8.2f}x")

print("\nAt each cell's best LR (speedup vs the default-LR baseline curve):")
base = best.get("adamw", 1.0)
for combo, a, b in [("muon+tst", "muon", "tst"), ("muon+seqwarm", "muon", "seqwarm")]:
    if all(k in best for k in (combo, a, b)):
        # parts relative to the tuned AdamW baseline, so a mistuned default baseline doesn't inflate them
        sa, sb, sc = best[a] / base, best[b] / base, best[combo] / base
        print(f"  {combo:<14} expected {sa * sb:5.2f}x  actual {sc:5.2f}x  actual/expected {sc / (sa * sb):5.2f}"
              f"   ({b} alone at best LR: {sb:.2f}x vs tuned AdamW)")
print("\nSynergy is real if tst/seqwarm alone stay ~1.0x at their best LR but actual/expected stays well above 1.")
