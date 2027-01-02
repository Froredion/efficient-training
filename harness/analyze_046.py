"""Experiment 046: MoE (G=4) inside the recipe at d=256 / 384 / 576 -- the size trend of MoE's effect.

References: runs/033 (d=256, d=576, 3 seeds, MacBook Pro), runs/044 (d=384 pair, Mac mini).

    .venv/bin/python harness/analyze_046.py
"""
import json, statistics as st
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "runs"
SEEDS = ("", "@s1", "@s2")


def fin(p):
    return next((json.loads(l) for l in open(p) if '"summary"' in l), None) if p.exists() else None


def mean(paths):
    ls = [r["final_val_loss"] for r in map(fin, paths) if r]
    return (st.mean(ls), len(ls)) if ls else (None, 0)


rows = [("d=256", [R / "033" / f"d256-4m{s}.jsonl" for s in SEEDS], [R / "046" / f"d256-moe-G4{s}.jsonl" for s in SEEDS]),
        ("d=384", [R / "044/recipe-ref.jsonl"], [R / "044/recipe-moe-G4.jsonl"]),
        ("d=576", [R / "033" / f"d576-4m{s}.jsonl" for s in SEEDS], [R / "046" / f"d576-moe-G4{s}.jsonl" for s in SEEDS])]
print(f"{'size':<8}{'recipe':>9}{'n':>3}{'+MoE G=4':>10}{'n':>3}{'MoE delta':>11}")
for name, ref, moe in rows:
    (a, na), (b, nb) = mean(ref), mean(moe)
    d = f"{b - a:+11.4f}" if a is not None and b is not None else "    pending"
    fa = f"{a:9.4f}" if a is not None else "  pending"
    fb = f"{b:10.4f}" if b is not None else "   pending"
    print(f"{name:<8}{fa}{na:3d}{fb}{nb:3d}{d}")
