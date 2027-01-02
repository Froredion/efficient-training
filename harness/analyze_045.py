"""Experiment 045: MoE with and without the oe tables (recipe minus --oe), vs 044 (full recipe), d=384, 50M tokens.

    .venv/bin/python harness/analyze_045.py
"""
import json
from pathlib import Path

from compare2 import flops_to_reach

R = Path(__file__).resolve().parent.parent / "runs"


def fin(p):
    return next((json.loads(l) for l in open(p) if '"summary"' in l), None) if p.exists() else None


ADAMW = sorted((r["flops"], r["final_val_loss"]) for r in map(fin,
               [R / "036" / f"d384-adamw-{n}.jsonl" for n in ("12M", "25M", "50M", "100M", "200M")]
               + [R / "031/adamw-400M.jsonl", R / "031/adamw-800M.jsonl"]) if r)

print(f"{'base':<22}{'dense FFN':>10}{'MoE G=4':>10}{'MoE G=16':>10}{'  (loss; MoE as delta)'}")
for name, d, ref, g4, g16 in (("recipe (044)", "044", "recipe-ref", "recipe-moe-G4", "recipe-moe-G16"),
                              ("recipe - oe (045)", "045", "notab-ref", "notab-moe-G4", "notab-moe-G16")):
    rs = [fin(R / d / f"{n}.jsonl") for n in (ref, g4, g16)]
    if not rs[0]:
        print(f"{name:<22}pending"); continue
    base = rs[0]["final_val_loss"]
    cells = [f"{base:10.4f}"] + [f"{r['final_val_loss'] - base:+10.4f}" if r else "   pending" for r in rs[1:]]
    sp = [f"{flops_to_reach(ADAMW, r['final_val_loss']) / r['flops']:.2f}x" if r else "-" for r in rs]
    print(f"{name:<22}{''.join(cells)}   vs AdamW: {' / '.join(sp)}")
