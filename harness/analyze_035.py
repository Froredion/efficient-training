"""Experiment 035: fine-grained MoE (fixed router) vs the tuned dense AdamW curve at d=384 (026/029/031).

    .venv/bin/python harness/analyze_035.py
"""
import json
from pathlib import Path

from compare2 import flops_to_reach

R = Path(__file__).resolve().parent.parent / "runs"


def recs(p):
    return [json.loads(l) for l in open(p)] if p.exists() else []


def fin(p):
    return next((r for r in recs(p) if r["type"] == "summary"), None)


C384 = sorted((r["flops"], r["final_val_loss"]) for r in map(fin,
              [R / "026" / f"adamw-{n}.jsonl" for n in ("12M", "25M", "50M", "100M")]
              + [R / "029/adamw-200M.jsonl", R / "031/adamw-400M.jsonl", R / "031/adamw-800M.jsonl"]) if r)

print(f"{'cell':<22}{'loss':>8}{'vs AdamW':>10}{'max load':>10}{'dead':>7}")
print(f"{'dense AdamW 25M (026)':<22}{fin(R / '026/adamw-25M.jsonl')['final_val_loss']:8.4f}{1:9.2f}x")
for n in ("moe-G1", "moe-G4", "moe-G16", "moe-G64", "moe-G16-lr1.5e-3", "moe-G16-lr3.75e-4"):
    p = R / "035" / f"{n}.jsonl"
    s = fin(p)
    if not s:
        print(f"{n:<22}pending"); continue
    ev = [r for r in recs(p) if r["type"] == "eval" and "moe_max_load" in r][-1]
    print(f"{n:<22}{s['final_val_loss']:8.4f}{flops_to_reach(C384, s['final_val_loss']) / s['flops']:9.2f}x"
          f"{ev['moe_max_load']:10.2f}{ev['moe_dead']:7.3f}")
