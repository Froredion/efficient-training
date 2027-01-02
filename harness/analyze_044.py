"""Experiment 043: the recipe with fine-grained MoE vs the recipe alone, d=384, 50M tokens, 8-shard set.

"vs AdamW": FLOPs the d=384 AdamW curve (8-shard: 036, 031) needs for the cell's loss / the cell's FLOPs.
"vs recipe": the same against the recipe's own curve (this run's recipe-ref at 50M, 040's 100M run at 3.3991),
i.e. the multiplier MoE adds inside the stack.

    .venv/bin/python harness/analyze_043.py
"""
import json
from pathlib import Path

from compare2 import flops_to_reach

R = Path(__file__).resolve().parent.parent / "runs"


def recs(p):
    return [json.loads(l) for l in open(p)] if p.exists() else []


def fin(p):
    return next((r for r in recs(p) if r["type"] == "summary"), None)


ADAMW = sorted((r["flops"], r["final_val_loss"]) for r in map(fin,
               [R / "036" / f"d384-adamw-{n}.jsonl" for n in ("12M", "25M", "50M", "100M", "200M")]
               + [R / "031/adamw-400M.jsonl", R / "031/adamw-800M.jsonl"]) if r)
ref = fin(R / "043/recipe-ref.jsonl")
RECIPE = sorted([(ref["flops"], ref["final_val_loss"]), (2 * ref["flops"], 3.3991)]) if ref else None


def x(curve, s):
    f = flops_to_reach(curve, s["final_val_loss"]) if curve else None
    return f"{f / s['flops']:9.2f}x" if f else "        -"


print(f"{'cell':<26}{'loss':>8}{'vs AdamW':>10}{'vs recipe':>10}{'max load':>10}")
for n in ("recipe-ref", "recipe-moe-G16", "recipe-moe-G4", "recipe-moe-G16-mlr0.02"):
    p = R / "043" / f"{n}.jsonl"
    s = fin(p)
    if not s:
        print(f"{n:<26}pending"); continue
    ev = [r for r in recs(p) if r["type"] == "eval"][-1]
    load = f"{ev['moe_max_load']:10.2f}" if "moe_max_load" in ev else ""
    print(f"{n:<26}{s['final_val_loss']:8.4f}{x(ADAMW, s)}{x(RECIPE, s)}{load}")
