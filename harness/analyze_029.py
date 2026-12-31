"""Experiment 029: the 024 recipe at 50M vs 100M tokens (d=384), against the AdamW curve 12M-200M
(026 re-timed alone, plus 029's 200M point). FLOP and wall-clock speedups.

    .venv/bin/python harness/analyze_029.py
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
            return r


base = [fin(R / "026" / f"adamw-{n}.jsonl") for n in ("12M", "25M", "50M", "100M")] + [fin(R / "029/adamw-200M.jsonl")]
base = [b for b in base if b]
fc = sorted((b["flops"], b["final_val_loss"]) for b in base)
tc = sorted((b["seconds"], b["final_val_loss"]) for b in base)
base += [b for b in [fin(R / "030/adamw-400M.jsonl")] if b]
fc = sorted((b["flops"], b["final_val_loss"]) for b in base)
tc = sorted((b["seconds"], b["final_val_loss"]) for b in base)
print("AdamW curve:", [(f"{b['tokens'] / 1e6:.0f}M", b["final_val_loss"], round(b["seconds"])) for b in base])
cells = {"recipe 50M (024, 3 seeds)": [fin(R / "024" / f"rowrms-4m{s}.jsonl") for s in ("", "@s1", "@s2")],
         "recipe 100M (029)": [fin(R / "029/recipe-100M.jsonl")]}
print(f"{'cell':<27}{'loss':>8}{'FLOP x':>8}{'wall x':>8}")
for n, rs in cells.items():
    rs = [r for r in rs if r]
    if not rs:
        print(f"{n}: pending"); continue
    L = st.mean(r["final_val_loss"] for r in rs)
    print(f"{n:<27}{L:8.4f}{flops_to_reach(fc, L) / rs[0]['flops']:7.2f}x"
          f"{flops_to_reach(tc, L) / st.mean(r['seconds'] for r in rs):7.2f}x")
