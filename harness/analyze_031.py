"""Experiment 031: the 024 recipe at 50M / 100M / 200M tokens (d=384) against tuned AdamW out to 800M.

AdamW curve: 026 (12M-100M) and 029 (200M) on the 2-shard set (under one pass), then 031's 400M and 800M
on the 8-shard set. 030's 400M point (2-shard set, ~1.7 passes) is reported separately, not used.

    .venv/bin/python harness/analyze_031.py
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


base = [fin(R / "026" / f"adamw-{n}.jsonl") for n in ("12M", "25M", "50M", "100M")]
base += [fin(R / "029/adamw-200M.jsonl"), fin(R / "031/adamw-400M.jsonl"), fin(R / "031/adamw-800M.jsonl")]
base = [b for b in base if b]
fc = sorted((b["flops"], b["final_val_loss"]) for b in base)
tc = sorted((b["seconds"], b["final_val_loss"]) for b in base)
print("AdamW curve:", [(f"{b['tokens'] / 1e6:.0f}M", b["final_val_loss"], round(b["seconds"])) for b in base])
old, new = fin(R / "030/adamw-400M.jsonl"), fin(R / "031/adamw-400M.jsonl")
if old and new:
    print(f"AdamW 400M: 2-shard set (1.7 passes) {old['final_val_loss']:.4f}, 8-shard set {new['final_val_loss']:.4f}"
          f" -> repetition cost {old['final_val_loss'] - new['final_val_loss']:+.4f}")
top = max(b["final_val_loss"] for b in base), min(b["final_val_loss"] for b in base)
cells = {"recipe 50M (024, 3 seeds)": [fin(R / "024" / f"rowrms-4m{s}.jsonl") for s in ("", "@s1", "@s2")],
         "recipe 100M (029)": [fin(R / "029/recipe-100M.jsonl")],
         "recipe 200M (031)": [fin(R / "031/recipe-200M.jsonl")]}
print(f"{'cell':<27}{'loss':>8}{'FLOP x':>8}{'wall x':>8}  ")
for n, rs in cells.items():
    rs = [r for r in rs if r]
    if not rs:
        print(f"{n}: pending"); continue
    L = st.mean(r["final_val_loss"] for r in rs)
    note = "measured" if L >= top[1] else "extrapolated past the last AdamW point"
    print(f"{n:<27}{L:8.4f}{flops_to_reach(fc, L) / rs[0]['flops']:7.2f}x"
          f"{flops_to_reach(tc, L) / st.mean(r['seconds'] for r in rs):7.2f}x  {note}")
