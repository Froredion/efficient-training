"""Experiment 038: CPLM copy-paste head on the 024 recipe (MacBook Pro, d=384, 8-shard set).

Reference = the same recipe on the same machine and data: runs/033/repro-4m + runs/036/recipe-4m@s1,@s2.
Speedup vs tuned AdamW uses the d=384 curve on the 8-shard set (runs/036) when present, else 026/029/031.

    .venv/bin/python harness/analyze_038.py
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


def runs(paths):
    return [r for r in map(fin, paths) if r]


clean = runs(R / "036" / f"d384-adamw-{n}.jsonl" for n in ("12M", "25M", "50M", "100M", "200M"))
base = clean + runs([R / "031/adamw-400M.jsonl", R / "031/adamw-800M.jsonl"]) if len(clean) >= 4 else runs(
    [R / "026" / f"adamw-{n}.jsonl" for n in ("12M", "25M", "50M", "100M")]
    + [R / "029/adamw-200M.jsonl", R / "031/adamw-400M.jsonl", R / "031/adamw-800M.jsonl"])
curve = sorted((b["flops"], b["final_val_loss"]) for b in base)
print("AdamW curve:", "8-shard (036)" if len(clean) >= 4 else "026/029/031", len(curve), "points")
ref = runs([R / "033/repro-4m.jsonl", R / "036/recipe-4m@s1.jsonl", R / "036/recipe-4m@s2.jsonl"])
rm = st.mean(r["final_val_loss"] for r in ref)
sp = lambda rs: flops_to_reach(curve, st.mean(r["final_val_loss"] for r in rs)) / rs[0]["flops"]
print(f"{'cell':<12}{'loss':>8}{'sd':>8}{'d vs ref':>10}{'vs AdamW':>10}{'on recipe':>11}  seeds")
print(f"{'recipe':<12}{rm:8.4f}{(st.stdev(r['final_val_loss'] for r in ref) if len(ref) > 1 else 0):8.4f}"
      f"{'':>10}{sp(ref):9.2f}x{1:10.3f}x  {len(ref)}")
for n in ("copy-next", "copy-self"):
    rs = runs(R / "038" / f"{n}{s}.jsonl" for s in ("", "@s1", "@s2"))
    if rs:
        m = st.mean(r["final_val_loss"] for r in rs)
        sd = st.stdev(r["final_val_loss"] for r in rs) if len(rs) > 1 else 0
        print(f"{n:<12}{m:8.4f}{sd:8.4f}{m - rm:+10.4f}{sp(rs):9.2f}x{sp(rs) / sp(ref):10.3f}x  {len(rs)}")
