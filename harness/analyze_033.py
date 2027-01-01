"""Experiment 033 (MacBook Pro): bigger oe tables at d=384 and 4M rows at d=576.

FLOP speedups against the AdamW envelope measured on the Mac mini (026/029/031 at d=384; 015/032 at d=576).
Reference cells from the Mac mini: 024 (d=384, 1M/2M/4M rows) and 025 (d=576, 2M rows).

    .venv/bin/python harness/analyze_033.py
"""
import json, statistics as st
from pathlib import Path

from compare2 import flops_to_reach

R = Path(__file__).resolve().parent.parent / "runs"
SEEDS = ("", "@s1", "@s2")


def fin(p):
    if not p.exists():
        return None
    for line in open(p):
        r = json.loads(line)
        if r["type"] == "summary":
            return r


def curve(paths):
    rs = [r for r in map(fin, paths) if r]
    return sorted((r["flops"], r["final_val_loss"]) for r in rs)


C384 = curve([R / "026" / f"adamw-{n}.jsonl" for n in ("12M", "25M", "50M", "100M")]
             + [R / "029/adamw-200M.jsonl", R / "031/adamw-400M.jsonl", R / "031/adamw-800M.jsonl"])
C576 = curve([R / "015" / f"d576-base-{b}.jsonl" for b in ("0.5x", "2x")] + [R / "015/d576-lr0.0005-adamw.jsonl",
             R / "032/d576-450M.jsonl"])


def show(name, rs, c):
    rs = [r for r in rs if r]
    if not rs:
        print(f"{name:<28}pending"); return
    L = st.mean(r["final_val_loss"] for r in rs)
    print(f"{name:<28}{L:8.4f}{flops_to_reach(c, L) / rs[0]['flops']:8.2f}x  {len(rs)} seed(s)")


print(f"{'cell':<28}{'loss':>8}{'vs AdamW':>9}")
show("d=384 4M (024, Mac mini)", [fin(R / "024" / f"rowrms-4m{s}.jsonl") for s in SEEDS], C384)
show("d=384 4M repro (MBP)", [fin(R / "033/repro-4m.jsonl")], C384)
show("d=384 8M (MBP)", [fin(R / "033/rows-8m.jsonl")], C384)
show("d=384 16M (MBP)", [fin(R / "033/rows-16m.jsonl")], C384)
show("d=576 2M (025, Mac mini)", [fin(R / "025" / f"d576-best{s}.jsonl") for s in SEEDS], C576)
show("d=576 2M (MBP)", [fin(R / "033/d576-2m.jsonl")], C576)
show("d=576 4M (MBP)", [fin(R / "033" / f"d576-4m{s}.jsonl") for s in SEEDS], C576)
show("d=576 8M (MBP)", [fin(R / "033/d576-8m.jsonl")], C576)
show("d=576 2M (MBP, 2-shard set)", [fin(R / "033/d576-2m-2shard.jsonl")], C576)
