"""Experiments 036 + 040: headline cells on the 8-shard set (MacBook Pro), against the best-size AdamW envelope.

Envelope: all AdamW runs at d=256 (015), d=384 (026/029/031) and d=576 (015/032), taking for each loss the
fewest FLOPs any size needs (each size's curve interpolated log-log, then the minimum). AdamW's own
repetition cost on the 2-shard set is small (031: 0.009 nats at 1.7 passes).

    .venv/bin/python harness/analyze_040.py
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
    return sorted((r["flops"], r["final_val_loss"]) for r in map(fin, paths) if r)


CURVES = {  # 8-shard AdamW runs wherever they exist (036, 031, 032, 042); d=256 below 44M from 015 (2-shard,
            # <0.2 passes, negligible repetition)
    256: curve([R / "015" / f"d256-base-{b}.jsonl" for b in ("0.5x", "2x")] + [R / "015/d256-lr0.00225-adamw.jsonl"]
               + [R / "042/d256-adamw-88M.jsonl", R / "042/d256-adamw-176M.jsonl"]),
    384: curve([R / "036" / f"d384-adamw-{n}.jsonl" for n in ("12M", "25M", "50M", "100M", "200M")]
               + [R / "031/adamw-400M.jsonl", R / "031/adamw-800M.jsonl"]),
    576: curve([R / "036" / f"d576-adamw-{n}.jsonl" for n in ("56M", "112M", "225M")] + [R / "032/d576-450M.jsonl"]),
    768: curve([R / "043" / f"d768-lr{lr}-{n}.jsonl" for n in ("100M", "200M", "400M")])
        if (lr := (R / "043/BEST.txt").read_text().split()[-1] if (R / "043/BEST.txt").exists() else None) else [],
}


def envelope(L):
    """Fewest FLOPs any AdamW size needs for loss L; a size counts only if L is inside its measured range."""
    best = None
    for d, c in CURVES.items():
        if c and min(l for _, l in c) <= L <= max(l for _, l in c):
            f = flops_to_reach(c, L)
            best = f if best is None or f < best else best
    return best


def show(name, rs, d):
    rs = [r for r in rs if r]
    if not rs:
        print(f"{name:<30}pending"); return
    L = st.mean(r["final_val_loss"] for r in rs)
    sd = st.stdev(r["final_val_loss"] for r in rs) if len(rs) > 1 else 0.0
    e, own = envelope(L), flops_to_reach(CURVES[d], L)
    env = f"{e / rs[0]['flops']:8.2f}x" if e else "  beyond"
    print(f"{name:<30}{L:8.4f}{sd:8.4f}{env}{own / rs[0]['flops']:10.2f}x  {len(rs)}")


print(f"{'cell (8-shard set)':<30}{'loss':>8}{'sd':>8}{'envelope':>9}{'same size':>11}  seeds")
show("d=256 recipe", [fin(R / "033" / f"d256-4m{s}.jsonl") for s in SEEDS], 256)
show("d=384 recipe", [fin(R / "033/repro-4m.jsonl"), fin(R / "036/recipe-4m@s1.jsonl"), fin(R / "036/recipe-4m@s2.jsonl")], 384)
show("d=384 recipe, 100M tokens", [fin(R / "033/recipe-100M.jsonl")], 384)
show("d=384 recipe, 200M tokens (031)", [fin(R / "031/recipe-200M.jsonl")], 384)
show("d=384 recipe, 100M, 2-shard (029)", [fin(R / "029/recipe-100M.jsonl")], 384)
show("d=576 recipe", [fin(R / "033" / f"d576-4m{s}.jsonl") for s in SEEDS], 576)
