"""Experiment 037: 4-gram over-encoding vs the 3-gram recipe, both on the 8-shard set (MacBook Pro, d=384).

    .venv/bin/python harness/analyze_037.py
"""
import json, statistics as st
from pathlib import Path

RR = Path(__file__).resolve().parent.parent / "runs"
R = RR / "037"


def losses(name):
    out = []
    for s in ("", "@s1", "@s2"):
        p = R / f"{name}{s}.jsonl"
        if p.exists():
            out += [json.loads(l)["final_val_loss"] for l in open(p) if '"summary"' in l]
    return out


ref = [json.loads(l)["final_val_loss"] for p in (RR / "033/repro-4m.jsonl", RR / "036/recipe-4m@s1.jsonl", RR / "036/recipe-4m@s2.jsonl") if p.exists() for l in open(p) if '"summary"' in l]
oe4 = losses("oe4gram")
for n, v in (("ref (3-gram)", ref), ("4-gram", oe4)):
    if v:
        print(f"{n:<14}{st.mean(v):.4f}" + (f" +- {st.stdev(v):.4f}" if len(v) > 1 else "") + f"  ({len(v)} seeds)")
if ref and oe4:
    print(f"delta {st.mean(oe4) - st.mean(ref):+.4f} nats (~{(st.mean(ref) - st.mean(oe4)) / 0.0111 * 0.05 + 1:.3f}x at 0.011 nats per 5%)")
