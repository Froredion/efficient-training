"""Experiment 016 analysis: each stacking lever's speedup, against the tuned AdamW curve at d=384
(010) and against the current stack (Muon+tst, 3 seeds from 009/013).

    .venv/bin/python harness/analyze_016.py
"""
import json, statistics as st
from pathlib import Path

from compare2 import flops_to_reach

R = Path(__file__).resolve().parent.parent / "runs"


def read(p):
    cfg = summ = None
    for line in open(p):
        r = json.loads(line)
        if r["type"] == "config":
            cfg = r
        elif r["type"] == "summary":
            summ = r
    return cfg, summ


def fin(p):
    s = read(p)[1]
    return (s["final_val_loss"], s["flops"]) if s else None


adamw = [fin(R / "010/lr7.5e-4-adamw.jsonl")] + [fin(R / f"010/tuned-base-50M@s{s}.jsonl") for s in (1, 2)]
curve = {fin(R / f"010/tuned-base-{n}.jsonl")[1]: fin(R / f"010/tuned-base-{n}.jsonl")[0] for n in ("12M", "25M", "100M")}
curve[adamw[0][1]] = st.mean(x[0] for x in adamw)
curve = sorted(curve.items())
stack = [fin(R / "009/mlr0.01-muon+tst.jsonl")] + [fin(R / f"013/mlr0.01-muon+tst@s{s}.jsonl") for s in (1, 2)]
sp = lambda loss, flops: flops_to_reach(curve, loss) / flops
s_stack = sp(st.mean(x[0] for x in stack), stack[0][1])
sd = st.stdev(x[0] for x in stack)

print(f"stack (muon+tst): {st.mean(x[0] for x in stack):.4f} +- {sd:.4f} (3 seeds), {s_stack:.2f}x vs tuned AdamW\n")
print(f"{'run':<22}{'loss':>8}{'d loss':>9}{'vs AdamW':>10}{'vs stack':>10}{'params':>9}")
rows = []
for p in sorted((R / "016").glob("*.jsonl")):
    cfg, s = read(p)
    if not s:
        continue
    seeds = sorted((R / "016").glob(p.stem.split("@")[0] + "@s*.jsonl"))
    if "@" in p.stem:
        continue
    losses = [s["final_val_loss"]] + [read(q)[1]["final_val_loss"] for q in seeds if read(q)[1]]
    loss = st.mean(losses)
    v = sp(loss, s["flops"])
    rows.append((v, p.stem, loss, len(losses), cfg["params"]))
for v, name, loss, n, params in sorted(rows, reverse=True):
    tag = f"{name}" + (f" ({n} seeds)" if n > 1 else "")
    print(f"{tag:<22}{loss:8.4f}{loss - st.mean(x[0] for x in stack):+9.4f}{v:9.2f}x{v / s_stack:9.3f}x{params / 1e6:8.1f}M")
print(f"\nseed sd of the stack is {sd:.4f} nats; single-seed differences under ~{2 * sd:.3f} are noise")
