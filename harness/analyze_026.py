"""Experiment 026: wall-clock speedups on this Mac (M-series, MPS), d=384, against the AdamW curve re-timed alone.

Wall-clock speedup = seconds for the AdamW curve to reach the cell's mean loss (log-log interpolation,
extrapolated past 100M tokens) / the cell's mean seconds. Only cells timed with the Mac otherwise idle
(017 onward, and 026 itself) are listed. FLOP speedup uses the same curve's FLOPs.

    .venv/bin/python harness/analyze_026.py
"""
import json, statistics as st
from pathlib import Path

from compare2 import flops_to_reach

R = Path(__file__).resolve().parent.parent / "runs"
SEEDS = ("", "@s1", "@s2")


def load(p):
    cfg = summ = None
    for line in open(p):
        r = json.loads(line)
        cfg = r if r["type"] == "config" else cfg
        summ = r if r["type"] == "summary" else summ
    return (cfg, summ) if summ else None


base = [load(R / "026" / f"adamw-{n}.jsonl") for n in ("12M", "25M", "50M", "100M") if (R / "026" / f"adamw-{n}.jsonl").exists()]
base = [b for b in base if b]
if len(base) < 2:
    raise SystemExit("026 baseline incomplete")
t_curve = sorted((s["seconds"], s["final_val_loss"]) for _, s in base)
f_curve = sorted((s["flops"], s["final_val_loss"]) for _, s in base)
print("AdamW curve, timed alone:", [(round(t), l) for t, l in t_curve])
cells = {
    "Muon+tst (026)": [R / "026/muon-tst.jsonl"],
    "+ oe 262k (017)": [R / "017" / f"oe262144-stack{s}.jsonl" for s in SEEDS],
    "four-lever (019)": [R / "019" / f"all4{s}.jsonl" for s in SEEDS],
    "+ ve + oe 1M Adam (023)": [R / "023" / f"ve-oe1m{s}.jsonl" for s in SEEDS],
    "+ ve + oe 4M rowrms (024)": [R / "024" / f"rowrms-4m{s}.jsonl" for s in SEEDS],
}
print(f"{'cell':<27}{'loss':>8}{'FLOP x':>8}{'wall x':>8}{'secs':>7}{'dense':>8}{'tables':>8}")
for n, ps in cells.items():
    rs = [r for r in (load(p) for p in ps if p.exists()) if r]
    if not rs:
        continue
    L, secs = st.mean(s["final_val_loss"] for _, s in rs), st.mean(s["seconds"] for _, s in rs)
    c = rs[0][0]
    print(f"{n:<27}{L:8.4f}{flops_to_reach(f_curve, L) / rs[0][1]['flops']:7.2f}x"
          f"{flops_to_reach(t_curve, L) / secs:7.2f}x{secs:7.0f}{c['params'] / 1e6:7.1f}M"
          f"{c.get('oe_table_params', 0) / 1e6:7.0f}M")
