"""Experiment 014 analysis: top-k MLP activation cap vs the tuned AdamW curve (010), and on Muon.

    .venv/bin/python harness/analyze_014.py
"""
import json, statistics
from pathlib import Path

from compare2 import flops_to_reach

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "runs"


def load(p):
    rs = [json.loads(l) for l in open(p)]
    s = next((r for r in rs if r["type"] == "summary"), None)
    act = [r["mlp_active"] for r in rs if r["type"] == "eval" and r.get("mlp_active") is not None]
    return (s["final_val_loss"], s["flops"], act[-1] if act else None) if s else None


def final(p):
    v = load(p)
    return v[:2] if v else None


# tuned baseline curve: 12M/25M/100M + mean of 50M seeds (as in analyze_009)
pts = {final(p)[1]: final(p)[0] for p in (R / "010").glob("tuned-base-*M.jsonl")}
s50 = [final(p) for p in (R / "010").glob("tuned-base-50M@s*.jsonl")]
pts[s50[0][1]] = statistics.mean(v[0] for v in s50)
curve = sorted(pts.items())
sp = lambda loss, flops: flops_to_reach(curve, loss) / flops


def cell(paths):
    vals = [load(p) for p in paths if p.exists() and load(p)]
    ls = [v[0] for v in vals]
    m = statistics.mean(ls)
    sd = statistics.stdev(ls) if len(ls) > 1 else float("nan")
    return m, sd, len(ls), vals[0][1], vals[0][2]


rows = {
    "adamw (010 seeds + 014 rerun)": [R / "010" / f"tuned-base-50M@s{s}.jsonl" for s in range(3)] + [R / "014/base_lr7.5e-4.jsonl"],
    "muon 0.005": [R / "012/mlr0.005-muon.jsonl"] + [R / "013" / f"mlr0.005-muon@s{s}.jsonl" for s in (1, 2)],
}
for p in sorted((R / "014").glob("k*.jsonl")):
    if "@s" not in p.stem:
        seeds = [p] + sorted((R / "014").glob(p.stem + "@s*.jsonl"))
        rows[p.stem] = seeds

print(f"{'run':<32}{'n':>2}  {'loss':>7} {'sd':>6}  {'speedup':>7}  {'mlp_active':>10}")
res = {}
for name, paths in rows.items():
    m, sd, n, fl, act = cell(paths)
    res[name] = (m, sd, n, sp(m, fl))
    print(f"{name:<32}{n:>2}  {m:7.4f} {sd:6.4f}  {res[name][3]:6.2f}x  {act if act is not None else '':>10}")

a, k = res["adamw (010 seeds + 014 rerun)"], res["k0.25_lr7.5e-4"]
mu, km = res["muon 0.005"], res["k0.25_mlr0.005"]
print(f"\ntop-k 25% vs AdamW: {k[3] / a[3]:.3f}x  (loss diff {k[0] - a[0]:+.4f})")
print(f"top-k 25% on Muon vs Muon: {km[3] / mu[3]:.3f}x  (loss diff {km[0] - mu[0]:+.4f})")
