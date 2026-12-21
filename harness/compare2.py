"""Compute-at-equal-loss speedups for train2.py runs.

Baseline curve: the final (FLOPs, val loss) of every run whose name starts with
--base (fully decayed runs at several budgets, the proper method). With only
one such run, its own eval curve is used instead and flagged: those points are
pre-decay, so the baseline looks worse than it is and speedups are inflated.

Speedup of a run = FLOPs the baseline needs to reach the run's final loss
(log-log interpolation) / FLOPs the run used. Interaction of a pair A+B is
log S_AB - log S_A - log S_B (0 = multiply, < 0 = overlap).

    .venv/bin/python harness/compare2.py runs/004
"""
import argparse, json, math
from pathlib import Path


def load(path):
    evals, summ, cfg = [], None, None
    for line in open(path):
        r = json.loads(line)
        if r["type"] == "eval":
            evals.append(r)
        elif r["type"] == "summary":
            summ = r
        elif r["type"] == "config":
            cfg = r
    return cfg, evals, summ


def flops_to_reach(curve, loss):
    """curve: [(flops, loss)] sorted by flops, loss decreasing. Log-log interpolation; None if out of range."""
    pts = [(f, l) for f, l in curve if f > 0]
    for (f0, l0), (f1, l1) in zip(pts, pts[1:]):
        if l1 <= loss <= l0:
            if l0 == l1:
                return f0
            t = (math.log(l0) - math.log(loss)) / (math.log(l0) - math.log(l1))
            return math.exp(math.log(f0) + t * (math.log(f1) - math.log(f0)))
    # beyond the curve: extrapolate the power law through the last two points (flagged by caller)
    (f0, l0), (f1, l1) = pts[-2], pts[-1]
    if loss < l1 and l1 < l0:
        slope = (math.log(l1) - math.log(l0)) / (math.log(f1) - math.log(f0))
        return math.exp(math.log(f1) + (math.log(loss) - math.log(l1)) / slope)
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    p.add_argument("--base", default="base")
    a = p.parse_args()
    runs = {}
    for f in sorted(Path(a.dir).glob("*.jsonl")):
        cfg, evals, summ = load(f)
        if summ:
            runs[f.stem] = (cfg, evals, summ)
    bases = {k: v for k, v in runs.items() if k.startswith(a.base)}
    if len(bases) >= 2:
        curve = sorted((v[2]["flops"], v[2]["final_val_loss"]) for v in bases.values())
        note = f"baseline curve from {len(bases)} decayed runs"
    else:
        (_, evals, _), = bases.values()
        curve = [(e["flops"], e["val_loss"]) for e in evals]
        note = "baseline curve from ONE run's evals (pre-decay points: speedups inflated)"
    print(note + "\n")
    print(f"{'run':<24}{'final loss':>11}{'FLOPs':>11}{'speedup':>9}{'tokens':>12}{'seconds':>9}")
    speed = {}
    for name, (cfg, evals, s) in runs.items():
        fb = flops_to_reach(curve, s["final_val_loss"])
        sp = fb / s["flops"] if fb else None
        speed[name] = sp
        extrap = fb is not None and s["final_val_loss"] < min(l for _, l in curve)
        sps = (f"{sp:7.2f}x" + ("*" if extrap else " ")) if sp else "     n/a "
        print(f"{name:<24}{s['final_val_loss']:>11.4f}{s['flops']:>11.2e}{sps:>9}{s['tokens']:>12,}{s['seconds']:>9.0f}")
    print("* = beyond the baseline curve, extrapolated (power law through its last two points)")
    pairs = [n for n in runs if "+" in n]
    if pairs:
        print("\ninteraction (log S_AB - log S_A - log S_B; 0 = multiply, <0 = overlap)")
        for n in pairs:
            parts = n.split("+")
            if all(speed.get(x) for x in parts) and speed.get(n):
                inter = math.log(speed[n]) - sum(math.log(speed[x]) for x in parts)
                prod = math.prod(speed[x] for x in parts)
                print(f"  {n:<22} product {prod:5.2f}x  actual {speed[n]:5.2f}x  interaction {inter:+.3f}")


if __name__ == "__main__":
    main()
