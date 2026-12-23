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
import argparse, json, math, statistics
from collections import defaultdict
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
    raw = defaultdict(list)  # "name@sN" files are seed replicates of "name"
    for f in sorted(Path(a.dir).glob("*.jsonl")):
        cfg, evals, summ = load(f)
        if summ:
            raw[f.stem.split("@")[0]].append((cfg, evals, summ))
    runs = {}
    for name, reps in raw.items():
        losses = [r[2]["final_val_loss"] for r in reps]
        runs[name] = {"loss": statistics.mean(losses), "sd": statistics.stdev(losses) if len(losses) > 1 else None,
                      "n": len(losses), "flops": statistics.mean(r[2]["flops"] for r in reps),
                      "tokens": reps[0][2]["tokens"], "seconds": statistics.mean(r[2]["seconds"] for r in reps),
                      "evals": reps[0][1]}
    bases = {k: v for k, v in runs.items() if k.startswith(a.base)}
    if len(bases) >= 2:
        curve = sorted((v["flops"], v["loss"]) for v in bases.values())
        note = f"baseline curve from {len(bases)} decayed runs (seed means where replicated)"
    else:
        (v,) = bases.values()
        curve = [(e["flops"], e["val_loss"]) for e in v["evals"]]
        note = "baseline curve from ONE run's evals (pre-decay points: speedups inflated)"
    print(note + "\n")
    print(f"{'run':<36}{'final loss':>11}{'seed sd':>9}{'n':>3}{'FLOPs':>11}{'speedup':>10}{'tokens':>13}")
    speed = {}
    for name, r in runs.items():
        fb = flops_to_reach(curve, r["loss"])
        sp = fb / r["flops"] if fb else None
        speed[name] = sp
        extrap = fb is not None and r["loss"] < min(l for _, l in curve)
        sps = (f"{sp:8.2f}x" + ("*" if extrap else " ")) if sp else "      n/a "
        sd = f"{r['sd']:.4f}" if r["sd"] is not None else "-"
        print(f"{name:<36}{r['loss']:>11.4f}{sd:>9}{r['n']:>3}{r['flops']:>11.2e}{sps:>10}{r['tokens']:>13,}")
    print("* = beyond the baseline curve, extrapolated (power law through its last two points)")
    combos = [n for n in runs if "+" in n]
    if combos:
        print("\ncombinations: expected (individual speedups multiplied) vs actual")
        for n in combos:
            parts = n.split("+")
            if all(speed.get(x) for x in parts) and speed.get(n):
                prod = math.prod(speed[x] for x in parts)
                print(f"  {n:<34} expected {prod:5.2f}x  actual {speed[n]:5.2f}x  "
                      f"actual/expected {speed[n] / prod:5.2f}  (interaction {math.log(speed[n] / prod):+.3f})")


if __name__ == "__main__":
    main()
