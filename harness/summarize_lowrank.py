"""Summarize probe_lowrank.py logs, averaged over seeds.

    .venv/bin/python harness/summarize_lowrank.py runs/003/lowrank-seed*.jsonl
"""
import json, sys
from collections import defaultdict
from statistics import mean

RANKS = [4, 8, 16, 32, 64]
GROUPS = ["all", "qkv", "proj", "fc", "out", "head", "embed", "norms"]


def main(paths):
    recs = defaultdict(list)
    big = None
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            if r["type"] == "config":
                big = r["big"]
            if r["type"] == "probe":
                recs[r["step"]].append(r)
    print(f"{len(paths)} seed(s); batch sizes 1x and {big}x\n")

    print("Minibatch noise eps (all params):")
    for s, rs in sorted(recs.items()):
        print(f"  step {s:5d}  1x {mean(r['eps_1x']['all'] for r in rs):.3f}   {big}x {mean(r[f'eps_{big}x']['all'] for r in rs):.3f}")

    for mode in ["oracle", "sketch"]:
        print(f"\nEnd-to-end low-rank backward, mode={mode}: noise inflation of the gradient (all params), 1x / {big}x batch")
        print("  " + " " * 11 + "".join(f"{'r' + str(r):>14}" for r in RANKS))
        for s, rs in sorted(recs.items()):
            cells = [f"{mean(x[f'{mode}@r{r}']['all']['infl_1x'] for x in rs):5.2f}/{mean(x[f'{mode}@r{r}']['all'][f'infl_{big}x'] for x in rs):5.2f}"
                     for r in RANKS]
            print(f"  step {s:5d}  " + "".join(f"{c:>14}" for c in cells))
        print(f"  relative error at {big}x, per parameter group, last step:")
        last = recs[max(recs)]
        for g in GROUPS:
            print(f"    {g:>6}: " + "  ".join(
                f"r{r}={mean(x[f'{mode}@r{r}'][g][f'err_{big}x'] for x in last):.2f}" for r in RANKS))

    print("\nRank of the error signal G (r90 / r99 of full), mean over blocks")
    for s, rs in sorted(recs.items()):
        print(f"  step {s:5d}")
        for kind in ["qkv", "proj", "fc", "gelu_out", "out", "resid"]:
            vals = [v for r in rs for k, v in r["ranks"].items()
                    if (k.startswith("resid.") if kind == "resid" else k.endswith("." + kind))]
            print(f"    {kind:>8}: r90 {mean(v['r90'] for v in vals):6.1f}  r99 {mean(v['r99'] for v in vals):6.1f}  of {vals[0]['full']}")
        h = [r["ranks"]["head"] for r in rs]
        print(f"    {'head':>8}: r90 {mean(v['r90'] for v in h):6.1f}  r99 {mean(v['r99'] for v in h):6.1f}  of {h[0]['full']}")


if __name__ == "__main__":
    main(sys.argv[1:])
