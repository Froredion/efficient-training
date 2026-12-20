"""Summarize probe_backward.py logs: average over seeds and over blocks, per layer type and step.

    .venv/bin/python harness/summarize_probe.py runs/002/probe-seed*.jsonl
"""
import json, sys
from collections import defaultdict
from statistics import mean

FRACS = [0.5, 0.25, 0.125, 0.0625]


def kind(name):
    return name.split(".")[-1]  # qkv / proj / fc / out / head


def main(paths):
    timings = []
    acc = defaultdict(lambda: defaultdict(list))  # (step, kind) -> metric -> values
    losses = defaultdict(list)
    for path in paths:
        for line in open(path):
            r = json.loads(line)
            if r["type"] == "timing":
                timings.append(r)
            if r["type"] != "probe":
                continue
            losses[r["step"]].append(r["loss"])
            for name, m in r["layers"].items():
                d = acc[(r["step"], kind(name))]
                for k, v in m.items():
                    if isinstance(v, dict):
                        d[k].append(v["inflation"])
                    else:
                        d[k].append(v)

    print(f"{len(paths)} seed(s)")
    if timings:
        print(f"forward {mean(t['forward_ms'] for t in timings):.1f} ms, "
              f"backward {mean(t['backward_ms'] for t in timings):.1f} ms, "
              f"backward share {mean(t['backward_share'] for t in timings):.0%}\n")

    steps = sorted({s for s, _ in acc})
    kinds = ["qkv", "proj", "fc", "out", "head"]
    print("Noise inflation from computing dW on a fraction of tokens (1.00 = free, 1.41 = doubles variance)")
    for f in FRACS:
        print(f"\n  keep {f:.4g} of tokens   " + "  ".join(f"{k:>17}" for k in kinds))
        for s in steps:
            row = []
            for k in kinds:
                d = acc[(s, k)]
                row.append(f"{mean(d[f'uniform@{f}']):5.2f}/{mean(d[f'imp@{f}']):5.2f}/{mean(d[f'topk@{f}']):5.2f}")
            print(f"  step {s:5d} loss {mean(losses[s]):.2f}  " + "  ".join(f"{x:>17}" for x in row))
    print("  (each cell: uniform / importance / top-k)")

    print("\nToken concentration: fraction of tokens holding 50% / 90% of sum ||g_t||*||x_t||")
    print("  " + " " * 11 + "  ".join(f"{k:>13}" for k in kinds))
    for s in steps:
        print(f"  step {s:5d}  " + "  ".join(
            f"{mean(acc[(s, k)]['frac_tokens_50']):5.3f}/{mean(acc[(s, k)]['frac_tokens_90']):5.3f}" for k in kinds))

    print("\nLow rank of single-batch dW: stable rank | energy in top 4 / top 16 | rank needed to stay under batch noise (of full)")
    for s in steps:
        cells = []
        for k in kinds:
            d = acc[(s, k)]
            cells.append(f"{mean(d['stable_rank']):5.1f} | {mean(d['energy@r4']):.2f}/{mean(d['energy@r16']):.2f} | "
                         f"{mean(d['rank_under_noise']):4.0f}/{int(mean(d['full_rank']))}")
        print(f"  step {s:5d}")
        for k, c in zip(kinds, cells):
            print(f"     {k:>5}: {c}")

    print("\nMinibatch noise eps_batch (relative):")
    for s in steps:
        print(f"  step {s:5d}  " + "  ".join(f"{k}={mean(acc[(s, k)]['eps_batch']):.3f}" for k in kinds))


if __name__ == "__main__":
    main(sys.argv[1:])
