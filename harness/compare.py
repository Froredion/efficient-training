"""Compare runs on compute-to-target: which reached the target loss, and how fast.

    .venv/bin/python harness/compare.py runs/*.jsonl
"""
import json, sys


def main(paths):
    rows = []
    for path in paths:
        recs = [json.loads(l) for l in open(path)]
        s = next((r for r in recs if r["type"] == "summary"), None)
        if s:
            rows.append(s)
    base = next((r for r in rows if r["name"] == "baseline" and r["reached"]), None)
    print(f"{'run':<22}{'final val':>10}{'step@tgt':>10}{'sec@tgt':>10}{'speedup':>9}")
    for r in sorted(rows, key=lambda r: (r["reached"] is None, (r["reached"] or {}).get("seconds", 0))):
        hit = r["reached"]
        step = hit["step"] if hit else "-"
        sec = f"{hit['seconds']:.1f}" if hit else "-"
        speed = f"{base['reached']['seconds'] / hit['seconds']:.2f}x" if (hit and base) else "-"
        print(f"{r['name']:<22}{r['final_val_loss']:>10.4f}{step:>10}{sec:>10}{speed:>9}")
    if rows:
        print(f"\ntarget val loss: {rows[0]['target_loss']}  (speedup is wall-clock vs 'baseline')")


if __name__ == "__main__":
    main(sys.argv[1:])
