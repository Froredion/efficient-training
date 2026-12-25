"""Experiment 011 analysis: the honest RELEX speedup.

Problems are split in two by id parity. On the validation half, pick each T_cut's target step
(RELEX's free hyperparameter). On the test half, report:
  - accuracy of the chosen RELEX prediction vs the real run stopped at T_cut (early stopping),
  - the real RL step that reaches the same accuracy, from a fit acc = a + b*log(step) to the real
    curve (steps >= 10), and the speedup = that step / T_cut (RL steps actually paid for).
Error bars: paired bootstrap over test problems (2000 resamples), refitting the curve each time.

    .venv/bin/python harness/rl/analyze_011.py
"""
import glob, json, math, re
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2] / "runs/011"


def load(p):
    return {json.loads(l)["id"]: json.loads(l)["correct"] for l in open(p)}


real = {int(re.search(r"step_(\d+)", p).group(1)): load(p) for p in glob.glob(str(R / "step_*.jsonl"))}
pred = {}
for p in glob.glob(str(R / "relex-c*-step*.jsonl")):
    t, s = map(int, re.search(r"c(\d+)-step(\d+)", p).groups())
    pred[(t, s)] = load(p)
ids = sorted(real[0])
complete = lambda d: all(i in d for i in ids)
pred = {k: v for k, v in pred.items() if complete(v)}
real = {k: v for k, v in real.items() if complete(v)}  # after rescoring, only models scored on every problem
val = np.array([i for i in ids if i % 2 == 0]); test = np.array([i for i in ids if i % 2 == 1])


def matrix(d, sel):
    return np.array([d[i] for i in sel], dtype=float)


steps = sorted(s for s in real if s >= 10)
cuts = sorted({t for t, _ in pred})
choice = {}
for t in cuts:
    cands = {s: matrix(pred[(t, s)], val).mean() for tt, s in pred if tt == t}
    choice[t] = max(cands, key=cands.get)

Rt = np.stack([matrix(real[s], test) for s in steps])          # [steps, problems]
Pt = {t: matrix(pred[(t, choice[t])], test) for t in cuts}
Et = {t: matrix(real[t], test) for t in cuts if t in real}
x = np.log(np.array(steps, dtype=float))


def equiv_step(curve_acc, a_target):
    b, a = np.polyfit(x, curve_acc, 1)
    return math.exp((a_target - a) / b) if b > 0 else float("nan")


rng = np.random.default_rng(0)
boots = [rng.integers(0, len(test), len(test)) for _ in range(2000)]
print(f"test problems {len(test)}, val {len(val)}; real-curve fit over steps {steps[0]}..{steps[-1]}")
print(f"real run: step 0 {matrix(real[0], test).mean():.3f}, step 500 {matrix(real[500], test).mean():.3f}\n")
print(f"{'T_cut':>5} {'target':>6} {'RELEX':>6} {'stop@T':>6} {'gain':>14} {'≈real step':>18} {'speedup':>16}")
for t in cuts:
    p = Pt[t]
    e = Et.get(t)
    s0 = equiv_step(Rt.mean(1), p.mean())
    bs = []
    for b in boots:
        bs.append((p[b].mean() - (e[b].mean() if e is not None else np.nan), equiv_step(Rt[:, b].mean(1), p[b].mean())))
    g, st = np.array(bs).T
    st = st[np.isfinite(st)]
    gl, gh = np.percentile(g, [2.5, 97.5]); sl, sh = np.percentile(st, [2.5, 97.5])
    print(f"{t:>5} {choice[t]:>6} {p.mean():>6.3f} {e.mean() if e is not None else float('nan'):>6.3f} "
          f"{p.mean() - e.mean():+.3f} [{gl:+.3f},{gh:+.3f}] {s0:>6.0f} [{sl:>4.0f},{sh:>4.0f}] "
          f"{s0 / t:>5.1f}x [{sl / t:.1f},{sh / t:.1f}]")
