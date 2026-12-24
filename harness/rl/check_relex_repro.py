"""Check our RELEX reproduction against the released prediction (T_cut=75, target 500).

Per tensor: relative difference |ours - released| / |released - base|, i.e. relative to the
predicted update, not the weights (the update is ~1e-3 of the weights, so a weight-relative
metric would hide a wrong extrapolation).

    python harness/rl/check_relex_repro.py OURS_DIR RELEASED_DIR BASE_DIR
"""
import sys
from pathlib import Path

import torch
from safetensors import safe_open


def tensors(d):
    return safe_open(str(Path(d) / "model.safetensors"), "pt")


ours, rel, base = (tensors(d) for d in sys.argv[1:4])
worst, num, den = [], 0.0, 0.0
for k in rel.keys():
    if k not in base.keys() or k not in ours.keys():
        continue
    b = base.get_tensor(k).float()
    r = rel.get_tensor(k).float() - b
    o = ours.get_tensor(k).float() - b
    n, d = (o - r).norm().item(), r.norm().item()
    num += n * n; den += d * d
    worst.append((n / d if d else 0.0, k))
worst.sort(reverse=True)
print(f"overall relative update difference: {(num / den) ** 0.5:.4f}")
for e, k in worst[:5]:
    print(f"  {e:.4f}  {k}")
