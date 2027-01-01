"""Parameter- and memory-aware scoreboard.

The main metric (compare2.py) counts FLOPs only, so lookup tables are free. This script adds the
columns that keep table-heavy cells honest:

  dense      parameters that do matmuls (the ones FLOPs are charged for)
  tables     values stored in lookup tables: token embedding, value embeddings, n-gram / oe tables
  train GB   training-state memory: weights, gradients and optimizer state (see STATE_BYTES)
  B/pos      bytes of table traffic per training position (gather, scatter, optimizer update)
  FLOPs x    the usual speedup: baseline FLOPs at equal loss / run FLOPs
  +bw x      the same, but every byte of table traffic is charged BALANCE FLOPs, for both the run
             and the baseline curve (a lookup-bound step costs time even if it costs no FLOPs)
  params x   the run's total stored values / those of the baseline model that reaches its loss

Accounting (fp32, as trained here):
  - Table rows are charged per use, as a sparse implementation would do them, for the baseline's
    token embedding too (train2.py's dense AdamW over the 8k-row embedding is an artifact of scale).
  - Per table value used: forward read 4 B; backward grad write + read 8 B; update reads the row
    and its state and writes both back: 8 B + 8 B (lazy Adam: + 8 B more for the first moment);
    row-wise RMSprop state is one scalar per row, ~0 per value. So 28 B (rowrms), 36 B (lazy Adam),
    36 B (dense Adam-trained embeddings, charged sparsely).
  - Token embedding and value embeddings read one row per *token* (the superposition phase reads
    `group` rows per position); oe and n-gram tables are off in that phase and read per position.
  - BALANCE = 295 FLOPs/byte: an H100 SXM's dense bf16 peak over its HBM bandwidth
    (989 TFLOP/s / 3.35 TB/s). A lower bound on the real cost: random row gathers don't reach
    peak bandwidth, and tables too big for one GPU add communication.
  - Rows touched more than once in a batch are counted each time (upper bound on traffic).

    .venv/bin/python harness/scoreboard.py            # the README cells
    .venv/bin/python harness/scoreboard.py --balance 0  # FLOPs only, plus the memory columns
"""
import argparse, json, statistics as st
from pathlib import Path

import torch

import train2
from compare2 import flops_to_reach

R = Path(__file__).resolve().parent.parent / "runs"
SEEDS = ("", "@s1", "@s2")

# bytes per value: weight + grad, then optimizer state
W_G = 8
STATE = {"adamw": 8, "muon": 4, "lazy_adam": 8, "rowrms": 0}
TRAFFIC = {"dense_adam": 36, "lazy_adam": 36, "rowrms": 28}


def load(p):
    cfg = summ = None
    if not p.exists():
        return None
    for line in open(p):
        r = json.loads(line)
        if r["type"] == "config":
            cfg = {**DEFAULTS, **r}
        elif r["type"] == "summary":
            summ = r
    return (cfg, summ) if summ else None


DEFAULTS = {"ngram": False, "ngram_rows": 1, "qk_gain": False, "softcap": None, "oe": None, "oe_opt": "adam",
            "value_res": False, "pko": False, "x0_shortcut": False, "ve": 0, "unet": False, "inject": "",
            "tst": None, "vocab": None, "oe_in_tst": False}  # flags older runs predate


def build(cfg):
    """The run's model on the meta device (no memory), rebuilt from its logged config."""
    train2.VOCAB = cfg.get("vocab") or 50304
    oe = tuple(int(float(v)) for v in cfg["oe"].split(",")) + (cfg["oe_opt"],) if cfg.get("oe") else None
    with torch.device("meta"):
        return train2.GPT(cfg["d"], cfg["layers"], max(1, cfg["d"] // 64), cfg["ngram"], cfg["ngram_rows"],
                          cfg["qk_gain"], cfg["softcap"], oe, cfg["value_res"], cfg["pko"], cfg["x0_shortcut"],
                          cfg["ve"], cfg["unet"], tuple(int(i) for i in cfg["inject"].split(",") if i))


def account(cfg, summ):
    m = build(cfg)
    d = cfg["d"]
    table_names = ("tok", "ngram", "ve.")
    dense = sum(p.numel() for n, p in m.named_parameters() if not n.startswith(table_names))
    hidden = sum(p.numel() for n, p in m.named_parameters() if p.dim() == 2 and n.startswith("blocks."))
    emb = sum(p.numel() for n, p in m.named_parameters() if n.startswith(table_names))
    oe_vals = sum(m.oe.sizes) * m.oe.table0.size(1) if m.oe is not None else 0
    oe_rows = sum(m.oe.sizes) if m.oe is not None else 0
    opt = "muon" if cfg["muon"] else "adamw"
    state = (hidden * (W_G + STATE[opt]) + (dense - hidden) * (W_G + STATE["adamw"]) + emb * (W_G + STATE["adamw"]))
    if oe_vals:  # buffers: no dense grads; lazy state
        state += oe_vals * (4 + (STATE["lazy_adam"] if cfg["oe_opt"] == "adam" else 0)) + oe_rows * 4
    steps, pos_per_step = cfg["steps"], cfg["batch"] * cfg["seq"]
    positions = steps * pos_per_step
    tst_pos = int(steps * float(cfg["tst"].split(",")[1])) * pos_per_step if cfg.get("tst") else 0
    tokens = summ["tokens"]  # positions, with the superposition phase counted `group` tokens each
    traffic = tokens * d * (1 + cfg["ve"]) * TRAFFIC["dense_adam"]
    if cfg["ngram"]:
        traffic += (positions - tst_pos) * d * TRAFFIC["dense_adam"]
    if m.oe is not None:  # k*(n-1) tables of width d/(k*(n-1)): d values per position (per token in tst if on)
        uses = tokens if cfg["oe_in_tst"] else positions - tst_pos  # in tst each position pools `group` rows
        traffic += uses * m.oe.table0.size(1) * len(m.oe.sizes) * TRAFFIC[
            "lazy_adam" if cfg["oe_opt"] == "adam" else "rowrms"]
    return {"dense": dense, "tables": emb + oe_vals, "total": dense + emb + oe_vals, "state_gb": state / 1e9,
            "bytes": traffic, "bytes_per_pos": traffic / positions, "flops": summ["flops"],
            "loss": summ["final_val_loss"]}


def cell(paths):
    rs = [x for x in map(load, paths) if x]
    if not rs:
        return None
    a = account(*rs[0])
    a["loss"] = st.mean(s["final_val_loss"] for _, s in rs)
    a["sd"] = st.stdev(s["final_val_loss"] for _, s in rs) if len(rs) > 1 else None
    a["n"] = len(rs)
    return a


def curve(paths, balance):
    """Baseline curve [(cost, loss)] and [(loss, total params)] over every run in `paths`."""
    pts = [account(*x) for x in map(load, paths) if x]
    c = sorted((p["flops"] + balance * p["bytes"], p["loss"]) for p in pts)
    return c, sorted((p["loss"], p["total"]) for p in pts)


def params_at(pcurve, loss):
    """Total params of the baseline model that reaches `loss` (the nearest baseline size at or below it)."""
    ok = [n for l, n in pcurve if l <= loss]
    return min(ok) if ok else None


C384 = [R / "026" / f"adamw-{n}.jsonl" for n in ("12M", "25M", "50M", "100M")] + [
    R / "029/adamw-200M.jsonl", R / "031/adamw-400M.jsonl", R / "031/adamw-800M.jsonl"]
C576 = [R / "015" / f"d576-base-{b}.jsonl" for b in ("0.5x", "2x")] + [
    R / "015/d576-lr0.0005-adamw.jsonl", R / "032/d576-450M.jsonl"]
CELLS = [  # (label, seed paths, baseline curve)
    ("d=384 Muon+tst (026)", [R / "026/muon-tst.jsonl"], C384),
    ("d=384 1M rows (024)", [R / "024/rowrms-1m.jsonl"], C384),
    ("d=384 2M rows (024)", [R / "024/rowrms-2m.jsonl"], C384),
    ("d=384 4M rows (024)", [R / "024" / f"rowrms-4m{s}.jsonl" for s in SEEDS], C384),
    ("d=384 4M repro (033, MBP)", [R / "033/repro-4m.jsonl"], C384),
    ("d=384 8M rows (033, MBP)", [R / "033/rows-8m.jsonl"], C384),
    ("d=384 16M rows (033, MBP)", [R / "033/rows-16m.jsonl"], C384),
    ("d=576 2M rows (025)", [R / "025" / f"d576-best{s}.jsonl" for s in SEEDS], C576),
    ("d=576 4M rows (033, MBP)", [R / "033" / f"d576-4m{s}.jsonl" for s in SEEDS], C576),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--balance", type=float, default=295.0, help="FLOPs charged per byte of table traffic")
    a = ap.parse_args()
    curves = {}
    print(f"bandwidth charge: {a.balance:g} FLOPs/byte.  * = beyond the baseline curve (extrapolated)\n")
    print(f"{'cell':<28}{'loss':>8}{'n':>3}{'dense':>8}{'tables':>9}{'train GB':>9}{'B/pos':>8}"
          f"{'FLOPs x':>9}{'+bw x':>8}{'params x':>10}")
    for label, paths, base in CELLS:
        c = cell(paths)
        if c is None:
            print(f"{label:<28}{'pending':>8}")
            continue
        key = tuple(base)
        if key not in curves:
            curves[key] = (curve(base, 0.0), curve(base, a.balance))
        (c0, pc), (cb, _) = curves[key]
        f0, fb = flops_to_reach(c0, c["loss"]), flops_to_reach(cb, c["loss"])
        star = "*" if c["loss"] < min(l for _, l in c0) else " "
        sp0 = f"{f0 / c['flops']:7.2f}x{star}" if f0 else "     n/a "
        spb = f"{fb / (c['flops'] + a.balance * c['bytes']):6.2f}x{star}" if fb else "    n/a "
        pn = params_at(pc, c["loss"])
        pr = f"{c['total'] / pn:9.0f}x" if pn else f"{'>all':>10}"
        print(f"{label:<28}{c['loss']:8.4f}{c['n']:>3}{c['dense'] / 1e6:7.1f}M{c['tables'] / 1e6:8.0f}M"
              f"{c['state_gb']:9.1f}{c['bytes_per_pos'] / 1e3:7.1f}k{sp0:>9}{spb:>8}{pr}")
    print("\nparams x: run's stored values / the smallest baseline model reaching its loss "
          "('>all' = no baseline size tested reaches it)")


if __name__ == "__main__":
    main()
