# efficient-training

Research into making neural-network training much more efficient: reaching the same model quality with far less compute, time or data.

## The question

**For a fixed target quality, what is the least compute needed to reach it, and which levers shrink that number the most?**

All results are reported as *compute-to-target*: the steps, tokens, wall-clock seconds and estimated FLOPs a run takes to reach a target validation loss. Final loss alone hides speedups, and speedups that cost final quality are suspect, so we report both.

## How the repo works

| Path | What it is |
|---|---|
| `harness/train.py` | A small GPT (about 4.8M parameters, character-level TinyShakespeare) that runs on this Mac's GPU (MPS). Each lever under test is a flag. Every run writes a JSONL log of evals with step, tokens, seconds and FLOPs. |
| `harness/compare.py` | Reads run logs and prints a compute-to-target table with speedup against `baseline`. |
| `experiments/NNN-*.sh` | One script per experiment. An experiment is a set of runs that differ in one lever. |
| `notes/levers.md` | Map of known efficiency levers, what is claimed for each, and what we've tested. |
| `notes/log.md` | Lab notebook: what each experiment found and what it means. |
| `runs/` | Run logs (gitignored except each experiment's `RESULTS.txt`). |

```sh
uv venv .venv && uv pip install --python .venv/bin/python torch numpy
mkdir -p data/raw && curl -L https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o data/raw/tinyshakespeare.txt
./experiments/001-optimizer-schedule.sh
```

## Method rules

1. **Change one thing per comparison.** Everything else matches the baseline.
2. **Same eval batches for every run** (fixed eval seed), so loss differences aren't sampling noise.
3. **Seeds before claims.** A speedup under ~10% isn't believed until it holds across 3 seeds.
4. **Tune the baseline too.** A new method against an untuned baseline is the most common fake win in this field. Each lever gets an LR sweep, and so does the baseline.
5. **Small first, then check it scales.** Wins on a 5M-parameter model are hypotheses for larger ones. Levers that survive go up a size (more data, a BPE tokenizer, 50M+ params, a GPU box) before we believe them.

## Agenda

1. **Reproduce the known levers** at small scale (optimizer, LR schedule, precision, architecture tweaks) and measure each one's speedup honestly against a tuned baseline. See `notes/levers.md`.
2. **Measure how they compound.** Published speedups are usually measured alone. Do they stack multiplicatively, or overlap?
3. **Find where the remaining waste is.** Once the known levers are in, profile where compute still goes: tokens the model already predicts well, layers that barely change, steps that barely move the loss. Each is a candidate for a new lever.
4. **Test new ideas** against the stacked best-known recipe, not against the naive baseline.
