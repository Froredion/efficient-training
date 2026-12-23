"""Evaluate a Qwen2.5-Math checkpoint on MATH with MLX: the RELEX protocol (prompt, greedy decoding, grader) on a Mac.

The checkpoint dir needs model.safetensors. Tokenizer and config come from --meta
(RELEX's released repo files). Problems are a fixed, seeded subset of the MATH test
split, so every checkpoint is scored on identical problems (paired comparisons).

    HF_HOME=/Volumes/KINGSTON/caches/hf /Volumes/KINGSTON/caches/venvs/relex/bin/python \
        harness/rl/eval_math_mlx.py --ckpt /Volumes/KINGSTON/caches/relex-1.5b/step_10 --n 1000 --out runs/rl/step_10.jsonl
"""
import argparse, json, os, sys, tempfile, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from relex.grader import math_equal          # noqa: E402  (RELEX grader, unchanged)
from relex.utils import extract_answer_math  # noqa: E402

PROMPT = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{input}\n"
          "Please reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n<|im_start|>assistant\n")


def problems(n, seed=0):
    from datasets import load_dataset
    d = load_dataset("TianHongZXY/MATH", split="test")
    idx = np.random.default_rng(seed).permutation(len(d))[:n]
    return [(int(i), d[int(i)]["problem"], d[int(i)]["solution"]) for i in idx]


def staged(ckpt, meta):
    """A temp dir with the checkpoint's weights and the shared config/tokenizer files."""
    tmp = Path(tempfile.mkdtemp(prefix="ckpt-"))
    for f in Path(meta).iterdir():
        if f.is_file() and f.name != "model.safetensors":
            os.symlink(f, tmp / f.name)
    os.symlink(Path(ckpt) / "model.safetensors", tmp / "model.safetensors")
    return tmp


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--meta", default="/Volumes/KINGSTON/caches/relex-1.5b/meta")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    import mlx.core as mx
    from mlx_lm import batch_generate, load
    model, tok = load(str(staged(a.ckpt, a.meta)))
    probs = problems(a.n)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
    todo = [x for x in probs if x[0] not in done]
    t0, gen_tokens = time.perf_counter(), 0
    with open(out, "a") as f:
        for i in range(0, len(todo), a.batch):
            chunk = todo[i:i + a.batch]
            prompts = [tok.encode(PROMPT.replace("{input}", q)) for _, q, _ in chunk]
            resp = batch_generate(model, tok, prompts, max_tokens=a.max_tokens, return_token_ids=True)
            for (pid, q, sol), text, ids in zip(chunk, resp.texts, resp.token_ids):
                gold = extract_answer_math(sol)
                pred = extract_answer_math(text)
                ok = bool(math_equal(pred, gold, timeout=True))
                gen_tokens += len(ids)
                f.write(json.dumps({"id": pid, "correct": ok, "pred": pred, "gold": gold, "tokens": len(ids)}) + "\n")
            f.flush()
            el = time.perf_counter() - t0
            print(f"{i + len(chunk)}/{len(todo)}  {gen_tokens / el:.0f} tok/s  {el:.0f}s", flush=True)
            mx.clear_cache()
    rows = [json.loads(l) for l in open(out)]
    acc = sum(r["correct"] for r in rows) / len(rows)
    print(json.dumps({"ckpt": a.ckpt, "n": len(rows), "accuracy": round(acc, 4)}))


if __name__ == "__main__":
    main()
