"""Re-tokenize FineWeb-Edu GPT-2 shards with a small byte-level BPE vocabulary.

A small vocabulary keeps the output head from dominating a small model's FLOPs:
at width 256, a 50k-vocab head is 80% of matmul FLOPs, an 8k head about 40%.
Output shards use the same format as the inputs (256 x int32 header, uint16
tokens), with token 0 = end of document.

    .venv/bin/python scripts/retokenize.py --src data/finewebedu10B-gpt2 \
        --dst /Volumes/KINGSTON/caches/finewebedu-bpe8k --vocab 8192 --train-shards 2
"""
import argparse
from pathlib import Path

import numpy as np
import tiktoken
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

EOT_GPT2 = 50256


def read_shard(path):
    header = np.fromfile(path, dtype=np.int32, count=256)
    assert header[0] == 20240520
    return np.memmap(path, dtype=np.uint16, mode="r", offset=1024, shape=(int(header[2]),))


def documents(path, enc, limit=None):
    """Yield decoded documents from a GPT-2 shard."""
    toks = read_shard(path)
    if limit:
        toks = toks[:limit]
    ends = np.flatnonzero(toks == EOT_GPT2)
    start = 0
    for e in list(ends) + [len(toks)]:
        if e > start:
            yield enc.decode(toks[start:e].tolist())
        start = e + 1


def write_shard(path, tokens):
    header = np.zeros(256, dtype=np.int32)
    header[0], header[1], header[2] = 20240520, 1, len(tokens)
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(np.asarray(tokens, dtype=np.uint16).tobytes())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="data/finewebedu10B-gpt2")
    p.add_argument("--dst", required=True)
    p.add_argument("--vocab", type=int, default=8192)
    p.add_argument("--train-shards", type=int, default=2)
    p.add_argument("--sample-tokens", type=int, default=30_000_000, help="GPT-2 tokens of text to train BPE on")
    p.add_argument("--tokenizer", default=None, help="reuse this tokenizer.json instead of training a new BPE")
    p.add_argument("--skip-existing", action="store_true", help="leave output shards that already exist")
    a = p.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")

    if a.tokenizer:
        tok = Tokenizer.from_file(a.tokenizer)
        tok.save(str(dst / "tokenizer.json"))
        print("reusing BPE", a.tokenizer, tok.get_vocab_size())
    else:
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=a.vocab, special_tokens=["<|eot|>"],
                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
        first = sorted(src.glob("finewebedu_train_*.bin"))[0]
        tok.train_from_iterator(documents(first, enc, a.sample_tokens), trainer)
        tok.save(str(dst / "tokenizer.json"))
        print("trained BPE", tok.get_vocab_size())
    assert tok.token_to_id("<|eot|>") == 0

    shards = [sorted(src.glob("finewebedu_val_*.bin"))[0]] + sorted(src.glob("finewebedu_train_*.bin"))[:a.train_shards]
    for path in shards:
        name = path.name.replace("finewebedu_", f"finewebedu{a.vocab // 1024}k_")
        if a.skip_existing and (dst / name).exists():
            print("exists:", name); continue
        out, batch, n_in = [], [], 0
        def flush():
            for e in tok.encode_batch(batch):
                out.extend(e.ids); out.append(0)
            batch.clear()
        for doc in documents(path, enc):
            batch.append(doc)
            if len(batch) == 2000:
                flush()
        flush()
        n_in = len(read_shard(path))
        write_shard(dst / name, out)
        print(f"{path.name}: {n_in:,} gpt2 tokens -> {len(out):,} tokens ({len(out) / n_in:.2f}x)", flush=True)


if __name__ == "__main__":
    main()
