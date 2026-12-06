"""Dataset preparation: WikiText-2 -> byte-level BPE (vocab 8192) -> uint16 token arrays.

WikiText-2 is downloaded from the copy kept in the official PyTorch examples repo
(https://github.com/pytorch/examples/tree/main/word_language_model/data/wikitext-2).
Usage:  python -m src.data --out data
"""
import argparse
import os
import urllib.request

import numpy as np

BASE = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/"
SPLITS = ["train", "valid", "test"]


def download(out_dir):
    raw_dir = os.path.join(out_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    for s in SPLITS:
        path = os.path.join(raw_dir, f"{s}.txt")
        if not os.path.exists(path):
            print(f"downloading {s} ...")
            urllib.request.urlretrieve(BASE + f"{s}.txt", path)
    return raw_dir


def train_tokenizer(raw_dir, out_dir, vocab_size):
    from tokenizers import ByteLevelBPETokenizer

    tok_path = os.path.join(out_dir, "tokenizer.json")
    if os.path.exists(tok_path):
        from tokenizers import Tokenizer

        return Tokenizer.from_file(tok_path)
    tok = ByteLevelBPETokenizer()
    tok.train([os.path.join(raw_dir, "train.txt")], vocab_size=vocab_size, min_frequency=2,
              special_tokens=["<|endoftext|>"])
    tok.save(tok_path)
    from tokenizers import Tokenizer

    return Tokenizer.from_file(tok_path)


def encode_split(tok, raw_dir, out_dir, split):
    out = os.path.join(out_dir, f"{split}.bin")
    if os.path.exists(out):
        return
    with open(os.path.join(raw_dir, f"{split}.txt"), encoding="utf-8") as f:
        lines = f.readlines()
    ids = []
    # encode in chunks of lines to keep memory low
    for i in range(0, len(lines), 2000):
        for enc in tok.encode_batch(["".join(lines[i:i + 2000])]):
            ids.extend(enc.ids)
    arr = np.array(ids, dtype=np.uint16)
    arr.tofile(out)
    print(f"{split}: {len(arr):,} tokens")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--vocab_size", type=int, default=8192)
    a = ap.parse_args()
    raw = download(a.out)
    tok = train_tokenizer(raw, a.out, a.vocab_size)
    for s in SPLITS:
        encode_split(tok, raw, a.out, s)


if __name__ == "__main__":
    main()
