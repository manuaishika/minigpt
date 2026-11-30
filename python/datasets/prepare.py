"""Download the training corpus, train the BPE tokenizer and tokenize the data.

Dataset: "Tiny Shakespeare" (Karpathy, char-rnn), a ~1.1 MB concatenation of
Shakespeare plays.  The underlying texts are in the public domain.

Usage:  python -m datasets.prepare --out datasets/cache --vocab-size 8192
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

from tokenizer.bpe import ByteBPETokenizer, train_bpe

DATASETS = {
    "tinyshakespeare": {
        "url": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        "sha256": "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
        "license": "Public domain (works of William Shakespeare)",
    }
}
HERE = Path(__file__).resolve().parent


def fetch(name: str) -> str:
    spec = DATASETS[name]
    raw = HERE / "raw" / f"{name}.txt"
    if not raw.exists():
        raw.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {spec['url']}")
        with urllib.request.urlopen(spec["url"], timeout=60) as r:
            raw.write_bytes(r.read())
    data = raw.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != spec["sha256"]:
        raise RuntimeError(f"checksum mismatch for {name}: {digest}")
    return data.decode("utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tinyshakespeare", choices=sorted(DATASETS))
    ap.add_argument("--out", default=str(HERE / "cache"))
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    args = ap.parse_args()

    text = fetch(args.dataset)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    split = int(len(text) * (1 - args.val_fraction))
    train_text, val_text = text[:split], text[split:]

    t0 = time.time()
    tok = train_bpe(train_text, args.vocab_size)  # tokenizer sees only the training split
    print(f"trained BPE: vocab={tok.vocab_size} merges={len(tok.merges)} in {time.time() - t0:.1f}s")
    tok.save(out / "tokenizer.json")
    tok = ByteBPETokenizer.load(out / "tokenizer.json")  # round-trip check

    for split_name, s in (("train", train_text), ("val", val_text)):
        t0 = time.time()
        ids = np.array(tok.encode(s, allow_special=False), dtype=np.uint16)
        assert tok.decode(ids.tolist()) == s, "tokenizer round-trip failed"
        ids.tofile(out / f"{split_name}.bin")
        print(f"{split_name}: {len(s)} chars -> {len(ids)} tokens ({len(s) / len(ids):.2f} chars/token) in {time.time() - t0:.1f}s")
    (out / "meta.json").write_text(json.dumps({"dataset": args.dataset, **DATASETS[args.dataset], "vocabSize": tok.vocab_size}, indent=1))


if __name__ == "__main__":
    main()
