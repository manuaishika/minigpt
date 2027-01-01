"""Download Qwen3 weights and tokenizer from Hugging Face (about 1.5 GB for 0.6B).

    cd python && python -m qwen3.download [--repo Qwen/Qwen3-0.6B] [--out ../checkpoints/qwen3-0.6b]

Files are fetched only if missing; downloads go to a .part file first.
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors")


def download(repo: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        dst = out / f
        if dst.exists():
            print(f"✓ {f} (present)")
            continue
        url = f"https://huggingface.co/{repo}/resolve/main/{f}"
        tmp = dst.with_suffix(dst.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as w:
            total = int(r.headers.get("Content-Length") or 0)
            done = 0
            while chunk := r.read(1 << 20):
                w.write(chunk)
                done += len(chunk)
                if total:
                    sys.stderr.write(f"\r  {f}: {done / 2**20:7.1f} / {total / 2**20:.1f} MiB")
        sys.stderr.write("\n")
        tmp.rename(dst)
        print(f"✓ {f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "checkpoints" / "qwen3-0.6b"))
    a = ap.parse_args()
    download(a.repo, Path(a.out))
