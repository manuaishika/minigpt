"""Tiny-GPT training on CPU (PyTorch).

    python -m training.train --preset tiny --config smoke     # ~1 minute
    python -m training.train --preset tiny --config default   # ~30-60 minutes on a laptop CPU

Writes checkpoints/<run>/ckpt.pt (format "iris-torch-ckpt-v1") and a JSONL log.
This produces a small Shakespeare-style text model, NOT a general assistant.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from reference.config import PRESETS
from training.model_torch import TorchGPT

ROOT = Path(__file__).resolve().parents[1]

TRAIN_CONFIGS = {
    "smoke": dict(steps=30, batch_size=8, seq_len=64, lr=1e-3, warmup=5, eval_every=15, eval_batches=4),
    "default": dict(steps=2000, batch_size=16, seq_len=128, lr=1e-3, warmup=100, eval_every=200, eval_batches=20),
    "long": dict(steps=8000, batch_size=24, seq_len=256, lr=6e-4, warmup=300, eval_every=500, eval_batches=30),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_batch(data: np.ndarray, batch_size: int, seq_len: int, gen: torch.Generator):
    ix = torch.randint(len(data) - seq_len - 1, (batch_size,), generator=gen)
    x = torch.stack([torch.from_numpy(data[i : i + seq_len].astype(np.int64)) for i in ix.tolist()])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + seq_len].astype(np.int64)) for i in ix.tolist()])
    return x, y


@torch.no_grad()
def evaluate(model, data, tc, gen) -> float:
    model.eval()
    losses = [model(*get_batch(data, tc["batch_size"], tc["seq_len"], gen))[1].item() for _ in range(tc["eval_batches"])]
    model.train()
    return float(np.mean(losses))


def lr_at(step: int, tc: dict) -> float:
    if step < tc["warmup"]:
        return tc["lr"] * (step + 1) / tc["warmup"]
    progress = (step - tc["warmup"]) / max(1, tc["steps"] - tc["warmup"])
    return tc["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))  # cosine to 10%


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="tiny", choices=["tiny", "small"])
    ap.add_argument("--config", default="smoke", choices=sorted(TRAIN_CONFIGS))
    ap.add_argument("--data", default=str(ROOT / "datasets" / "cache"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    data_dir = Path(args.data)
    meta = json.loads((data_dir / "meta.json").read_text())
    cfg = PRESETS[args.preset].replace(vocab_size=meta["vocabSize"])
    tc = TRAIN_CONFIGS[args.config]
    if tc["seq_len"] > cfg.context_length:
        raise ValueError("seq_len exceeds context length")
    train = np.fromfile(data_dir / "train.bin", dtype=np.uint16)
    val = np.fromfile(data_dir / "val.bin", dtype=np.uint16)

    out = Path(args.out or ROOT.parent / "checkpoints" / f"{args.preset}-{args.config}")
    out.mkdir(parents=True, exist_ok=True)
    model = TorchGPT(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == cfg.parameter_count(), (n_params, cfg.parameter_count())
    print(f"preset={args.preset} params={n_params:,} train_tokens={len(train):,} val_tokens={len(val):,} threads={torch.get_num_threads()}")

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}], lr=tc["lr"], betas=(0.9, 0.95))

    gen = torch.Generator().manual_seed(args.seed)
    eval_gen = torch.Generator().manual_seed(args.seed + 1)
    log = open(out / "train_log.jsonl", "w")
    best_val = float("inf")
    t0 = time.time()
    for step in range(tc["steps"] + 1):
        if step % tc["eval_every"] == 0 or step == tc["steps"]:
            tr = evaluate(model, train, tc, eval_gen)
            vl = evaluate(model, val, tc, eval_gen)
            rec = {"step": step, "train_loss": tr, "val_loss": vl, "elapsed_s": round(time.time() - t0, 1)}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if vl < best_val:
                best_val = vl
                torch.save({"format": "iris-torch-ckpt-v1", "config": cfg.to_json(), "model": model.state_dict(), "step": step,
                            "val_loss": vl, "train_config": tc, "seed": args.seed, "dataset": meta["dataset"]}, out / "ckpt.pt")
        if step == tc["steps"]:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step, tc)
        x, y = get_batch(train, tc["batch_size"], tc["seq_len"], gen)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    print(f"done: best val loss {best_val:.4f}; checkpoint {out / 'ckpt.pt'}")


if __name__ == "__main__":
    main()
