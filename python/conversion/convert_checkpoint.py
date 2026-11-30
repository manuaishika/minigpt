"""Convert an IRIS training checkpoint (iris-torch-ckpt-v1) into the engine format.

    python -m conversion.convert_checkpoint checkpoints/tiny-default/ckpt.pt \
        --tokenizer datasets/cache/tokenizer.json --out ../public/models/tiny-shakespeare --dtype f16

Validates names, shapes, counts, parameter totals, and finally runs the
PyTorch model and the NumPy reference on the converted weights and checks the
logits agree.  Writes conversion_report.json next to model.json.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from conversion.model_format import ModelFormatError, read_model, write_model
from reference.config import GPTConfig
from reference.numpy_gpt import forward

# (regex on source name, target template, transpose?)
NAME_MAP = [
    (r"^wte\.weight$", "wte", False),
    (r"^wpe\.weight$", "wpe", False),
    (r"^blocks\.(\d+)\.ln1\.(weight|bias)$", "h.{0}.ln_1.{1}", False),
    (r"^blocks\.(\d+)\.qkv\.weight$", "h.{0}.attn.c_attn.weight", True),
    (r"^blocks\.(\d+)\.qkv\.bias$", "h.{0}.attn.c_attn.bias", False),
    (r"^blocks\.(\d+)\.attn_out\.weight$", "h.{0}.attn.c_proj.weight", True),
    (r"^blocks\.(\d+)\.attn_out\.bias$", "h.{0}.attn.c_proj.bias", False),
    (r"^blocks\.(\d+)\.ln2\.(weight|bias)$", "h.{0}.ln_2.{1}", False),
    (r"^blocks\.(\d+)\.fc\.weight$", "h.{0}.mlp.c_fc.weight", True),
    (r"^blocks\.(\d+)\.fc\.bias$", "h.{0}.mlp.c_fc.bias", False),
    (r"^blocks\.(\d+)\.proj\.weight$", "h.{0}.mlp.c_proj.weight", True),
    (r"^blocks\.(\d+)\.proj\.bias$", "h.{0}.mlp.c_proj.bias", False),
    (r"^ln_f\.(weight|bias)$", "ln_f.{0}", False),
]


def map_state_dict(state: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], list[str]]:
    out, unknown = {}, []
    for src, arr in state.items():
        for pat, tmpl, transpose in NAME_MAP:
            m = re.match(pat, src)
            if m:
                dst = tmpl.format(*m.groups())
                if dst in out:
                    raise ModelFormatError(f"duplicate target tensor {dst}")
                out[dst] = np.ascontiguousarray(arr.T if transpose else arr, dtype=np.float32)
                break
        else:
            unknown.append(src)
    return out, unknown


def main() -> None:
    import torch

    from training.model_torch import TorchGPT

    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="f32", choices=["f32", "f16"])
    ap.add_argument("--name", default="tiny-shakespeare")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if ckpt.get("format") != "iris-torch-ckpt-v1":
        raise ModelFormatError(f"unsupported checkpoint format {ckpt.get('format')!r}")
    cfg = GPTConfig.from_json(ckpt["config"])
    state = {k: v.numpy() for k, v in ckpt["model"].items()}
    weights, unknown = map_state_dict(state)
    if unknown:
        raise ModelFormatError(f"unexpected checkpoint tensors: {unknown}")
    tok_json = json.loads(Path(args.tokenizer).read_text())
    if len(tok_json["tokens"]) != cfg.vocab_size:
        raise ModelFormatError(f"tokenizer vocab {len(tok_json['tokens'])} != model vocab {cfg.vocab_size}")

    meta = write_model(args.out, cfg, weights, tok_json, dtype=args.dtype, name=args.name,
                       description=f"GPT-2 style model trained from scratch on {ckpt.get('dataset')} (not a general assistant).",
                       provenance={"source": "iris-torch-ckpt-v1", "step": ckpt.get("step"), "valLoss": ckpt.get("val_loss"),
                                   "dataset": ckpt.get("dataset"), "seed": ckpt.get("seed"), "trainConfig": ckpt.get("train_config")})

    # End-to-end numerical validation: PyTorch model vs NumPy reference on the *written* file.
    cfg2, w2, _ = read_model(args.out)
    model = TorchGPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()
    rng = np.random.default_rng(0)
    toks = rng.integers(0, cfg.vocab_size, size=min(32, cfg.context_length))
    with torch.no_grad():
        ref = model(torch.from_numpy(toks[None]).long())[0][0].double().numpy()
    ours = forward(toks, w2, cfg2)
    max_diff = float(np.max(np.abs(ref - ours)))
    tol = 1e-3 if args.dtype == "f32" else 5e-2
    report = {**meta["conversion"], "validation": {"tokens": len(toks), "maxAbsLogitDiff": max_diff, "tolerance": tol,
              "argmaxAgreement": float(np.mean(ref.argmax(-1) == ours.argmax(-1))), "passed": max_diff <= tol}}
    Path(args.out, "conversion_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["validation"], indent=1))
    if max_diff > tol:
        raise SystemExit("conversion validation FAILED")


if __name__ == "__main__":
    main()
