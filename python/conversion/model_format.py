"""Reader / writer for the IRIS-GPT model directory format (see docs/MODEL_FORMAT.md).

A model directory contains::

    model.json       configuration, tensor index, metadata
    weights.bin      little-endian tensor data, each tensor 256-byte aligned
    tokenizer.json   byte-level BPE tokenizer (python/tokenizer/bpe.py)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from reference.config import GPTConfig
from reference.numpy_gpt import tensor_shapes

FORMAT_NAME = "iris-gpt"
FORMAT_VERSION = 1
ALIGNMENT = 256
DTYPES = {"f32": np.float32, "f16": np.float16}


class ModelFormatError(ValueError):
    pass


def validate_weights(cfg: GPTConfig, weights: dict[str, np.ndarray]) -> dict:
    """Validate names, shapes, counts and finiteness. Raises ModelFormatError."""
    expected = tensor_shapes(cfg)
    missing = sorted(set(expected) - set(weights))
    unexpected = sorted(set(weights) - set(expected))
    bad_shapes = {
        n: {"expected": list(expected[n]), "actual": list(weights[n].shape)}
        for n in expected
        if n in weights and tuple(weights[n].shape) != expected[n]
    }
    non_finite = sorted(n for n, w in weights.items() if n in expected and not np.all(np.isfinite(w)))
    param_count = int(sum(int(np.prod(expected[n])) for n in expected))
    report = {
        "expectedTensors": len(expected),
        "actualTensors": len(weights),
        "missing": missing,
        "unexpected": unexpected,
        "badShapes": bad_shapes,
        "nonFinite": non_finite,
        "parameterCount": param_count,
        "configParameterCount": cfg.parameter_count(),
    }
    if missing or unexpected or bad_shapes or non_finite or param_count != cfg.parameter_count():
        raise ModelFormatError("weight validation failed: " + json.dumps(report, indent=1))
    return report


def write_model(
    out_dir: str | Path,
    cfg: GPTConfig,
    weights: dict[str, np.ndarray],
    tokenizer_json: dict | None,
    dtype: str = "f32",
    name: str = "model",
    description: str = "",
    provenance: dict | None = None,
) -> dict:
    if dtype not in DTYPES:
        raise ModelFormatError(f"unsupported dtype {dtype}")
    report = validate_weights(cfg, weights)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tensors = []
    offset = 0
    max_abs_cast_error = 0.0
    with open(out / "weights.bin", "wb") as f:
        for tname, shape in tensor_shapes(cfg).items():
            src = np.ascontiguousarray(weights[tname], dtype=np.float32)
            data = src.astype(DTYPES[dtype])
            max_abs_cast_error = max(max_abs_cast_error, float(np.max(np.abs(data.astype(np.float32) - src))))
            if dtype == "f16" and not np.all(np.isfinite(data)):
                raise ModelFormatError(f"tensor {tname} overflows float16")
            pad = (-offset) % ALIGNMENT
            f.write(b"\0" * pad)
            offset += pad
            raw = data.astype(data.dtype.newbyteorder("<")).tobytes()
            f.write(raw)
            tensors.append({"name": tname, "shape": list(shape), "dtype": dtype, "offset": offset, "byteLength": len(raw)})
            offset += len(raw)
    sha = hashlib.sha256((out / "weights.bin").read_bytes()).hexdigest()

    if tokenizer_json is not None:
        (out / "tokenizer.json").write_text(json.dumps(tokenizer_json, separators=(",", ":")))

    meta = {
        "format": FORMAT_NAME,
        "formatVersion": FORMAT_VERSION,
        "architecture": "gpt2",
        "name": name,
        "description": description,
        "config": cfg.to_json(),
        "parameterCount": report["parameterCount"],
        "weights": {"file": "weights.bin", "byteLength": offset, "sha256": sha, "alignment": ALIGNMENT},
        "tokenizer": {"file": "tokenizer.json", "type": "iris-bpe"} if tokenizer_json is not None else None,
        "tensors": tensors,
        "conversion": {**report, "dtype": dtype, "maxAbsCastError": max_abs_cast_error},
        "provenance": provenance or {},
    }
    (out / "model.json").write_text(json.dumps(meta, indent=1))
    return meta


def read_model(model_dir: str | Path) -> tuple[GPTConfig, dict[str, np.ndarray], dict]:
    d = Path(model_dir)
    meta = json.loads((d / "model.json").read_text())
    if meta.get("format") != FORMAT_NAME:
        raise ModelFormatError(f"not an {FORMAT_NAME} model: format={meta.get('format')!r}")
    if meta.get("formatVersion") != FORMAT_VERSION:
        raise ModelFormatError(f"unsupported format version {meta.get('formatVersion')}")
    cfg = GPTConfig.from_json(meta["config"])
    blob = (d / meta["weights"]["file"]).read_bytes()
    if len(blob) != meta["weights"]["byteLength"]:
        raise ModelFormatError("weights.bin size does not match metadata")
    weights = {}
    for t in meta["tensors"]:
        dt = np.dtype(DTYPES[t["dtype"]]).newbyteorder("<")
        arr = np.frombuffer(blob, dtype=dt, count=int(np.prod(t["shape"])), offset=t["offset"]).reshape(t["shape"])
        weights[t["name"]] = arr.astype(np.float32)
    validate_weights(cfg, weights)
    return cfg, weights, meta
