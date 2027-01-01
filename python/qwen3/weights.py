"""Minimal safetensors reader (no dependency on the `safetensors` package).

Format: 8-byte little-endian header length, JSON header {name: {dtype, shape,
data_offsets}}, then raw tensor bytes. bfloat16 is the upper half of an IEEE
float32, so it is widened exactly by shifting the 16 bits into the high half.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

_DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16, "I64": np.int64, "I32": np.int32}


def bf16_to_f32(a: np.ndarray) -> np.ndarray:
    """Exact bfloat16 (stored as uint16) -> float32 conversion."""
    return (a.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(a: np.ndarray) -> np.ndarray:
    """float32 -> bfloat16 bits with round-to-nearest-even (used by tests)."""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    rounding = ((u >> 16) & 1) + 0x7FFF
    return ((u + rounding) >> 16).astype(np.uint16)


def read_header(path: str | Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header, 8 + n


def load_safetensors(path: str | Path, dtype=np.float32) -> dict[str, np.ndarray]:
    """Load every tensor, converting floating tensors to `dtype` (float32 by default)."""
    header, base = read_header(path)
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    out: dict[str, np.ndarray] = {}
    for name, info in header.items():
        if info["dtype"] not in _DTYPES:
            raise ValueError(f"unsupported dtype {info['dtype']} for {name}")
        s, e = info["data_offsets"]
        arr = raw[base + s : base + e].view(_DTYPES[info["dtype"]]).reshape(info["shape"])
        if info["dtype"] == "BF16":
            arr = bf16_to_f32(arr)
        out[name] = np.ascontiguousarray(arr, dtype=dtype) if np.issubdtype(arr.dtype, np.floating) else np.array(arr)
    return out


def save_safetensors(path: str | Path, tensors: dict[str, np.ndarray], bf16: bool = False) -> None:
    """Write tensors (float32, or bfloat16 if bf16=True). Used to build test checkpoints."""
    header, blobs, off = {}, [], 0
    for name, t in tensors.items():
        data = f32_to_bf16(t).tobytes() if bf16 else np.ascontiguousarray(t, dtype="<f4").tobytes()
        header[name] = {"dtype": "BF16" if bf16 else "F32", "shape": list(t.shape), "data_offsets": [off, off + len(data)]}
        blobs.append(data)
        off += len(data)
    h = json.dumps(header).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)
