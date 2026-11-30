"""EXPERIMENTAL: import an OpenAI GPT-2 (Hugging Face format) checkpoint.

    python -m conversion.convert_gpt2 --src ../checkpoints/gpt2-hf --out ../public/models/gpt2 --dtype f16 [--validate]

Inputs (from https://huggingface.co/openai-community/gpt2): model.safetensors,
vocab.json, merges.txt, config.json.  The safetensors file is parsed directly
(no extra dependency).  GPT-2 already stores its linear weights as Conv1D
[in, out], which is the layout this engine uses, so no transposes are needed.

The GPT-2 byte-level BPE (vocab.json uses the "bytes_to_unicode" printable
mapping) is converted to the engine's tokenizer.json (token bytes + merges as
id triples). The pre-tokenization regex is GPT-2's.

--validate compares, on a fixed prompt:
  * our tokenizer ids  vs  Hugging Face `transformers` GPT2Tokenizer
  * NumPy reference logits on the converted file  vs  `transformers` GPT2LMHeadModel
and writes conversion_report.json. The model is advertised as compatible only
if every check passes.
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

from conversion.model_format import ModelFormatError, read_model, write_model
from reference.config import GPTConfig
from tokenizer.bpe import EOT, GPT2_PATTERN, ByteBPETokenizer

SAFETENSORS_DTYPES = {"F32": np.float32, "F16": np.float16}
# Non-parameter buffers present in some GPT-2 checkpoints (causal mask constants).
IGNORED_SUFFIXES = (".attn.bias", ".attn.masked_bias")


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    raw = path.read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + n])
    base = 8 + n
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dt = SAFETENSORS_DTYPES.get(info["dtype"])
        if dt is None:
            raise ModelFormatError(f"unsupported safetensors dtype {info['dtype']} for {name}")
        s, e = info["data_offsets"]
        out[name] = np.frombuffer(raw, dtype=np.dtype(dt).newbyteorder("<"), count=(e - s) // np.dtype(dt).itemsize, offset=base + s).reshape(info["shape"])
    return out


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's reversible byte -> printable unicode character mapping."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def convert_tokenizer(vocab: dict[str, int], merges_txt: str) -> ByteBPETokenizer:
    dec = {v: k for k, v in bytes_to_unicode().items()}
    tokens: list[bytes | None] = [None] * len(vocab)
    special = {}
    for s, i in vocab.items():
        if s == EOT:
            special[s] = i
            continue
        tokens[i] = bytes(dec[ch] for ch in s)
    lines = [ln for ln in merges_txt.splitlines() if ln and not ln.startswith("#version")]
    merges = []
    for ln in lines:
        a, b = ln.split(" ")
        merges.append((vocab[a], vocab[b], vocab[a + b]))
    return ByteBPETokenizer(tokens=tokens, merges=merges, special_tokens=special, pattern=GPT2_PATTERN)


HF_BASE = "https://huggingface.co/openai-community/gpt2/resolve/main/"
HF_FILES = ("config.json", "vocab.json", "merges.txt", "model.safetensors")


def download(dst: Path) -> None:
    import urllib.request

    dst.mkdir(parents=True, exist_ok=True)
    for f in HF_FILES:
        if (dst / f).exists():
            continue
        print(f"downloading {HF_BASE}{f}")
        tmp = dst / (f + ".part")
        with urllib.request.urlopen(HF_BASE + f, timeout=120) as r, open(tmp, "wb") as out:
            while chunk := r.read(1 << 20):
                out.write(chunk)
        tmp.rename(dst / f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="fetch the checkpoint from Hugging Face into --src first")
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="f16", choices=["f32", "f16"])
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args()
    src = Path(args.src)
    if args.download:
        download(src)

    hf = json.loads((src / "config.json").read_text())
    cfg = GPTConfig(vocab_size=hf["vocab_size"], d_model=hf["n_embd"], n_layers=hf["n_layer"], n_heads=hf["n_head"],
                    context_length=hf["n_positions"], d_ff=hf.get("n_inner") or 4 * hf["n_embd"], layer_norm_eps=hf["layer_norm_epsilon"])
    if hf.get("activation_function") not in ("gelu_new", None):
        raise ModelFormatError(f"unsupported activation {hf.get('activation_function')}")

    state = read_safetensors(src / "model.safetensors")
    weights, ignored = {}, []
    for name, arr in state.items():
        n = name.removeprefix("transformer.")
        if n.endswith(IGNORED_SUFFIXES):
            ignored.append(name)
            continue
        if n == "lm_head.weight":  # tied to wte in GPT-2
            ignored.append(name)
            continue
        weights[n.removesuffix(".weight") if n in ("wte.weight", "wpe.weight") else n] = np.asarray(arr, dtype=np.float32)

    tok = convert_tokenizer(json.loads((src / "vocab.json").read_text()), (src / "merges.txt").read_text(encoding="utf-8"))
    meta = write_model(args.out, cfg, weights, tok.to_json(), dtype=args.dtype, name="gpt2",
                       description="OpenAI GPT-2 small (124M), imported from the Hugging Face checkpoint. EXPERIMENTAL.",
                       provenance={"source": "huggingface openai-community/gpt2", "license": "MIT (OpenAI GPT-2)", "ignoredTensors": ignored})
    report = {**meta["conversion"], "ignoredTensors": ignored, "validated": False}

    if args.validate:
        import torch
        from transformers import GPT2LMHeadModel, GPT2TokenizerFast

        from reference.numpy_gpt import forward

        text = "The quick brown fox jumps over the lazy dog. Hello, world! 1234 naïve café 🙂"
        hf_tok = GPT2TokenizerFast.from_pretrained(str(src))
        ids_hf = hf_tok.encode(text)
        ids_ours = ByteBPETokenizer.load(Path(args.out) / "tokenizer.json").encode(text)
        cfg2, w2, _ = read_model(args.out)
        ours = forward(ids_ours, w2, cfg2, dtype=np.float32)
        model = GPT2LMHeadModel.from_pretrained(str(src)).eval()
        with torch.no_grad():
            ref = model(torch.tensor([ids_hf])).logits[0].double().numpy()
        diff = float(np.max(np.abs(ours - ref)))
        tol = 2e-3 if args.dtype == "f32" else 0.25
        agree = float(np.mean(ours.argmax(-1) == ref.argmax(-1)))
        report["validation"] = {
            "text": text, "tokensMatch": ids_hf == ids_ours, "nTokens": len(ids_hf), "maxAbsLogitDiff": diff, "tolerance": tol,
            "argmaxAgreement": agree, "reference": "transformers.GPT2LMHeadModel (float32, CPU)",
        }
        report["validated"] = ids_hf == ids_ours and diff <= tol and agree == 1.0
        print(json.dumps(report["validation"], indent=1))
    Path(args.out, "conversion_report.json").write_text(json.dumps(report, indent=1))
    print("validated:", report["validated"])


if __name__ == "__main__":
    main()
