# Model format (`iris-gpt`, version 1)

A model is a directory with three files.

## `model.json`

```jsonc
{
  "format": "iris-gpt",
  "formatVersion": 1,
  "architecture": "gpt2",              // pre-LN decoder, learned positions, tied LM head, tanh-GELU
  "name": "tiny-shakespeare",
  "description": "…",
  "config": {
    "vocabSize": 8192, "dModel": 256, "nLayers": 4, "nHeads": 4,
    "contextLength": 256, "dFF": 1024, "layerNormEps": 1e-5, "tiedEmbeddings": true
  },
  "parameterCount": 5322240,           // must equal the count derived from config
  "weights": { "file": "weights.bin", "byteLength": 21288960, "sha256": "…", "alignment": 256 },
  "tokenizer": { "file": "tokenizer.json", "type": "iris-bpe" },   // or null
  "tensors": [
    { "name": "wte", "shape": [8192, 256], "dtype": "f32", "offset": 0, "byteLength": 8388608 },
    …
  ],
  "conversion": { … validation report … },
  "provenance": { "source": "iris-torch-ckpt-v1", "step": 1200, "valLoss": 5.035, … }
}
```

## Tensors

Canonical order (also the file order), shapes for `D = dModel`, `F = dFF`:

| name | shape | meaning |
|---|---|---|
| `wte` | `[V, D]` | token embedding; LM head = `wteᵀ` |
| `wpe` | `[ctx, D]` | learned positional embedding |
| `h.{i}.ln_1.weight`, `.bias` | `[D]` | LayerNorm before attention |
| `h.{i}.attn.c_attn.weight` | `[D, 3D]` | fused Q,K,V projection, `[in, out]` |
| `h.{i}.attn.c_attn.bias` | `[3D]` | |
| `h.{i}.attn.c_proj.weight` / `.bias` | `[D, D]` / `[D]` | attention output projection |
| `h.{i}.ln_2.weight`, `.bias` | `[D]` | LayerNorm before MLP |
| `h.{i}.mlp.c_fc.weight` / `.bias` | `[D, F]` / `[F]` | |
| `h.{i}.mlp.c_proj.weight` / `.bias` | `[F, D]` / `[D]` | |
| `ln_f.weight`, `.bias` | `[D]` | final LayerNorm |

Names and layouts deliberately match GPT-2 (Conv1D `[in, out]`), so GPT-2
checkpoints need renaming only.

## `weights.bin`

Little-endian, row-major. `dtype` is `f32` or `f16` (IEEE 754 binary16).
Each tensor starts at a multiple of 256 bytes (zero padding between tensors).

## Validation (both loaders)

The Python reader (`python/conversion/model_format.py`) and the browser loader
(`src/core/model/modelFormat.ts`) reject a model if any of these fail —
there is no fallback to random weights:

* format / version / architecture
* config sanity (`dModel % nHeads == 0`, positive integers)
* every expected tensor present, no unexpected tensors, no duplicates
* shapes, dtypes and `byteLength` consistent with shape × dtype
* every tensor inside the file, 4-byte aligned offsets
* `weights.bin` size equals `weights.byteLength`
* `parameterCount` equals the count derived from the config
* (Python writer) all values finite; f16 overflow detected

## `tokenizer.json` (`iris-bpe` v1)

```jsonc
{
  "format": "iris-bpe", "version": 1,
  "pattern": "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+",
  "tokens": ["00", "01", …, "746865", …, null],   // hex bytes per id; null = special token
  "merges": [[116, 104, 256], …],                  // [left, right, result] in rank order
  "specialTokens": { "<|endoftext|>": 8191 },
  "eosTokenId": 8191
}
```

Encoding: split on special tokens → pre-tokenise with `pattern` → UTF-8 bytes
→ repeatedly merge the adjacent pair with the lowest rank (all
non-overlapping occurrences, left to right). Python and TypeScript produce
identical ids (fixture-tested, including Unicode and emoji). The GPT-2
importer converts GPT-2's `vocab.json`/`merges.txt` into this format; its ids
match Hugging Face's tokenizer exactly.

## Converters

| command | input | notes |
|---|---|---|
| `python -m conversion.convert_checkpoint ckpt.pt --tokenizer … --out … --dtype f32\|f16` | `iris-torch-ckpt-v1` (this repo's training checkpoints) | maps `blocks.{i}.qkv` etc., transposes `nn.Linear` weights, validates, then runs PyTorch vs NumPy on the written file |
| `python -m conversion.convert_gpt2 --src dir --out dir [--download] [--validate]` | Hugging Face GPT-2 (`model.safetensors`, `vocab.json`, `merges.txt`, `config.json`) | parses safetensors directly; ignores the `attn.bias`/`masked_bias` buffers explicitly; `--validate` compares tokenizer ids and logits with `transformers` |

Both write `conversion_report.json` (tensor counts, missing/unexpected,
parameter count, max cast error, numerical validation).
