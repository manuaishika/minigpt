"""Qwen3 inference engine in pure NumPy (no PyTorch at inference time).

Modules:
  config     Qwen3Config (reads a Hugging Face config.json)
  weights    safetensors reader incl. bfloat16 -> float32
  model      forward pass with KV cache (RMSNorm, RoPE, GQA, QK-norm, SwiGLU)
  tokenizer  Qwen2 byte-level BPE + chat template
  generate   sampling loop and CLI
"""
