"""Qwen3 tokenizer: Qwen2 byte-level BPE on top of this repo's ByteBPETokenizer.

Hugging Face `tokenizer.json` is converted as follows:
  * vocab strings use GPT-2's printable byte<->unicode mapping -> decoded to raw bytes;
  * merges ["a", "b"] -> (id(a), id(b), id(a+b)) in rank order;
  * every added token (<|im_start|>, <think>, ...) is split out whole before BPE;
  * input text is NFC-normalised, then split with Qwen's pre-tokenisation regex.

Chat formatting follows the model's chat template for plain user/assistant
turns, with Qwen3's optional "thinking" switch.
"""
from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from conversion.convert_gpt2 import bytes_to_unicode
from tokenizer.bpe import ByteBPETokenizer

IM_START, IM_END, EOT = "<|im_start|>", "<|im_end|>", "<|endoftext|>"


@dataclass
class QwenTokenizer:
    bpe: ByteBPETokenizer

    @classmethod
    def from_hf(cls, path: str | Path) -> "QwenTokenizer":
        p = Path(path)
        tj = json.loads((p / "tokenizer.json" if p.is_dir() else p).read_text(encoding="utf-8"))
        if tj["model"]["type"] != "BPE":
            raise ValueError("expected a BPE tokenizer")
        if (tj.get("normalizer") or {}).get("type") not in (None, "NFC"):
            raise NotImplementedError(f"normalizer {tj['normalizer']} not supported")
        pattern = next(
            s["pattern"]["Regex"] for s in tj["pre_tokenizer"]["pretokenizers"] if s["type"] == "Split"
        )
        dec = {v: k for k, v in bytes_to_unicode().items()}
        vocab: dict[str, int] = tj["model"]["vocab"]
        added = {a["content"]: a["id"] for a in tj["added_tokens"]}
        size = max(max(vocab.values()), max(added.values())) + 1
        tokens: list[bytes | None] = [None] * size
        for s, i in vocab.items():
            tokens[i] = bytes(dec[ch] for ch in s)
        merges = []
        for m in tj["model"]["merges"]:
            a, b = m if isinstance(m, list) else m.split(" ", 1)
            merges.append((vocab[a], vocab[b], vocab[a + b]))
        return cls(ByteBPETokenizer(tokens=tokens, merges=merges, special_tokens=added, pattern=pattern))

    # -------------------------------------------------------------- basics
    def encode(self, text: str) -> list[int]:
        return self.bpe.encode(unicodedata.normalize("NFC", text), allow_special=True)

    def decode(self, ids: list[int]) -> str:
        return self.bpe.decode(ids)

    def decode_bytes(self, ids: list[int]) -> bytes:
        return self.bpe.decode_bytes(ids)

    def token_id(self, s: str) -> int:
        return self.bpe.special_tokens[s]

    @property
    def stop_ids(self) -> set[int]:
        return {self.token_id(IM_END), self.token_id(EOT)}

    # -------------------------------------------------------------- chat
    @staticmethod
    def chat_prompt(messages: list[dict], thinking: bool = False) -> str:
        """Render [{"role": "system"|"user"|"assistant", "content": ...}] + generation prompt.

        Matches the model's template for text-only turns. With thinking=False
        the empty <think></think> block is pre-filled, as the template does
        for enable_thinking=False.
        """
        out = []
        for m in messages:
            if m["role"] not in ("system", "user", "assistant"):
                raise ValueError(f"unsupported role {m['role']!r}")
            out.append(f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n")
        out.append(f"{IM_START}assistant\n")
        if not thinking:
            out.append("<think>\n\n</think>\n\n")
        return "".join(out)
