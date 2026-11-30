import json

import numpy as np
import pytest

from conversion.model_format import ModelFormatError, read_model, write_model
from reference import numpy_gpt as ref
from reference.config import GPTConfig
from tokenizer.bpe import EOT, ByteBPETokenizer, train_bpe

CORPUS = ("the quick brown fox jumps over the lazy dog. " * 20) + "Ünïcödé 日本 🙂 numbers 12345 can't won't"
MICRO = GPTConfig(vocab_size=97, d_model=48, n_layers=2, n_heads=3, context_length=32, d_ff=80)


def test_bpe_train_roundtrip_and_determinism(tmp_path):
    t1 = train_bpe(CORPUS, 300)
    t2 = train_bpe(CORPUS, 300)
    assert t1.merges == t2.merges
    assert t1.vocab_size == 300 and t1.eos_token_id == 299
    for text in [CORPUS, "", "unseen wörds ☃", f"a{EOT}b"]:
        assert t1.decode(t1.encode(text)) == text
    assert t1.encode(f"a{EOT}b")[1] == 299
    assert EOT.encode() == t1.decode_bytes(t1.encode(EOT, allow_special=False))
    t1.save(tmp_path / "tok.json")
    t3 = ByteBPETokenizer.load(tmp_path / "tok.json")
    assert t3.encode(CORPUS) == t1.encode(CORPUS)


def test_bpe_compresses():
    t = train_bpe(CORPUS, 300)
    assert len(t.encode(CORPUS)) < len(CORPUS.encode()) / 3


def test_model_format_roundtrip(tmp_path):
    w = ref.random_weights(MICRO, seed=1)
    for dtype, tol in (("f32", 0.0), ("f16", 1e-3)):
        meta = write_model(tmp_path / dtype, MICRO, w, None, dtype=dtype)
        assert meta["parameterCount"] == MICRO.parameter_count()
        assert all(t["offset"] % 256 == 0 for t in meta["tensors"])
        cfg, w2, _ = read_model(tmp_path / dtype)
        assert cfg == MICRO
        for k in w:
            assert np.max(np.abs(w[k] - w2[k])) <= tol + 1e-12


def test_model_format_rejects_bad_weights(tmp_path):
    w = ref.random_weights(MICRO)
    bad = dict(w)
    bad.pop("wpe")
    with pytest.raises(ModelFormatError, match="missing"):
        write_model(tmp_path, MICRO, bad, None)
    bad = dict(w, extra=np.zeros(3, np.float32))
    with pytest.raises(ModelFormatError, match="unexpected"):
        write_model(tmp_path, MICRO, bad, None)
    bad = dict(w, wte=np.zeros((96, 48), np.float32))
    with pytest.raises(ModelFormatError, match="badShapes"):
        write_model(tmp_path, MICRO, bad, None)
    bad = dict(w)
    bad["ln_f.bias"] = np.full(48, np.nan, np.float32)
    with pytest.raises(ModelFormatError, match="nonFinite"):
        write_model(tmp_path, MICRO, bad, None)


def test_model_format_rejects_corrupt_files(tmp_path):
    write_model(tmp_path, MICRO, ref.random_weights(MICRO), None)
    meta = json.loads((tmp_path / "model.json").read_text())
    meta["formatVersion"] = 99
    (tmp_path / "model.json").write_text(json.dumps(meta))
    with pytest.raises(ModelFormatError, match="version"):
        read_model(tmp_path)
    meta["formatVersion"] = 1
    (tmp_path / "model.json").write_text(json.dumps(meta))
    with open(tmp_path / "weights.bin", "ab") as f:
        f.write(b"x")
    with pytest.raises(ModelFormatError, match="size"):
        read_model(tmp_path)
