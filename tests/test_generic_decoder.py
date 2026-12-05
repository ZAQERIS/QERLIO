"""Generic decoder: quant formats, piece tokenizer, chat sandbox, spec generator, registry gate.

The reference-match check (`tools/qerlio_arch_adapter.py verify`) needs a separate reference
runtime and real models; it runs only when QERLIO_REFERENCE_CMD and QERLIO_REFERENCE_MODELS
(comma-separated GGUF paths) are set.
"""

import os
import struct

import numpy as np
import pytest

from core.inference.arch_spec import ArchSpec, enabled_spec, load_registry, propose_spec
from core.inference.chat_template import render_chat
from core.inference.dequant import (
    GGML_TYPE_NAMES,
    GGML_TYPE_Q1_0,
    GGML_TYPE_Q2_0,
    UnsupportedQuantizationError,
    dequantize_bytes,
    ensure_decodable,
)
from core.inference.spm_tokenizer import PieceTokenizer


def test_every_current_type_id_has_a_name():
    for t in [0, 1, 2, 3, *range(6, 31), 34, 35, *range(39, 44)]:
        assert t in GGML_TYPE_NAMES


def test_q2_0_and_q1_0_decode():
    blk = struct.pack("<e", 0.5) + bytes([0b11100100] * 16)
    out = dequantize_bytes(blk, GGML_TYPE_Q2_0, 64)
    assert out[:4].tolist() == [-0.5, 0.0, 0.5, 1.0]
    blk = struct.pack("<e", 2.0) + bytes([0b101] + [0] * 15)
    assert dequantize_bytes(blk, GGML_TYPE_Q1_0, 128)[:3].tolist() == [2.0, -2.0, 2.0]


def test_undecodable_type_is_a_clean_error():
    ensure_decodable([0, 12, 42])
    with pytest.raises(UnsupportedQuantizationError, match=r"^Unsupported quantization: TQ1_0\.$"):
        ensure_decodable([12, 34])


def test_qwen35_with_q2_0_is_temporarily_blocked():
    from core.inference.dequant import (
        GGML_TYPE_Q2_0,
        TemporarilyUnsupportedError,
        ensure_combination_allowed,
    )

    with pytest.raises(TemporarilyUnsupportedError, match=r"^Temporarily unsupported: Qwen3\.5 with Q2_0\.$"):
        ensure_combination_allowed("qwen35", [0, GGML_TYPE_Q2_0])
    ensure_combination_allowed("qwen35", [0, 12, 14])
    ensure_combination_allowed("qwen2", [GGML_TYPE_Q2_0])


def test_load_refuses_qwen35_q2_0_before_building_an_engine(tmp_path, monkeypatch):
    from core.inference import dequant
    import core.inference as inf

    class _Info:
        type_id = dequant.GGML_TYPE_Q2_0

    class _Hdr:
        metadata = {"general.architecture": "qwen35"}
        tensors = {"blk.0.ffn_up.weight": _Info()}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(inf, "GGUFLoader", lambda *a, **k: _Hdr())
    with pytest.raises(dequant.TemporarilyUnsupportedError):
        inf.load_gguf_engine(str(tmp_path / "x.gguf"))


def test_piece_tokenizer_joins_by_score_and_falls_back_to_bytes():
    pieces = ["<unk>", "<s>", "</s>", "\u2581", "h", "i", "\u2581h", "\u2581hi", "<0xC3>", "<0xA9>"]
    scores = [0, 0, 0, -1, -2, -2, -1.5, -0.5, 0, 0]
    kinds = [2, 3, 3, 1, 1, 1, 1, 1, 6, 6]
    tok = PieceTokenizer(pieces, scores, kinds)
    assert tok.encode("hi") == [7]
    assert tok.encode("hi\u00e9") == [7, 8, 9]
    # each stretch of text after a special token starts a new word
    assert tok.encode("<s>hi", parse_special=True) == [1, 7]
    assert tok.decode([7, 8, 9]) == " hi\u00e9"


def test_chat_template_runs_sandboxed_and_falls_back():
    tpl = "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}"
    assert render_chat(tpl, [{"role": "user", "content": "hi"}]) == "<user>hi<assistant>"
    evil = "{{ ''.__class__.__mro__[1].__subclasses__() }}"
    out = render_chat(evil, [{"role": "user", "content": "hi"}])
    assert out == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"


def _meta(arch="newfam", **extra):
    m = {"general.architecture": arch, f"{arch}.feed_forward_length": 8, "tokenizer.ggml.model": "gpt2"}
    m.update(extra)
    return m


BASE = ["token_embd.weight", "output_norm.weight", "blk.0.attn_norm.weight", "blk.0.ffn_norm.weight",
        "blk.0.ffn_down.weight"]


def test_generator_reads_layout_from_tensor_names():
    names = BASE + ["blk.0.attn_qkv.weight", "blk.0.ffn_up.weight", "blk.0.attn_q_norm.weight", "rope_freqs.weight"]
    spec = propose_spec(_meta(), names, {"blk.0.ffn_up.weight": 16})
    assert (spec.qkv, spec.mlp, spec.head_norm, spec.tied_output) == ("fused", "gated_fused", True, True)
    assert spec.freq_factor_tensors == ("rope_freqs.weight",)
    assert spec.status == "proposed" and spec.evidence.get("rotary_guess")


def test_generator_blocks_what_the_decoder_cannot_run():
    spec = propose_spec(_meta(), BASE + ["blk.0.ffn_gate_exps.weight"], {})
    assert spec.status == "blocked" and "mixture-of-experts layers" in spec.blockers
    spec = propose_spec(_meta(**{"tokenizer.ggml.model": "t5"}), BASE + ["blk.0.ffn_gate.weight"], {})
    assert spec.status == "blocked"


def test_only_verified_specs_are_enabled(tmp_path):
    (tmp_path / "a.json").write_text(ArchSpec(family="a", status="verified").to_json())
    (tmp_path / "b.json").write_text(ArchSpec(family="b", status="proposed").to_json())
    assert enabled_spec("a", tmp_path) is not None
    assert enabled_spec("b", tmp_path) is None
    assert enabled_spec("gpt2") is None


def test_shipped_specs_carry_evidence():
    for fam, spec in load_registry().items():
        if spec.status == "verified":
            models = spec.evidence.get("models", {})
            assert models and all(m["passed"] for m in models.values()), fam


@pytest.mark.skipif(not (os.environ.get("QERLIO_REFERENCE_CMD") and os.environ.get("QERLIO_REFERENCE_MODELS")),
                    reason="needs a reference runtime and real models")
def test_reference_match():
    from tools.qerlio_arch_adapter import verify

    for path in os.environ["QERLIO_REFERENCE_MODELS"].split(","):
        spec, _ = verify(path, os.environ["QERLIO_REFERENCE_CMD"], steps=8)
        assert spec.status == "verified", path
