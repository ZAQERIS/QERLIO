"""Spec-driven decoder engine for dense transformer families (llama, qwen2, qwen3, phi3, ...).

One forward pass serves every family whose `ArchSpec` (see `arch_spec.py`) is verified: RMS
norms, grouped-query attention with rotary positions, gated SiLU MLP. The spec switches the
family-specific parts (rotary layout, fused projections, per-head q/k norms, tokenizer, chat).
Weight access, streaming, the native kernels, the KV cache and generation come from the shared
engine base.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from core.inference.arch_spec import ArchSpec, enabled_spec
from core.inference.chat_template import render_chat
from core.inference.dequant import ensure_decodable
from core.inference.gguf_loader import GGUFLoader
from core.inference.kv_cache import KVCache
from core.inference.sampler import SamplerConfig
from core.inference.seed_oss_model import SeedOssEngine, UnsupportedArchitectureError
from core.inference.spm_tokenizer import PieceTokenizer
from core.inference.tokenizer import GGUFTokenizer

_STOP_PIECES = ("<|im_end|>", "<|eot_id|>", "<|end|>", "<|endoftext|>", "<|end_of_text|>",
                "</s>", "<|eom_id|>", "<｜end▁of▁sentence｜>")


@dataclass(frozen=True)
class DecoderConfig:
    architecture: str
    name: str
    block_count: int
    context_length: int
    embedding_length: int
    feed_forward_length: int
    head_count: int
    head_count_kv: int
    key_length: int
    value_length: int
    rope_freq_base: float
    rope_dims: int
    rms_norm_eps: float
    vocab_size: int
    bos_token_id: int
    eos_token_id: int
    pad_token_id: int


def read_decoder_config(loader: GGUFLoader) -> DecoderConfig:
    meta = loader.metadata
    fam = str(meta.get("general.architecture", ""))

    def key(name: str, default: Any = None) -> Any:
        v = meta.get(f"{fam}.{name}", default)
        if v is None:
            raise ValueError(f"Missing required GGUF metadata key: '{fam}.{name}'")
        return v

    n_embd = int(key("embedding_length"))
    n_head = int(key("attention.head_count"))
    head_dim = int(meta.get(f"{fam}.attention.key_length", n_embd // n_head))
    tok = meta.get("tokenizer.ggml.tokens")
    vocab = int(loader.get_tensor_info("token_embd.weight").numpy_shape[0]) if "token_embd.weight" in loader.tensors else len(tok or [])
    cfg = DecoderConfig(
        architecture=fam,
        name=str(meta.get("general.name", fam)),
        block_count=int(key("block_count")),
        context_length=int(key("context_length")),
        embedding_length=n_embd,
        feed_forward_length=int(key("feed_forward_length")),
        head_count=n_head,
        head_count_kv=int(meta.get(f"{fam}.attention.head_count_kv", n_head)),
        key_length=head_dim,
        value_length=int(meta.get(f"{fam}.attention.value_length", head_dim)),
        rope_freq_base=float(meta.get(f"{fam}.rope.freq_base", 10000.0)),
        rope_dims=int(meta.get(f"{fam}.rope.dimension_count", head_dim)),
        rms_norm_eps=float(meta.get(f"{fam}.attention.layer_norm_rms_epsilon", 1e-5)),
        vocab_size=vocab,
        bos_token_id=int(meta.get("tokenizer.ggml.bos_token_id", 1)),
        eos_token_id=int(meta.get("tokenizer.ggml.eos_token_id", 2)),
        pad_token_id=int(meta.get("tokenizer.ggml.padding_token_id", 0)),
    )
    if cfg.head_count % cfg.head_count_kv or cfg.rope_dims % 2 or cfg.rope_dims > cfg.key_length:
        raise ValueError("Inconsistent attention dimensions in GGUF metadata.")
    return cfg


class GenericDecoderEngine(SeedOssEngine):
    """Runs any family with a verified `ArchSpec` (or an explicit spec, for verification runs)."""

    def __init__(self, gguf_path_or_loader: Union[str, Path, GGUFLoader], *, spec: Optional[ArchSpec] = None, **kw: Any) -> None:
        self._explicit_spec = spec
        super().__init__(gguf_path_or_loader, **kw)
        meta = self.loader.metadata
        ensure_decodable(info.type_id for info in self.loader.tensors.values())
        if self.spec.tokenizer == "pieces":
            self.tokenizer = PieceTokenizer.from_gguf_metadata(meta)  # type: ignore[assignment]
        else:
            self.tokenizer = GGUFTokenizer.from_gguf_metadata(meta)
        self.add_bos = bool(meta.get("tokenizer.ggml.add_bos_token", self.spec.tokenizer == "pieces"))
        self.chat_template: Optional[str] = meta.get("tokenizer.chat_template")
        self._inv_freq = self._rotary_inverse_frequencies()
        self.stop_token_ids = self._collect_stop_ids()

    # ---- configuration ---------------------------------------------------------------------

    def _read_config(self, loader: GGUFLoader) -> DecoderConfig:
        fam = str(loader.metadata.get("general.architecture", ""))
        spec = self._explicit_spec or enabled_spec(fam)
        if spec is None:
            raise UnsupportedArchitectureError(f"Unsupported model family: {fam}.")
        if spec.blockers:
            raise UnsupportedArchitectureError(f"Unsupported model family: {fam}.")
        self.spec = spec
        return read_decoder_config(loader)

    def _rotary_inverse_frequencies(self) -> np.ndarray:
        cfg = self.config
        half = cfg.rope_dims // 2
        inv = cfg.rope_freq_base ** (-np.arange(half, dtype=np.float64) * 2.0 / cfg.rope_dims)
        factors = None
        names = set(self.spec.freq_factor_tensors)
        if "rope_freqs.weight" in names:
            factors = self.loader.get_tensor_f32("rope_freqs.weight")
        elif "rope_factors_short.weight" in names:
            orig = int(self.loader.metadata.get(f"{cfg.architecture}.rope.scaling.original_context_length", 0) or 0)
            pick = "rope_factors_long.weight" if (orig and self.max_context_length > orig and "rope_factors_long.weight" in names) else "rope_factors_short.weight"
            factors = self.loader.get_tensor_f32(pick)
        if factors is not None:
            inv = inv / np.asarray(factors, dtype=np.float64).reshape(-1)[:half]
        return inv

    def _collect_stop_ids(self) -> set:
        ids = {self.config.eos_token_id}
        eot = self.loader.metadata.get("tokenizer.ggml.eot_token_id")
        if eot is not None:
            ids.add(int(eot))
        lookup = getattr(self.tokenizer, "added_token_to_id", {}) or {}
        for piece in _STOP_PIECES:
            if piece in lookup:
                ids.add(int(lookup[piece]))
        return ids

    # ---- math -----------------------------------------------------------------------------

    def _rotate(self, x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
        """x: (heads, seq, head_dim); cos/sin: (seq, rope_dims/2)."""
        n = self.config.rope_dims
        part = x[..., :n]
        if self.spec.rotary == "pairs":
            a, b = part[..., 0::2], part[..., 1::2]
            ra, rb = a * cos - b * sin, a * sin + b * cos
            turned = np.stack([ra, rb], axis=-1).reshape(part.shape)
        else:
            a, b = part[..., : n // 2], part[..., n // 2:]
            turned = np.concatenate([a * cos - b * sin, a * sin + b * cos], axis=-1)
        if n == x.shape[-1]:
            return turned.astype(np.float32, copy=False)
        return np.concatenate([turned, x[..., n:]], axis=-1).astype(np.float32, copy=False)

    def _project_qkv(self, normed: np.ndarray, prefix: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        cfg = self.config
        if self.spec.qkv == "fused":
            both = self._matmul_weight(normed, f"{prefix}attn_qkv.weight", f"{prefix}attn_qkv.bias")
            nq = cfg.head_count * cfg.key_length
            nk = cfg.head_count_kv * cfg.key_length
            return both[:, :nq], both[:, nq:nq + nk], both[:, nq + nk:]
        q = self._matmul_weight(normed, f"{prefix}attn_q.weight", f"{prefix}attn_q.bias")
        k = self._matmul_weight(normed, f"{prefix}attn_k.weight", f"{prefix}attn_k.bias")
        v = self._matmul_weight(normed, f"{prefix}attn_v.weight", f"{prefix}attn_v.bias")
        return q, k, v

    def _mlp(self, x: np.ndarray, prefix: str) -> np.ndarray:
        if self.spec.mlp == "gated_fused":
            joined = self._matmul_weight(x, f"{prefix}ffn_up.weight")
            ff = joined.shape[-1] // 2
            gate, up = joined[:, :ff], joined[:, ff:]
        else:
            gate = self._matmul_weight(x, f"{prefix}ffn_gate.weight")
            up = self._matmul_weight(x, f"{prefix}ffn_up.weight")
        act = gate / (np.float32(1.0) + np.exp(-np.clip(gate, -88.0, 88.0)))
        return self._matmul_weight(act * up, f"{prefix}ffn_down.weight")

    def _attention(self, q: np.ndarray, k: np.ndarray, v: np.ndarray, cos: np.ndarray, sin: np.ndarray,
                   layer: int, prefix: str, pos0: int, cache: Optional[KVCache]) -> np.ndarray:
        cfg = self.config
        t = q.shape[0]
        q = q.reshape(t, cfg.head_count, cfg.key_length).transpose(1, 0, 2)
        k = k.reshape(t, cfg.head_count_kv, cfg.key_length).transpose(1, 0, 2)
        v = v.reshape(t, cfg.head_count_kv, cfg.value_length).transpose(1, 0, 2)
        if self.spec.head_norm:
            q = self._rms_norm(q, self._get_tensor(f"{prefix}attn_q_norm.weight"), cfg.rms_norm_eps)
            k = self._rms_norm(k, self._get_tensor(f"{prefix}attn_k_norm.weight"), cfg.rms_norm_eps)
        q = self._rotate(q, cos, sin)
        k = self._rotate(k, cos, sin)
        if cache is not None:
            k, v = cache.update(layer, k, v, start_pos=pos0)
        group = cfg.head_count // cfg.head_count_kv
        total = k.shape[1]
        qg = q.reshape(cfg.head_count_kv, group * t, cfg.key_length)
        scores = np.matmul(qg, np.swapaxes(k, -1, -2)).reshape(cfg.head_count_kv, group, t, total)
        scores *= np.float32(1.0 / math.sqrt(cfg.key_length))
        if t > 1 or total > pos0 + t:
            later = np.arange(total)[None, :] > (pos0 + np.arange(t))[:, None]
            scores = np.where(later[None, None], np.float32(-np.inf), scores)
        scores -= scores.max(axis=-1, keepdims=True)
        w = np.exp(scores)
        w /= w.sum(axis=-1, keepdims=True)
        out = np.matmul(w.reshape(cfg.head_count_kv, group * t, total), v)
        out = out.reshape(cfg.head_count, t, cfg.value_length)
        return out.transpose(1, 0, 2).reshape(t, cfg.head_count * cfg.value_length)

    def _forward_core(self, token_id_batches: Sequence[Sequence[int]], kv_caches: Optional[Sequence[Optional[KVCache]]],
                      start_positions: Sequence[int], last_token_only: bool,
                      layer_callback: Optional[Callable[[int, np.ndarray], None]]) -> List[np.ndarray]:
        cfg = self.config
        results: List[np.ndarray] = []
        out_name = "output.weight" if "output.weight" in self.loader.tensors else "token_embd.weight"
        for b, seq in enumerate(token_id_batches):
            ids = [int(t) for t in seq]
            if not ids:
                raise ValueError("token_ids must not be empty.")
            pos0 = int(start_positions[b])
            cache = kv_caches[b] if kv_caches is not None else None
            x = self._lookup_embeddings(ids)
            angles = np.arange(pos0, pos0 + len(ids), dtype=np.float64)[:, None] * self._inv_freq[None, :]
            cos, sin = np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)
            for layer in range(cfg.block_count):
                p = f"blk.{layer}."
                h = self._rms_norm(x, self._get_tensor(f"{p}attn_norm.weight"), cfg.rms_norm_eps)
                q, k, v = self._project_qkv(h, p)
                att = self._attention(q, k, v, cos, sin, layer, p, pos0, cache)
                x = x + self._matmul_weight(att, f"{p}attn_output.weight", f"{p}attn_output.bias")
                h = self._rms_norm(x, self._get_tensor(f"{p}ffn_norm.weight"), cfg.rms_norm_eps)
                x = x + self._mlp(h, p)
                if layer_callback is not None:
                    layer_callback(layer, x)
            x = self._rms_norm(x, self._get_tensor("output_norm.weight"), cfg.rms_norm_eps)
            rows = x[-1:] if last_token_only else x
            logits = self._matmul_weight(rows, out_name)
            results.append(logits[0] if last_token_only else logits)
        return results

    # ---- chat -----------------------------------------------------------------------------

    def _piece(self, tid: int) -> str:
        return self.tokenizer.id_to_token[tid] if 0 <= tid < self.tokenizer.vocab_size else ""  # type: ignore[union-attr]

    def format_chat(self, messages: List[Dict[str, Any]], *, tools: Optional[List[Dict[str, Any]]] = None,
                    thinking: Optional[bool] = None) -> str:
        bos = self._piece(self.config.bos_token_id) if self.add_bos else ""
        prompt = render_chat(self.chat_template, messages, add_generation_prompt=True, bos_token=bos,
                             eos_token=self._piece(self.config.eos_token_id), tools=tools, thinking=thinking)
        if self.add_bos and bos and not prompt.startswith(bos):
            prompt = bos + prompt
        return prompt

    @property
    def chat_stop_sequences(self) -> List[str]:
        return [self._piece(t) for t in sorted(self.stop_token_ids) if self._piece(t)]

    def generate_stream(self, prompt_or_tokens, **kw):  # type: ignore[override]
        if kw.get("stop_token_ids") is None:
            kw["stop_token_ids"] = self.stop_token_ids
        return super().generate_stream(prompt_or_tokens, **kw)

    def chat(self, messages: List[Dict[str, Any]], *, tools: Optional[List[Dict[str, Any]]] = None,
             thinking: bool = False, keep_cots: bool = False, sampler_config: Optional[SamplerConfig] = None,
             max_new_tokens: int = 64, stop_sequences: Optional[Sequence[str]] = None,
             kv_cache: Optional[KVCache] = None) -> Dict[str, Any]:
        from core.models.hermes_adapter import Hermes36BAdapter

        if not messages:
            raise ValueError("messages list must not be empty.")
        prompt = self.format_chat(messages, tools=tools, thinking=thinking)
        stops = list(self.chat_stop_sequences) + [s for s in (stop_sequences or []) if s]
        res = self.generate(prompt, sampler_config=sampler_config or SamplerConfig(temperature=0.0, top_k=1),
                            max_new_tokens=max_new_tokens, stop_sequences=stops, kv_cache=kv_cache)
        text = res["text"].lstrip(" ") if self.spec.tokenizer == "pieces" else res["text"]
        parsed = Hermes36BAdapter(thinking=thinking, keep_cots=keep_cots).parse_generation(text)
        return {
            "prompt": prompt, "token_ids": res["token_ids"], "raw_output": text,
            "content": parsed["final_content"], "thinking": parsed["thinking"],
            "has_thinking": parsed["has_thinking"], "unclosed_thinking": parsed["unclosed_thinking"],
            "tool_calls": parsed["tool_calls"], "has_tool_calls": parsed["has_tool_calls"],
            "malformed_tool_calls": parsed["malformed_tool_calls"],
            "openai_tool_calls": parsed["openai_tool_calls"], "anthropic_tool_use": parsed["anthropic_tool_use"],
            "finish_reason": res["finish_reason"],
        }
