"""Declarative architecture specs for the generic decoder, and the adapter generator.

A spec says, for one `general.architecture` value, how the shared decoder runs it: rotary layout,
how Q/K/V and the MLP are stored, extra norms, tokenizer kind and chat format. Specs live as small
JSON files in `registry/arch_specs/`. A spec is only *enabled* (status "verified") after the
model's greedy tokens and logits matched reference outputs; anything else is refused at load time.

`propose_spec()` derives a spec from a GGUF file's metadata and tensor names, and lists anything the
generic decoder cannot run yet (mixture-of-experts, state-space layers, ...).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SPEC_DIR = Path(__file__).resolve().parents[2] / "registry" / "arch_specs"

# Rotary layout per family. "pairs": rotate (x0,x1),(x2,x3)...; "halves": rotate x[i] with
# x[i + d/2]. Not derivable from tensor names, so new families default to "halves" and the
# reference check decides (the generator tries the other layout when the first one fails).
_KNOWN_ROTARY = {
    "llama": "pairs", "mistral": "pairs", "granite": "pairs",
    "qwen2": "halves", "qwen3": "halves", "phi3": "halves", "seed_oss": "halves",
    "qwen35": "halves", "smollm3": "halves", "olmo2": "halves",
}

# Tensor-name markers of features the generic decoder does not implement yet.
_BLOCKERS = {
    "ffn_gate_exps": "mixture-of-experts layers",
    "ffn_gate_inp": "mixture-of-experts router",
    "ssm_": "state-space layers",
    "time_mix": "recurrent (RWKV) layers",
    "attn_kv_a_mqa": "latent attention (MLA)",
    "post_attention_norm": "extra norm after attention (post-norm)",
    "post_ffw_norm": "extra norm after the MLP (post-norm)",
    "attn_norm_2": "second attention norm",
    "layer_out_norm": "extra layer output norm",
}


@dataclass
class ArchSpec:
    family: str
    rotary: str = "halves"                 # "pairs" | "halves"
    qkv: str = "separate"                  # "separate" | "fused"
    mlp: str = "gated"                     # "gated" (gate, up) | "gated_fused" (gate|up in one)
    activation: str = "silu"
    norm: str = "rms"
    head_norm: bool = False                # per-head RMS norm on q and k before rotary
    qkv_bias: bool = False
    tied_output: bool = False
    tokenizer: str = "bpe"                 # "bpe" | "pieces"
    chat: str = "embedded"                 # use the model's own template (built-in fallback)
    freq_factor_tensors: Tuple[str, ...] = ()
    status: str = "proposed"               # "proposed" | "verified" | "blocked"
    blockers: List[str] = field(default_factory=list)
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        d = asdict(self)
        d["freq_factor_tensors"] = list(self.freq_factor_tensors)
        return json.dumps(d, indent=2, ensure_ascii=False) + "\n"

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ArchSpec":
        d = dict(d)
        d["freq_factor_tensors"] = tuple(d.get("freq_factor_tensors", ()))
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})


def propose_spec(metadata: Dict[str, Any], tensor_names: List[str], tensor_rows: Dict[str, int]) -> ArchSpec:
    """Derive a spec from GGUF metadata + tensor names (`tensor_rows`: name -> output rows)."""
    family = str(metadata.get("general.architecture", "")).strip()
    names = set(tensor_names)
    spec = ArchSpec(family=family, rotary=_KNOWN_ROTARY.get(family, "halves"))
    spec.qkv = "fused" if "blk.0.attn_qkv.weight" in names else "separate"
    if "blk.0.ffn_gate.weight" not in names and "blk.0.ffn_up.weight" in names:
        ff = int(metadata.get(f"{family}.feed_forward_length", 0) or 0)
        if ff and tensor_rows.get("blk.0.ffn_up.weight") == 2 * ff:
            spec.mlp = "gated_fused"
        else:
            spec.blockers.append("ungated MLP")
    spec.head_norm = "blk.0.attn_q_norm.weight" in names
    spec.qkv_bias = "blk.0.attn_q.bias" in names or "blk.0.attn_qkv.bias" in names
    spec.tied_output = "output.weight" not in names
    model = metadata.get("tokenizer.ggml.model", "gpt2")
    spec.tokenizer = {"gpt2": "bpe", "llama": "pieces"}.get(str(model), f"unsupported:{model}")
    if spec.tokenizer.startswith("unsupported"):
        spec.blockers.append(f"tokenizer model '{model}'")
    spec.freq_factor_tensors = tuple(
        n for n in ("rope_freqs.weight", "rope_factors_short.weight", "rope_factors_long.weight") if n in names
    )
    for marker, why in _BLOCKERS.items():
        if any(marker in n for n in names) and why not in spec.blockers:
            spec.blockers.append(why)
    for required in ("token_embd.weight", "output_norm.weight", "blk.0.attn_norm.weight"):
        if required not in names:
            spec.blockers.append(f"missing tensor {required}")
    if family not in _KNOWN_ROTARY:
        spec.evidence["rotary_guess"] = True
    spec.status = "blocked" if spec.blockers else "proposed"
    return spec


def load_registry(spec_dir: Path = SPEC_DIR) -> Dict[str, ArchSpec]:
    out: Dict[str, ArchSpec] = {}
    if spec_dir.is_dir():
        for p in sorted(spec_dir.glob("*.json")):
            try:
                spec = ArchSpec.from_dict(json.loads(p.read_text(encoding="utf-8")))
            except (ValueError, TypeError):
                continue
            out[spec.family] = spec
    return out


def enabled_spec(family: str, spec_dir: Path = SPEC_DIR) -> Optional[ArchSpec]:
    spec = load_registry(spec_dir).get(family)
    return spec if spec is not None and spec.status == "verified" else None


def save_spec(spec: ArchSpec, spec_dir: Path = SPEC_DIR) -> Path:
    spec_dir.mkdir(parents=True, exist_ok=True)
    path = spec_dir / f"{spec.family}.json"
    path.write_text(spec.to_json(), encoding="utf-8")
    return path
