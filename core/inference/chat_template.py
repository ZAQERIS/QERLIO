"""Chat prompt rendering for GGUF models.

A model's own template (`tokenizer.chat_template`, Jinja syntax) is rendered in Jinja's immutable
sandbox: templates cannot touch Python internals, mutate inputs, import, or reach the filesystem.
If Jinja is unavailable or the template fails, a small built-in format chosen from the template's
markers is used instead, so chat keeps working.
"""

from __future__ import annotations

import datetime as _dt
import json
from typing import Any, Dict, List, Optional, Sequence

try:  # optional dependency
    from jinja2.exceptions import TemplateError as _TemplateError
    from jinja2.sandbox import ImmutableSandboxedEnvironment as _Sandbox

    _HAVE_JINJA = True
except Exception:  # pragma: no cover - exercised when jinja2 is not installed
    _HAVE_JINJA = False

MAX_TEMPLATE_CHARS = 256 * 1024


class TemplateRaised(ValueError):
    """The template itself refused the conversation (`raise_exception(...)`)."""


def _raise(message: str) -> None:
    raise TemplateRaised(str(message))


def _to_json(value: Any, indent: Optional[int] = None, **_: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=indent)


def _now(fmt: str) -> str:
    return _dt.datetime.now().strftime(fmt)


_ENV = None


def _environment():
    global _ENV
    if _ENV is None:
        env = _Sandbox(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = _to_json
        env.globals["raise_exception"] = _raise
        env.globals["strftime_now"] = _now
        _ENV = env
    return _ENV


def _plain_messages(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for m in messages:
        item = {"role": str(m.get("role", "user")), "content": m.get("content") or ""}
        for key in ("tool_calls", "name", "tool_call_id", "reasoning_content"):
            if m.get(key) is not None:
                item[key] = m[key]
        out.append(item)
    return out


def fallback_format(template: Optional[str]) -> str:
    """Pick a built-in format from markers in the model's template (or ChatML by default)."""
    t = template or ""
    if "<|start_header_id|>" in t:
        return "header"
    if "<|user|>" in t and "<|assistant|>" in t:
        return "pipe-roles"
    if "[INST]" in t:
        return "inst"
    return "chatml"


def _render_builtin(kind: str, messages: List[Dict[str, Any]], add_generation_prompt: bool,
                    bos: str, eos: str) -> str:
    parts: List[str] = []
    if kind == "header":
        parts.append(bos)
        for m in messages:
            parts.append(f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content']}<|eot_id|>")
        if add_generation_prompt:
            parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
    elif kind == "pipe-roles":
        for m in messages:
            parts.append(f"<|{m['role']}|>\n{m['content']}{eos}\n")
        if add_generation_prompt:
            parts.append("<|assistant|>\n")
    elif kind == "inst":
        parts.append(bos)
        system = "".join(m["content"] + "\n\n" for m in messages if m["role"] == "system")
        for m in messages:
            if m["role"] == "user":
                parts.append(f"[INST] {system}{m['content']} [/INST]")
                system = ""
            elif m["role"] == "assistant":
                parts.append(f"{m['content']}{eos}")
    else:
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def render_chat(
    template: Optional[str],
    messages: Sequence[Dict[str, Any]],
    *,
    add_generation_prompt: bool = True,
    bos_token: str = "",
    eos_token: str = "",
    tools: Optional[List[Dict[str, Any]]] = None,
    thinking: Optional[bool] = None,
) -> str:
    """Render `messages` into one prompt string for the model."""
    msgs = _plain_messages(messages)
    if template and _HAVE_JINJA and len(template) <= MAX_TEMPLATE_CHARS:
        try:
            variables: Dict[str, Any] = {
                "messages": msgs,
                "add_generation_prompt": add_generation_prompt,
                "bos_token": bos_token,
                "eos_token": eos_token,
            }
            if tools:
                variables["tools"] = tools
            if thinking is not None:
                variables["enable_thinking"] = bool(thinking)
            return _environment().from_string(template).render(**variables)
        except TemplateRaised:
            raise
        except (_TemplateError, TypeError, ValueError, KeyError, AttributeError, IndexError):
            pass
    return _render_builtin(fallback_format(template), msgs, add_generation_prompt, bos_token, eos_token)
