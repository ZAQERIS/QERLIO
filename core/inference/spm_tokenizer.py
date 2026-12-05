"""Score-driven piece tokenizer for GGUF vocabularies with `tokenizer.ggml.model = "llama"`.

Used by Llama-2, Mistral, TinyLlama and Phi-3 style vocabularies: every piece has a score, spaces
are written as U+2581, and characters missing from the vocabulary fall back to `<0xNN>` byte pieces.

Encoding: the text is split into characters, then the adjacent pair whose concatenation is a
vocabulary piece with the highest score is joined, again and again, until no pair is left.
"""

from __future__ import annotations

import heapq
import re
from typing import Any, Dict, List, Optional, Sequence

SPACE_MARK = "\u2581"

KIND_NORMAL = 1
KIND_UNKNOWN = 2
KIND_CONTROL = 3
KIND_USER = 4
KIND_UNUSED = 5
KIND_BYTE = 6

_BYTE_PIECE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


class PieceTokenizer:
    """Encode/decode with a scored-piece vocabulary read from GGUF metadata."""

    def __init__(
        self,
        pieces: Sequence[str],
        scores: Optional[Sequence[float]],
        kinds: Optional[Sequence[int]],
        *,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        unk_token_id: int = 0,
        add_bos: bool = True,
        add_space_prefix: bool = True,
    ) -> None:
        self.id_to_token: List[str] = [str(p) for p in pieces]
        self.vocab_size = len(self.id_to_token)
        self.scores: List[float] = [float(x) for x in scores] if scores is not None else [0.0] * self.vocab_size
        self.token_types: List[int] = [int(k) for k in kinds] if kinds is not None else [KIND_NORMAL] * self.vocab_size
        self.bos_token_id = int(bos_token_id)
        self.eos_token_id = int(eos_token_id)
        self.unk_token_id = int(unk_token_id)
        self.add_bos = bool(add_bos)
        self.add_space_prefix = bool(add_space_prefix)

        self._lookup: Dict[str, int] = {}
        self._byte_ids: Dict[int, int] = {}
        self.control_token_ids: set[int] = set()
        self.added_token_ids: set[int] = set()
        literal: Dict[str, int] = {}
        for idx, (piece, kind) in enumerate(zip(self.id_to_token, self.token_types)):
            if kind == KIND_BYTE:
                m = _BYTE_PIECE.match(piece)
                if m:
                    self._byte_ids[int(m.group(1), 16)] = idx
                continue
            if kind in (KIND_CONTROL, KIND_USER):
                self.added_token_ids.add(idx)
                if kind == KIND_CONTROL:
                    self.control_token_ids.add(idx)
                if piece:
                    literal.setdefault(piece, idx)
                continue
            if kind in (KIND_NORMAL, KIND_UNUSED):
                self._lookup.setdefault(piece, idx)
        self.added_token_to_id = literal
        self._literal_split = (
            re.compile("(" + "|".join(re.escape(t) for t in sorted(literal, key=len, reverse=True)) + ")")
            if literal
            else None
        )

    @classmethod
    def from_gguf_metadata(cls, meta: Dict[str, Any]) -> "PieceTokenizer":
        pieces = meta.get("tokenizer.ggml.tokens")
        if not isinstance(pieces, list):
            raise KeyError("GGUF metadata has no 'tokenizer.ggml.tokens'")
        return cls(
            pieces,
            meta.get("tokenizer.ggml.scores"),
            meta.get("tokenizer.ggml.token_type"),
            bos_token_id=int(meta.get("tokenizer.ggml.bos_token_id", 1)),
            eos_token_id=int(meta.get("tokenizer.ggml.eos_token_id", 2)),
            unk_token_id=int(meta.get("tokenizer.ggml.unknown_token_id", 0)),
            add_bos=bool(meta.get("tokenizer.ggml.add_bos_token", True)),
            add_space_prefix=bool(meta.get("tokenizer.ggml.add_space_prefix", True)),
        )

    # ---- encoding -------------------------------------------------------------------------

    def _join_pieces(self, text: str) -> List[int]:
        """Greedy best-score pair joining over the characters of `text`."""
        chars = list(text)
        n = len(chars)
        if n == 0:
            return []
        parts: List[Optional[str]] = list(chars)
        right = list(range(1, n + 1))
        left = list(range(-1, n - 1))
        heap: List[tuple] = []

        def offer(a: int) -> None:
            b = right[a]
            if b >= n:
                return
            joined = parts[a] + parts[b]  # type: ignore[operator]
            tid = self._lookup.get(joined)
            if tid is not None:
                # max score first, then leftmost
                heapq.heappush(heap, (-self.scores[tid], a, b, joined))

        for i in range(n - 1):
            offer(i)
        while heap:
            _, a, b, joined = heapq.heappop(heap)
            if parts[a] is None or parts[b] is None or right[a] != b or parts[a] + parts[b] != joined:
                continue
            parts[a] = joined
            parts[b] = None
            nb = right[b]
            right[a] = nb
            if nb < n:
                left[nb] = a
            if left[a] >= 0:
                offer(left[a])
            offer(a)

        out: List[int] = []
        i = 0
        while i < n:
            piece = parts[i]
            if piece is not None:
                tid = self._lookup.get(piece)
                if tid is not None:
                    out.append(tid)
                else:
                    for byte in piece.encode("utf-8"):
                        out.append(self._byte_ids.get(byte, self.unk_token_id))
            i = right[i]
        return out

    def encode(self, text: str, add_bos: bool = False, parse_special: bool = True) -> List[int]:
        if not isinstance(text, str):
            raise TypeError(f"Expected str, got {type(text).__name__}")
        ids: List[int] = [self.bos_token_id] if add_bos else []
        if not text:
            return ids
        chunks = self._literal_split.split(text) if (parse_special and self._literal_split) else [text]
        for chunk in chunks:
            if not chunk:
                continue
            literal_id = self.added_token_to_id.get(chunk) if parse_special else None
            if literal_id is not None:
                ids.append(literal_id)
                continue
            body = chunk.replace(" ", SPACE_MARK)
            # Every stretch of plain text (the start, and each stretch after a special token)
            # begins a new word, so it gets the word-start mark.
            if self.add_space_prefix:
                body = SPACE_MARK + body
            ids.extend(self._join_pieces(body))
        return ids

    # ---- decoding -------------------------------------------------------------------------

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        out: List[str] = []
        pending = bytearray()

        def flush() -> None:
            if pending:
                out.append(pending.decode("utf-8", errors="replace"))
                pending.clear()

        for tid in token_ids:
            tid = int(tid)
            if tid < 0 or tid >= self.vocab_size:
                raise ValueError(f"Token ID {tid} out of vocabulary range [0, {self.vocab_size})")
            kind = self.token_types[tid]
            piece = self.id_to_token[tid]
            if kind == KIND_BYTE:
                m = _BYTE_PIECE.match(piece)
                if m:
                    pending.append(int(m.group(1), 16))
                    continue
            flush()
            if kind == KIND_CONTROL:
                if not skip_special_tokens:
                    out.append(piece)
                continue
            out.append(piece.replace(SPACE_MARK, " "))
        flush()
        return "".join(out)
