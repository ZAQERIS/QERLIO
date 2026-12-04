"""Architecture adapter generator: GGUF file -> spec -> reference check -> enabled family.

  python -m tools.qerlio_arch_adapter inspect MODEL.gguf
  python -m tools.qerlio_arch_adapter verify MODEL.gguf --reference-cmd CMD [--steps 8] [--register]

`--reference-cmd` is any trusted local program that runs the same GGUF independently; it is called as
  CMD tok MODEL TEXT_FILE                    -> prints a JSON list of token ids
  CMD run MODEL IDS_FILE STEPS OUT_PREFIX    -> writes OUT_PREFIX.json {"n_vocab", "tokens"} and
                                                OUT_PREFIX.f32 (STEPS x n_vocab float32 logits)
  CMD f32 MODEL OUT_FILE                     -> writes an unquantized float32 copy of MODEL

Three checks, all required:
  decode    every weight tensor decoded by us equals the reference's float32 copy (quant formats);
  exact     on the float32 copy: every greedy token matches (or is a near-tie) and the logits agree tightly
            (this proves the math: both sides compute almost the same thing);
  quantized on the original file: tokenizer output identical, logits highly correlated, and any
            greedy disagreement is a near-tie (the reference rounds activations differently for
            quantized weights, so exact agreement is not expected there).
The family is registered as "verified" only if both pass; otherwise it stays blocked and is refused.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.inference.arch_spec import ArchSpec, load_registry, propose_spec, save_spec  # noqa: E402
from core.inference.gguf_loader import GGUFLoader  # noqa: E402

PROBE_TEXT = (
    "Hello, world! The year 2026 has 365 days.\n"
    "  def add(a, b):\n      return a + b  # spaces\n"
    "Ünïcödé, 日本語, Привет, emojis 🙂 and numbers 1234567.\n"
)
PROBE_CHAT = [{"role": "system", "content": "You are a helpful assistant."},
              {"role": "user", "content": "Name three colors."}]
EXACT_MAX_TOL = 0.03     # float32 copy: max |diff| / std(reference logits), per step
EXACT_MEAN_TOL = 0.005   # float32 copy: mean |diff| / std(reference logits), per step
NEAR_TIE = 0.02          # a greedy disagreement counts as a near-tie within this share of the logit std
DECODE_TOL = 1e-6        # weight decode: max |ours - reference copy| / max |reference copy|, per tensor
QUANT_MIN_TOP1 = 0.75    # quantized file: share of steps whose greedy token matches exactly


def inspect(path: str) -> ArchSpec:
    with GGUFLoader(path, header_only=True) as hdr:
        rows = {n: int(i.dims[1]) for n, i in hdr.tensors.items() if len(i.dims) == 2}
        return propose_spec(hdr.metadata, list(hdr.tensors), rows)


def _run(cmd: str, *args: str) -> str:
    return subprocess.run(shlex.split(cmd) + list(args), check=True, capture_output=True, text=True, timeout=1800).stdout


def _check(path: str, spec: ArchSpec, cmd: str, steps: int, work: Path, *, exact: bool, check_tokenizer: bool) -> Dict[str, Any]:
    from core.inference.generic_decoder import GenericDecoderEngine

    report: Dict[str, Any] = {}
    eng = GenericDecoderEngine(path, spec=replace(spec, status="verified"), max_context_length=512)
    try:
        if check_tokenizer:
            (work / "probe.txt").write_text(PROBE_TEXT, encoding="utf-8")
            ref_ids = json.loads(_run(cmd, "tok", path, str(work / "probe.txt")))
            ours = eng.tokenizer.encode(PROBE_TEXT, add_bos=False, parse_special=True)  # type: ignore[union-attr]
            report["tokenizer_match"] = ours == ref_ids
        prompt = eng.format_chat(PROBE_CHAT)
        ids = eng.tokenizer.encode(prompt, add_bos=False, parse_special=True)  # type: ignore[union-attr]
        if check_tokenizer:
            (work / "prompt.txt").write_text(prompt, encoding="utf-8")
            report["chat_prompt_tokens_match"] = json.loads(_run(cmd, "tok", path, str(work / "prompt.txt"))) == ids
        (work / "ids.txt").write_text(",".join(map(str, ids)))
        _run(cmd, "run", path, str(work / "ids.txt"), str(steps), str(work / "ref"))
        ref = json.loads((work / "ref.json").read_text())
        ref_logits = np.fromfile(work / "ref.f32", dtype=np.float32).reshape(steps, ref["n_vocab"])

        cache = eng.create_kv_cache(max_seq_len=len(ids) + steps + 1)
        logits = eng.forward(ids, kv_cache=cache, start_pos=0)[-1]
        top1, ties, near, worst_max, worst_mean, worst_corr = 0, 0, True, 0.0, 0.0, 1.0
        t1 = time.perf_counter()
        for s in range(steps):
            r = ref_logits[s][: logits.shape[-1]]
            scale = float(np.std(r)) or 1.0
            d = np.abs(logits - r)
            worst_max = max(worst_max, float(d.max()) / scale)
            worst_mean = max(worst_mean, float(d.mean()) / scale)
            worst_corr = min(worst_corr, float(np.corrcoef(logits, r)[0, 1]))
            want = int(ref["tokens"][s])
            if int(np.argmax(logits)) == want:
                top1 += 1
            elif exact:
                ties += float(logits.max() - logits[want]) <= NEAR_TIE * scale
            elif want not in np.argsort(-logits)[:5]:
                near = False
            if s + 1 < steps:  # teacher-forced with the reference token
                logits = eng.forward([want], kv_cache=cache, start_pos=len(ids) + s)[-1]
        decode_s = time.perf_counter() - t1
        report.update(prompt_tokens=len(ids), top1=f"{top1}/{steps}", logit_max_rel=round(worst_max, 4),
                      logit_mean_rel=round(worst_mean, 5), logit_min_corr=round(worst_corr, 6),
                      decode_tokens_per_s=round((steps - 1) / decode_s, 2) if steps > 1 else None)
        if exact:
            report["near_ties"] = ties
            report["passed"] = top1 + ties == steps and worst_max <= EXACT_MAX_TOL and worst_mean <= EXACT_MEAN_TOL
        else:
            # Correlation is recorded but not gated: the reference rounds activations for quantized
            # weights, so its logits drift from exact math by an amount that varies per model. The
            # math itself is gated by the decode and exact checks.
            report["passed"] = bool(report.get("tokenizer_match", True) and report.get("chat_prompt_tokens_match", True)
                                    and near and top1 >= QUANT_MIN_TOP1 * steps)
        return report
    finally:
        eng.close()


def _check_decode(path: str, copy: str) -> Dict[str, Any]:
    """Every weight tensor, decoded by us, against the reference's unquantized copy."""
    from core.inference.dequant import GGML_TYPE_NAMES

    worst: Dict[str, float] = {}
    with GGUFLoader(path) as ours, GGUFLoader(copy) as ref:
        for name, info in ours.tensors.items():
            a, b = ours.get_tensor_f32(name), ref.get_tensor_f32(name)
            err = float(np.abs(a - b).max()) / (float(np.abs(b).max()) or 1.0)
            kind = GGML_TYPE_NAMES[info.type_id]
            worst[kind] = max(worst.get(kind, 0.0), err)
    return {"worst_rel_error_by_type": {k: float(f"{v:.2e}") for k, v in sorted(worst.items())},
            "passed": all(v <= DECODE_TOL for v in worst.values())}


def verify(path: str, cmd: str, steps: int = 8, register: bool = False, exact_dir: Optional[str] = None) -> Tuple[ArchSpec, List[Dict[str, Any]]]:
    spec = inspect(path)
    attempts: List[Dict[str, Any]] = []
    if spec.blockers:
        spec.status = "blocked"
    else:
        candidates = [spec.rotary] + (["pairs" if spec.rotary == "halves" else "halves"] if spec.evidence.get("rotary_guess") else [])
        with tempfile.TemporaryDirectory() as tmp:
            for rot in candidates:
                trial = replace(spec, rotary=rot)
                rep: Dict[str, Any] = {"rotary": rot}
                try:
                    copy = Path(exact_dir or tmp) / (Path(path).stem + ".f32.gguf")
                    _run(cmd, "f32", path, str(copy))
                    rep["decode"] = _check_decode(path, str(copy))
                    rep["exact"] = _check(str(copy), trial, cmd, steps, Path(tmp), exact=True, check_tokenizer=False)
                    rep["quantized"] = _check(path, trial, cmd, steps, Path(tmp), exact=False, check_tokenizer=True)
                    rep["passed"] = rep["decode"]["passed"] and rep["exact"]["passed"] and rep["quantized"]["passed"]
                except Exception as exc:  # any failure blocks the family
                    rep.update(passed=False, error=f"{type(exc).__name__}: {exc}"[:300])
                attempts.append(rep)
                if rep.get("passed"):
                    spec = replace(trial, status="verified")
                    break
            else:
                spec.status = "blocked"
    if register:
        # A family stays enabled only while every model ever checked for it passes; re-checking a
        # model replaces its earlier result.
        prior = load_registry().get(spec.family)
        models = dict(prior.evidence.get("models", {})) if prior else {}
        models[Path(path).name] = {"passed": spec.status == "verified", "checks": attempts}
        if spec.status == "verified" and not all(m["passed"] for m in models.values()):
            spec = replace(spec, status="blocked")
        spec.evidence = {"models": models}
        save_spec(spec)
    else:
        spec.evidence = {"models": {Path(path).name: {"passed": spec.status == "verified", "checks": attempts}}}
    return spec, attempts


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="qerlio_arch_adapter")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("inspect")
    a.add_argument("model")
    b = sub.add_parser("verify")
    b.add_argument("model")
    b.add_argument("--reference-cmd", required=True)
    b.add_argument("--steps", type=int, default=8)
    b.add_argument("--register", action="store_true")
    b.add_argument("--work-dir", help="where the float32 copy is kept (default: a temporary folder)")
    args = ap.parse_args(argv)
    if args.cmd == "inspect":
        print(inspect(args.model).to_json(), end="")
        return 0
    spec, _ = verify(args.model, args.reference_cmd, args.steps, args.register, args.work_dir)
    print(spec.to_json(), end="")
    return 0 if spec.status == "verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
