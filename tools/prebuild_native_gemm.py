#!/usr/bin/env python3
"""Build the native GEMM shared library for this OS/CPU into `core/inference/prebuilt/`.

CI runs this once per OS before the sidecar is frozen; the engine loads the result first
(see `_discover_or_build_library` in `core/inference/native_gemm.py`). x86-64 gets two files:
`avx2` (needs AVX2 + FMA + F16C) and `generic` (runs on any x86-64 CPU); other CPUs get `generic`.

    python tools/prebuild_native_gemm.py [--out DIR]

Exit status is non-zero if any variant fails to build or to load (the AVX2 one is only loaded
when this machine's CPU supports it).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.inference import native_gemm as ng  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ng._PREBUILT_DIR)
    args = ap.parse_args()

    variants = ["avx2", "generic"] if ng._platform_tag()[1] == "x86_64" else ["generic"]
    failed = []
    for variant in variants:
        target = args.out / ng.prebuilt_name(variant)
        built = ng._compile_native_gemm_lib(target, variant=variant)
        if built is None:
            print(f"FAILED to build {target.name}")
            failed.append(variant)
            continue
        if variant == "avx2" and not ng._cpu_has_avx2():
            print(f"built {built.name} (not loaded here: this CPU lacks AVX2)")
        elif ng._try_load_gemm_lib(built):
            print(f"built and loaded {built.name} ({built.stat().st_size} bytes)")
        else:
            print(f"FAILED to load {built.name}")
            failed.append(variant)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
