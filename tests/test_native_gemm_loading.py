"""Library loading order: environment override, prebuilt library, runtime compile, NumPy."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from core.inference import native_gemm as ng


def _isolate(monkeypatch, tmp_path):
    monkeypatch.delenv("QERLIO_NATIVE_GEMM_LIB", raising=False)
    monkeypatch.setattr(ng, "_PREBUILT_DIR", tmp_path / "prebuilt")
    monkeypatch.setattr(ng, "_BUILD_DIR", tmp_path / "build")


def test_prebuilt_library_is_tried_before_compiling(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    calls = []
    monkeypatch.setattr(ng, "_cpu_has_avx2", lambda: True)
    monkeypatch.setattr(ng, "_try_load_gemm_lib", lambda p: calls.append(("load", p.name)) or p.name.endswith("generic" + ng._lib_ext()))
    monkeypatch.setattr(ng, "_compile_native_gemm_lib", lambda *a, **k: calls.append(("compile",)) or None)
    found = ng._discover_or_build_library()
    assert found is not None and found.name == ng.prebuilt_name("generic")
    # avx2 first, then generic; no compile happened
    assert [c for c in calls if c[0] == "load"][:2] == [("load", ng.prebuilt_name("avx2")), ("load", ng.prebuilt_name("generic"))]
    assert ("compile",) not in calls


def test_without_avx2_only_the_generic_prebuilt_is_used(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    tried = []
    monkeypatch.setattr(ng, "_cpu_has_avx2", lambda: False)
    monkeypatch.setattr(ng, "_try_load_gemm_lib", lambda p: tried.append(p.name) or False)
    monkeypatch.setattr(ng, "_compile_native_gemm_lib", lambda *a, **k: None)
    assert ng._discover_or_build_library() is None
    assert ng.prebuilt_name("avx2") not in tried and ng.prebuilt_name("generic") in tried


def test_compile_then_numpy_when_no_prebuilt(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    order = []
    monkeypatch.setattr(ng, "_try_load_gemm_lib", lambda p: False)
    monkeypatch.setattr(ng, "_compile_native_gemm_lib", lambda *a, **k: order.append("compile") or None)
    assert ng._discover_or_build_library() is None  # None means the NumPy fallback
    assert order == ["compile"]


@pytest.mark.skipif(not (shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")), reason="no C compiler")
def test_prebuild_script_output_is_found_and_loaded(monkeypatch, tmp_path):
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[1]
    out = tmp_path / "prebuilt"
    r = subprocess.run([sys.executable, str(repo / "tools" / "prebuild_native_gemm.py"), "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    _isolate(monkeypatch, tmp_path)
    monkeypatch.setattr(ng, "_PREBUILT_DIR", out)
    monkeypatch.setattr(ng, "_compile_native_gemm_lib", lambda *a, **k: pytest.fail("must not compile"))
    found = ng._discover_or_build_library()
    assert found is not None and found.parent == out
