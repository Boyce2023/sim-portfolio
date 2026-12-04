#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V25.0 模块化工程零损字节等价校验器
==================================
用法:
  python3 sim-portfolio/qmt/v25_modular/verify_modular.py                 # 临时目录重打包 + 100% SHA256 对齐收敛版 + 5 门禁
  python3 sim-portfolio/qmt/v25_modular/verify_modular.py --run-pipeline  # 额外执行 test_v25_autojson_pipeline.py 全量端到端测试
  python3 sim-portfolio/qmt/v25_modular/verify_modular.py --allow-modified # 日后源码刻意调整 debug 后放开基线 SHA256 比对
"""

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
import time

MODULAR_DIR = os.path.dirname(os.path.abspath(__file__))
QMT_DIR = os.path.dirname(MODULAR_DIR)
SIM_DIR = os.path.dirname(QMT_DIR)
PIPELINE_TEST_PATH = os.path.join(SIM_DIR, "scripts", "test_v25_autojson_pipeline.py")
DIST_PATH = os.path.join(MODULAR_DIR, "dist", "s4_bigqmt_autojson_executor.py")
COMPAT_DIST_PATH = os.path.join(MODULAR_DIR, "dist", "v25_bigqmt_autojson_executor.py")
BASELINE_V25_PATH = os.path.join(QMT_DIR, "v24_modular", "dist", "v25_bigqmt_autojson_executor.py")
V24_FROZEN_PATH = os.path.join(QMT_DIR, "v24_modular", "dist", "v24_bigqmt_bundled_executor.py")
EXPECTED_V24_SHA256 = "e845df6d3e38d8208e28e5645e59ec9b9c78d7fd807e51b0375b33a77ca0f229"

if MODULAR_DIR not in sys.path:
    sys.path.insert(0, MODULAR_DIR)
import build_bundle  # noqa: E402


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _find_first_byte_diff(a_bytes, b_bytes):
    limit = min(len(a_bytes), len(b_bytes))
    for i in range(limit):
        if a_bytes[i] != b_bytes[i]:
            return i
    return limit if len(a_bytes) != len(b_bytes) else -1


def main():
    parser = argparse.ArgumentParser(description="Verify V25 modular decomposition & exact-byte bundler")
    parser.add_argument("--no-build", action="store_true", help="Skip rewriting dist/, still rebuilds temp bundle from src/")
    parser.add_argument("--allow-modified", action="store_true", help="Allow src/ edits that diverge from Round-4 converged SHA256")
    parser.add_argument("--run-pipeline", action="store_true", help="Also run scripts/test_v25_autojson_pipeline.py")
    args = parser.parse_args()

    t0 = time.time()

    # 1. Rebuild from src/ into an isolated temp bundle
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_out = os.path.join(tmpd, "v25_temp_bundle.py")
        tmp_bytes, tmp_src, mod_stats, build_ms = build_bundle.build_bundle(out_path=tmp_out, sync_legacy_dist=False)
        with open(tmp_out, "rb") as f:
            disk_tmp_bytes = f.read()
        assert disk_tmp_bytes == tmp_bytes, "Temp disk write mismatch"
        gates = build_bundle.run_builtin_gates(tmp_bytes, tmp_src, target_path=tmp_out)

    tmp_sha = _sha256_bytes(tmp_bytes)

    # 2. Ensure dist/ matches fresh temp build (rebuild dist/ unless --no-build)
    if not args.no_build:
        build_bundle.build_bundle(out_path=DIST_PATH, sync_legacy_dist=False)
    if not os.path.exists(DIST_PATH):
        raise FileNotFoundError("Missing s4/v25_modular dist bundle: " + DIST_PATH)
    with open(DIST_PATH, "rb") as f:
        dist_bytes = f.read()
    dist_sha = _sha256_bytes(dist_bytes)
    assert dist_sha == tmp_sha, "dist/ bundle differs from fresh src/ build ({0} vs {1})".format(dist_sha, tmp_sha)
    if os.path.exists(COMPAT_DIST_PATH):
        assert _sha256_bytes(open(COMPAT_DIST_PATH, "rb").read()) == tmp_sha, "compat v25 dist differs from s4 dist"

    # 3. Verify 100% SHA256 byte-for-byte equality with Round-4 converged baseline
    if not os.path.exists(BASELINE_V25_PATH):
        raise FileNotFoundError("Missing Round-4 converged baseline: " + BASELINE_V25_PATH)
    with open(BASELINE_V25_PATH, "rb") as f:
        base_bytes = f.read()
    base_sha = _sha256_bytes(base_bytes)

    if not args.allow_modified:
        if tmp_sha != base_sha or tmp_bytes != base_bytes:
            diff_pos = _find_first_byte_diff(tmp_bytes, base_bytes)
            raise AssertionError(
                "SHA256 MISMATCH vs converged V25! built={0} ({1}B) vs baseline={2} ({3}B), first diff offset={4}".format(
                    tmp_sha, len(tmp_bytes), base_sha, len(base_bytes), diff_pos
                )
            )
        baseline_status = "100% SHA256 EXACT MATCH PASS ({0})".format(tmp_sha)
    else:
        baseline_status = "MODIFIED MODE (built={0}, baseline={1})".format(tmp_sha[:16], base_sha[:16])

    # 4. Verify frozen V24 executor untouched
    with open(V24_FROZEN_PATH, "rb") as f:
        v24_sha = _sha256_bytes(f.read())
    assert v24_sha == EXPECTED_V24_SHA256, "V24 frozen SHA256 changed: " + v24_sha

    elapsed_s = time.time() - t0
    print("=== S4.0 (V25) MODULAR EXACT-BYTE VERIFICATION ===")
    print("Source Dir: {0} ({1} modules)".format(os.path.join(MODULAR_DIR, "src"), len(mod_stats)))
    print("Temp Bundle: {0} bytes, {1} lines, SHA256={2}".format(len(tmp_bytes), len(tmp_src.splitlines()), tmp_sha))
    print("Dist Bundle: {0} (SHA256={1})".format(DIST_PATH, dist_sha))
    print("Baseline:    {0} ({1})".format(BASELINE_V25_PATH, baseline_status))
    print("V24 Frozen:  PASS (SHA256={0} untouched)".format(v24_sha))
    for gname, gmsg in gates:
        print("  [PASS] {0}: {1}".format(gname, gmsg))
    print("Elapsed: {0:.2f}s (build={1:.1f}ms)".format(elapsed_s, build_ms))

    if args.run_pipeline:
        py_bin = "/opt/homebrew/bin/python3.13" if os.path.exists("/opt/homebrew/bin/python3.13") else sys.executable
        print("\n--- Running V25 AutoJSON Pipeline E2E Suite ---")
        subprocess.run([py_bin, PIPELINE_TEST_PATH], check=True)


if __name__ == "__main__":
    main()
